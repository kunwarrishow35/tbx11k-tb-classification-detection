"""
E2 Global-Local Evidence Consistency Extensions for YOLOv8s.
=============================================================

E2 = E1 + differentiable top-K Noisy-OR local evidence (K=5)
        + symmetric Bernoulli Jensen-Shannon consistency loss.

Reuses E1DetectionLoss and E1DetectionTrainer from yolo/e1/e1_global_head.py
without modifying any E0 or E1 files, and adds zero E2-specific modules to
the serialized prediction model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

YOLO_E2_DIR = Path(__file__).resolve().parent
YOLO_DIR = YOLO_E2_DIR.parent
YOLO_E1_DIR = YOLO_DIR / "e1"
if str(YOLO_E1_DIR) not in sys.path:
    sys.path.insert(0, str(YOLO_E1_DIR))

from e1_global_head import (  # noqa: E402
    E1DetectionLoss,
    E1DetectionTrainer,
    E1DetectionValidator,
    capture_neck_features_pre_hook,
)
from ultralytics.utils.torch_utils import unwrap_model  # noqa: E402


def differentiable_noisy_or_topk(
    probs: torch.Tensor,
    k: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Differentiable top-K Noisy-OR over raw anchor probabilities in FP32 log-space.

    Args:
        probs: Tensor of shape (B, C, N_anchors) with values in [0, 1].
        k: Number of top-scoring anchors per image and class (default: 5).
        eps: Clamping margin below 1.0 for log(1 - s) stability.

    Returns:
        Tensor q of shape (B, C) in [0, 1] with gradients flowing to top-K entries.
    """
    if probs.ndim != 3:
        raise ValueError(f"Expected (B, C, N_anchors) tensor, got shape {tuple(probs.shape)}.")
    if k < 1 or k > probs.shape[-1]:
        raise ValueError(f"Invalid k={k} for N_anchors={probs.shape[-1]}.")

    probs_f32 = probs.float()
    topk_vals, _ = torch.topk(probs_f32, k=k, dim=-1, largest=True, sorted=True)
    safe_vals = torch.clamp(topk_vals, min=0.0, max=1.0 - eps)
    log_one_minus = torch.log1p(-safe_vals)
    q = 1.0 - torch.exp(torch.sum(log_one_minus, dim=-1))
    return torch.clamp(q, min=0.0, max=1.0)


def bernoulli_js_consistency_loss(
    p: torch.Tensor,
    q: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Symmetric Bernoulli Jensen-Shannon divergence summed over classes, averaged over batch.

    For each class k in {Active, Obsolete}:
        M_k = 0.5 * (p_k + q_k)
        JS(Bern(p_k) || Bern(q_k)) = 0.5 * KL(Bern(p_k) || Bern(M_k))
                                   + 0.5 * KL(Bern(q_k) || Bern(M_k))
    Total per-image loss: L_EC = sum_k JS(Bern(p_k) || Bern(q_k)).
    Batch reduction: mean over batch B (preserving the exact sum over the 2 classes).
    Gradients flow through BOTH p and q.
    """
    if p.shape != q.shape:
        raise ValueError(f"Shape mismatch between p {tuple(p.shape)} and q {tuple(q.shape)}.")

    p_c = torch.clamp(p.float(), min=eps, max=1.0 - eps)
    q_c = torch.clamp(q.float(), min=eps, max=1.0 - eps)
    m_c = torch.clamp(0.5 * (p_c + q_c), min=eps, max=1.0 - eps)

    kl_pm = p_c * torch.log(p_c / m_c) + (1.0 - p_c) * torch.log((1.0 - p_c) / (1.0 - m_c))
    kl_qm = q_c * torch.log(q_c / m_c) + (1.0 - q_c) * torch.log((1.0 - q_c) / (1.0 - m_c))
    js_per_class = 0.5 * (kl_pm + kl_qm)  # (B, 2)

    l_ec_per_image = torch.sum(js_per_class, dim=-1)  # (B,) — sum over {Active, Obsolete}
    return torch.mean(l_ec_per_image)  # scalar — mean over batch B


class E2DetectionLoss(E1DetectionLoss):
    """
    E1DetectionLoss + ramped Bernoulli Jensen-Shannon consistency loss between
    global_head probabilities p and differentiable top-K Noisy-OR probabilities q.
    """

    def __init__(
        self,
        model,
        lambda_g: float = 0.1,
        warmup_epochs: float = 3.0,
        lambda_e: float = 0.05,
        k: int = 5,
        ramp_epochs: float = 15.0,
    ):
        super().__init__(model, lambda_g=lambda_g, warmup_epochs=warmup_epochs)
        self.lambda_e = float(lambda_e)
        self.k = int(k)
        self.ramp_epochs = float(ramp_epochs)

    @property
    def current_lambda_e(self) -> float:
        if self.ramp_epochs <= 0:
            return self.lambda_e
        ramp = min(1.0, float(self.current_epoch) / self.ramp_epochs)
        return self.lambda_e * ramp

    def loss(self, preds, batch):
        detect_mod = self.model_ref.model[-1]
        pooled = getattr(detect_mod, "_e1_pooled_feat", None)
        if pooled is None:
            raise RuntimeError("Detect pre-hook did not populate _e1_pooled_feat before E2 loss().")

        # Run E1 detection + global BCE loss unchanged (clears _e1_pooled_feat if training)
        e1_total_loss, loss_detach = super().loss(preds, batch)

        # Extract raw pre-NMS, pre-threshold logits from the same prediction dict used by v8DetectionLoss
        preds_dict = self.parse_output(preds)
        raw_scores = preds_dict["scores"]  # (B, 2, 5376) logits, gradients intact
        batch_size = raw_scores.shape[0]

        with torch.amp.autocast("cuda", enabled=False):
            local_probs = torch.sigmoid(raw_scores.float())
            q = differentiable_noisy_or_topk(local_probs, k=self.k)
            p = torch.sigmoid(self.model_ref.global_head(pooled.float()))
            raw_ec = bernoulli_js_consistency_loss(p, q)

        coeff_e = self.current_lambda_e
        weighted_ec = coeff_e * raw_ec
        total_loss = e1_total_loss + (weighted_ec * batch_size)

        loss_detach["ec_raw"] = raw_ec.detach()
        loss_detach["lambda_e_t"] = torch.tensor(coeff_e, device=raw_ec.device, dtype=torch.float32)
        loss_detach["ec_weighted"] = weighted_ec.detach()
        return total_loss, loss_detach


class E2DetectionValidator(E1DetectionValidator):
    """Sets E2DetectionLoss on the validation model so val/ec_raw, val/lambda_e_t, val/ec_weighted are logged."""

    def get_model(self, model=None, trainer=None, **kwargs):
        m = super().get_model(model, trainer, **kwargs)
        if trainer is not None and self.training:
            m.criterion = E2DetectionLoss(
                m,
                lambda_g=getattr(trainer, "lambda_g", 0.1),
                lambda_e=getattr(trainer, "lambda_e", 0.05),
                k=getattr(trainer, "k", 5),
                ramp_epochs=getattr(trainer, "ramp_epochs", 15.0),
            )
            m.criterion.current_epoch = trainer.epoch
        return m


class E2DetectionTrainer(E1DetectionTrainer):
    """
    Custom DetectionTrainer for E2 that inherits E1's architecture/initialization
    and wires E2DetectionLoss + optional --stop-after-epochs smoke-test hook.
    """

    def __init__(self, cfg=None, overrides=None, _callbacks=None):
        overrides = dict(overrides or {})
        self.lambda_e = float(overrides.pop("lambda_e"))
        self.k = int(overrides.pop("k", 5))
        self.ramp_epochs = float(overrides.pop("ramp_epochs", 15.0))
        stop_after = overrides.pop("stop_after_epochs", None)
        self.stop_after_epochs = int(stop_after) if stop_after is not None else None
        super().__init__(cfg=cfg, overrides=overrides, _callbacks=_callbacks)

    def _setup_train(self):
        super()._setup_train()
        m = unwrap_model(self.model)
        if not m.model[-1]._forward_pre_hooks:
            m.model[-1].register_forward_pre_hook(capture_neck_features_pre_hook)
        if hasattr(self, "ema") and self.ema is not None and not self.ema.ema.model[-1]._forward_pre_hooks:
            self.ema.ema.model[-1].register_forward_pre_hook(capture_neck_features_pre_hook)
        m.criterion = E2DetectionLoss(
            m,
            lambda_g=self.lambda_g,
            lambda_e=self.lambda_e,
            k=self.k,
            ramp_epochs=self.ramp_epochs,
        )

    def _do_train(self):
        def _on_epoch_end_stop(trainer):
            if trainer.stop_after_epochs is not None and (trainer.epoch + 1) >= trainer.stop_after_epochs:
                trainer.stop = True

        if self.stop_after_epochs is not None:
            self.add_callback("on_train_epoch_end", _on_epoch_end_stop)
        super()._do_train()

    def get_validator(self):
        self.loss_names = ("box", "cls", "dfl", "global_bce", "ec_raw", "lambda_e_t", "ec_weighted")
        return E2DetectionValidator(
            self.test_loader, save_dir=self.save_dir, args=self.args, _callbacks=self.callbacks
        )
