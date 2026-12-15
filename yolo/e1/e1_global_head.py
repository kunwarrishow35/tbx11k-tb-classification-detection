"""
E1 Global Image-Level Head Extensions for YOLOv8s (Ultralytics 8.4.189).
========================================================================

Adds a plain torch.nn.Linear(896, 2) global image-level head on top of the
concatenated Global Average Pooled neck outputs (P3=128, P4=256, P5=512),
trained jointly with v8DetectionLoss via BCEWithLogitsLoss in float32.

Keeps Ultralytics package files completely unmodified.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model


def capture_neck_features_pre_hook(module: nn.Module, inputs: tuple) -> None:
    """
    Module-level forward pre-hook registered on the Detect module (model.model[-1]).
    Stores GAP(P3, P4, P5) concatenated along channels on `module._e1_pooled_feat`
    so EMA deepcopies write to their own Detect module without closures.
    Gradients are preserved so the global head also trains the neck and backbone.
    """
    feats = inputs[0]  # list[Tensor] for [P3, P4, P5]
    pooled = [F.adaptive_avg_pool2d(f, (1, 1)).flatten(1) for f in feats]
    module._e1_pooled_feat = torch.cat(pooled, dim=1)


def recover_image_targets(batch: Dict[str, torch.Tensor], batch_size: int, device: torch.device) -> torch.Tensor:
    """
    Recovers multi-label image-level presence targets [Active, Obsolete] of shape (B, 2)
    from surviving post-augmentation boxes in `batch["batch_idx"]` and `batch["cls"]`.
    """
    targets = torch.zeros((batch_size, 2), device=device, dtype=torch.float32)
    batch_idx = batch.get("batch_idx")
    cls_ids = batch.get("cls")
    if batch_idx is not None and cls_ids is not None and len(batch_idx) > 0:
        targets[batch_idx.long(), cls_ids.long().view(-1)] = 1.0
    return targets


class E1DetectionLoss(v8DetectionLoss):
    """v8DetectionLoss + weighted float32 BCEWithLogitsLoss from model.global_head."""

    def __init__(self, model: nn.Module, lambda_g: float = 0.1, warmup_epochs: float = 3.0):
        super().__init__(model)
        self.model_ref = model
        self.lambda_g = float(lambda_g)
        self.warmup_epochs = float(warmup_epochs)
        self.current_epoch = 0

    @property
    def current_ramp(self) -> float:
        if self.warmup_epochs <= 0:
            return 1.0
        return min(1.0, float(self.current_epoch) / self.warmup_epochs)

    def loss(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]):
        det_loss, loss_detach = super().loss(preds, batch)

        detect_mod = self.model_ref.model[-1]
        pooled = getattr(detect_mod, "_e1_pooled_feat", None)
        if pooled is None:
            raise RuntimeError("Detect pre-hook did not populate _e1_pooled_feat before loss().")

        batch_size = batch["img"].shape[0]
        targets = recover_image_targets(batch, batch_size, pooled.device)

        with torch.amp.autocast("cuda", enabled=False):
            logits = self.model_ref.global_head(pooled.float())
            bce_loss = F.binary_cross_entropy_with_logits(logits.float(), targets)

        ramp = self.current_ramp if self.model_ref.training else 1.0
        total_loss = det_loss + (self.lambda_g * ramp * bce_loss * batch_size)
        loss_detach["global_bce"] = bce_loss.detach()

        # Clear reference after training loss (validator reads it separately if needed, or we keep for val)
        if self.model_ref.training:
            detect_mod._e1_pooled_feat = None

        return total_loss, loss_detach


class E1DetectionValidator(DetectionValidator):
    """
    Stock DetectionValidator that preserves all detection metrics/NMS unchanged
    and logs image-level Active/Obsolete ROC-AUC and F1@0.5 from global_head.
    """

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None):
        super().__init__(dataloader=dataloader, save_dir=save_dir, args=args, _callbacks=_callbacks)
        self._e1_val_model = None
        self._e1_records: List[Dict[str, Any]] = []
        self._e1_lambda_g: float = 0.1
        self._e1_is_final_val: bool = False

    def get_model(self, model=None, trainer=None, **kwargs):
        m = super().get_model(model, trainer, **kwargs)
        self._e1_val_model = m
        self._e1_records = []
        if trainer is not None:
            self._e1_lambda_g = getattr(trainer, "lambda_g", 0.1)
            self._e1_is_final_val = bool(
                trainer.stopper.possible_stop or (trainer.epoch == trainer.epochs - 1)
            )
            if self.training:
                m.criterion = E1DetectionLoss(m, lambda_g=self._e1_lambda_g)
                m.criterion.current_epoch = trainer.epoch
        return m

    def update_metrics(self, preds: list[dict[str, torch.Tensor]], batch: dict[str, Any]) -> None:
        super().update_metrics(preds, batch)
        m = unwrap_model(self._e1_val_model)
        if m is None or not hasattr(m, "global_head"):
            return

        detect_mod = m.model[-1]
        pooled = getattr(detect_mod, "_e1_pooled_feat", None)
        if pooled is None:
            return

        with torch.no_grad():
            probs = torch.sigmoid(m.global_head(pooled.float())).cpu().numpy()
        detect_mod._e1_pooled_feat = None

        batch_size = batch["img"].shape[0]
        targets = recover_image_targets(batch, batch_size, pooled.device).cpu().numpy()
        im_files = batch.get("im_file", [f"img_{i}" for i in range(batch_size)])

        for i in range(batch_size):
            self._e1_records.append({
                "image": Path(im_files[i]).name,
                "p_A": float(probs[i, 0]),
                "p_O": float(probs[i, 1]),
                "target_A": int(targets[i, 0]),
                "target_O": int(targets[i, 1]),
            })

    def finalize_metrics(self, *args, **kwargs) -> None:
        super().finalize_metrics(*args, **kwargs)
        if not self._e1_records or RANK not in {-1, 0}:
            return

        p_a = np.array([r["p_A"] for r in self._e1_records], dtype=np.float32)
        p_o = np.array([r["p_O"] for r in self._e1_records], dtype=np.float32)
        t_a = np.array([r["target_A"] for r in self._e1_records], dtype=np.int32)
        t_o = np.array([r["target_O"] for r in self._e1_records], dtype=np.int32)

        def safe_auc_f1(y_true, y_prob):
            try:
                auc_val = float(roc_auc_score(y_true, y_prob))
            except Exception:
                auc_val = float("nan")
            f1_val = float(f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0))
            return auc_val, f1_val

        auc_a, f1_a = safe_auc_f1(t_a, p_a)
        auc_o, f1_o = safe_auc_f1(t_o, p_o)
        LOGGER.info(
            f"[E1 Val Global Head] n={len(self._e1_records)} | "
            f"mean_pA={p_a.mean():.4f} (AUC={auc_a:.4f}, F1@0.5={f1_a:.4f}) | "
            f"mean_pO={p_o.mean():.4f} (AUC={auc_o:.4f}, F1@0.5={f1_o:.4f})"
        )

        if self._e1_is_final_val and self.save_dir is not None:
            csv_path = Path(self.save_dir) / "val_global_head_predictions.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["image", "p_A", "p_O", "target_A", "target_O"])
                writer.writeheader()
                writer.writerows(self._e1_records)
            LOGGER.info(f"[E1 Val Global Head] Saved final per-image CSV -> {csv_path}")


class E1DetectionTrainer(DetectionTrainer):
    """
    Custom DetectionTrainer for E1 that attaches nn.Linear(896, 2) as model.global_head
    inside fork_rng(), registers the Detect forward pre-hook, and wires E1DetectionLoss
    and E1DetectionValidator.
    """

    def __init__(self, cfg=None, overrides=None, _callbacks=None):
        overrides = dict(overrides or {})
        self.lambda_g = float(overrides.pop("lambda_g", 0.1))
        if cfg is not None:
            super().__init__(cfg=cfg, overrides=overrides, _callbacks=_callbacks)
        else:
            super().__init__(overrides=overrides, _callbacks=_callbacks)

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if not hasattr(model, "global_head"):
            with torch.random.fork_rng():
                model.global_head = nn.Linear(896, 2)
        if not model.model[-1]._forward_pre_hooks:
            model.model[-1].register_forward_pre_hook(capture_neck_features_pre_hook)
        return model

    def save_model(self):
        """Clear Detect pre-hook on EMA before pickling so checkpoints stay standalone."""
        detect_mod = self.ema.ema.model[-1]
        saved_hooks = dict(detect_mod._forward_pre_hooks)
        detect_mod._forward_pre_hooks.clear()
        try:
            super().save_model()
        finally:
            detect_mod._forward_pre_hooks.update(saved_hooks)

    def _setup_train(self):
        super()._setup_train()
        m = unwrap_model(self.model)
        if not m.model[-1]._forward_pre_hooks:
            m.model[-1].register_forward_pre_hook(capture_neck_features_pre_hook)
        if hasattr(self, "ema") and self.ema is not None and not self.ema.ema.model[-1]._forward_pre_hooks:
            self.ema.ema.model[-1].register_forward_pre_hook(capture_neck_features_pre_hook)
        m.criterion = E1DetectionLoss(m, lambda_g=self.lambda_g)

    def _do_train(self):
        # Register epoch hook to update E1DetectionLoss.current_epoch
        def _update_loss_epoch(trainer):
            m = unwrap_model(trainer.model)
            if isinstance(getattr(m, "criterion", None), E1DetectionLoss):
                m.criterion.current_epoch = trainer.epoch

        self.add_callback("on_train_epoch_start", _update_loss_epoch)
        super()._do_train()

    def get_validator(self):
        self.loss_names = ("box", "cls", "dfl", "global_bce")
        return E1DetectionValidator(
            self.test_loader, save_dir=self.save_dir, args=self.args, _callbacks=self.callbacks
        )
