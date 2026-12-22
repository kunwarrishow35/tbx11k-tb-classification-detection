"""
C2: E1 + EQLv2-Style Gradient Balancing Extensions for YOLOv8s.
================================================================

Independent experiment based strictly on E1 (does NOT inherit C1 CB-Focal
or E2 Noisy-OR consistency, and does NOT include PDAR).

Reference:
    J. Tan, X. Lu, G. Zhang, C. Yin, and Q. Li,
    "Equalization Loss v2: A New Gradient Balance Approach for Long-tailed
     Object Detection," CVPR 2021, pp. 1685-1694.
    DOI: 10.1109/CVPR46437.2021.00173 | arXiv:2012.08548
    Official repo: https://github.com/tztztztztz/eqlv2 (mmdet/models/losses/eqlv2.py)

Modifies ONLY the detector classification BCE loss inside v8DetectionLoss using
class-specific EQLv2 positive/negative gradient balancing:
    q_j = sigmoid(gamma * (r_j - mu))           [official defaults: gamma=12, mu=0.8]
    w_neg_j = q_j
    w_pos_j = 1 + alpha * (1 - w_neg_j)         [official default: alpha=4.0]
    W_{b,a,j} = w_pos_j * y_{b,a,j} + w_neg_j * (1 - y_{b,a,j})
    L_cls_elem = BCEWithLogits(z_{b,a,j}, y_{b,a,j}) * W_{b,a,j}

Gradient accumulation (detached, training mode only, float64 accumulators):
    g_{b,a,j} = |sigmoid(z_{b,a,j}) - y_{b,a,j}|
    G_pos_j += sum_{b,a} g_{b,a,j} * y_{b,a,j} * W_{b,a,j}
    G_neg_j += sum_{b,a} g_{b,a,j} * (1 - y_{b,a,j}) * W_{b,a,j}
    r_j = G_pos_j / (G_neg_j + eps)             [initial r_j = 100.0, eps = 1e-10]

Preserves ALL E1 invariants:
    - target_scores_sum normalization: loss[1] = bce_loss.sum() / target_scores_sum
    - hyp.cls gain (0.5)
    - Box regression loss (hyp.box = 7.5)
    - DFL loss (hyp.dfl = 1.5)
    - E1 global classification head (nn.Linear(896, 2)) and BCE loss (lambda_g = 0.1, ramp t/3)
    - No custom nn.Module attached to the model (state lives in a sidecar JSON for clean
      standalone checkpoint loading without importing C2).
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

YOLO_C2_DIR = Path(__file__).resolve().parent
YOLO_DIR = YOLO_C2_DIR.parent.parent
YOLO_E1_DIR = YOLO_DIR / "e1"
if str(YOLO_E1_DIR) not in sys.path:
    sys.path.insert(0, str(YOLO_E1_DIR))

from e1_global_head import (  # noqa: E402
    E1DetectionLoss,
    E1DetectionTrainer,
    E1DetectionValidator,
    capture_neck_features_pre_hook,
)
from ultralytics.utils import LOGGER, RANK  # noqa: E402
from ultralytics.utils.tal import make_anchors  # noqa: E402
from ultralytics.utils.torch_utils import unwrap_model  # noqa: E402

# Official EQLv2 defaults (Tan et al., CVPR 2021; tztztztztz/eqlv2)
DEFAULT_EQLV2_GAMMA: float = 12.0
DEFAULT_EQLV2_MU: float = 0.8
DEFAULT_EQLV2_ALPHA: float = 4.0
DEFAULT_EQLV2_INIT_RATIO: float = 100.0
DEFAULT_EQLV2_EPS: float = 1e-10


class EQLv2GradientState:
    """
    Plain Python/Tensor container for EQLv2 class-specific gradient statistics.

    Deliberately NOT an nn.Module attached to the YOLO model so that saved
    checkpoints (best.pt / last.pt) stay 100% standalone and loadable in a
    fresh Python process without importing any C2 module.

    Uses float64 accumulators to prevent precision stagnation over long runs.
    """

    def __init__(
        self,
        num_classes: int = 2,
        gamma: float = DEFAULT_EQLV2_GAMMA,
        mu: float = DEFAULT_EQLV2_MU,
        alpha: float = DEFAULT_EQLV2_ALPHA,
        init_ratio: float = DEFAULT_EQLV2_INIT_RATIO,
        eps: float = DEFAULT_EQLV2_EPS,
        device: Optional[torch.device | str] = None,
    ):
        if num_classes <= 0:
            raise ValueError(f"num_classes must be > 0, got {num_classes}")
        if gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {gamma}")
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")

        self.num_classes = int(num_classes)
        self.gamma = float(gamma)
        self.mu = float(mu)
        self.alpha = float(alpha)
        self.init_ratio = float(init_ratio)
        self.eps = float(eps)
        self.device = torch.device(device) if device is not None else torch.device("cpu")

        self.pos_grad = torch.zeros(self.num_classes, dtype=torch.float64, device=self.device)
        self.neg_grad = torch.zeros(self.num_classes, dtype=torch.float64, device=self.device)
        self.pos_neg = torch.full((self.num_classes,), self.init_ratio, dtype=torch.float64, device=self.device)

        # Diagnostics counters (reset per epoch for epoch CSV logging)
        self.total_steps: int = 0
        self.epoch_steps: int = 0
        self.epoch_pos_batches = torch.zeros(self.num_classes, dtype=torch.int64, device="cpu")
        self.epoch_pos_grad_delta = torch.zeros(self.num_classes, dtype=torch.float64, device="cpu")
        self.epoch_neg_grad_delta = torch.zeros(self.num_classes, dtype=torch.float64, device="cpu")
        self.last_saved_epoch: int = -1

    def to(self, device: torch.device | str) -> "EQLv2GradientState":
        dev = torch.device(device)
        self.device = dev
        self.pos_grad = self.pos_grad.to(dev)
        self.neg_grad = self.neg_grad.to(dev)
        self.pos_neg = self.pos_neg.to(dev)
        return self

    def map_func(self, ratio: torch.Tensor) -> torch.Tensor:
        """
        Official EQLv2 sigmoid mapping:
            q(x) = 1 / (1 + exp(-gamma * (x - mu))) == torch.sigmoid(gamma * (x - mu))
        Using torch.sigmoid is mathematically identical and overflow-safe for any x.
        """
        return torch.sigmoid(self.gamma * (ratio - self.mu))

    def get_weights(self, dtype: torch.dtype = torch.float32, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (pos_w, neg_w) each of shape (num_classes,), detached."""
        neg_w = self.map_func(self.pos_neg)
        pos_w = 1.0 + self.alpha * (1.0 - neg_w)
        out_dev = device if device is not None else self.device
        return pos_w.to(device=out_dev, dtype=dtype).detach(), neg_w.to(device=out_dev, dtype=dtype).detach()

    @torch.no_grad()
    def collect_grad(
        self,
        pred_scores: torch.Tensor,
        target_scores: torch.Tensor,
        weight: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Accumulate per-class positive and negative absolute BCE logit gradients
        exactly as in official EQLv2 collect_grad(), adapted to soft targets y in [0, 1]:
            prob = sigmoid(pred_scores)
            grad = |target * (prob - 1) + (1 - target) * prob| = |prob - target|
            pos_grad_batch_j = sum_{b,a} grad * target * weight
            neg_grad_batch_j = sum_{b,a} grad * (1 - target) * weight
            pos_grad_j += pos_grad_batch_j
            neg_grad_j += neg_grad_batch_j
            pos_neg_j = pos_grad_j / (neg_grad_j + eps)

        Uses float64 math for long-horizon accumulation stability.
        """
        z = pred_scores.detach().to(dtype=torch.float64)
        y = target_scores.detach().to(dtype=torch.float64)
        w = weight.detach().to(dtype=torch.float64)

        prob = torch.sigmoid(z)
        grad = torch.abs(y * (prob - 1.0) + (1.0 - y) * prob)

        pos_batch = (grad * y * w).sum(dim=(0, 1))
        neg_batch = (grad * (1.0 - y) * w).sum(dim=(0, 1))

        if pos_batch.device != self.pos_grad.device:
            pos_batch = pos_batch.to(self.pos_grad.device)
            neg_batch = neg_batch.to(self.neg_grad.device)

        self.pos_grad += pos_batch
        self.neg_grad += neg_batch
        # If both cumulative sums are exactly zero (degenerate zero-gradient edge case),
        # keep init_ratio instead of collapsing to 0.0.
        nonzero_mask = (self.pos_grad > 0.0) | (self.neg_grad > 0.0)
        new_ratio = self.pos_grad / (self.neg_grad + self.eps)
        self.pos_neg = torch.where(nonzero_mask, new_ratio, torch.full_like(new_ratio, self.init_ratio))

        self.total_steps += 1
        self.epoch_steps += 1
        pos_present = (y.sum(dim=(0, 1)) > 0.0).to(device="cpu", dtype=torch.int64)
        self.epoch_pos_batches += pos_present
        self.epoch_pos_grad_delta += pos_batch.cpu()
        self.epoch_neg_grad_delta += neg_batch.cpu()
        return pos_batch, neg_batch

    def reset_epoch_counters(self) -> None:
        self.epoch_steps = 0
        self.epoch_pos_batches.zero_()
        self.epoch_pos_grad_delta.zero_()
        self.epoch_neg_grad_delta.zero_()

    def snapshot_dict(self, epoch: Optional[int] = None) -> Dict[str, Any]:
        pos_w, neg_w = self.get_weights(dtype=torch.float64, device=torch.device("cpu"))
        return {
            "num_classes": self.num_classes,
            "gamma": self.gamma,
            "mu": self.mu,
            "alpha": self.alpha,
            "init_ratio": self.init_ratio,
            "eps": self.eps,
            "total_steps": int(self.total_steps),
            "last_saved_epoch": int(epoch) if epoch is not None else int(self.last_saved_epoch),
            "pos_grad": [float(x) for x in self.pos_grad.detach().cpu().tolist()],
            "neg_grad": [float(x) for x in self.neg_grad.detach().cpu().tolist()],
            "pos_neg": [float(x) for x in self.pos_neg.detach().cpu().tolist()],
            "w_pos": [float(x) for x in pos_w.tolist()],
            "w_neg": [float(x) for x in neg_w.tolist()],
            "epoch_steps": int(self.epoch_steps),
            "epoch_pos_batches": [int(x) for x in self.epoch_pos_batches.tolist()],
            "epoch_pos_grad_delta": [float(x) for x in self.epoch_pos_grad_delta.tolist()],
            "epoch_neg_grad_delta": [float(x) for x in self.epoch_neg_grad_delta.tolist()],
        }

    def save_json(self, path: Path, epoch: Optional[int] = None) -> None:
        if epoch is not None:
            self.last_saved_epoch = int(epoch)
        payload = self.snapshot_dict(epoch=self.last_saved_epoch)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)

    @classmethod
    def load_json(cls, path: Path, device: Optional[torch.device | str] = None) -> "EQLv2GradientState":
        data = json.loads(path.read_text(encoding="utf-8"))
        state = cls(
            num_classes=int(data["num_classes"]),
            gamma=float(data["gamma"]),
            mu=float(data["mu"]),
            alpha=float(data["alpha"]),
            init_ratio=float(data["init_ratio"]),
            eps=float(data["eps"]),
            device=device,
        )
        state.pos_grad = torch.tensor(data["pos_grad"], dtype=torch.float64, device=state.device)
        state.neg_grad = torch.tensor(data["neg_grad"], dtype=torch.float64, device=state.device)
        state.pos_neg = torch.tensor(data["pos_neg"], dtype=torch.float64, device=state.device)
        state.total_steps = int(data.get("total_steps", 0))
        state.last_saved_epoch = int(data.get("last_saved_epoch", -1))
        return state


def compute_eqlv2_bce_elementwise(
    pred_scores: torch.Tensor,
    target_scores: torch.Tensor,
    bce_fn: nn.BCEWithLogitsLoss,
    eqlv2_state: Optional[EQLv2GradientState],
    balance_enabled: bool = True,
    update_stats: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Compute element-wise EQLv2-balanced BCE loss of shape (B, N_anchors, C).

    When balance_enabled is False (or eqlv2_state is None), returns the EXACT
    unmodified bce_fn(pred_scores, target_scores.to(pred_scores.dtype)) tensor
    with zero state updates for strict bit-for-bit E1 parity.
    """
    dtype = pred_scores.dtype
    y = target_scores.to(dtype)
    bce_raw = bce_fn(pred_scores, y)

    if not balance_enabled or eqlv2_state is None:
        return bce_raw, None

    if eqlv2_state.device != pred_scores.device:
        eqlv2_state.to(pred_scores.device)

    pos_w, neg_w = eqlv2_state.get_weights(dtype=torch.float32, device=pred_scores.device)
    y_f = target_scores.to(dtype=torch.float32)
    weight = pos_w.view(1, 1, -1) * y_f + neg_w.view(1, 1, -1) * (1.0 - y_f)

    # Preserve exact autograd graph through pred_scores; weight is strictly detached.
    out = bce_raw.float() * weight

    if update_stats:
        eqlv2_state.collect_grad(pred_scores.detach(), target_scores.detach(), weight.detach())

    return out, weight.detach()


class C2EQLv2Loss(E1DetectionLoss):
    """
    E1DetectionLoss with ONLY the detector classification BCE replaced by
    EQLv2-style positive/negative gradient balancing.

    Strictly preserves:
        - target_scores_sum normalization
        - hyp.cls gain
        - Box regression loss & hyp.box gain
        - DFL loss & hyp.dfl gain
        - E1 global head BCEWithLogitsLoss, lambda_g, and warmup ramp
    """

    def __init__(
        self,
        model: nn.Module,
        lambda_g: float = 0.1,
        warmup_epochs: float = 3.0,
        eqlv2_state: Optional[EQLv2GradientState] = None,
        balance_enabled: bool = True,
    ):
        super().__init__(model, lambda_g=lambda_g, warmup_epochs=warmup_epochs)
        self.balance_enabled = bool(balance_enabled)
        if eqlv2_state is not None:
            self.eqlv2_state = eqlv2_state.to(self.device)
        elif self.balance_enabled:
            self.eqlv2_state = EQLv2GradientState(num_classes=self.nc, device=self.device)
        else:
            self.eqlv2_state = None

    def get_assigned_targets_and_loss(
        self, preds: dict[str, torch.Tensor], batch: dict[str, Any], **assign_kwargs
    ) -> tuple:
        """Exact mirror of Ultralytics 8.4.189 v8DetectionLoss.get_assigned_targets_and_loss
        with ONLY the classification BCE element-wise weighting replaced by EQLv2."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
            **assign_kwargs,
        )

        # Unchanged E1 normalization
        target_scores_sum = target_scores.sum().clamp_(min=1)  # on the device: no host sync

        # ONLY modified term: detector classification BCE (EQLv2-balanced when enabled)
        update_stats = bool(self.balance_enabled and self.model_ref.training)
        bce_loss, _ = compute_eqlv2_bce_elementwise(
            pred_scores=pred_scores,
            target_scores=target_scores,
            bce_fn=self.bce,
            eqlv2_state=self.eqlv2_state,
            balance_enabled=self.balance_enabled,
            update_stats=update_stats,
        )
        loss[1] = bce_loss.sum() / target_scores_sum  # BCE (normalization unchanged)

        # Bbox loss (unchanged)
        loss[0], loss[2] = self.bbox_loss(
            pred_distri,
            pred_bboxes,
            anchor_points,
            target_bboxes / stride_tensor,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride_tensor,
        )

        # Unchanged E1 loss gains
        loss[0] *= self.hyp.box  # box gain (7.5)
        loss[1] *= self.hyp.cls  # cls gain (0.5)
        loss[2] *= self.hyp.dfl  # dfl gain (1.5)
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )


class C2DetectionValidator(E1DetectionValidator):
    """
    E1DetectionValidator wired to C2EQLv2Loss using the trainer's current
    EQLv2GradientState (strictly read-only during validation; update_stats=False).
    Preserves all Ultralytics detection metrics, NMS, and global-head logging.
    """

    def get_model(self, model=None, trainer=None, **kwargs):
        m = super(E1DetectionValidator, self).get_model(model, trainer, **kwargs)
        self._e1_val_model = m
        self._e1_records = []
        if trainer is not None:
            self._e1_lambda_g = getattr(trainer, "lambda_g", 0.1)
            self._e1_is_final_val = bool(
                trainer.stopper.possible_stop or (trainer.epoch == trainer.epochs - 1)
            )
            if self.training:
                balance_enabled = bool(getattr(trainer, "balance_enabled", True))
                eqlv2_state = getattr(trainer, "eqlv2_state", None)
                m.criterion = C2EQLv2Loss(
                    m,
                    lambda_g=self._e1_lambda_g,
                    eqlv2_state=eqlv2_state,
                    balance_enabled=balance_enabled,
                )
                m.criterion.current_epoch = trainer.epoch
        return m


class C2DetectionTrainer(E1DetectionTrainer):
    """
    Custom DetectionTrainer for C2 = E1 + EQLv2-style gradient balancing.

    Supports:
        - --lambda-g (default 0.1, identical to E1)
        - --eqlv2-gamma (default 12.0, official EQLv2)
        - --eqlv2-mu (default 0.8, official EQLv2)
        - --eqlv2-alpha (default 4.0, official EQLv2)
        - --eqlv2-init-ratio (default 100.0, official EQLv2)
        - --disable-balancing (disables EQLv2 for exact E1 parity Test A)
        - --stop-after-epochs (execution-only early stop keeping full 150-epoch schedule)

    Sidecar state persistence:
        Saves/loads <save_dir>/c2_eqlv2_state.json for exact --resume continuity
        without embedding any custom C2 module inside best.pt / last.pt.
    """

    DIAG_FIELDNAMES: List[str] = [
        "epoch",
        "total_steps",
        "epoch_steps",
        "pos_batches_A",
        "pos_batches_O",
        "pos_grad_delta_A",
        "neg_grad_delta_A",
        "pos_grad_delta_O",
        "neg_grad_delta_O",
        "pos_grad_A",
        "neg_grad_A",
        "ratio_A",
        "w_pos_A",
        "w_neg_A",
        "pos_grad_O",
        "neg_grad_O",
        "ratio_O",
        "w_pos_O",
        "w_neg_O",
    ]

    def __init__(self, cfg=None, overrides=None, _callbacks=None):
        overrides = dict(overrides or {})
        self.balance_enabled = bool(overrides.pop("balance_enabled", True))
        self.eqlv2_gamma = float(overrides.pop("eqlv2_gamma", DEFAULT_EQLV2_GAMMA))
        self.eqlv2_mu = float(overrides.pop("eqlv2_mu", DEFAULT_EQLV2_MU))
        self.eqlv2_alpha = float(overrides.pop("eqlv2_alpha", DEFAULT_EQLV2_ALPHA))
        self.eqlv2_init_ratio = float(overrides.pop("eqlv2_init_ratio", DEFAULT_EQLV2_INIT_RATIO))
        self.eqlv2_eps = float(overrides.pop("eqlv2_eps", DEFAULT_EQLV2_EPS))
        self.stop_after_epochs: Optional[int] = overrides.pop("stop_after_epochs", None)
        if self.stop_after_epochs is not None:
            self.stop_after_epochs = int(self.stop_after_epochs)
            if self.stop_after_epochs <= 0:
                raise ValueError(f"stop_after_epochs must be > 0, got {self.stop_after_epochs}")

        self.eqlv2_state: Optional[EQLv2GradientState] = None
        self._c2_state_loaded_from_resume: bool = False
        super().__init__(cfg=cfg, overrides=overrides, _callbacks=_callbacks)

    @property
    def eqlv2_state_path(self) -> Path:
        return Path(self.save_dir) / "c2_eqlv2_state.json"

    @property
    def eqlv2_diag_csv_path(self) -> Path:
        return Path(self.save_dir) / "c2_eqlv2_diagnostics.csv"

    def _init_or_restore_eqlv2_state(self, device: torch.device, num_classes: int) -> None:
        if not self.balance_enabled:
            self.eqlv2_state = None
            return

        if getattr(self.args, "resume", False) and self.eqlv2_state_path.is_file():
            self.eqlv2_state = EQLv2GradientState.load_json(self.eqlv2_state_path, device=device)
            self._c2_state_loaded_from_resume = True
            snap = self.eqlv2_state.snapshot_dict()
            LOGGER.info(
                f"[C2 EQLv2 Resume] Restored state from {self.eqlv2_state_path} | "
                f"steps={snap['total_steps']} last_epoch={snap['last_saved_epoch']} | "
                f"r=({snap['pos_neg'][0]:.4f}, {snap['pos_neg'][1]:.4f}) | "
                f"w_pos=({snap['w_pos'][0]:.4f}, {snap['w_pos'][1]:.4f}) | "
                f"w_neg=({snap['w_neg'][0]:.4f}, {snap['w_neg'][1]:.4f})"
            )
            return

        if getattr(self.args, "resume", False) and not self.eqlv2_state_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume C2 with EQLv2 enabled: sidecar state file missing: {self.eqlv2_state_path}"
            )

        self.eqlv2_state = EQLv2GradientState(
            num_classes=num_classes,
            gamma=self.eqlv2_gamma,
            mu=self.eqlv2_mu,
            alpha=self.eqlv2_alpha,
            init_ratio=self.eqlv2_init_ratio,
            eps=self.eqlv2_eps,
            device=device,
        )

    def _append_diagnostics_row(self, epoch_1based: int) -> None:
        if not self.balance_enabled or self.eqlv2_state is None or RANK not in {-1, 0}:
            return
        snap = self.eqlv2_state.snapshot_dict(epoch=epoch_1based)
        row = {
            "epoch": epoch_1based,
            "total_steps": snap["total_steps"],
            "epoch_steps": snap["epoch_steps"],
            "pos_batches_A": snap["epoch_pos_batches"][0],
            "pos_batches_O": snap["epoch_pos_batches"][1],
            "pos_grad_delta_A": f"{snap['epoch_pos_grad_delta'][0]:.6f}",
            "neg_grad_delta_A": f"{snap['epoch_neg_grad_delta'][0]:.6f}",
            "pos_grad_delta_O": f"{snap['epoch_pos_grad_delta'][1]:.6f}",
            "neg_grad_delta_O": f"{snap['epoch_neg_grad_delta'][1]:.6f}",
            "pos_grad_A": f"{snap['pos_grad'][0]:.6f}",
            "neg_grad_A": f"{snap['neg_grad'][0]:.6f}",
            "ratio_A": f"{snap['pos_neg'][0]:.6f}",
            "w_pos_A": f"{snap['w_pos'][0]:.6f}",
            "w_neg_A": f"{snap['w_neg'][0]:.6f}",
            "pos_grad_O": f"{snap['pos_grad'][1]:.6f}",
            "neg_grad_O": f"{snap['neg_grad'][1]:.6f}",
            "ratio_O": f"{snap['pos_neg'][1]:.6f}",
            "w_pos_O": f"{snap['w_pos'][1]:.6f}",
            "w_neg_O": f"{snap['w_neg'][1]:.6f}",
        }
        csv_path = self.eqlv2_diag_csv_path
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_path.is_file()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.DIAG_FIELDNAMES)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        LOGGER.info(
            f"[C2 EQLv2 Ep {epoch_1based}] steps={snap['total_steps']} | "
            f"Active: r={snap['pos_neg'][0]:.4f} w+= {snap['w_pos'][0]:.4f} w-= {snap['w_neg'][0]:.4f} | "
            f"Obsolete: r={snap['pos_neg'][1]:.4f} w+= {snap['w_pos'][1]:.4f} w-= {snap['w_neg'][1]:.4f}"
        )

    def save_model(self):
        """Persist sidecar EQLv2 state synchronized with checkpoint, and keep checkpoints standalone."""
        if self.balance_enabled and self.eqlv2_state is not None and RANK in {-1, 0}:
            self.eqlv2_state.save_json(self.eqlv2_state_path, epoch=self.epoch + 1)
        super().save_model()

    def _setup_train(self):
        super(E1DetectionTrainer, self)._setup_train()
        m = unwrap_model(self.model)
        if not m.model[-1]._forward_pre_hooks:
            m.model[-1].register_forward_pre_hook(capture_neck_features_pre_hook)
        if hasattr(self, "ema") and self.ema is not None and not self.ema.ema.model[-1]._forward_pre_hooks:
            self.ema.ema.model[-1].register_forward_pre_hook(capture_neck_features_pre_hook)

        dev = next(m.parameters()).device
        nc = m.model[-1].nc
        self._init_or_restore_eqlv2_state(device=dev, num_classes=nc)
        m.criterion = C2EQLv2Loss(
            m,
            lambda_g=self.lambda_g,
            eqlv2_state=self.eqlv2_state,
            balance_enabled=self.balance_enabled,
        )

    def _do_train(self):
        def _on_epoch_start(trainer):
            m = unwrap_model(trainer.model)
            if isinstance(getattr(m, "criterion", None), C2EQLv2Loss):
                m.criterion.current_epoch = trainer.epoch
            if trainer.eqlv2_state is not None:
                trainer.eqlv2_state.reset_epoch_counters()

        def _on_epoch_end(trainer):
            epoch_1based = trainer.epoch + 1
            if trainer.balance_enabled and trainer.eqlv2_state is not None and RANK in {-1, 0}:
                trainer._append_diagnostics_row(epoch_1based)
                trainer.eqlv2_state.save_json(trainer.eqlv2_state_path, epoch=epoch_1based)
            if trainer.stop_after_epochs is not None and epoch_1based >= trainer.stop_after_epochs:
                LOGGER.info(
                    f"[C2 Execution Stop] --stop-after-epochs={trainer.stop_after_epochs} reached "
                    f"(configured schedule epochs={trainer.epochs} preserved). Stopping."
                )
                trainer.stop = True

        self.add_callback("on_train_epoch_start", _on_epoch_start)
        self.add_callback("on_train_epoch_end", _on_epoch_end)
        super(E1DetectionTrainer, self)._do_train()

    def get_validator(self):
        self.loss_names = ("box", "cls", "dfl", "global_bce")
        return C2DetectionValidator(
            self.test_loader, save_dir=self.save_dir, args=self.args, _callbacks=self.callbacks
        )
