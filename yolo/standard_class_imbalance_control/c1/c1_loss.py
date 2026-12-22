"""
C1: E1 + Class-Balanced Focal Loss Extensions for YOLOv8s.
==========================================================

Modifies ONLY the detector classification loss inside v8DetectionLoss using:
  1. Effective-number class weights from TRAINING boxes only:
       w_k_raw = (1 - beta) / (1 - beta ** n_k)
       w_k     = 2 * w_k_raw / (w_0_raw + w_1_raw)   (sum_k w_k = 2)
  2. Generalized focal factor for TaskAlignedAssigner soft targets y in [0, 1]:
       |y - p| ** gamma    (reduces to (1 - p_t) ** gamma for hard y in {0, 1})
  3. Element-wise weighting over ALL anchor/class elements (positive & negative),
     preserving exact original YOLO sum reduction, / target_scores_sum, and * hyp.cls.

Box loss, DFL loss, E1 global BCE, lambda_G=0.1, global-loss ramp, and all
other components remain identical to E1. No consistency loss, Noisy-OR, or PDAR.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn

YOLO_C1_DIR = Path(__file__).resolve().parent
YOLO_DIR = YOLO_C1_DIR.parent.parent
YOLO_E1_DIR = YOLO_DIR / "e1"
if str(YOLO_E1_DIR) not in sys.path:
    sys.path.insert(0, str(YOLO_E1_DIR))

from e1_global_head import (  # noqa: E402
    E1DetectionLoss,
    E1DetectionTrainer,
    E1DetectionValidator,
    capture_neck_features_pre_hook,
)
from ultralytics.utils.tal import make_anchors  # noqa: E402
from ultralytics.utils.torch_utils import unwrap_model  # noqa: E402


def count_train_boxes(train_label_dir: Path, num_classes: int = 2) -> Dict[int, int]:
    """Count annotated bounding boxes per class strictly from TRAINING label files."""
    if not train_label_dir.is_dir():
        raise FileNotFoundError(f"Training label directory not found: {train_label_dir}")
    counts = {k: 0 for k in range(num_classes)}
    for lbl_file in sorted(train_label_dir.glob("*.txt")):
        content = lbl_file.read_text(encoding="utf-8").strip()
        if not content:
            continue
        for line in content.splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                raise ValueError(f"Malformed annotation line in {lbl_file}: {line!r}")
            cls_id = int(float(parts[0]))
            if cls_id not in counts:
                raise ValueError(f"Unexpected class id {cls_id} in {lbl_file}")
            counts[cls_id] += 1
    return counts


def compute_effective_number_weights(
    counts: Dict[int, int],
    beta: float = 0.999,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """
    Compute raw and sum-to-C normalized effective-number weights:
        w_k_raw = (1 - beta) / (1 - beta ** n_k)
        w_k     = C * w_k_raw / sum_j w_j_raw
    """
    if not (0.0 < beta < 1.0):
        raise ValueError(f"beta must be in (0, 1), got {beta}.")
    num_classes = len(counts)
    raw = {}
    for k, n_k in sorted(counts.items()):
        if n_k <= 0:
            raise ValueError(f"Class {k} has non-positive box count: {n_k}")
        raw[k] = (1.0 - beta) / (1.0 - (beta ** n_k))
    total_raw = sum(raw.values())
    norm = {k: (float(num_classes) * v / total_raw) for k, v in raw.items()}
    return raw, norm


def compute_cb_focal_bce_elementwise(
    pred_scores: torch.Tensor,
    target_scores: torch.Tensor,
    bce_fn: nn.BCEWithLogitsLoss,
    class_weights: torch.Tensor | None = None,
    gamma: float = 2.0,
) -> torch.Tensor:
    """
    Compute element-wise Class-Balanced Generalized Focal BCE of shape (B, N_anchors, C).

    When class_weights is None and gamma == 0.0, returns the exact unmodified
    bce_fn(pred_scores, target_scores.to(pred_scores.dtype)) tensor for strict E1 parity.
    """
    dtype = pred_scores.dtype
    y = target_scores.to(dtype)
    bce_raw = bce_fn(pred_scores, y)

    if class_weights is None and gamma == 0.0:
        return bce_raw

    out = bce_raw.float()
    if gamma != 0.0:
        probs = torch.sigmoid(pred_scores.float())
        focal_factor = torch.abs(y.float() - probs).pow(gamma)
        out = out * focal_factor
    if class_weights is not None:
        cw = class_weights.to(device=out.device, dtype=torch.float32).view(1, 1, -1)
        out = out * cw
    return out


class C1DetectionLoss(E1DetectionLoss):
    """
    E1DetectionLoss with ONLY the detector classification loss replaced by
    Class-Balanced Generalized Focal BCE (original sum / target_scores_sum * hyp.cls preserved).
    """

    def __init__(
        self,
        model: nn.Module,
        lambda_g: float = 0.1,
        warmup_epochs: float = 3.0,
        cb_weights: torch.Tensor | None = None,
        gamma: float = 2.0,
    ):
        super().__init__(model, lambda_g=lambda_g, warmup_epochs=warmup_epochs)
        self.gamma = float(gamma)
        self.cb_weights = cb_weights.to(self.device).float().view(1, 1, -1) if cb_weights is not None else None
        # Detached logging accumulators (zero impact on optimization or gradients)
        self._log_cls_a_sum: float = 0.0
        self._log_cls_o_sum: float = 0.0
        self._log_cls_batches: int = 0

    def reset_epoch_cls_log(self) -> None:
        self._log_cls_a_sum = 0.0
        self._log_cls_o_sum = 0.0
        self._log_cls_batches = 0

    def get_epoch_cls_means(self) -> Tuple[float, float]:
        if self._log_cls_batches == 0:
            return 0.0, 0.0
        return (self._log_cls_a_sum / self._log_cls_batches, self._log_cls_o_sum / self._log_cls_batches)

    def get_assigned_targets_and_loss(
        self, preds: dict[str, torch.Tensor], batch: dict, **assign_kwargs
    ) -> tuple:
        """Exact v8DetectionLoss logic with ONLY line 464-466 replaced by C1 CB-Focal BCE."""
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

        target_scores_sum = target_scores.sum().clamp_(min=1)  # on the device: no host sync

        # C1 classification loss (exact original reduction: .sum() / target_scores_sum)
        bce_loss = compute_cb_focal_bce_elementwise(
            pred_scores=pred_scores,
            target_scores=target_scores,
            bce_fn=self.bce,
            class_weights=self.cb_weights,
            gamma=self.gamma,
        )
        if self.model_ref.training:
            with torch.no_grad():
                self._log_cls_a_sum += float(bce_loss[..., 0].detach().mean().item())
                self._log_cls_o_sum += float(bce_loss[..., 1].detach().mean().item())
                self._log_cls_batches += 1

        loss[1] = bce_loss.sum() / target_scores_sum  # BCE (CB-Focal when enabled)

        # Box and DFL losses: UNCHANGED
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

        loss[0] *= self.hyp.box  # box gain (unchanged)
        loss[1] *= self.hyp.cls  # cls gain (unchanged)
        loss[2] *= self.hyp.dfl  # dfl gain (unchanged)
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )


class C1DetectionValidator(E1DetectionValidator):
    """Sets C1DetectionLoss on the validation model so val/cls_loss uses the same C1 criterion."""

    def get_model(self, model=None, trainer=None, **kwargs):
        m = super().get_model(model, trainer, **kwargs)
        if trainer is not None and self.training:
            m.criterion = C1DetectionLoss(
                m,
                lambda_g=getattr(trainer, "lambda_g", 0.1),
                cb_weights=getattr(trainer, "cb_weights_tensor", None),
                gamma=getattr(trainer, "gamma", 2.0),
            )
            m.criterion.current_epoch = trainer.epoch
        return m


class C1DetectionTrainer(E1DetectionTrainer):
    """
    Custom DetectionTrainer for C1 that inherits E1's exact architecture, RNG/fork_rng
    initialization, save_model() pre-hook clearing, and wires C1DetectionLoss.
    """

    def __init__(self, cfg=None, overrides=None, _callbacks=None):
        overrides = dict(overrides or {})
        self.beta = float(overrides.pop("beta", 0.999))
        self.gamma = float(overrides.pop("gamma", 2.0))
        self.no_class_weights = bool(overrides.pop("no_class_weights", False))
        cw_list = overrides.pop("cb_weights_list", None)
        self.cb_weights_tensor = (
            torch.tensor(cw_list, dtype=torch.float32) if (cw_list is not None and not self.no_class_weights) else None
        )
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
        m.criterion = C1DetectionLoss(
            m,
            lambda_g=self.lambda_g,
            cb_weights=self.cb_weights_tensor,
            gamma=self.gamma,
        )
        w_a = float(self.cb_weights_tensor[0].item()) if self.cb_weights_tensor is not None else 1.0
        w_o = float(self.cb_weights_tensor[1].item()) if self.cb_weights_tensor is not None else 1.0
        print(
            f"[C1 LOSS CONFIG] beta={self.beta}, gamma={self.gamma}, "
            f"no_class_weights={self.no_class_weights}, w_active={w_a:.6f}, w_obsolete={w_o:.6f}, lambda_g={self.lambda_g}"
        )

    def _do_train(self):
        def _on_epoch_start_reset(trainer):
            m = unwrap_model(trainer.model)
            if isinstance(getattr(m, "criterion", None), C1DetectionLoss):
                m.criterion.reset_epoch_cls_log()

        def _on_epoch_end_log_and_stop(trainer):
            m = unwrap_model(trainer.model)
            if isinstance(getattr(m, "criterion", None), C1DetectionLoss):
                mean_a, mean_o = m.criterion.get_epoch_cls_means()
                w_a = float(trainer.cb_weights_tensor[0].item()) if trainer.cb_weights_tensor is not None else 1.0
                w_o = float(trainer.cb_weights_tensor[1].item()) if trainer.cb_weights_tensor is not None else 1.0
                ep_num = trainer.epoch + 1
                print(
                    f"[C1 Epoch {ep_num}] w_active={w_a:.6f}, w_obsolete={w_o:.6f}, "
                    f"mean_focal_bce_active={mean_a:.6f}, mean_focal_bce_obsolete={mean_o:.6f}"
                )
                if trainer.save_dir is not None:
                    log_csv = Path(trainer.save_dir) / "c1_class_loss_log.csv"
                    write_hdr = not log_csv.exists()
                    with open(log_csv, "a", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        if write_hdr:
                            writer.writerow(["epoch", "w_active", "w_obsolete", "mean_focal_bce_active", "mean_focal_bce_obsolete"])
                        writer.writerow([ep_num, f"{w_a:.6f}", f"{w_o:.6f}", f"{mean_a:.8f}", f"{mean_o:.8f}"])

            if trainer.stop_after_epochs is not None and (trainer.epoch + 1) >= trainer.stop_after_epochs:
                trainer.stop = True

        self.add_callback("on_train_epoch_start", _on_epoch_start_reset)
        self.add_callback("on_train_epoch_end", _on_epoch_end_log_and_stop)
        super()._do_train()

    def get_validator(self):
        self.loss_names = ("box", "cls", "dfl", "global_bce")
        return C1DetectionValidator(
            self.test_loader, save_dir=self.save_dir, args=self.args, _callbacks=self.callbacks
        )
