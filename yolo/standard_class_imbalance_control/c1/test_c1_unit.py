"""
Synthetic Unit Tests for C1 (Class Weights, CB-Focal BCE, and Unchanged Losses).
================================================================================

Covers Section 8 Tests A (Class Weights), B (Loss Tests), and C (Unchanged Losses).
Never accesses the test split and never starts training.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
from ultralytics.nn.tasks import DetectionModel

YOLO_C1_DIR = Path(__file__).resolve().parent
YOLO_DIR = YOLO_C1_DIR.parent.parent
YOLO_E1_DIR = YOLO_DIR / "e1"
for p in (str(YOLO_C1_DIR), str(YOLO_E1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from c1_loss import (  # noqa: E402
    C1DetectionLoss,
    compute_cb_focal_bce_elementwise,
    compute_effective_number_weights,
    count_train_boxes,
)
from e1_global_head import E1DetectionLoss, capture_neck_features_pre_hook  # noqa: E402


def test_a_class_weights() -> None:
    counts = count_train_boxes(YOLO_DIR / "dataset" / "labels" / "train", num_classes=2)
    assert counts[0] == 657 and counts[1] == 180, f"Unexpected counts: {counts}"
    raw, norm = compute_effective_number_weights(counts, beta=0.999)
    assert abs((norm[0] + norm[1]) - 2.0) < 1e-12
    assert norm[1] > norm[0]
    print(f"[PASS] Test A (Class Weights): n_k={counts}, w_norm={{0: {norm[0]:.6f}, 1: {norm[1]:.6f}}}, sum={norm[0]+norm[1]:.12f}")


def test_b_loss_tests() -> None:
    torch.manual_seed(42)
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")
    logits = torch.randn(4, 100, 2, dtype=torch.float32, requires_grad=True)
    hard_y = torch.randint(0, 2, (4, 100, 2)).float()
    soft_y = torch.rand(4, 100, 2)

    # 1. gamma=0, no weights -> exact original BCE
    c1_dis = compute_cb_focal_bce_elementwise(logits, soft_y, bce_fn, class_weights=None, gamma=0.0)
    orig = bce_fn(logits, soft_y)
    max_diff = (c1_dis - orig).abs().max().item()
    assert max_diff == 0.0, f"Expected 0.0 diff, got {max_diff}"

    # 2. gamma=2, hard targets -> textbook weighted focal loss -w_k * (1 - p_t)^gamma * log(p_t)
    w = torch.tensor([0.50978149, 1.49021851], dtype=torch.float32)
    c1_hard = compute_cb_focal_bce_elementwise(logits, hard_y, bce_fn, class_weights=w, gamma=2.0)
    p = torch.sigmoid(logits)
    p_t = torch.where(hard_y == 1.0, p, 1.0 - p)
    textbook = -w.view(1, 1, 2) * (1.0 - p_t).pow(2.0) * torch.log(p_t.clamp(min=1e-12))
    max_tb_diff = (c1_hard - textbook).abs().max().item()
    assert max_tb_diff < 1e-5, f"Textbook focal mismatch: {max_tb_diff}"

    # 3. Soft targets finite & gradients finite/non-zero
    c1_soft = compute_cb_focal_bce_elementwise(logits, soft_y, bce_fn, class_weights=w, gamma=2.0)
    assert torch.isfinite(c1_soft).all()
    c1_soft.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all() and logits.grad.abs().sum().item() > 0

    # 4. Obsolete class receives larger weight on identical inputs
    same_logits = torch.zeros(1, 10, 2)
    same_y = torch.full((1, 10, 2), 0.8)
    elem = compute_cb_focal_bce_elementwise(same_logits, same_y, bce_fn, class_weights=w, gamma=2.0)
    ratio = (elem[0, 0, 1] / elem[0, 0, 0]).item()
    expected_ratio = float((w[1] / w[0]).item())
    assert abs(ratio - expected_ratio) < 1e-5
    print(f"[PASS] Test B (Loss Tests): disabled_max_diff={max_diff:.2e}, textbook_max_diff={max_tb_diff:.2e}, obs/act_ratio={ratio:.4f}")


def test_c_unchanged_losses() -> None:
    torch.manual_seed(42)
    model = DetectionModel("yolov8s.yaml", nc=2, verbose=False)
    model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    model.train()
    with torch.random.fork_rng():
        model.global_head = nn.Linear(896, 2)
    model.model[-1].register_forward_pre_hook(capture_neck_features_pre_hook)

    x = torch.randn(2, 3, 512, 512)
    batch = {
        "img": x,
        "batch_idx": torch.tensor([0, 1], dtype=torch.float32),
        "cls": torch.tensor([[0.0], [1.0]], dtype=torch.float32),
        "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.4, 0.3, 0.15, 0.15]], dtype=torch.float32),
    }

    e1_loss = E1DetectionLoss(model, lambda_g=0.1)
    c1_loss = C1DetectionLoss(
        model,
        lambda_g=0.1,
        cb_weights=torch.tensor([0.50978149, 1.49021851]),
        gamma=2.0,
    )
    e1_loss.current_epoch = 5
    c1_loss.current_epoch = 5

    preds = model(x)
    pooled_copy = model.model[-1]._e1_pooled_feat.detach().clone()
    _, d_e1 = e1_loss.loss(preds, batch)
    model.model[-1]._e1_pooled_feat = pooled_copy
    _, d_c1 = c1_loss.loss(preds, batch)

    box_diff = abs(float(d_e1["box_loss"].item() - d_c1["box_loss"].item()))
    dfl_diff = abs(float(d_e1["dfl_loss"].item() - d_c1["dfl_loss"].item()))
    gbce_diff = abs(float(d_e1["global_bce"].item() - d_c1["global_bce"].item()))
    cls_diff = abs(float(d_e1["cls_loss"].item() - d_c1["cls_loss"].item()))
    assert box_diff == 0.0 and dfl_diff == 0.0 and gbce_diff == 0.0
    assert cls_diff > 0.0
    print(f"[PASS] Test C (Unchanged Losses): box_diff={box_diff}, dfl_diff={dfl_diff}, global_bce_diff={gbce_diff}, cls_diff={cls_diff:.6f}")


if __name__ == "__main__":
    test_a_class_weights()
    test_b_loss_tests()
    test_c_unchanged_losses()
    print("ALL C1 SYNTHETIC UNIT TESTS PASSED.")
