"""
Synthetic Unit & Gradient-Flow Tests for E2 (No Training).
==========================================================

Covers Section 13 Tests A (Synthetic JS), B (Synthetic Noisy-OR), and C (Gradient Flow).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
from ultralytics import YOLO

YOLO_E2_DIR = Path(__file__).resolve().parent
YOLO_E1_DIR = YOLO_E2_DIR.parent / "e1"
for p in (str(YOLO_E2_DIR), str(YOLO_E1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e1_global_head import capture_neck_features_pre_hook  # noqa: E402
from e2_consistency import bernoulli_js_consistency_loss, differentiable_noisy_or_topk  # noqa: E402


def test_a_synthetic_js() -> None:
    # 1. Identical inputs -> 0
    p_same = torch.tensor([[0.2, 0.8], [0.05, 0.95]], dtype=torch.float32, requires_grad=True)
    q_same = p_same.detach().clone().requires_grad_(True)
    loss_same = bernoulli_js_consistency_loss(p_same, q_same)
    assert torch.isfinite(loss_same) and loss_same.item() < 1e-6, f"Expected 0, got {loss_same.item()}"

    # 2. Different inputs -> > 0, symmetry, gradients through both p and q
    p = torch.tensor([[0.85, 0.15], [0.30, 0.70]], dtype=torch.float32, requires_grad=True)
    q = torch.tensor([[0.25, 0.65], [0.60, 0.10]], dtype=torch.float32, requires_grad=True)
    js_pq = bernoulli_js_consistency_loss(p, q)
    js_qp = bernoulli_js_consistency_loss(q, p)
    assert js_pq.item() > 0.0
    assert abs(js_pq.item() - js_qp.item()) < 1e-6, f"Asymmetry: {js_pq.item()} vs {js_qp.item()}"
    assert js_pq.item() <= 2.0 * math.log(2.0) + 1e-6

    js_pq.backward()
    assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
    assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum().item() > 0

    # 3. Boundary probabilities 0 and 1 -> bounded by 2 * ln(2) (sum over 2 classes) and finite gradients
    p_ext = torch.tensor([[0.0, 1.0]], dtype=torch.float32, requires_grad=True)
    q_ext = torch.tensor([[1.0, 0.0]], dtype=torch.float32, requires_grad=True)
    js_ext = bernoulli_js_consistency_loss(p_ext, q_ext)
    assert torch.isfinite(js_ext)
    assert abs(js_ext.item() - 2.0 * math.log(2.0)) < 1e-4, f"Expected ~{2*math.log(2):.6f}, got {js_ext.item()}"
    js_ext.backward()
    assert torch.isfinite(p_ext.grad).all() and torch.isfinite(q_ext.grad).all()
    print(f"[PASS] Test A (Synthetic JS): js_same={loss_same.item():.2e}, js_pq={js_pq.item():.6f}, js_ext={js_ext.item():.6f} (2*ln2={2*math.log(2):.6f})")


def test_b_synthetic_noisy_or() -> None:
    torch.manual_seed(42)
    probs_f64 = torch.rand((3, 2, 100), dtype=torch.float64) * 0.9
    probs_f32 = probs_f64.float().detach().requires_grad_(True)

    # K = 1 equals max
    q1 = differentiable_noisy_or_topk(probs_f32, k=1)
    max_expected = probs_f32.max(dim=-1).values
    assert torch.allclose(q1, max_expected, atol=1e-6), "K=1 did not match max"

    # K = 3 and K = 5 agree with float64 direct product
    for k in (3, 5):
        qk = differentiable_noisy_or_topk(probs_f32, k=k)
        assert torch.isfinite(qk).all() and (qk >= 0.0).all() and (qk <= 1.0).all()
        topk_64 = torch.topk(probs_f64, k=k, dim=-1).values
        direct_64 = 1.0 - torch.prod(1.0 - topk_64, dim=-1)
        max_err = (qk.double() - direct_64).abs().max().item()
        assert max_err < 1e-5, f"K={k} float64 mismatch: max_err={max_err}"

    q5 = differentiable_noisy_or_topk(probs_f32, k=5)
    q5.sum().backward()
    assert probs_f32.grad is not None and torch.isfinite(probs_f32.grad).all()
    nonzero_count = int((probs_f32.grad.abs() > 0).sum().item())
    assert nonzero_count == 3 * 2 * 5, f"Expected 30 non-zero grads, got {nonzero_count}"
    print(f"[PASS] Test B (Synthetic Noisy-OR): K=1/3/5 match float64 direct product, nonzero_grads={nonzero_count}/600")


def test_c_gradient_flow() -> None:
    from ultralytics.nn.tasks import DetectionModel

    model = DetectionModel("yolov8s.yaml", nc=2, verbose=False)
    model.train()
    with torch.random.fork_rng():
        model.global_head = nn.Linear(896, 2)
    detect_mod = model.model[-1]
    detect_mod.register_forward_pre_hook(capture_neck_features_pre_hook)

    x = torch.randn(2, 3, 512, 512, dtype=torch.float32)
    preds = model(x)
    pooled = detect_mod._e1_pooled_feat
    assert pooled is not None and pooled.shape == (2, 896)
    raw_scores = preds["scores"]
    assert raw_scores.shape == (2, 2, 5376)

    local_probs = torch.sigmoid(raw_scores.float())
    q = differentiable_noisy_or_topk(local_probs, k=5)
    p = torch.sigmoid(model.global_head(pooled.float()))
    l_ec = bernoulli_js_consistency_loss(p, q)
    l_ec.backward()

    gh_w_grad = model.global_head.weight.grad
    gh_b_grad = model.global_head.bias.grad
    assert gh_w_grad is not None and torch.isfinite(gh_w_grad).all() and gh_w_grad.abs().sum().item() > 0
    assert gh_b_grad is not None and torch.isfinite(gh_b_grad).all() and gh_b_grad.abs().sum().item() > 0

    cls_branch_grads = [
        p_.grad.abs().sum().item()
        for name, p_ in detect_mod.cv3.named_parameters()
        if p_.grad is not None and torch.isfinite(p_.grad).all()
    ]
    assert len(cls_branch_grads) > 0 and sum(cls_branch_grads) > 0, "No gradients reached Detect.cv3 class branch!"
    print(
        f"[PASS] Test C (Gradient Flow on L_EC alone): L_EC={l_ec.item():.6f}, "
        f"global_head.w_grad_sum={gh_w_grad.abs().sum().item():.4e}, "
        f"Detect.cv3_grad_sum={sum(cls_branch_grads):.4e} ({len(cls_branch_grads)} tensors)"
    )


if __name__ == "__main__":
    test_a_synthetic_js()
    test_b_synthetic_noisy_or()
    test_c_gradient_flow()
    print("ALL SYNTHETIC UNIT TESTS PASSED.")
