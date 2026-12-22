r"""
Synthetic Unit & Invariant Tests for C2 (E1 + EQLv2-Style Gradient Balancing).
==============================================================================

Covers:
    - Test B: Synthetic positive/negative gradient behaviour, class independence,
              mapping function monotonicity, and cumulative state updates.
    - Test C: Numerical stability (no Active+, no Obsolete+, neither+, tiny stats,
              initial iterations, extreme ratios, extreme class imbalance).
    - Test D: Unchanged E1 loss components (box, DFL, global BCE, target_scores_sum,
              hyp.cls gain) and exact disabled-balancing equivalence.
    - Test E: Initialization & configuration parity (scratch yolov8s.yaml,
              pretrained=False, no C1/E2 dependency, no frozen layers, train+val
              data isolation).
    - Test F (unit part): EQLv2GradientState JSON round-trip persistence.

Run via:
    $env:YOLO_CONFIG_DIR = "$PWD\.cache\ultralytics"
    C:\Users\kunwa\Desktop\IEEE RESEARCH\.venv\Scripts\python.exe yolo\standard_class_imbalance_control\c2\test_c2_unit.py
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO

YOLO_C2_DIR = Path(__file__).resolve().parent
YOLO_DIR = YOLO_C2_DIR.parent.parent
YOLO_E1_DIR = YOLO_DIR / "e1"
for p in (str(YOLO_C2_DIR), str(YOLO_E1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from c2_loss import (  # noqa: E402
    C2EQLv2Loss,
    DEFAULT_EQLV2_ALPHA,
    DEFAULT_EQLV2_EPS,
    DEFAULT_EQLV2_GAMMA,
    DEFAULT_EQLV2_INIT_RATIO,
    DEFAULT_EQLV2_MU,
    EQLv2GradientState,
    compute_eqlv2_bce_elementwise,
)
from e1_global_head import E1DetectionLoss, capture_neck_features_pre_hook  # noqa: E402
from train_c2 import build_train_kwargs, run_train_val_preflight_check  # noqa: E402
from train_e1 import verify_args_against_e0  # noqa: E402


def test_b_gradient_behavior() -> None:
    """Test B: Verify EQLv2 mapping, pos/neg weights, class independence, and stat updates."""
    print("[Test B] EQLv2 synthetic gradient behaviour...")
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")

    # 1. Initial ratio = 100.0 => neg_w == 1.0, pos_w == 1.0 (to float64 precision)
    state = EQLv2GradientState(num_classes=2)
    pos_w, neg_w = state.get_weights(dtype=torch.float64)
    assert torch.allclose(neg_w, torch.ones(2, dtype=torch.float64), atol=1e-12), f"Bad init neg_w: {neg_w}"
    assert torch.allclose(pos_w, torch.ones(2, dtype=torch.float64), atol=1e-12), f"Bad init pos_w: {pos_w}"

    # 2. Manual ratio check: class 0 balanced/high (r=2.0), class 1 severely suppressed (r=0.1)
    state.pos_neg = torch.tensor([2.0, 0.1], dtype=torch.float64)
    pos_w, neg_w = state.get_weights(dtype=torch.float64)
    exp_neg_0 = 1.0 / (1.0 + math.exp(-DEFAULT_EQLV2_GAMMA * (2.0 - DEFAULT_EQLV2_MU)))
    exp_neg_1 = 1.0 / (1.0 + math.exp(-DEFAULT_EQLV2_GAMMA * (0.1 - DEFAULT_EQLV2_MU)))
    exp_pos_0 = 1.0 + DEFAULT_EQLV2_ALPHA * (1.0 - exp_neg_0)
    exp_pos_1 = 1.0 + DEFAULT_EQLV2_ALPHA * (1.0 - exp_neg_1)
    assert math.isclose(neg_w[0].item(), exp_neg_0, rel_tol=1e-12)
    assert math.isclose(neg_w[1].item(), exp_neg_1, rel_tol=1e-12)
    assert math.isclose(pos_w[0].item(), exp_pos_0, rel_tol=1e-12)
    assert math.isclose(pos_w[1].item(), exp_pos_1, rel_tol=1e-12)
    # Rare/suppressed class 1 gets MUCH smaller neg_w and MUCH larger pos_w than class 0
    assert neg_w[1] < 0.01 < 0.99 < neg_w[0]
    assert pos_w[1] > 4.9 and pos_w[0] < 1.01

    # 3. Verify actual autograd logit gradients scale by exact (pos_w, neg_w) independently per class
    logits = torch.tensor([[[0.5, -0.5], [1.0, 1.0]]], requires_grad=True)  # (1, 2, 2)
    targets = torch.tensor([[[1.0, 0.0], [0.0, 0.8]]])  # anchor 0: A+, O-; anchor 1: A-, O soft+
    out_bal, weight = compute_eqlv2_bce_elementwise(
        logits, targets, bce_fn, state, balance_enabled=True, update_stats=False
    )
    out_raw = bce_fn(logits, targets)
    g_bal = torch.autograd.grad(out_bal.sum(), logits, retain_graph=True)[0]
    g_raw = torch.autograd.grad(out_raw.sum(), logits)[0]
    # Check exact ratio g_bal / g_raw == weight element-wise
    ratio = g_bal / g_raw
    assert torch.allclose(ratio, weight, atol=1e-5, rtol=1e-5), f"Grad ratio mismatch:\n{ratio}\nvs\n{weight}"
    # Check exact anchor-wise values
    assert math.isclose(weight[0, 0, 0].item(), exp_pos_0, rel_tol=1e-5)
    assert math.isclose(weight[0, 0, 1].item(), exp_neg_1, rel_tol=1e-5)
    assert math.isclose(weight[0, 1, 0].item(), exp_neg_0, rel_tol=1e-5)
    exp_soft_1 = exp_pos_1 * 0.8 + exp_neg_1 * 0.2
    assert math.isclose(weight[0, 1, 1].item(), exp_soft_1, rel_tol=1e-5)

    # 4. Class independence during stats update: only class 0 has gradient change when class 1 is zero-delta
    state2 = EQLv2GradientState(num_classes=2)
    z = torch.tensor([[[0.0, -50.0]]])  # class 1 prob ~0, target 0 -> ~0 grad
    y = torch.tensor([[[1.0, 0.0]]])
    pg0_before, ng0_before = state2.pos_grad[0].item(), state2.neg_grad[0].item()
    pg1_before, ng1_before = state2.pos_grad[1].item(), state2.neg_grad[1].item()
    _, _ = compute_eqlv2_bce_elementwise(z, y, bce_fn, state2, balance_enabled=True, update_stats=True)
    # Class 0 accumulated exact 0.5 pos_grad, 0.0 neg_grad
    assert math.isclose(state2.pos_grad[0].item() - pg0_before, 0.5, rel_tol=1e-6)
    assert math.isclose(state2.neg_grad[0].item() - ng0_before, 0.0, abs_tol=1e-12)
    assert math.isclose(state2.pos_grad[1].item() - pg1_before, 0.0, abs_tol=1e-12)
    assert state2.neg_grad[1].item() - ng1_before < 1e-12
    assert state2.total_steps == 1
    assert state2.epoch_pos_batches[0].item() == 1
    assert state2.epoch_pos_batches[1].item() == 0

    # 5. Disabled balancing returns EXACT unmodified tensor and does NOT mutate state
    state3 = EQLv2GradientState(num_classes=2)
    out_dis, w_dis = compute_eqlv2_bce_elementwise(
        logits, targets, bce_fn, state3, balance_enabled=False, update_stats=True
    )
    assert w_dis is None
    assert torch.equal(out_dis, out_raw)
    assert state3.total_steps == 0
    print("  [PASS] Test B")


def test_c_numerical_stability() -> None:
    """Test C: Edge cases with empty classes, extreme logits/ratios, tiny stats, and class imbalance."""
    print("[Test C] Numerical stability across edge cases...")
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")

    scenarios = [
        ("No Active+", torch.randn(4, 128, 2), torch.cat([torch.zeros(4, 128, 1), (torch.rand(4, 128, 1) > 0.95).float()], dim=2)),
        ("No Obsolete+", torch.randn(4, 128, 2), torch.cat([(torch.rand(4, 128, 1) > 0.90).float(), torch.zeros(4, 128, 1)], dim=2)),
        ("No positives at all (healthy batch)", torch.randn(4, 128, 2), torch.zeros(4, 128, 2)),
        ("Extreme logits (+80/-80)", torch.tensor([[[80.0, -80.0], [-80.0, 80.0]]]), torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])),
        ("Zero gradients (prob == target degenerate)", torch.tensor([[[-100.0, -100.0]]]), torch.tensor([[[0.0, 0.0]]])),
        ("Huge imbalance (1000 Active vs 1 Obsolete)", torch.randn(2, 1001, 2), torch.cat([
            torch.cat([torch.ones(2, 1000, 1), torch.zeros(2, 1, 1)], dim=1),
            torch.cat([torch.zeros(2, 1000, 1), torch.ones(2, 1, 1)], dim=1),
        ], dim=2)),
    ]

    for name, z, y in scenarios:
        st = EQLv2GradientState(num_classes=2)
        z = z.clone().requires_grad_(True)
        out, w = compute_eqlv2_bce_elementwise(z, y, bce_fn, st, balance_enabled=True, update_stats=True)
        loss = out.sum() / y.sum().clamp(min=1.0)
        assert torch.isfinite(loss), f"Non-finite loss in {name}: {loss}"
        assert torch.isfinite(w).all(), f"Non-finite weight in {name}"
        loss.backward()
        assert torch.isfinite(z.grad).all(), f"Non-finite grad in {name}"
        assert torch.isfinite(st.pos_grad).all() and torch.isfinite(st.neg_grad).all() and torch.isfinite(st.pos_neg).all()
        pos_w, neg_w = st.get_weights()
        assert torch.isfinite(pos_w).all() and torch.isfinite(neg_w).all()

    # Tiny stats / extreme negative and positive ratios
    st_tiny = EQLv2GradientState(num_classes=2)
    for r_vals in [(-1e6, 1e6), (0.0, 1e-30), (1e-12, 1e12)]:
        st_tiny.pos_neg = torch.tensor(r_vals, dtype=torch.float64)
        pw, nw = st_tiny.get_weights(dtype=torch.float32)
        assert torch.isfinite(pw).all() and torch.isfinite(nw).all(), f"Non-finite weights for ratio {r_vals}"
        assert (nw >= 0.0).all() and (nw <= 1.0).all()
        assert (pw >= 1.0).all() and (pw <= 1.0 + DEFAULT_EQLV2_ALPHA).all()

    # Verify consecutive healthy-only batches followed by a rare Obsolete+ batch recover smoothly
    st_seq = EQLv2GradientState(num_classes=2)
    for _ in range(10):
        compute_eqlv2_bce_elementwise(torch.zeros(4, 100, 2), torch.zeros(4, 100, 2), bce_fn, st_seq, True, True)
    pw_before, nw_before = st_seq.get_weights()
    assert nw_before[1].item() < 1e-3 and pw_before[1].item() > 4.99
    # Introduce one Obsolete+ anchor
    y_obs = torch.zeros(1, 100, 2)
    y_obs[0, 0, 1] = 1.0
    compute_eqlv2_bce_elementwise(torch.zeros(1, 100, 2), y_obs, bce_fn, st_seq, True, True)
    assert torch.isfinite(st_seq.pos_neg).all()
    assert st_seq.pos_neg[1].item() > 0.0
    print(f"  [PASS] Test C (post-10-healthy-batches w_neg={nw_before[1].item():.2e}, w_pos={pw_before[1].item():.4f}, "
          f"after-1-Obs+ r_O={st_seq.pos_neg[1].item():.4f})")


def _build_synthetic_e1_model_and_batch(seed: int = 42):
    from ultralytics.nn.tasks import DetectionModel
    torch.manual_seed(seed)
    model = DetectionModel("yolov8s.yaml", ch=3, nc=2, verbose=False)
    model.args = type("Args", (), {"box": 7.5, "cls": 0.5, "dfl": 1.5})()
    with torch.random.fork_rng():
        model.global_head = nn.Linear(896, 2)
    model.model[-1].register_forward_pre_hook(capture_neck_features_pre_hook)
    model.train()

    imgs = torch.rand(2, 3, 512, 512)
    batch = {
        "img": imgs,
        "batch_idx": torch.tensor([0, 0, 1], dtype=torch.float32),
        "cls": torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.float32),
        "bboxes": torch.tensor([
            [0.5, 0.5, 0.2, 0.2],
            [0.3, 0.3, 0.1, 0.1],
            [0.7, 0.6, 0.15, 0.15],
        ], dtype=torch.float32),
    }
    return model, batch


def test_d_unchanged_loss_components() -> None:
    """Test D: Box, DFL, global BCE, target_scores_sum, and hyp.cls remain identical to E1."""
    print("[Test D] Unchanged E1 loss components & disabled parity...")
    model, batch = _build_synthetic_e1_model_and_batch(seed=42)

    with torch.no_grad():
        preds = model(batch["img"])
        saved_feat = model.model[-1]._e1_pooled_feat.clone()

    # 1. Reference E1DetectionLoss
    e1_loss = E1DetectionLoss(model, lambda_g=0.1)
    e1_loss.current_epoch = 2
    model.model[-1]._e1_pooled_feat = saved_feat.clone()
    tot_e1, items_e1 = e1_loss(preds, batch)

    # 2. C2 with balancing DISABLED => MUST be bit-for-bit identical to E1
    c2_dis = C2EQLv2Loss(model, lambda_g=0.1, balance_enabled=False)
    c2_dis.current_epoch = 2
    model.model[-1]._e1_pooled_feat = saved_feat.clone()
    tot_dis, items_dis = c2_dis(preds, batch)

    assert torch.equal(tot_e1, tot_dis), f"Disabled total loss mismatch: {tot_e1} vs {tot_dis}"
    for k in ("box_loss", "cls_loss", "dfl_loss", "global_bce"):
        assert torch.equal(items_e1[k], items_dis[k]), f"Disabled {k} mismatch: {items_e1[k]} vs {items_dis[k]}"

    # 3. C2 with balancing ENABLED and skewed ratio => ONLY cls_loss differs!
    state = EQLv2GradientState(num_classes=2)
    state.pos_neg = torch.tensor([1.5, 0.05], dtype=torch.float64)
    c2_on = C2EQLv2Loss(model, lambda_g=0.1, eqlv2_state=state, balance_enabled=True)
    c2_on.current_epoch = 2
    model.model[-1]._e1_pooled_feat = saved_feat.clone()
    tot_on, items_on = c2_on(preds, batch)

    for k in ("box_loss", "dfl_loss", "global_bce"):
        assert torch.equal(items_e1[k], items_on[k]), f"Enabled {k} changed! {items_e1[k]} vs {items_on[k]}"
    assert not torch.equal(items_e1["cls_loss"], items_on["cls_loss"]), "Enabled cls_loss did not change!"
    assert c2_on.hyp.cls == 0.5 and c2_on.hyp.box == 7.5 and c2_on.hyp.dfl == 1.5

    # 4. In eval mode, EQLv2 stats MUST NOT be updated
    model.eval()
    steps_before = state.total_steps
    model.model[-1]._e1_pooled_feat = saved_feat.clone()
    c2_on(preds, batch)
    assert state.total_steps == steps_before, "Eval mode mutated EQLv2 stats!"
    print(f"  [PASS] Test D (disabled diff=0.0 exact; enabled cls: {items_e1['cls_loss'].item():.6f} -> {items_on['cls_loss'].item():.6f})")


def test_e_init_and_config_and_data_isolation() -> None:
    """Test E (+ Test H unit part): Config parity with E0/E1, no frozen layers, train+val preflight only."""
    print("[Test E] Init, config parity, and train+val data isolation...")
    dataset_dir = YOLO_DIR / "dataset"
    dataset_yaml = dataset_dir / "dataset.yaml"
    project_dir = YOLO_C2_DIR / "runs"
    e0_args_path = YOLO_DIR / "runs" / "e0_yolov8s_150ep_seed42" / "args.yaml"

    train_kwargs = build_train_kwargs(
        dataset_yaml_path=dataset_yaml,
        project_dir=project_dir,
        run_name="_unit_dummy",
        epochs=150,
        seed=42,
    )
    verify_args_against_e0(train_kwargs, e0_args_path, is_smoke_epochs=False)
    assert train_kwargs["pretrained"] is False
    assert train_kwargs["freeze"] is None
    assert train_kwargs["epochs"] == 150
    assert train_kwargs["patience"] == 150
    assert train_kwargs["cls"] == 0.5
    assert train_kwargs["box"] == 7.5
    assert train_kwargs["dfl"] == 1.5
    assert train_kwargs["imgsz"] == 512
    assert train_kwargs["batch"] == 4
    assert train_kwargs["seed"] == 42

    # Preflight audit strictly covers train and val only (no "test" key)
    audit = run_train_val_preflight_check(dataset_dir)
    assert set(audit.keys()) == {"train", "val"}

    # Confirm c2_loss.py does not import c1, e2, noisy_or, or pdar modules (AST check)
    import ast
    tree = ast.parse((YOLO_C2_DIR / "c2_loss.py").read_text(encoding="utf-8"))
    imported_names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_names.append(node.module)
    for mod in imported_names:
        low = mod.lower()
        for forbidden in ("c1_loss", "train_c1", "e2_", "noisy_or", "pdar"):
            assert forbidden not in low, f"Forbidden import '{mod}' in c2_loss.py!"
    print("  [PASS] Test E")


def test_f_state_json_roundtrip() -> None:
    """Test F (unit part): Exact JSON save/load round-trip of EQLv2GradientState."""
    print("[Test F unit] EQLv2GradientState JSON round-trip...")
    st = EQLv2GradientState(num_classes=2, gamma=12.0, mu=0.8, alpha=4.0, init_ratio=100.0, eps=1e-10)
    st.pos_grad = torch.tensor([123.4567890123, 4.5678901234], dtype=torch.float64)
    st.neg_grad = torch.tensor([200.1234567890, 99.8765432109], dtype=torch.float64)
    st.pos_neg = st.pos_grad / (st.neg_grad + st.eps)
    st.total_steps = 805
    st.last_saved_epoch = 1

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "c2_eqlv2_state.json"
        st.save_json(p, epoch=1)
        loaded = EQLv2GradientState.load_json(p)

    assert torch.allclose(st.pos_grad, loaded.pos_grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(st.neg_grad, loaded.neg_grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(st.pos_neg, loaded.pos_neg, atol=1e-12, rtol=1e-12)
    assert st.total_steps == loaded.total_steps
    assert st.last_saved_epoch == loaded.last_saved_epoch
    assert st.gamma == loaded.gamma and st.mu == loaded.mu and st.alpha == loaded.alpha
    print("  [PASS] Test F (unit round-trip)")


def main() -> int:
    test_b_gradient_behavior()
    test_c_numerical_stability()
    test_d_unchanged_loss_components()
    test_e_init_and_config_and_data_isolation()
    test_f_state_json_roundtrip()
    print("\nALL C2 SYNTHETIC & INVARIANT UNIT TESTS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
