"""Unit tests for classical 3D baselines (MVP-3D, VO-3D) and ICML 2026 SARL evaluator bridge."""

import numpy as np
import torch

from baselines.classical_3d import mvp_3d_commands, uncontrolled_commands, vo_3d_commands
from baselines.sarl_evaluator import SparseActor, _cpa_2d, _haversine_km
from eval.paper_benchmark import BENCHMARK_TIERS


def _head_on_state():
    pos = np.array([[[-12_000.0, 0.0, 150.0], [12_000.0, 0.0, 150.0]]], dtype=np.float32)
    dir_ = np.array([[[1.0, 0.0], [-1.0, 0.0]]], dtype=np.float32)
    spd = np.array([[180.0, 180.0]], dtype=np.float32)
    vz = np.array([[0.0, 0.0]], dtype=np.float32)
    nodes = np.zeros((1, 2, 24), dtype=np.float32)
    nodes[0, :, 6] = 1.0  # cos(hdg_err) = 1
    nodes[0, :, 8] = 1.0  # lnav = ON
    active = np.array([True, True], dtype=np.bool_)
    kin = np.array([[[7.62, 25.0], [5.85, 20.0]]], dtype=np.float32)
    return (pos, dir_, spd, vz), nodes, active, kin


def test_uncontrolled_commands_zero():
    cmd = uncontrolled_commands(12)
    assert cmd.shape == (1, 12, 3)
    assert np.all(cmd == 0.0)


def test_mvp_3d_responds_to_head_on_conflict_and_respects_bounds():
    phys, nodes, active, _ = _head_on_state()
    cmd = mvp_3d_commands(phys, nodes, active, horizon_s=150.0)
    assert cmd.shape == (1, 2, 3)
    assert np.all(np.abs(cmd) <= 1.0 + 1e-6)
    # Both aircraft should maneuver (vertical separation in opposite directions)
    assert np.linalg.norm(cmd[0, 0]) > 0.1
    assert np.linalg.norm(cmd[0, 1]) > 0.1
    assert cmd[0, 0, 1] * cmd[0, 1, 1] < 0.0


def test_vo_3d_resolves_head_on_conflict_and_masks_inactive():
    phys, nodes, active, kin = _head_on_state()
    cmd = vo_3d_commands(phys, nodes, active, kin_np=kin, horizon_s=150.0)
    assert cmd.shape == (1, 2, 3)
    assert np.all(np.abs(cmd) <= 1.0 + 1e-6)
    assert np.linalg.norm(cmd[0, 0]) > 0.1
    # Inactive aircraft gets zero command
    cmd_masked = vo_3d_commands(phys, nodes, np.array([True, False]), kin_np=kin)
    assert np.all(cmd_masked[0, 1] == 0.0)


def test_sarl_sparse_actor_shape_and_single_axis_sparsity():
    actor = SparseActor(ego_dim=20, neighbor_dim=15, width=128).eval()
    ego = torch.randn(6, 20)
    neigh = torch.randn(6, 5, 15)
    mask = torch.tensor([[1, 1, 0, 0, 0]] * 6, dtype=torch.float32)
    with torch.inference_mode():
        out = actor(ego, neigh, mask)
    assert out.shape == (6, 3)
    assert torch.isfinite(out).all()
    # SC-MoE activates at most one axis per aircraft
    nonzero_axes = (out.abs() > 1e-7).sum(dim=-1)
    assert (nonzero_axes <= 1).all()
    # Empty neighbor mask should not produce NaN
    out_empty = actor(ego, neigh, torch.zeros_like(mask))
    assert torch.isfinite(out_empty).all()


def test_sarl_geometry_helpers_and_benchmark_tier_totals():
    assert abs(_haversine_km(0.0, 0.0, 0.0, 1.0) - 111.195) < 0.2
    t, d = _cpa_2d(10_000.0, 0.0, -100.0, 0.0)
    assert abs(t - 100.0) < 1e-4 and abs(d) < 1e-4
    total_cells = sum(len(spec["families"]) for spec in BENCHMARK_TIERS.values())
    total_episodes = sum(len(spec["families"]) * len(spec["seeds"]) for spec in BENCHMARK_TIERS.values())
    total_ac = sum(len(spec["families"]) * len(spec["seeds"]) * spec["aircraft"] for spec in BENCHMARK_TIERS.values())
    assert total_cells == 20
    assert total_episodes == 60
    assert total_ac == 2106
