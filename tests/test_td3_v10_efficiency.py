"""Unit tests for v10.0 mirror-even cruise efficiency and throughput reward shaping."""

import torch

from models.graphformer import mirror_observations
from train.bluesky_td3 import _shaping
from train.td3 import _cruise_clear_masks


def _make_graph():
    nodes = torch.zeros(1, 4, 24)
    nodes[..., 0] = torch.tensor([[0.78, 0.94, 0.78, 0.78]])  # ac0 slow clear, ac1 fast clear, ac2 conflict, ac3 teacher
    nodes[..., 6] = 1.0  # cos(hdg_err)
    nodes[..., 8] = 1.0  # lnav ON
    nodes[..., 9] = torch.tensor([[0.12, -0.15, 0.05, 0.10]])  # signed cross-track
    edges = torch.zeros(1, 4, 4, 18)
    edges[0, 2, 0, 0] = 0.25   # ahead
    edges[0, 2, 0, 1] = -0.08  # signed lateral
    edges[0, 2, 0, 2] = 0.0    # same layer
    edges[0, 2, 0, 6] = 0.20   # close horizontal distance
    edges[0, 2, 0, 8] = 0.02   # tight CPA
    adj = torch.zeros(1, 4, 4, dtype=torch.bool)
    adj[0, 2, 0] = True
    active = torch.ones(1, 4, dtype=torch.bool)
    return nodes, edges, adj, active


def test_cruise_clear_masks_gating_and_mirror_invariance():
    nodes, edges, adj, active = _make_graph()
    teacher_mask = torch.tensor([[False, False, False, True]])
    need, at_cr = _cruise_clear_masks((nodes, edges, adj, active), teacher_mask, target_speed_norm=0.925)
    assert need.tolist() == [[True, False, False, False]]
    assert at_cr.tolist() == [[False, True, False, False]]

    # Exact Z2 mirror invariance check
    m_nodes, m_edges = mirror_observations(nodes, edges)
    m_need, m_at_cr = _cruise_clear_masks((m_nodes, m_edges, adj, active), teacher_mask, target_speed_norm=0.925)
    assert torch.equal(need, m_need)
    assert torch.equal(at_cr, m_at_cr)


def test_efficiency_shaping_rewards_higher_speed_progress():
    nodes, edges, adj, active = _make_graph()
    nodes[..., 7] = 0.50
    future_slow = nodes.clone()
    future_slow[..., 0] = 0.78
    future_slow[..., 7] = 0.496
    future_fast = nodes.clone()
    future_fast[..., 0] = 0.93
    future_fast[..., 7] = 0.495
    action = torch.zeros(1, 4, 7)
    action[..., 0] = 1.0
    terminal = torch.zeros(1, 4, dtype=torch.bool)
    g0 = (nodes, edges, adj, active)
    r_slow = _shaping(g0, (future_slow, edges, adj, active), action, terminal, efficiency_weight=0.5)
    r_fast = _shaping(g0, (future_fast, edges, adj, active), action, terminal, efficiency_weight=0.5)
    assert (r_fast > r_slow).all()
