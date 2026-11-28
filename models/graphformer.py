"""Edge-biased attention, sparse actor, and twin per-aircraft critics."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


VERTICAL_CONTEXT_DIM = 29
HORIZONTAL_ODD_DIM = 8
HORIZONTAL_EVEN_DIM = 16
HORIZONTAL_CONTEXT_DIM = HORIZONTAL_ODD_DIM + HORIZONTAL_EVEN_DIM
MANEUVER_ODD_DIM = 10
MANEUVER_EVEN_DIM = 14
MANEUVER_CONTEXT_DIM = MANEUVER_ODD_DIM + MANEUVER_EVEN_DIM
SPATIAL_BIAS_DIM = 11


def mirror_observations(nodes, edges):
    """Reflect the signed heading and lateral features used by the actor."""
    nodes, edges = nodes.clone(), edges.clone()
    nodes[..., [5, 9, 16, 18]] *= -1
    edges[..., [1, 4]] *= -1
    return nodes, edges


def horizontal_speed_context(node_features, edge_features, adjacency, active):
    """Extract parity-structured lateral (8 odd) + longitudinal/speed/corridor (16 even) conflict context."""
    dtype = node_features.dtype
    mask = adjacency & active.unsqueeze(-1) & active.unsqueeze(-2)
    mask_f = mask.to(dtype)

    h_gap = edge_features[..., 8].clamp_min(0.0)
    h_weight = torch.exp(-h_gap / 0.15)
    urgency = 1.0 - edge_features[..., 9].clamp(0.0, 1.0)
    pair_w = mask_f * h_weight
    urgent_w = pair_w * (0.25 + 0.75 * urgency)
    w_sum = urgent_w.sum(dim=-1, keepdim=True).clamp_min(1e-4)
    has_urg = (urgent_w.sum(dim=-1, keepdim=True) > 1e-4).to(dtype)

    # --- 8 mirror-ODD features (negate identically under mirror_observations) ---
    lat_pressure = (urgent_w * torch.tanh(edge_features[..., 1] / 0.15)).sum(dim=-1, keepdim=True) / w_sum * has_urg
    lat_vel_asym = (urgent_w * torch.tanh(edge_features[..., 4] / 1.0)).sum(dim=-1, keepdim=True) / w_sum * has_urg
    left_load = (urgent_w * (edge_features[..., 1] > 1e-5).to(dtype)).sum(dim=-1, keepdim=True)
    right_load = (urgent_w * (edge_features[..., 1] < -1e-5).to(dtype)).sum(dim=-1, keepdim=True)
    free_side = torch.tanh(right_load - left_load)
    signed_goal_sin = node_features[..., 5:6]
    signed_xtrack = node_features[..., 9:10].clamp(-1.5, 1.5)
    signed_far_lat = node_features[..., 16:17].clamp(-2.0, 2.0)
    signed_far_vlat = node_features[..., 18:19].clamp(-2.0, 2.0)
    signed_corridor_drift = signed_xtrack * node_features[..., 6:7].clamp(-1.0, 1.0)

    # --- 16 mirror-EVEN features (invariant under mirror_observations) ---
    min_h_dist = torch.where(
        mask, edge_features[..., 6].clamp(0.0, 2.0), edge_features.new_tensor(2.0),
    ).amin(dim=-1, keepdim=True) / 2.0
    min_cpa = torch.where(
        mask, edge_features[..., 8].clamp(-0.2, 1.0), edge_features.new_tensor(1.0),
    ).amin(dim=-1, keepdim=True)
    max_closing = (mask_f * (-edge_features[..., 3]).clamp(0.0, 4.0) / 4.0).amax(dim=-1, keepdim=True)
    ahead_mask = mask & (edge_features[..., 0] > 0.0) & (edge_features[..., 1].abs() < 0.25)
    ahead_threat = (ahead_mask.to(dtype) * (0.25 + 0.75 * urgency) * h_weight).amax(dim=-1, keepdim=True)
    behind_mask = mask & (edge_features[..., 0] < 0.0) & (edge_features[..., 1].abs() < 0.25)
    behind_threat = (behind_mask.to(dtype) * (0.25 + 0.75 * urgency) * h_weight).amax(dim=-1, keepdim=True)

    forb_lo = edge_features[..., 14].clamp(-2.0, 2.0)
    forb_hi = edge_features[..., 15].clamp(-2.0, 2.0)
    has_forb = mask & ((forb_lo.abs() > 1e-5) | (forb_hi.abs() > 1e-5))
    spd_lo_m = node_features[..., 10:11].clamp(0.0, 2.0)
    spd_hi_m = node_features[..., 11:12].clamp(0.0, 2.0)
    decel_ok = (has_forb & (-forb_lo < spd_lo_m)).to(dtype)
    accel_ok = (has_forb & (forb_hi < spd_hi_m)).to(dtype)
    speed_decel_feas = (decel_ok * urgent_w).sum(dim=-1, keepdim=True) / w_sum * has_urg
    speed_accel_feas = (accel_ok * urgent_w).sum(dim=-1, keepdim=True) / w_sum * has_urg
    urg_forb_lo = (urgent_w * forb_lo).sum(dim=-1, keepdim=True) / w_sum * has_urg
    urg_forb_hi = (urgent_w * forb_hi).sum(dim=-1, keepdim=True) / w_sum * has_urg

    abs_xtrack = node_features[..., 9:10].abs().clamp(0.0, 1.5)
    corridor_urg = (abs_xtrack - 0.45).clamp(0.0, 1.0)
    heading_misalign = 1.0 - node_features[..., 6:7].clamp(-1.0, 1.0)
    same_layer_sat = ((pair_w * (edge_features[..., 7] < 1.05).to(dtype)).sum(dim=-1, keepdim=True) / 4.0).clamp_max(2.0)
    spd_disparity = (
        mask_f * (node_features[..., 0].unsqueeze(-2) - node_features[..., 0].unsqueeze(-1)).abs()
    ).amax(dim=-1, keepdim=True).clamp_max(1.0)

    context = torch.cat((
        lat_pressure, lat_vel_asym, free_side, signed_goal_sin,
        signed_xtrack, signed_far_lat, signed_far_vlat, signed_corridor_drift,
        min_h_dist, min_cpa, max_closing, ahead_threat, behind_threat,
        speed_decel_feas, speed_accel_feas, urg_forb_lo, urg_forb_hi,
        spd_lo_m, spd_hi_m, abs_xtrack, corridor_urg, heading_misalign,
        same_layer_sat, spd_disparity,
    ), dim=-1)
    return context.masked_fill(~active.unsqueeze(-1), 0.0)


def maneuver_clearance_context(node_features, edge_features, adjacency, active, *, use_selected_altitude=True):
    """Mirror-equivariant multi-angle heading & speed CPA clearance context (horizontal dual of vertical_layer_context).

    Uses ONLY observed node/edge features (scale-invariant across 20/50/65 km and 120/150/180 s horizons).
    Evaluates symmetric turn angles {-25, -15, -5, 0, +5, +15, +25} deg and 3-step speed shifts {-1, +1}
    against vertically overlapping observed neighbors, emitting 10 strictly mirror-ODD + 14 mirror-EVEN features.
    """
    dtype = node_features.dtype
    device = node_features.device
    mask = adjacency & active.unsqueeze(-1) & active.unsqueeze(-2)

    # Vertical overlap filter: neighbors sharing or sweeping through our altitude layer.
    rel_cur = edge_features[..., 2]
    rel_tgt = edge_features[..., 13] + node_features[..., 4].unsqueeze(-1) if use_selected_altitude else rel_cur
    lo_z = torch.minimum(rel_cur, rel_tgt)
    hi_z = torch.maximum(rel_cur, rel_tgt)
    v_mask = mask & (lo_z <= 1.05) & (hi_z >= -1.05)

    rel_a = edge_features[..., 0]
    rel_c = edge_features[..., 1]
    # Convert edge relative velocity from speed_unit (37.5) to speed_max (220.0) units so horizon cancels identically.
    s_ratio = 37.5 / 220.0
    v0_a = edge_features[..., 3] * s_ratio
    v0_c = edge_features[..., 4] * s_ratio
    v_own = node_features[..., 0].clamp(0.4, 1.3)  # speed / speed_max

    # Recover exact normalized separation radius R_norm = cpa(0) - edge[..., 8] automatically for ANY horizon.
    t0 = (-(rel_a * v0_a + rel_c * v0_c) / (v0_a.square() + v0_c.square() + 1e-8)).clamp(0.0, 1.0)
    cpa0 = ((rel_a + t0 * v0_a).square() + (rel_c + t0 * v0_c).square() + 1e-10).sqrt()
    r_norm = (cpa0 - edge_features[..., 8]).clamp(0.05, 0.45)

    # 7 symmetric turn angles: [-25, -15, -5, 0, +5, +15, +25] deg (clockwise = +heading).
    angles = torch.tensor([-25.0, -15.0, -5.0, 0.0, 5.0, 15.0, 25.0], device=device, dtype=dtype) * (3.141592653589793 / 180.0)
    cos_t = angles.cos()
    sin_t = angles.sin()
    v_own_exp = v_own.unsqueeze(-1).unsqueeze(-1)  # [..., N, 1, 1]
    dv_a = v0_a.unsqueeze(-1) + v_own_exp * (1.0 - cos_t)
    dv_c = v0_c.unsqueeze(-1) + v_own_exp * sin_t
    ra_e = rel_a.unsqueeze(-1)
    rc_e = rel_c.unsqueeze(-1)
    tk = (-(ra_e * dv_a + rc_e * dv_c) / (dv_a.square() + dv_c.square() + 1e-8)).clamp(0.0, 1.0)
    cpa_k = ((ra_e + tk * dv_a).square() + (rc_e + tk * dv_c).square() + 1e-10).sqrt()
    clear_k = (cpa_k - r_norm.unsqueeze(-1)) / r_norm.unsqueeze(-1)

    vm_e = v_mask.unsqueeze(-1)
    has_v = v_mask.any(dim=-1, keepdim=True)
    min_clear = torch.where(vm_e, clear_k.clamp(-1.0, 2.0), clear_k.new_tensor(2.0)).amin(dim=-2)  # [..., N, 7]
    min_clear = torch.where(has_v, min_clear, min_clear.new_tensor(2.0))
    cnt_k = (torch.sigmoid(-clear_k * 6.0) * vm_e.to(dtype)).sum(dim=-2).div(4.0).clamp_max(2.0)  # [..., N, 7]
    hard_clear = (min_clear > 0.05).to(dtype)

    # Indices: 0=-25, 1=-15, 2=-5, 3=0, 4=+5, 5=+15, 6=+25
    # Under mirror_observations, +theta swaps identically with -theta!
    mc_0 = min_clear[..., 3:4]
    cnt_0 = cnt_k[..., 3:4]
    diff_clear = torch.cat((
        min_clear[..., 4:5] - min_clear[..., 2:3],   # +5 vs -5
        min_clear[..., 5:6] - min_clear[..., 1:2],   # +15 vs -15
        min_clear[..., 6:7] - min_clear[..., 0:1],   # +25 vs -25
    ), dim=-1)
    diff_cnt = torch.cat((
        cnt_k[..., 2:3] - cnt_k[..., 4:5],           # positive = +5 reduces conflicts more
        cnt_k[..., 1:2] - cnt_k[..., 5:6],           # +15
        cnt_k[..., 0:1] - cnt_k[..., 6:7],           # +25
    ), dim=-1)
    diff_hard = torch.cat((
        hard_clear[..., 4:5] - hard_clear[..., 2:3],
        hard_clear[..., 5:6] - hard_clear[..., 1:2],
        hard_clear[..., 6:7] - hard_clear[..., 0:1],
    ), dim=-1)
    max_right = min_clear[..., 4:7].amax(dim=-1, keepdim=True)
    max_left = min_clear[..., 0:3].amax(dim=-1, keepdim=True)
    best_side = torch.tanh(3.0 * (max_right - max_left))

    # Symmetric mirror-EVEN heading summaries
    avg_clear = torch.cat((
        0.5 * (min_clear[..., 4:5] + min_clear[..., 2:3]),
        0.5 * (min_clear[..., 5:6] + min_clear[..., 1:2]),
        0.5 * (min_clear[..., 6:7] + min_clear[..., 0:1]),
    ), dim=-1)
    gain_clear = torch.cat((
        torch.maximum(min_clear[..., 4:5], min_clear[..., 2:3]) - mc_0,
        torch.maximum(min_clear[..., 5:6], min_clear[..., 1:2]) - mc_0,
        torch.maximum(min_clear[..., 6:7], min_clear[..., 0:1]) - mc_0,
    ), dim=-1).clamp(-1.5, 1.5)

    # 3-step sustained speed shifts: decel (-0.0315) & accel (+0.0315) in speed_max units.
    # Own velocity increases by +dv_spd -> relative velocity (vj - vi) shifts by -dv_spd along axis 0!
    spd_shifts = torch.tensor([-0.0315, 0.0315], device=device, dtype=dtype)
    sv_a = v0_a.unsqueeze(-1) - spd_shifts
    sv_c = v0_c.unsqueeze(-1).expand_as(sv_a)
    ts = (-(ra_e * sv_a + rc_e * sv_c) / (sv_a.square() + sv_c.square() + 1e-8)).clamp(0.0, 1.0)
    cpa_s = ((ra_e + ts * sv_a).square() + (rc_e + ts * sv_c).square() + 1e-10).sqrt()
    clear_s = (cpa_s - r_norm.unsqueeze(-1)) / r_norm.unsqueeze(-1)
    min_s = torch.where(vm_e, clear_s.clamp(-1.0, 2.0), clear_s.new_tensor(2.0)).amin(dim=-2)
    min_s = torch.where(has_v, min_s, min_s.new_tensor(2.0))
    cnt_s = (torch.sigmoid(-clear_s * 6.0) * vm_e.to(dtype)).sum(dim=-2).div(4.0).clamp_max(2.0)
    spd_gain = (min_s - mc_0).clamp(-1.5, 1.5)
    spd_cnt_drop = (cnt_0 - cnt_s).clamp(-1.5, 1.5)

    # Explicit corridor overtake urgency (ahead slower / behind faster in same corridor & layer).
    in_corridor = v_mask & (rel_c.abs() < 1.3 * r_norm)
    ahead_ovt = torch.where(
        in_corridor & (rel_a > 0.0) & (v0_a < 0.0),
        (-v0_a / rel_a.clamp_min(0.05)).clamp_max(2.0),
        rel_a.new_zeros(()),
    ).amax(dim=-1, keepdim=True)
    behind_ovt = torch.where(
        in_corridor & (rel_a < 0.0) & (v0_a > 0.0),
        (v0_a / (-rel_a).clamp_min(0.05)).clamp_max(2.0),
        rel_a.new_zeros(()),
    ).amax(dim=-1, keepdim=True)

    # 10 odd + 14 even = 24 features
    context = torch.cat((
        diff_clear, diff_cnt, diff_hard, best_side,
        mc_0, cnt_0, avg_clear, gain_clear, spd_gain, spd_cnt_drop, ahead_ovt, behind_ovt,
    ), dim=-1)
    return context.masked_fill(~active.unsqueeze(-1), 0.0)


def pairwise_spatial_features(edge_features, adjacency, active):
    """Extract mirror-even pairwise geometry masked strictly to observed conflict-graph edges."""
    mask = (adjacency & active.unsqueeze(-1) & active.unsqueeze(-2)).to(edge_features.dtype).unsqueeze(-1)
    geom = torch.stack((
        edge_features[..., 6].clamp(0.0, 2.0),
        edge_features[..., 7].clamp(0.0, 4.0) / 4.0,
        edge_features[..., 8].clamp(-0.2, 1.0),
        edge_features[..., 9].clamp(0.0, 1.0),
        edge_features[..., 0].clamp(-2.0, 2.0) / 2.0,
        edge_features[..., 3].clamp(-4.0, 4.0) / 4.0,
        edge_features[..., 1].abs().clamp(0.0, 2.0) / 2.0,
        edge_features[..., 4].abs().clamp(0.0, 4.0) / 4.0,
        edge_features[..., 11],
        edge_features[..., 12],
    ), dim=-1) * mask
    return torch.cat((geom, mask), dim=-1)


def _zero_mlp(in_dim, hidden_dim, out_dim):
    branch = nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )
    nn.init.zeros_(branch[-1].weight)
    nn.init.zeros_(branch[-1].bias)
    return branch


def vertical_layer_context(node_features, edge_features, adjacency, active, *, use_selected_altitude=True):
    """Extract mirror-even 5-layer vertical occupancy, continuous tie-break ranks, and commitment state."""
    dtype = node_features.dtype
    mask = adjacency & active.unsqueeze(-1) & active.unsqueeze(-2)
    mask_f = mask.to(dtype)
    rel_cur = edge_features[..., 2]
    rel_tgt = edge_features[..., 13] + node_features[..., 4].unsqueeze(-1) if use_selected_altitude else rel_cur
    lo = torch.minimum(rel_cur, rel_tgt)
    hi = torch.maximum(rel_cur, rel_tgt)

    h_gap = edge_features[..., 8].clamp_min(0.0)
    h_weight = torch.exp(-h_gap / 0.15)
    urgency = 1.0 - edge_features[..., 9].clamp(0.0, 1.0)
    pair_w = mask_f * h_weight
    urgent_w = pair_w * (0.25 + 0.75 * urgency)

    deltas = node_features.new_tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    dist_sweep = torch.clamp_min(torch.maximum(lo.unsqueeze(-1) - deltas, deltas - hi.unsqueeze(-1)), 0.0)
    dist_tgt = (rel_tgt.unsqueeze(-1) - deltas).abs()
    blocked_sweep = (1.0 - dist_sweep).clamp(0.0, 1.0)
    blocked_tgt = (1.0 - dist_tgt).clamp(0.0, 1.0)

    count_tgt = (pair_w.unsqueeze(-1) * blocked_tgt).sum(dim=-2) / 4.0
    max_urgent = (urgent_w.unsqueeze(-1) * blocked_sweep).amax(dim=-2)
    overlap_mask = mask & (h_weight > 0.5)
    min_clear = torch.where(overlap_mask.unsqueeze(-1), dist_tgt.clamp_max(2.0), dist_tgt.new_tensor(2.0)).amin(dim=-2) / 2.0
    transit_up = (urgent_w * ((rel_cur > 0.05) & (rel_cur < 0.95)).to(dtype)).amax(dim=-1, keepdim=True)
    transit_down = (urgent_w * ((rel_cur < -0.05) & (rel_cur > -0.95)).to(dtype)).amax(dim=-1, keepdim=True)
    overlap_deg = (pair_w.sum(dim=-1, keepdim=True) / 6.0).clamp_max(2.0)

    deg = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    has_nbr = mask.any(dim=-1, keepdim=True).to(dtype)
    alt_rank = (torch.sigmoid(-rel_cur / 0.25) * mask_f).sum(dim=-1, keepdim=True) / deg * has_nbr
    tgt_diff = node_features[..., 4].unsqueeze(-1) - rel_tgt if use_selected_altitude else -rel_cur
    tgt_rank = (torch.sigmoid(tgt_diff / 0.25) * mask_f).sum(dim=-1, keepdim=True) / deg * has_nbr
    goal_diff = node_features[..., 7].unsqueeze(-1) - node_features[..., 7].unsqueeze(-2)
    dist_rank = (torch.sigmoid(goal_diff / 0.05) * mask_f).sum(dim=-1, keepdim=True) / deg * has_nbr
    spd_diff = node_features[..., 0].unsqueeze(-1) - node_features[..., 0].unsqueeze(-2)
    spd_rank = (torch.sigmoid(spd_diff / 0.05) * mask_f).sum(dim=-1, keepdim=True) / deg * has_nbr
    mean_urgency = (urgency * mask_f).sum(dim=-1, keepdim=True) / deg * has_nbr

    sel_delta = node_features[..., 4:5].clamp(-2.0, 2.0)
    is_climbing = (sel_delta > 0.08).to(dtype)
    is_descending = (sel_delta < -0.08).to(dtype)
    abs_commit = sel_delta.abs()
    alt_offset = node_features[..., 3:4].clamp(-2.0, 2.0)
    off_route = (node_features[..., 8:9] < 0.5).to(dtype)

    context = torch.cat((
        count_tgt, max_urgent, min_clear, transit_up, transit_down, overlap_deg,
        alt_rank, tgt_rank, dist_rank, spd_rank, mean_urgency,
        sel_delta, is_climbing, is_descending, abs_commit, alt_offset, off_route,
    ), dim=-1)
    return context.masked_fill(~active.unsqueeze(-1), 0.0)


def decode_decoupled_altitude(alt_logits):
    """Decode [down, stay, up] logits into committed direction * magnitude without sign cancellation."""
    dir_margin = alt_logits[..., 2] - alt_logits[..., 0]
    soft_dir = torch.tanh(0.5 * dir_margin)
    hard_dir = torch.where(dir_margin >= 0.0, 1.0, -1.0).to(alt_logits.dtype)
    direction = soft_dir + (hard_dir - soft_dir).detach()
    max_dir = torch.maximum(alt_logits[..., 2], alt_logits[..., 0])
    magnitude = torch.sigmoid(max_dir - alt_logits[..., 1])
    return direction * magnitude


class GraphLayer(nn.Module):
    def __init__(self, width, heads, *, global_context=False, spatial_global_context=False,
                 zero_init_residual=False):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.global_context = global_context
        self.spatial_global_context = bool(global_context and spatial_global_context)
        self.node_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.edge_attention = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2 * width + heads))
        self.output = nn.Linear(width, width)
        if global_context:
            self.global_heads = min(4, heads)
            self.global_head_width = width // self.global_heads
            self.global_norm = nn.LayerNorm(width)
            self.global_qkv = nn.Linear(width, 3 * width)
            self.global_adj_bias = nn.Parameter(torch.zeros(2, self.global_heads))
            self.global_out = nn.Linear(width, width)
            nn.init.zeros_(self.global_out.weight)
            nn.init.zeros_(self.global_out.bias)
            if self.spatial_global_context:
                self.spatial_bias = nn.Sequential(
                    nn.Linear(SPATIAL_BIAS_DIM, 32),
                    nn.SiLU(),
                    nn.Linear(32, self.global_heads),
                )
                nn.init.zeros_(self.spatial_bias[-1].weight)
                nn.init.zeros_(self.spatial_bias[-1].bias)
        self.ff_norm = nn.LayerNorm(width)
        self.ff_in = nn.Linear(width, 4 * width)
        self.ff_out = nn.Linear(2 * width, width)
        self.edge_sender = nn.Linear(width, width)
        self.edge_receiver = nn.Linear(width, width)
        self.edge_update = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.edge_norm = nn.LayerNorm(width)
        if zero_init_residual:
            for layer in (self.output, self.ff_out, self.edge_update[-1]):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, nodes, edges, adjacency, active, *, spatial_features=None):
        shape = (*nodes.shape[:-1], self.heads, self.head_width)
        query, key, value = (x.reshape(shape) for x in self.qkv(self.node_norm(nodes)).chunk(3, dim=-1))
        edge_keys, edge_values, bias = self.edge_attention(edges).split(
            (nodes.shape[-1], nodes.shape[-1], self.heads), dim=-1,
        )
        edge_keys = edge_keys.unflatten(-1, (self.heads, self.head_width))
        edge_values = edge_values.unflatten(-1, (self.heads, self.head_width))
        keys = key.unsqueeze(-4) + edge_keys
        values = value.unsqueeze(-4) + edge_values
        logits = (query.unsqueeze(-3) * keys).sum(dim=-1) / sqrt(self.head_width) + bias
        diagonal = torch.eye(nodes.shape[-2], device=nodes.device, dtype=torch.bool)
        attend = adjacency | diagonal
        weights = logits.masked_fill(~attend.unsqueeze(-1), -torch.inf).softmax(dim=-2)
        message = (weights.unsqueeze(-1) * values).sum(dim=-3).flatten(-2)
        nodes = nodes + self.output(message)
        if self.global_context:
            g_shape = (*nodes.shape[:-1], self.global_heads, self.global_head_width)
            gq, gk, gv = (x.reshape(g_shape) for x in self.global_qkv(self.global_norm(nodes)).chunk(3, dim=-1))
            g_logits = (gq.unsqueeze(-3) * gk.unsqueeze(-4)).sum(dim=-1) / sqrt(self.global_head_width)
            g_logits = g_logits + self.global_adj_bias[adjacency.long()]
            if self.spatial_global_context and spatial_features is not None:
                g_logits = g_logits + self.spatial_bias(spatial_features)
            g_attend = (active.unsqueeze(-2) & active.unsqueeze(-1)) | diagonal
            g_weights = g_logits.masked_fill(~g_attend.unsqueeze(-1), -torch.inf).softmax(dim=-2)
            g_message = (g_weights.unsqueeze(-1) * gv.unsqueeze(-4)).sum(dim=-3).flatten(-2)
            nodes = nodes + self.global_out(g_message)
        gate, value = self.ff_in(self.ff_norm(nodes)).chunk(2, dim=-1)
        nodes = (nodes + self.ff_out(F.silu(gate) * value)).masked_fill(~active.unsqueeze(-1), 0.0)
        messages = self.edge_sender(nodes).unsqueeze(-2) + self.edge_receiver(nodes).unsqueeze(-3)
        edges = self.edge_norm(edges + self.edge_update(edges + messages))
        return nodes, edges.masked_fill(~attend.unsqueeze(-1), 0.0)


class GraphFormer(nn.Module):
    def __init__(self, node_features=24, edge_features=18, width=256, heads=8, layers=3, *,
                 global_context=False, vertical_context=False, horizontal_context=False,
                 spatial_global_context=False, maneuver_clearance=False):
        super().__init__()
        if width % heads:
            raise ValueError("GraphFormer width must be divisible by its number of heads")
        if layers < 1:
            raise ValueError("GraphFormer layers must be positive")
        self.vertical_context = vertical_context
        self.horizontal_context = horizontal_context
        self.maneuver_clearance = bool(maneuver_clearance)
        self.spatial_global_context = bool(global_context and spatial_global_context)
        self.embed_nodes = nn.Linear(node_features, width)
        self.embed_edges = nn.Linear(edge_features, width)
        if vertical_context:
            self.embed_vertical = nn.Sequential(
                nn.Linear(VERTICAL_CONTEXT_DIM, width),
                nn.SiLU(),
                nn.Linear(width, width),
            )
            nn.init.zeros_(self.embed_vertical[-1].weight)
            nn.init.zeros_(self.embed_vertical[-1].bias)
        if horizontal_context:
            self.embed_horizontal = nn.Sequential(
                nn.Linear(HORIZONTAL_CONTEXT_DIM, width),
                nn.SiLU(),
                nn.Linear(width, width),
            )
            nn.init.zeros_(self.embed_horizontal[-1].weight)
            nn.init.zeros_(self.embed_horizontal[-1].bias)
        if self.maneuver_clearance:
            self.embed_maneuver = nn.Sequential(
                nn.LayerNorm(MANEUVER_CONTEXT_DIM),
                nn.Linear(MANEUVER_CONTEXT_DIM, width),
                nn.SiLU(),
                nn.Linear(width, width),
            )
            nn.init.zeros_(self.embed_maneuver[-1].weight)
            nn.init.zeros_(self.embed_maneuver[-1].bias)
        self.layers = nn.ModuleList(
            GraphLayer(
                width, heads,
                global_context=global_context,
                spatial_global_context=self.spatial_global_context,
                zero_init_residual=(index >= 3),
            )
            for index in range(layers)
        )

    def forward(self, node_features, edge_features, adjacency, active, *,
                vertical_features=None, horizontal_features=None, maneuver_features=None, spatial_features=None):
        adjacency = adjacency & active.unsqueeze(-1) & active.unsqueeze(-2)
        nodes = self.embed_nodes(node_features)
        if self.vertical_context and vertical_features is not None:
            nodes = nodes + self.embed_vertical(vertical_features)
        if self.horizontal_context and horizontal_features is not None:
            nodes = nodes + self.embed_horizontal(horizontal_features)
        if self.maneuver_clearance and maneuver_features is not None:
            nodes = nodes + self.embed_maneuver(maneuver_features)
        edges = self.embed_edges(edge_features).masked_fill(~adjacency.unsqueeze(-1), 0.0)
        for layer in self.layers:
            nodes, edges = layer(nodes, edges, adjacency, active, spatial_features=spatial_features)
        return nodes, edges


@dataclass
class Policy:
    logits: torch.Tensor
    mode: torch.Tensor
    speed: torch.Tensor
    altitude: torch.Tensor
    heading: torch.Tensor
    dual: torch.Tensor
    rho: torch.Tensor
    mobility: torch.Tensor
    altitude_dual: torch.Tensor
    altitude_rho: torch.Tensor
    _speed_warm_dual: torch.Tensor | None = None
    _altitude_warm_dual: torch.Tensor | None = None

    @property
    def consensus_inputs(self):
        # ADMM solves scalar speed and altitude increments in aircraft-slot
        # order, so its initial duals have even reflection parity.
        speed_dual = self.dual if self._speed_warm_dual is None else self._speed_warm_dual
        altitude_dual = self.altitude_dual if self._altitude_warm_dual is None else self._altitude_warm_dual
        return speed_dual, self.rho, self.mobility, altitude_dual, self.altitude_rho


class Actor(nn.Module):
    def __init__(self, width=256, *, equivariant_actor=False, decoupled_altitude=False,
                 vertical_context=False, global_context=False, policy_refinement=False,
                 horizontal_context=False, spatial_global_context=False,
                 mode_conditioned_heads=False, maneuver_clearance=False, encoder_layers=3,
                 use_selected_altitude=True, **architecture):
        super().__init__()
        self.equivariant_actor = equivariant_actor
        self.decoupled_altitude = bool(decoupled_altitude)
        self.vertical_context = bool(vertical_context)
        self.global_context = bool(global_context)
        self.policy_refinement = bool(policy_refinement)
        self.horizontal_context = bool(horizontal_context)
        self.spatial_global_context = bool(global_context and spatial_global_context)
        self.mode_conditioned_heads = bool(mode_conditioned_heads)
        self.maneuver_clearance = bool(maneuver_clearance)
        self.encoder_layers = int(encoder_layers)
        self.use_selected_altitude = bool(use_selected_altitude)
        if "layers" in architecture:
            self.encoder_layers = int(architecture.pop("layers"))
        self.encoder = GraphFormer(
            width=width, layers=self.encoder_layers,
            global_context=self.global_context,
            vertical_context=self.vertical_context,
            horizontal_context=self.horizontal_context,
            spatial_global_context=self.spatial_global_context,
            maneuver_clearance=self.maneuver_clearance,
            **architecture,
        )
        self.router = nn.Linear(width, 4)
        self.speed = nn.Linear(width, 2)
        self.altitude = nn.Linear(width, 3)
        self.heading = nn.Linear(width, 1)
        self.willingness = nn.Linear(width, 1)
        self.consensus = nn.Linear(width, 3)
        self.altitude_consensus = nn.Linear(width, 3)
        for head in (self.consensus, self.altitude_consensus):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            nn.init.constant_(head.bias[2:3], 7.9)
        if self.vertical_context:
            self.vertical_to_router = nn.Linear(VERTICAL_CONTEXT_DIM, 4)
            self.vertical_to_altitude = nn.Linear(VERTICAL_CONTEXT_DIM, 3)
            for head in (self.vertical_to_router, self.vertical_to_altitude):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        if self.policy_refinement:
            self.action_refine = nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, width),
            )
            nn.init.zeros_(self.action_refine[-1].weight)
            nn.init.zeros_(self.action_refine[-1].bias)
        if self.mode_conditioned_heads:
            vdim = VERTICAL_CONTEXT_DIM if self.vertical_context else 0
            hdim = HORIZONTAL_CONTEXT_DIM if self.horizontal_context else 0
            heven = HORIZONTAL_EVEN_DIM if self.horizontal_context else 0
            self.router_branch = _zero_mlp(width + vdim + hdim, min(128, width), 4)
            self.speed_branch = _zero_mlp(width + heven, min(96, width), 2)
            self.altitude_branch = _zero_mlp(width + vdim, min(96, width), 3)
            self.heading_branch = _zero_mlp(width + hdim, min(96, width), 1)
        if self.maneuver_clearance:
            self.maneuver_to_router = _zero_mlp(MANEUVER_CONTEXT_DIM, 64, 4)
            self.maneuver_to_heading = _zero_mlp(MANEUVER_CONTEXT_DIM, 64, 1)
            self.maneuver_to_speed = _zero_mlp(MANEUVER_EVEN_DIM, 48, 2)

    @property
    def architecture_config(self):
        cfg = {}
        if self.decoupled_altitude:
            cfg["decoupled_altitude"] = True
        if self.vertical_context:
            cfg["vertical_context"] = True
            if not self.use_selected_altitude:
                cfg["use_selected_altitude"] = False
        if self.global_context:
            cfg["global_context"] = True
        if self.policy_refinement:
            cfg["policy_refinement"] = True
        if self.horizontal_context:
            cfg["horizontal_context"] = True
        if self.spatial_global_context:
            cfg["spatial_global_context"] = True
        if self.mode_conditioned_heads:
            cfg["mode_conditioned_heads"] = True
        if self.maneuver_clearance:
            cfg["maneuver_clearance"] = True
        if self.encoder_layers != 3:
            cfg["encoder_layers"] = self.encoder_layers
        return cfg

    @staticmethod
    def _warmstart(head, edges):
        dual, penalty = head(edges).split((2, 1), dim=-1)
        dual = 0.5 * (dual + dual.transpose(-2, -3).flip(-1))
        rho = F.softplus(0.5 * (penalty + penalty.transpose(-2, -3))).squeeze(-1) + 0.1
        return dual, rho

    def _single_forward(self, node_features, edge_features, adjacency, active, *, detach_coordination=False):
        vctx = (vertical_layer_context(node_features, edge_features, adjacency, active,
                                       use_selected_altitude=self.use_selected_altitude)
                if self.vertical_context else None)
        hctx = (horizontal_speed_context(node_features, edge_features, adjacency, active)
                if self.horizontal_context else None)
        mctx = (maneuver_clearance_context(node_features, edge_features, adjacency, active,
                                           use_selected_altitude=self.use_selected_altitude)
                if self.maneuver_clearance else None)
        sfeat = (pairwise_spatial_features(edge_features, adjacency, active)
                 if self.spatial_global_context else None)
        nodes, edges = self.encoder(
            node_features, edge_features, adjacency, active,
            vertical_features=vctx, horizontal_features=hctx, maneuver_features=mctx, spatial_features=sfeat,
        )
        policy_nodes = ((nodes + self.action_refine(nodes)).masked_fill(~active.unsqueeze(-1), 0.0)
                        if self.policy_refinement else nodes)
        logits = self.router(policy_nodes)
        speed_pre = self.speed(policy_nodes)
        alt_logits = self.altitude(policy_nodes)
        heading_pre = self.heading(policy_nodes)
        if self.vertical_context:
            logits = logits + self.vertical_to_router(vctx)
            alt_logits = alt_logits + self.vertical_to_altitude(vctx)
        if self.mode_conditioned_heads:
            router_parts = [policy_nodes]
            if vctx is not None:
                router_parts.append(vctx)
            if hctx is not None:
                router_parts.append(hctx)
            logits = logits + self.router_branch(torch.cat(router_parts, dim=-1))
            speed_in = (torch.cat((policy_nodes, hctx[..., HORIZONTAL_ODD_DIM:]), dim=-1)
                        if hctx is not None else policy_nodes)
            speed_pre = speed_pre + self.speed_branch(speed_in)
            alt_in = torch.cat((policy_nodes, vctx), dim=-1) if vctx is not None else policy_nodes
            alt_logits = alt_logits + self.altitude_branch(alt_in)
            hdg_in = torch.cat((policy_nodes, hctx), dim=-1) if hctx is not None else policy_nodes
            heading_pre = heading_pre + self.heading_branch(hdg_in)
        if self.maneuver_clearance and mctx is not None:
            logits = logits + self.maneuver_to_router(mctx)
            heading_pre = heading_pre + self.maneuver_to_heading(mctx)
            speed_pre = speed_pre + self.maneuver_to_speed(mctx[..., MANEUVER_ODD_DIM:])
        speed = speed_pre.tanh()
        altitude = None if self.decoupled_altitude else (alt_logits.softmax(-1) @ nodes.new_tensor([-1.0, 0.0, 1.0]))
        raw_heading = heading_pre.squeeze(-1).tanh()
        coordination_edges = edges.detach() if detach_coordination else edges
        coordination_nodes = nodes.detach() if detach_coordination else nodes
        dual, rho = self._warmstart(self.consensus, coordination_edges)
        altitude_dual, altitude_rho = self._warmstart(self.altitude_consensus, coordination_edges)
        willingness = F.softplus(self.willingness(coordination_nodes).squeeze(-1)) + 1e-3
        return logits, speed, alt_logits, altitude, raw_heading, dual, rho, willingness, altitude_dual, altitude_rho

    def forward(self, node_features, edge_features, adjacency, active, temperature=1.0, *, deterministic=False,
                sampling_temperature=1.0, detach_coordination=False):
        speed_warm_dual = altitude_warm_dual = None
        if self.equivariant_actor:
            mirror_nodes, mirror_edges = mirror_observations(node_features, edge_features)
            if self.training:
                outputs = self._single_forward(
                    torch.cat((node_features, mirror_nodes)),
                    torch.cat((edge_features, mirror_edges)),
                    torch.cat((adjacency, adjacency)),
                    torch.cat((active, active)),
                    detach_coordination=detach_coordination,
                )
                def combine(value, sign):
                    original, mirror = value.chunk(2, dim=0)
                    return (original + sign * mirror) * 0.5
            else:
                orig_out = self._single_forward(node_features, edge_features, adjacency, active,
                                                detach_coordination=detach_coordination)
                mir_out = self._single_forward(mirror_nodes, mirror_edges, adjacency, active,
                                               detach_coordination=detach_coordination)
                outputs = tuple(
                    None if a is None else (a, b) for a, b in zip(orig_out, mir_out, strict=True)
                )
                def combine(pair, sign):
                    original, mirror = pair
                    return (original + sign * mirror) * 0.5

            logits, speed, alt_logits, altitude, raw_heading, dual, rho, willingness, altitude_dual, altitude_rho = outputs
            logits, speed, rho, willingness, altitude_rho = (
                combine(value, 1) for value in (logits, speed, rho, willingness, altitude_rho)
            )
            if self.decoupled_altitude:
                alt_logits = combine(alt_logits, 1)
                altitude = decode_decoupled_altitude(alt_logits)
            else:
                altitude = combine(altitude, 1)
                alt_logits = combine(alt_logits, 1)
            speed_warm_dual = combine(dual, 1)
            altitude_warm_dual = combine(altitude_dual, 1)
            raw_heading, dual, altitude_dual = (combine(value, -1) for value in (raw_heading, dual, altitude_dual))
        else:
            (logits, speed, alt_logits, altitude, raw_heading, dual, rho, willingness,
             altitude_dual, altitude_rho) = self._single_forward(
                node_features, edge_features, adjacency, active, detach_coordination=detach_coordination,
            )
            if self.decoupled_altitude:
                altitude = decode_decoupled_altitude(alt_logits)
        deadband_heading = torch.where(raw_heading.abs() >= 0.05, raw_heading, 0.0)
        heading = raw_heading + (deadband_heading - raw_heading).detach()
        if self.training and not deterministic:
            sampling_logits = logits if sampling_temperature == 1.0 else logits / sampling_temperature
            mode = F.gumbel_softmax(sampling_logits, tau=temperature, hard=True)
        else:
            mode = F.one_hot(logits.argmax(dim=-1), num_classes=4).to(logits.dtype)
        policy = Policy(logits, mode, speed, altitude, heading, dual, rho, willingness, altitude_dual, altitude_rho,
                        speed_warm_dual, altitude_warm_dual)
        if self.decoupled_altitude:
            policy._altitude_logits = alt_logits
        return policy


class Critic(nn.Module):
    def __init__(self, width=256, action_features=8, **architecture):
        super().__init__()
        self.encoder = GraphFormer(node_features=24 + action_features, width=width, **architecture)
        self.value = nn.Sequential(nn.Linear(width + action_features, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, node_features, edge_features, adjacency, active, action, *, risk_head=None,
                raw_value_head=None, raw_airspaces=None):
        nodes, _ = self.encoder(torch.cat((node_features, action), dim=-1), edge_features, adjacency, active)
        features = torch.cat((nodes, action), dim=-1)
        if raw_value_head is None:
            value = self.value(features)
        elif raw_airspaces is None:
            value = raw_value_head(features)
        else:
            value = torch.where(raw_airspaces[:, None, None], raw_value_head(features), self.value(features))
        value = value.squeeze(-1).masked_fill(~active, 0.0)
        return value if risk_head is None else (value, risk_head(features).squeeze(-1))


class TwinCritic(nn.Module):
    def __init__(self, **architecture):
        super().__init__()
        self.first = Critic(**architecture)
        self.second = Critic(**architecture)

    def forward(self, node_features, edge_features, adjacency, active, action, *, risk_heads=(None, None),
                raw_value_heads=(None, None), raw_airspaces=None):
        inputs = (node_features, edge_features, adjacency, active, action)
        return (
            self.first(*inputs, risk_head=risk_heads[0], raw_value_head=raw_value_heads[0], raw_airspaces=raw_airspaces),
            self.second(*inputs, risk_head=risk_heads[1], raw_value_head=raw_value_heads[1], raw_airspaces=raw_airspaces),
        )
