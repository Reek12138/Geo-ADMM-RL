"""ICML 2026 SARL (Gu et al.) evaluation bridge for Geo-ADMM-RL native BlueSky benchmarks.

Provides:
- ``GraphAttention`` & ``SparseActor``: Exact paper-aligned 20D-ego / 15D-neighbor PERG + SC-MoE actor.
- ``build_sarl_actor``: Loads a PyTorch ``actor.pth`` checkpoint produced by ``baselines/sarl/``.
- ``extract_sarl_obs``: Builds paper-CTDE ego/neighbor observations from live native BlueSky ``traf``.
- ``apply_sarl_kss_and_recovery``: Applies the official KSS heuristic kinematic safety shield and
  conflict-free LNAV route-rejoin recovery.
"""

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GraphAttention(nn.Module):
    """Multi-head ego-to-neighbor graph attention used by SARL's PERG encoder."""

    def __init__(self, ego_dim: int, neighbor_dim: int, width: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.ego = nn.Linear(ego_dim, width)
        self.neighbor = nn.Linear(neighbor_dim, width)
        self.ego_scores = nn.Parameter(torch.empty(heads, self.head_width))
        self.neighbor_scores = nn.Parameter(torch.empty(heads, self.head_width))
        nn.init.xavier_uniform_(self.ego_scores)
        nn.init.xavier_uniform_(self.neighbor_scores)

    def forward(self, ego: torch.Tensor, neighbors: torch.Tensor, mask: torch.Tensor):
        batch, count, _ = neighbors.shape
        query = self.ego(ego).reshape(batch, self.heads, self.head_width)
        values = self.neighbor(neighbors).reshape(batch, count, self.heads, self.head_width)
        logits = F.leaky_relu(
            (query * self.ego_scores).sum(-1).unsqueeze(1)
            + (values * self.neighbor_scores).sum(-1),
            negative_slope=0.2,
        )
        valid = mask.bool().unsqueeze(-1)
        logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
        weights = logits.softmax(dim=1).masked_fill(~valid, 0)
        context = (weights.unsqueeze(-1) * values).sum(dim=1).flatten(1)
        return context, weights


class SparseActor(nn.Module):
    """Exact ICML 2026 SARL Sparse-Control Mixture-of-Experts (SC-MoE) Actor."""

    def __init__(self, ego_dim: int = 20, neighbor_dim: int = 15, width: int = 128):
        super().__init__()
        self.gat = GraphAttention(ego_dim, neighbor_dim, width)
        self.shared = nn.Sequential(nn.Linear(ego_dim + width, width), nn.ReLU())
        self.router = nn.Linear(width, 4)
        self.speed = nn.Linear(width, 1)
        self.altitude = nn.Linear(width, 3)
        self.heading = nn.Linear(width, 1)
        self.register_buffer("flight_levels", torch.tensor([-1.0, 0.0, 1.0]))

    def forward(self, ego: torch.Tensor, neighbors: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        context, _ = self.gat(ego, neighbors, mask)
        shared = self.shared(torch.cat((ego, context), dim=-1))
        logits = self.router(shared)
        gate = F.one_hot(logits.argmax(-1), num_classes=4).to(logits.dtype)
        altitude = (self.altitude(shared).softmax(dim=-1) * self.flight_levels).sum(-1)
        experts = torch.stack(
            (
                self.speed(shared).tanh().squeeze(-1),
                altitude,
                self.heading(shared).tanh().squeeze(-1),
            ),
            dim=-1,
        )
        return gate[..., 1:] * experts


def build_sarl_actor(ckpt_path: str | Path, device: torch.device) -> SparseActor:
    """Instantiate and load a trained SARL ``SparseActor`` checkpoint."""
    model = SparseActor(20, 15, 128).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r1, r2 = math.radians(lat1), math.radians(lat2)
    dlat = r2 - r1
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat * 0.5) ** 2 + math.cos(r1) * math.cos(r2) * math.sin(dlon * 0.5) ** 2
    return 6371.0 * 2.0 * math.atan2(math.sqrt(max(0.0, a)), math.sqrt(max(0.0, 1.0 - a)))


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r1, r2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(r2)
    x = math.cos(r1) * math.sin(r2) - math.sin(r1) * math.cos(r2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _cpa_2d(p_n: float, p_e: float, v_n: float, v_e: float) -> tuple[float, float]:
    v2 = v_n * v_n + v_e * v_e
    if v2 < 1e-9:
        return 0.0, math.hypot(p_n, p_e)
    t = -(p_n * v_n + p_e * v_e) / v2
    if t < 0.0:
        return 0.0, math.hypot(p_n, p_e)
    return t, math.hypot(p_n + t * v_n, p_e + t * v_e)


def extract_sarl_obs(traf, env, max_n: int):
    """Build paper-CTDE SARL ``(ego[N,20], neigh[N,K,15], mask[N,K], active[N])`` from live BlueSky ``traf``."""
    n_live = int(traf.ntraf)
    k_max = max(5, max_n - 1)
    ego_out = np.zeros((max_n, 20), dtype=np.float32)
    neigh_out = np.zeros((max_n, k_max, 15), dtype=np.float32)
    mask_out = np.zeros((max_n, k_max), dtype=np.float32)
    active_out = np.zeros((max_n,), dtype=np.bool_)
    if n_live == 0:
        return ego_out, neigh_out, mask_out, active_out

    lats = traf.lat
    lons = traf.lon
    cas_kts = traf.cas * 1.94384449
    alts_ft = traf.alt * 3.2808399
    hdgs = traf.hdg
    trks = traf.trk
    gss = traf.gs
    lnavs = traf.swlnav
    slots = env.ac_slot

    lat_rad = np.deg2rad(lats)
    lon_rad = np.deg2rad(lons)
    trk_rad = np.deg2rad(trks)
    vel_ne = gss[:, None] * np.stack((np.cos(trk_rad), np.sin(trk_rad)), axis=-1)
    norm_log_scale = math.log(1.0 + 50.0)

    for i in range(n_live):
        s_idx = int(slots[i])
        active_out[s_idx] = True
        lat_i, lon_i = float(lats[i]), float(lons[i])
        spd_i, alt_i, hdg_i = float(cas_kts[i]), float(alts_ft[i]), float(hdgs[i])
        s_lat, s_lon = float(env.ac_orig_lat[i]), float(env.ac_orig_lon[i])
        e_lat, e_lon = float(env.ac_goal_lat[i]), float(env.ac_goal_lon[i])
        tgt_alt = float(env.ac_target_alt_ft[i])

        route_dist = _haversine_km(s_lat, s_lon, e_lat, e_lon)
        route_hdg = _bearing_deg(s_lat, s_lon, e_lat, e_lon)
        if route_dist < 1e-3:
            progress, xtk_km = 1.0, 0.0
        else:
            d_start = _haversine_km(s_lat, s_lon, lat_i, lon_i)
            b_start = _bearing_deg(s_lat, s_lon, lat_i, lon_i)
            ang = math.radians(b_start - route_hdg)
            progress = (d_start * math.cos(ang)) / route_dist
            xtk_km = d_start * math.sin(ang)

        b_goal = _bearing_deg(lat_i, lon_i, e_lat, e_lon)
        hdg_err = (b_goal - hdg_i + 180.0) % 360.0 - 180.0

        dlat_km = (e_lat - lat_i) * 111.0
        dlon_km = (e_lon - lon_i) * 111.0 * math.cos(math.radians(0.5 * (lat_i + e_lat)))
        h_rad = math.radians(hdg_i)
        ch, sh = math.cos(h_rad), math.sin(h_rad)
        x_ego = dlat_km * ch + dlon_km * sh
        y_ego = dlon_km * ch - dlat_km * sh
        gx = float(np.clip(math.copysign(math.log(1.0 + abs(x_ego)) / norm_log_scale, x_ego), -1.0, 1.0))
        gy = float(np.clip(math.copysign(math.log(1.0 + abs(y_ego)) / norm_log_scale, y_ego), -1.0, 1.0))

        bg_rad, he_rad = math.radians(b_goal), math.radians(hdg_err)
        ego_out[s_idx] = [
            2.0 * (lat_i + 90.0) / 180.0 - 1.0,
            2.0 * (lon_i + 180.0) / 360.0 - 1.0,
            2.0 * (spd_i - 200.0) / 100.0 - 1.0,
            2.0 * (alt_i - 20000.0) / 1000.0 - 1.0,
            math.sin(h_rad), math.cos(h_rad),
            2.0 * (s_lat + 90.0) / 180.0 - 1.0,
            2.0 * (s_lon + 180.0) / 360.0 - 1.0,
            2.0 * (e_lat + 90.0) / 180.0 - 1.0,
            2.0 * (e_lon + 180.0) / 360.0 - 1.0,
            float(np.clip(progress, -0.5, 1.5)),
            float(np.clip(xtk_km / 20.0, -1.0, 1.0)),
            math.sin(bg_rad), math.cos(bg_rad),
            math.sin(he_rad), math.cos(he_rad),
            float(np.clip((alt_i - tgt_alt) / 3000.0, -1.0, 1.0)),
            1.0 if lnavs[i] else 0.0,
            gx, gy,
        ]

        nbrs = []
        for j in range(n_live):
            if i == j:
                continue
            d_km = _haversine_km(lat_i, lon_i, float(lats[j]), float(lons[j]))
            if d_km < 50.0:
                nbrs.append((d_km, j))
        nbrs.sort(key=lambda x: x[0])
        nbrs = nbrs[:k_max]
        for p_idx, (_, j) in enumerate(nbrs):
            n_lat, n_lon = float(lats[j]), float(lons[j])
            n_spd, n_alt, n_hdg = float(cas_kts[j]), float(alts_ft[j]), float(hdgs[j])
            avg_lat_r = math.radians(0.5 * (lat_i + n_lat))
            dl_lat = (n_lat - lat_i) * 111.0
            dl_lon = (n_lon - lon_i) * 111.0 * math.cos(avg_lat_r)
            dist_km = math.hypot(dl_lat, dl_lon)
            b_to_n = math.degrees(math.atan2(dl_lon, dl_lat))
            rel_rad = math.radians(b_to_n - route_hdg)
            fx = float(np.clip((dist_km * math.cos(rel_rad)) / (0.3 * 111.0), -3.0, 3.0))
            fy = float(np.clip((dist_km * math.sin(rel_rad)) / (0.3 * 111.0), -3.0, 3.0))
            nh_rad = math.radians(n_hdg)
            hp_rad = math.radians(_bearing_deg(lat_i, lon_i, n_lat, n_lon))
            flag_val = 1.0 if abs(alt_i - n_alt) < 300.0 else 0.0
            id_rank = 1.0 if int(slots[i]) > int(slots[j]) else -1.0

            north_m = 6_371_000.0 * (lat_rad[j] - lat_rad[i])
            east_m = 6_371_000.0 * (lon_rad[j] - lon_rad[i]) * math.cos(0.5 * (lat_rad[j] + lat_rad[i]))
            dv_n = float(vel_ne[j, 0] - vel_ne[i, 0])
            dv_e = float(vel_ne[j, 1] - vel_ne[i, 1])
            v2 = dv_n * dv_n + dv_e * dv_e
            tcpa = float(np.clip(-(north_m * dv_n + east_m * dv_e) / max(v2, 1e-9), 0.0, 120.0))
            dcpa = math.hypot(north_m + tcpa * dv_n, east_m + tcpa * dv_e)

            neigh_out[s_idx, p_idx] = [
                2.0 * (n_lat + 90.0) / 180.0 - 1.0,
                2.0 * (n_lon + 180.0) / 360.0 - 1.0,
                2.0 * (n_spd - 200.0) / 100.0 - 1.0,
                2.0 * (n_alt - 20000.0) / 1000.0 - 1.0,
                math.sin(nh_rad), math.cos(nh_rad),
                flag_val, id_rank, fx, fy,
                math.sin(hp_rad), math.cos(hp_rad),
                float(np.clip(math.sqrt(v2) / 200.0, 0.0, 3.0)),
                tcpa / 120.0,
                float(np.clip(dcpa / 20_000.0, 0.0, 3.0)),
            ]
            mask_out[s_idx, p_idx] = 1.0

    return ego_out, neigh_out, mask_out, active_out


def apply_sarl_kss_and_recovery(traf, env, raw_actions: np.ndarray, rejoin_set: set[int]) -> tuple[np.ndarray, int]:
    """Apply official SARL KSS kinematic safety shield + conflict-free LNAV route recovery."""
    n_live = int(traf.ntraf)
    if n_live == 0:
        return raw_actions, 0

    executed = raw_actions.copy()
    interventions = 0
    lats, lons = traf.lat, traf.lon
    alts_ft = traf.alt * 3.2808399
    trks = np.deg2rad(traf.trk)
    gss = traf.gs
    slots = env.ac_slot
    v_n = gss * np.cos(trks)
    v_e = gss * np.sin(trks)

    for i in range(n_live):
        si = int(slots[i])
        raw_a = raw_actions[0, si].copy()
        safe_a = raw_a.copy()
        level = 0

        min_dcpa = 99999.0
        min_tcpa = 99999.0
        crit_slot = -1
        near_peers = []

        for j in range(n_live):
            if i == j:
                continue
            d_km = _haversine_km(float(lats[i]), float(lons[i]), float(lats[j]), float(lons[j]))
            if d_km >= 50.0:
                continue
            near_peers.append(j)
            if abs(float(alts_ft[i] - alts_ft[j])) >= 300.0:
                continue
            b_rad = math.radians(_bearing_deg(float(lats[i]), float(lons[i]), float(lats[j]), float(lons[j])))
            pn = d_km * 1000.0 * math.cos(b_rad)
            pe = d_km * 1000.0 * math.sin(b_rad)
            tcpa, dcpa = _cpa_2d(pn, pe, float(v_n[j] - v_n[i]), float(v_e[j] - v_e[i]))
            if 0.0 < tcpa < 120.0 and dcpa < min_dcpa:
                min_dcpa = dcpa
                min_tcpa = tcpa
                crit_slot = int(slots[j])

        if min_dcpa < 5000.0:
            if min_dcpa < 1000.0 or min_tcpa < 30.0:
                level = 2
                safe_a[0] = 0.0
                safe_a[1] = 1.0 if si > crit_slot else -1.0
                safe_a[2] = 0.0
            else:
                level = 1
                safe_a[0] = -0.2
                safe_a[2] = 1.0

        pred_alt = float(alts_ft[i]) + safe_a[1] * 300.0
        if pred_alt < 20000.0 and safe_a[1] < -0.1:
            safe_a[1] = 0.0
        elif pred_alt > 21000.0 and safe_a[1] > 0.1:
            safe_a[1] = 0.0

        if level > 0:
            interventions += 1
        executed[0, si] = safe_a

        if raw_a[2] != 0.0:
            rejoin_set.discard(si)
        else:
            if level > 0 and safe_a[2] != 0.0 and bool(traf.swlnav[i]):
                rejoin_set.add(si)
            if level == 0 and si in rejoin_set:
                b_goal_rad = math.radians(
                    _bearing_deg(float(lats[i]), float(lons[i]), float(env.ac_goal_lat[i]), float(env.ac_goal_lon[i]))
                )
                own_gn = float(gss[i]) * math.cos(b_goal_rad)
                own_ge = float(gss[i]) * math.sin(b_goal_rad)
                clear = True
                for j in near_peers:
                    if abs(float(alts_ft[i] - alts_ft[j])) >= 300.0:
                        continue
                    d_km = _haversine_km(float(lats[i]), float(lons[i]), float(lats[j]), float(lons[j]))
                    b_rad = math.radians(_bearing_deg(float(lats[i]), float(lons[i]), float(lats[j]), float(lons[j])))
                    pn = d_km * 1000.0 * math.cos(b_rad)
                    pe = d_km * 1000.0 * math.sin(b_rad)
                    tcpa, _ = _cpa_2d(pn, pe, float(v_n[j] - own_gn), float(v_e[j] - own_ge))
                    w = float(np.clip(tcpa, 0.0, 120.0))
                    if math.hypot(pn + w * float(v_n[j] - own_gn), pe + w * float(v_e[j] - own_ge)) < 5000.0:
                        clear = False
                        break
                if clear:
                    route = traf.ap.route[i]
                    if route.wpname:
                        route.direct(i, route.wpname[-1])
                    traf.swlnav[i] = True
                    rejoin_set.discard(si)

    return executed, interventions
