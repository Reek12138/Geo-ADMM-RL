"""Classical geometric 3D conflict resolution baselines for native BlueSky benchmarks.

Implements:
- ``uncontrolled_commands``: Zero-control lower bound (nominal straight-line flight).
- ``mvp_3d_commands``: 3D Modified Voltage Potential (Hoekstra / BlueSky classic potential field).
- ``vo_3d_commands``: 3D Reciprocal Velocity Obstacle / ORCA-3D discrete maneuver selection with
  per-aircraft climb kinematics and ±20 km corridor boundary awareness.
"""

import math
import numpy as np


def _corridor_heading_cmd(nodes_np: np.ndarray, active_np: np.ndarray) -> np.ndarray:
    """Proportional heading recovery when LNAV is off or cross-track deviation is significant."""
    sin_e = nodes_np[:, 5]
    cos_e = nodes_np[:, 6]
    lnav = nodes_np[:, 8]
    ct = nodes_np[:, 9]
    err_deg = np.degrees(np.arctan2(sin_e, cos_e))
    need = active_np & ((lnav < 0.5) | (np.abs(ct) > 0.35)) & (np.abs(err_deg) > 0.6)
    cmd = np.clip(err_deg / 5.0, -1.0, 1.0)
    return np.where(need, cmd, 0.0)


def uncontrolled_commands(aircraft: int) -> np.ndarray:
    """Return zero control commands with shape ``[1, aircraft, 3]``."""
    return np.zeros((1, aircraft, 3), dtype=np.float32)


def mvp_3d_commands(
    phys_np: tuple[np.ndarray, ...],
    nodes_np: np.ndarray,
    active_np: np.ndarray,
    horizon_s: float = 150.0,
) -> np.ndarray:
    """Compute single-axis 3D Modified Voltage Potential (MVP-3D) repulsion commands.

    Parameters
    ----------
    phys_np:
        Tuple ``(pos, dir_, spd, vz, ...)`` with batch dimension 1.
    nodes_np:
        Node feature tensor ``[1, N, 24]`` (uses indices 5, 6, 8, 9 for heading error, LNAV, cross-track).
    active_np:
        Boolean active aircraft mask ``[N]``.
    horizon_s:
        CPA conflict lookahead horizon in seconds.

    Returns
    -------
    np.ndarray
        Normalized single-axis commands ``[1, N, 3]`` in ``[-1, 1]`` for ``(speed, altitude, heading)``.
    """
    pos = phys_np[0][0]
    dir_ = phys_np[1][0]
    spd = phys_np[2][0]
    vz = phys_np[3][0]
    n_ac = pos.shape[0]
    vel_xy = dir_ * spd[:, None]
    vel = np.concatenate([vel_xy, vz[:, None]], axis=-1)

    r_h = 5220.0
    r_v = 96.0
    cmd = np.zeros((n_ac, 3), dtype=np.float32)
    nav_hdg = _corridor_heading_cmd(nodes_np[0], active_np)

    for i in range(n_ac):
        if not active_np[i]:
            continue
        rep_xy = np.zeros(2, dtype=np.float64)
        rep_z = 0.0
        has_conf = False
        for j in range(n_ac):
            if i == j or not active_np[j]:
                continue
            dp = pos[i] - pos[j]
            dv = vel[i] - vel[j]
            dv_h2 = float(dv[0] * dv[0] + dv[1] * dv[1])
            t_cpa = 0.0 if dv_h2 < 1e-6 else float(np.clip(-(dp[0] * dv[0] + dp[1] * dv[1]) / dv_h2, 0.0, horizon_s))
            cpa_xy = dp[:2] + dv[:2] * t_cpa
            cpa_z = dp[2] + dv[2] * t_cpa
            dh = float(np.hypot(cpa_xy[0], cpa_xy[1]))
            dz = abs(float(cpa_z))
            if dh < r_h and dz < r_v:
                has_conf = True
                t_eff = max(t_cpa, 6.0)
                if dh < 1.0:
                    n_xy = np.array([dir_[i, 1], -dir_[i, 0]], dtype=np.float64)
                else:
                    n_xy = cpa_xy / dh
                rep_xy += n_xy * ((r_h - dh) / t_eff)
                z_sign = 1.0 if (cpa_z > 1.0 or (abs(cpa_z) <= 1.0 and i > j)) else -1.0
                if z_sign > 0 and pos[i, 2] > 275.0:
                    z_sign = -1.0
                elif z_sign < 0 and pos[i, 2] < 30.0:
                    z_sign = 1.0
                rep_z += z_sign * ((r_v - dz) / t_eff)

        if not has_conf:
            if abs(nav_hdg[i]) > 0.05:
                cmd[i, 2] = float(nav_hdg[i])
            continue

        ct = float(nodes_np[0, i, 9])
        can_up = pos[i, 2] < 275.0
        can_dn = pos[i, 2] > 30.0
        want_v = (rep_z > 0 and can_up) or (rep_z < 0 and can_dn)
        along_rep = float(rep_xy[0] * dir_[i, 0] + rep_xy[1] * dir_[i, 1])
        cross_rep = float(rep_xy[0] * dir_[i, 1] - rep_xy[1] * dir_[i, 0])

        if want_v and (abs(rep_z) * 45.0 >= abs(cross_rep) * 0.65 or abs(ct) > 0.72):
            cmd[i, 1] = float(np.clip(np.sign(rep_z) * min(1.0, max(0.45, abs(rep_z) / 3.0)), -1.0, 1.0))
        elif abs(cross_rep) >= abs(along_rep) * 0.75:
            hdg_dir = 1.0 if cross_rep >= 0 else -1.0
            if ct > 0.78 and hdg_dir > 0:
                hdg_dir = -1.0
            elif ct < -0.78 and hdg_dir < 0:
                hdg_dir = 1.0
            cmd[i, 2] = float(hdg_dir * min(1.0, max(0.6, abs(cross_rep) / 15.0)))
        else:
            cmd[i, 0] = float(np.clip(along_rep / 4.0, -1.0, 1.0))

    return cmd[None, :, :]


def vo_3d_commands(
    phys_np: tuple[np.ndarray, ...],
    nodes_np: np.ndarray,
    active_np: np.ndarray,
    kin_np: np.ndarray | None = None,
    horizon_s: float = 150.0,
) -> np.ndarray:
    """Compute 3D Velocity Obstacle (VO-3D / ORCA-3D) conflict-minimizing single-axis commands.

    Evaluates a 3D lattice of single-axis speed, altitude, and heading maneuvers over multi-horizon
    samples (6–132 s), accounting for per-aircraft default vertical speed ``kin_np[..., 0]`` and
    corridor cross-track limits.
    """
    pos = phys_np[0][0]
    dir_ = phys_np[1][0]
    spd = phys_np[2][0]
    vz = phys_np[3][0]
    n_ac = pos.shape[0]
    vel_xy = dir_ * spd[:, None]
    r_h = 5220.0
    r_v = 96.0
    cmd = np.zeros((n_ac, 3), dtype=np.float32)
    nav_hdg = _corridor_heading_cmd(nodes_np[0], active_np)

    cands = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.45, 0.0), (0.0, -0.45, 0.0),
        (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (0.0, 0.0, 0.5), (0.0, 0.0, -0.5),
    ]
    eval_ts = np.array([t for t in (6.0, 12.0, 24.0, 42.0, 66.0, 96.0, 132.0) if t <= horizon_s + 1.0], dtype=np.float64)

    for i in range(n_ac):
        if not active_np[i]:
            continue
        nbrs = []
        for j in range(n_ac):
            if i == j or not active_np[j]:
                continue
            dp = pos[i] - pos[j]
            if abs(dp[0]) + abs(dp[1]) < 65000.0:
                nbrs.append(j)
        if not nbrs:
            if abs(nav_hdg[i]) > 0.05:
                cmd[i, 2] = float(nav_hdg[i])
            continue

        vs_i = float(kin_np[0, i, 0]) if kin_np is not None else 7.62
        ct = float(nodes_np[0, i, 9])
        hdg0 = math.atan2(float(dir_[i, 0]), float(dir_[i, 1]))

        def score_cand(u_s: float, u_a: float, u_h: float) -> tuple[int, float]:
            s_new = float(np.clip(spd[i] + u_s * 4.5 * 0.514444 * 1.375, 110.0, 235.0))
            z_tgt = float(np.clip(pos[i, 2] + u_a * 91.44, 0.0, 304.8))
            ang = hdg0 + math.radians(u_h * 5.0)
            vx_i = s_new * math.sin(ang)
            vy_i = s_new * math.cos(ang)

            conflicts = 0
            worst_pen = 0.0
            for j in nbrs:
                vx_j, vy_j, vz_j = float(vel_xy[j, 0]), float(vel_xy[j, 1]), float(vz[j])
                for t in eval_ts:
                    dz_rem = z_tgt - float(pos[i, 2])
                    z_i = float(pos[i, 2]) + math.copysign(min(abs(dz_rem), vs_i * t), dz_rem)
                    z_j = float(np.clip(pos[j, 2] + vz_j * min(t, 18.0), 0.0, 304.8))
                    dz = abs(z_i - z_j)
                    if dz >= r_v:
                        continue
                    dx = float(pos[i, 0] - pos[j, 0]) + (vx_i - vx_j) * t
                    dy = float(pos[i, 1] - pos[j, 1]) + (vy_i - vy_j) * t
                    dh = math.hypot(dx, dy)
                    if dh < r_h:
                        conflicts += 1
                        pen = (1.0 - dh / r_h) * (1.0 - dz / r_v) * (1.0 + 30.0 / (t + 6.0))
                        if pen > worst_pen:
                            worst_pen = pen
            pred_ct = ct + (u_h * 0.04)
            wall_pen = max(0.0, abs(pred_ct) - 0.80) * 5.0
            act_pen = 0.02 * abs(u_s) + 0.04 * abs(u_a) + 0.08 * abs(u_h)
            return (conflicts, worst_pen + wall_pen + act_pen)

        hold_sc = score_cand(0.0, 0.0, 0.0)
        if hold_sc[0] == 0:
            if abs(nav_hdg[i]) > 0.05:
                nav_sc = score_cand(0.0, 0.0, float(nav_hdg[i]))
                if nav_sc[0] == 0:
                    cmd[i, 2] = float(nav_hdg[i])
            continue

        best_c = (0.0, 0.0, 0.0)
        best_sc = hold_sc
        for c in cands[1:]:
            sc = score_cand(*c)
            if sc < best_sc:
                best_sc = sc
                best_c = c
        cmd[i, :] = best_c

    return cmd[None, :, :]
