"""Decentralized gap-tick MPC using passive ADS-B tracks and accelerated vertical kinematics."""

from math import radians

import torch

from core.conflict_graph import _ball_interval, closest_approach, greedy_colors
from envs.bluesky_graph import CROSS_TRACK_NODE_FEATURE, SCALE
from envs.bluesky_safety import (
    PhysicalState, _active_pairs, _forecast_command, _four_stack_targets, _outward_wall_risk,
    _predicted_cross_track, accelerated_vertical_clearance, corridor_boundary_shield, emergency_3d_escape,
)
from envs.observations import LAYER

_VERTICAL_RATE = 7.62
_VERTICAL_ACCEL = 1.524


def _predicted_clearance(own, own_vs, other, other_vs, active, *, margin=0.0, return_horizontal_penetration=False,
                         imminent_horizon=65.0, horizon=SCALE.horizon, rate_own=_VERTICAL_RATE,
                         rate_other=_VERTICAL_RATE, horizontal_buffer=0.0):
    position = own.position[..., :2].unsqueeze(-2) - other.position[..., :2].unsqueeze(-3)
    a = own.direction[..., :2] * own.ground_speed.unsqueeze(-1)
    b = other.direction[..., :2] * other.ground_speed.unsqueeze(-1)
    velocity = a.unsqueeze(-2) - b.unsqueeze(-3)
    radius = SCALE.horizontal_radius + float(horizontal_buffer)
    lo, hi, across = _ball_interval(position, velocity, radius, horizon)
    clearance = accelerated_vertical_clearance(
        own.position[..., 2], own_vs, own.selected_altitude,
        other.position[..., 2], other_vs, other.selected_altitude,
        lo, hi, rate_a=rate_own, rate_b=rate_other,
    )
    overlap = across & _active_pairs(active).unsqueeze(1)
    raw_shortfall = (LAYER - clearance).masked_fill(~overlap, 0.0).clamp_min(0.0)
    buf_shortfall = (LAYER + margin - clearance).masked_fill(~overlap, 0.0).clamp_min(0.0)
    if not return_horizontal_penetration:
        return raw_shortfall > 1e-4, buf_shortfall > 1e-4, buf_shortfall
    h_cpa, _, _ = closest_approach(position, velocity, horizon)
    raw_mask = overlap & (raw_shortfall > 1e-4)
    imm_mask = raw_mask & (lo <= float(imminent_horizon))
    h_weight = torch.where(imm_mask, 2.0, 1.0)
    h_pen = h_weight * (radius + 500.0 - h_cpa).clamp_min(0.0).masked_fill(
        ~raw_mask, 0.0,
    ) / SCALE.horizontal_radius
    return raw_shortfall > 1e-4, buf_shortfall > 1e-4, buf_shortfall, h_pen, imm_mask


def corridor_recovery_heading(nodes, previous_cross_track, control_dt, *, recover_off_course=False,
                              horizon=SCALE.horizon, s8_shield=False):
    """Turn toward the destination when local track predicts a corridor exit (or safe off-course recovery in S6/S8)."""
    current = nodes[..., CROSS_TRACK_NODE_FEATURE].abs()
    if previous_cross_track is None:
        return torch.zeros_like(current)
    outward = (current - previous_cross_track.abs()) / control_dt
    projected = current + float(horizon) * outward.clamp_min(0.0)
    error = torch.atan2(nodes[..., 5], nodes[..., 6])
    if s8_shield:
        isolated = nodes[..., 21] <= 1e-6
        recover = (nodes[..., 8] <= 0.5) & (
            ((outward > 0.0) & (projected >= 0.72) & (error.abs() > radians(2.0)))
            | ((current >= 0.72) & (error.abs() > radians(3.0)))
            | (isolated & ((error.abs() > radians(8.0)) | ((outward > 0.0) & (projected >= 0.72) & (error.abs() > radians(2.0)))))
        )
    elif recover_off_course:
        isolated = nodes[..., 21] <= 1e-6  # zero neighbors in conflict graph -> guaranteed zero simultaneous-turn pf!
        recover = (nodes[..., 8] <= 0.5) & (
            ((outward > 0.0) & (projected >= 1.0) & (error.abs() > radians(2.0)))
            | (isolated & ((error.abs() > radians(8.0)) | ((outward > 0.0) & (projected >= 0.78) & (error.abs() > radians(2.0)))))
        )
    else:
        recover = (nodes[..., 8] <= 0.5) & (outward > 0.0) & (projected >= 1.0) & (error.abs() > radians(2.0))
    return (error / radians(5.0)).clamp(-1.0, 1.0).masked_fill(~recover, 0.0)


def plan_gap_maneuver(physical, active, proposal, *, margin=6.0, route_heading=None, return_conflict_mask=False,
                      return_feasible_mask=False, tie_colors=None, horizontal_progress=False, imminent_horizon=65.0,
                      nodes=None, horizon=SCALE.horizon, kinematics=None, align_horizon=False,
                      emergency_3d_escape_enabled=None, s8_shield=False):
    """Choose a decentralized gap-tick action from passive ADS-B tracks alone.

    Each aircraft relies exclusively on locally sensed tracks (no inter-aircraft
    communication or centralized joint rollback):
      - Evaluates speed/altitude candidates with exact accelerated vertical
        kinematics (optionally per-aircraft heterogeneous) and a configurable
        vertical clearance margin (plus S8 geodesic horizontal buffer and
        4-stack lattice / micro-nudge altitude options).
      - Breaks vertical symmetry deterministically from relative altitude (tie-
        broken by color/slot) and verifies every candidate against both nominal
        neighbors and neighbors executing their deterministic vertical sense.
      - Evaluates bounded heading candidates when speed or altitude cannot clear a conflict.
      - Optionally triggers last-24..28s multi-axis 3D emergency TCAS-RA fallback when an
        imminent 3D collision remains unresolved.
    """
    batch, aircraft, _ = proposal.shape
    device, dtype = proposal.device, proposal.dtype
    eff_horizon = float(horizon) if (align_horizon or horizon != SCALE.horizon) else SCALE.horizon
    h_buf = 220.0 if s8_shield else 0.0
    wall_threshold = 0.78 if s8_shield else 0.85
    wall_horizon_s = 55.0 if s8_shield else 45.0
    if emergency_3d_escape_enabled is None:
        emergency_3d_escape_enabled = bool(s8_shield)
    if s8_shield:
        horizontal_progress = True
    vs_rate = _VERTICAL_RATE if kinematics is None else kinematics.to(device=device, dtype=dtype)[..., 0]
    rate_1 = vs_rate.unsqueeze(1) if torch.is_tensor(vs_rate) else vs_rate
    if s8_shield:
        base_axes = proposal.new_tensor([
            [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
            [0.0, 0.52, 0.0], [0.0, -0.52, 0.0],
            [0.0, 0.28, 0.0], [0.0, -0.28, 0.0],
        ])
        hdg_axes = proposal.new_tensor([
            [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        ])
        z_now = physical[0][..., 2].to(dtype=dtype)
        slot_down, slot_up = _four_stack_targets(z_now)
        inc_up = ((slot_up - z_now) / LAYER).clamp(0.0, 1.0)
        inc_down = ((slot_down - z_now) / LAYER).clamp(-1.0, 0.0)
        zero_ch = torch.zeros_like(inc_up)
        stack_moves = torch.stack((
            torch.stack((zero_ch, inc_up, zero_ch), dim=-1),
            torch.stack((zero_ch, inc_down, zero_ch), dim=-1),
        ), dim=1)
        moves = torch.cat((
            base_axes[None, :, None, :].expand(batch, -1, aircraft, -1),
            stack_moves,
            hdg_axes[None, :, None, :].expand(batch, -1, aircraft, -1),
        ), dim=1)
    else:
        axes = proposal.new_tensor([
            [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        ])
        moves = axes[None, :, None, :].expand(batch, -1, aircraft, -1)
    hold = torch.zeros_like(proposal)
    state = PhysicalState(*(value.unsqueeze(1) for value in physical))
    nominal = _forecast_command(state, hold.unsqueeze(1), dense=False, kinematics=kinematics)
    true_vs = state.vertical_speed

    baseline_raw, baseline_buf, _ = _predicted_clearance(
        nominal, true_vs, nominal, true_vs, active, margin=margin,
        horizon=eff_horizon, rate_own=rate_1, rate_other=rate_1, horizontal_buffer=h_buf,
    )
    if h_buf > 0.0:
        audit_baseline_raw, _, _ = _predicted_clearance(
            nominal, true_vs, nominal, true_vs, active, margin=0.0,
            horizon=eff_horizon, rate_own=rate_1, rate_other=rate_1, horizontal_buffer=0.0,
        )
    else:
        audit_baseline_raw = baseline_raw
    nominal_conflict = baseline_buf.squeeze(1)
    in_conflict = nominal_conflict.any(dim=-1)
    if route_heading is not None:
        recover = ~in_conflict & (proposal[..., 2].abs() <= 0.05) & (route_heading.abs() > 0.05)
        turn = torch.stack((hold[..., 0], hold[..., 1], route_heading.to(dtype)), dim=-1)
        proposal = torch.where(recover.unsqueeze(-1), turn, proposal)
    candidates = torch.cat((hold.unsqueeze(1), proposal.unsqueeze(1), moves), dim=1)
    candidates = candidates.masked_fill(~active[:, None, :, None], 0.0)

    # Deterministic ADS-B vertical sense (higher climbs, lower descends; greedy-color tie-break
    # aligned with altitude_admm(colored_ties=True) and observation node[..., 23]).
    altitude = physical[0][..., 2]
    tied = (altitude.unsqueeze(-1) - altitude.unsqueeze(-2)).abs() <= 1e-3
    tie_graph = tied & (nominal_conflict | nominal_conflict.transpose(-1, -2))
    colors = greedy_colors(tie_graph) if tie_colors is None else tie_colors
    higher = (altitude.unsqueeze(-1) > altitude.unsqueeze(-2) + 1e-3) | (
        tied & (colors.unsqueeze(-1) > colors.unsqueeze(-2))
    )
    want_up = (nominal_conflict & higher).any(dim=-1)
    want_down = (nominal_conflict & ~higher).any(dim=-1)
    sense = want_up.to(dtype) - want_down.to(dtype)

    # Predict neighbors' deterministic vertical sense from ADS-B tracks (zero comm).
    sense_cmd = torch.zeros_like(proposal)
    sense_cmd[..., 1] = sense
    sense_cmd = sense_cmd.masked_fill(~active.unsqueeze(-1), 0.0)
    sense_forecast = _forecast_command(state, sense_cmd.unsqueeze(1), dense=False, kinematics=kinematics)

    alternatives = _forecast_command(state, candidates, dense=False, kinematics=kinematics)
    alt_vs = true_vs.expand(-1, candidates.shape[1], -1)
    rate_alt = rate_1.expand(-1, candidates.shape[1], -1) if torch.is_tensor(rate_1) else rate_1
    if horizontal_progress:
        raw_nom, buf_nom, below_nom, hpen_nom, imm_nom = _predicted_clearance(
            alternatives, alt_vs, nominal, true_vs, active, margin=margin, return_horizontal_penetration=True,
            imminent_horizon=imminent_horizon, horizon=eff_horizon, rate_own=rate_alt, rate_other=rate_1,
            horizontal_buffer=h_buf,
        )
        raw_sen, buf_sen, below_sen, hpen_sen, imm_sen = _predicted_clearance(
            alternatives, alt_vs, sense_forecast, true_vs, active, margin=margin, return_horizontal_penetration=True,
            imminent_horizon=imminent_horizon, horizon=eff_horizon, rate_own=rate_alt, rate_other=rate_1,
            horizontal_buffer=h_buf,
        )
        h_pen_pair = torch.maximum(hpen_nom, hpen_sen)
        if s8_shield:
            # Align worst-case pair preference with _infeasible_heading_escape to eliminate scheduled/gap oscillation.
            h_pen = 0.85 * h_pen_pair.amax(dim=-1) + 0.15 * h_pen_pair.sum(dim=-1)
        else:
            h_pen = h_pen_pair.sum(dim=-1)
        imm_contacts = imm_nom | imm_sen
    else:
        raw_nom, buf_nom, below_nom = _predicted_clearance(
            alternatives, alt_vs, nominal, true_vs, active, margin=margin,
            horizon=eff_horizon, rate_own=rate_alt, rate_other=rate_1, horizontal_buffer=h_buf,
        )
        raw_sen, buf_sen, below_sen = _predicted_clearance(
            alternatives, alt_vs, sense_forecast, true_vs, active, margin=margin,
            horizon=eff_horizon, rate_own=rate_alt, rate_other=rate_1, horizontal_buffer=h_buf,
        )
        h_pen = None
        imm_contacts = None

    raw_contacts = raw_nom | raw_sen
    buf_contacts = buf_nom | buf_sen
    shortfall = torch.maximum(below_nom, below_sen)

    # Score counts before eligibility so imminent-trade can preserve total 150 s raw_count <= hold_raw_count.
    raw_count = raw_contacts.sum(dim=-1)
    buf_count = buf_contacts.sum(dim=-1)
    penetration = shortfall.sum(dim=-1)
    cost = (candidates.abs() * proposal.new_tensor([1.0, 2.0, 4.0])).sum(dim=-1)

    # Enforce deterministic vertical sense and prohibit introducing contacts with clear neighbors.
    cand_alt = candidates[..., 1]
    sense_ok = torch.ones_like(cand_alt, dtype=torch.bool)
    sense_ok &= ~(want_up.unsqueeze(1) & ~want_down.unsqueeze(1) & (cand_alt < -1e-5))
    sense_ok &= ~(want_down.unsqueeze(1) & ~want_up.unsqueeze(1) & (cand_alt > 1e-5))
    sense_ok &= ~(want_up.unsqueeze(1) & want_down.unsqueeze(1) & (cand_alt.abs() > 1e-5))
    clear_neighbors = ~nominal_conflict.unsqueeze(1)
    creates_new_contact = (raw_contacts & clear_neighbors).any(dim=-1)
    if imm_contacts is not None:
        imm_count = imm_contacts.sum(dim=-1)
        hold_raw = raw_count[:, 0:1, :]
        hold_imm = imm_count[:, 0:1, :]
        has_imm_raw = hold_imm > 0
        creates_imm_new = (imm_contacts & clear_neighbors).any(dim=-1)
        # Allow trading away an imminent (<= 60 s) raw conflict for a far (> 60 s) contact ONLY when
        # total 150 s raw_count does not increase above HOLD (preserves 0 prediction failures!).
        imminent_trade_ok = has_imm_raw & ~creates_imm_new & (imm_count < hold_imm) & (raw_count <= hold_raw)
        eligible = sense_ok & (~creates_new_contact | imminent_trade_ok)
    else:
        imm_count = None
        has_imm_raw = None
        eligible = sense_ok & ~creates_new_contact
    eligible[:, 0, :] = True  # Hold is always an eligible fallback.

    # Score conflicting aircraft lexicographically: (imminent raw) -> raw -> buffered -> shortfall -> (wall guard & horiz progress) -> cost.
    big_int = aircraft + 1
    if imm_count is not None:
        masked_imm = imm_count.masked_fill(~eligible, big_int)
        min_imm = masked_imm.amin(dim=1, keepdim=True)
        imm_permitted = eligible & (imm_count == min_imm)
        base_permitted = torch.where(has_imm_raw, imm_permitted, eligible)
    else:
        base_permitted = eligible
    masked_raw = raw_count.masked_fill(~base_permitted, big_int)
    min_raw = masked_raw.amin(dim=1, keepdim=True)
    permitted = base_permitted & (raw_count == min_raw)
    masked_buf = buf_count.masked_fill(~permitted, big_int)
    permitted &= buf_count == masked_buf.amin(dim=1, keepdim=True)
    masked_pen = penetration.masked_fill(~permitted, float("inf"))
    if s8_shield and h_pen is not None:
        still_raw = (min_raw > 0) & (has_imm_raw | (hold_raw >= 2))
        pen_tol = torch.where(still_raw, 3.0, 1e-4)
        permitted &= (penetration <= masked_pen.amin(dim=1, keepdim=True) + pen_tol)
    else:
        permitted &= (penetration <= masked_pen.amin(dim=1, keepdim=True) + 1e-4)
    if h_pen is not None:
        # Adaptive density-horizon tier-4 (S5.3/S6.2/S8): engage horizontal CPA progress when an imminent
        # raw contact remains unresolved OR when a multi-aircraft jam (>=2 raw contacts) remains unresolved!
        still_raw = (min_raw > 0) & (has_imm_raw | (hold_raw >= 2))
        masked_hpen = h_pen.masked_fill(~permitted, float("inf"))
        best_hpen = masked_hpen.amin(dim=1, keepdim=True)
        h_permitted = permitted & (h_pen <= best_hpen + 1e-4)
        permitted = torch.where(still_raw, h_permitted, permitted)
        # Lexicographic corridor wall guard AFTER h_pen: among candidates tied on conflict counts AND horizontal progress,
        # prefer avoiding outward wall turns (NEVER trades away collision avoidance or CPA progress!).
        if nodes is not None:
            hdg_cand = candidates[..., 2].abs() > 0.05
            wall_risk = hdg_cand & _outward_wall_risk(nodes, candidates[..., 2],
                                                      horizon_s=wall_horizon_s, wall_threshold=wall_threshold)
            wall_safe = permitted & ~wall_risk
            permitted = torch.where(wall_safe.any(dim=1, keepdim=True), wall_safe, permitted)
        # Preserve exact left-right mirror symmetry on horizontal-escape ties: break colinear ties
        # mirror-equivariantly inward (smaller |pred_ct|), then by actor heading sign, else HOLD.
        best_cost = cost.masked_fill(~permitted, float("inf"))
        choice = best_cost.argmin(dim=1)
        left_idx = candidates.shape[1] - 1
        right_idx = candidates.shape[1] - 2
        left_ok = permitted[:, left_idx, :]
        right_ok = permitted[:, right_idx, :]
        picked_hdg = (choice == left_idx) | (choice == right_idx)
        hdg_tie = left_ok & right_ok & ((h_pen[:, left_idx, :] - h_pen[:, right_idx, :]).abs() <= 1e-4)
        tie_choice = torch.zeros_like(choice)
        unresolved_tie = hdg_tie
        if nodes is not None:
            pred_ct, _ = _predicted_cross_track(nodes, candidates[..., 2], horizon_s=wall_horizon_s)
            l_ct = pred_ct[:, left_idx, :].abs()
            r_ct = pred_ct[:, right_idx, :].abs()
            inward_left = unresolved_tie & (l_ct < r_ct - 1e-4)
            inward_right = unresolved_tie & (r_ct < l_ct - 1e-4)
            tie_choice = torch.where(inward_left, left_idx, torch.where(inward_right, right_idx, tie_choice))
            unresolved_tie = unresolved_tie & ~inward_left & ~inward_right
        prop_left = unresolved_tie & (proposal[..., 2] < -1e-4)
        prop_right = unresolved_tie & (proposal[..., 2] > 1e-4)
        tie_choice = torch.where(prop_left, left_idx, torch.where(prop_right, right_idx, tie_choice))
        choice = torch.where(picked_hdg & hdg_tie, tie_choice, choice)
    else:
        choice = cost.masked_fill(~permitted, float("inf")).argmin(dim=1)

    # For conflict-free aircraft, preserve safe heading-recovery proposals; otherwise hold.
    pure_heading = (proposal[..., 2].abs() > 0.05) & (proposal[..., :2].abs().amax(dim=-1) <= 1e-5)
    safe_heading = pure_heading & (buf_count[:, 1, :] == 0) & (raw_count[:, 1, :] == 0)
    if ((align_horizon and eff_horizon > 150.0) or s8_shield) and safe_heading.any():
        # Decentralized robust lateral buffer preventing simultaneous turns into each other,
        # while allowing inward corridor-wall recovery!
        prop_state = _forecast_command(state, proposal.unsqueeze(1), dense=False, kinematics=kinematics)
        base_rob = 900.0 if eff_horizon > 150.0 else 650.0
        robust_buf = base_rob * (eff_horizon / SCALE.horizon) + h_buf
        rob_raw, _, _ = _predicted_clearance(
            prop_state, true_vs, nominal, true_vs, active, margin=margin,
            horizon=eff_horizon, rate_own=rate_1, rate_other=rate_1, horizontal_buffer=robust_buf,
        )
        inward_recovery = torch.zeros_like(safe_heading)
        if nodes is not None:
            pred_ct, pred_ct_0 = _predicted_cross_track(nodes, proposal[..., 2].unsqueeze(1), horizon_s=wall_horizon_s)
            inward_dir = (nodes[..., 8] <= 0.5) & (pred_ct.squeeze(1).abs() < pred_ct_0.abs() - 0.005)
            if eff_horizon > 150.0:
                inward_recovery = inward_dir
            else:
                inward_recovery = inward_dir & (nodes[..., CROSS_TRACK_NODE_FEATURE].abs() >= 0.84)
        safe_heading = safe_heading & ((rob_raw.squeeze(1).sum(dim=-1) == 0) | inward_recovery)
    clear_choice = torch.where(safe_heading, torch.ones_like(choice), torch.zeros_like(choice))
    choice = torch.where(in_conflict, choice, clear_choice)

    commands = candidates.gather(1, choice[:, None, :, None].expand(-1, -1, -1, 3)).squeeze(1)
    commands = commands.masked_fill(~active.unsqueeze(-1), 0.0)

    if emergency_3d_escape_enabled:
        nom_2d = PhysicalState(*(f.squeeze(1) for f in nominal.tensors()))
        sen_2d = PhysicalState(*(f.squeeze(1) for f in sense_forecast.tensors()))
        commands = emergency_3d_escape(
            PhysicalState(*physical), commands, active,
            neighbor_forecasts=(nom_2d, sen_2d), horizon=eff_horizon,
            emergency_horizon=28.0 if s8_shield else 24.0,
            kinematics=kinematics, nodes=nodes, proposal_heading=proposal[..., 2],
            want_up=want_up, want_down=want_down,
            eligible_mask=in_conflict, trigger_all_forecasts=True,
            horizontal_buffer=h_buf, rich_vertical_layers=bool(s8_shield),
            wall_threshold=wall_threshold, wall_horizon_s=wall_horizon_s,
        )
        if s8_shield and nodes is not None:
            commands = corridor_boundary_shield(
                PhysicalState(*physical), commands, active, nodes,
                neighbor_forecasts=(nom_2d, sen_2d), horizon=eff_horizon,
                kinematics=kinematics, horizontal_buffer=h_buf,
            )
        commands = commands.masked_fill(~active.unsqueeze(-1), 0.0)

    # Read-only telemetry for auditing at exact nominal 5,000 m physical rule (never mutates commands).
    final_forecast = _forecast_command(
        state, commands.unsqueeze(1), dense=False, kinematics=kinematics,
        bank_turn_seconds=(4.5 if s8_shield else 6.0) if emergency_3d_escape_enabled else None,
    )
    final_contacts, _, _ = _predicted_clearance(
        final_forecast, true_vs, final_forecast, true_vs, active, margin=0.0,
        horizon=eff_horizon, rate_own=rate_1, rate_other=rate_1, horizontal_buffer=0.0,
    )
    hold_count = audit_baseline_raw.sum(dim=(-1, -2, -3)) // 2
    planned_count = final_contacts.sum(dim=(-1, -2, -3)) // 2
    extras = []
    if return_conflict_mask:
        extras.append(in_conflict & active)
    if return_feasible_mask:
        extras.append(active & ~final_contacts.squeeze(1).any(dim=-1))
    if extras:
        return (commands, hold_count, planned_count, *extras)
    return commands, hold_count, planned_count
