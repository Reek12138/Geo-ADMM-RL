"""Decentralized gap-tick MPC using passive ADS-B tracks and accelerated vertical kinematics."""

from math import radians

import torch

from core.conflict_graph import _ball_interval, closest_approach, greedy_colors
from envs.bluesky_graph import CROSS_TRACK_NODE_FEATURE, SCALE
from envs.bluesky_safety import (
    PhysicalState, _active_pairs, _forecast_command, _outward_wall_risk, _predicted_cross_track,
)
from envs.observations import LAYER

_VERTICAL_RATE = 7.62
_VERTICAL_ACCEL = 1.524


def _vertical_profile(height, vertical_speed, target):
    displacement = target - height
    sign = displacement.sign()
    speed = (sign * vertical_speed).clamp(-_VERTICAL_RATE, _VERTICAL_RATE)
    reversal = torch.where(displacement == 0, 0.0, (-speed / _VERTICAL_ACCEL).clamp_min(0.0))
    accel_time = (_VERTICAL_RATE - speed) / _VERTICAL_ACCEL
    accel_distance = (_VERTICAL_RATE + speed) * accel_time * 0.5
    distance = displacement.abs()
    early_capture = ((speed.square() + 2.0 * _VERTICAL_ACCEL * distance).sqrt() - speed) / _VERTICAL_ACCEL
    capture = torch.where(distance <= accel_distance, early_capture,
                          accel_time + (distance - accel_distance) / _VERTICAL_RATE)
    capture = torch.where(displacement == 0, 0.0, capture)
    accel_until = torch.minimum(accel_time, capture)
    return height, target, sign, speed, reversal, capture, accel_until


def _altitude_at_profile(profile, time):
    height, target, sign, speed, _, capture, accel_until = profile
    capped = torch.minimum(time, capture)
    ramp = torch.minimum(capped, accel_until)
    distance = speed * ramp + 0.5 * _VERTICAL_ACCEL * ramp.square() + _VERTICAL_RATE * (capped - ramp)
    return torch.where(time >= capture, target, height + sign * distance)


def _accelerated_vertical_clearance(z_a, vs_a, target_a, z_b, vs_b, target_b, lo, hi):
    """Exact minimum vertical separation under bounded rate and acceleration over [lo, hi]."""
    prof_a = tuple(t.unsqueeze(-1) for t in _vertical_profile(z_a, vs_a, target_a))
    prof_b = tuple(t.unsqueeze(-2) for t in _vertical_profile(z_b, vs_b, target_b))
    _, _, sign_a, speed_a, rev_a, cap_a, acc_a = prof_a
    _, _, sign_b, speed_b, rev_b, cap_b, acc_b = prof_b

    first_acc, second_acc = sign_a * _VERTICAL_ACCEL, sign_b * _VERTICAL_ACCEL
    first_vs, second_vs = sign_a * speed_a, sign_b * speed_b
    first_cruise, second_cruise = sign_a * _VERTICAL_RATE, sign_b * _VERTICAL_RATE

    def root(delta_speed, delta_acc):
        return delta_speed / torch.where(delta_acc != 0, delta_acc, 1.0)

    def gap(time):
        return _altitude_at_profile(prof_a, time) - _altitude_at_profile(prof_b, time)

    start, end = gap(lo), gap(hi)
    minimum, maximum = torch.minimum(start, end), torch.maximum(start, end)
    critical = (
        rev_a, rev_b, cap_a, cap_b, acc_a, acc_b,
        root(second_vs - first_vs, first_acc - second_acc),
        root(second_cruise - first_vs, first_acc),
        root(first_cruise - second_vs, second_acc),
    )
    for time in critical:
        delta = gap(time.clamp(lo, hi))
        minimum = torch.minimum(minimum, delta)
        maximum = torch.maximum(maximum, delta)
    return torch.maximum(minimum, -maximum).clamp_min(0.0)


def _predicted_clearance(own, own_vs, other, other_vs, active, *, margin=0.0, return_horizontal_penetration=False,
                         imminent_horizon=65.0):
    position = own.position[..., :2].unsqueeze(-2) - other.position[..., :2].unsqueeze(-3)
    a = own.direction[..., :2] * own.ground_speed.unsqueeze(-1)
    b = other.direction[..., :2] * other.ground_speed.unsqueeze(-1)
    velocity = a.unsqueeze(-2) - b.unsqueeze(-3)
    lo, hi, across = _ball_interval(position, velocity, SCALE.horizontal_radius, SCALE.horizon)
    clearance = _accelerated_vertical_clearance(
        own.position[..., 2], own_vs, own.selected_altitude,
        other.position[..., 2], other_vs, other.selected_altitude,
        lo, hi,
    )
    overlap = across & _active_pairs(active).unsqueeze(1)
    raw_shortfall = (LAYER - clearance).masked_fill(~overlap, 0.0).clamp_min(0.0)
    buf_shortfall = (LAYER + margin - clearance).masked_fill(~overlap, 0.0).clamp_min(0.0)
    if not return_horizontal_penetration:
        return raw_shortfall > 1e-4, buf_shortfall > 1e-4, buf_shortfall
    h_cpa, _, _ = closest_approach(position, velocity, SCALE.horizon)
    raw_mask = overlap & (raw_shortfall > 1e-4)
    imm_mask = raw_mask & (lo <= float(imminent_horizon))
    h_weight = torch.where(imm_mask, 2.0, 1.0)
    h_pen = h_weight * (SCALE.horizontal_radius + 500.0 - h_cpa).clamp_min(0.0).masked_fill(
        ~raw_mask, 0.0,
    ) / SCALE.horizontal_radius
    return raw_shortfall > 1e-4, buf_shortfall > 1e-4, buf_shortfall, h_pen, imm_mask


def corridor_recovery_heading(nodes, previous_cross_track, control_dt, *, recover_off_course=False):
    """Turn toward the destination when local track predicts a corridor exit (or safe off-course recovery in S6)."""
    current = nodes[..., CROSS_TRACK_NODE_FEATURE].abs()
    if previous_cross_track is None:
        return torch.zeros_like(current)
    outward = (current - previous_cross_track.abs()) / control_dt
    projected = current + SCALE.horizon * outward.clamp_min(0.0)
    error = torch.atan2(nodes[..., 5], nodes[..., 6])
    if recover_off_course:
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
                      nodes=None):
    """Choose a decentralized gap-tick action from passive ADS-B tracks alone.

    Each aircraft relies exclusively on locally sensed tracks (no inter-aircraft
    communication or centralized joint rollback):
      - Evaluates speed/altitude candidates with exact B737 accelerated vertical
        kinematics and a configurable vertical clearance margin.
      - Breaks vertical symmetry deterministically from relative altitude (tie-
        broken by slot index) and verifies every candidate against both nominal
        neighbors and neighbors executing their deterministic vertical sense.
      - Evaluates bounded heading candidates when speed or altitude cannot clear a conflict.
      - Preserves safe heading-recovery proposals for conflict-free aircraft
        and can use the aircraft's own route when the proposal is within the heading deadband.
    """
    batch, aircraft, _ = proposal.shape
    device, dtype = proposal.device, proposal.dtype
    axes = proposal.new_tensor([
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
    ])
    moves = axes[None, :, None, :].expand(batch, -1, aircraft, -1)
    hold = torch.zeros_like(proposal)
    state = PhysicalState(*(value.unsqueeze(1) for value in physical))
    nominal = _forecast_command(state, hold.unsqueeze(1), dense=False)
    true_vs = state.vertical_speed

    baseline_raw, baseline_buf, _ = _predicted_clearance(nominal, true_vs, nominal, true_vs, active, margin=margin)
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
    sense_forecast = _forecast_command(state, sense_cmd.unsqueeze(1), dense=False)

    alternatives = _forecast_command(state, candidates, dense=False)
    alt_vs = true_vs.expand(-1, candidates.shape[1], -1)
    if horizontal_progress:
        raw_nom, buf_nom, below_nom, hpen_nom, imm_nom = _predicted_clearance(
            alternatives, alt_vs, nominal, true_vs, active, margin=margin, return_horizontal_penetration=True,
            imminent_horizon=imminent_horizon,
        )
        raw_sen, buf_sen, below_sen, hpen_sen, imm_sen = _predicted_clearance(
            alternatives, alt_vs, sense_forecast, true_vs, active, margin=margin, return_horizontal_penetration=True,
            imminent_horizon=imminent_horizon,
        )
        h_pen = torch.maximum(hpen_nom, hpen_sen).sum(dim=-1)
        imm_contacts = imm_nom | imm_sen
    else:
        raw_nom, buf_nom, below_nom = _predicted_clearance(alternatives, alt_vs, nominal, true_vs, active, margin=margin)
        raw_sen, buf_sen, below_sen = _predicted_clearance(alternatives, alt_vs, sense_forecast, true_vs, active, margin=margin)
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
    permitted &= (penetration <= masked_pen.amin(dim=1, keepdim=True) + 1e-4)
    if h_pen is not None:
        # Adaptive density-horizon tier-4 (S5.3/S6.2): engage horizontal CPA progress when an imminent (<= imminent_horizon)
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
            wall_risk = hdg_cand & _outward_wall_risk(nodes, candidates[..., 2])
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
            pred_ct, _ = _predicted_cross_track(nodes, candidates[..., 2])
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
    clear_choice = torch.where(safe_heading, torch.ones_like(choice), torch.zeros_like(choice))
    choice = torch.where(in_conflict, choice, clear_choice)

    commands = candidates.gather(1, choice[:, None, :, None].expand(-1, -1, -1, 3)).squeeze(1)
    commands = commands.masked_fill(~active.unsqueeze(-1), 0.0)

    # Read-only telemetry for auditing (never mutates the decentralized commands).
    final_forecast = _forecast_command(state, commands.unsqueeze(1), dense=False)
    final_contacts, _, _ = _predicted_clearance(final_forecast, true_vs, final_forecast, true_vs, active, margin=0.0)
    hold_count = baseline_raw.sum(dim=(-1, -2, -3)) // 2
    planned_count = final_contacts.sum(dim=(-1, -2, -3)) // 2
    extras = []
    if return_conflict_mask:
        extras.append(in_conflict & active)
    if return_feasible_mask:
        extras.append(active & ~final_contacts.squeeze(1).any(dim=-1))
    if extras:
        return (commands, hold_count, planned_count, *extras)
    return commands, hold_count, planned_count
