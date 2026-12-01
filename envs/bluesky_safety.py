"""Rate-limited Geo-ADMM projections for native BlueSky action coordinates."""

from dataclasses import dataclass, replace
from math import isfinite, radians

import torch
from torch.nn.functional import softplus

from core.admm_layer import altitude_admm, speed_admm
from core.conflict_graph import _ball_interval, closest_approach, connected_components
from core.layer_search import improve_layer_choices, improve_three_aircraft_choices, layer_clearance
from core.native_vertical import exact_imminent_clearance
from envs.bluesky_graph import CROSS_TRACK_NODE_FEATURE, SCALE
from envs.observations import LAYER

KNOT = 0.514444
CAS_DELTA = 4.5 * KNOT
_STACK_STEP = 304.8 / 3.0  # 101.6 m (> 91.44 m by +10.16 m) -> 4 vertically separated layers in 1000 ft


def _four_stack_targets(height):
    """Return mirror-even nearest strictly lower and higher 4-stack lattice altitudes {0, 101.6, 203.2, 304.8} m."""
    slot_down = ((height - 2.0) / _STACK_STEP).floor().clamp(0.0, 3.0) * _STACK_STEP
    slot_up = ((height + 2.0) / _STACK_STEP).ceil().clamp(0.0, 3.0) * _STACK_STEP
    return slot_down, slot_up


def single_axis_commands(controls):
    """Keep the heading, altitude or speed axis in that order of priority."""
    magnitude = controls.abs()
    heading = magnitude[..., 2] > 0.05
    altitude = ~heading & (magnitude[..., 1] > 0.01)
    speed = ~(heading | altitude)
    return controls * torch.stack((speed, altitude, heading), dim=-1)


@dataclass
class PhysicalState:
    position: torch.Tensor
    direction: torch.Tensor
    ground_speed: torch.Tensor
    vertical_speed: torch.Tensor
    cas: torch.Tensor
    tas: torch.Tensor
    selected_altitude: torch.Tensor

    def tensors(self):
        return (self.position, self.direction, self.ground_speed, self.vertical_speed, self.cas, self.tas,
                self.selected_altitude)


def _horizontal_clearance(state, planned_speed, *, horizon=SCALE.horizon):
    horizontal = state.position[..., :2]
    velocity = state.direction[..., :2] * planned_speed.unsqueeze(-1)
    relative = horizontal.unsqueeze(-2) - horizontal.unsqueeze(-3)
    relative_velocity = velocity.unsqueeze(-2) - velocity.unsqueeze(-3)
    distance, _, _ = closest_approach(relative, relative_velocity, horizon)
    return distance


def _active_pairs(active):
    distinct = ~torch.eye(active.shape[-1], dtype=torch.bool, device=active.device)
    return active.unsqueeze(-1) & active.unsqueeze(-2) & distinct


def _align_kinematics(kinematics, reference):
    if kinematics is None:
        return None
    k = kinematics.to(device=reference.device, dtype=reference.dtype)
    if k.ndim == 3 and reference.ndim == 3:
        # reference is [B, C, N] while kinematics is [B, N, 4]
        return k.unsqueeze(1)
    return k


def _vertical_profile_rate(height, vertical_speed, target, rate):
    displacement = target - height
    sign = displacement.sign()
    accel = 1.524
    speed = (sign * vertical_speed).clamp(-rate, rate)
    reversal = torch.where(displacement == 0, 0.0, (-speed / accel).clamp_min(0.0))
    accel_time = (rate - speed) / accel
    accel_distance = (rate + speed) * accel_time * 0.5
    distance = displacement.abs()
    early_capture = ((speed.square() + 2.0 * accel * distance).sqrt() - speed) / accel
    capture = torch.where(distance <= accel_distance, early_capture,
                          accel_time + (distance - accel_distance) / rate)
    capture = torch.where(displacement == 0, 0.0, capture)
    accel_until = torch.minimum(accel_time, capture)
    return height, target, sign, speed, reversal, capture, accel_until, rate


def _altitude_at_profile_rate(profile, time):
    height, target, sign, speed, _, capture, accel_until, rate = profile
    capped = torch.minimum(time, capture)
    ramp = torch.minimum(capped, accel_until)
    distance = speed * ramp + 0.5 * 1.524 * ramp.square() + rate * (capped - ramp)
    return torch.where(time >= capture, target, height + sign * distance)


def accelerated_vertical_clearance(z_a, vs_a, target_a, z_b, vs_b, target_b, lo, hi, *, rate_a=7.62, rate_b=7.62):
    """Exact minimum vertical separation under per-aircraft rate and 1.524 m/s^2 acceleration over [lo, hi]."""
    ra = rate_a if not torch.is_tensor(rate_a) else rate_a.to(device=z_a.device, dtype=z_a.dtype)
    rb = rate_b if not torch.is_tensor(rate_b) else rate_b.to(device=z_b.device, dtype=z_b.dtype)
    prof_a = tuple(t.unsqueeze(-1) if torch.is_tensor(t) else t for t in _vertical_profile_rate(z_a, vs_a, target_a, ra))
    prof_b = tuple(t.unsqueeze(-2) if torch.is_tensor(t) else t for t in _vertical_profile_rate(z_b, vs_b, target_b, rb))
    _, _, sign_a, speed_a, rev_a, cap_a, acc_a, cruise_ra = prof_a
    _, _, sign_b, speed_b, rev_b, cap_b, acc_b, cruise_rb = prof_b

    first_acc, second_acc = sign_a * 1.524, sign_b * 1.524
    first_vs, second_vs = sign_a * speed_a, sign_b * speed_b
    first_cruise, second_cruise = sign_a * cruise_ra, sign_b * cruise_rb

    def root(delta_speed, delta_acc):
        return delta_speed / torch.where(delta_acc != 0, delta_acc, 1.0)

    def gap(time):
        return _altitude_at_profile_rate(prof_a, time) - _altitude_at_profile_rate(prof_b, time)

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


def _vertical_separation(state, altitude_command):
    altitude = state.position[..., 2]
    target = torch.where(altitude_command != 0.0, altitude + LAYER * altitude_command, state.selected_altitude)
    target = target.clamp(0.0, 304.8)
    vertical_speed = state.vertical_speed
    overshoot = vertical_speed.abs() * 0.25 + vertical_speed.square() / (2.0 * 1.524)
    lower = torch.minimum(altitude, target) - torch.where(vertical_speed < 0, overshoot, 0.0)
    upper = torch.maximum(altitude, target) + torch.where(vertical_speed > 0, overshoot, 0.0)
    gap = lower.unsqueeze(-1) - upper.unsqueeze(-2)
    return torch.maximum(gap, gap.transpose(-1, -2)) >= LAYER - 1e-4


def _directional_heading(state, speed, heading, altitude, adjacency, active, *, horizon=SCALE.horizon,
                         horizontal_buffer=0.0):
    vector = state.direction[..., :2] * speed.unsqueeze(-1)
    east, north = vector.unbind(dim=-1)
    turn = heading * radians(5.0)
    turned = torch.stack((east * turn.cos() + north * turn.sin(), north * turn.cos() - east * turn.sin()), dim=-1)
    point = state.position[..., :2]
    relative = point.unsqueeze(-2) - point.unsqueeze(-3)
    original = vector.unsqueeze(-2) - vector.unsqueeze(-3)
    change = turned - vector
    own = change.unsqueeze(-2)
    other = change.unsqueeze(-3)
    def clearance(velocity):
        return closest_approach(relative, velocity, horizon)[0]

    nominal = clearance(original)
    alone = clearance(original + own)
    both = clearance(original + own - other)
    neighbor_only = alone.transpose(-1, -2)
    guard_radius = SCALE.horizontal_radius + (float(horizontal_buffer) if horizontal_buffer > 0.0 else 20.0)
    dangerous = ((alone < guard_radius) & (alone < nominal - 0.25)) | (
        (both < guard_radius) & (both < neighbor_only - 0.25)
    )
    linked = (adjacency | adjacency.transpose(-1, -2)).any(dim=-1)
    watch = _active_pairs(active) & ~_vertical_separation(state, altitude)
    blocked = linked & (watch & dangerous).any(dim=-1)
    return heading.masked_fill(blocked, 0.0)


def _protect_heading(state, planned_speed, heading, active, *, altitude_command=None, horizon=SCALE.horizon,
                     horizontal_buffer=0.0):
    radius = SCALE.horizontal_radius
    distance = _horizontal_clearance(state, planned_speed, horizon=horizon)
    lateral_budget = (2.0 * planned_speed * horizon) * (heading.abs() * radians(2.5)).sin()
    margin = lateral_budget.unsqueeze(-1) + lateral_budget.unsqueeze(-2)
    guard_margin = float(horizontal_buffer) if horizontal_buffer > 0.0 else 20.0
    unsafe = _active_pairs(active) & (distance < radius + margin + guard_margin)
    if altitude_command is not None:
        unsafe &= ~_vertical_separation(state, altitude_command)
    return heading.masked_fill(unsafe.any(dim=-1), 0.0)


def _admm_plans(action, state, ground_delta, adjacency, active, consensus, iterations, extra_rounds,
                *, independent_tiers=False, exchange=None, colored_updates=False, observe_residuals=None,
                channel="primary", vertical_margin=0.0, tie_colors=None, horizon=SCALE.horizon, kinematics=None,
                horizontal_buffer=0.0):
    speed = state.ground_speed
    min_speed = (speed - ground_delta).clamp_min(0)
    max_speed = speed + ground_delta
    if kinematics is not None:
        k = kinematics.to(device=speed.device, dtype=speed.dtype)
        ratio = (state.tas / state.cas.clamp_min(1)).clamp(0.8, 2.0)
        env_min = (k[..., 1] * ratio).clamp_min(0.0)
        env_max = torch.maximum(k[..., 2] * ratio, env_min + 1e-3)
        min_speed = torch.minimum(torch.maximum(min_speed, env_min), speed)
        max_speed = torch.maximum(torch.minimum(max_speed, env_max), speed)
    initial_speed = (speed + ground_delta * action[..., 0]).clamp(min_speed, max_speed)
    remaining_altitude = (state.selected_altitude - state.position[..., 2]).clamp(-LAYER, LAYER)
    initial_altitude = torch.where(action[..., 1] != 0, LAYER * action[..., 1], remaining_altitude)
    vertical_rate = torch.where(initial_altitude.abs() > 1.0, state.vertical_speed, 0.0)
    dual, rho, mobility, altitude_dual, altitude_rho = consensus or (None, 8.0, None, None, 8.0)
    if dual is not None:
        speed_rho = rho.to(dtype=dual.dtype, device=dual.device) if torch.is_tensor(rho) else dual.new_tensor(rho)
        dual = dual * (8.0 / speed_rho).unsqueeze(-1)
    if altitude_dual is not None:
        layer_rho = (altitude_rho.to(dtype=altitude_dual.dtype, device=altitude_dual.device)
                     if torch.is_tensor(altitude_rho) else altitude_dual.new_tensor(altitude_rho))
        altitude_dual = altitude_dual * (8.0 / layer_rho).unsqueeze(-1)
    layer_exchange = getattr(exchange, "layer", None)
    speed_exchange = exchange if layer_exchange is None else layer_exchange((channel, "speed"), penalty=rho)
    altitude_exchange = (exchange if layer_exchange is None
                         else layer_exchange((channel, "altitude"), state.position[..., 2], penalty=altitude_rho))
    eff_radius = SCALE.horizontal_radius + float(horizontal_buffer)
    first = speed_admm(state.position, state.direction, initial_speed, active, adjacency,
                       minimum_speed=min_speed, maximum_speed=max_speed,
                       horizon=horizon, radius=eff_radius, iterations=iterations, margin=20.0,
                       vertical_radius=LAYER, vertical_rate=vertical_rate,
                       warm_dual=dual, rho=rho, mobility=mobility, exchange=speed_exchange,
                       colored_updates=colored_updates)
    tier1_speed = first.speed.detach() if independent_tiers else first.speed
    second = altitude_admm(state.position, state.direction[..., :2] * tier1_speed.unsqueeze(-1), initial_altitude,
                           active, minimum_altitude=0.0, maximum_altitude=304.8, horizon=horizon,
                           horizontal_radius=eff_radius, iterations=iterations,
                           warm_dual=altitude_dual, rho=altitude_rho, mobility=mobility, colored_ties=True,
                           tie_colors=tie_colors,
                           margin=max(3.0, float(vertical_margin)), vertical_speed=state.vertical_speed,
                           extra_rounds=extra_rounds, exchange=altitude_exchange, colored_updates=colored_updates)
    if observe_residuals is not None:
        observe_residuals(first.primal_residual, second.primal_residual)
    return first, second, initial_altitude, remaining_altitude


def _project_components(action, state, ground_delta, adjacency, members, active, consensus, iterations, extra_rounds,
                        *, exchange=None, colored_updates=False, observe_residuals=None, channel="primary",
                        vertical_margin=0.0, tie_colors=None, horizon=SCALE.horizon, kinematics=None,
                        horizontal_buffer=0.0):
    first, second, initial_altitude, remaining_altitude = _admm_plans(
        action, state, ground_delta, adjacency, active, consensus, iterations, extra_rounds, exchange=exchange,
        colored_updates=colored_updates, observe_residuals=observe_residuals, channel=channel,
        vertical_margin=vertical_margin, tie_colors=tie_colors, horizon=horizon, kinematics=kinematics,
        horizontal_buffer=horizontal_buffer,
    )
    changes_altitude = active & (initial_altitude.abs() > 1.0)
    first_issues = first.conflicts.any(dim=-1) | changes_altitude
    second_issues = second.conflicts.any(dim=-1)
    first_certified = active & ~(members & first_issues.unsqueeze(-2)).any(dim=-1)
    second_certified = active & ~(members & second_issues.unsqueeze(-2)).any(dim=-1)
    use_altitude = ~first_certified & second_certified
    use_speed = first_certified | use_altitude
    speed_action = (first.speed - state.ground_speed) / ground_delta.clamp_min(1e-4)
    altitude_action = second.offset / LAYER
    # A zero increment leaves any pre-existing target in effect on both engines.
    retain_altitude = (second.offset - remaining_altitude).abs() < 0.03
    cancel = (altitude_action.abs() < 1e-5) & ~retain_altitude
    altitude_action = torch.where(retain_altitude, 0.0, altitude_action)
    altitude_action = torch.where(cancel, torch.full_like(altitude_action, 1e-3), altitude_action)
    projected = torch.stack((torch.where(use_speed, speed_action, action[..., 0]),
                             torch.where(use_altitude, altitude_action, action[..., 1]), action[..., 2]), dim=-1)
    return projected, use_speed


def coordination_loss(action, physical, adjacency, active, consensus, iterations, extra_rounds, *,
                      vertical_margin=0.0, dual_reg=0.0):
    """Train the continuous warm start against the same constraints as the rollout projector."""
    state = PhysicalState(*physical)
    ground_delta = CAS_DELTA * (state.tas / state.cas.clamp_min(1)).clamp(0.8, 2.0)
    first, second, _, _ = _admm_plans(action.detach(), state, ground_delta, adjacency, active, consensus,
                                      iterations, extra_rounds, independent_tiers=True,
                                      vertical_margin=vertical_margin)
    speed_shortfall = torch.where(torch.isfinite(first.minimum_clearance), (-first.minimum_clearance).clamp_min(0.0), 0.0)
    layer_shortfall = torch.where(torch.isfinite(second.minimum_clearance), (-second.minimum_clearance).clamp_min(0.0), 0.0)
    speed_gap = speed_shortfall / SCALE.horizontal_radius
    layer_gap = layer_shortfall / LAYER
    speed_residual = first.primal_residual / CAS_DELTA
    layer_residual = second.primal_residual / LAYER
    loss = (speed_gap.square() + layer_gap.square() + 0.1 * (speed_residual.square() + layer_residual.square())).mean()
    if dual_reg > 0.0 and consensus is not None:
        speed_dual, rho, _, altitude_dual, altitude_rho = consensus
        adj_mask = adjacency & active.unsqueeze(-1) & active.unsqueeze(-2)
        denom = adj_mask.sum().clamp_min(1)
        sd_pen = (speed_dual.square().sum(dim=-1) * adj_mask).sum() / denom
        ad_pen = (altitude_dual.square().sum(dim=-1) * adj_mask).sum() / denom
        rho_pen = (((rho - 5.0).square() + (altitude_rho - 5.0).square()) * adj_mask).sum() / denom
        loss = loss + dual_reg * (sd_pen + ad_pen + 0.05 * rho_pen)
    return loss


def _predicted_cross_track(nodes, candidate_headings, *, horizon_s=45.0):
    """Return mirror-ODD predicted normalized cross-track for candidate headings and hold."""
    ct = nodes[..., CROSS_TRACK_NODE_FEATURE]  # [B, N], +/-1.0 = +/-20 km corridor wall (mirror-ODD)
    heading_error = torch.atan2(nodes[..., 5], nodes[..., 6])  # mirror-ODD
    speed_mps = nodes[..., 0].clamp(0.4, 1.3) * 220.0  # mirror-EVEN
    scale = speed_mps * (float(horizon_s) / 20_000.0)
    pred_ct_0 = ct + scale * (-heading_error).sin()  # [B, N]
    alpha = -heading_error.unsqueeze(1) + candidate_headings * radians(5.0)  # [B, C, N]
    pred_ct = ct.unsqueeze(1) + scale.unsqueeze(1) * alpha.sin()  # [B, C, N]
    return pred_ct, pred_ct_0


def _outward_wall_risk(nodes, candidate_headings, *, horizon_s=45.0, wall_threshold=0.85):
    """Return mirror-equivariant mask of heading candidates projected to push an aircraft past the corridor wall."""
    pred_ct, pred_ct_0 = _predicted_cross_track(nodes, candidate_headings, horizon_s=horizon_s)
    return (pred_ct.abs() > float(wall_threshold)) & (pred_ct.abs() > pred_ct_0.unsqueeze(1).abs() + 0.005)


def _infeasible_heading_escape(state, controls, active, aircraft_feasible, *, imminent_horizon=65.0, nodes=None,
                               proposal_heading=None, horizon=SCALE.horizon, kinematics=None,
                               horizontal_buffer=0.0, wall_threshold=0.85, wall_horizon_s=45.0):
    """Tier-3 symmetric horizontal heading escape ONLY for aircraft with imminent unresolved conflicts."""
    need = active & ~aircraft_feasible
    if not need.any():
        return controls
    # Evaluate symmetric candidate heading commands {-1, 0, +1} (5 deg CW/CCW) while keeping speed & altitude.
    candidates = controls.new_tensor([-1.0, 0.0, 1.0])
    batch, aircraft, _ = controls.shape
    expanded_controls = controls.unsqueeze(1).expand(batch, 3, aircraft, 3).clone()
    expanded_controls[..., 2] = candidates[None, :, None]
    expanded_state = PhysicalState(*(field.unsqueeze(1) for field in state.tensors()))
    forecast = _forecast_command(expanded_state, expanded_controls, dense=False, kinematics=kinematics)
    nominal = _forecast_command(state, controls, dense=False, kinematics=kinematics)

    pos = state.position[..., :2]
    rel = (pos.unsqueeze(-2) - pos.unsqueeze(-3)).unsqueeze(1)  # [B, 1, N, N, 2]
    own_v = forecast.direction[..., :2] * forecast.ground_speed.unsqueeze(-1)  # [B, 3, N, 2]
    other_v = nominal.direction[..., :2] * nominal.ground_speed.unsqueeze(-1)  # [B, N, 2]
    dv = own_v.unsqueeze(-2) - other_v[:, None, None, :, :]  # [B, 3, N, N, 2]
    dist, t_cpa, _ = closest_approach(rel, dv, horizon)

    vert_sep = _vertical_separation(state, controls[..., 1])  # [B, N, N]
    watch = (_active_pairs(active) & ~vert_sep).unsqueeze(1)  # [B, 1, N, N]
    radius = SCALE.horizontal_radius + (float(horizontal_buffer) if horizontal_buffer > 0.0 else 20.0)
    in_conflict = watch & (dist < radius)
    nominal_conflict = in_conflict[:, 1]  # index 1 is heading=0.0
    imm_h = float(imminent_horizon)
    # Adaptive density-horizon (S5.3): for single-pair conflicts (<=1) wait until imminent (<=imm_h) to avoid
    # premature far-range detours/corridor exits; for multi-aircraft jams (>=2 simultaneous unresolved conflicts),
    # engage across the full lookahead horizon so 24-30 ac crossings have time to fan apart laterally!
    nom_cnt = nominal_conflict.sum(dim=-1)  # [B, N]
    eff_h = torch.where(nom_cnt >= 2, float(horizon), imm_h)  # [B, N]
    imminent = in_conflict & (t_cpa <= eff_h[:, None, :, None])
    has_imminent = imminent[:, 1].any(dim=-1)  # [B, N]

    creates_new_any = (in_conflict & ~nominal_conflict.unsqueeze(1)).any(dim=-1)  # [B, 3, N]
    creates_new_imm = (imminent & ~nominal_conflict.unsqueeze(1)).any(dim=-1)  # [B, 3, N]
    # Under a true short-range (<= imm_h) unresolved collision, allow escaping even if it glances a far (> imm_h) aircraft,
    # while strictly forbidding creating any new short-range conflict; otherwise preserve full-horizon safety.
    short_imm = in_conflict & (t_cpa <= imm_h)
    has_short_imm = short_imm[:, 1].any(dim=-1)
    creates_new_short = (short_imm & ~nominal_conflict.unsqueeze(1)).any(dim=-1)
    creates_new = torch.where(has_short_imm.unsqueeze(1), creates_new_short, creates_new_any)
    eligible = ~creates_new
    eligible[:, 1, :] = True  # heading=0 is always eligible fallback

    imm_cnt = short_imm.sum(dim=-1)  # [B, 3, N]
    conflict_count = in_conflict.sum(dim=-1)  # [B, 3, N]
    imm_min_dist = dist.masked_fill(~(watch & (t_cpa <= imm_h)), float("inf")).amin(dim=-1)  # [B, 3, N]
    min_dist = dist.masked_fill(~watch, float("inf")).amin(dim=-1)  # [B, 3, N]

    # Lexicographically prioritize short-range imminent conflicts when present, then total conflicts,
    # then avoiding outward corridor-wall turns (never trading away collision avoidance!), then CPA distance.
    primary_cnt = torch.where(has_short_imm.unsqueeze(1), imm_cnt, conflict_count)
    masked_p = primary_cnt.masked_fill(~eligible, aircraft + 1)
    best_p = masked_p.amin(dim=1, keepdim=True)
    ok = eligible & (primary_cnt == best_p)

    still_imm = has_short_imm.unsqueeze(1) & (best_p > 0)
    masked_c = conflict_count.masked_fill(~ok, aircraft + 1)
    best_c = masked_c.amin(dim=1, keepdim=True)
    ok = torch.where(still_imm, ok, ok & (conflict_count == best_c))

    dist_metric = torch.where(still_imm, imm_min_dist, min_dist)
    l_ok, z_ok, r_ok = ok[:, 0], ok[:, 1], ok[:, 2]
    l_d = dist_metric[:, 0].masked_fill(~l_ok, -float("inf"))
    z_d = dist_metric[:, 1].masked_fill(~z_ok, -float("inf"))
    r_d = dist_metric[:, 2].masked_fill(~r_ok, -float("inf"))
    # Strict symmetry: when heading=0 ties on count, require >= 50 m CPA improvement; on exact left-right CPA ties
    # (e.g. colinear corridor_overtake), break ties mirror-equivariantly inward (smaller |pred_ct|) then by actor sign.
    margin = torch.where(z_ok, 50.0, 0.0)
    l_better_z = l_ok & (l_d > z_d + margin)
    r_better_z = r_ok & (r_d > z_d + margin)
    if nodes is not None:
        wall_risk = _outward_wall_risk(nodes, expanded_controls[..., 2],
                                       horizon_s=wall_horizon_s, wall_threshold=wall_threshold)
        # Never block the sole CPA-improving escape; only block outward wall turns when the opposite turn also improves CPA!
        both_improve = l_better_z & r_better_z
        l_better_z = l_better_z & ~(both_improve & wall_risk[:, 0] & ~wall_risk[:, 2])
        r_better_z = r_better_z & ~(both_improve & wall_risk[:, 2] & ~wall_risk[:, 0])
    turn_left = l_better_z & ((~r_better_z) | (l_d > r_d + 1.0))
    turn_right = r_better_z & ((~l_better_z) | (r_d > l_d + 1.0))
    lr_tie = l_better_z & r_better_z & ((l_d - r_d).abs() <= 1.0)
    if nodes is not None:
        pred_ct, _ = _predicted_cross_track(nodes, expanded_controls[..., 2], horizon_s=wall_horizon_s)
        l_ct, r_ct = pred_ct[:, 0].abs(), pred_ct[:, 2].abs()
        inward_left = lr_tie & (l_ct < r_ct - 1e-4)
        inward_right = lr_tie & (r_ct < l_ct - 1e-4)
        turn_left = turn_left | inward_left
        turn_right = turn_right | inward_right
        lr_tie = lr_tie & ~inward_left & ~inward_right
    if proposal_heading is not None:
        turn_left = turn_left | (lr_tie & (proposal_heading < -1e-4))
        turn_right = turn_right | (lr_tie & (proposal_heading > 1e-4))
    chosen_hdg = torch.where(turn_left, -1.0, torch.where(turn_right, 1.0, controls[..., 2]))
    # Only override aircraft that actually need escape AND have an imminent (<= imm_h) unresolved conflict
    # (prevents premature far-range lateral detours that cause corridor exits or disrupt vertical synchronization).
    apply = need & has_imminent
    out = controls.clone()
    out[..., 2] = torch.where(apply, chosen_hdg, controls[..., 2])
    return out


_EMERGENCY_3D_LIST = [
    (s, a, h)
    for s in (-1.0, 0.0, 1.0)
    for a in (-1.0, 0.0, 1.0)
    for h in (-2.0, -1.0, 0.0, 1.0, 2.0)
]
_EMERGENCY_3D_MIRROR = [0] + [
    1 + _EMERGENCY_3D_LIST.index((s, a, -h)) for (s, a, h) in _EMERGENCY_3D_LIST
]

_EMERGENCY_3D_S8_LIST = [
    (s, a, h)
    for s in (-1.0, 0.0, 1.0)
    for a in (-1.0, -0.5, -0.28, 0.0, 0.28, 0.5, 1.0)
    for h in (-3.0, -1.5, 0.0, 1.5, 3.0)
]
_EMERGENCY_3D_S8_MIRROR = [0] + [
    1 + _EMERGENCY_3D_S8_LIST.index((s, a, -h)) for (s, a, h) in _EMERGENCY_3D_S8_LIST
]


def emergency_3d_escape(state, controls, active, *, neighbor_forecasts=None, horizon=SCALE.horizon,
                        emergency_horizon=24.0, kinematics=None, nodes=None, proposal_heading=None,
                        want_up=None, want_down=None, eligible_mask=None, trigger_all_forecasts=False,
                        horizontal_buffer=0.0, rich_vertical_layers=False,
                        wall_threshold=0.85, wall_horizon_s=45.0):
    """Tier-5 last-24..28s multi-axis 3D emergency TCAS-RA fallback, strictly gated & mirror-equivariant."""
    if not isinstance(state, PhysicalState):
        state = PhysicalState(*state)
    batch, aircraft, _ = controls.shape
    device, dtype = controls.device, controls.dtype
    vs_rate = 7.62 if kinematics is None else kinematics.to(device=device, dtype=dtype)[..., 0]
    true_vs = state.vertical_speed
    bank_s = 4.5 if rich_vertical_layers else 6.0
    planned = _forecast_command(state, controls, dense=False, kinematics=kinematics, bank_turn_seconds=bank_s)
    if neighbor_forecasts is None:
        neighbor_forecasts = (planned,)

    pos = state.position[..., :2]
    rel = pos.unsqueeze(-2) - pos.unsqueeze(-3)  # [B, N, N, 2]
    pairs = _active_pairs(active)
    own_v0 = planned.direction[..., :2] * planned.ground_speed.unsqueeze(-1)
    radius = SCALE.horizontal_radius + (float(horizontal_buffer) if horizontal_buffer > 0.0 else 20.0)
    imm_h = float(emergency_horizon)

    imm_pairs = torch.ones_like(pairs) if trigger_all_forecasts else torch.zeros_like(pairs)
    for nf in neighbor_forecasts:
        other_v = nf.direction[..., :2] * nf.ground_speed.unsqueeze(-1)
        dv0 = own_v0.unsqueeze(-2) - other_v.unsqueeze(-3)
        lo0, hi0, across0 = _ball_interval(rel, dv0, radius, horizon)
        ov0 = across0 & pairs & (lo0 <= imm_h)
        if not ov0.any():
            if trigger_all_forecasts:
                imm_pairs.zero_()
                break
            continue
        vc0 = accelerated_vertical_clearance(
            state.position[..., 2], true_vs, planned.selected_altitude,
            nf.position[..., 2], true_vs, nf.selected_altitude,
            lo0, hi0, rate_a=vs_rate, rate_b=vs_rate,
        )
        nf_imm = ov0 & (vc0 < LAYER - 1e-4)
        if trigger_all_forecasts:
            imm_pairs &= nf_imm
        else:
            imm_pairs |= nf_imm

    need = active & imm_pairs.any(dim=-1)
    if eligible_mask is not None:
        need = need & eligible_mask
    if not need.any():
        return controls

    cand_list = _EMERGENCY_3D_S8_LIST if rich_vertical_layers else _EMERGENCY_3D_LIST
    mirror_table = _EMERGENCY_3D_S8_MIRROR if rich_vertical_layers else _EMERGENCY_3D_MIRROR
    grid = controls.new_tensor(cand_list)[None, :, None, :].expand(batch, -1, aircraft, -1)
    candidates = torch.cat((controls.unsqueeze(1), grid), dim=1)
    candidates = candidates.masked_fill(~active[:, None, :, None], 0.0)
    num_c = candidates.shape[1]

    expanded_state = PhysicalState(*(field.unsqueeze(1) for field in state.tensors()))
    cand_forecast = _forecast_command(expanded_state, candidates, dense=False, kinematics=kinematics,
                                      bank_turn_seconds=bank_s)
    cand_v = cand_forecast.direction[..., :2] * cand_forecast.ground_speed.unsqueeze(-1)  # [B, C, N, 2]
    cand_vs = true_vs.unsqueeze(1).expand(-1, num_c, -1)
    cand_z = cand_forecast.position[..., 2]
    cand_sel = cand_forecast.selected_altitude
    rate_a = vs_rate.unsqueeze(1).expand(-1, num_c, -1) if torch.is_tensor(vs_rate) else vs_rate
    rate_b = vs_rate.unsqueeze(1) if torch.is_tensor(vs_rate) else vs_rate
    rel_c = rel.unsqueeze(1)  # [B, 1, N, N, 2]
    pairs_c = pairs.unsqueeze(1)

    imm_3d = torch.zeros((batch, num_c, aircraft, aircraft), dtype=torch.bool, device=device)
    full_3d = torch.zeros_like(imm_3d)
    sev_pair = torch.zeros((batch, num_c, aircraft, aircraft), dtype=dtype, device=device)

    for nf in neighbor_forecasts:
        other_v = nf.direction[..., :2] * nf.ground_speed.unsqueeze(-1)  # [B, N, 2]
        dv = cand_v.unsqueeze(-2) - other_v[:, None, None, :, :]  # [B, C, N, N, 2]
        lo, hi, across = _ball_interval(rel_c, dv, radius, horizon)
        ov = across & pairs_c
        vc = accelerated_vertical_clearance(
            cand_z, cand_vs, cand_sel,
            nf.position[..., 2].unsqueeze(1), true_vs.unsqueeze(1), nf.selected_altitude.unsqueeze(1),
            lo, hi, rate_a=rate_a, rate_b=rate_b,
        )
        f3d = ov & (vc < LAYER - 1e-4)
        i3d = f3d & (lo <= imm_h)
        h_cpa, _, _ = closest_approach(rel_c, dv, horizon)
        v_pen = ((LAYER + 15.0 - vc) / LAYER).clamp(0.0, 1.5)
        h_pen = ((radius + 1500.0 - h_cpa) / SCALE.horizontal_radius).clamp(0.0, 1.5)
        sev = (v_pen * h_pen).masked_fill(~i3d, 0.0)
        imm_3d |= i3d
        full_3d |= f3d
        sev_pair = torch.maximum(sev_pair, sev)

    imm_cnt = imm_3d.sum(dim=-1)  # [B, C, N]
    full_cnt = full_3d.sum(dim=-1)
    sev_sum = sev_pair.sum(dim=-1)
    cost = (candidates.abs() * candidates.new_tensor([1.0, 2.0, 4.0])).sum(dim=-1)

    # Strict non-regression: never introduce a brand-new imminent 3D collision, and keep candidate 0 eligible.
    base_imm = imm_3d[:, 0:1]
    creates_new_imm = (imm_3d & ~base_imm).any(dim=-1)
    base_ok = ~creates_new_imm
    base_ok[:, 0, :] = True

    # Tier 1: minimize imminent 3D collision count.
    big = aircraft + 1
    min_imm = imm_cnt.masked_fill(~base_ok, big).amin(dim=1, keepdim=True)
    ok = base_ok & (imm_cnt == min_imm)

    # Optional vertical sense alignment when it does not sacrifice imminent safety.
    if want_up is not None and want_down is not None:
        cand_alt = candidates[..., 1]
        sense_ok = torch.ones_like(ok)
        sense_ok &= ~(want_up.unsqueeze(1) & ~want_down.unsqueeze(1) & (cand_alt < -1e-5))
        sense_ok &= ~(want_down.unsqueeze(1) & ~want_up.unsqueeze(1) & (cand_alt > 1e-5))
        sense_ok &= ~(want_up.unsqueeze(1) & want_down.unsqueeze(1) & (cand_alt.abs() > 1e-5))
        sense_ok[:, 0, :] = True
        ok = torch.where((ok & sense_ok).any(dim=1, keepdim=True), ok & sense_ok, ok)

    # Tier 2: minimize full-horizon 3D collision count.
    min_full = full_cnt.masked_fill(~ok, big).amin(dim=1, keepdim=True)
    ok = ok & (full_cnt == min_full)

    # Tier 3: minimize imminent 3D penetration severity (maximize 3D separation).
    min_sev = sev_sum.masked_fill(~ok, float("inf")).amin(dim=1, keepdim=True)
    ok = ok & (sev_sum <= min_sev + 1e-3)

    # Tier 4: corridor wall guard (only among tied best-safety candidates).
    max_hdg_clamp = 3.0 if rich_vertical_layers else 2.0
    if nodes is not None:
        hdg_cand = candidates[..., 2].abs() > 0.05
        wall_risk = hdg_cand & _outward_wall_risk(nodes, candidates[..., 2].clamp(-max_hdg_clamp, max_hdg_clamp),
                                                  horizon_s=wall_horizon_s, wall_threshold=wall_threshold)
        wall_safe = ok & ~wall_risk
        ok = torch.where(wall_safe.any(dim=1, keepdim=True), wall_safe, ok)

    # Tier 5: minimum action cost.
    min_cost = cost.masked_fill(~ok, float("inf")).amin(dim=1, keepdim=True)
    ok = ok & (cost <= min_cost + 1e-4)

    # Tier 6: strictly mirror-equivariant tie-break (inward |pred_ct| -> proposal heading sign -> drop symmetric +/-h ties).
    if nodes is not None:
        pred_ct, _ = _predicted_cross_track(nodes, candidates[..., 2].clamp(-max_hdg_clamp, max_hdg_clamp),
                                            horizon_s=wall_horizon_s)
        abs_ct = pred_ct.abs()
        min_ct = abs_ct.masked_fill(~ok, float("inf")).amin(dim=1, keepdim=True)
        ok = ok & (abs_ct <= min_ct + 1e-4)
    if proposal_heading is not None:
        aligned = (candidates[..., 2] * proposal_heading.unsqueeze(1)) > 1e-4
        ok = torch.where((ok & aligned).any(dim=1, keepdim=True), ok & aligned, ok)

    # Eliminate any remaining unbroken exact symmetric (+h, -h) heading tie so choice is provably mirror-equivariant.
    mirror_idx = torch.tensor(mirror_table, device=device, dtype=torch.long)
    ok_mirror = ok.index_select(1, mirror_idx)
    nonzero_hdg = candidates[..., 2].abs() > 1e-4
    symmetric_tie = ok & ok_mirror & nonzero_hdg
    ok_clean = ok & ~symmetric_tie
    has_clean = ok_clean.any(dim=1)
    # Only override candidate 0 if we actually improve imminent count or severity!
    improves = (min_imm[:, 0] < imm_cnt[:, 0]) | (min_sev[:, 0] < sev_sum[:, 0] - 0.02)
    order = torch.arange(num_c, device=device, dtype=torch.long)[None, :, None]
    chosen_idx = order.masked_fill(~ok_clean, num_c).amin(dim=1)
    chosen_idx = torch.where(has_clean & improves, chosen_idx, torch.zeros_like(chosen_idx))
    escaped = candidates.gather(1, chosen_idx[:, None, :, None].expand(-1, -1, -1, 3)).squeeze(1)
    return torch.where(need.unsqueeze(-1), escaped, controls)


_WALL_HDG_GRID = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
_WALL_ALT_GRID = (None, -1.0, -0.28, 0.0, 0.28, 1.0)
_WALL_CAND_LIST = [(a, h) for a in _WALL_ALT_GRID for h in _WALL_HDG_GRID]
_WALL_CAND_MIRROR = [0] + [1 + _WALL_CAND_LIST.index((a, -h)) for (a, h) in _WALL_CAND_LIST]
_WALL_KEEP_ALT_MASK = [True] + [a is None for (a, _) in _WALL_CAND_LIST]
_WALL_GENTLE_MASK = [True] + [(a is None and abs(h) <= 1.0) for (a, h) in _WALL_CAND_LIST]


def corridor_boundary_shield(state, controls, active, nodes, *, neighbor_forecasts=None, horizon=SCALE.horizon,
                             kinematics=None, horizontal_buffer=220.0):
    """Tier-6 mirror-equivariant corridor boundary shield preventing +-20 km exits without adding 3D conflicts."""
    if nodes is None:
        return controls
    if not isinstance(state, PhysicalState):
        state = PhysicalState(*state)
    batch, aircraft, _ = controls.shape
    device, dtype = controls.device, controls.dtype
    lnav = nodes[..., 8] > 0.5
    ct = nodes[..., CROSS_TRACK_NODE_FEATURE]
    abs_ct = ct.abs()
    hdg_err = torch.atan2(nodes[..., 5], nodes[..., 6])
    overshoot = hdg_err.abs() > radians(40.0)
    curr_hdg = controls[..., 2].unsqueeze(1).clamp(-2.5, 2.5)
    pred_curr_24, _ = _predicted_cross_track(nodes, curr_hdg, horizon_s=24.0)
    pred_curr_60, _ = _predicted_cross_track(nodes, curr_hdg, horizon_s=60.0)
    abs_24 = pred_curr_24.squeeze(1).abs()
    abs_60 = pred_curr_60.squeeze(1).abs()

    urgent = (
        overshoot
        | (abs_24 >= 0.86)
        | ((abs_ct >= 0.80) & (abs_24 > abs_ct + 0.004))
        | ((abs_60 >= 0.95) & (abs_60 > abs_ct + 0.01))
    )
    preventive = (
        ((abs_ct >= 0.55) & (abs_60 > abs_ct + 0.008))
        | ((abs_60 >= 0.72) & (abs_60 > abs_ct + 0.008))
    )
    need = active & ~lnav & (urgent | preventive)
    if not need.any():
        return controls
    critical_wall = (abs_ct >= 0.88) | (abs_24 >= 0.94) | (hdg_err.abs() > radians(75.0))

    # Build mirror-symmetric candidate tensor [B, 43, N, 3]
    num_c = 1 + len(_WALL_CAND_LIST)
    candidates = controls.unsqueeze(1).expand(batch, num_c, aircraft, 3).clone()
    for idx, (alt_val, hdg_val) in enumerate(_WALL_CAND_LIST, start=1):
        if alt_val is not None:
            candidates[:, idx, :, 1] = alt_val
        candidates[:, idx, :, 2] = hdg_val
    candidates = candidates.masked_fill(~active[:, None, :, None], 0.0)

    vs_rate = 7.62 if kinematics is None else kinematics.to(device=device, dtype=dtype)[..., 0]
    true_vs = state.vertical_speed
    planned = _forecast_command(state, controls, dense=False, kinematics=kinematics, bank_turn_seconds=4.5)
    if neighbor_forecasts is None:
        neighbor_forecasts = (planned,)

    expanded_state = PhysicalState(*(field.unsqueeze(1) for field in state.tensors()))
    cand_forecast = _forecast_command(expanded_state, candidates, dense=False, kinematics=kinematics,
                                      bank_turn_seconds=4.5)
    cand_v = cand_forecast.direction[..., :2] * cand_forecast.ground_speed.unsqueeze(-1)
    cand_vs = true_vs.unsqueeze(1).expand(-1, num_c, -1)
    cand_z = cand_forecast.position[..., 2]
    cand_sel = cand_forecast.selected_altitude
    rate_a = vs_rate.unsqueeze(1).expand(-1, num_c, -1) if torch.is_tensor(vs_rate) else vs_rate
    rate_b = vs_rate.unsqueeze(1) if torch.is_tensor(vs_rate) else vs_rate

    pos = state.position[..., :2]
    rel_c = (pos.unsqueeze(-2) - pos.unsqueeze(-3)).unsqueeze(1)
    pairs_c = _active_pairs(active).unsqueeze(1)
    radius = SCALE.horizontal_radius + float(horizontal_buffer)
    rob_radius = radius + 650.0 * (float(horizon) / SCALE.horizon)

    full_3d = torch.zeros((batch, num_c, aircraft, aircraft), dtype=torch.bool, device=device)
    imm_3d = torch.zeros_like(full_3d)
    rob_3d = torch.zeros_like(full_3d)
    for nf in neighbor_forecasts:
        other_v = nf.direction[..., :2] * nf.ground_speed.unsqueeze(-1)
        dv = cand_v.unsqueeze(-2) - other_v[:, None, None, :, :]
        lo, hi, across = _ball_interval(rel_c, dv, radius, horizon)
        ov = across & pairs_c
        vc = accelerated_vertical_clearance(
            cand_z, cand_vs, cand_sel,
            nf.position[..., 2].unsqueeze(1), true_vs.unsqueeze(1), nf.selected_altitude.unsqueeze(1),
            lo, hi, rate_a=rate_a, rate_b=rate_b,
        )
        f3d = ov & (vc < LAYER - 1e-4)
        full_3d |= f3d
        imm_3d |= f3d & (lo <= 36.0)
        lo_r, hi_r, across_r = _ball_interval(rel_c, dv, rob_radius, horizon)
        ov_r = across_r & pairs_c
        vc_r = accelerated_vertical_clearance(
            cand_z, cand_vs, cand_sel,
            nf.position[..., 2].unsqueeze(1), true_vs.unsqueeze(1), nf.selected_altitude.unsqueeze(1),
            lo_r, hi_r, rate_a=rate_a, rate_b=rate_b,
        )
        rob_3d |= ov_r & (vc_r < LAYER - 1e-4)

    f3d_cnt = full_3d.sum(dim=-1)
    i3d_cnt = imm_3d.sum(dim=-1)
    rob_cnt = rob_3d.sum(dim=-1)
    base_f3d = f3d_cnt[:, 0:1]
    base_i3d = i3d_cnt[:, 0:1]
    creates_new_3d = (full_3d & ~full_3d[:, 0:1]).any(dim=-1)
    creates_new_imm = (imm_3d & ~imm_3d[:, 0:1]).any(dim=-1)

    gentle_mask = torch.tensor(_WALL_GENTLE_MASK, device=device, dtype=torch.bool)[None, :, None]
    prev_ok = gentle_mask & (f3d_cnt == 0) & (rob_cnt == 0) & ~creates_new_3d
    urg_ok = (i3d_cnt <= base_i3d) & ~creates_new_imm & (f3d_cnt <= base_f3d) & ((base_f3d > 0) | ~creates_new_3d)
    eligible = torch.where(urgent.unsqueeze(1), urg_ok, prev_ok)
    eligible[:, 0, :] = True

    cand_hdg_eff = candidates[..., 2].clamp(-2.5, 2.5)
    cand_24, _ = _predicted_cross_track(nodes, cand_hdg_eff, horizon_s=24.0)
    cand_60, _ = _predicted_cross_track(nodes, cand_hdg_eff, horizon_s=60.0)
    wall_sev_ct = (
        (cand_24.abs() - 0.80).clamp_min(0.0) * 6.0
        + (cand_60.abs() - 0.62).clamp_min(0.0) * 2.0
        + 0.25 * cand_24.abs()
    )
    # When |heading_error| > 40 deg (e.g. missed/overshot waypoint), shortest-arc turn toward goal
    # replaces the small-angle cross-track linear approximation (which flips sign past 90 deg!).
    rem_err = torch.atan2(
        torch.sin(hdg_err.unsqueeze(1) - candidates[..., 2] * radians(5.0)),
        torch.cos(hdg_err.unsqueeze(1) - candidates[..., 2] * radians(5.0)),
    ).abs()
    wall_sev = torch.where(overshoot.unsqueeze(1), rem_err, wall_sev_ct)

    # Tier 1: preserve robust buffer on non-critical wall approaches when a wall-improving robust option exists.
    rob_safe = eligible & (rob_cnt == 0)
    rob_improves = (rob_safe & (wall_sev < wall_sev[:, 0:1] - 0.015)).any(dim=1, keepdim=True)
    ok = torch.where((~critical_wall.unsqueeze(1)) & rob_improves, rob_safe, eligible)

    # Tier 2: minimize imminent and full 3D conflicts.
    big = aircraft + 1
    min_i3d = i3d_cnt.masked_fill(~ok, big).amin(dim=1, keepdim=True)
    ok = ok & (i3d_cnt == min_i3d)
    min_f3d = f3d_cnt.masked_fill(~ok, big).amin(dim=1, keepdim=True)
    ok = ok & (f3d_cnt == min_f3d)

    # Tier 3: minimize wall-breach severity (within 0.02 tolerance so gentler turns win ties).
    min_sev = wall_sev.masked_fill(~ok, float("inf")).amin(dim=1, keepdim=True)
    ok = ok & (wall_sev <= min_sev + 0.02)

    # Tier 4: prefer minimal maneuver cost.
    cost = (candidates.abs() * candidates.new_tensor([1.0, 2.0, 4.0])).sum(dim=-1)
    min_cost = cost.masked_fill(~ok, float("inf")).amin(dim=1, keepdim=True)
    ok = ok & (cost <= min_cost + 1e-4)

    # Tier 5: strictly mirror-equivariant drop of unbroken symmetric (+h, -h) ties.
    mirror_idx = torch.tensor(_WALL_CAND_MIRROR, device=device, dtype=torch.long)
    ok_mirror = ok.index_select(1, mirror_idx)
    nonzero_hdg = candidates[..., 2].abs() > 1e-4
    ok_clean = ok & ~(ok & ok_mirror & nonzero_hdg)
    has_clean = ok_clean.any(dim=1)
    improves = min_sev[:, 0] < wall_sev[:, 0] - 0.015
    order = torch.arange(num_c, device=device, dtype=torch.long)[None, :, None]
    chosen_idx = order.masked_fill(~ok_clean, num_c).amin(dim=1)
    chosen_idx = torch.where(has_clean & improves, chosen_idx, torch.zeros_like(chosen_idx))
    shielded = candidates.gather(1, chosen_idx[:, None, :, None].expand(-1, -1, -1, 3)).squeeze(1)
    return torch.where(need.unsqueeze(-1), shielded, controls)


def protected_command(action, state, adjacency, active, consensus, iterations, fallback, *, by_component=False,
                      vertical_heading=False, directional_heading=False, extra_rounds=0, batched_layer_search=False,
                      batched_layer_margin=0.0, accelerated_layer_forecast=False, preserve_imminent_clearance=False,
                      early_layer_search=False, exact_layer_forecast=False,
                      joint_layer_search=False, joint_layer_reserve=0.0, exchange=None, colored_updates=False,
                      observe_residuals=None, return_aircraft_feasible=False, tie_colors=None,
                      infeasible_heading_escape=False, nodes=None, horizon=None, kinematics=None,
                      emergency_3d_escape_enabled=None, s8_shield=False):
    action = action[..., 4:]
    state = PhysicalState(*state)
    eff_horizon = SCALE.horizon if horizon is None else float(horizon)
    horizontal_buffer = 220.0 if s8_shield else 0.0
    rich_vertical_layers = bool(s8_shield)
    wall_threshold = 0.78 if s8_shield else 0.85
    wall_horizon_s = 55.0 if s8_shield else 45.0
    if emergency_3d_escape_enabled is None:
        emergency_3d_escape_enabled = bool(s8_shield)
    ground_delta = CAS_DELTA * (state.tas / state.cas.clamp_min(1)).clamp(0.8, 2.0)
    members = active.unsqueeze(-2)
    if by_component:
        # Outside this envelope, bounded speed changes cannot couple the two aircraft.
        speed_budget = eff_horizon * (ground_delta.unsqueeze(-1) + ground_delta.unsqueeze(-2))
        reachable = (_horizontal_clearance(state, state.ground_speed, horizon=eff_horizon)
                     < SCALE.horizontal_radius + horizontal_buffer + speed_budget + 20.0)
        coupled = _active_pairs(active) & (adjacency | adjacency.transpose(-1, -2) | reachable)
        labels = connected_components(coupled)
        members = labels.unsqueeze(-1) == labels.unsqueeze(-2)
    proposed, feasible = _project_components(action, state, ground_delta, adjacency, members, active, consensus,
                                             iterations, extra_rounds, exchange=exchange, colored_updates=colored_updates,
                                             observe_residuals=observe_residuals, vertical_margin=batched_layer_margin,
                                             tie_colors=tie_colors, horizon=eff_horizon, kinematics=kinematics,
                                             horizontal_buffer=horizontal_buffer)
    if fallback:
        fixed, verified = _project_components(action, state, ground_delta, adjacency, members, active, None, fallback, 0,
                                              exchange=exchange, colored_updates=colored_updates,
                                              observe_residuals=observe_residuals, channel="fallback",
                                              vertical_margin=batched_layer_margin, tie_colors=tie_colors,
                                              horizon=eff_horizon, kinematics=kinematics,
                                              horizontal_buffer=horizontal_buffer)
        proposed = torch.where((verified & ~feasible).unsqueeze(-1), fixed, proposed)
        feasible = feasible | verified
    proposed = proposed.clamp(-1, 1)
    speed = state.ground_speed + ground_delta * proposed[..., 0]
    altitude_command = proposed[..., 1] if vertical_heading else None
    if directional_heading:
        heading = _directional_heading(state, speed, proposed[..., 2], proposed[..., 1], adjacency, active,
                                       horizon=eff_horizon, horizontal_buffer=horizontal_buffer)
    else:
        heading = _protect_heading(state, speed, proposed[..., 2], active, altitude_command=altitude_command,
                                   horizon=eff_horizon, horizontal_buffer=horizontal_buffer)
    controls = torch.stack((proposed[..., 0], proposed[..., 1], heading), dim=-1)
    aircraft_feasible = feasible
    if batched_layer_search:
        controls, layer_feasible, aircraft_layer_feasible = _discrete_layer_search(
            state, controls, active, feasible, members=members, margin=batched_layer_margin,
            accelerated=accelerated_layer_forecast, early=early_layer_search, exact=exact_layer_forecast,
            preserve_imminent=preserve_imminent_clearance, joint=joint_layer_search,
            joint_reserve=joint_layer_reserve, return_aircraft_feasible=True, tie_colors=tie_colors,
            horizon=eff_horizon, kinematics=kinematics,
            horizontal_buffer=horizontal_buffer, rich_vertical_layers=rich_vertical_layers,
        )
        feasible = feasible | layer_feasible
        aircraft_feasible = aircraft_feasible | aircraft_layer_feasible
    if infeasible_heading_escape:
        controls = _infeasible_heading_escape(
            state, controls, active, aircraft_feasible, nodes=nodes, proposal_heading=action[..., 2],
            horizon=eff_horizon, kinematics=kinematics,
            horizontal_buffer=horizontal_buffer, wall_threshold=wall_threshold, wall_horizon_s=wall_horizon_s,
        )
    if emergency_3d_escape_enabled:
        controls = emergency_3d_escape(
            state, controls, active, horizon=eff_horizon,
            emergency_horizon=28.0 if s8_shield else 24.0,
            kinematics=kinematics, nodes=nodes, proposal_heading=action[..., 2],
            eligible_mask=~aircraft_feasible,
            horizontal_buffer=horizontal_buffer, rich_vertical_layers=rich_vertical_layers,
            wall_threshold=wall_threshold, wall_horizon_s=wall_horizon_s,
        )
        if s8_shield and nodes is not None:
            controls = corridor_boundary_shield(
                state, controls, active, nodes, horizon=eff_horizon,
                kinematics=kinematics, horizontal_buffer=horizontal_buffer,
            )
    out = controls.masked_fill(~active.unsqueeze(-1), 0.0)
    if return_aircraft_feasible:
        return out, feasible, aircraft_feasible
    return out, feasible


def _altitude_at(altitude, target, rate, time):
    return (altitude + rate * time).clamp(torch.minimum(altitude, target), torch.maximum(altitude, target))


def _vertical_difference(state, time):
    altitude = state.position[..., 2]
    fields = altitude, state.selected_altitude, state.vertical_speed
    first = _altitude_at(*(field.unsqueeze(-1) for field in fields), time)
    second = _altitude_at(*(field.unsqueeze(-2) for field in fields), time)
    return first - second


def _overlap_vertical_gap(state, relative, velocity, horizon, cpa_gap):
    """Find minimum vertical separation while horizontal separation is inside the radius."""
    entry, exit, intersects = _ball_interval(relative, velocity, SCALE.horizontal_radius, horizon)
    altitude = state.position[..., 2]
    rate = torch.where(state.vertical_speed != 0, state.vertical_speed, 1.0)
    level_capture = (state.selected_altitude - altitude) / rate
    capture_i = level_capture.unsqueeze(-1).clamp(entry, exit)
    capture_j = level_capture.unsqueeze(-2).clamp(entry, exit)
    gaps = _vertical_difference(state, torch.stack((entry, exit, capture_i, capture_j)))
    minimum = torch.maximum(gaps.amin(dim=0), -gaps.amax(dim=0)).clamp_min(0.0)
    return torch.where(intersects, torch.minimum(cpa_gap, minimum), cpa_gap)


def _forecast_command(state, action, *, dense, kinematics=None, bank_turn_seconds=None):
    speed, altitude, heading = action.unbind(dim=-1)
    ratio = (state.tas / state.cas.clamp_min(1)).clamp(0.8, 2.0)
    east, north = state.direction[..., :2].unbind(dim=-1)
    angle = heading * radians(5.0)
    k = _align_kinematics(kinematics, speed)
    if bank_turn_seconds is not None:
        bank_rad = k[..., 3] if k is not None else radians(25.0)
        tan_bank = bank_rad.tan() if torch.is_tensor(bank_rad) else torch.tan(speed.new_tensor(bank_rad))
        max_turn = (9.80665 * tan_bank / state.tas.clamp_min(50.0)) * float(bank_turn_seconds)
        angle = angle.sign() * torch.minimum(angle.abs(), max_turn)
    direction = torch.stack((east * angle.cos() + north * angle.sin(),
                             north * angle.cos() - east * angle.sin()), dim=-1)
    z = state.position[..., 2]
    offset = LAYER * altitude
    held_offset = offset if dense else 0.0
    target = torch.where(altitude != 0, (z + offset).clamp(0, 304.8), state.selected_altitude + held_offset)
    vs_limit = k[..., 0] if k is not None else 7.62
    rate = torch.where(altitude != 0, (target - z).div(15.0).clamp(-vs_limit, vs_limit),
                       state.vertical_speed + held_offset / 15.0)
    ground_speed = state.ground_speed + speed * CAS_DELTA * ratio
    if k is not None:
        gs_min = torch.minimum(k[..., 1] * ratio, state.ground_speed)
        gs_max = torch.maximum(k[..., 2] * ratio, state.ground_speed)
        ground_speed = ground_speed.clamp(gs_min, gs_max)
    return replace(state, direction=direction, ground_speed=ground_speed,
                   selected_altitude=target, vertical_speed=rate)


def _joint_clearance_reserve(clearance, overlaps, entry, choice, reserve):
    batch, aircraft, _, options, _ = clearance.shape
    other = choice[:, None, :, None, None].expand(batch, aircraft, aircraft, options, 1)
    own = choice[:, :, None, None].expand(batch, aircraft, aircraft, 1)
    current = clearance.gather(-1, other).squeeze(-1).gather(-1, own).squeeze(-1)
    buffered = LAYER + reserve
    # Retain a reserve for separated traffic and preserve the gap for overlaps within six seconds.
    minimum = torch.where(current >= buffered, buffered, 0.0)
    minimum = torch.maximum(minimum, (current - 1.0).masked_fill(entry > 6.0, 0.0))
    return ~overlaps[..., None, None] | (clearance >= minimum[..., None, None])


def _discrete_layer_search(state, controls, active, feasible, *, members=None, margin=0.0, accelerated=False,
                           preserve_imminent=False, early=False, exact=False, joint=False, joint_reserve=0.0,
                           return_aircraft_feasible=False, tie_colors=None, horizon=SCALE.horizon, kinematics=None,
                           horizontal_buffer=0.0, rich_vertical_layers=False):
    if not isfinite(joint_reserve) or joint_reserve < 0 or (joint_reserve and not joint):
        raise ValueError("The reserve must be nonnegative and requires three-aircraft search")
    forecast = _forecast_command(state, controls, dense=False, kinematics=kinematics)
    position = state.position[..., :2]
    velocity = forecast.direction * forecast.ground_speed.unsqueeze(-1)
    relative = position.unsqueeze(-2) - position.unsqueeze(-3)
    change = velocity.unsqueeze(-2) - velocity.unsqueeze(-3)
    eff_radius = SCALE.horizontal_radius + float(horizontal_buffer)
    lo, hi, overlaps = _ball_interval(relative, change, eff_radius, horizon)
    unresolved = (active & ~feasible).any(dim=-1)
    overlaps = overlaps & _active_pairs(active)
    if not margin:
        if early:
            unresolved |= (overlaps & (lo <= 6.0)).any(dim=(-1, -2))
        overlaps &= unresolved[..., None, None]

    height = state.position[..., 2]
    selected = state.selected_altitude
    levels = (height - LAYER, height + LAYER)
    if margin:
        levels += (height - 2 * margin, height + 2 * margin)
    if rich_vertical_layers:
        slot_down, slot_up = _four_stack_targets(height)
        levels += (slot_down, slot_up, height - 32.0, height + 32.0)
    bounds = torch.stack(levels, dim=-1).clamp(0.0, 304.8)
    increment = ((bounds - height.unsqueeze(-1)) / LAYER).clamp(-1, 1)
    increment = torch.where(increment.abs() < 1e-5, 1e-3, increment)
    candidates = torch.cat((controls[..., 1:2], torch.zeros_like(height).unsqueeze(-1), increment), dim=-1)
    targets = torch.where(candidates != 0, height.unsqueeze(-1) + LAYER * candidates, selected.unsqueeze(-1))
    vs_rate = None if kinematics is None else kinematics.to(device=height.device, dtype=height.dtype)[..., 0]
    clearance = layer_clearance(height, state.vertical_speed, targets.clamp(0.0, 304.8), lo, hi,
                                accelerated=accelerated, vertical_rate=vs_rate)
    if exact:
        clearance = exact_imminent_clearance(clearance, height, state.vertical_speed, selected, candidates,
                                             lo, hi, overlaps & (lo <= 6.0), vertical_rate=vs_rate)
    independent = ~overlaps[..., None, None]
    preferred = ((clearance >= LAYER + margin) | independent) if margin else None
    preserve = None
    if preserve_imminent:
        baseline = clearance[..., 0, 0]
        imminent = overlaps & (lo <= 30.0) & (baseline < LAYER - 1e-4)
        # Do not trade away existing separation on a developing contact for a different pair.
        preserve = ~imminent[..., None, None] | (clearance >= baseline[..., None, None] - 1.0)
    compatible = (clearance >= LAYER - 1e-4) | independent
    option_bonus = None
    pair_priority = None
    if tie_colors is not None:
        # Break tied layer-search choices symmetrically using relative altitude and observation colors
        # instead of arbitrary slot index order, so permutation-equivariant actors can distill them.
        baseline_clearance = clearance[..., 0, 0]
        nominal_pairs = overlaps & (baseline_clearance < LAYER - 1e-4)
        margin_pairs = overlaps & (baseline_clearance < LAYER + margin - 1e-4)
        has_nominal = nominal_pairs.any(dim=-1, keepdim=True)
        sense_pairs = torch.where(has_nominal, nominal_pairs, margin_pairs)
        tied = (height.unsqueeze(-1) - height.unsqueeze(-2)).abs() <= 1e-3
        higher = (height.unsqueeze(-1) > height.unsqueeze(-2) + 1e-3) | (
            tied & (tie_colors.unsqueeze(-1) > tie_colors.unsqueeze(-2))
        )
        want_up = (sense_pairs & higher).any(dim=-1)
        want_down = (sense_pairs & ~higher).any(dim=-1)
        sense = want_up.to(torch.float32) - want_down.to(torch.float32)
        signed = candidates.to(torch.float32) * sense.unsqueeze(-1)
        abs_cand = candidates.to(torch.float32).abs()
        option_bonus = torch.where(
            signed > 0.2, 0.20,
            torch.where(
                signed > 0.01, 0.14,
                torch.where(
                    signed < -0.01, -0.20,
                    torch.where(abs_cand <= 1e-5, 0.04, torch.where(abs_cand <= 0.01, 0.02, 0.0)),
                ),
            ),
        )
        pair_priority = (0.05 * (1.0 - lo.to(torch.float32) / float(horizon)).clamp(0.0, 1.0)).masked_fill(~overlaps, 0.0)
    choice = improve_layer_choices(compatible, rounds=6 if rich_vertical_layers else 4,
                                   preferred=preferred, preserve=preserve,
                                   option_bonus=option_bonus, pair_priority=pair_priority)
    if joint:
        reserved = _joint_clearance_reserve(clearance, overlaps, lo, choice, joint_reserve) if joint_reserve else None
        if preserve is not None:
            reserved = preserve if reserved is None else reserved & preserve
        choice = improve_three_aircraft_choices(compatible, choice, connected_components(overlaps),
                                               preferred=preferred, preserve=reserved, option_bonus=option_bonus)
    batch, aircraft, _, options, _ = compatible.shape
    other = choice[:, None, :, None, None].expand(batch, aircraft, aircraft, options, 1)
    own = choice[:, :, None, None].expand(batch, aircraft, aircraft, 1)
    chosen_compatible = compatible.gather(-1, other).squeeze(-1).gather(-1, own).squeeze(-1)
    layer_issues = (~chosen_compatible).any(dim=-1)
    scope = active.unsqueeze(-2) if members is None else members
    layer_feasible = active & ~(scope & layer_issues.unsqueeze(-2)).any(dim=-1)
    altitude = candidates.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
    controls_out = torch.stack((controls[..., 0], altitude, controls[..., 2]), dim=-1)
    if return_aircraft_feasible:
        return controls_out, layer_feasible, active & ~layer_issues
    return controls_out, layer_feasible


def _margin_bands(distance, gap, vertical_margin=0.0, horizontal_margin=0.0):
    return (SCALE.horizontal_radius + horizontal_margin - distance) / 600.0, (LAYER + vertical_margin - gap - 6.0) / 8.0


def lookahead_risk(physical, active, action=None, *, dense=False, overlap=False, vertical_margin=0.0,
                   horizontal_margin=0.0, topk_neighbors=3):
    """Smooth per-aircraft loss on cylindrical CPA margins at 60 s and 120 s."""
    state = PhysicalState(*physical)
    if action is not None:
        state = _forecast_command(state, action, dense=dense)
    horizontal = state.position[..., :2]
    velocity = state.direction[..., :2] * state.ground_speed.unsqueeze(-1)
    rel = horizontal.unsqueeze(-2) - horizontal.unsqueeze(-3)
    dv = velocity.unsqueeze(-2) - velocity.unsqueeze(-3)
    pairs = _active_pairs(active)
    risk = []
    for horizon in (60.0, 120.0):
        distance, time, _ = closest_approach(rel, dv, horizon)
        gap = _vertical_difference(state, time).abs()
        if overlap:
            gap = _overlap_vertical_gap(state, rel, dv, horizon, gap)
        horizontal_band, vertical_band = _margin_bands(
            distance, gap, vertical_margin=vertical_margin, horizontal_margin=horizontal_margin,
        )
        vertical_cost = vertical_band.sigmoid()
        maximum = (horizontal_band.sigmoid() * vertical_cost).masked_fill(~pairs, 0.0).amax(dim=-1)
        if dense:
            # Keep the original longest-range signal and add slope for up to topk_neighbors risks.
            penetration = softplus(horizontal_band) / (SCALE.horizontal_radius / 600.0)
            largest = (penetration * vertical_cost).masked_fill(~pairs, 0.0).topk(
                min(int(topk_neighbors), active.shape[-1]), dim=-1).values
            maximum = maximum + 0.35 * largest.sum(dim=-1)
        risk.append(maximum)
    return 0.55 * risk[0] + 0.45 * risk[1]


def _expected_mode_risk_single(physical, active, probabilities, controls, *, dense=False, overlap=False,
                               vertical_margin=0.0, horizontal_margin=0.0, topk_neighbors=3,
                               horizons=(60.0, 120.0), horizon_weights=(0.55, 0.45)):
    state = PhysicalState(*physical)
    axes = torch.eye(controls.shape[-1], device=controls.device, dtype=controls.dtype)
    commands = torch.cat((torch.zeros_like(controls.unsqueeze(-2)), controls.unsqueeze(-1) * axes), dim=-2)
    expanded = PhysicalState(state.position.unsqueeze(-2), state.direction.unsqueeze(-2),
                             *(field.unsqueeze(-1) for field in state.tensors()[2:]))
    forecast = _forecast_command(expanded, commands, dense=dense)
    velocity = forecast.direction * forecast.ground_speed.unsqueeze(-1)
    horizontal = state.position[..., :2]
    relative = (horizontal.unsqueeze(-2) - horizontal.unsqueeze(-3))[..., None, None, :]
    change = velocity[:, :, None, :, None] - velocity[:, None, :, None, :]
    weights = probabilities[:, :, None, :, None] * probabilities[:, None, :, None, :]
    fields = forecast.position[..., 2], forecast.selected_altitude, forecast.vertical_speed
    own = tuple(field[:, :, None, :, None] for field in fields)
    other = tuple(field[:, None, :, None, :] for field in fields)
    pairs = _active_pairs(active)
    if overlap:
        rate_i = torch.where(own[2] != 0, own[2], 1.0)
        rate_j = torch.where(other[2] != 0, other[2], 1.0)
        level_capture_i = (own[1] - own[0]) / rate_i
        level_capture_j = (other[1] - other[0]) / rate_j
    risks = []
    for horizon in horizons:
        distance, time, _ = closest_approach(relative, change, horizon)
        gap = (_altitude_at(*own, time) - _altitude_at(*other, time)).abs()
        if overlap:
            with torch.no_grad():
                entry, exit, intersects = _ball_interval(relative, change, SCALE.horizontal_radius, horizon)
                lo = torch.where(intersects, entry, 0.0)
                hi = torch.where(intersects, exit, 0.0)
            capture_i = level_capture_i.clamp(lo, hi)
            capture_j = level_capture_j.clamp(lo, hi)
            times = torch.stack((lo, hi, capture_i, capture_j))
            gaps = (
                _altitude_at(*(f.unsqueeze(0) for f in own), times)
                - _altitude_at(*(f.unsqueeze(0) for f in other), times)
            )
            minimum = torch.maximum(gaps.amin(dim=0), -gaps.amax(dim=0)).clamp_min(0.0)
            gap = torch.where(intersects, torch.minimum(gap, minimum), gap)
        horizontal_band, vertical_band = _margin_bands(
            distance, gap, vertical_margin=vertical_margin, horizontal_margin=horizontal_margin,
        )
        vertical_cost = vertical_band.sigmoid()
        pair_risk = (horizontal_band.sigmoid() * vertical_cost * weights).sum(dim=(-1, -2))
        maximum = pair_risk.masked_fill(~pairs, 0.0).amax(dim=-1)
        if dense:
            penetration = softplus(horizontal_band) / (SCALE.horizontal_radius / 600.0)
            pair_penetration = (penetration * vertical_cost * weights).sum(dim=(-1, -2))
            largest = pair_penetration.masked_fill(~pairs, 0.0).topk(
                min(int(topk_neighbors), active.shape[-1]), dim=-1).values
            maximum = maximum + 0.35 * largest.sum(dim=-1)
        risks.append(maximum)
    return sum(w * r for w, r in zip(horizon_weights, risks, strict=True))


def expected_mode_risk(physical, active, probabilities, controls, *, dense=False, overlap=False,
                       vertical_margin=0.0, horizontal_margin=0.0, topk_neighbors=3, heading_scale=1.0):
    """Evaluate each aircraft pair under the actor's four action modes (optionally blended with multi-step heading)."""
    base = _expected_mode_risk_single(
        physical, active, probabilities, controls,
        dense=dense, overlap=overlap, vertical_margin=vertical_margin,
        horizontal_margin=horizontal_margin, topk_neighbors=topk_neighbors,
    )
    if heading_scale <= 1.0:
        return base
    scaled = torch.stack((controls[..., 0], controls[..., 1], controls[..., 2] * float(heading_scale)), dim=-1)
    sustained = _expected_mode_risk_single(
        physical, active, probabilities, scaled,
        dense=dense, overlap=overlap, vertical_margin=vertical_margin,
        horizontal_margin=horizontal_margin, topk_neighbors=topk_neighbors,
    )
    return 0.5 * base + 0.5 * sustained


def upstream_decongestion_risk(physical, active, probabilities, controls, *,
                               long_horizons=(135.0, 180.0), hub_times=(90.0, 120.0, 150.0, 180.0),
                               hub_radius_m=12_000.0, hub_threshold=2.2, speed_alt_only=False):
    """Differentiable, strictly mirror-invariant long-horizon upstream decongestion & hub-crowding loss.

    Combines:
      1. Extended long-horizon (135 s, 180 s) pairwise 3D CPA risk with proactive buffers, encouraging
         early speed staggering (time-shifting arrivals by 1-2.5 km) and pre-stratification.
      2. Smooth multi-aircraft hub/clique crowding excess above `hub_threshold` neighbors within
         `hub_radius_m` at future timestamps `hub_times`, leaving sparse 2-3 ac crossings untouched
         while actively breaking up converging 4-10 ac hubs 90-180 s before vertical layers saturate.
      3. When `speed_alt_only=True` (v8.0), gradients into heading magnitude and heading-mode logits
         are exactly zeroed while keeping exact forward probabilities, so far-range decongestion
         drives clean speed time-staggering and early 4-stack vertical pre-stratification with zero
         premature heading zig-zags.
    """
    if speed_alt_only:
        controls = torch.stack((controls[..., 0], controls[..., 1], controls[..., 2].detach()), dim=-1)
        p_hdg = probabilities[..., 3:4].detach()
        p_rest = probabilities[..., :3]
        p_rest_sum = p_rest.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        probabilities = torch.cat((p_rest * ((1.0 - p_hdg) / p_rest_sum), p_hdg), dim=-1)
    long_cpa = _expected_mode_risk_single(
        physical, active, probabilities, controls,
        dense=True, overlap=True, vertical_margin=12.0, horizontal_margin=1500.0,
        topk_neighbors=6, horizons=long_horizons, horizon_weights=(0.55, 0.45),
    )
    state = PhysicalState(*physical)
    axes = torch.eye(controls.shape[-1], device=controls.device, dtype=controls.dtype)
    commands = torch.cat((torch.zeros_like(controls.unsqueeze(-2)), controls.unsqueeze(-1) * axes), dim=-2)
    expanded = PhysicalState(state.position.unsqueeze(-2), state.direction.unsqueeze(-2),
                             *(field.unsqueeze(-1) for field in state.tensors()[2:]))
    forecast = _forecast_command(expanded, commands, dense=True)
    # Expected velocity and altitude trajectories under the actor's 4 mode probabilities.
    mode_vel = forecast.direction * forecast.ground_speed.unsqueeze(-1)  # [B, N, 4, 2]
    exp_vel = (probabilities.unsqueeze(-1) * mode_vel).sum(dim=-2)  # [B, N, 2]
    pos0 = state.position[..., :2]  # [B, N, 2]
    z0 = forecast.position[..., 2]  # [B, N, 4]
    z_sel = forecast.selected_altitude
    z_vs = forecast.vertical_speed
    pairs = _active_pairs(active)

    excess_terms = []
    for t in hub_times:
        tf = float(t)
        pos_t = pos0 + tf * exp_vel  # [B, N, 2]
        rel_h = pos_t.unsqueeze(-2) - pos_t.unsqueeze(-3)  # [B, N, N, 2]
        dist_h = torch.sqrt(rel_h.square().sum(dim=-1) + 1.0)
        z_t = (probabilities * _altitude_at(z0, z_sel, z_vs, tf)).sum(dim=-1)  # [B, N]
        dist_v = (z_t.unsqueeze(-1) - z_t.unsqueeze(-2)).abs()
        w_h = torch.sigmoid((float(hub_radius_m) - dist_h) / 2000.0)
        w_v = 0.35 + 0.65 * torch.sigmoid((2.0 * LAYER - dist_v) / 30.0)
        crowd = (w_h * w_v).masked_fill(~pairs, 0.0).sum(dim=-1)  # [B, N]
        excess = (softplus(4.0 * (crowd - float(hub_threshold))) / 4.0).square()
        excess_terms.append(excess)
    hub_risk = torch.stack(excess_terms, dim=0).amax(dim=0)
    return 0.55 * long_cpa + 0.45 * hub_risk
