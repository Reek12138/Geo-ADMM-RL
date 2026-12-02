"""Run device replay and Geo-ADMM policy updates from either BlueSky sampler."""

import argparse
from errno import EDQUOT, ENOSPC
from functools import partial
import importlib.util
import json
from math import cos, isfinite, pi
from pathlib import Path
import sys
from time import perf_counter, sleep

import torch

from core.conflict_graph import greedy_colors
from envs.bluesky_fleet import FLEET_PROFILES, validate_fleet_profile
from envs.bluesky_graph import (
    CROSS_TRACK_NODE_FEATURE, FAR_CONFLICT_FEATURES, SCALE, SELECTED_ALTITUDE_EDGE_FEATURES,
    SELECTED_ALTITUDE_NODE_FEATURE, ObservationProfile,
)
from envs.bluesky_safety import PhysicalState, _infeasible_heading_escape, lookahead_risk, protected_command
from envs.bluesky_traffic import ALL_FAMILIES, MIXTURE_NAMES
from eval.admm_gap_mpc import corridor_recovery_heading, plan_gap_maneuver
from train.td3 import (
    REPLAY_EVENTS, CollisionHorizon, CrossingExploration, DeviceReplay, MultiStepReturns, Rollout, TD3,
    converging_neighbor_degree, encode_executed_action, load_teacher_data, mirror_replay_batch,
)


def _environment(args, device):
    half_km = float(getattr(args, "airspace_half_km", 150.0))
    horizon_s = float(getattr(args, "lookahead_horizon", SCALE.horizon) or SCALE.horizon)
    fleet_profile = validate_fleet_profile(getattr(args, "fleet_profile", "b737"))
    if args.plan in ("a", "native"):
        from envs.bluesky_workers import NativeWorkers, WorkerConfig

        config = WorkerConfig(args.envs, args.aircraft, args.sim_dt, args.control_dt, args.max_steps,
                              args.seed, args.plan == "native", args.family,
                              args.audit_frames or args.timed_departures or bool(args.collision_critic_weight),
                              args.timed_departures,
                              detection_metres=1000 * args.detection_km,
                              geodesic_navigation=args.geodesic_navigation, correlated_yaw=args.correlated_yaw,
                              training_yaw_degrees=args.training_yaw_degrees,
                              cross_track_observation=args.cross_track_observation,
                              far_conflict_observation=args.far_conflict_observation,
                              selected_altitude_observation=args.selected_altitude_observation,
                              navdata=getattr(args, "navdata", None),
                              airspace_half_km=half_km,
                              horizon_seconds=horizon_s,
                              fleet_profile=fleet_profile)
        return NativeWorkers(args.workers, config, args.output, device)

    from bluesky.rl_gpu import B737PerfConfig, TorchVecEnvConfig
    from envs.bluesky_plan_b import GeoTorchBlueSky

    config = TorchVecEnvConfig(num_envs=args.envs, max_aircraft=args.aircraft, sim_dt=args.sim_dt,
                               control_dt=args.control_dt, max_steps=args.max_steps, hdg_deadband_deg=0.25,
                               airspace_half_km=half_km,
                               device=str(device), seed=args.seed, dtype=torch.float64 if args.physics64 else torch.float32)
    perf = None
    if args.performance_calibration:
        measured = json.loads(args.performance_calibration.read_text())
        names = ("axmax_mps2", "bank_def_rad", "vs_def_mps")
        perf = B737PerfConfig(**{name: measured[name] for name in names})
    return GeoTorchBlueSky(config, family=args.family, perf=perf, timed_departures=args.timed_departures,
                          audit_physics=bool(args.collision_critic_weight and args.family not in ("full_mixture", "complex_mixture", "universal_mixture", "real_airspace_mixture")
                                             and args.event_checks_per_decision == 1),
                          detection_metres=1000 * args.detection_km, geodesic_navigation=args.geodesic_navigation,
                          correlated_yaw=args.correlated_yaw, cross_track_observation=args.cross_track_observation,
                          native_contact_tolerance=args.native_contact_tolerance,
                          event_checks_per_decision=args.event_checks_per_decision,
                          far_conflict_observation=args.far_conflict_observation,
                          selected_altitude_observation=args.selected_altitude_observation,
                          horizon_seconds=horizon_s,
                          fleet_profile=fleet_profile,
                          multi_scale_sensing_fraction=float(getattr(args, "multi_scale_sensing_fraction", 0.0)))


def _shaping(graph, future, action, terminal, *, efficiency_weight=0.0, cruise_target_speed=0.925):
    active = graph[-1]
    progress = (graph[0][..., 7] - future[0][..., 7]).clamp(-0.02, 0.02) * 25
    turn_improvement = (future[0][..., 6] - graph[0][..., 6]).clamp(-0.2, 0.2)
    if efficiency_weight > 0.0:
        speed_prog = ((future[0][..., 0] - 0.80) / 0.15).clamp(-1.0, 1.2) * future[0][..., 6].clamp(0.0, 1.0)
        eff_term = efficiency_weight * (0.25 * speed_prog - 0.06)
        at_cruise = graph[0][..., 0] >= (cruise_target_speed - 0.02)
        hold = action[..., 0] * (~graph[2].any(dim=-1) & at_cruise)
        shaped = (progress + 0.1 * turn_improvement + eff_term).masked_fill(terminal, 0.0)
    else:
        hold = action[..., 0] * (~graph[2].any(dim=-1))
        shaped = (progress + 0.1 * turn_improvement).masked_fill(terminal, 0.0)
    return (shaped + 0.015 * hold).masked_fill(~active, 0.0)


def _cross_track_penalty(graph, future, terminal, category):
    free = ~graph[2].any(dim=-1) & ~future[2].any(dim=-1)
    return_to_route = (category == 2).unsqueeze(-1) & graph[-1] & (graph[0][..., 8] < 0.5)
    deviation = (future[0][..., 9].abs() - 0.15).clamp_min(0).square()
    return deviation.masked_fill(~(free & return_to_route) | terminal, 0.0)


def _write_with_storage_retry(write, path):
    delays = (2, 5, 10, 20, 40)
    for attempt in range(len(delays) + 1):
        try:
            write()
            return
        except OSError as error:
            if error.errno not in (ENOSPC, EDQUOT) or attempt == len(delays):
                raise
            print(f"{path}: {error.strerror}. Retrying in {delays[attempt]} seconds.",
                  file=sys.stderr, flush=True)
            sleep(delays[attempt])


def _append_metrics(path, record):
    data = (record + "\n").encode()
    offset = None

    def append():
        nonlocal offset
        with path.open("ab", buffering=0) as log:
            end = log.tell()
            if offset is None:
                offset = end
            elif end > offset:
                # Roll back a partial write before retrying this same record.
                log.truncate(offset)
            if log.write(data) != len(data):
                raise OSError(ENOSPC, "Incomplete metrics append")

    _write_with_storage_retry(append, path)


def _save(learner, args, decision, totals, filename):
    checkpoint = args.output / filename
    temporary = checkpoint.with_suffix(".tmp")
    state = {
        "actor": learner.actor.state_dict(), "critic": learner.critic.state_dict(), "width": args.width,
        "target_actor": learner.target_actor.state_dict(), "target_critic": learner.target_critic.state_dict(),
        "actor_optimizer": learner.actor_optimizer.state_dict(), "critic_optimizer": learner.critic_optimizer.state_dict(),
        "updates": learner.updates, "decisions": decision, "episodes": int(totals[0]),
        "training_plan": args.plan,
        "equivariant_actor": getattr(learner.actor, "equivariant_actor", False),
        "outcome_counts": totals.tolist(),
        "observation_profile": ObservationProfile(
            1000 * args.detection_km, args.geodesic_navigation,
            args.cross_track_observation, args.far_conflict_observation,
            args.selected_altitude_observation,
            float(getattr(args, "lookahead_horizon", SCALE.horizon) or SCALE.horizon),
        ).checkpoint_dict(),
    }
    if state["equivariant_actor"]:
        state["admm_warmstart_reflection"] = "even"
    if learner.actor.architecture_config:
        state["actor_architecture"] = dict(learner.actor.architecture_config)
    if learner.collision_heads is not None:
        state["collision_critic"] = learner.collision_state()
    if learner.raw_value_heads is not None:
        state["raw_critic"] = {
            "value_heads": learner.raw_value_heads.state_dict(),
            "target_value_heads": learner.target_raw_value_heads.state_dict(),
        }
    def save():
        with temporary.open("wb") as handle:
            torch.save(state, handle)
        temporary.replace(checkpoint)

    _write_with_storage_retry(save, checkpoint)


@torch.no_grad()
def _reset_columns(weight, columns, optimizer=None):
    weight[:, columns] = 0
    if optimizer is not None:
        for value in optimizer.state.get(weight, {}).values():
            if torch.is_tensor(value) and value.shape == weight.shape:
                value[:, columns] = 0


def _reset_far_conflict_weights(network, optimizer=None):
    _reset_columns(network.encoder.embed_nodes.weight, FAR_CONFLICT_FEATURES, optimizer)


def _initialize_cross_track_weights(network, optimizer=None):
    _reset_columns(network.encoder.embed_nodes.weight, CROSS_TRACK_NODE_FEATURE, optimizer)


@torch.no_grad()
def _initialize_selected_altitude_weights(network, optimizer=None, *, from_plan_b=False):
    nodes = network.encoder.embed_nodes.weight
    selected = SELECTED_ALTITUDE_NODE_FEATURE
    if from_plan_b:
        # The old Plan B's field 3 was altitude minus selected altitude.
        former = -nodes[:, 3].clone()
        _reset_columns(nodes, (3, selected), optimizer)
        nodes[:, selected].copy_(former)
    else:
        _reset_columns(nodes, selected, optimizer)
    _reset_columns(network.encoder.embed_edges.weight, SELECTED_ALTITUDE_EDGE_FEATURES, optimizer)


def _training_plan(checkpoint, path):
    if "training_plan" in checkpoint:
        return checkpoint["training_plan"]
    config = path.with_name("config.json")
    return json.loads(config.read_text()).get("plan") if config.is_file() else None


def _unprotected_worlds(previous, reset, fraction, rng):
    draws = torch.rand(previous.shape, device=previous.device, generator=rng)
    return torch.where(reset, draws < fraction, previous)


def _run(args, device, learner, environment, monitor=None, resume=None):
    graph = environment.reset()
    exploration = (CrossingExploration(graph[-1], args.crossing_exploration_steps, args.seed + 29)
                   if args.crossing_exploration_steps > 1 else None)
    horizon = CollisionHorizon(args.collision_label_horizon) if args.collision_label_horizon else None
    collision_returns = bool(args.multi_step_return and args.collision_critic_weight and args.collision_critic_target == "td")
    return_window = (MultiStepReturns(args.return_window, learner.discount, aggregate=args.multi_step_return,
                                      collision_returns=collision_returns,
                                      window_events=getattr(args, "window_terminal_events", False))
                     if args.return_window > 1 else None)
    period = getattr(args, "admm_communication_period", None)
    gap_policy = getattr(args, "admm_gap_policy", "hold")
    interval = max(1, int(round(period / args.control_dt))) if period is not None else 1
    gap_labels = bool(args.admm_k) and interval > 1
    replay = DeviceReplay(args.replay, device, args.seed + 1, stratified=args.stratified_replay,
                          terminal_replay=args.terminal_replay, collision_labels=bool(args.collision_critic_weight),
                          observed_collision_labels=horizon is not None, route_counts=args.stratified_replay,
                          topology_replay=args.topology_replay, collision_returns=collision_returns,
                          protection_labels=bool(args.unprotected_rollout_fraction),
                          successor_geometry=args.projected_target_action,
                          gap_labels=gap_labels,
                          crossing_fraction=getattr(args, "crossing_replay_fraction", 0.4),
                          topology_fraction=getattr(args, "topology_replay_fraction", 0.25),
                          actor_collision_fraction=getattr(args, "actor_collision_replay_fraction", 0.0),
                          balance_protection_events=getattr(args, "balance_protection_terminal_replay", False))
    s8_shield = getattr(args, "s8_shield", False)
    align_h = getattr(args, "align_safety_horizon", False) or s8_shield
    het_safety = getattr(args, "heterogeneous_safety", False) or s8_shield
    safety_horizon = args.lookahead_horizon if align_h else None
    project = partial(protected_command, iterations=args.admm_k, fallback=args.admm_fallback,
                      by_component=args.component_projection, vertical_heading=args.vertical_heading,
                      directional_heading=args.directional_heading, extra_rounds=args.dense_extra_rounds,
                      batched_layer_search=args.batched_layer_search, joint_layer_search=args.joint_layer_search,
                      batched_layer_margin=getattr(args, "batched_layer_margin", 0.0),
                      early_layer_search=getattr(args, "early_layer_search", False),
                      exact_layer_forecast=getattr(args, "exact_layer_forecast", False),
                      preserve_imminent_clearance=getattr(args, "preserve_imminent_clearance", False),
                      joint_layer_reserve=args.joint_layer_reserve,
                      horizon=safety_horizon, s8_shield=s8_shield, emergency_3d_escape_enabled=False)
    distill_zero_project = partial(
        protected_command, iterations=args.admm_k, fallback=args.admm_fallback,
        by_component=args.component_projection, vertical_heading=args.vertical_heading,
        directional_heading=args.directional_heading, extra_rounds=args.dense_extra_rounds,
        batched_layer_search=args.batched_layer_search, joint_layer_search=args.joint_layer_search,
        batched_layer_margin=0.0, early_layer_search=getattr(args, "early_layer_search", False),
        exact_layer_forecast=getattr(args, "exact_layer_forecast", False),
        preserve_imminent_clearance=getattr(args, "preserve_imminent_clearance", False),
        joint_layer_reserve=args.joint_layer_reserve,
        horizon=safety_horizon, s8_shield=s8_shield, emergency_3d_escape_enabled=False,
    )
    gap_margin = getattr(args, "batched_layer_margin", 0.0) or 6.0

    def _hold_gap_projector(proposal, physical, adjacency, active):
        return torch.zeros_like(proposal[..., 4:])

    def _mpc_gap_projector(proposal, physical, adjacency, active):
        gap_opts = dict(horizon=safety_horizon, align_horizon=True) if safety_horizon is not None else {}
        if s8_shield:
            gap_opts.update(s8_shield=True, emergency_3d_escape_enabled=False)
        commands, _, _ = plan_gap_maneuver(physical, active, proposal[..., 4:], margin=gap_margin, **gap_opts)
        return commands

    gap_projector = None
    if gap_labels:
        gap_projector = _mpc_gap_projector if gap_policy == "mpc" else _hold_gap_projector
    target_projector = project if args.projected_target_action else None
    actor_projector = project if args.projected_actor_ste else None
    sampled_worlds = args.batch // 2 if args.mirror_replay else args.batch
    start_decision = int(resume["decisions"]) if resume else 0
    initial_counts = resume.get("outcome_counts", [int(resume["episodes"]), 0, 0, 0, 0]) if resume else [0] * 5
    totals = torch.tensor(initial_counts, dtype=torch.int64, device=device)
    start_updates = learner.updates
    warmup_updates = getattr(args, "critic_warmup_updates", 0)
    learner.critic_warmup_updates = start_updates + warmup_updates
    learner.anchor_start_update = start_updates + warmup_updates
    if args.decisions <= start_decision:
        raise ValueError("Decision limit must exceed the saved decision count")
    losses = torch.zeros(2, device=device)
    actor_updates_done = 0
    coordination_losses = torch.zeros((), device=device) if args.coordination_weight else None
    collision_losses = torch.zeros((), device=device) if args.collision_critic_weight else None
    collision_labels_seen = torch.zeros((), dtype=torch.long, device=device) if args.collision_critic_weight else None
    observed_collision_labels_seen = torch.zeros((), dtype=torch.long, device=device) if horizon else None
    interventions = torch.zeros((), dtype=torch.int64, device=device)
    accumulated_risk = torch.zeros((), device=device)
    trained_mixture = torch.zeros(3, dtype=torch.long, device=device)
    critic_events = torch.zeros(len(REPLAY_EVENTS), dtype=torch.long, device=device)
    actor_events = torch.zeros_like(critic_events)
    sampled_topology = torch.zeros((len(MIXTURE_NAMES), 9), dtype=torch.long, device=device)
    mixed_traffic = args.family in ("full_mixture", "complex_mixture", "universal_mixture", "real_airspace_mixture")
    outcomes_by_traffic = torch.zeros((len(MIXTURE_NAMES), len(initial_counts)), dtype=torch.long, device=device)
    unprotected = None
    step_unprotected_fraction = getattr(args, "unprotected_step_fraction", 0.0)
    distill_unprotected_projection = getattr(args, "distill_unprotected_projection", False)
    distill_gap_mpc = getattr(args, "distill_gap_mpc", False)
    per_aircraft_distill_feasible = getattr(args, "per_aircraft_distill_feasible", False)
    equivariant_distill_teacher = getattr(args, "equivariant_distill_teacher", False)
    zero_proposal_distill_teacher = getattr(args, "zero_proposal_distill_teacher", False)
    distill_act_only = getattr(args, "distill_act_only", False)
    distill_heading_escape = getattr(args, "distill_heading_escape", False)
    intervention_penalty = float(getattr(args, "intervention_penalty", 0.05))
    shadow_labels_sampled = torch.zeros((), dtype=torch.long, device=device) if distill_unprotected_projection else None
    gap_mpc_labels_recorded = torch.zeros((), dtype=torch.long, device=device) if distill_gap_mpc else None
    heading_escape_labels_recorded = torch.zeros((), dtype=torch.long, device=device) if distill_heading_escape else None
    step_projection_rng = None
    if args.unprotected_rollout_fraction:
        projection_rng = torch.Generator(device=device).manual_seed(args.seed + 19)
        first = torch.ones(graph[-1].shape[0], dtype=torch.bool, device=device)
        unprotected = _unprotected_worlds(~first, first, args.unprotected_rollout_fraction, projection_rng)
        unprotected_steps = torch.zeros((), dtype=torch.long, device=device)
        unprotected_outcomes = torch.zeros_like(totals)
        protection_events = torch.zeros((2, len(REPLAY_EVENTS)), dtype=torch.long, device=device)
    elif step_unprotected_fraction > 0:
        step_projection_rng = torch.Generator(device=device).manual_seed(args.seed + 19)
        unprotected_steps = torch.zeros((), dtype=torch.long, device=device)
    explored = 0
    schedule_start = start_updates if args.update_schedule_from_resume else 0
    base_actor_lr = args.learning_rate if getattr(args, "actor_learning_rate", None) is None else args.actor_learning_rate
    monitor_interval = getattr(args, "monitor_every_episodes", 0)
    next_episode_check = initial_counts[0] + monitor_interval
    stopped_by_monitor = False
    next_checkpoint = (schedule_start + ((start_updates - schedule_start) // args.checkpoint_every + 1)
                       * args.checkpoint_every if args.checkpoint_every else 0)
    begin = perf_counter()
    last = begin

    def learn(decision):
        nonlocal actor_updates_done
        if replay.size >= args.batch and decision - start_decision >= args.warmup:
            for _ in range(args.updates):
                if args.cosine_updates:
                    critic_frac = min(max(0, learner.updates - schedule_start) / args.cosine_updates, 1.0)
                    critic_scale = 0.1 + 0.9 * (1 + cos(pi * critic_frac)) / 2
                    learner.critic_optimizer.param_groups[0]["lr"] = args.learning_rate * critic_scale
                    actor_span = max(1, args.cosine_updates - warmup_updates)
                    actor_frac = min(max(0, learner.updates - (schedule_start + warmup_updates)) / actor_span, 1.0)
                    actor_scale = 0.1 + 0.9 * (1 + cos(pi * actor_frac)) / 2
                    for group in learner.actor_optimizer.param_groups:
                        group["lr"] = base_actor_lr * group.get("lr_mult", 1.0) * actor_scale
                will_update_actor = (learner.updates + 1 > learner.critic_warmup_updates) and (learner.updates % 2 == 1)
                batch, actor_batch = replay.sample_for_learning(sampled_worlds, update_actor=will_update_actor)
                if args.mirror_replay:
                    batch = mirror_replay_batch(batch)
                    if actor_batch is not None:
                        actor_batch = mirror_replay_batch(actor_batch)
                if batch.unprotected is not None:
                    indices = batch.unprotected.long() * len(REPLAY_EVENTS) + batch.events
                    counts = torch.nn.functional.one_hot(indices, num_classes=protection_events.numel()).sum(dim=0)
                    protection_events.add_(counts.reshape_as(protection_events))
                if args.stratified_replay:
                    trained_mixture.add_(torch.nn.functional.one_hot(batch.category, num_classes=3).sum(dim=0))
                    critic_events.add_(torch.nn.functional.one_hot(batch.events, num_classes=len(REPLAY_EVENTS)).sum(dim=0))
                    indices = batch.category * sampled_topology.shape[-1] + batch.route_count
                    counts = torch.nn.functional.one_hot(indices, num_classes=sampled_topology.numel()).sum(dim=0)
                    sampled_topology.add_(counts.reshape_as(sampled_topology))
                critic, actor = learner.update(batch, actor_batch=actor_batch, target_projector=target_projector,
                                               actor_projector=actor_projector, gap_projector=gap_projector)
                losses[0] += critic
                if collision_losses is not None:
                    collision_losses.add_(learner.last_collision_loss)
                    collision_labels_seen.add_(batch.collision_aircraft.sum())
                if observed_collision_labels_seen is not None:
                    observed_collision_labels_seen.add_(batch.observed_collision.sum())
                if actor is not None:
                    actor_updates_done += 1
                    losses[1] += actor
                    if coordination_losses is not None:
                        coordination_losses.add_(learner.last_coordination_loss)
                    actor_sample = actor_batch if actor_batch is not None else batch
                    if shadow_labels_sampled is not None:
                        teacher_delta = (actor_sample.teacher - actor_sample.action[..., 4:]).square().sum(-1)
                        shadow_labels_sampled.add_((actor_sample.teacher_mask & (teacher_delta > 1e-4)).sum())
                    if args.stratified_replay:
                        actor_events.add_(torch.nn.functional.one_hot(actor_sample.events,
                                                                      num_classes=len(REPLAY_EVENTS)).sum(dim=0))

    lnav_max_overlap = int(getattr(args, "lnav_heading_max_overlap_degree", 0))
    use_corridor_recovery = (bool(getattr(args, "mpc_corridor_recovery", False))
                             and args.cross_track_observation and args.admm_k and gap_policy == "mpc" and interval > 1)
    previous_cross_track = None

    for decision in range(start_decision + 1, args.decisions + 1):
        chunks = zip(*(tensor.split(args.inference_batch) for tensor in graph), strict=True)
        if exploration is None:
            predictions = [learner.proposal_and_consensus(chunk, explore=True) for chunk in chunks]
        else:
            noise = exploration.draw(graph[-1], environment.category)
            noise_chunks = zip(*(tensor.split(args.inference_batch) for tensor in noise), strict=True)
            predictions = [learner.proposal_and_consensus(chunk, explore=True, crossing_exploration=bias)
                           for chunk, bias in zip(chunks, noise_chunks, strict=True)]
        action, *consensus = [torch.cat(tensors) for tensors in zip(*predictions, strict=True)]
        physical = environment.physical
        step_kin = getattr(environment, "aircraft_kinematics", None) if het_safety else None
        executed = action[..., 4:]
        feasible = torch.zeros_like(graph[-1])
        aircraft_feasible = feasible
        safety_override = torch.zeros_like(graph[-1])
        scheduled = bool(args.admm_k) and ((decision - 1) % interval == 0)
        in_conflict = None
        gap_feasible = None
        teacher = executed
        distill_ok = aircraft_feasible
        distill_in_conflict = None
        distill_gap_feasible = None
        if scheduled:
            if per_aircraft_distill_feasible:
                executed, feasible, aircraft_feasible = project(
                    action, physical, graph[2], graph[3], consensus, return_aircraft_feasible=True,
                    kinematics=step_kin,
                )
            else:
                executed, feasible = project(action, physical, graph[2], graph[3], consensus, kinematics=step_kin)
                aircraft_feasible = feasible
            safety_override = graph[-1]
            if equivariant_distill_teacher:
                obs_colors = greedy_colors(graph[2])
                if zero_proposal_distill_teacher:
                    off_route = graph[0][..., 8] < 0.5
                    zero_hdg = torch.where(off_route, action[..., 6], torch.zeros_like(action[..., 6]))
                    has_hdg = zero_hdg.abs() > 0.05
                    teacher_action = torch.zeros_like(action)
                    teacher_action[..., 0] = (~has_hdg).to(action.dtype)
                    teacher_action[..., 3] = has_hdg.to(action.dtype)
                    teacher_action[..., 6] = zero_hdg
                    teacher_consensus = None
                    teacher_proj = distill_zero_project
                else:
                    teacher_action = action
                    teacher_consensus = consensus
                    teacher_proj = project
                if per_aircraft_distill_feasible:
                    teacher, _, distill_ok = teacher_proj(
                        teacher_action, physical, graph[2], graph[3], teacher_consensus,
                        return_aircraft_feasible=True, tie_colors=obs_colors, kinematics=step_kin,
                    )
                else:
                    teacher, distill_ok = teacher_proj(
                        teacher_action, physical, graph[2], graph[3], teacher_consensus, tie_colors=obs_colors,
                        kinematics=step_kin,
                    )
                if distill_heading_escape:
                    escaped = _infeasible_heading_escape(
                        PhysicalState(*physical), teacher, graph[3], distill_ok, imminent_horizon=120.0, nodes=graph[0],
                        horizon=safety_horizon if safety_horizon is not None else SCALE.horizon,
                        kinematics=step_kin,
                        horizontal_buffer=220.0 if s8_shield else 0.0,
                        wall_threshold=0.78 if s8_shield else 0.85,
                        wall_horizon_s=55.0 if s8_shield else 45.0,
                    )
                    lnav_blocked = graph[0][..., 8] > 0.5
                    if lnav_max_overlap > 0:
                        lnav_blocked = lnav_blocked & (converging_neighbor_degree(graph) <= lnav_max_overlap)
                    near_wall = graph[0][..., CROSS_TRACK_NODE_FEATURE].abs() > 0.65
                    hdg_escaped = graph[3] & ~distill_ok & ~lnav_blocked & ~near_wall & (escaped[..., 2].abs() > 0.5)
                    if hdg_escaped.any():
                        pure_hdg = torch.zeros_like(teacher)
                        pure_hdg[..., 2] = escaped[..., 2]
                        teacher = torch.where(hdg_escaped.unsqueeze(-1), pure_hdg, teacher)
                        distill_ok = distill_ok | hdg_escaped
                        heading_escape_labels_recorded += hdg_escaped.sum()
            else:
                teacher = executed
                distill_ok = aircraft_feasible if per_aircraft_distill_feasible else feasible
        elif args.admm_k and gap_policy == "hold":
            executed = torch.zeros_like(executed)
            teacher = executed
        elif args.admm_k and gap_policy == "mpc":
            gap_extra = dict(kinematics=step_kin)
            if safety_horizon is not None:
                gap_extra["horizon"] = safety_horizon
                gap_extra["align_horizon"] = True
            if s8_shield:
                gap_extra["s8_shield"] = True
                gap_extra["emergency_3d_escape_enabled"] = False
            route_heading = (corridor_recovery_heading(
                graph[0], previous_cross_track, args.control_dt,
                **(dict(horizon=safety_horizon) if safety_horizon is not None else {}),
                s8_shield=s8_shield,
            ) if use_corridor_recovery else None)
            executed, _, _, in_conflict, gap_feasible = plan_gap_maneuver(
                physical, graph[3], executed, margin=gap_margin, route_heading=route_heading,
                return_conflict_mask=True, return_feasible_mask=True,
                nodes=graph[0] if s8_shield else None, **gap_extra,
            )
            safety_override = graph[-1] & in_conflict
            if equivariant_distill_teacher and distill_gap_mpc:
                obs_colors = greedy_colors(graph[2])
                if zero_proposal_distill_teacher:
                    off_route = graph[0][..., 8] < 0.5
                    gap_proposal = torch.zeros_like(action[..., 4:])
                    gap_proposal[..., 2] = torch.where(off_route, action[..., 6], torch.zeros_like(action[..., 6]))
                    teacher_gap_margin = 0.0
                else:
                    gap_proposal = action[..., 4:]
                    teacher_gap_margin = gap_margin
                teacher, _, _, distill_in_conflict, distill_gap_feasible = plan_gap_maneuver(
                    physical, graph[3], gap_proposal, margin=teacher_gap_margin, route_heading=route_heading,
                    return_conflict_mask=True, return_feasible_mask=True, tie_colors=obs_colors,
                    horizontal_progress=distill_heading_escape, imminent_horizon=120.0,
                    nodes=graph[0] if (distill_heading_escape or s8_shield) else None, **gap_extra,
                )
                gap_hdg_escaped = torch.zeros_like(graph[-1])
                if distill_heading_escape:
                    near_wall = graph[0][..., CROSS_TRACK_NODE_FEATURE].abs() > 0.65
                    gap_hdg_escaped = distill_in_conflict & ~distill_gap_feasible & ~near_wall & (teacher[..., 2].abs() > 0.5)
                    distill_gap_feasible = distill_gap_feasible | gap_hdg_escaped
            else:
                teacher = executed
                distill_in_conflict = in_conflict
                distill_gap_feasible = gap_feasible
                gap_hdg_escaped = torch.zeros_like(graph[-1])
        step_raw = None
        if unprotected is not None:
            step_raw = unprotected
        elif step_projection_rng is not None:
            step_raw = torch.rand(graph[-1].shape[0], device=device, generator=step_projection_rng) < step_unprotected_fraction
        distill_tick = scheduled or (distill_gap_mpc and bool(args.admm_k) and gap_policy == "mpc")
        if step_raw is not None:
            executed = torch.where(step_raw[:, None, None], action[..., 4:], executed)
            safety_override = safety_override & ~step_raw.unsqueeze(-1)
            if not (distill_tick and distill_unprotected_projection):
                teacher = torch.where(step_raw[:, None, None], executed, teacher)
        if args.overlap_native:
            environment.start_step(executed)
            learn(decision)
            future, reward, done, info = environment.finish_step()
        else:
            future, reward, done, info = environment.step(executed)
        diff_sq = (executed - action[..., 4:]).square()
        correction = diff_sq.sum(dim=-1)
        interventions += ((correction > 1e-5) & safety_override).sum()
        heading_penalty = min(intervention_penalty, 0.05)
        penalty_weights = diff_sq.new_tensor([intervention_penalty, intervention_penalty, heading_penalty])
        reward = reward.float() - (diff_sq * penalty_weights).sum(dim=-1) * safety_override
        terminal = ~future[-1] | done.unsqueeze(-1)
        if exploration is not None:
            exploration.end(terminal)
        if args.shaped_reward:
            reward = reward + _shaping(
                graph, future, action, terminal,
                efficiency_weight=float(getattr(args, "efficiency_reward_weight", 0.0)),
                cruise_target_speed=float(getattr(args, "cruise_target_speed", 0.925)),
            )
        if args.lookahead_weight:
            risk = lookahead_risk(environment.physical, future[-1],
                                  dense=args.dense_risk, overlap=args.overlap_risk).masked_fill(terminal, 0.0)
            reward = reward - args.lookahead_weight * risk
            accumulated_risk += risk.sum()
        learned_projection = torch.zeros_like(graph[-1])
        if scheduled:
            # Keep feasible shadow labels separate from raw execution and its reward.
            teacher_correction = ((teacher - action[..., 4:]).square().sum(dim=-1)
                                  if (distill_unprotected_projection or equivariant_distill_teacher) else correction)
            learned_projection = graph[-1] & distill_ok & (teacher_correction > 1e-4)
            if distill_act_only:
                learned_projection = learned_projection & (teacher.abs().amax(dim=-1) > 0.01)
        elif distill_gap_mpc and args.admm_k and gap_policy == "mpc":
            teacher_correction = ((teacher - action[..., 4:]).square().sum(dim=-1)
                                  if (distill_unprotected_projection or equivariant_distill_teacher) else correction)
            lnav_heading_turn = (graph[0][..., 8] > 0.5) & (teacher[..., 2].abs() > 0.05) & ~gap_hdg_escaped
            if lnav_max_overlap > 0:
                lnav_heading_turn = lnav_heading_turn & (converging_neighbor_degree(graph) <= lnav_max_overlap)
            learned_projection = (graph[-1] & distill_in_conflict & distill_gap_feasible & ~lnav_heading_turn
                                  & (teacher_correction > 1e-4))
            if distill_act_only:
                learned_projection = learned_projection & (teacher.abs().amax(dim=-1) > 0.01)
            gap_mpc_labels_recorded += learned_projection.sum()
            if heading_escape_labels_recorded is not None:
                heading_escape_labels_recorded += (learned_projection & (teacher[..., 2].abs() > 0.5)).sum()
        category = info.get("category")
        if category is None:
            category = torch.zeros_like(done, dtype=torch.long)
        if args.cross_track_weight:
            reward = reward - args.cross_track_weight * _cross_track_penalty(graph, future, terminal, category)
        events = torch.where(info["collisions"] > 0, 2, (info["arrivals"] > 0).long())
        replay_action = encode_executed_action(action, executed) if args.executed_action_critic else action
        gap_phase = None
        if gap_labels:
            current_is_gap = not scheduled
            next_is_gap = decision % interval != 0
            gap_phase = torch.tensor([[current_is_gap, next_is_gap]], dtype=torch.bool,
                                     device=device).expand(action.shape[0], 2)
        transition = Rollout(graph, replay_action, reward, future, terminal, teacher, learned_projection,
                             physical, category, events,
                             info["collision_aircraft"] if args.collision_critic_weight else None,
                             route_count=info["route_count"] if args.stratified_replay else None,
                             unprotected=unprotected,
                             next_physical=environment.physical if args.projected_target_action else None,
                             gap_phase=gap_phase)
        if horizon is not None:
            transition = horizon.append(transition)
        if transition is not None and return_window is not None:
            transition = return_window.append(transition)
        if transition is not None:
            replay.append(transition)
        if use_corridor_recovery:
            previous_cross_track = torch.where(done.unsqueeze(-1) | ~graph[-1],
                                               future[0][..., CROSS_TRACK_NODE_FEATURE],
                                               graph[0][..., CROSS_TRACK_NODE_FEATURE])
        graph = future
        explored += action.shape[0]
        zero = torch.zeros_like(done, dtype=torch.long)
        outcomes = torch.stack((done, info["arrivals"], info["collisions"],
                                info.get("exits", zero), info.get("timeouts", zero)), dim=-1)
        totals += outcomes.sum(dim=0)
        if unprotected is not None:
            unprotected_steps += unprotected.sum()
            unprotected_outcomes += (outcomes * unprotected.unsqueeze(-1)).sum(dim=0)
            unprotected = _unprotected_worlds(unprotected, done, args.unprotected_rollout_fraction, projection_rng)
        elif step_raw is not None:
            unprotected_steps += step_raw.sum()
        if mixed_traffic:
            membership = torch.nn.functional.one_hot(category, num_classes=len(MIXTURE_NAMES))
            outcomes_by_traffic += (membership.unsqueeze(-1) * outcomes.unsqueeze(-2)).sum(dim=0)
        if not args.overlap_native:
            learn(decision)
        checkpoint_due = next_checkpoint and learner.updates >= next_checkpoint
        episode_boundary = next_episode_check
        if monitor_interval and args.target_episodes and learner.updates >= args.target_updates:
            episode_boundary = min(episode_boundary, args.target_episodes)
        episode_check_due = monitor_interval and int(totals[0]) >= episode_boundary
        if decision % args.log_every == 0 or decision == args.decisions or checkpoint_due or episode_check_due:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - begin
            episodes, arrivals, collisions, exits, timeouts = totals.tolist()
            target_met = bool(args.target_episodes or args.target_updates) and (
                episodes >= args.target_episodes and learner.updates >= args.target_updates
            )
            session_updates = learner.updates - start_updates
            result = {
                "plan": args.plan, "decisions": decision, "seconds": elapsed,
                "episodes": episodes, "arrivals": arrivals, "collisions": collisions,
                "exits": exits, "timeouts": timeouts, "target_met": target_met,
                "admm_interventions": int(interventions),
                "episodes_per_hour": 3600 * (episodes - initial_counts[0]) / elapsed, "updates": learner.updates,
                "updates_per_second": session_updates / elapsed, "env_steps_per_second": explored / elapsed,
                "replay_samples_per_second": args.batch * session_updates / elapsed,
                "peak_torch_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
                "critic_loss": float(losses[0]) / max(session_updates, 1),
                "actor_loss": float(losses[1]) / max(actor_updates_done, 1),
                "interval_seconds": perf_counter() - last,
                "learning_rate": learner.actor_optimizer.param_groups[0]["lr"],
                "critic_learning_rate": learner.critic_optimizer.param_groups[0]["lr"],
                "update_schedule_start": schedule_start,
                "lookahead_risk_per_airspace_step": float(accumulated_risk) / explored,
            }
            if resume:
                result["resume_decision"] = start_decision
                result["resume_updates"] = start_updates
                result["previous_outcomes_available"] = "outcome_counts" in resume
            if coordination_losses is not None:
                result["coordination_loss"] = float(coordination_losses) / max(actor_updates_done, 1)
            if shadow_labels_sampled is not None:
                result["sampled_unprotected_projection_labels"] = int(shadow_labels_sampled)
            if gap_mpc_labels_recorded is not None:
                result["recorded_gap_mpc_projection_labels"] = int(gap_mpc_labels_recorded)
            if heading_escape_labels_recorded is not None:
                result["recorded_heading_escape_labels"] = int(heading_escape_labels_recorded)
            if args.anchor:
                result["anchor_weight"] = learner.current_anchor_weight
            if getattr(args, "projection_decay_updates", 0) > 0:
                result["projection_weight"] = learner.current_projection_weight
            if getattr(args, "actor_q_ramp_updates", 0) > 0:
                result["actor_q_weight"] = learner.current_actor_q_weight
            if collision_losses is not None:
                result["collision_critic_loss"] = float(collision_losses) / max(session_updates, 1)
                result["collision_critic_updates"] = learner.collision_updates
                result["collision_aircraft_sampled"] = int(collision_labels_seen)
            if observed_collision_labels_seen is not None:
                result["observed_collision_aircraft_sampled"] = int(observed_collision_labels_seen)
            if return_window is not None:
                result["critic_return_decisions"] = args.return_window if args.multi_step_return else 1
                result["replay_maturity_decisions"] = args.return_window + max(args.collision_label_horizon - 1, 0)
            if exploration is not None:
                result["crossing_exploration_steps"] = args.crossing_exploration_steps
            if unprotected is not None:
                result["unprotected_airspace_steps"] = int(unprotected_steps)
                result["unprotected_outcomes"] = dict(zip(("episodes", "arrivals", "collisions", "exits", "timeouts"),
                                                           unprotected_outcomes.tolist(), strict=True))
                result["critic_replay_events_by_protection"] = {
                    name: dict(zip(REPLAY_EVENTS, counts, strict=True))
                    for name, counts in zip(("protected", "unprotected"), protection_events.tolist(), strict=True)
                }
            elif step_projection_rng is not None:
                result["unprotected_airspace_steps"] = int(unprotected_steps)
            if mixed_traffic and hasattr(environment, "traffic_draws"):
                result["traffic_draws"] = dict(zip(MIXTURE_NAMES, environment.traffic_draws.tolist(), strict=True))
                fields = ("episodes", "arrivals", "collisions", "exits", "timeouts")
                result["session_outcomes_by_traffic"] = {
                    name: dict(zip(fields, counts, strict=True))
                    for name, counts in zip(MIXTURE_NAMES, outcomes_by_traffic.tolist(), strict=True)
                }
                if args.stratified_replay:
                    result["training_sample_mixture"] = dict(zip(MIXTURE_NAMES, trained_mixture.tolist(), strict=True))
                    result["critic_replay_events"] = dict(zip(REPLAY_EVENTS, critic_events.tolist(), strict=True))
                    result["actor_replay_events"] = dict(zip(REPLAY_EVENTS, actor_events.tolist(), strict=True))
                    result["training_sample_topology"] = {
                        name: {str(lanes): counts[lanes] for lanes in (2, 3, 4, 6, 8)}
                        for name, counts in zip(MIXTURE_NAMES, sampled_topology.tolist(), strict=True)
                    }
                if args.timed_departures:
                    result["launched_aircraft"] = int(environment.launched_aircraft)
            record = json.dumps(result, allow_nan=False)
            _append_metrics(args.output / "metrics.jsonl", record)
            print(record, flush=True)
            last = perf_counter()
            if checkpoint_due:
                _save(learner, args, decision, totals, f"checkpoint-{learner.updates:07d}.pt")
                next_checkpoint += args.checkpoint_every
                while next_checkpoint <= learner.updates:
                    next_checkpoint += args.checkpoint_every
            if monitor is not None:
                before = perf_counter()
                stopped_by_monitor = monitor(learner, args, decision, totals, target_met or decision == args.decisions) is True
                if episode_check_due:
                    next_episode_check = initial_counts[0] + (
                        (episodes - initial_counts[0]) // monitor_interval + 1) * monitor_interval
                spent = perf_counter() - before
                begin += spent
                last += spent
            if target_met or stopped_by_monitor:
                break
    _save(learner, args, decision, totals, "checkpoint.pt")
    if (args.target_episodes or args.target_updates) and not (target_met or stopped_by_monitor):
        raise RuntimeError("Decision limit reached before both training targets were met")


def train(args, *, monitor=None):
    if args.initialize_critic and not args.initialize:
        raise ValueError("Critic initialization needs an input checkpoint via --initialize")
    is_mixture = args.family in ("full_mixture", "complex_mixture", "universal_mixture", "real_airspace_mixture")
    if args.timed_departures and not is_mixture:
        raise ValueError("Timed departures require the full or complex mixture")
    if args.correlated_yaw and not is_mixture:
        raise ValueError("Correlated yaw requires the full or complex mixture")
    if args.training_yaw_degrees is not None and (
            args.plan == "b" or not is_mixture or not 0 < args.training_yaw_degrees <= 20):
        raise ValueError("Fixed training yaw requires the native full/complex mixture and a magnitude in (0, 20]")
    if args.stratified_replay and not is_mixture:
        raise ValueError("Replay stratification requires full/complex-mixture scenario labels")
    if args.terminal_replay and not args.stratified_replay:
        raise ValueError("Terminal replay requires family-stratified replay")
    if args.topology_replay and not args.stratified_replay:
        raise ValueError("Topology replay requires family-stratified replay")
    if args.head_on_anchor and (not is_mixture or not args.anchor or not args.anchor_weight):
        raise ValueError("Head-on anchoring requires a weighted anchor in the full/complex mixture")
    if args.anchor_families and (args.head_on_anchor or not is_mixture
                                or not args.anchor or not args.anchor_weight):
        raise ValueError("Family-specific anchoring requires one weighted anchor in the full/complex mixture")
    if args.mirror_replay and (args.batch < 2 or args.batch % 2):
        raise ValueError("Mirrored replay needs an even batch with at least two airspaces")
    if args.safe_navigation_weight and not args.navigation_weight:
        raise ValueError("Safe-turn supervision requires a positive navigation weight")
    if not isfinite(args.rollout_router_temperature) or args.rollout_router_temperature <= 0:
        raise ValueError("Rollout router sampling temperature must be positive and finite")
    if args.crossing_exploration_steps < 1 or (args.crossing_exploration_steps > 1
            and (args.plan != "b" or not is_mixture)):
        raise ValueError("Persistent crossing exploration requires Plan B full/complex-mixture traffic")
    if not isfinite(args.cross_track_weight) or args.cross_track_weight < 0:
        raise ValueError("Cross-track weight must be nonnegative and finite")
    if args.cross_track_weight and not is_mixture:
        raise ValueError("Cross-track reward requires the full/complex mixture")
    if args.batched_layer_search and not args.admm_k:
        raise ValueError("Batched layer search requires ADMM projection")
    if args.joint_layer_search and not args.batched_layer_search:
        raise ValueError("Three-aircraft layer search requires batched layer search")
    margin = getattr(args, "batched_layer_margin", 0.0)
    if not isfinite(margin) or margin < 0:
        raise ValueError("Vertical clearance margin must be finite and nonnegative")
    if (margin or getattr(args, "early_layer_search", False) or getattr(args, "exact_layer_forecast", False)
            or getattr(args, "preserve_imminent_clearance", False)) and not args.batched_layer_search:
        raise ValueError("Layer forecast refinements require batched layer search")
    if not isfinite(args.joint_layer_reserve) or args.joint_layer_reserve < 0 or (
            args.joint_layer_reserve and not args.joint_layer_search):
        raise ValueError("The reserve must be nonnegative and requires three-aircraft layer search")
    if not isfinite(args.coordination_weight) or args.coordination_weight < 0 or (
            args.coordination_weight and (args.admm_k < 1 or args.dense_extra_rounds < 0)):
        raise ValueError("Coordination training needs a finite nonnegative weight and ADMM projection")
    period = getattr(args, "admm_communication_period", None)
    if period is not None:
        if not isfinite(period) or period < args.control_dt or abs(period / args.control_dt - round(period / args.control_dt)) > 1e-6:
            raise ValueError("ADMM communication period must be a positive multiple of control_dt")
        if not args.admm_k:
            raise ValueError("ADMM communication period requires ADMM projection")
    if not 0 <= args.unprotected_rollout_fraction <= 1:
        raise ValueError("Unprotected rollout fraction must be between zero and one")
    step_unprotected = getattr(args, "unprotected_step_fraction", 0.0)
    if not isfinite(step_unprotected) or not 0 <= step_unprotected <= 1:
        raise ValueError("Unprotected step fraction must be between zero and one")
    if args.unprotected_rollout_fraction and step_unprotected:
        raise ValueError("Choose either episode-level or per-step unprotected sampling")
    if (args.unprotected_rollout_fraction or step_unprotected) and (not args.admm_k or not args.executed_action_critic):
        raise ValueError("Mixed projection sampling requires ADMM and execution-aligned critic actions")
    if getattr(args, "distill_unprotected_projection", False) and not (
            (args.unprotected_rollout_fraction or step_unprotected) and args.projection_weight > 0):
        raise ValueError("Distilling unprotected projection needs raw exploration and a positive projection weight")
    if getattr(args, "distill_gap_mpc", False) and not (
            args.admm_k and period is not None and period > args.control_dt
            and args.admm_gap_policy == "mpc" and args.projection_weight > 0):
        raise ValueError("Gap-tick MPC distillation requires periodic ADMM, MPC gap policy, and positive projection weight")
    if getattr(args, "distill_act_only", False) and getattr(args, "hold_act_balanced_projection", False):
        raise ValueError("--distill-act-only cannot be combined with --hold-act-balanced-projection")
    proj_hold_frac = getattr(args, "projection_hold_fraction", None)
    if proj_hold_frac is not None:
        if not isfinite(proj_hold_frac) or not 0.0 <= proj_hold_frac <= 1.0:
            raise ValueError("--projection-hold-fraction must be in [0, 1]")
        if getattr(args, "distill_act_only", False) or getattr(args, "hold_act_balanced_projection", False):
            raise ValueError("--projection-hold-fraction replaces --distill-act-only and --hold-act-balanced-projection")
    if getattr(args, "window_terminal_events", False) and not (args.multi_step_return and args.return_window >= 2):
        raise ValueError("Window terminal event aggregation requires multi-step returns")
    intervention_penalty = getattr(args, "intervention_penalty", 0.05)
    if not isfinite(intervention_penalty) or intervention_penalty < 0:
        raise ValueError("Intervention penalty must be finite and nonnegative")
    critic_huber_beta = getattr(args, "critic_huber_beta", 1.0)
    if not isfinite(critic_huber_beta) or critic_huber_beta <= 0:
        raise ValueError("Critic Huber beta must be positive and finite")
    critic_short_scale_weight = float(getattr(args, "critic_short_scale_weight", 0.0))
    if not isfinite(critic_short_scale_weight) or critic_short_scale_weight < 0:
        raise ValueError("--critic-short-scale-weight must be finite and nonnegative")
    actor_q_weight = getattr(args, "actor_q_weight", 1.0)
    if not isfinite(actor_q_weight) or actor_q_weight < 0:
        raise ValueError("Actor Q weight must be finite and nonnegative")
    safe_min_ct = getattr(args, "safe_navigation_min_cross_track", 0.0)
    if not isfinite(safe_min_ct) or safe_min_ct < 0:
        raise ValueError("Safe navigation min cross-track must be finite and nonnegative")
    lnav_hdg_pen = getattr(args, "lnav_heading_penalty", 0.0)
    if not isfinite(lnav_hdg_pen) or lnav_hdg_pen < 0:
        raise ValueError("LNAV heading penalty must be finite and nonnegative")
    lnav_max_overlap = getattr(args, "lnav_heading_max_overlap_degree", 0)
    if lnav_max_overlap < 0 or (lnav_max_overlap > 0 and lnav_hdg_pen <= 0):
        raise ValueError("LNAV heading overlap degree threshold must be nonnegative and requires --lnav-heading-penalty")
    sat_proj_scale = getattr(args, "saturated_projection_scale", 1.0)
    if not isfinite(sat_proj_scale) or not 0.0 <= sat_proj_scale <= 1.0:
        raise ValueError("Saturated projection scale must be in [0, 1]")
    if sat_proj_scale < 1.0 and lnav_max_overlap <= 0:
        raise ValueError("Saturated projection scale requires positive --lnav-heading-max-overlap-degree")
    sat_mode_floor = getattr(args, "saturated_mode_floor_weight", 0.0)
    if not isfinite(sat_mode_floor) or sat_mode_floor < 0.0:
        raise ValueError("Saturated mode floor weight must be finite and nonnegative")
    if sat_mode_floor > 0.0 and lnav_max_overlap <= 0:
        raise ValueError("Saturated mode floor weight requires positive --lnav-heading-max-overlap-degree")
    balance_prot_term = getattr(args, "balance_protection_terminal_replay", False)
    if balance_prot_term and (not args.terminal_replay or not args.unprotected_rollout_fraction):
        raise ValueError("Protection-balanced terminal replay requires --terminal-replay and --unprotected-rollout-fraction")
    proj_final = getattr(args, "projection_weight_final", None)
    proj_decay = getattr(args, "projection_decay_updates", 0)
    if proj_decay < 0 or (proj_final is not None and (not isfinite(proj_final) or proj_final < 0)):
        raise ValueError("Projection weight schedule requires finite nonnegative final weight and decay updates")
    if (proj_final is not None) != (proj_decay > 0):
        raise ValueError("Set both --projection-weight-final and positive --projection-decay-updates together")
    actor_q_final = getattr(args, "actor_q_weight_final", None)
    actor_q_ramp = getattr(args, "actor_q_ramp_updates", 0)
    if actor_q_ramp < 0 or (actor_q_final is not None and (not isfinite(actor_q_final) or actor_q_final < 0)):
        raise ValueError("Actor Q weight schedule requires finite nonnegative final weight and ramp updates")
    if (actor_q_final is not None) != (actor_q_ramp > 0):
        raise ValueError("Set both --actor-q-weight-final and positive --actor-q-ramp-updates together")
    crossing_frac = getattr(args, "crossing_replay_fraction", 0.4)
    if not isfinite(crossing_frac) or not 0.1 <= crossing_frac <= 0.8:
        raise ValueError("Crossing replay fraction must be in [0.1, 0.8]")
    if crossing_frac != 0.4 and not args.stratified_replay:
        raise ValueError("Custom crossing replay fraction requires --stratified-replay")
    topology_frac = getattr(args, "topology_replay_fraction", 0.25)
    if not isfinite(topology_frac) or not 0.0 < topology_frac <= 0.75:
        raise ValueError("Topology replay fraction must be in (0, 0.75]")
    if topology_frac != 0.25 and not args.topology_replay:
        raise ValueError("Custom topology replay fraction requires --topology-replay")
    actor_col_frac = getattr(args, "actor_collision_replay_fraction", 0.0)
    if not isfinite(actor_col_frac) or not 0.0 <= actor_col_frac <= 0.5:
        raise ValueError("Actor collision replay fraction must be in [0, 0.5]")
    if actor_col_frac > 0.0 and not args.terminal_replay:
        raise ValueError("Actor collision replay requires --terminal-replay")
    actor_lr = getattr(args, "actor_learning_rate", None)
    if actor_lr is not None and (not isfinite(actor_lr) or actor_lr <= 0):
        raise ValueError("Actor learning rate must be positive and finite")
    if getattr(args, "critic_warmup_updates", 0) < 0:
        raise ValueError("Critic warmup updates must be nonnegative")
    raw_q_weight = getattr(args, "raw_q_weight", 0.0)
    if not isfinite(raw_q_weight) or not 0 <= raw_q_weight <= 1:
        raise ValueError("Raw Q weight must be between zero and one")
    condition_raw_critic = getattr(args, "condition_raw_critic", False)
    if condition_raw_critic and not (0 < args.unprotected_rollout_fraction < 1
                                    and 0 <= raw_q_weight < 1
                                    and args.projected_target_action and args.projected_actor_ste):
        raise ValueError("Continuation-conditioned Q requires mixed episode rollouts, projected targets and STE, "
                         "and a raw Q weight in [0, 1)")
    if getattr(args, "anchor_decay_updates", 2000) < 0:
        raise ValueError("Anchor decay updates must be nonnegative")
    if (args.projected_target_action or args.projected_actor_ste) and (not args.admm_k or not args.executed_action_critic):
        raise ValueError("Projected critic evaluations require ADMM and execution-aligned critic actions")
    if not isfinite(args.collision_critic_weight) or args.collision_critic_weight < 0 or args.collision_critic_warmup < 0:
        raise ValueError("Collision critic weight must be finite and nonnegative, and warmup nonnegative")
    if args.collision_label_horizon < 0 or (args.collision_label_horizon and not args.collision_critic_weight):
        raise ValueError("Delayed collision labels require a positive critic weight and horizon")
    if args.collision_critic_target == "observed" and not args.collision_label_horizon:
        raise ValueError("Observed collision targets require a label horizon")
    if args.return_window < 1 or (args.multi_step_return and args.return_window < 2):
        raise ValueError("Multi-step returns require a replay window of at least two decisions")
    if (not isfinite(args.teacher_weight) or args.teacher_weight < 0
            or bool(args.teacher_data) != (args.teacher_weight > 0)):
        raise ValueError("Teacher data and a positive teacher weight must be supplied together")
    if args.overlap_native and args.plan == "b":
        raise ValueError("Native rollout overlap requires CPU subprocesses")
    if args.native_contact_tolerance and args.plan != "b":
        raise ValueError("Native contact tolerance is an option for the tensor simulator")
    if args.event_checks_per_decision < 1 or (args.event_checks_per_decision != 1 and args.plan != "b"):
        raise ValueError("Additional event checks require the tensor simulator")
    if getattr(args, "equivariant_distill_teacher", False) and not (args.admm_k and args.projection_weight > 0):
        raise ValueError("Equivariant distillation teacher requires ADMM projection and positive projection weight")
    if getattr(args, "zero_proposal_distill_teacher", False) and not getattr(args, "equivariant_distill_teacher", False):
        raise ValueError("Zero-proposal distillation teacher requires --equivariant-distill-teacher")
    actor_dense_risk = args.dense_risk or getattr(args, "actor_dense_risk", False)
    actor_overlap_risk = args.overlap_risk or getattr(args, "actor_overlap_risk", False)
    if args.expected_mode_risk and args.raw_risk_weight <= 0:
        raise ValueError("Expected mode risk requires positive raw risk weight")
    if args.resume and args.initialize:
        raise ValueError("Choose either a fresh initialization or a training checkpoint resume")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.device == "ppu" and importlib.util.find_spec("torch_ppu") is not None:
        __import__("torch_ppu")
    device = torch.device("cuda:0" if args.device in ("ppu", "cuda") else "cpu")
    if args.device == "ppu" and (torch.cuda.device_count() != 1 or "PPU" not in torch.cuda.get_device_name(0)):
        raise RuntimeError("Train on exactly one PPU")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is available")
    torch.set_num_threads(1)
    path = args.resume or args.initialize
    source = torch.load(path, map_location=device, weights_only=True) if path else None
    equivariant = getattr(args, "equivariant_actor", None)
    previous_equivariance = bool(source and source.get("equivariant_actor", False))
    args.equivariant_actor = previous_equivariance if equivariant is None else equivariant
    previous = ObservationProfile(**source.get("observation_profile", {})) if source else ObservationProfile()
    req_horizon = getattr(args, "lookahead_horizon", None)
    profile = ObservationProfile(previous.detection_metres if args.detection_km is None else 1000 * args.detection_km,
                                 previous.geodesic_navigation if args.geodesic_navigation is None
                                 else args.geodesic_navigation,
                                 previous.cross_track_observation if args.cross_track_observation is None
                                 else args.cross_track_observation,
                                 previous.far_conflict_observation if args.far_conflict_observation is None
                                 else args.far_conflict_observation,
                                 previous.selected_altitude_observation if args.selected_altitude_observation is None
                                 else args.selected_altitude_observation,
                                 previous.horizon_seconds if req_horizon is None else float(req_horizon))
    if args.cross_track_weight and not profile.cross_track_observation:
        raise ValueError("Cross-track reward requires the cross-track observation")
    args.detection_km = profile.detection_metres / 1000
    args.lookahead_horizon = profile.horizon_seconds
    args.geodesic_navigation = profile.geodesic_navigation
    args.cross_track_observation = profile.cross_track_observation
    args.far_conflict_observation = profile.far_conflict_observation
    args.selected_altitude_observation = profile.selected_altitude_observation
    resume = source if args.resume else None
    if resume:
        if ("raw_critic" in resume) != condition_raw_critic:
            raise ValueError("Resume must use the checkpoint's --condition-raw-critic setting")
        expected = ("decisions", "episodes", "updates", "target_actor", "target_critic",
                    "actor_optimizer", "critic_optimizer")
        if any(key not in resume for key in expected):
            raise ValueError("Resume requires a saved optimizer and target-network checkpoint")
        # Start fresh traffic and replay after the durable checkpoint.
        args.seed += int(resume["decisions"])
    torch.manual_seed(args.seed)
    if source is not None and source["width"] != args.width:
        raise ValueError("Checkpoint and learner widths differ")
    anchor = torch.load(args.anchor, map_location=device, weights_only=True) if args.anchor else None
    if anchor is not None and anchor["width"] != args.width:
        raise ValueError("Anchor checkpoint and learner widths differ")
    prev_arch = dict(source.get("actor_architecture", {})) if source else {}
    v5_all = bool(getattr(args, "v5_architecture", False))
    v4_all = bool(getattr(args, "v4_architecture", False)) or v5_all
    v3_all = bool(getattr(args, "v3_architecture", False)) or v4_all

    def _arch_flag(name, default_on_v4=False, default_on_v5=False):
        value = getattr(args, name, None)
        if value is not None:
            return bool(value)
        if default_on_v5:
            return True if v5_all else bool(prev_arch.get(name, False))
        if default_on_v4 and v4_all:
            return True
        if not default_on_v4 and v3_all:
            return True
        return bool(prev_arch.get(name, False))

    actor_architecture = {}
    for flag in ("decoupled_altitude", "vertical_context", "global_context", "policy_refinement"):
        if _arch_flag(flag, default_on_v4=False):
            actor_architecture[flag] = True
    for flag in ("horizontal_context", "spatial_global_context", "mode_conditioned_heads"):
        if _arch_flag(flag, default_on_v4=True):
            actor_architecture[flag] = True
    if _arch_flag("maneuver_clearance", default_on_v5=True):
        actor_architecture["maneuver_clearance"] = True
    if actor_architecture.get("spatial_global_context") and not actor_architecture.get("global_context"):
        actor_architecture["global_context"] = True
    req_layers = getattr(args, "encoder_layers", None)
    if req_layers is not None:
        if req_layers < 1 or req_layers > 6:
            raise ValueError("Encoder layers must be between 1 and 6")
        if req_layers != 3:
            actor_architecture["encoder_layers"] = int(req_layers)
    elif v4_all:
        actor_architecture["encoder_layers"] = max(4, int(prev_arch.get("encoder_layers", 3)))
    elif "encoder_layers" in prev_arch and int(prev_arch["encoder_layers"]) != 3:
        actor_architecture["encoder_layers"] = int(prev_arch["encoder_layers"])
    if actor_architecture.get("vertical_context") and not profile.selected_altitude_observation:
        actor_architecture["use_selected_altitude"] = False
    anchor_architecture = dict(anchor.get("actor_architecture", {})) if anchor else {}
    anchor_equivariant = bool(anchor.get("equivariant_actor", False)) if anchor else False
    learner = TD3(device=device, width=args.width, actor_state=source["actor"] if source else None,
                  equivariant_actor=args.equivariant_actor,
                  actor_architecture=actor_architecture,
                  anchor_architecture=anchor_architecture,
                  anchor_equivariant=anchor_equivariant,
                  critic_short_scale_weight=critic_short_scale_weight,
                  maneuver_lr_scale=getattr(args, "maneuver_lr_scale", 1.0),
                  raw_collision_critic=getattr(args, "raw_collision_critic", False),
                  corridor_barrier_weight=getattr(args, "corridor_barrier_weight", 0.0),
                  safe_hold_weight=getattr(args, "safe_hold_weight", 0.0),
                  upstream_congestion_weight=getattr(args, "upstream_congestion_weight", 0.0),
                  upstream_hub_threshold=getattr(args, "upstream_hub_threshold", 2.2),
                  upstream_speed_alt_only=getattr(args, "upstream_speed_alt_only", False),
                  cruise_efficiency_weight=getattr(args, "cruise_efficiency_weight", 0.0),
                  cruise_target_speed=getattr(args, "cruise_target_speed", 0.925),
                  learning_rate=args.learning_rate, actor_learning_rate=getattr(args, "actor_learning_rate", None),
                  critic_warmup_updates=getattr(args, "critic_warmup_updates", 0),
                  raw_risk_weight=args.raw_risk_weight, raw_q_weight=getattr(args, "raw_q_weight", 0.0),
                  dense_risk=args.dense_risk, overlap_risk=args.overlap_risk,
                  actor_dense_risk=actor_dense_risk, actor_overlap_risk=actor_overlap_risk,
                  actor_risk_vertical_margin=getattr(args, "actor_risk_vertical_margin", 0.0),
                  actor_risk_horizontal_margin=getattr(args, "actor_risk_horizontal_margin", 0.0),
                  actor_risk_topk=getattr(args, "actor_risk_topk", 3),
                  actor_risk_heading_scale=getattr(args, "actor_risk_heading_scale", 1.0),
                  balanced_projection_loss=getattr(args, "balanced_projection_loss", False),
                  hold_act_balanced_projection=getattr(args, "hold_act_balanced_projection", False),
                  projection_hold_fraction=proj_hold_frac,
                  navigation_weight=args.navigation_weight, projection_weight=args.projection_weight,
                  projection_weight_final=proj_final, projection_decay_updates=proj_decay,
                  anchor_state=anchor["actor"] if anchor else None, anchor_weight=args.anchor_weight,
                  condition_raw_critic=condition_raw_critic,
                  critic_huber_beta=critic_huber_beta,
                  actor_q_weight=actor_q_weight,
                  actor_q_weight_final=actor_q_final, actor_q_ramp_updates=actor_q_ramp,
                  safe_navigation_min_cross_track=safe_min_ct,
                  lnav_heading_penalty=lnav_hdg_pen,
                  lnav_heading_max_overlap_degree=lnav_max_overlap,
                  saturated_projection_scale=sat_proj_scale,
                  saturated_mode_floor_weight=sat_mode_floor,
                  head_on_anchor=args.head_on_anchor, safe_navigation_weight=args.safe_navigation_weight,
                  anchor_categories=tuple(MIXTURE_NAMES.index(name) for name in args.anchor_families),
                  anchor_all_active=getattr(args, "anchor_all_active", False),
                  anchor_decay_updates=getattr(args, "anchor_decay_updates", 2000),
                  teacher_data=load_teacher_data(args.teacher_data, device, profile), teacher_weight=args.teacher_weight,
                  rollout_router_temperature=args.rollout_router_temperature,
                  collision_critic_weight=args.collision_critic_weight, collision_critic_warmup=args.collision_critic_warmup,
                  expected_mode_risk_loss=args.expected_mode_risk, collision_critic_target=args.collision_critic_target,
                  return_steps=args.return_window if args.multi_step_return else 1,
                  coordination_weight=args.coordination_weight,
                  coordination_rounds=(args.admm_k, args.dense_extra_rounds),
                  coordination_margin=getattr(args, "batched_layer_margin", 0.0),
                  coordination_dual_reg=getattr(args, "coordination_dual_reg", 0.0))
    learner.actor.observation_profile = profile
    if getattr(args, "reset_coordination_heads", False) and not resume:
        with torch.no_grad():
            for net in (learner.actor, learner.target_actor):
                for head in (net.consensus, net.altitude_consensus):
                    torch.nn.init.zeros_(head.weight)
                    torch.nn.init.zeros_(head.bias)
                    torch.nn.init.constant_(head.bias[2:3], 7.9)
                torch.nn.init.zeros_(net.willingness.weight)
                torch.nn.init.zeros_(net.willingness.bias)
    if learner.anchor is not None:
        learner.anchor.equivariant_actor = bool(anchor.get("equivariant_actor", False))
    if args.initialize_critic:
        learner.critic.load_state_dict(source["critic"])
        learner.target_critic.load_state_dict(source["critic"])
        if condition_raw_critic:
            learner.initialize_raw_value_heads(source.get("raw_critic"))
    if resume:
        learner.critic.load_state_dict(resume["critic"])
        learner.target_actor.load_state_dict(resume["target_actor"])
        learner.target_critic.load_state_dict(resume["target_critic"])
        if condition_raw_critic:
            learner.initialize_raw_value_heads(resume["raw_critic"], resume=True)
        learner.actor_optimizer.load_state_dict(resume["actor_optimizer"])
        learner.critic_optimizer.load_state_dict(resume["critic_optimizer"])
        learner.updates = int(resume["updates"])
        if args.collision_critic_weight and "collision_critic" in resume:
            learner.load_collision_state(resume["collision_critic"])
    if profile.far_conflict_observation:
        if source is not None and not previous.far_conflict_observation:
            _reset_far_conflict_weights(learner.actor, learner.actor_optimizer)
            _reset_far_conflict_weights(learner.target_actor)
            for critic in (learner.critic.first, learner.critic.second):
                _reset_far_conflict_weights(critic, learner.critic_optimizer)
            for critic in (learner.target_critic.first, learner.target_critic.second):
                _reset_far_conflict_weights(critic)
        if learner.anchor is not None and not ObservationProfile(**anchor.get("observation_profile", {})).far_conflict_observation:
            _reset_far_conflict_weights(learner.anchor)
    if profile.cross_track_observation:
        if source is not None and not previous.cross_track_observation:
            _initialize_cross_track_weights(learner.actor, learner.actor_optimizer)
            _initialize_cross_track_weights(learner.target_actor)
            for critic in (learner.critic.first, learner.critic.second):
                _initialize_cross_track_weights(critic, learner.critic_optimizer)
            for critic in (learner.target_critic.first, learner.target_critic.second):
                _initialize_cross_track_weights(critic)
        if learner.anchor is not None and not ObservationProfile(
                **anchor.get("observation_profile", {})).cross_track_observation:
            _initialize_cross_track_weights(learner.anchor)
    if profile.selected_altitude_observation:
        if source is not None and not previous.selected_altitude_observation:
            from_plan_b = _training_plan(source, path) == "b"
            _initialize_selected_altitude_weights(learner.actor, learner.actor_optimizer, from_plan_b=from_plan_b)
            _initialize_selected_altitude_weights(learner.target_actor, from_plan_b=from_plan_b)
            for critic in (learner.critic.first, learner.critic.second):
                _initialize_selected_altitude_weights(critic, learner.critic_optimizer, from_plan_b=from_plan_b)
            for critic in (learner.target_critic.first, learner.target_critic.second):
                _initialize_selected_altitude_weights(critic, from_plan_b=from_plan_b)
        if learner.anchor is not None and not ObservationProfile(
                **anchor.get("observation_profile", {})).selected_altitude_observation:
            _initialize_selected_altitude_weights(learner.anchor, from_plan_b=_training_plan(anchor, args.anchor) == "b")
    if args.freeze_actor_encoder:
        learner.actor.encoder.requires_grad_(False)
    if getattr(args, "freeze_actor_router", False):
        learner.actor.router.requires_grad_(False)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    env = _environment(args, device)
    try:
        _run(args, device, learner, env, monitor, resume)
    finally:
        if hasattr(env, "close"):
            env.close()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", choices=("a", "b", "native"), required=True)
    parser.add_argument("--device", choices=("cpu", "ppu", "cuda"), default="ppu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initialize", type=Path)
    parser.add_argument("--initialize-critic", action="store_true",
                        help="Load the input checkpoint's critics while starting fresh optimizer states and counters")
    parser.add_argument("--freeze-actor-encoder", action="store_true",
                        help="Update the actor's action heads while keeping its shared encoder fixed")
    parser.add_argument("--freeze-actor-router", action="store_true",
                        help="Keep the actor's action routing head fixed during training")
    parser.add_argument("--equivariant-actor", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--v3-architecture", action="store_true",
                        help="Enable all 4 v3 actor upgrades: decoupled altitude, 5-layer vertical context, global context attention, and policy refinement")
    parser.add_argument("--v4-architecture", action="store_true",
                        help="Enable all v3 + v4 actor upgrades: horizontal/speed context, continuous spatial global attention, mode-conditioned residual heads, and 4-layer encoder")
    parser.add_argument("--v5-architecture", action="store_true",
                        help="Enable all v4 + v5 actor upgrades: mirror-equivariant multi-angle horizontal/speed maneuver CPA clearance context")
    parser.add_argument("--maneuver-clearance", action=argparse.BooleanOptionalAction, default=None,
                        help="Extract scale-invariant 7-angle heading & speed CPA clearance context (horizontal dual of vertical_context)")
    parser.add_argument("--decoupled-altitude", action=argparse.BooleanOptionalAction, default=None,
                        help="Decode altitude via committed direction * magnitude instead of sign-cancelling 3-bin expectation")
    parser.add_argument("--vertical-context", action=argparse.BooleanOptionalAction, default=None,
                        help="Extract 5-layer vertical occupancy, smooth tie-break ranks, and autopilot commitment features inside the actor")
    parser.add_argument("--global-context", action=argparse.BooleanOptionalAction, default=None,
                        help="Add zero-initialized active-aircraft global self-attention inside each actor GraphLayer")
    parser.add_argument("--policy-refinement", action=argparse.BooleanOptionalAction, default=None,
                        help="Add a zero-initialized nonlinear MLP residual before the actor policy heads")
    parser.add_argument("--horizontal-context", action=argparse.BooleanOptionalAction, default=None,
                        help="Extract parity-structured lateral clearance, longitudinal overtake, RSTD speed feasibility, and corridor context")
    parser.add_argument("--spatial-global-context", action=argparse.BooleanOptionalAction, default=None,
                        help="Add continuous distance/CPA spatial attention bias to global self-attention over observed graph edges")
    parser.add_argument("--mode-conditioned-heads", action=argparse.BooleanOptionalAction, default=None,
                        help="Add zero-initialized decoupled nonlinear residual branches for router, speed, altitude, and heading")
    parser.add_argument("--encoder-layers", type=int, default=None,
                        help="Number of GraphFormer encoder layers for the actor (default 3; v4 sets 4 with zero-init extra layers)")
    parser.add_argument("--resume", type=Path, help="Resume counters and optimizer with fresh simulator and replay")
    parser.add_argument("--anchor", type=Path)
    parser.add_argument("--anchor-weight", type=float, default=0.0)
    parser.add_argument("--anchor-decay-updates", type=int, default=2000,
                        help="Linearly decay anchor weight over this many updates (0 keeps it constant)")
    parser.add_argument("--anchor-all-active", action="store_true",
                        help="Apply reference anchor to all active aircraft including off-route yaw traffic")
    parser.add_argument("--head-on-anchor", action="store_true", help="Preserve the reference on head-on traffic")
    parser.add_argument("--anchor-families", choices=MIXTURE_NAMES, nargs="+", default=[],
                        help="Apply the reference loss only to the specified training traffic families")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--envs", type=int, default=16, help="For Plan A this is the number of airspaces per worker")
    parser.add_argument("--aircraft", type=int, default=12)
    parser.add_argument("--sim-dt", type=float, default=0.05)
    parser.add_argument("--detection-km", type=float)
    parser.add_argument("--lookahead-horizon", type=float, default=None,
                        help="Conflict-graph lookahead horizon in seconds (default 120.0; increase e.g. to 180.0 with long-range sensing)")
    parser.add_argument("--multi-scale-sensing-fraction", type=float, default=0.0,
                        help="Fraction of Plan B rollouts observed at standard 20km/120s short-range SCALE for multi-range actor/critic invariance (default 0.0)")
    parser.add_argument("--fleet-profile", choices=tuple(FLEET_PROFILES), default="b737",
                        help="Aircraft model or heterogeneous fleet mix (b737, a320, b738, b772, e190, dh8d, mixed_commercial, mixed_full)")
    parser.add_argument("--geodesic-navigation", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--cross-track-observation", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--far-conflict-observation", action=argparse.BooleanOptionalAction, default=None,
                        help="Expose the earliest distant conflict candidate as local actor features")
    parser.add_argument("--selected-altitude-observation", action=argparse.BooleanOptionalAction, default=None,
                        help="Expose the selected altitude and align nominal altitude across the two simulators")
    parser.add_argument("--cross-track-weight", type=float, default=0.0,
                        help="Penalize lateral route deviation of conflict-free yaw aircraft beyond 3 km")
    parser.add_argument("--corridor-barrier-weight", type=float, default=0.0,
                        help="Smooth mirror-even actor lookahead barrier preventing heading turns toward the 20 km corridor wall")
    parser.add_argument("--safe-hold-weight", type=float, default=0.0,
                        help="Mirror-even mode-0 HOLD regularizer strictly for conflict-free on-route inner-corridor aircraft")
    parser.add_argument("--upstream-congestion-weight", type=float, default=0.0,
                        help="Differentiable long-horizon (90-180 s) upstream decongestion & multi-aircraft hub-crowding actor loss")
    parser.add_argument("--upstream-hub-threshold", type=float, default=2.2,
                        help="Neighbor count threshold above which multi-aircraft hub crowding is penalized in upstream decongestion loss")
    parser.add_argument("--upstream-speed-alt-only", action="store_true",
                        help="Axis-decoupled v8.0 upstream decongestion: zero heading gradients while retaining full speed & altitude gradients")
    parser.add_argument("--cruise-efficiency-weight", type=float, default=0.0,
                        help="Mirror-even free-flow cruise acceleration regularizer (accelerates to --cruise-target-speed when conflict-free, then locks HOLD)")
    parser.add_argument("--cruise-target-speed", type=float, default=0.925,
                        help="Target normalized TAS (speed / 220 m/s) for conflict-free cruise efficiency (0.925 ~= 287 kts CAS at FL200)")
    parser.add_argument("--efficiency-reward-weight", type=float, default=0.0,
                        help="Throughput-oriented reward shaping bonus for aligned high-speed progress and shorter flight time")
    parser.add_argument("--heterogeneous-safety", action="store_true",
                        help="Thread per-aircraft kinematics into rollout safety projection and gap-MPC")
    parser.add_argument("--align-safety-horizon", action="store_true",
                        help="Align rollout safety projection and gap-MPC horizon with --lookahead-horizon")
    parser.add_argument("--s8-shield", action="store_true",
                        help="Use S8 geodesic-buffered 4-stack-optimal safety projection & gap-MPC teacher during training rollouts")
    parser.add_argument("--control-dt", type=float, default=6.0)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--decisions", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--target-episodes", type=int, default=0)
    parser.add_argument("--target-updates", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=0, help="Save checkpoints by learner update count")
    parser.add_argument("--update-schedule-from-resume", action="store_true",
                        help="Start checkpoint intervals and cosine decay at the incoming update count")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--actor-learning-rate", type=float, default=None,
                        help="Optional separate learning rate for the actor optimizer")
    parser.add_argument("--maneuver-lr-scale", type=float, default=1.0,
                        help="Relative learning-rate multiplier for newly initialized v5 maneuver_clearance parameters (e.g. 10.0)")
    parser.add_argument("--critic-warmup-updates", type=int, default=0,
                        help="Update only the critics for this many learner steps before starting actor updates")
    parser.add_argument("--rollout-router-temperature", type=float, default=1.0,
                        help="Scale policy mode probabilities during exploration")
    parser.add_argument("--crossing-exploration-steps", type=int, default=1,
                        help="Reuse the router and control exploration draws in crossing traffic for this many decisions")
    parser.add_argument("--cosine-updates", type=int, default=0)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--inference-batch", type=int, default=32)
    parser.add_argument("--replay", type=int, default=4096)
    parser.add_argument("--stratified-replay", action="store_true")
    parser.add_argument("--terminal-replay", action="store_true",
                        help="Reserve part of each family in critic batches for arrival and collision transitions")
    parser.add_argument("--balance-protection-terminal-replay", action="store_true",
                        help="Split collision terminal-replay quotas 50/50 between protected and unprotected rollouts")
    parser.add_argument("--actor-collision-replay-fraction", type=float, default=0.0,
                        help="Fraction of each family in actor batches sampled from collision/pre-collision window transitions (requires --terminal-replay)")
    parser.add_argument("--topology-replay", action="store_true",
                        help="Reserve one quarter of crossing and yaw samples for high-route-count topologies")
    parser.add_argument("--crossing-replay-fraction", type=float, default=0.4,
                        help="Fraction of stratified replay batches allocated to crossing traffic (default 0.4)")
    parser.add_argument("--topology-replay-fraction", type=float, default=0.25,
                        help="Fraction of crossing and yaw replay budgets reserved for high-route topologies (default 0.25)")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--admm-k", type=int, default=0)
    parser.add_argument("--admm-fallback", type=int, default=0)
    parser.add_argument("--admm-communication-period", type=float, default=None,
                        help="Run ADMM only on periodic ticks while applying the gap policy on intermediate ticks")
    parser.add_argument("--admm-gap-policy", choices=("hold", "mpc"), default="hold")
    parser.add_argument("--mpc-corridor-recovery", action="store_true",
                        help="Enable MPC boundary heading recovery during training gap ticks (off by default so actor learns turns)")
    parser.add_argument("--component-projection", action="store_true")
    parser.add_argument("--vertical-heading", action="store_true")
    parser.add_argument("--directional-heading", action="store_true")
    parser.add_argument("--dense-extra-rounds", type=int, default=0)
    parser.add_argument("--batched-layer-search", action="store_true",
                        help="Use device-resident paired altitude choices during rollouts")
    parser.add_argument("--joint-layer-search", action="store_true")
    parser.add_argument("--batched-layer-margin", type=float, default=0.0)
    parser.add_argument("--early-layer-search", action="store_true")
    parser.add_argument("--exact-layer-forecast", action="store_true")
    parser.add_argument("--preserve-imminent-clearance", action="store_true")
    parser.add_argument("--joint-layer-reserve", type=float, default=0.0)
    parser.add_argument("--executed-action-critic", action="store_true",
                        help="Match the critic's replay action to the command delivered by projection")
    parser.add_argument("--projected-target-action", action="store_true",
                        help="Use the successor state's projection for protected critic targets")
    parser.add_argument("--projected-actor-ste", action="store_true",
                        help="Evaluate actor Q after projection with a straight-through action gradient")
    parser.add_argument("--mirror-replay", action="store_true",
                        help="Pair each replay airspace with its left-right reflection")
    parser.add_argument("--unprotected-rollout-fraction", type=float, default=0.0,
                        help="Fraction of simulated episodes that execute only the learned policy's actions")
    parser.add_argument("--unprotected-step-fraction", type=float, default=0.0,
                        help="Per-decision probability of executing raw actions for one step without poisoning multi-step continuations")
    parser.add_argument("--distill-unprotected-projection", action="store_true",
                        help="Keep feasible scheduled projection targets for raw exploration without executing them")
    parser.add_argument("--distill-gap-mpc", action="store_true",
                        help="Distill feasible decentralized gap-tick MPC conflict resolutions into the actor")
    parser.add_argument("--per-aircraft-distill-feasible", action="store_true",
                        help="Distill individually conflict-free layer resolutions even if an unrelated pair fails")
    parser.add_argument("--equivariant-distill-teacher", action="store_true",
                        help="Compute observation-color-aligned permutation-equivariant teacher labels without altering executed safety projection")
    parser.add_argument("--zero-proposal-distill-teacher", action="store_true",
                        help="Compute the equivariant teacher from zero speed/altitude proposals and zero layer margin to eliminate proximal-echo micro-nudges")
    parser.add_argument("--distill-act-only", action="store_true",
                        help="Only record projection distillation labels where the teacher actively maneuvers (prevents HOLD poisoning of proactive long-range/speed actions)")
    parser.add_argument("--distill-heading-escape", action="store_true",
                        help="Distill mirror-symmetric S5.1/S5.2 horizontal heading escapes into the actor on vertically saturated conflicts without altering executed rollout safety")
    parser.add_argument("--balanced-projection-loss", action="store_true",
                        help="Macro-average projection classification and regression losses equally across present action modes")
    parser.add_argument("--hold-act-balanced-projection", action="store_true",
                        help="Weight HOLD vs non-HOLD (ACT) routing losses equally 50/50 without amplifying rare HDG outliers inside ACT")
    parser.add_argument("--projection-hold-fraction", type=float, default=None,
                        help="Explicit HOLD vs ACT routing loss balance in [0, 1] (0=act-only, 0.5=50/50 balanced, 0.15-0.25=equilibrium thermostat)")
    parser.add_argument("--intervention-penalty", type=float, default=0.05,
                        help="Reward penalty multiplier for speed/altitude safety overrides (heading capped at 0.05)")
    parser.add_argument("--critic-huber-beta", type=float, default=1.0,
                        help="Smooth-L1 transition beta for critic TD errors (large beta learns expected return, not median)")
    parser.add_argument("--critic-short-scale-weight", type=float, default=0.0,
                        help="Auxiliary critic-only TD loss weight re-observing physical states at standard 20km/120s SCALE (zero actor pollution)")
    parser.add_argument("--actor-q-weight", type=float, default=1.0,
                        help="Weight scaling the critic -Q term in the actor loss relative to distillation and navigation")
    parser.add_argument("--actor-q-weight-final", type=float, default=None,
                        help="Optional final actor Q weight for cosine ramp starting after critic warmup")
    parser.add_argument("--actor-q-ramp-updates", type=int, default=0,
                        help="Number of learner updates after critic warmup to cosine-ramp actor Q weight")
    parser.add_argument("--window-terminal-events", action="store_true",
                        help="Propagate in-episode collision and arrival events across multi-step return windows for terminal replay")
    parser.add_argument("--family", choices=ALL_FAMILIES, default="upstream")
    parser.add_argument("--airspace-half-km", type=float, default=150.0,
                        help="Airspace half-width in km for training environments (default 150.0)")
    parser.add_argument("--timed-departures", action="store_true")
    parser.add_argument("--correlated-yaw", action="store_true",
                        help="Align the sign of initial yaw for half of the yaw airspaces in the full mixture")
    parser.add_argument("--training-yaw-degrees", type=float)
    parser.add_argument("--physics64", action="store_true")
    parser.add_argument("--native-contact-tolerance", action="store_true",
                        help="Use the native vertical contact tolerance in the tensor simulator")
    parser.add_argument("--event-checks-per-decision", type=int, default=1,
                        help="Divide a tensor simulator decision into this many event detection intervals")
    parser.add_argument("--performance-calibration", type=Path)
    parser.add_argument("--shaped-reward", action="store_true")
    parser.add_argument("--lookahead-weight", type=float, default=0.0)
    parser.add_argument("--raw-risk-weight", type=float, default=0.0)
    parser.add_argument("--raw-q-weight", type=float, default=0.0,
                        help="Weight on direct unprojected Q(s, a_raw) blended with projected-STE Q in the actor loss")
    parser.add_argument("--condition-raw-critic", action="store_true",
                        help="Use separate Q value heads for protected and fully unprotected episode continuations")
    parser.add_argument("--expected-mode-risk", action="store_true",
                        help="Average the actor's pair risk over both aircraft's action mode probabilities")
    parser.add_argument("--collision-critic-weight", type=float, default=0.0,
                        help="Actor penalty for learned per-aircraft discounted collision risk")
    parser.add_argument("--collision-critic-warmup", type=int, default=600)
    parser.add_argument("--collision-label-horizon", type=int, default=0,
                        help="Delay replay until the next given number of decisions have been observed")
    parser.add_argument("--collision-critic-target", choices=("td", "observed"), default="td",
                        help="Learn collision risk by bootstrapping or from exact per-aircraft window outcomes")
    parser.add_argument("--raw-collision-critic", action="store_true",
                        help="Train collision_heads strictly on unprotected rollouts and penalize P_col(s, a_raw) directly in the actor without touching TwinCritic.value")
    parser.add_argument("--return-window", type=int, default=1,
                        help="Wait for this many decisions before value replay")
    parser.add_argument("--multi-step-return", action="store_true",
                        help="Use all observed rewards in the replay window for TD value targets")
    parser.add_argument("--dense-risk", action="store_true")
    parser.add_argument("--overlap-risk", action="store_true",
                        help="Also penalize loss of vertical separation during the horizontal conflict interval")
    parser.add_argument("--actor-dense-risk", action="store_true",
                        help="Use dense top-3 lookahead risk in the actor loss without altering critic environment rewards")
    parser.add_argument("--actor-overlap-risk", action="store_true",
                        help="Use full horizontal-overlap vertical risk in the actor loss without altering critic environment rewards")
    parser.add_argument("--actor-risk-vertical-margin", type=float, default=0.0,
                        help="Extra vertical separation buffer in metres for actor lookahead_risk (e.g. 12.0 shifts 50% band from 85.4 m to 97.4 m)")
    parser.add_argument("--actor-risk-horizontal-margin", type=float, default=0.0,
                        help="Extra horizontal separation buffer in metres for actor lookahead/expected_mode risk (e.g. 500.0 teaches 5.5 km margin)")
    parser.add_argument("--actor-risk-topk", type=int, default=3,
                        help="Maximum number of simultaneous neighbor risks summed in dense actor lookahead risk (default 3; raise to 8 for crossing6/8/30ac)")
    parser.add_argument("--actor-risk-heading-scale", type=float, default=1.0,
                        help="Sustained multi-step heading multiplier in expected_mode_risk (>1.0 blends 1-step and sustained turn clearance)")
    parser.add_argument("--overlap-native", action="store_true")
    parser.add_argument("--audit-frames", action="store_true", help="Audit native BlueSky outcomes each physics frame")
    parser.add_argument("--navigation-weight", type=float, default=0.0)
    parser.add_argument("--safe-navigation-weight", type=float, default=0.0,
                        help="Relative supervision weight for safe return turns inside the conflict graph")
    parser.add_argument("--safe-navigation-min-cross-track", type=float, default=0.0,
                        help="Only apply safe-navigation turns inside the conflict graph when |cross_track| >= this fraction of 20 km")
    parser.add_argument("--lnav-heading-penalty", type=float, default=0.0,
                        help="Relative penalty on HDG mode probability for on-route (LNAV=1) aircraft inside the conflict graph")
    parser.add_argument("--lnav-heading-max-overlap-degree", type=int, default=0,
                        help="If > 0, only apply --lnav-heading-penalty when horizontally converging neighbor count <= this value (releases HDG in vertically saturated 4-6 ac conflicts)")
    parser.add_argument("--saturated-projection-scale", type=float, default=1.0,
                        help="Scale factor in [0, 1] for non-HDG projection distillation on vertically saturated aircraft (overlap_degree > --lnav-heading-max-overlap-degree)")
    parser.add_argument("--saturated-mode-floor-weight", type=float, default=0.0,
                        help="Uniform-prior KL mode-floor weight on vertically saturated aircraft so dead HDG/SPD logits receive non-vanishing risk/Q gradients")
    parser.add_argument("--projection-weight", type=float, default=0.0)
    parser.add_argument("--projection-weight-final", type=float, default=None,
                        help="Optional final distillation weight for cosine decay starting after critic warmup")
    parser.add_argument("--projection-decay-updates", type=int, default=0,
                        help="Number of learner updates after critic warmup to cosine-decay projection weight")
    parser.add_argument("--coordination-weight", type=float, default=0.0,
                        help="Differentiate the continuous projection to train the ADMM warm start")
    parser.add_argument("--coordination-dual-reg", type=float, default=0.0,
                        help="L2 regularization on ADMM warm-start duals and rho deviation from 5.0 to prevent warm-start blowup")
    parser.add_argument("--reset-coordination-heads", action="store_true",
                        help="Re-initialize consensus, altitude_consensus, and willingness heads to clean cold-start defaults after loading --initialize")
    parser.add_argument("--teacher-data", type=Path, nargs="+", default=[])
    parser.add_argument("--teacher-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=82701)
    parser.add_argument("--log-every", type=int, default=20)
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
