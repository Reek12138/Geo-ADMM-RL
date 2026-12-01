from contextlib import contextmanager
from dataclasses import replace
from itertools import combinations
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core.admm_layer import _consensus_updates, altitude_admm, speed_admm
from core.conflict_graph import (
    _pair_clearance_torch, conflict_graph, connected_components, cylinder_interval, greedy_colors, native_vertical_radius,
)
from core.layer_search import improve_layer_choices, improve_three_aircraft_choices, layer_clearance
from core.native_vertical import altitude_paths
from core.rstd import speed_forbidden_interval
from envs.bluesky_graph import (
    CROSS_TRACK_NODE_FEATURE, FAR_CONFLICT_FEATURES, SCALE, SELECTED_ALTITUDE_EDGE_FEATURES,
    SELECTED_ALTITUDE_NODE_FEATURE, cross_track_km, traffic_graph, with_far_horizontal_observation,
)
from envs.bluesky_safety import (
    PhysicalState, _directional_heading, _joint_clearance_reserve, _protect_heading, coordination_loss, expected_mode_risk,
    lookahead_risk, protected_command, single_axis_commands,
)
from envs.bluesky_traffic import sample_routes
from envs.observations import observe
from eval.admm_communication import DelayedPairExchange, PairExchange
from eval.admm_gap_mpc import corridor_recovery_heading, plan_gap_maneuver
from eval.bluesky_collision_trace import _altitude_options, _classify, _component_plan
from eval.bluesky_layer_fallback import _partial_layer_choices
from eval.graph_statistics import GraphStatistics
from eval.bluesky_pair import FAMILIES, _checksum
from eval.stage_acceptance import (
    EXACT_NATIVE_PROTOCOL, MPC_COMMUNICATION, assess, exact_refinement_acceptance, paper_checkpoint_digest,
)
from models.graphformer import Actor, mirror_observations
from train import bluesky_td3, td3
from train.bluesky_td3 import (
    _cross_track_penalty, _initialize_cross_track_weights, _initialize_selected_altitude_weights,
    _reset_far_conflict_weights, _unprotected_worlds,
)
from train.bluesky_stage2 import _meets_development_floors, passes_native_development
from train.td3 import (
    CollisionHorizon, DeviceReplay, MultiStepReturns, Rollout, TD3, _collision_target, _navigation_loss, _teacher_loss,
    encode_action, encode_executed_action, load_teacher_data,
)


def test_existing_only_graph_recomputes_degree_without_removing_existing_edges():
    from envs.bluesky_graph import SCALE

    position = torch.tensor([[[0., 0., 0.], [9000., 0., 0.], [-9000., 0., 130.]]])
    direction = torch.tensor([[[1., 0.], [-1., 0.], [1., 0.]]])
    speed = torch.full((1, 3), 185.)
    active = torch.ones(1, 3, dtype=torch.bool)
    options = dict(scale=SCALE, reference_altitude=0.)
    baseline, _, full = observe(position, direction, speed, active, **options)
    nodes, edges, stripped = observe(position, direction, speed, active, include_potential=False, **options)
    assert full.existing.any() and full.potential.any()
    assert torch.equal(stripped.adjacency, full.existing)
    assert not stripped.potential.any() and not stripped.cross_layer.any()
    assert not edges[..., [12, 16]].any()
    assert (nodes[..., 21] < baseline[..., 21]).any()


def test_native_development_gate_uses_aggregate_gain_and_family_rate_floors():
    names = ("crossing3", "crossing4", "crossing6", "head_on", "yaw_plus15", "yaw_minus15")
    def panel(arrivals):
        return dict(zip(names, (dict(arrivals=total, aircraft=36) for total in arrivals), strict=True))
    incoming = panel((36, 34, 30, 36, 36, 32))
    candidate = panel((36, 34, 34, 36, 34, 34))
    assert passes_native_development(candidate, incoming)
    assert passes_native_development(panel((36, 33, 34, 36, 34, 33)), incoming)
    assert not passes_native_development(panel((36, 35, 36, 36, 31, 36)), incoming)
    assert not passes_native_development(panel((36, 35, 36, 34, 35, 36)), incoming)
    assert not passes_native_development(panel((36, 33, 32, 36, 34, 34)), incoming)


def test_gap_mpc_replans_an_approaching_contact_and_holds_clear_traffic():
    position = torch.tensor([[[0., 0., 304.], [12000., 0., 224.]]])
    direction = torch.tensor([[[1., 0.], [-1., 0.]]])
    speed = torch.full((1, 2), 100.)
    active = torch.ones(1, 2, dtype=torch.bool)
    proposal = torch.zeros(1, 2, 3)
    state = (position, direction, speed, torch.zeros_like(speed), speed, speed, position[..., 2])
    commands, hold_contacts, planned_contacts = plan_gap_maneuver(state, active, proposal)
    assert hold_contacts.item() == 1 and planned_contacts.item() == 0
    assert commands[0, 1, 1] < 0
    separated = position.clone()
    separated[0, 1, 0] = 50000
    commands, hold_contacts, planned_contacts = plan_gap_maneuver((separated, *state[1:]), active, proposal)
    torch.testing.assert_close(commands, proposal)
    assert hold_contacts.item() == planned_contacts.item() == 0


def test_delayed_exchange_uses_last_matured_state_in_current_coordinates():
    exchange = DelayedPairExchange(0., 70111, 1, "cpu", delay=2)
    active = torch.tensor([[True, True]])
    live = torch.tensor([True])
    edges = torch.tensor([[[False, True], [False, False]]])
    baseline = torch.zeros(1, 2, 2, 2)
    exchange.begin_step(0, active, live)
    speed = exchange.layer(("primary", "speed"))
    layer = exchange.layer(("primary", "altitude"), torch.tensor([[100., 200.]]))
    speed.send(edges, baseline + 255., baseline + 1.)
    speed.send(edges, baseline + 250., baseline + 2.)
    layer.send(edges, baseline + 15., baseline + 3.)
    for tick in (0, 1):
        if tick:
            exchange.begin_step(tick, active, live)
        torch.testing.assert_close(speed.receive(edges, baseline, baseline)[0], baseline)
    exchange.begin_step(2, active, live)
    received, dual = speed.receive(edges, baseline, baseline)
    torch.testing.assert_close(received[edges], torch.tensor([[250., 250.]]))
    torch.testing.assert_close(dual[edges], torch.tensor([[2., 2.]]))
    layer = exchange.layer(("primary", "altitude"), torch.tensor([[103., 208.]]))
    received, dual = layer.receive(edges, baseline, baseline)
    torch.testing.assert_close(received[edges], torch.tensor([[12., 7.]]))
    torch.testing.assert_close(dual[edges], torch.tensor([[3., 3.]]))
    row, = exchange.report()
    assert row["attempted_pair_exchanges"] == row["delivered_pair_exchanges"] == 3
    assert row["in_flight_pair_exchanges"] == 0
    assert row["used_delayed_pair_states"] == row["mean_used_message_age_steps"] == 2
    assert row["min_used_message_age_steps"] == row["max_used_message_age_steps"] == 2


def test_delayed_packets_do_not_cross_inactive_slots_or_terminal_worlds():
    exchange = DelayedPairExchange(0., 70111, 2, "cpu", delay=2)
    active = torch.ones((2, 2), dtype=torch.bool)
    live = torch.tensor([True, True])
    edges = torch.ones((2, 2, 2), dtype=torch.bool).triu(1)
    baseline = torch.zeros(2, 2, 2, 2)
    exchange.begin_step(0, active, live)
    layer = exchange.layer(("primary", "speed"))
    layer.send(edges, baseline + 5., baseline)
    active[0, 1] = False
    live[1] = False
    exchange.begin_step(1, active, live)
    active[0, 1] = True
    exchange.begin_step(2, active, live)
    torch.testing.assert_close(layer.receive(edges, baseline, baseline)[0], baseline)
    first, second = exchange.report()
    assert first["delivered_pair_exchanges"] == 1 and first["used_delayed_pair_states"] == 0
    assert second["delivered_pair_exchanges"] == 0 and second["in_flight_pair_exchanges"] == 1


def test_lossy_consensus_preserves_the_previous_edge_state():
    reference = torch.tensor([[2., 4.]])
    edge = torch.tensor([[[False, True], [False, False]]])

    def project(proposal, _responsibility, _lower, _upper):
        return torch.zeros_like(proposal)

    def solve(rounds, exchange=None):
        return _consensus_updates(reference, 0., 10., edge, project, rounds, .5, None, None, exchange=exchange)

    reliable = PairExchange(0., 70111, 1, "cpu")
    for expected, observed in zip(solve(2), solve(2, reliable), strict=True):
        torch.testing.assert_close(expected, observed, rtol=0, atol=0)
    diagnostics, = reliable.report()
    assert diagnostics["attempted_pair_exchanges"] == diagnostics["delivered_pair_exchanges"] == 2
    assert diagnostics["observed_loss"] == 0.
    blocked = PairExchange(1., 70111, 1, "cpu")
    action, dual, _ = solve(2, blocked)
    torch.testing.assert_close(action, reference, rtol=0, atol=0)
    assert not dual.any()
    assert blocked.report()[0]["dropped_pair_exchanges"] == 2

    outcomes = iter((edge, torch.zeros_like(edge)))
    _, held_dual, residual = solve(2, lambda _: next(outcomes))
    torch.testing.assert_close(held_dual, solve(1)[1], rtol=0, atol=0)
    assert residual.item() > 0.


def test_pair_exchange_draws_follow_traffic_seed_and_exclude_completed_worlds():
    solo = PairExchange(.2, 70112, 1, "cpu")
    batch = PairExchange(.2, 70111, 2, "cpu")
    batch.live[0] = False
    graph = torch.ones(1, 20, 20, dtype=torch.bool).triu(1)
    for _ in range(5):
        torch.testing.assert_close(solo(graph)[0], batch(graph.expand(2, -1, -1))[1])
    assert solo.report()[0] == batch.report()[1]
    assert batch.report()[0]["attempted_pair_exchanges"] == 0
    assert 0.15 < solo.report()[0]["observed_loss"] < 0.25
    batch.observe_residuals(torch.tensor([3., 5.]), torch.tensor([10., 20.]))
    assert batch.report()[0]["projection_solves"] == 0
    assert batch.report()[1]["speed_primal_residual_mean_mps"] == 5.
    assert batch.report()[1]["altitude_primal_residual_max_m"] == 20.


def test_colored_admm_consumes_updates_from_previous_color_in_same_sweep():
    reference = torch.tensor([[2., 4.]])
    edge = torch.tensor([[[False, True], [False, False]]])

    def project(proposal, _responsibility, _lower, _upper):
        return torch.zeros_like(proposal)

    jacobi = PairExchange(0., 70111, 1, "cpu")
    colored = PairExchange(0., 70111, 1, "cpu")
    simultaneous, *_ = _consensus_updates(reference, 0., 10., edge, project, 1, .5, None, None,
                                          exchange=jacobi)
    sequential, *_ = _consensus_updates(reference, 0., 10., edge, project, 1, .5, None, None,
                                        exchange=colored, colored_updates=True)
    torch.testing.assert_close(simultaneous, reference, rtol=0, atol=0)
    torch.testing.assert_close(sequential, torch.tensor([[2., 4. / 3.]]))
    assert jacobi.report()[0]["attempted_pair_exchanges"] == 1
    assert colored.report()[0]["attempted_pair_exchanges"] == 2


def test_observed_graph_statistics_count_links_in_fleets_over_64():
    graph = np.zeros((80, 80), dtype=bool)
    for left, right in ((0, 71), (71, 79), (79, 0), (79, 50), (1, 0), (71, 71)):
        graph[left, right] = True
    active = np.zeros(80, dtype=bool)
    active[[0, 50, 71, 78, 79]] = True
    stats = GraphStatistics()
    stats.add(graph, active)
    assert stats.report() == dict(decisions=1, aircraft_decisions=5, peak_aircraft=5, degree_sum=8,
                                  mean_degree=1.6, max_degree=3, max_clique_size=3, max_component_size=4)


def test_observed_graph_clique_matches_exhaustive_subsets():
    rng = np.random.default_rng(202)
    for density in (0.0, 0.2, 0.5, 0.8, 1.0):
        graph = np.triu(rng.random((8, 8)) < density, 1)
        symmetric = graph | graph.T
        largest = max(size for size in range(1, 9)
                      if any(all(symmetric[left, right] for left, right in combinations(nodes, 2))
                             for nodes in combinations(range(8), size)))
        stats = GraphStatistics()
        stats.add(graph, np.ones(8, dtype=bool))
        assert stats.report()["max_clique_size"] == largest


def test_batched_layer_search_respects_capture_time_and_does_not_create_conflicts():
    z = torch.zeros(1, 2)
    targets = torch.tensor([[[0.0, 100.0], [0.0, 100.0]]])
    exit = torch.full((1, 2, 2), 60.0)
    early = layer_clearance(z, z, targets, torch.zeros_like(exit), exit) >= 91.44
    late = layer_clearance(z, z, targets, torch.full_like(exit, 25.0), exit) >= 91.44
    assert not early[0, 0, 1].any()
    assert torch.equal(late[0, 0, 1], torch.tensor([[False, True], [True, False]]))

    allowed = torch.ones(3, 3, 3, 2, 2, dtype=torch.bool)
    allowed[0, 0, 1, 0, 0] = False
    allowed[0, 1, 0, 0, 0] = False
    allowed[0, 0, 2, 1, :] = False
    allowed[0, 2, 0, :, 1] = False
    allowed[2, 0, 1] = allowed[2, 1, 0] = torch.tensor([[False, False], [False, True]])
    assert improve_layer_choices(allowed).tolist() == [[0, 1, 0], [0, 0, 0], [1, 1, 0]]

    preferred = allowed[1:2].clone()
    preferred[0, 0, 1, 0, 0] = preferred[0, 1, 0, 0, 0] = False
    assert improve_layer_choices(allowed[1:2], preferred=preferred).tolist() == [[0, 1, 0]]


def test_executed_actions_keep_unchanged_modes_and_encode_combined_commands():
    proposal = torch.tensor([[[0, 1, 0, 0, .3, 0, 0], [0, 0, 0, 1, 0, 0, .8], [0, 0, 0, 1, 0, 0, -.2]]])
    commands = torch.tensor([[[.3, 0, 0], [.1, -.7, 0], [0, 0, 0]]])
    expected = torch.tensor([[[0, 1, 0, 0, .3, 0, 0], [0, 1, 1, 0, .1, -.7, 0], [1, 0, 0, 0, 0, 0, 0]]])
    torch.testing.assert_close(encode_executed_action(proposal, commands), expected)


def test_accelerated_layer_clearance_detects_native_unequal_descent_contact():
    height = torch.tensor([[103.8628, 201.0156]], dtype=torch.float64)
    speed = torch.tensor([[0.0, -7.62]], dtype=torch.float64)
    target = torch.tensor([[[30.435], [185.341]]], dtype=torch.float64)
    entry = torch.zeros(1, 2, 2, dtype=torch.float64)
    exit = torch.full_like(entry, 6.0)
    linear = layer_clearance(height, speed, target, entry, exit)
    accelerated = layer_clearance(height, speed, target, entry, exit, accelerated=True)
    assert linear[0, 0, 1, 0, 0] > 91.44
    assert accelerated[0, 0, 1, 0, 0] < 91.44
    torch.testing.assert_close(accelerated, accelerated.transpose(1, 2))


def test_joint_layer_search_repairs_three_aircraft_without_trading_away_clearance():
    allowed = torch.ones(2, 4, 4, 2, 2, dtype=torch.bool)
    separation = torch.eye(2, dtype=torch.bool)
    only_second = torch.tensor([[False, False], [False, True]])
    for source, target, table in ((0, 1, only_second), (0, 2, separation), (1, 2, separation)):
        allowed[:, source, target] = table
        allowed[:, target, source] = table.T
    allowed[1, 2, 3, 1, :] = False
    allowed[1, 3, 2, :, 1] = False
    pairs = improve_layer_choices(allowed)
    assert pairs.tolist() == [[0, 0, 0, 0], [0, 0, 0, 0]]
    components = torch.tensor([[0, 0, 0, 1], [0, 0, 0, 0]])
    joint = improve_three_aircraft_choices(allowed, pairs, components)
    assert joint.tolist() == [[1, 1, 1, 0], [0, 0, 0, 0]]
    reserve = torch.ones_like(allowed)
    reserve[0, 0, 2, 1, 1] = False
    reserve[0, 2, 0, 1, 1] = False
    assert torch.equal(improve_three_aircraft_choices(allowed, pairs, components, preserve=reserve), pairs)


def test_joint_layer_search_can_improve_margin_without_a_nominal_conflict():
    allowed = torch.ones(1, 3, 3, 2, 2, dtype=torch.bool)
    preferred = allowed.clone()
    for left, right, table in (
        (0, 1, torch.tensor([[False, False], [False, True]])),
        (0, 2, torch.eye(2, dtype=torch.bool)),
        (1, 2, torch.eye(2, dtype=torch.bool)),
    ):
        preferred[0, left, right], preferred[0, right, left] = table, table.T
    initial = improve_layer_choices(allowed, preferred=preferred)
    assert initial.tolist() == [[0, 0, 0]]
    component = torch.zeros_like(initial)
    assert improve_three_aircraft_choices(allowed, initial, component, preferred=preferred).tolist() == [[1, 1, 1]]
    preserve = allowed.clone()
    preserve[0, 0, 2, 1, 1] = preserve[0, 2, 0, 1, 1] = False
    assert torch.equal(
        improve_three_aircraft_choices(allowed, initial, component, preferred=preferred, preserve=preserve),
        initial,
    )


def test_native_vertical_paths_accelerate_on_grid_and_capture_the_selected_altitude():
    height = torch.tensor([100.0, 100.0], dtype=torch.float64)
    vertical = torch.tensor([0.0, -7.62], dtype=torch.float64)
    target = torch.tensor([100.0, 100.25], dtype=torch.float64)
    commands = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    actual = altitude_paths(height, vertical, target, commands, 3)
    expected = torch.tensor([[[6196.0, 6196.003810, 6196.011430, 6196.022860]],
                             [[6196.0, 6196.25, 6196.25, 6196.25]]], dtype=torch.float64)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=0)


def test_equivariant_actor_reflects_heading_and_edge_duals():
    torch.manual_seed(7)
    actor = Actor(width=16, equivariant_actor=True)
    for head in (actor.consensus, actor.altitude_consensus):
        torch.nn.init.normal_(head.weight, std=0.1)
    nodes, edges = torch.randn(2, 3, 24), torch.randn(2, 3, 3, 18)
    active = torch.tensor([[True, True, True], [True, True, False]])
    adjacency = (~torch.eye(3, dtype=torch.bool)).expand(2, -1, -1)
    mirror_nodes, mirror_edges = mirror_observations(nodes, edges)
    original = actor(nodes, edges, adjacency, active, deterministic=True)
    reflection = actor(mirror_nodes, mirror_edges, adjacency, active, deterministic=True)
    for key in ("logits", "mode", "speed", "altitude", "rho", "mobility", "altitude_rho"):
        torch.testing.assert_close(getattr(original, key), getattr(reflection, key))
    for key in ("heading", "dual", "altitude_dual"):
        torch.testing.assert_close(getattr(original, key), -getattr(reflection, key))
    torch.testing.assert_close(original.dual, original.dual.transpose(-2, -3).flip(-1))
    for value, mirrored in zip(original.consensus_inputs, reflection.consensus_inputs, strict=True):
        torch.testing.assert_close(value, mirrored, rtol=0., atol=0.)
    speed_dual, _, _, altitude_dual, _ = original.consensus_inputs
    for value in (speed_dual, altitude_dual):
        assert value.count_nonzero()
        torch.testing.assert_close(value, value.transpose(-2, -3).flip(-1))
    assert not torch.equal(speed_dual, original.dual)
    assert not torch.equal(altitude_dual, original.altitude_dual)
    (original.heading.square().sum() + original.speed.square().sum()).backward()
    assert torch.isfinite(actor.encoder.embed_nodes.weight.grad).all()


def test_joint_clearance_reserve_preserves_near_term_gap_and_future_buffer():
    clearance = torch.zeros((3, 2, 2, 2, 2))
    clearance[:, 0, 1, 0, 0] = torch.tensor([134.0, 183.0, 0.65])
    clearance[:, 0, 1, 1, 1] = torch.tensor([119.0, 91.47, 91.44])
    clearance[:, 1, 0] = clearance[:, 0, 1].transpose(-1, -2)
    overlaps = (~torch.eye(2, dtype=torch.bool)).expand(3, -1, -1)
    entry = torch.tensor([0.0, 104.0, 104.0]).reshape(-1, 1, 1).expand(3, 2, 2)
    choice = torch.zeros((3, 2), dtype=torch.long)
    allowed = _joint_clearance_reserve(clearance, overlaps, entry, choice, 10.0)
    assert allowed[:, 0, 1, 0, 0].all()
    assert allowed[:, 0, 1, 1, 1].tolist() == [False, False, True]


def test_coordination_loss_updates_the_admm_heads_without_changing_proposal_gradients():
    position = torch.tensor([[[-6000.0, 0.0, 30.0], [6000.0, 2200.0, 30.0], [0.0, -3500.0, 80.0]]])
    direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]]])
    speed = torch.full((1, 3), 180.0)
    active = torch.ones_like(speed, dtype=torch.bool)
    adjacency = (~torch.eye(3, dtype=torch.bool)).unsqueeze(0)
    graph = torch.zeros((1, 3, 24)), torch.zeros((1, 3, 3, 18)), adjacency, active
    physical = PhysicalState(position, direction, speed, torch.zeros_like(speed), speed, speed, position[..., 2])
    actor = Actor(width=16)
    policy = actor(*graph, deterministic=True, detach_coordination=True)
    tuning = policy.consensus_inputs
    loss = coordination_loss(encode_action(policy)[..., 4:], physical.tensors(), adjacency, active, tuning, 2, 2)
    loss.backward()
    heads = (actor.consensus, actor.altitude_consensus, actor.willingness)
    gradients = [param.grad for head in heads for param in head.parameters()]
    assert all(value is not None and torch.isfinite(value).all() for value in gradients)
    assert any(value.abs().max() > 0 for value in gradients)
    assert all(param.grad is None for head in (actor.router, actor.speed, actor.altitude, actor.heading, actor.encoder)
               for param in head.parameters())


def test_layer_search_cannot_buy_a_resolution_by_losing_imminent_clearance():
    allowed = torch.ones((1, 3, 3, 2, 2), dtype=torch.bool)
    allowed[0, 0, 1] = False
    allowed[0, 1, 0] = False
    allowed[0, 0, 2, 0] = False
    allowed[0, 2, 0, :, 0] = False
    reserve = torch.ones_like(allowed)
    reserve[0, 0, 1, 1] = False
    reserve[0, 1, 0, :, 1] = False
    assert improve_layer_choices(allowed)[0, 0] == 1
    assert improve_layer_choices(allowed, preserve=reserve)[0, 0] == 0


def test_collision_target_and_replay_keep_per_aircraft_terminal_labels():
    collision = torch.tensor([[True, False, False, False]])
    bootstrap = torch.tensor([[False, False, True, True]])
    risk = _collision_target(collision, bootstrap, torch.tensor([[.2, .8, .3, .9]]),
                             torch.tensor([[.9, .5, .8, .4]]), .9)
    torch.testing.assert_close(risk, torch.tensor([[1., 0., .72, .81]]))

    counts = torch.zeros(1, dtype=torch.long)
    graph = (counts,) * 4
    data = Rollout(graph, counts, counts, graph, ~bootstrap, counts, counts, (counts,), counts,
                   collision_aircraft=collision)
    replay = DeviceReplay(2, "cpu", 11, collision_labels=True)
    replay.append(data)
    sample = replay.sample(1)
    assert torch.equal(sample.collision_aircraft, collision)
    assert len(sample.physical) == 1


def test_observed_collision_horizon_includes_endpoints_and_stops_at_identity_boundaries():
    def transition(active, terminal, collision):
        mask = torch.tensor([active], dtype=torch.bool)
        graph = (mask, mask, mask, mask)
        counts = torch.zeros(1, dtype=torch.long)
        return Rollout(graph, counts, counts, graph, torch.tensor([terminal]), counts, counts, (counts,), counts,
                       collision_aircraft=torch.tensor([collision]), route_count=counts + 6)

    horizon = CollisionHorizon(3)
    assert horizon.append(transition([1, 1, 1, 0], [False, True, False, False],
                                     [False, False, False, False])) is None
    assert horizon.append(transition([1, 1, 1, 1], [False, True, False, False],
                                     [False, True, False, False])) is None
    first = horizon.append(transition([1, 0, 1, 1], [True, False, False, True],
                                       [True, False, False, True]))
    assert first.observed_collision.tolist() == [[True, False, False, False]]

    second = horizon.append(transition([1, 0, 1, 0], [True, False, True, False],
                                        [True, False, True, False]))
    assert second.observed_collision.tolist() == [[True, True, True, True]]
    replay = DeviceReplay(2, "cpu", 17, collision_labels=True, observed_collision_labels=True, route_counts=True)
    replay.append(first)
    replay.append(second)
    restored = replay._take(torch.tensor([0, 1]))
    assert restored.observed_collision.tolist() == [[True, False, False, False], [True, True, True, True]]
    assert restored.collision_aircraft.tolist() == [[False, False, False, False], [False, True, False, False]]
    assert restored.route_count.tolist() == [6, 6]
    assert len(restored.physical) == 1


def test_multi_step_return_does_not_use_rewards_from_a_restarted_world():
    def transition(rewards, terminal, collision, marker):
        value = torch.tensor([[marker, marker]])
        graph = (value,) * 4
        counts = torch.zeros(1, dtype=torch.long)
        return Rollout(graph, value, torch.tensor([rewards]), graph, torch.tensor([terminal]), value, value,
                       (value,), counts, collision_aircraft=torch.tensor([collision]),
                       route_count=counts + 6, unprotected=counts == 0, next_physical=(value + 1,))

    data = (
        transition([1., 2.], [False, False], [False, False], 0),
        transition([-50., 4.], [True, False], [True, False], 1),
        transition([500., 8.], [False, False], [False, False], 2),
    )
    delayed = MultiStepReturns(3, 0.5, aggregate=False)
    aggregated = MultiStepReturns(3, 0.5, aggregate=True, collision_returns=True)
    for step in data[:-1]:
        assert delayed.append(step) is None and aggregated.append(step) is None
    assert delayed.append(data[-1]) is data[0]
    observed = aggregated.append(data[-1])
    assert observed.reward.tolist() == [[-24., 6.]]
    assert observed.terminal.tolist() == [[True, False]]
    assert observed.collision_return.tolist() == [[0.5, 0.]]
    assert observed.next_graph is data[-1].next_graph
    assert observed.next_physical is data[-1].next_physical
    assert data[0].terminal.tolist() == [[False, False]]
    replay = DeviceReplay(2, "cpu", 14, collision_labels=True, route_counts=True, collision_returns=True,
                          protection_labels=True, successor_geometry=True)
    replay.append(observed)
    saved = replay.sample(1)
    assert saved.collision_return.tolist() == [[0.5, 0.]]
    assert saved.collision_aircraft.tolist() == [[False, False]] and saved.route_count.tolist() == [6]
    assert saved.unprotected.tolist() == [True]
    assert saved.physical[0].tolist() == [[0, 0]] and saved.next_physical[0].tolist() == [[3, 3]]


def test_critic_bootstrap_projects_protected_worlds_only():
    learner = TD3("cpu", width=32)
    active = torch.ones(2, 1, dtype=torch.bool)
    adjacency = torch.zeros(2, 1, 1, dtype=torch.bool)
    graph = (torch.zeros(2, 1, 24), torch.zeros(2, 1, 1, 18), adjacency, active)
    future = (torch.ones_like(graph[0]), *graph[1:])
    successor = (torch.ones(2, 1),)
    batch = Rollout(graph, torch.zeros(2, 1, 7), torch.zeros(2, 1), future, ~active,
                    torch.zeros(2, 1, 3), ~active, (torch.zeros(2, 1),), torch.zeros(2, dtype=torch.long),
                    unprotected=torch.tensor([False, True]), next_physical=successor)
    candidate, received = [], []

    def project(proposal, physical, edges, mask, consensus):
        assert physical is successor and edges is future[2] and mask is future[3]
        command = torch.zeros_like(proposal[..., 4:])
        command[..., 2] = 0.75
        expected = encode_executed_action(proposal, command)
        expected[1] = proposal[1]
        candidate.append(expected)
        return command, mask

    def capture(_critic, inputs):
        received.append(inputs[-1])

    with learner.target_critic.register_forward_pre_hook(capture):
        learner.update(batch, target_projector=project)
    torch.testing.assert_close(received[0], candidate[0], rtol=0, atol=0)


@pytest.mark.parametrize(("categories", "head_on", "expected"),
                         [((1, 2), False, [False, True, True]), ((), True, [False, True, False]),
                          ((), False, None)])
def test_learner_applies_anchor_to_requested_traffic_only(monkeypatch, categories, head_on, expected):
    actor = Actor(width=32)
    learner = TD3("cpu", width=32, anchor_state=actor.state_dict(), anchor_weight=.65,
                  head_on_anchor=head_on, anchor_categories=categories)
    learner.updates = 1
    active = torch.ones(3, 1, dtype=torch.bool)
    graph = (torch.zeros(3, 1, 24), torch.zeros(3, 1, 1, 18),
             torch.zeros(3, 1, 1, dtype=torch.bool), active)
    graph[0][..., 8] = 1
    batch = Rollout(graph, torch.zeros(3, 1, 7), torch.zeros(3, 1), graph, ~active,
                    torch.zeros(3, 1, 3), ~active, (torch.zeros(3, 1),), torch.arange(3))
    original = td3._anchor_loss
    masks = []

    def capture(policy, reference, observation, airspaces):
        masks.append(airspaces.tolist() if airspaces is not None else None)
        return original(policy, reference, observation, airspaces)

    monkeypatch.setattr(td3, "_anchor_loss", capture)
    learner.update(batch)
    assert masks == [expected]


def test_topology_replay_preserves_family_budgets_and_head_on_draws():
    category = torch.arange(3).repeat_interleave(32)
    ids = torch.arange(len(category))
    routes = torch.full_like(category, 3)
    routes[0] = 6
    routes[category == 1] = 2
    graph = (ids,) * 4
    rollout = Rollout(graph, ids, ids, graph, ids, ids, ids, (ids,), category, route_count=routes)
    baseline = DeviceReplay(96, "cpu", 71, stratified=True, route_counts=True)
    candidate = DeviceReplay(96, "cpu", 71, stratified=True, topology_replay=True)
    for buffer in (baseline, candidate):
        buffer.append(rollout)
    original = baseline.sample(64)
    sampled = candidate.sample(64)
    assert sampled.category.bincount().tolist() == [26, 19, 19]
    assert (sampled.action[20:26] == 0).all()
    assert (sampled.route_count[20:26] == 6).all()
    assert torch.equal(sampled.action[26:], original.action[26:])


def test_projection_mixture_changes_only_finished_worlds_and_leaves_global_rng_alone():
    previous = torch.tensor([True, False, True, False])
    restarted = torch.tensor([False, False, True, True])
    generator = torch.Generator().manual_seed(19)
    global_rng = torch.get_rng_state()
    assert _unprotected_worlds(previous, restarted, 0.0, generator).tolist() == [True, False, False, False]
    assert _unprotected_worlds(previous, restarted, 1.0, generator).tolist() == [True, False, True, True]
    assert torch.equal(torch.get_rng_state(), global_rng)


def test_terminal_replay_preserves_actor_samples_and_family_budgets():
    category = torch.arange(3).repeat_interleave(20)
    events = torch.zeros_like(category)
    events[torch.tensor([0, 20, 40])] = 1
    events[torch.tensor([1, 41])] = 2
    ids = torch.arange(len(category))
    graph = (ids,) * 4
    rollout = Rollout(graph, ids, ids, graph, ids, ids, ids, (ids,), category, events)
    ordinary = DeviceReplay(60, "cpu", 71, stratified=True)
    enriched = DeviceReplay(60, "cpu", 71, stratified=True, terminal_replay=True, protection_labels=True)
    unprotected = ids % 2 == 1
    ordinary.append(rollout)
    enriched.append(replace(rollout, unprotected=unprotected))

    for update_actor in (False, True, False, True):
        usual = ordinary.sample(64)
        critic, actor = enriched.sample_for_learning(64, update_actor=update_actor)
        assert torch.equal(critic.category, usual.category)
        assert critic.category.bincount().tolist() == [26, 19, 19]
        assert critic.events[:6].tolist() == [1, 1, 1, 2, 2, 2]
        assert critic.events[26:28].tolist() == [1, 1]
        assert torch.equal(critic.action[28:30], usual.action[28:30])
        assert critic.events[45:49].tolist() == [1, 1, 2, 2]
        assert torch.equal(critic.events, events[critic.action])
        assert torch.equal(critic.physical[0], critic.action)
        assert torch.equal(critic.unprotected, unprotected[critic.action])
        assert critic.unprotected[critic.events == 2][:3].all()
        assert usual.unprotected is None
        if update_actor:
            assert torch.equal(actor.action, usual.action)
            assert torch.equal(actor.events, usual.events)
            assert torch.equal(actor.unprotected, unprotected[actor.action])
        else:
            assert actor is None


def test_early_plan_uses_single_axis_with_the_heading_deadband():
    raw = torch.tensor([[.8, .5, .2], [.8, .5, .04], [.8, 0, .04]])
    expected = torch.tensor([[0, 0, .2], [0, .5, 0], [.8, 0, 0]])
    torch.testing.assert_close(single_axis_commands(raw), expected)


def test_native_collision_trace_combines_vertical_and_overlap_diagnostics():
    position = torch.tensor([[[-5000.0, 0.0, 182.88], [5000.0, 0.0, 182.88]]])
    direction = torch.tensor([[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]])
    speed = torch.full((1, 2), 210.0)
    state = PhysicalState(position, direction, speed, torch.zeros_like(speed), speed, speed, position[..., 2])
    active = torch.ones_like(speed, dtype=torch.bool)
    adjacency = ~torch.eye(2, dtype=torch.bool).unsqueeze(0)
    controls = torch.zeros_like(position)
    contact = {"env": 0, "pair": [0, 1], "initial_vertical_m": 0.0, "vertical_rates_mps": [0.0, 0.0]}

    _classify(state.tensors(), active, adjacency, controls, (None, 8.0, None, None, 8.0), [contact],
              altitude_oracle=True, native_vertical=True, risk_controls=controls)

    assert contact["observed_with_35km"]
    assert contact["observed_with_50km"]
    assert contact["nominal_conflict_within_50km"]
    assert contact["nominal_horizontal_overlap_within_50km"]
    assert not contact["potential_conflict_within_50km"]
    assert "status" in contact["discrete_altitude_with_inertia"]
    assert contact["overlap_risk"]["executed"]["60"]["horizontal_min_m"] < 1.0


def test_partial_layer_choices_do_not_create_a_new_predicted_conflict():
    allowed = torch.ones(3, 3, 4, 4, dtype=torch.bool)
    allowed[0, 1] = False
    allowed[0, 1, 1, :] = True
    allowed[0, 1, :, 1] = True
    allowed[0, 2, 1, :] = False

    assert _partial_layer_choices(allowed.tolist(), [0, 1, 2]) == {0: 0, 1: 1, 2: 0}


def test_stage_acceptance_rejects_discrete_layer_diagnostics():
    with pytest.raises(ValueError, match="standard projection"):
        assess({"diagnostic_projection": True})


@pytest.mark.parametrize("mpc", [False, True])
def test_exact_refinement_requires_complete_paired_native_evidence(tmp_path, mpc):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"fixture")
    digest = _checksum(checkpoint)
    source = dict(sha256=digest, observation_profile=dict(detection_metres=35000.), equivariant_actor=True,
                  admm_warmstart_reflection="even")
    report = EXACT_NATIVE_PROTOCOL | {"sources": {"candidate_1": source}, "families": {}}
    if mpc:
        report.update(MPC_COMMUNICATION)
    arms = dict(baseline=10, candidate_1=12, candidate_2=11, baseline_without_projection=9,
                candidate_1_without_projection=11, candidate_2_without_projection=9)
    for family in FAMILIES:
        report["families"][family] = {
            arm: dict(admm_k=0 if arm.endswith("without_projection") else 2, admm_fallback=0,
                      rows=[dict(seed=seed, aircraft=12, arrivals=arrivals, collisions=12-arrivals,
                                 exits=0, unresolved=0, action_cost_per_aircraft=1.)
                            for seed in range(12001, 12006)])
            for arm, arrivals in arms.items()
        }
    comparison = tmp_path / "comparison.json"
    acceptance = tmp_path / "acceptance.json"
    comparison.write_text(json.dumps(report))
    result = exact_refinement_acceptance(comparison, mpc=mpc)
    with pytest.raises(ValueError, match="frozen exact safety profile"):
        exact_refinement_acceptance(comparison, mpc=not mpc)
    assert result["paper_evaluation_ready"] and result["passed"]
    acceptance.write_text(json.dumps(result))
    assert paper_checkpoint_digest(acceptance, checkpoint) == digest

    result["totals"]["candidate_1"]["arrivals"] = 361
    acceptance.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="release gate"):
        paper_checkpoint_digest(acceptance, checkpoint)

    group = report["families"]["crossing6"]["candidate_1_without_projection"]
    group["admm_k"] = 2
    comparison.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="ADMM budget"):
        exact_refinement_acceptance(comparison, mpc=mpc)

    group["admm_k"] = 0
    report["event_sampling_seconds"] = 6.0
    comparison.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="frozen exact safety profile"):
        exact_refinement_acceptance(comparison, mpc=mpc)


def test_cross_track_is_signed_and_penalty_applies_only_to_free_yaw_aircraft():
    latitude = torch.tensor([0.25, 0.25, 0.25], dtype=torch.float64)
    longitude = torch.tensor([0.01, -0.01, 0.0], dtype=torch.float64)
    origin = torch.zeros_like(latitude)
    offset = cross_track_km(latitude, longitude, torch.ones_like(latitude), origin, origin, origin)
    torch.testing.assert_close(offset, torch.tensor([1.11194, -1.11194, 0.0], dtype=torch.float64), atol=2e-5, rtol=0)

    nodes = torch.zeros(2, 5, 24)
    nodes[0, 2, 8] = 1
    future_nodes = nodes.clone()
    future_nodes[..., 9] = 0.65
    adjacency = torch.zeros(2, 5, 5, dtype=torch.bool)
    adjacency[0, 1, 4] = adjacency[0, 4, 1] = True
    active = torch.ones(2, 5, dtype=torch.bool)
    terminal = torch.zeros_like(active)
    terminal[0, 3] = True
    graph = (nodes, None, adjacency, active)
    future = (future_nodes, None, adjacency, active)
    penalty = _cross_track_penalty(graph, future, terminal, torch.tensor([2, 0]))
    torch.testing.assert_close(penalty, torch.tensor([[0.25, 0, 0, 0, 0], [0, 0, 0, 0, 0]]))


def test_far_observation_keeps_protection_graph_and_ignores_inactive_aircraft():
    position = torch.tensor([[[0.0, 0, 0], [30_000.0, 0, 100], [31_000.0, 0, 200], [0, 8000.0, 0]]])
    direction = torch.tensor([[[1.0, 0, 0], [-1.0, 0, 0], [-1.0, 0, 0], [1.0, 0, 0]]])
    speed = torch.full((1, 4), 200.0)
    active = torch.tensor([[True, True, False, True]])
    adjacency = torch.zeros(1, 4, 4, dtype=torch.bool)
    adjacency[0, 0, 3] = adjacency[0, 3, 0] = True
    nodes = torch.zeros(1, 4, 24)
    edges = torch.zeros(1, 4, 4, 18)
    graph = (nodes, edges, adjacency, active)

    new = with_far_horizontal_observation(graph, (position, direction, speed), 20_000.0)

    assert new[0] is nodes and new[1] is edges and new[3] is active
    assert not adjacency[0, 0, 1] and new[2][0, 0, 1] and new[2][0, 1, 0]
    assert new[2][0, 0, 3] and new[2][0, 3, 0]
    assert not new[2][0, 2].any() and not new[2][0, :, 2].any()


def test_far_conflict_features_choose_reachable_layer_and_preserve_migrated_actions():
    longitude = torch.tensor([[-0.12, 0.12, 0.09, 0.12]])
    latitude = torch.zeros_like(longitude)
    altitude = torch.tensor([[6096.0, 6096.0, 6370.32, 6096.0]])
    active = torch.tensor([[True, True, True, False]])
    options = dict(latitude=latitude, longitude=longitude, altitude=altitude,
                   heading=torch.tensor([[90., 270., 270., 270.]]),
                   east=torch.tensor([[170., -170., -170., -170.]]), north=latitude, vertical=latitude,
                   goal_latitude=latitude, goal_longitude=-longitude, planned_altitude=altitude,
                   lnav=active, active=active, center_latitude=0., center_longitude=0., airspace_half_km=60.)
    original = traffic_graph(**options)
    augmented = traffic_graph(**options, far_conflict_observation=True)
    assert torch.equal(original[2], augmented[2]) and not augmented[2][0, 0].any()
    torch.testing.assert_close(augmented[0][0, 0, FAR_CONFLICT_FEATURES][:4],
                               torch.cat((augmented[1][0, 0, 1, :2], augmented[1][0, 0, 1, 3:5] / 4)))
    assert augmented[0][0, 0, 19] > 0
    assert not augmented[0][0, 2:, FAR_CONFLICT_FEATURES].count_nonzero()

    actor = Actor(width=32).eval()
    optimizer = torch.optim.AdamW(actor.parameters())
    weight = actor.encoder.embed_nodes.weight
    momentum = torch.ones_like(weight)
    optimizer.state[weight]["exp_avg"] = momentum
    before = actor(*original)
    _reset_far_conflict_weights(actor, optimizer)
    after = actor(*augmented)
    torch.testing.assert_close(before.logits, after.logits, atol=0, rtol=0)
    torch.testing.assert_close(before.altitude, after.altitude, atol=0, rtol=0)
    assert not momentum[:, FAR_CONFLICT_FEATURES].count_nonzero()
    assert (momentum[:, :15] == 1).all()


def test_stage2_selection_accepts_rates_at_floors_and_rejects_below():
    score = dict(head_on=57, aircraft_by_family={"head_on": 60, "yaw_plus15": 60},
                 arrivals_by_family={"head_on": 57, "yaw_plus15": 53})
    assert _meets_development_floors(score)
    assert not _meets_development_floors(score | {"head_on": 56})
    assert not _meets_development_floors(score | {"arrivals_by_family": {"head_on": 57, "yaw_plus15": 52}})


def test_metrics_append_retries_partial_write_without_truncating_completed_records(tmp_path, monkeypatch):
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text('{"decisions":600}\n')

    class PartiallyWritablePath:
        attempts = 0

        @contextmanager
        def open(self, *args, **kwargs):
            self.attempts += 1
            with metrics.open(*args, **kwargs) as handle:
                if self.attempts == 1:
                    def write_prefix(data):
                        return handle.write(data[:5])
                    yield SimpleNamespace(write=write_prefix, tell=handle.tell)
                else:
                    yield handle

    path = PartiallyWritablePath()
    delays = []
    monkeypatch.setattr(bluesky_td3, "sleep", delays.append)
    bluesky_td3._append_metrics(path, '{"decisions":650}')
    assert path.attempts == 2 and delays == [2]
    assert metrics.read_text().splitlines() == ['{"decisions":600}', '{"decisions":650}']


def test_selected_altitude_features_separate_autopilot_target_from_route_and_preserve_plan_b_policy():
    longitude = torch.tensor([[-0.02, 0.02, 0.21]], dtype=torch.float64)
    latitude = torch.zeros_like(longitude)
    altitude = torch.full_like(longitude, 6096.0)
    selected = altitude + torch.tensor([[91.44, 0.0, 0.0]], dtype=altitude.dtype)
    active = torch.tensor([[True, True, False]])
    options = dict(latitude=latitude, longitude=longitude, altitude=altitude,
                   heading=torch.tensor([[90.0, 270.0, 90.0]]),
                   east=torch.tensor([[170.0, -170.0, 0.0]]), north=latitude,
                   vertical=torch.tensor([[3.81, 0.0, 0.0]]), goal_latitude=latitude, goal_longitude=-longitude,
                   lnav=active, active=active, center_latitude=0.0, center_longitude=0.0, airspace_half_km=60.0)
    old_plan_b = traffic_graph(**options, planned_altitude=selected, selected_altitude=selected)
    new = traffic_graph(**options, planned_altitude=altitude, selected_altitude=selected,
                        selected_altitude_observation=True, route_origin=(latitude + 0.04, longitude))
    assert new[2][0, 1, 0] and torch.equal(new[2], old_plan_b[2])
    torch.testing.assert_close(new[0][..., 3], torch.zeros_like(new[0][..., 3]))
    torch.testing.assert_close(new[0][..., SELECTED_ALTITUDE_NODE_FEATURE], -old_plan_b[0][..., 3])
    assert not old_plan_b[0][..., CROSS_TRACK_NODE_FEATURE].count_nonzero()
    assert new[0][..., CROSS_TRACK_NODE_FEATURE].count_nonzero()
    target, rate = SELECTED_ALTITUDE_EDGE_FEATURES
    torch.testing.assert_close(new[1][0, 1, 0, [target, rate]], torch.tensor([1.0, 0.5]))
    assert not new[1][0, :, 2, [target, rate]].count_nonzero()

    actor = Actor(width=32).eval()
    optimizer = torch.optim.AdamW(actor.parameters())
    weights = actor.encoder.embed_nodes.weight
    optimizer.state[weights]["exp_avg"] = torch.ones_like(weights)
    with torch.no_grad():
        original = actor(*old_plan_b)
        _initialize_selected_altitude_weights(actor, optimizer, from_plan_b=True)
        _initialize_cross_track_weights(actor, optimizer)
        migrated = actor(*new)
    torch.testing.assert_close(migrated.logits, original.logits)
    torch.testing.assert_close(encode_action(migrated), encode_action(original))
    migrated_columns = (3, SELECTED_ALTITUDE_NODE_FEATURE, CROSS_TRACK_NODE_FEATURE)
    assert not optimizer.state[weights]["exp_avg"][:, migrated_columns].count_nonzero()


def test_correlated_yaw_changes_only_yaw_signs_in_half_of_yaw_worlds():
    def routes(correlated_yaw):
        return sample_routes("full_mixture", 4096, 20, 45.0, 0.0, 60.0,
                             torch.Generator().manual_seed(92197), "cpu",
                             timed_departures=True, correlated_yaw=correlated_yaw)

    regular, coupled = routes(False), routes(True)
    for name in vars(regular).keys() - {"yaw_deg"}:
        assert torch.equal(getattr(regular, name), getattr(coupled, name))
    assert torch.equal(regular.yaw_deg.abs(), coupled.yaw_deg.abs())
    yaw_world = regular.category == 2
    assert torch.equal(regular.yaw_deg[~yaw_world], coupled.yaw_deg[~yaw_world])
    active = coupled.active[yaw_world]
    positive = coupled.yaw_deg[yaw_world] > 0
    aligned = ((positive == positive[:, :1]) | ~active).all(dim=-1)
    assert 0.46 < aligned.float().mean() < 0.54
    assert 0.44 < positive[aligned, 0].float().mean() < 0.56


def test_teacher_command_mask_keeps_unlabeled_aircraft_out_of_loss(tmp_path):
    nodes = torch.zeros(1, 2, 24)
    edges = torch.zeros(1, 2, 2, 18)
    adjacency = ~torch.eye(2, dtype=torch.bool).unsqueeze(0)
    active = torch.ones(1, 2, dtype=torch.bool)
    commands = torch.tensor([[[0.0, 0.8, 0.0], [0.0, 0.0, 0.0]]])
    example = {"graph": (nodes, edges, adjacency, active), "commands": commands}
    legacy, masked = tmp_path / "legacy.pt", tmp_path / "masked.pt"
    label_mask = torch.tensor([[True, False]])
    torch.save(example, legacy)
    torch.save(dict(example, command_mask=label_mask), masked)

    old_data, new_data = load_teacher_data((legacy, masked), "cpu")
    assert torch.equal(old_data[2], active)
    assert torch.equal(new_data[2], label_mask)
    logits = torch.zeros(1, 2, 4, requires_grad=True)
    proposal = SimpleNamespace(logits=logits, speed=torch.zeros(1, 2, 2), altitude=torch.zeros(1, 2),
                               heading=torch.zeros(1, 2))
    _teacher_loss(proposal, new_data[1], new_data[2]).backward()
    assert logits.grad[0, 0].abs().sum() > 0
    assert torch.equal(logits.grad[0, 1], torch.zeros(4))

    torch.save(dict(example, command_mask=~label_mask), masked)
    with pytest.raises(ValueError, match="command mask"):
        load_teacher_data((masked,), "cpu")


def test_rollout_router_temperature_changes_hard_samples_only():
    actor = Actor(width=32)
    with torch.no_grad():
        actor.router.weight.zero_()
        actor.router.bias.copy_(torch.tensor([2.0, 0.0, 0.0, 0.0]))
        worlds = 512
        graph = (torch.zeros(worlds, 1, 24), torch.zeros(worlds, 1, 1, 18),
                 torch.zeros(worlds, 1, 1, dtype=torch.bool), torch.ones(worlds, 1, dtype=torch.bool))
        with torch.random.fork_rng():
            torch.manual_seed(1823)
            ordinary = actor(*graph, temperature=0.35).mode[..., 0]
            torch.manual_seed(1823)
            reduced = actor(*graph, temperature=0.35, sampling_temperature=0.5).mode[..., 0]
        assert ordinary.sum() < worlds * 0.80
        assert reduced.sum() > worlds * 0.90
        assert actor.eval()(*graph, sampling_temperature=0.5).mode[..., 0].all()


def test_crossing_exploration_persists_until_window_or_aircraft_end():
    active = torch.ones(3, 2, dtype=torch.bool)
    category = torch.arange(3)
    exploration = td3.CrossingExploration(active, 3, 115)
    mask, mode, controls = exploration.draw(active, category)
    assert mask.tolist() == [[True, True], [False, False], [False, False]]
    exploration.end(torch.tensor([[False, True], [False, False], [False, False]]))
    _, next_mode, next_controls = exploration.draw(active, category)
    torch.testing.assert_close(next_mode[0, 0], mode[0, 0])
    torch.testing.assert_close(next_controls[0, 0], controls[0, 0])
    assert not torch.equal(next_mode[0, 1], mode[0, 1])
    _, third_mode, _ = exploration.draw(active, category)
    torch.testing.assert_close(third_mode, next_mode)
    _, fourth_mode, _ = exploration.draw(active, category)
    assert not torch.equal(fourth_mode[0, 0], third_mode[0, 0])
    torch.testing.assert_close(fourth_mode[0, 1], third_mode[0, 1])

    learner = TD3("cpu", width=32)
    graph = (torch.zeros(3, 2, 24), torch.zeros(3, 2, 2, 18), torch.zeros(3, 2, 2, dtype=torch.bool), active)
    with torch.random.fork_rng():
        torch.manual_seed(98)
        baseline = learner.proposal_and_consensus(graph, explore=True)[0]
        torch.manual_seed(98)
        variant = learner.proposal_and_consensus(graph, explore=True, crossing_exploration=(mask, mode, controls))[0]
    assert torch.equal(baseline[1:], variant[1:])
    assert not torch.equal(baseline[0], variant[0])


def test_projected_ste_forward_and_learner_anchor_warmup():
    proposal = torch.tensor([1., 2.], requires_grad=True)
    executed = torch.tensor([-2., 5.], requires_grad=True)
    result = td3.projected_action_ste(proposal, executed)
    assert torch.equal(result, executed)
    result.square().sum().backward()
    torch.testing.assert_close(proposal.grad, 2 * executed.detach())
    assert executed.grad is None

    learner = TD3("cpu", width=32, anchor_weight=.65)
    learner.anchor_start_update = 50_000
    for elapsed, expected in ((0, .65), (1000, .325), (2000, 0.), (5000, 0.)):
        learner.updates = 50_000 + elapsed
        assert learner.current_anchor_weight == expected


def test_mirrored_replay_maps_heading_and_local_lateral_geometry():
    nodes, edges = torch.rand(1, 2, 24), torch.rand(1, 2, 2, 18)
    active = torch.ones(1, 2, dtype=torch.bool)
    adjacency = torch.tensor([[[False, True], [True, False]]])
    graph = (nodes, edges, adjacency, active)
    position, direction = torch.rand(1, 2, 3), torch.rand(1, 2, 2)
    scalar = torch.ones(1, 2)
    physical = (position, direction, *(scalar for _ in range(5)))
    action, teacher = torch.rand(1, 2, 7), torch.rand(1, 2, 3)
    batch = Rollout(graph, action, scalar, graph, active, teacher, active, physical,
                    torch.ones(1, dtype=torch.long), next_physical=physical)
    mirrored = td3.mirror_replay_batch(batch)
    for original, paired in zip(batch.tensors(), mirrored.tensors(), strict=True):
        torch.testing.assert_close(original, paired[:1])
    torch.testing.assert_close(mirrored.graph[0][1, :, [5, 9, 16, 18]],
                               -nodes[0, :, [5, 9, 16, 18]])
    torch.testing.assert_close(mirrored.next_graph[1][1, ..., [1, 4]], -edges[0, ..., [1, 4]])
    torch.testing.assert_close(mirrored.next_physical[0][1, :, 0], -position[0, :, 0])
    torch.testing.assert_close(mirrored.physical[1][1, :, 0], -direction[0, :, 0])
    torch.testing.assert_close(mirrored.action[1, :, -1], -action[0, :, -1])
    torch.testing.assert_close(mirrored.teacher[1, :, -1], -teacher[0, :, -1])


def test_deterministic_teacher_forward_leaves_exploration_rng_unchanged():
    actor = Actor(width=32)
    graph = (torch.zeros(1, 2, 24), torch.zeros(1, 2, 2, 18),
             torch.zeros(1, 2, 2, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool))
    before = torch.random.get_rng_state()
    action = actor(*graph, deterministic=True)
    torch.nn.functional.cross_entropy(action.logits.flatten(0, 1), torch.ones(2, dtype=torch.long)).backward()
    assert torch.equal(torch.random.get_rng_state(), before)
    assert actor.router.bias.grad.abs().sum() > 0
    actor(*graph)
    assert not torch.equal(torch.random.get_rng_state(), before)


def test_geodesic_goal_observation_changes_only_target_angle():
    zero = torch.zeros(1, 1, dtype=torch.float64)
    latitude = zero + 45.0
    altitude = zero + 6150.0
    arguments = dict(latitude=latitude, longitude=zero, altitude=altitude, heading=zero, east=zero, north=zero + 180,
                     vertical=zero, goal_latitude=latitude, goal_longitude=zero + 90, planned_altitude=altitude,
                     lnav=zero.bool(), active=torch.ones_like(zero, dtype=torch.bool),
                     center_latitude=45.0, center_longitude=0.0, airspace_half_km=150)
    planar = traffic_graph(**arguments)
    measured = traffic_graph(**arguments, geodesic_navigation=True)
    torch.testing.assert_close(planar[0][..., :5], measured[0][..., :5])
    torch.testing.assert_close(planar[0][..., 7:], measured[0][..., 7:])
    for previous, current in zip(planar[1:], measured[1:], strict=True):
        torch.testing.assert_close(previous, current)
    angle = torch.atan2(measured[0][0, 0, 5], measured[0][0, 0, 6]).rad2deg()
    assert angle.item() == pytest.approx(54.7356, abs=1e-4)


@pytest.mark.parametrize("dimension", [2, 3])
def test_matches_original_six_cases_and_disjoint_windows(dimension):
    reference = Path(os.environ.get("GEO_CDR_REFERENCE", Path(__file__).resolve().parents[2] / "uav_cdr_python"))
    sys.path.insert(0, str(reference))
    from speed_adjustment.solver import _pair_clearance

    rng = np.random.default_rng(23)
    n = 768
    data = {key: rng.normal(0, 150, size=(n, dimension)) for key in ("p_io", "p_jo")}
    for key in ("n1", "n2"):
        d = rng.normal(size=(n, dimension))
        data[key] = d / np.linalg.norm(d, axis=-1, keepdims=True)
    for key in ("D", "E"):
        data[key] = rng.uniform(10, 300, size=n)
    for key in ("t1_s", "t2_s"):
        data[key] = rng.uniform(0, 16, size=n)
    v_i, v_j = rng.uniform(5, 25, size=(2, n))
    target = [_pair_clearance({key: values[i] for key, values in data.items()}, v_i[i], v_j[i], 50.0)
              for i in range(n)]
    params = {key: torch.from_numpy(values) for key, values in data.items()}
    result = _pair_clearance_torch(params, torch.from_numpy(v_i), torch.from_numpy(v_j), 50.0)
    torch.testing.assert_close(result, torch.tensor(target, dtype=torch.float64), atol=1e-10, rtol=1e-10)
    gradients = torch.autograd.gradcheck(
        lambda i, j: _pair_clearance_torch(params, i, j, 50.0),
        (torch.from_numpy(v_i).requires_grad_(), torch.from_numpy(v_j).requires_grad_()),
        fast_mode=True,
    )
    assert gradients


def test_cylinder_respects_vertical_overlap_and_tangent():
    delta = torch.tensor([[30.0, 0, 30], [30.0, 0, 30], [0, 20.0, 0]])
    velocity = torch.tensor([[-1.0, 0, -1], [-1.0, 0, 0], [1.0, 0, 0]])
    enter, leave, exists = cylinder_interval(delta, velocity, 20.0, 10.0, 60.0)
    assert exists.tolist() == [True, False, False]
    torch.testing.assert_close(enter, torch.tensor([20.0, 0, 0]))
    torch.testing.assert_close(leave, torch.tensor([40.0, 0, 0]))


def test_graph_symmetry_coloring_and_cross_layer_edges():
    points = torch.tensor([[[0.0, 0, 0], [10.0, 0, 0], [0.0, 0, 120], [500.0, 0, 0]]])
    active = torch.ones(1, 4, dtype=torch.bool)
    graph = conflict_graph(points, torch.zeros_like(points), active, horizontal_radius=20.0,
                           detection=100.0, speed_slack=0.0)
    assert torch.equal(graph.adjacency, graph.adjacency.transpose(-1, -2))
    assert graph.existing[0, 0, 1] and graph.cross_layer[0, 0, 2]
    colors = greedy_colors(graph.adjacency)
    assert not (graph.adjacency & (colors.unsqueeze(-1) == colors.unsqueeze(-2))).any()
    assert connected_components(graph.adjacency).tolist() == [[0, 0, 0, 3]]


def test_speed_admm_audits_solved_and_impossible_pairs():
    points = torch.tensor([[[-210.0, 0], [0, -240.0]], [[-60.0, 0], [60.0, 0]]])
    directions = torch.tensor([[[1.0, 0], [0, 1.0]], [[1.0, 0], [-1.0, 0]]])
    speed = torch.full((2, 2), 12.0, requires_grad=True)
    active = torch.ones_like(speed, dtype=torch.bool)
    edges = torch.tensor([[[False, True], [True, False]]]).expand(2, -1, -1)
    bounds = dict(minimum_speed=4.0, maximum_speed=20.0, horizon=40.0, radius=50.0)
    assert not speed_admm(points, directions, speed, active, edges, iterations=0, **bounds).feasible.any()
    result = speed_admm(points, directions, speed, active, edges, **bounds)
    assert result.feasible.tolist() == [True, False]
    result.speed.square().sum().backward()
    assert torch.isfinite(speed.grad).all()


def test_altitude_verifier_keeps_neighbor_in_requested_layer():
    position = torch.tensor([[[-300.0, 0, 6000], [0, -300.0, 6000], [-300.0, 0, 6091.44]]],
                            dtype=torch.float64)
    horizontal_velocity = torch.tensor([[[10.0, 0], [0, 10], [10, 0]]], dtype=position.dtype)
    proposal = torch.tensor([[91.44, 0, 0]], dtype=position.dtype, requires_grad=True)
    bounds = dict(minimum_altitude=5900, maximum_altitude=6200, horizontal_radius=50)
    original_pair = torch.tensor([[True, True, False]])
    all_aircraft = torch.ones_like(original_pair)
    assert altitude_admm(position, horizontal_velocity, proposal, original_pair, iterations=0, **bounds).feasible
    assert not altitude_admm(position, horizontal_velocity, proposal, all_aircraft, iterations=0, **bounds).feasible
    result = altitude_admm(position, horizontal_velocity, proposal, all_aircraft, iterations=5, **bounds)
    assert result.minimum_clearance > -91.44 + 1e-5
    result.offset.square().sum().backward()
    assert torch.isfinite(proposal.grad).all()


def test_forbidden_speed_interval_agrees_with_direct_continuous_audit():
    rng = torch.Generator().manual_seed(25)
    position = torch.randn((1200, 3), dtype=torch.float64, generator=rng) * 120
    angle = torch.rand(1200, dtype=position.dtype, generator=rng) * (2 * torch.pi)
    heading = torch.stack((angle.cos(), angle.sin()), dim=-1)
    other = torch.randn((1200, 3), dtype=position.dtype, generator=rng) * position.new_tensor([8, 8, 1])
    speed = torch.linspace(5.001, 19.999, 401, dtype=position.dtype)
    lo, hi, exists = speed_forbidden_interval(
        position, heading, other[:, :2], -other[:, 2], lower=5.0, upper=20.0,
        horizontal_radius=50, vertical_radius=91.44, horizon=80,
    )
    horizontal = speed[None, :, None] * heading[:, None, :]
    ego = torch.cat((horizontal, torch.zeros_like(horizontal[..., :1])), dim=-1)
    _, _, audit = cylinder_interval(position[:, None, :], ego - other[:, None, :], 50, 91.44, 80)
    predicted = exists[:, None] & (speed > lo[:, None]) & (speed < hi[:, None])
    assert torch.equal(predicted, audit)


def test_forbidden_speed_initial_tangency_and_parallel_grazing():
    position = torch.tensor([[-50.0, 0, 0], [50.0, 0, 0], [-200.0, 50.0, 0]], dtype=torch.float64)
    heading = position.new_tensor([[1, 0]])
    other = position.new_tensor([[10, 0]])
    lo, hi, exists = speed_forbidden_interval(
        position, heading, other, position[:, 2], lower=5.0, upper=20.0,
        horizontal_radius=50, vertical_radius=91.44, horizon=80,
    )
    assert exists.tolist() == [True, True, False]
    assert lo.tolist() == [10, 5, 0]
    assert hi.tolist() == [20, 10, 0]


def test_colored_altitude_ties_resolve_interleaved_opposing_lanes():
    position = torch.tensor([[[-300.0, 0, 6000], [300, 40, 6000], [-300, 80, 6000], [300, 120, 6000]]])
    velocity = torch.tensor([[[10.0, 0], [-10, 0], [10, 0], [-10, 0]]])
    proposal = torch.zeros((1, 4))
    active = torch.ones((1, 4), dtype=torch.bool)
    bounds = dict(minimum_altitude=5900, maximum_altitude=6100, horizontal_radius=50, iterations=10)
    by_index = altitude_admm(position, velocity, proposal, active, **bounds)
    by_color = altitude_admm(position, velocity, proposal, active, colored_ties=True, **bounds)
    assert not by_index.feasible
    assert by_color.feasible


def test_heading_guard_keeps_isolated_aircraft_turn_during_a_conflict():
    position = torch.tensor([[[-12_000.0, 0, 182.88], [12_000.0, 0, 182.88], [0, 30_000.0, 182.88]]])
    direction = torch.tensor([[[1.0, 0], [-1, 0], [1, 0]]])
    speed = torch.full((1, 3), 180.0)
    active = torch.ones_like(speed, dtype=torch.bool)
    state = PhysicalState(position, direction, speed, torch.zeros_like(speed), speed, speed, position[..., 2])
    command = torch.tensor([[0.5, -0.5, 0.8]])
    result = _protect_heading(state, speed, command, active)
    torch.testing.assert_close(result, torch.tensor([[0.0, 0.0, 0.8]]))


def test_unresolvable_component_does_not_cancel_a_separate_feasible_plan():
    position = torch.tensor([[[-1000.0, 0, 182.88], [1000, 0, 182.88],
                              [-12000, 70000, 182.88], [12000, 70000, 182.88]]])
    direction = torch.tensor([[[1.0, 0], [-1, 0], [1, 0], [-1, 0]]])
    speed = torch.full((1, 4), 180.0)
    active = torch.ones_like(speed, dtype=torch.bool)
    state = PhysicalState(position, direction, speed, torch.zeros_like(speed), speed, speed, position[..., 2])
    actions = torch.zeros((1, 4, 7))
    adjacency = torch.zeros((1, 4, 4), dtype=torch.bool)
    _, scene_feasible = protected_command(actions, state.tensors(), adjacency, active, None, 2, 10)
    assert not scene_feasible.any()
    controls, feasible = protected_command(actions, state.tensors(), adjacency, active, None, 2, 10, by_component=True)
    assert feasible.tolist() == [[False, False, True, True]]
    assert (controls[0, :2] == 0).all()
    altitude_offsets = controls[0, 2:, 1] * 91.44
    assert abs(altitude_offsets[0] - altitude_offsets[1]) >= 91.44


def test_mixed_fleet_pads_variable_sizes_and_preserves_fixed_evaluation_size():
    rng = torch.Generator().manual_seed(9)
    mixed = sample_routes("mixed", 96, 30, 41.0, -92.5, 150.0, rng, "cpu")
    count = mixed.active.sum(dim=-1)
    assert count.amin() >= 6 and count.amax() <= 30
    assert count.unique().numel() > 10
    assert torch.equal(mixed.active, torch.arange(30) < count.unsqueeze(-1))
    fixed = sample_routes("crossing6", 3, 30, 41.0, -92.5, 150.0, rng, "cpu")
    assert fixed.active.all()


def test_heading_guard_checks_the_planned_altitude_envelope():
    position = torch.tensor([[[-12000.0, 0, 91.44], [12000, 0, 182.88]]])
    direction = torch.tensor([[[1.0, 0], [-1, 0]]])
    speed = torch.full((1, 2), 180.0)
    active = torch.ones_like(speed, dtype=torch.bool)
    vertical = torch.zeros_like(speed)
    state = PhysicalState(position, direction, speed, vertical, speed, speed, position[..., 2])
    heading = torch.tensor([[0.4, 0.5]])
    hold = _protect_heading(state, speed, heading, active, altitude_command=torch.zeros_like(speed))
    torch.testing.assert_close(hold, heading)
    converge = _protect_heading(state, speed, heading, active, altitude_command=torch.tensor([[0.1, 0.0]]))
    assert (converge == 0).all()


def test_directional_guard_keeps_isolated_and_widening_turns():
    point = torch.tensor([[[-10000.0, 0, 182.88], [10000, 2500, 182.88], [-11000, 75000, 182.88]]])
    direction = torch.tensor([[[1.0, 0.0], [-1, 0], [1, 0]]])
    speed = torch.full((1, 3), 180.0)
    zero = torch.zeros_like(speed)
    active = torch.ones_like(speed, dtype=torch.bool)
    state = PhysicalState(point, direction, speed, zero, speed, speed, point[..., 2])
    adjacency = torch.tensor([[[False, True, False], [True, False, False], [False, False, False]]])
    for sign in (1.0, -1.0):
        heading = torch.tensor([[sign, 0, -1.0]])
        output = _directional_heading(state, speed, heading, zero, adjacency, active)
        assert output[0, 0] == max(sign, 0)
        assert output[0, 2] == -1

    policy = SimpleNamespace(logits=torch.zeros(1, 3, 4), heading=zero.clone().requires_grad_())
    node = torch.zeros(1, 3, 24)
    node[..., 6:7] = 1
    node[..., 8] = torch.tensor([0.0, 1.0, 1.0])
    graph = (node, None, adjacency, active)
    for sign in (1.0, -1.0):
        node[0, 0, 5] = 0.176 * sign
        guidance = _navigation_loss(policy, graph, state.tensors(), 0.35)
        baseline = _navigation_loss(policy, graph, state.tensors(), 0.0)
        gradient, = torch.autograd.grad(guidance - baseline, policy.heading)
        if sign > 0:
            assert gradient[0, 0] < 0
        else:
            assert gradient[0, 0] == 0


def test_discrete_altitude_search_obeys_component_layer_and_time_constraints():
    position = torch.tensor([[[-10000.0, 0, 0], [10000, 0, 0], [0, -10000, 0]]])
    horizontal = torch.tensor([[[180.0, 0], [-180, 0], [0, 180]]])
    active = torch.ones(1, 3, dtype=torch.bool)
    for altitude, feasible in ((0.0, False), (91.44, True)):
        position[..., 2] = altitude
        overlap, allowed = _altitude_options(position, horizontal, position[..., 2], active)
        assert overlap.sum() == 6
        assignment, _ = _component_plan(allowed[0].tolist(), [0, 1, 2])
        assert (assignment is not None) == feasible
        if feasible:
            assert set(assignment.values()) == {0, 1, 2}
    position[..., :2] /= 5
    _, allowed = _altitude_options(position, horizontal, position[..., 2], active)
    assignment, _ = _component_plan(allowed[0].tolist(), [0, 1, 2])
    assert assignment is None
    valid = torch.ones((2, 2, 4, 4), dtype=torch.bool)
    assignment, _ = _component_plan(valid.tolist(), [0, 1], choices=[[3], [2]])
    assert assignment == {0: 3, 1: 2}


def test_vertical_replay_rejects_an_instantaneous_reversal_under_separation():
    position = torch.tensor([[[0.0, 0.0, 180.0], [1000.0, 0.0, 55.0]]])
    horizontal = torch.zeros(1, 2, 2)
    selected = torch.tensor([[90.0, 150.0]])
    active = torch.ones(1, 2, dtype=torch.bool)
    rates = torch.tensor([[-7.62, 7.62]])
    _, ramp = _altitude_options(position, horizontal, selected, active)
    _, inertia = _altitude_options(position, horizontal, selected, active, vertical_speed=rates)
    assert ramp[0, 0, 1, 2, 1]
    assert not inertia[0, 0, 1, 2, 1]


def test_lookahead_risk_checks_vertical_separation_at_horizontal_entry():
    position = torch.tensor([[[-5000.0, 0.0, 170.0], [5000.0, 0.0, 120.0]]])
    direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    ground_speed = torch.full((1, 2), 180.0)
    state = PhysicalState(position, direction, ground_speed, torch.tensor([[2.0, 0.0]]),
                          ground_speed, ground_speed, torch.tensor([[250.0, 120.0]]))
    active = torch.ones(1, 2, dtype=torch.bool)
    action = torch.zeros(1, 2, 3, requires_grad=True)
    cpa = lookahead_risk(state.tensors(), active, action, dense=True)
    interval = lookahead_risk(state.tensors(), active, action, dense=True, overlap=True)
    assert (interval > cpa + 0.5).all()
    gradient, = torch.autograd.grad(interval.sum(), action)
    assert torch.isfinite(gradient).all()
    assert gradient[0, 0, 0].abs() > 0
    active[:, 1] = False
    assert lookahead_risk(state.tensors(), active, overlap=True).count_nonzero() == 0


def test_adaptive_altitude_rounds_only_apply_to_triangle_components():
    p = torch.tensor([[[-1000.0, 0, 182.88], [1000, 0, 182.88], [0, 2000, 182.88],
                      [-12000, 65000, 182.88], [12000, 65000, 182.88]]])
    v = torch.tensor([[[1.0, 0], [-1, 0], [0, -1], [180, 0], [-180, 0]]])
    active = torch.ones(1, 5, dtype=torch.bool)
    action = torch.zeros(1, 5)
    params = dict(minimum_altitude=0.0, maximum_altitude=304.8, iterations=2)
    base = altitude_admm(p, v, action, active, **params)
    adaptive = altitude_admm(p, v, action, active, extra_rounds=2, **params)
    assert adaptive.adaptive_nodes.tolist() == [[True, True, True, False, False]]
    torch.testing.assert_close(adaptive.offset[:, 3:], base.offset[:, 3:])


def test_mixture_proportions_and_lookahead_reward_mask():
    rng = torch.Generator().manual_seed(621)
    traffic = sample_routes("full_mixture", 4096, 20, 41.0, -92.5, 150.0, rng, "cpu")
    proportions = torch.bincount(traffic.category, minlength=3) / 4096
    torch.testing.assert_close(proportions, torch.tensor([0.4, 0.3, 0.3]), atol=0.025, rtol=0)
    assert traffic.yaw_deg[traffic.category == 2].abs().min() >= 1
    assert traffic.yaw_deg[traffic.category != 2].abs().max() == 0

    p = torch.tensor([[[-9000.0, 0, 182.88], [9000, 3000, 182.88], [500, 500, 182.88]]])
    d = torch.tensor([[[1.0, 0], [-1, 0], [1, 0]]])
    speed = torch.full((1, 3), 180.0)
    active = torch.tensor([[True, True, False]])
    state = PhysicalState(p, d, speed, torch.zeros_like(speed), speed, speed, p[..., 2])
    action = torch.zeros((1, 3, 3), requires_grad=True)
    risk = lookahead_risk(state.tensors(), active, action)
    assert risk[0, 0] > 0.8 and risk[0, 2] == 0
    risk.sum().backward()
    assert torch.isfinite(action.grad).all()


def test_scheduled_mixture_keeps_only_lane_leaders_at_time_zero():
    rng = torch.Generator().manual_seed(62)
    traffic = sample_routes("full_mixture", 64, 20, 41.0, -92.5, 150.0, rng, "cpu",
                            timed_departures=True)
    initial = (traffic.departure_seconds == 0) & traffic.active
    delayed = (traffic.departure_seconds > 0) & traffic.active
    assert (initial.sum(dim=-1) >= 2).all()
    assert (initial.sum(dim=-1) <= 8).all()
    assert (traffic.departure_seconds[delayed] >= 48).all()
    assert delayed.any()


def test_dense_risk_keeps_signal_from_a_second_conflicting_neighbor():
    p = torch.tensor([[[-9000.0, 0, 180.0], [9000, 1800, 180.0], [9000, -3800, 180.0]]])
    direction = torch.tensor([[[1.0, 0], [-1, 0], [-1, 0]]])
    speed = torch.full((1, 3), 180.0)
    active = torch.ones_like(speed, dtype=torch.bool)
    state = PhysicalState(p, direction, speed, torch.zeros_like(speed), speed, speed, p[..., 2])
    action = torch.zeros((1, 3, 3), requires_grad=True)
    for dense in (False, True):
        risk = lookahead_risk(state.tensors(), active, action, dense=dense)[0, 0]
        gradient, = torch.autograd.grad(risk, action)
        assert torch.isfinite(gradient).all()
        if dense:
            assert gradient[0, 2, 2].abs() > 1e-4
        else:
            assert gradient[0, 2, 2] == 0


def test_native_vertical_boundary_detects_a_true_shortfall_without_flagging_equal_layers():
    levels = torch.tensor([[6096., 6187.439998], [6096., 6187.44]], dtype=torch.float64)
    difference = levels[:, 0] - levels[:, 1]
    relative = torch.stack((torch.full_like(difference, 4998.8), torch.zeros_like(difference), difference), dim=-1)
    velocity = torch.zeros_like(relative)
    _, _, previous = cylinder_interval(relative, velocity, 5000., 91.44 - 1e-4, 0.05)
    _, _, matched = cylinder_interval(relative, velocity, 5000., native_vertical_radius(levels, 91.44)[:, 0, 1], 0.05)
    assert previous.tolist() == [False, False]
    assert matched.tolist() == [True, False]


def test_plan_b_event_checks_preserve_departure_time(monkeypatch):
    rl_gpu = pytest.importorskip("bluesky.rl_gpu")
    from envs.bluesky_plan_b import GeoTorchBlueSky

    config = rl_gpu.TorchVecEnvConfig(num_envs=1, max_aircraft=20, sim_dt=0.05, control_dt=6.0,
                                      device="cpu", dtype=torch.float64, seed=100)
    with pytest.raises(ValueError, match="divide the physics substeps"):
        GeoTorchBlueSky(config, event_checks_per_decision=7)
    env = GeoTorchBlueSky(config, family="full_mixture", timed_departures=True, event_checks_per_decision=3)
    env.reset()
    env.state.active[0, 1] = False
    env.pending[0, 1] = True
    env.departures[0, 1] = 2.0
    snapshots = []

    def record_events(start, end, seconds, route):
        snapshots.append((seconds, bool(start.active[0, 1])))
        fault = torch.zeros_like(start.active)
        return fault, fault, fault

    monkeypatch.setattr(env, "_events", record_events)
    env.step(torch.zeros(1, 20, 3))
    assert snapshots == [(2.0, False)] * 3
    assert env.state.active[0, 1] and not env.pending[0, 1]


def test_expected_mode_risk_matches_fixed_modes_and_scores_an_unselected_climb():
    position = torch.tensor([[[-6500.0, 0.0, 0.0], [6500.0, 0.0, 0.0], [0.0, 5000.0, 30.0]]])
    direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]]])
    speed = torch.full((1, 3), 140.0)
    active = torch.tensor([[True, True, False]])
    state = PhysicalState(position, direction, speed, torch.zeros_like(speed), speed, speed, position[..., 2])
    control = torch.tensor([[[0.1, 0.9, -0.4], [-0.3, 0.0, 0.2], [0.5, 0.5, 0.5]]], requires_grad=True)
    hard = torch.nn.functional.one_hot(torch.tensor([[2, 1, 0]]), 4).float()
    direct = lookahead_risk(state.tensors(), active, hard[..., 1:] * control)
    averaged = expected_mode_risk(state.tensors(), active, hard, control)
    torch.testing.assert_close(averaged, direct)

    logits = torch.tensor([[[3.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]],
                          requires_grad=True)
    risk = expected_mode_risk(state.tensors(), active, logits.softmax(-1), control)
    route_gradient, action_gradient = torch.autograd.grad(risk.sum(), (logits, control))
    assert torch.isfinite(route_gradient).all() and torch.isfinite(action_gradient).all()
    assert route_gradient[0, 0, 2] < 0 and action_gradient[0, 0, 1] < 0
    assert risk[0, 2] == 0 and route_gradient[0, 2].count_nonzero() == 0


def test_delayed_consensus_transmits_once_per_edge_per_tick_without_amplifying_delivery():
    reference = torch.tensor([[2.0, 4.0]])
    edge = torch.tensor([[[False, True], [False, False]]])
    active = torch.tensor([[True, True]])
    live = torch.tensor([True])

    def project(proposal, _responsibility, _lower, _upper):
        return torch.zeros_like(proposal)

    for colored in (False, True):
        exchange = DelayedPairExchange(0.0, 70111, 1, "cpu", delay=2)
        for tick in range(4):
            exchange.begin_step(tick, active, live)
            layer = exchange.layer(("primary", "speed"))
            action, dual, residual = _consensus_updates(
                reference, 0.0, 10.0, edge, project, iterations=5, rho=0.5, mobility=None,
                warm_dual=None, exchange=layer, colored_updates=colored,
            )
            assert torch.isfinite(action).all() and torch.isfinite(dual).all() and torch.isfinite(residual).all()
        report, = exchange.report()
        # Exactly one packet attempt per active edge per tick (4 ticks -> 4 attempts, not 4*5 or 4*5*2).
        assert report["attempted_pair_exchanges"] == 4
        assert report["delivered_pair_exchanges"] == 2
        assert report["in_flight_pair_exchanges"] == 2
        assert report["used_delayed_pair_states"] == 2
        # Local dual was updated on the final tick rather than staying stuck at zero.
        assert dual[edge].abs().max() > 0


def test_altitude_admm_with_vertical_inertia_detects_reversing_overshoot():
    position = torch.tensor([[[0.0, 0.0, 100.0], [500.0, 0.0, 0.0]]], dtype=torch.float64)
    velocity = torch.tensor([[[10.0, 0.0], [-10.0, 0.0]]], dtype=torch.float64)
    proposal = torch.zeros((1, 2), dtype=torch.float64, requires_grad=True)
    active = torch.ones((1, 2), dtype=torch.bool)
    bounds = dict(minimum_altitude=0.0, maximum_altitude=304.8, horizontal_radius=5000.0, iterations=0)
    # Without vertical inertia, 100 m initial gap >= 91.44 m looks feasible at K=0.
    no_inertia = altitude_admm(position, velocity, proposal, active, **bounds)
    assert no_inertia.feasible.item()
    # With upper aircraft descending at -7.62 m/s, 19.05 m braking overshoot breaches 91.44 m.
    descending = torch.tensor([[-7.62, 0.0]], dtype=torch.float64)
    with_inertia = altitude_admm(position, velocity, proposal, active, vertical_speed=descending, **bounds)
    assert not with_inertia.feasible.item()
    # K=2 gradients through inertia-aware altitude_admm remain finite.
    solved = altitude_admm(position, velocity, proposal, active, vertical_speed=descending,
                           minimum_altitude=0.0, maximum_altitude=304.8, horizontal_radius=5000.0, iterations=2)
    solved.offset.square().sum().backward()
    assert torch.isfinite(proposal.grad).all()


def test_protected_command_marks_discrete_layer_search_resolutions_feasible():
    # Two aircraft colliding on the same altitude where speed-only fails and ADMM K=0 leaves conflict unresolved,
    # while batched_layer_search resolves it cleanly via vertical layer separation.
    position = torch.tensor([[[-6000.0, 0.0, 182.88], [6000.0, 0.0, 182.88]]])
    direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    speed = torch.full((1, 2), 180.0)
    state = PhysicalState(position, direction, speed, torch.zeros_like(speed), speed, speed, position[..., 2])
    active = torch.ones((1, 2), dtype=torch.bool)
    adjacency = ~torch.eye(2, dtype=torch.bool).unsqueeze(0)
    actions = torch.zeros((1, 2, 7))
    _, admm_only_feasible = protected_command(actions, state.tensors(), adjacency, active, None, 0, 0)
    assert not admm_only_feasible.any()
    controls, resolved_feasible = protected_command(
        actions, state.tensors(), adjacency, active, None, 0, 0,
        batched_layer_search=True, batched_layer_margin=6.0, early_layer_search=True, exact_layer_forecast=True,
    )
    assert resolved_feasible.all()
    assert (controls[0, 0, 1] - controls[0, 1, 1]).abs() >= 0.99


def test_coordination_loss_trains_equivariant_admm_heads_without_nans_on_clear_worlds():
    # World 0 has a live conflict; World 1 is completely separated (minimum_clearance == +inf).
    position = torch.tensor([
        [[-6000.0, 0.0, 30.0], [6000.0, 2200.0, 30.0], [0.0, -3500.0, 80.0]],
        [[-40000.0, 0.0, 0.0], [40000.0, 40000.0, 300.0], [0.0, -40000.0, 180.0]],
    ])
    direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]]] * 2)
    speed = torch.full((2, 3), 180.0)
    active = torch.ones((2, 3), dtype=torch.bool)
    adjacency = torch.stack((~torch.eye(3, dtype=torch.bool), torch.zeros(3, 3, dtype=torch.bool)))
    graph = torch.randn((2, 3, 24)), torch.randn((2, 3, 3, 18)), adjacency, active
    physical = PhysicalState(position, direction, speed, torch.zeros_like(speed), speed, speed, position[..., 2])
    actor = Actor(width=16, equivariant_actor=True)
    policy = actor(*graph, deterministic=True, detach_coordination=True)
    loss = coordination_loss(
        encode_action(policy)[..., 4:], physical.tensors(), adjacency, active,
        policy.consensus_inputs, 2, 2, vertical_margin=6.0,
    )
    assert torch.isfinite(loss)
    loss.backward()
    for head in (actor.consensus, actor.altitude_consensus, actor.willingness):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    assert any(p.grad.abs().max() > 0 for head in (actor.consensus, actor.altitude_consensus, actor.willingness)
               for p in head.parameters())
    assert all(p.grad is None for head in (actor.router, actor.speed, actor.altitude, actor.heading, actor.encoder)
               for p in head.parameters())


def test_decentralized_gap_mpc_breaks_symmetry_preserves_yaw_and_checks_inertia():
    # (1) Symmetric equal-altitude head-on conflict separates cleanly without communication.
    position = torch.tensor([[[-6000.0, 0.0, 180.0], [6000.0, 0.0, 180.0]]])
    direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    speed = torch.full((1, 2), 180.0)
    active = torch.ones((1, 2), dtype=torch.bool)
    proposal = torch.zeros((1, 2, 3))
    state = (position, direction, speed, torch.zeros_like(speed), speed, speed, position[..., 2])
    commands, hold_contacts, planned_contacts = plan_gap_maneuver(state, active, proposal)
    assert hold_contacts.item() == 1 and planned_contacts.item() == 0
    assert commands[0, 0, 1] < 0 and commands[0, 1, 1] > 0

    # (2) Changing aircraft 1's private proposal never changes aircraft 0's chosen command (true decentralization).
    alt_proposal = proposal.clone()
    alt_proposal[0, 1] = torch.tensor([-0.9, 0.0, 0.8])
    alt_commands, _, _ = plan_gap_maneuver(state, active, alt_proposal)
    torch.testing.assert_close(commands[0, 0], alt_commands[0, 0], rtol=0.0, atol=0.0)

    # (3) Conflict-free off-route aircraft keeps safe pure heading-recovery proposal instead of holding.
    clear_pos = torch.tensor([[[-40000.0, 0.0, 180.0], [40000.0, 40000.0, 180.0]]])
    yaw_proposal = torch.tensor([[[0.0, 0.0, -0.8], [0.0, 0.0, 0.0]]])
    clear_state = (clear_pos, *state[1:])
    yaw_cmd, hold_c, plan_c = plan_gap_maneuver(clear_state, active, yaw_proposal)
    assert hold_c.item() == plan_c.item() == 0
    torch.testing.assert_close(yaw_cmd[0, 0], yaw_proposal[0, 0])

    nodes = torch.zeros(1, 2, 24)
    angle = torch.tensor([[-20.0, 20.0]]).deg2rad()
    nodes[..., 5] = angle.sin()
    nodes[..., 6] = angle.cos()
    nodes[..., CROSS_TRACK_NODE_FEATURE] = torch.tensor([[-0.9, 0.9]])
    previous = torch.tensor([[-0.89, 0.89]])
    heading = corridor_recovery_heading(nodes, previous, 6.0)
    torch.testing.assert_close(heading, torch.tensor([[-1.0, 1.0]]))
    torch.testing.assert_close(corridor_recovery_heading(nodes, None, 6.0), torch.zeros_like(heading))
    torch.testing.assert_close(corridor_recovery_heading(nodes, previous * 2, 6.0), torch.zeros_like(heading))
    nodes[0, 1, 8] = 1.0  # LNAV remains in control if engaged.
    heading = corridor_recovery_heading(nodes, previous, 6.0)
    torch.testing.assert_close(heading, torch.tensor([[-1.0, 0.0]]))
    local, before, after = plan_gap_maneuver(clear_state, active, proposal, route_heading=heading)
    assert before.item() == after.item() == 0
    torch.testing.assert_close(local[..., 2], heading)
    local_conflict, _, _ = plan_gap_maneuver(state, active, proposal, route_heading=heading)
    torch.testing.assert_close(local_conflict, commands)

    # (4) Accelerated vertical inertia contact is detected even when linear forecast would miss it.
    trap_pos = torch.tensor([[[0.0, 0.0, 103.8628], [1000.0, 0.0, 201.0156]]])
    trap_vs = torch.tensor([[0.0, -7.62]])
    trap_sel = torch.tensor([[30.435, 185.341]])
    trap_state = (trap_pos, direction, speed, trap_vs, speed, speed, trap_sel)
    _, trap_hold, _ = plan_gap_maneuver(trap_state, active, proposal)
    assert trap_hold.item() == 1


def test_exp6_one_step_config_verification_tolerates_legacy_configs(tmp_path):
    from eval.bluesky_paper_exp6 import _verify_one_step_control

    base_cfg = {"plan": "b", "return_window": 24, "multi_step_return": True, "output": "a", "decisions": 2200,
                "target_episodes": 0, "target_updates": 20000}
    new_cfg = {**base_cfg, "multi_step_return": False, "output": "b", "decisions": 1523, "target_updates": 0,
               "admm_communication_period": None, "admm_gap_policy": "hold"}
    p_ckpt, o_ckpt = tmp_path / "primary.pt", tmp_path / "one_step.pt"
    torch.save({"updates": 15000, "decisions": 1523, "training_plan": "b", "tag": "p"}, p_ckpt)
    torch.save({"updates": 15000, "decisions": 1523, "training_plan": "b", "tag": "o"}, o_ckpt)
    c_cfg, s_cfg = tmp_path / "control.json", tmp_path / "one.json"
    c_cfg.write_text(json.dumps(base_cfg))
    s_cfg.write_text(json.dumps(new_cfg))
    args = SimpleNamespace(checkpoint=p_ckpt, one_step_checkpoint=o_ckpt, control_config=c_cfg, one_step_config=s_cfg)
    verified = _verify_one_step_control(args)
    assert verified["updates"] == 15000 and verified["decisions"] == 1523


def test_gap_phase_replay_and_multistep_route_projectors_by_phase():
    from train.td3 import mirror_replay_batch, project_critic_action

    def make_step(step_idx, interval):
        nodes = torch.zeros(1, 2, 24)
        edges = torch.zeros(1, 2, 2, 18)
        adj = torch.zeros(1, 2, 2, dtype=torch.bool)
        active = torch.ones(1, 2, dtype=torch.bool)
        graph = (nodes, edges, adj, active)
        phys = (
            torch.zeros(1, 2, 3), torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]]),
            torch.full((1, 2), 180.0), torch.zeros(1, 2),
            torch.full((1, 2), 180.0), torch.full((1, 2), 180.0), torch.zeros(1, 2),
        )
        action = torch.zeros(1, 2, 7)
        action[..., 0] = 1.0
        reward = torch.full((1, 2), float(step_idx + 1))
        terminal = torch.zeros(1, 2, dtype=torch.bool)
        teacher = torch.zeros(1, 2, 3)
        mask = torch.zeros(1, 2, dtype=torch.bool)
        cat = torch.zeros(1, dtype=torch.long)
        cur_gap = step_idx % interval != 0
        nxt_gap = (step_idx + 1) % interval != 0
        gap_phase = torch.tensor([[cur_gap, nxt_gap]], dtype=torch.bool)
        return Rollout(graph, action, reward, graph, terminal, teacher, mask, phys, cat,
                       next_physical=phys, gap_phase=gap_phase)

    # Interval = 3 (18 s cadence) with 2-step window: step 0 is ADMM (False), bootstrap step 2 is gap (True).
    window = MultiStepReturns(2, 0.99, aggregate=True)
    assert window.append(make_step(0, 3)) is None
    out0 = window.append(make_step(1, 3))
    assert out0.gap_phase.tolist() == [[False, True]]
    out1 = window.append(make_step(2, 3))
    assert out1.gap_phase.tolist() == [[True, False]]

    replay = DeviceReplay(4, "cpu", 7, successor_geometry=True, gap_labels=True)
    replay.append(out0)
    replay.append(out1)
    batch = mirror_replay_batch(replay._take(torch.tensor([0, 1])))
    assert batch.gap_phase.tolist() == [[False, True], [True, False], [False, True], [True, False]]

    admm_seen, gap_seen = [], []

    def fake_admm(proposal, physical, adjacency, active, consensus):
        admm_seen.append(proposal.shape[0])
        return torch.full_like(proposal[..., 4:], 0.5), active

    def fake_gap(proposal, physical, adjacency, active):
        gap_seen.append(proposal.shape[0])
        return torch.full_like(proposal[..., 4:], -0.5)

    actor = Actor(width=32, equivariant_actor=True)
    policy = actor(*batch.graph)
    proposal = encode_action(policy)
    cur_exec = project_critic_action(fake_admm, policy, proposal, batch.graph, batch.physical, None,
                                     gap_projector=fake_gap, is_gap=batch.gap_phase[:, 0])
    nxt_exec = project_critic_action(fake_admm, policy, proposal, batch.next_graph, batch.next_physical, None,
                                     gap_projector=fake_gap, is_gap=batch.gap_phase[:, 1])
    assert admm_seen == [2, 2] and gap_seen == [2, 2]
    torch.testing.assert_close(cur_exec[[0, 2], :, 4:], torch.full((2, 2, 3), 0.5))
    torch.testing.assert_close(cur_exec[[1, 3], :, 4:], torch.full((2, 2, 3), -0.5))
    torch.testing.assert_close(nxt_exec[[0, 2], :, 4:], torch.full((2, 2, 3), -0.5))
    torch.testing.assert_close(nxt_exec[[1, 3], :, 4:], torch.full((2, 2, 3), 0.5))


@pytest.mark.parametrize("teacher_mode", ("default", "raw", "distill"))
def test_gap_mpc_rollout_keeps_rewards_and_scheduled_distillation_separate(tmp_path, monkeypatch, teacher_mode):
    class ClearEnv:
        def __init__(self):
            self.category = torch.tensor([1, 2], dtype=torch.long)
            self.executed = []
            pos = torch.tensor([
                [[0.0, 0.0, 0.0], [30000.0, 8000.0, 182.88]],
                [[0.0, 0.0, 0.0], [30000.0, 8000.0, 182.88]],
            ])
            direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]], [[1.0, 0.0], [-1.0, 0.0]]])
            speed = torch.full((2, 2), 180.0)
            zero = torch.zeros(2, 2)
            self.physical = (pos, direction, speed, zero, speed, speed, pos[..., 2].clone())

        def _graph(self):
            nodes = torch.zeros(2, 2, 24)
            nodes[..., 6] = 1.0
            edges = torch.zeros(2, 2, 2, 18)
            adj = torch.zeros(2, 2, 2, dtype=torch.bool)
            active = torch.ones(2, 2, dtype=torch.bool)
            return nodes, edges, adj, active

        def reset(self):
            return self._graph()

        def step(self, executed):
            self.executed.append(executed.clone())
            done = torch.zeros(2, dtype=torch.bool)
            zero = torch.zeros(2, dtype=torch.long)
            info = {"arrivals": zero, "collisions": zero, "exits": zero, "timeouts": zero,
                    "category": self.category, "route_count": torch.tensor([2, 4])}
            return self._graph(), torch.ones(2, 2), done, info

    sampling = ["--unprotected-step-fraction", "0.25"]
    if teacher_mode != "default":
        sampling = ["--unprotected-rollout-fraction", "1.0"]
        if teacher_mode == "distill":
            sampling.append("--distill-unprotected-projection")

        def test_projection(action, physical, adjacency, active, consensus, **_kwargs):
            command = torch.zeros_like(action[..., 4:])
            command[..., 0] = -0.4
            feasible = active.clone()
            feasible[:, 1] = False
            return command, feasible

        monkeypatch.setattr(bluesky_td3, "protected_command", test_projection)

    args = bluesky_td3.build_parser().parse_args([
        "--plan", "b", "--device", "cpu", "--output", str(tmp_path / "run"),
        "--width", "32", "--envs", "2", "--aircraft", "2", "--decisions", "4",
        "--warmup", "2", "--batch", "2", "--inference-batch", "2", "--replay", "16",
        "--updates", "2", "--admm-k", "2", "--admm-communication-period", "12",
        "--admm-gap-policy", "mpc", "--executed-action-critic", "--projected-target-action",
        "--projected-actor-ste", "--projection-weight", "0.25", "--log-every", "2",
        "--detection-km", "20", "--geodesic-navigation", "--no-far-conflict-observation",
        "--no-selected-altitude-observation",
        "--cross-track-observation", *sampling,
    ])
    assert args.mpc_corridor_recovery is False
    args.output.mkdir(parents=True, exist_ok=True)
    learner = TD3(device="cpu", width=32, learning_rate=1e-4, projection_weight=0.25)
    # Bias actor strongly toward speed mode (mode 1) with non-zero speed so gap-MPC holds [0, 0, 0] on clear pairs.
    with torch.no_grad():
        learner.actor.router.weight.zero_()
        learner.actor.router.bias.copy_(torch.tensor([-5.0, 5.0, -5.0, -5.0]))
        learner.actor.speed.weight.zero_()
        learner.actor.speed.bias.copy_(torch.tensor([2.0, 0.0]))

    captured = []
    orig_append = DeviceReplay.append

    def spy_append(self, rollout):
        captured.append(rollout)
        return orig_append(self, rollout)

    monkeypatch.setattr(DeviceReplay, "append", spy_append)
    environment = ClearEnv()
    bluesky_td3._run(args, torch.device("cpu"), learner, environment)

    assert len(captured) == 4
    # Odd step indices (decision 2 and 4 -> captured[1], captured[3]) are MPC gap ticks on conflict-free aircraft:
    # teacher_mask (learned_projection) must be False and reward must stay unpenalized (1.0).
    for gap_idx in (1, 3):
        assert not captured[gap_idx].teacher_mask.any()
        assert captured[gap_idx].gap_phase[:, 0].all()
        torch.testing.assert_close(captured[gap_idx].reward, torch.ones_like(captured[gap_idx].reward))
    if teacher_mode != "default":
        for step, (rollout, command) in enumerate(zip(captured, environment.executed, strict=True)):
            assert rollout.unprotected.all()
            torch.testing.assert_close(rollout.action[..., 4:], command)
            torch.testing.assert_close(rollout.reward, torch.ones_like(rollout.reward))
            if step % 2 == 0 and teacher_mode == "distill":
                torch.testing.assert_close(rollout.teacher[..., 0], torch.full_like(rollout.teacher[..., 0], -0.4))
                assert not torch.equal(rollout.teacher, command)
                assert torch.equal(rollout.teacher_mask, torch.tensor([[True, False], [True, False]]))
            else:
                torch.testing.assert_close(rollout.teacher, command)
                assert not rollout.teacher_mask.any()
    metrics = json.loads((args.output / "metrics.jsonl").read_text().splitlines()[-1])
    if teacher_mode == "distill":
        assert metrics["sampled_unprotected_projection_labels"] > 0
    else:
        assert "sampled_unprotected_projection_labels" not in metrics


def test_critic_warmup_separate_actor_lr_raw_q_and_anchor_options():
    nodes = torch.zeros(2, 2, 24)
    nodes[0, 0, 8] = 0.0  # Off-route yaw aircraft (LNAV off, no conflict edges)
    nodes[0, 0, 5] = 0.34
    nodes[0, 0, 6] = 0.94
    edges = torch.zeros(2, 2, 2, 18)
    adj = torch.zeros(2, 2, 2, dtype=torch.bool)
    active = torch.ones(2, 2, dtype=torch.bool)
    graph = (nodes, edges, adj, active)
    phys = (
        torch.zeros(2, 2, 3), torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]] * 2),
        torch.full((2, 2), 180.0), torch.zeros(2, 2),
        torch.full((2, 2), 180.0), torch.full((2, 2), 180.0), torch.zeros(2, 2),
    )
    action = torch.zeros(2, 2, 7)
    action[..., 0] = 1.0
    batch = Rollout(
        graph, action, torch.ones(2, 2), graph, torch.zeros(2, 2, dtype=torch.bool),
        torch.zeros(2, 2, 3), torch.zeros(2, 2, dtype=torch.bool), phys,
        torch.tensor([2, 1], dtype=torch.long), next_physical=phys,
        gap_phase=torch.tensor([[False, True], [True, False]]),
    )
    ref_actor = Actor(width=32, equivariant_actor=True)
    with torch.no_grad():
        ref_actor.router.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 3.0]))
    learner = TD3(
        device="cpu", width=32, equivariant_actor=True,
        learning_rate=6e-4, actor_learning_rate=1.5e-4,
        critic_warmup_updates=2, raw_q_weight=0.25,
        anchor_state=ref_actor.state_dict(), anchor_weight=0.2,
        anchor_all_active=True, anchor_decay_updates=0,
    )
    assert learner.critic_optimizer.param_groups[0]["lr"] == 6e-4
    assert learner.actor_optimizer.param_groups[0]["lr"] == 1.5e-4
    assert learner.current_anchor_weight == 0.2

    actor_before = [p.clone() for p in learner.actor.parameters()]
    target_critic_before = [p.clone() for p in learner.target_critic.parameters()]

    def noop_admm(proposal, physical, adjacency, active_mask, consensus):
        return proposal[..., 4:], active_mask

    def noop_gap(proposal, physical, adjacency, active_mask):
        return torch.zeros_like(proposal[..., 4:])

    # Updates 1 and 2 are inside critic_warmup_updates=2: actor stays frozen, target_critic still Polyak-updates!
    _, a1 = learner.update(batch, target_projector=noop_admm, actor_projector=noop_admm, gap_projector=noop_gap)
    _, a2 = learner.update(batch, target_projector=noop_admm, actor_projector=noop_admm, gap_projector=noop_gap)
    assert a1 is None and a2 is None
    assert all(torch.equal(p, q) for p, q in zip(learner.actor.parameters(), actor_before, strict=True))
    assert any(not torch.equal(p, q) for p, q in zip(learner.target_critic.parameters(), target_critic_before, strict=True))

    # Updates 3 and 4 exceed warmup: update 4 performs actor step with raw_q_weight and constant anchor_all_active.
    _, a3 = learner.update(batch, target_projector=noop_admm, actor_projector=noop_admm, gap_projector=noop_gap)
    _, a4 = learner.update(batch, target_projector=noop_admm, actor_projector=noop_admm, gap_projector=noop_gap)
    assert a3 is None and a4 is not None and torch.isfinite(a4)
    assert learner.current_anchor_weight == 0.2
    assert any(not torch.equal(p, q) for p, q in zip(learner.actor.parameters(), actor_before, strict=True))


def test_raw_continuation_heads_use_episode_context_for_bootstrap_and_actor():
    learner = TD3(device="cpu", width=32, discount=0.5, raw_q_weight=0.25, condition_raw_critic=True)
    learners = (learner.critic, learner.target_critic, learner.raw_value_heads, learner.target_raw_value_heads)
    with torch.no_grad():
        for network in learners:
            for parameter in network.parameters():
                parameter.zero_()
        learner.critic.first.value[-1].bias.fill_(2.0)
        learner.critic.second.value[-1].bias.fill_(2.0)
        learner.initialize_raw_value_heads(None)
        assert all(head[-1].bias.item() == 2.0 for head in learner.raw_value_heads)
        learner.target_critic.first.value[-1].bias.fill_(10.0)
        learner.target_critic.second.value[-1].bias.fill_(10.0)
        for head in learner.target_raw_value_heads:
            head[-1].bias.fill_(6.0)

    active = torch.ones(2, 1, dtype=torch.bool)
    graph = (torch.zeros(2, 1, 24), torch.zeros(2, 1, 1, 18), torch.zeros(2, 1, 1, dtype=torch.bool), active)
    action = torch.zeros(2, 1, 7)
    batch = Rollout(graph, action, torch.zeros(2, 1), graph, ~active, action[..., 4:], ~active,
                    (), torch.zeros(2, dtype=torch.long), unprotected=torch.tensor([False, True]))

    def projector(proposal, physical, adjacency, active_mask, consensus):
        return torch.full_like(proposal[..., 4:], 0.5), active_mask

    bootstrap_actions = []

    def capture_target(_network, inputs, kwargs):
        assert torch.equal(kwargs["raw_airspaces"], batch.unprotected)
        bootstrap_actions.append(inputs[-1].detach().clone())

    learner.target_critic.register_forward_pre_hook(capture_target, with_kwargs=True)
    loss, actor_loss = learner.update(batch, target_projector=projector, actor_projector=projector)
    # Identical state/action pairs have matching online predictions but different future values.
    # For each critic the two Smooth L1 errors are 2.5 and 0.5, averaged across the batch.
    torch.testing.assert_close(loss, torch.tensor(3.0))
    assert actor_loss is None
    torch.testing.assert_close(bootstrap_actions[0][0, :, 4:], torch.full((1, 3), 0.5))
    assert not torch.all(bootstrap_actions[0][1, :, 4:] == 0.5)
    assert all(head[-1].bias.grad.abs().item() > 0 for head in learner.raw_value_heads)

    actor_value_heads = []

    def capture_actor_value(_network, _inputs, kwargs):
        if not next(learner.critic.first.parameters()).requires_grad:
            actor_value_heads.append(kwargs.get("raw_value_head"))

    learner.critic.first.register_forward_pre_hook(capture_actor_value, with_kwargs=True)
    _, actor_loss = learner.update(batch, target_projector=projector, actor_projector=projector)
    assert actor_loss is not None and torch.isfinite(actor_loss)
    assert actor_value_heads == [None, learner.raw_value_heads[0]]
    assert all(p.requires_grad for head in learner.raw_value_heads for p in head.parameters())


def test_admm_plans_rescale_warm_duals_by_rho_and_delayed_transport_preserves_unscaled_multipliers():
    # (1) Variable rho rescaling preserves canonical unscaled duals in _admm_plans and 0.0 mirror equivariance.
    position = torch.tensor([[[-6000.0, 0.0, 182.88], [6000.0, 1200.0, 182.88]]])
    direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    speed = torch.full((1, 2), 180.0)
    active = torch.ones((1, 2), dtype=torch.bool)
    adjacency = ~torch.eye(2, dtype=torch.bool).unsqueeze(0)
    state = PhysicalState(position, direction, speed, torch.zeros_like(speed), speed, speed, position[..., 2])
    proposal = torch.zeros((1, 2, 7))
    proposal[..., 0] = 1.0
    warm_dual = torch.zeros((1, 2, 2, 2))
    warm_dual[0, 0, 1] = torch.tensor([0.5, -0.5])
    warm_dual[0, 1, 0] = torch.tensor([-0.5, 0.5])
    alt_dual = torch.zeros((1, 2, 2, 2))
    alt_dual[0, 0, 1] = torch.tensor([2.0, -2.0])
    alt_dual[0, 1, 0] = torch.tensor([-2.0, 2.0])
    rho_a = torch.full((1, 2, 2), 16.0)
    rho_b = torch.full((1, 2, 2), 8.0)
    # Scaling warm_dual by 8/rho keeps initial unscaled multiplier rho * u = 8 * warm_dual invariant.
    cmd_scaled_16, _ = protected_command(proposal, state.tensors(), adjacency, active,
                                         (warm_dual, rho_a, None, alt_dual, rho_a), 1, 0)
    cmd_manual, _ = protected_command(proposal, state.tensors(), adjacency, active,
                                      (warm_dual * 0.5, rho_b, None, alt_dual * 0.5, rho_b), 1, 0)
    assert torch.isfinite(cmd_scaled_16).all() and torch.isfinite(cmd_manual).all()

    # (2) DelayedPairExchange with penalty=rho conserves unscaled multiplier rho * u across variable rho ticks.
    edge = torch.tensor([[[False, True], [False, False]]])
    live = torch.tensor([True])
    target = torch.tensor([[2.0, 4.0]], dtype=torch.float64)
    exchange = DelayedPairExchange(0.0, 61231, 1, "cpu", delay=2)
    for tick in range(3):
        exchange.begin_step(tick, active, live)
        if tick == 1:
            continue
        rho = 2.0 if tick == 0 else 4.0
        layer = exchange.layer(("primary", "speed"), penalty=rho)
        action, _, _ = _consensus_updates(target, -10.0, 10.0, edge, lambda p, *_: torch.zeros_like(p),
                                          2, rho, None, None, exchange=layer)
    torch.testing.assert_close(action, target * (-1.0 / 5.0))
    stats, = exchange.report()
    assert stats["attempted_pair_exchanges"] == 2 and stats["used_delayed_pair_states"] == 1


def test_window_terminal_events_and_zero_raw_q_conditioned_critic():
    # (1) MultiStepReturns with window_events=True propagates in-episode collisions without crossing resets.
    def make_step(event, terminal_flags, active_flags):
        active = torch.tensor([active_flags], dtype=torch.bool)
        graph = (torch.zeros(1, 2, 24), torch.zeros(1, 2, 2, 18), torch.zeros(1, 2, 2, dtype=torch.bool), active)
        return Rollout(graph, torch.zeros(1, 2, 7), torch.zeros(1, 2), graph,
                       torch.tensor([terminal_flags], dtype=torch.bool), torch.zeros(1, 2, 3),
                       torch.zeros(1, 2, dtype=torch.bool), (torch.zeros(1, 2),),
                       torch.zeros(1, dtype=torch.long), events=torch.tensor([event], dtype=torch.long))

    window = MultiStepReturns(3, 0.99, aggregate=True, window_events=True)
    assert window.append(make_step(0, [False, False], [True, True])) is None
    assert window.append(make_step(0, [False, False], [True, True])) is None
    # Step 2 has collision while original episode is still alive -> step 0 gets event 2.
    out0 = window.append(make_step(2, [True, True], [True, True]))
    assert out0.events.item() == 2

    # Episode ends at step 1 (arrival=1); restarted episode has collision=2 at step 2 -> step 0 must stay 1.
    window2 = MultiStepReturns(3, 0.99, aggregate=True, window_events=True)
    assert window2.append(make_step(0, [False, False], [True, True])) is None
    assert window2.append(make_step(1, [True, True], [True, True])) is None
    out_isolated = window2.append(make_step(2, [True, True], [True, True]))
    assert out_isolated.events.item() == 1

    # (2) condition_raw_critic=True with raw_q_weight=0.0 trains raw heads in Critic without raw Q in Actor.
    learner = TD3(device="cpu", width=32, discount=0.5, raw_q_weight=0.0, condition_raw_critic=True)
    active = torch.ones(2, 1, dtype=torch.bool)
    graph = (torch.zeros(2, 1, 24), torch.zeros(2, 1, 1, 18), torch.zeros(2, 1, 1, dtype=torch.bool), active)
    action = torch.zeros(2, 1, 7)
    batch = Rollout(graph, action, torch.ones(2, 1), graph, ~active, action[..., 4:], ~active,
                    (), torch.zeros(2, dtype=torch.long), unprotected=torch.tensor([False, True]))
    projector = lambda prop, *_: (torch.full_like(prop[..., 4:], 0.25), active)
    actor_heads_seen = []
    learner.critic.first.register_forward_pre_hook(
        lambda _m, _i, kw: actor_heads_seen.append(kw.get("raw_value_head"))
        if not next(learner.critic.first.parameters()).requires_grad else None,
        with_kwargs=True,
    )
    loss1, a1 = learner.update(batch, target_projector=projector, actor_projector=projector)
    assert torch.isfinite(loss1) and a1 is None
    assert all(p.grad is not None and p.grad.abs().max() > 0 for h in learner.raw_value_heads for p in h.parameters())
    loss2, a2 = learner.update(batch, target_projector=projector, actor_projector=projector)
    assert torch.isfinite(loss2) and a2 is not None and torch.isfinite(a2)
    assert actor_heads_seen == [None]


def test_distill_gap_mpc_records_conflicting_feasible_gap_labels_and_masks_clear_aircraft(tmp_path):
    class ConflictGapEnv:
        def __init__(self):
            self.category = torch.tensor([0, 0], dtype=torch.long)
            self.executed = []
            # World 0: imminent head-on conflict resolvable by gap-MPC; World 1: well separated (clear).
            pos = torch.tensor([
                [[0.0, 0.0, 182.88], [12000.0, 0.0, 182.88]],
                [[0.0, 0.0, 182.88], [40000.0, 40000.0, 182.88]],
            ])
            direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]] * 2)
            speed = torch.full((2, 2), 180.0)
            zero = torch.zeros(2, 2)
            self.physical = (pos, direction, speed, zero, speed, speed, pos[..., 2].clone())

        def _graph(self):
            nodes = torch.zeros(2, 2, 24)
            nodes[..., 6] = 1.0
            edges = torch.zeros(2, 2, 2, 18)
            adj = torch.zeros(2, 2, 2, dtype=torch.bool)
            adj[0, 0, 1] = adj[0, 1, 0] = True
            active = torch.ones(2, 2, dtype=torch.bool)
            return nodes, edges, adj, active

        def reset(self):
            return self._graph()

        def step(self, executed):
            self.executed.append(executed.clone())
            done = torch.zeros(2, dtype=torch.bool)
            zero = torch.zeros(2, dtype=torch.long)
            info = {"arrivals": zero, "collisions": zero, "exits": zero, "timeouts": zero,
                    "category": self.category, "route_count": torch.tensor([4, 4])}
            return self._graph(), torch.ones(2, 2), done, info

    args = bluesky_td3.build_parser().parse_args([
        "--plan", "b", "--device", "cpu", "--output", str(tmp_path / "gap-distill"),
        "--width", "32", "--envs", "2", "--aircraft", "2", "--decisions", "2",
        "--warmup", "10", "--batch", "2", "--inference-batch", "2", "--replay", "16",
        "--updates", "1", "--admm-k", "2", "--admm-communication-period", "12",
        "--admm-gap-policy", "mpc", "--executed-action-critic", "--projected-target-action",
        "--projected-actor-ste", "--projection-weight", "0.35", "--log-every", "2",
        "--detection-km", "35", "--no-geodesic-navigation", "--no-far-conflict-observation",
        "--selected-altitude-observation", "--cross-track-observation",
        "--unprotected-rollout-fraction", "1.0", "--distill-unprotected-projection", "--distill-gap-mpc",
    ])
    args.output.mkdir(parents=True, exist_ok=True)
    learner = TD3(device="cpu", width=32, learning_rate=1e-4, projection_weight=0.35)
    with torch.no_grad():
        learner.actor.router.weight.zero_()
        learner.actor.router.bias.copy_(torch.tensor([5.0, -5.0, -5.0, -5.0]))  # Hold proposal

    captured = []
    orig_append = DeviceReplay.append
    env = ConflictGapEnv()
    try:
        DeviceReplay.append = lambda self, rollout: (captured.append(rollout), orig_append(self, rollout))[1]
        bluesky_td3._run(args, torch.device("cpu"), learner, env)
    finally:
        DeviceReplay.append = orig_append

    # Decision 2 (captured[1]) is a gap tick on 100% unprotected rollouts:
    # World 0 (conflicting) gets feasible shadow gap-MPC teacher labels without executing them;
    # World 1 (clear) has teacher_mask strictly False.
    gap_step = captured[1]
    assert gap_step.gap_phase[:, 0].all()
    assert gap_step.unprotected.all()
    assert gap_step.teacher_mask[0].all()
    assert not gap_step.teacher_mask[1].any()
    assert gap_step.teacher[0, 0, 1] < -0.5 and gap_step.teacher[0, 1, 1] > 0.5
    torch.testing.assert_close(env.executed[1], gap_step.action[..., 4:])
    metrics = json.loads((args.output / "metrics.jsonl").read_text().splitlines()[-1])
    assert metrics["recorded_gap_mpc_projection_labels"] == 2


def test_gap_mpc_equal_altitude_sense_matches_altitude_admm_and_avoids_chain_deadlock():
    # (1) 2-aircraft equal-altitude head-on: Gap-MPC and altitude_admm(colored_ties=True) agree on signs.
    pos2 = torch.tensor([[[-6000.0, 0.0, 182.88], [6000.0, 0.0, 182.88]]])
    dir2 = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    spd2 = torch.full((1, 2), 180.0)
    act2 = torch.ones((1, 2), dtype=torch.bool)
    prop2 = torch.zeros((1, 2, 3))
    st2 = (pos2, dir2, spd2, torch.zeros_like(spd2), spd2, spd2, pos2[..., 2])
    mpc_cmd, hold_c, plan_c = plan_gap_maneuver(st2, act2, prop2)
    admm_res = altitude_admm(
        pos2, dir2 * spd2.unsqueeze(-1), torch.zeros_like(spd2), act2,
        minimum_altitude=0.0, maximum_altitude=304.8, horizon=SCALE.horizon,
        horizontal_radius=SCALE.horizontal_radius, iterations=3, colored_ties=True, margin=6.0,
    )
    assert hold_c.item() == 1 and plan_c.item() == 0
    assert torch.equal(mpc_cmd[0, :, 1].sign(), admm_res.offset[0].sign())
    assert mpc_cmd[0, 0, 1] < 0 and mpc_cmd[0, 1, 1] > 0

    # (2) 3-aircraft equal-altitude chain (0-1 and 1-2 conflict, 0-2 clear): greedy coloring assigns
    # colors (0, 1, 0) so middle aircraft 1 climbs (+1) while 0 and 2 descend (-1) with zero deadlock.
    # Aircraft 1 flies east at 220 m/s; aircraft 0 flies west from +12000m (entry at t=17.5s);
    # aircraft 2 flies west from +24000m (entry at t=47.5s); 0 and 2 are both west at 180 m/s (12km apart).
    pos3 = torch.tensor([[[12000.0, 0.0, 182.88], [0.0, 0.0, 182.88], [24000.0, 0.0, 182.88]]])
    dir3 = torch.tensor([[[-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]])
    spd3 = torch.tensor([[180.0, 220.0, 180.0]])
    act3 = torch.ones((1, 3), dtype=torch.bool)
    prop3 = torch.zeros((1, 3, 3))
    st3 = (pos3, dir3, spd3, torch.zeros_like(spd3), spd3, spd3, pos3[..., 2])
    cmd3, hold3, plan3 = plan_gap_maneuver(st3, act3, prop3)
    admm3 = altitude_admm(
        pos3, dir3 * spd3.unsqueeze(-1), torch.zeros_like(spd3), act3,
        minimum_altitude=0.0, maximum_altitude=304.8, horizon=SCALE.horizon,
        horizontal_radius=SCALE.horizontal_radius, iterations=3, colored_ties=True, margin=6.0,
    )
    assert hold3.item() == 2 and plan3.item() == 0
    assert cmd3[0, 0, 1] < 0 and cmd3[0, 1, 1] > 0 and cmd3[0, 2, 1] < 0
    assert torch.equal(cmd3[0, :, 1].sign(), admm3.offset[0].sign())


def test_per_aircraft_distill_feasible_isolates_unrelated_unresolvable_pair_and_preserves_controls():
    # Pair (0, 1) is already inside 5 km at identical altitude -> unresolvable even after layer search.
    # Pair (2, 3) is 12 km apart head-on at identical altitude -> cleanly resolved by layer search.
    pos = torch.tensor([[
        [-500.0, 0.0, 182.88], [500.0, 0.0, 182.88],
        [40000.0, 0.0, 182.88], [52000.0, 0.0, 182.88],
    ]])
    direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]])
    speed = torch.full((1, 4), 180.0)
    active = torch.ones((1, 4), dtype=torch.bool)
    adj = torch.zeros((1, 4, 4), dtype=torch.bool)
    adj[0, 0, 1] = adj[0, 1, 0] = adj[0, 2, 3] = adj[0, 3, 2] = True
    action = torch.zeros((1, 4, 7))
    action[..., 0] = 1.0
    state = (pos, direction, speed, torch.zeros_like(speed), speed, speed, pos[..., 2].clone())
    opts = dict(directional_heading=True, extra_rounds=2, batched_layer_search=True, batched_layer_margin=6.0)

    ctrl_plain, feas_plain = protected_command(action, state, adj, active, None, 2, 0, **opts)
    ctrl_ext, feas_ext, ac_feas = protected_command(
        action, state, adj, active, None, 2, 0, return_aircraft_feasible=True, **opts,
    )
    torch.testing.assert_close(ctrl_plain, ctrl_ext, rtol=0.0, atol=0.0)
    assert torch.equal(feas_plain, feas_ext)
    # Whole-airspace feasible is False for everyone because by_component=False and pair (0,1) failed,
    # whereas per-aircraft feasible isolates pair (2,3) as individually conflict-free!
    assert not feas_ext.any()
    assert not ac_feas[0, 0] and not ac_feas[0, 1]
    assert ac_feas[0, 2] and ac_feas[0, 3]
    assert (ctrl_ext[0, 2:, 1].abs() > 0.5).all()


def test_gap_mpc_distillation_masks_lnav_heading_turns_and_retains_agreed_altitude(tmp_path):
    from train.td3 import DeviceReplay, TD3

    class MixedLnavGapEnv:
        def __init__(self):
            self.category = torch.tensor([0, 2])
            # World 0 (LNAV=1 crossing) & World 1 (LNAV=0 yaw): identical close pair where vertical is blocked
            # near floor/ceiling? Use a simple synthetic check by monkeypatching plan_gap_maneuver in _run.
            pos = torch.tensor([
                [[0.0, 0.0, 182.88], [12000.0, 0.0, 182.88]],
                [[0.0, 0.0, 182.88], [12000.0, 0.0, 182.88]],
            ])
            direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]] * 2)
            speed = torch.full((2, 2), 180.0)
            zero = torch.zeros(2, 2)
            self.physical = (pos, direction, speed, zero, speed, speed, pos[..., 2].clone())

        def _graph(self):
            nodes = torch.zeros(2, 2, 24)
            nodes[..., 6] = 1.0
            nodes[0, :, 8] = 1.0  # World 0: LNAV=1
            nodes[1, :, 8] = 0.0  # World 1: LNAV=0 (off-route yaw)
            edges = torch.zeros(2, 2, 2, 18)
            adj = torch.zeros(2, 2, 2, dtype=torch.bool)
            adj[:, 0, 1] = adj[:, 1, 0] = True
            active = torch.ones(2, 2, dtype=torch.bool)
            return nodes, edges, adj, active

        def reset(self):
            return self._graph()

        def step(self, executed):
            done = torch.zeros(2, dtype=torch.bool)
            zero = torch.zeros(2, dtype=torch.long)
            info = {"arrivals": zero, "collisions": zero, "exits": zero, "timeouts": zero,
                    "category": self.category, "route_count": torch.tensor([6, 6])}
            return self._graph(), torch.ones(2, 2), done, info

    args = bluesky_td3.build_parser().parse_args([
        "--plan", "b", "--device", "cpu", "--output", str(tmp_path / "lnav-gap"),
        "--width", "32", "--envs", "2", "--aircraft", "2", "--decisions", "2",
        "--warmup", "10", "--batch", "2", "--inference-batch", "2", "--replay", "16",
        "--updates", "1", "--admm-k", "2", "--admm-communication-period", "12",
        "--admm-gap-policy", "mpc", "--executed-action-critic", "--projected-target-action",
        "--projected-actor-ste", "--projection-weight", "0.4", "--log-every", "2",
        "--detection-km", "35", "--no-geodesic-navigation", "--no-far-conflict-observation",
        "--selected-altitude-observation", "--cross-track-observation",
        "--distill-gap-mpc", "--per-aircraft-distill-feasible", "--intervention-penalty", "0.2",
    ])
    args.output.mkdir(parents=True, exist_ok=True)
    learner = TD3(device="cpu", width=32, learning_rate=1e-4, projection_weight=0.4)
    with torch.no_grad():
        learner.actor.router.weight.zero_()
        learner.actor.router.bias.copy_(torch.tensor([5.0, -5.0, -5.0, -5.0]))

    def fake_gap(physical, active, proposal, **kwargs):
        # Slot 0 gets heading turn [0, 0, 1], slot 1 gets altitude [-0, 1, 0]
        cmd = torch.tensor([
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        ])
        inc = torch.ones((2, 2), dtype=torch.bool)
        feas = torch.ones((2, 2), dtype=torch.bool)
        return cmd, torch.tensor([1, 1]), torch.tensor([0, 0]), inc, feas

    captured = []
    orig_append = DeviceReplay.append
    orig_gap = bluesky_td3.plan_gap_maneuver
    try:
        DeviceReplay.append = lambda self, rollout: (captured.append(rollout), orig_append(self, rollout))[1]
        bluesky_td3.plan_gap_maneuver = fake_gap
        bluesky_td3._run(args, torch.device("cpu"), learner, MixedLnavGapEnv())
    finally:
        DeviceReplay.append = orig_append
        bluesky_td3.plan_gap_maneuver = orig_gap

    gap_step = captured[1]
    # World 0 (LNAV=1): slot 0 heading turn MUST be masked out; slot 1 altitude override kept.
    assert not gap_step.teacher_mask[0, 0]
    assert gap_step.teacher_mask[0, 1]
    # World 1 (LNAV=0): both slot 0 heading turn and slot 1 altitude override kept.
    assert gap_step.teacher_mask[1, 0] and gap_step.teacher_mask[1, 1]
    # Elevated intervention_penalty (0.2) applies to altitude/speed overrides (slot 1 -> reward ~0.8),
    # while heading overrides stay capped at 0.05 (slot 0 -> reward ~0.95) so yaw turns aren't suppressed.
    torch.testing.assert_close(gap_step.reward[0, 0], torch.tensor(0.95), atol=1e-4, rtol=0.0)
    torch.testing.assert_close(gap_step.reward[0, 1], torch.tensor(0.80), atol=1e-4, rtol=0.0)


def test_per_aircraft_distill_does_not_dilute_teacher_mask_with_already_agreed_altitude(tmp_path):
    from train.td3 import DeviceReplay, TD3

    class AgreedAltEnv:
        def __init__(self):
            self.category = torch.tensor([0])
            pos = torch.tensor([[[0.0, 0.0, 182.88], [12000.0, 0.0, 182.88]]])
            direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
            speed = torch.full((1, 2), 180.0)
            zero = torch.zeros(1, 2)
            self.physical = (pos, direction, speed, zero, speed, speed, pos[..., 2].clone())

        def _graph(self):
            nodes = torch.zeros(1, 2, 24)
            nodes[..., 6] = 1.0
            nodes[..., 8] = 1.0
            edges = torch.zeros(1, 2, 2, 18)
            adj = torch.tensor([[[False, True], [True, False]]])
            active = torch.ones(1, 2, dtype=torch.bool)
            return nodes, edges, adj, active

        def reset(self):
            return self._graph()

        def step(self, executed):
            done = torch.zeros(1, dtype=torch.bool)
            zero = torch.zeros(1, dtype=torch.long)
            info = {"arrivals": zero, "collisions": zero, "exits": zero, "timeouts": zero,
                    "category": self.category, "route_count": torch.tensor([4])}
            return self._graph(), torch.ones(1, 2), done, info

    args = bluesky_td3.build_parser().parse_args([
        "--plan", "b", "--device", "cpu", "--output", str(tmp_path / "no-dilute"),
        "--width", "32", "--envs", "1", "--aircraft", "2", "--decisions", "1",
        "--warmup", "10", "--batch", "1", "--inference-batch", "1", "--replay", "8",
        "--updates", "1", "--admm-k", "2", "--executed-action-critic", "--projected-target-action",
        "--projected-actor-ste", "--projection-weight", "0.4", "--log-every", "1",
        "--detection-km", "35", "--no-geodesic-navigation", "--no-far-conflict-observation",
        "--selected-altitude-observation", "--cross-track-observation",
        "--per-aircraft-distill-feasible",
    ])
    args.output.mkdir(parents=True, exist_ok=True)
    learner = TD3(device="cpu", width=32, learning_rate=1e-4, projection_weight=0.4)
    with torch.no_grad():
        # Force deterministic proposal = ALT +1.0 for slot 0 and HOLD for slot 1 via monkeypatch.
        fixed_action = torch.tensor([[[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                                      [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])
        fixed_cons = (torch.zeros(1, 2), torch.zeros(1, 2), torch.ones(1, 2))
        learner.proposal_and_consensus = lambda chunk, **kw: (fixed_action, *fixed_cons)

    captured = []
    orig_append = DeviceReplay.append
    orig_proj = bluesky_td3.protected_command
    try:
        DeviceReplay.append = lambda self, rollout: (captured.append(rollout), orig_append(self, rollout))[1]
        # Teacher agrees identically with slot 0 (+1.0 alt) and overrides slot 1 (0 -> -1.0 alt).
        bluesky_td3.protected_command = lambda *a, **kw: (
            torch.tensor([[[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]]),
            torch.tensor([[False, False]]),
            torch.tensor([[True, True]]),
        )
        bluesky_td3._run(args, torch.device("cpu"), learner, AgreedAltEnv())
    finally:
        DeviceReplay.append = orig_append
        bluesky_td3.protected_command = orig_proj

    step = captured[0]
    # Slot 0 already matched teacher identically -> excluded so it doesn't dilute _active_mean.
    # Slot 1 was overridden and is individually feasible -> included even though whole-airspace feasible=False!
    assert not step.teacher_mask[0, 0]
    assert step.teacher_mask[0, 1]


def test_critic_huber_beta_recovers_expected_return_under_rare_collision_tail():
    from train.td3 import Rollout, TD3

    # Bimodal terminal return: 80% safe (+80.0), 20% collision (-50.0) -> true mean = +54.0, median = +80.0.
    n = 20
    nodes = torch.zeros(n, 1, 24)
    edges = torch.zeros(n, 1, 1, 18)
    adj = torch.zeros(n, 1, 1, dtype=torch.bool)
    active = torch.ones(n, 1, dtype=torch.bool)
    action = torch.zeros(n, 1, 7)
    action[..., 0] = 1.0
    reward = torch.full((n, 1), 80.0)
    reward[:4] = -50.0
    terminal = torch.ones(n, 1, dtype=torch.bool)
    teacher = torch.zeros(n, 1, 3)
    teacher_mask = torch.zeros(n, 1, dtype=torch.bool)
    pos = torch.zeros(n, 1, 3)
    direction = torch.tensor([[[1.0, 0.0]]]).expand(n, 1, 2).clone()
    scalar = torch.ones(n, 1)
    physical = (pos, direction, *(scalar for _ in range(5)))
    batch = Rollout((nodes, edges, adj, active), action, reward, (nodes, edges, adj, active),
                    terminal, teacher, teacher_mask, physical, torch.zeros(n, dtype=torch.long))

    def fit_value(beta):
        torch.manual_seed(7)
        learner = TD3(device="cpu", width=32, learning_rate=5e-2, critic_warmup_updates=1000, critic_huber_beta=beta)
        with torch.no_grad():
            learner.critic.first.value[-1].bias.fill_(80.0)
            learner.critic.second.value[-1].bias.fill_(80.0)
        for _ in range(120):
            learner.update(batch)
        with torch.no_grad():
            return float(learner.critic.first(nodes[:1], edges[:1], adj[:1], active[:1], action[:1]).item())

    median_q = fit_value(1.0)
    mean_q = fit_value(200.0)
    # beta=1.0 clips the -50 collision tail to slope 1 -> stays near +79.75 (misses -26 collision cost!)
    assert median_q > 76.0
    # beta=200.0 stays quadratic across [-50, +80] -> converges cleanly to true expectation (+54.0)!
    assert abs(mean_q - 54.0) < 3.0


def test_actor_q_weight_scales_critic_term_linearly():
    from train.td3 import Rollout, TD3

    nodes = torch.zeros(2, 2, 24)
    edges = torch.zeros(2, 2, 2, 18)
    adj = torch.zeros(2, 2, 2, dtype=torch.bool)
    active = torch.ones(2, 2, dtype=torch.bool)
    action = torch.zeros(2, 2, 7)
    action[..., 0] = 1.0
    reward = torch.full((2, 2), 10.0)
    terminal = torch.ones(2, 2, dtype=torch.bool)
    pos = torch.zeros(2, 2, 3)
    direction = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]).expand(2, 2, 2).clone()
    scalar = torch.ones(2, 2)
    physical = (pos, direction, *(scalar for _ in range(5)))
    batch = Rollout((nodes, edges, adj, active), action, reward, (nodes, edges, adj, active),
                    terminal, torch.zeros(2, 2, 3), torch.zeros(2, 2, dtype=torch.bool),
                    physical, torch.zeros(2, dtype=torch.long))

    losses = []
    for weight in (1.0, 0.25):
        torch.manual_seed(11)
        learner = TD3(device="cpu", width=32, learning_rate=1e-4, actor_q_weight=weight)
        with torch.no_grad():
            learner.critic.first.value[-1].bias.fill_(40.0)
            learner.critic.second.value[-1].bias.fill_(40.0)
        learner.update(batch)  # update 1 (critic only)
        _, actor_loss = learner.update(batch)  # update 2 (actor runs)
        losses.append(float(actor_loss))
    torch.testing.assert_close(torch.tensor(losses[1]), torch.tensor(0.25 * losses[0]), atol=1e-3, rtol=1e-3)


def test_navigation_loss_cross_track_guard_and_lnav_heading_penalty():
    point = torch.tensor([[[-10000.0, 0.0, 182.88], [10000.0, 2500.0, 182.88]]])
    direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    speed = torch.full((1, 2), 180.0)
    zero = torch.zeros_like(speed)
    active = torch.ones_like(speed, dtype=torch.bool)
    state = PhysicalState(point, direction, speed, zero, speed, speed, point[..., 2])
    adjacency = torch.tensor([[[False, True], [True, False]]])
    node = torch.zeros(1, 2, 24)
    node[..., 6] = 1.0
    node[0, 0, 5] = 0.176  # widening safe return turn for slot 0 (LNAV=0)
    node[0, 0, 8] = 0.0
    node[0, 1, 8] = 1.0    # slot 1 is LNAV=1 in conflict
    graph = (node, None, adjacency, active)

    # Below min cross-track threshold (0.2 < 0.35): safe_turn stays inactive; above (0.5 >= 0.35): active!
    for ct, expect_grad in ((0.2, False), (0.5, True)):
        node[0, 0, 9] = ct
        logits = torch.zeros(1, 2, 4, requires_grad=True)
        heading = torch.zeros(1, 2, requires_grad=True)
        policy = SimpleNamespace(logits=logits, heading=heading)
        loss = _navigation_loss(policy, graph, state.tensors(), 0.25,
                                safe_min_cross_track=0.35, lnav_heading_penalty=0.5)
        loss.backward()
        assert (heading.grad[0, 0].abs().item() > 0) == expect_grad
        # Slot 1 (LNAV=1 in conflict) receives positive gradient on logit[3] (penalizing HDG probability).
        assert logits.grad[0, 1, 3].item() > 0.0


def test_equivariant_layer_search_breaks_ties_by_altitude_and_colors_not_slot_order():
    # Two co-altitude aircraft heading toward a crossing conflict: swapping slot order AND tie_colors
    # must produce the exact permuted vertical split (higher color climbs, lower color descends).
    pos = torch.tensor([[[-6000.0, 0.0, 182.88], [0.0, -6000.0, 182.88]]])
    direc = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    speed = torch.full((1, 2), 180.0)
    zero = torch.zeros_like(speed)
    active = torch.ones(1, 2, dtype=torch.bool)
    adj = torch.tensor([[[False, True], [True, False]]])
    action = torch.zeros(1, 2, 7)
    action[..., 0] = 1.0
    state = (pos, direc, speed, zero, speed, speed, pos[..., 2])
    opts = dict(iterations=2, fallback=0, by_component=True, vertical_heading=True, directional_heading=True,
                extra_rounds=2, batched_layer_search=True, joint_layer_search=True, batched_layer_margin=6.0,
                early_layer_search=True, exact_layer_forecast=True, joint_layer_reserve=10.0)
    colors_a = torch.tensor([[0, 1]])
    cmd_a, feas_a = protected_command(action, state, adj, active, None, **opts, tie_colors=colors_a)
    # Swap aircraft 0 and 1 along with their colors:
    perm = torch.tensor([1, 0])
    state_b = tuple(t[:, perm] for t in state)
    cmd_b, feas_b = protected_command(action[:, perm], state_b, adj, active, None, **opts,
                                      tie_colors=colors_a[:, perm])
    assert feas_a.all() and feas_b.all()
    assert cmd_a[0, 1, 1].item() > 0.5 and cmd_a[0, 0, 1].item() < -0.5
    torch.testing.assert_close(cmd_b, cmd_a[:, perm], atol=1e-5, rtol=1e-5)
    # plan_gap_maneuver also obeys explicit tie_colors symmetrically.
    g_a, _, _ = plan_gap_maneuver(state, active, torch.zeros(1, 2, 3), margin=6.0, tie_colors=colors_a)
    g_b, _, _ = plan_gap_maneuver(state_b, active, torch.zeros(1, 2, 3), margin=6.0, tie_colors=colors_a[:, perm])
    assert g_a[0, 1, 1].item() > 0.5 and g_a[0, 0, 1].item() < -0.5
    torch.testing.assert_close(g_b, g_a[:, perm], atol=1e-5, rtol=1e-5)


def test_balanced_projection_loss_equalizes_rare_altitude_class():
    from train.td3 import _projection_loss

    n = 11
    logits = torch.zeros(1, n, 4, requires_grad=True)
    speed = torch.zeros(1, n, 2, requires_grad=True)
    altitude = torch.zeros(1, n, requires_grad=True)
    heading = torch.zeros(1, n, requires_grad=True)
    with torch.no_grad():
        logits[0, :10, 1] = 10.0  # 10 easy SPD predictions (~0 CE loss)
        logits[0, 10, 0] = 10.0   # 1 wrong ALT prediction (~10 CE loss)
    teacher = torch.zeros(1, n, 3)
    teacher[0, :10, 0] = 0.05     # 10 tiny SPD targets
    teacher[0, 10, 1] = 1.0       # 1 large ALT target
    mask = torch.ones(1, n, dtype=torch.bool)
    pol = SimpleNamespace(logits=logits, speed=speed, altitude=altitude, heading=heading)
    flat = _projection_loss(pol, teacher, mask, balanced=False)
    bal = _projection_loss(pol, teacher, mask, balanced=True)
    # Flat loss dilutes the 1 ALT error by 1/11 (~0.91); balanced macro-averages SPD & ALT (~5.0).
    assert bal.item() > 4.0 * flat.item()
    # Empty mask returns exact finite zero.
    empty = _projection_loss(pol, teacher, torch.zeros_like(mask), balanced=True)
    assert empty.item() == 0.0 and torch.isfinite(empty)


def test_actor_dense_overlap_risk_decoupled_from_critic_reward_flags():
    from train.td3 import TD3

    learner = TD3(device="cpu", width=32, dense_risk=False, overlap_risk=False,
                  actor_dense_risk=True, actor_overlap_risk=True, balanced_projection_loss=True)
    assert not learner.dense_risk and not learner.overlap_risk
    assert learner.actor_dense_risk and learner.actor_overlap_risk and learner.balanced_projection_loss


def test_zero_proposal_distill_teacher_eliminates_proximal_echo_micro_nudges():
    # Two aircraft ALREADY separated by 1 full layer (91.44 m): a spurious +0.15 ALT proposal is echoed
    # by proximal projection, whereas zero-proposal zero-margin projection cleanly returns HOLD (0.0).
    pos = torch.tensor([[[-6000.0, 0.0, 91.44], [0.0, -6000.0, 182.88]]])
    direc = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    speed = torch.full((1, 2), 180.0)
    zero = torch.zeros_like(speed)
    active = torch.ones(1, 2, dtype=torch.bool)
    adj = torch.tensor([[[False, True], [True, False]]])
    state = (pos, direc, speed, zero, speed, speed, pos[..., 2])
    noisy_action = torch.zeros(1, 2, 7)
    noisy_action[0, 0, 2] = 1.0
    noisy_action[0, 0, 5] = -0.15  # spurious small ALT nudge away from already-separated upper aircraft
    noisy_action[0, 1, 0] = 1.0
    zero_action = torch.zeros(1, 2, 7)
    zero_action[..., 0] = 1.0
    common = dict(iterations=2, fallback=0, by_component=True, vertical_heading=True, directional_heading=True,
                  extra_rounds=2, batched_layer_search=True, joint_layer_search=True,
                  early_layer_search=True, exact_layer_forecast=True, joint_layer_reserve=10.0)
    echo_cmd, _ = protected_command(noisy_action, state, adj, active, None, **common,
                                    batched_layer_margin=6.0, tie_colors=torch.tensor([[0, 1]]))
    clean_cmd, _ = protected_command(zero_action, state, adj, active, None, **common,
                                     batched_layer_margin=0.0, tie_colors=torch.tensor([[0, 1]]))
    assert echo_cmd[0, 0, 1].abs().item() > 0.10
    assert clean_cmd[0, :, 1].abs().max().item() < 0.04


def test_v3_decoupled_altitude_prevents_half_layer_sign_cancellation_and_trains_sign():
    from models.graphformer import decode_decoupled_altitude
    from train.td3 import _projection_loss

    # Uncertain direction [down=+1.8, stay=-2.0, up=+2.0]: old softmax collapses to +0.098, decoupled commits >0.95!
    logits = torch.tensor([[[1.8, -2.0, 2.0], [2.0, -2.0, 1.8], [-3.0, 0.0, 0.0]]], requires_grad=True)
    old = logits.softmax(-1) @ logits.new_tensor([-1.0, 0.0, 1.0])
    new = decode_decoupled_altitude(logits)
    assert old[0, 0].abs().item() < 0.15 and new[0, 0].item() > 0.95
    assert old[0, 1].abs().item() < 0.15 and new[0, 1].item() < -0.95
    torch.testing.assert_close(new[0, 2], torch.tensor(0.5), atol=1e-5, rtol=1e-5)

    # Even when magnitude overshoots a partial-layer target (+0.5), sign BCE keeps dir_margin positive.
    alt_logits = torch.tensor([[[0.0, -3.0, 0.1]]], requires_grad=True)
    pol = SimpleNamespace(
        logits=torch.zeros(1, 1, 4, requires_grad=True),
        speed=torch.zeros(1, 1, 2, requires_grad=True),
        altitude=decode_decoupled_altitude(alt_logits),
        heading=torch.zeros(1, 1, requires_grad=True),
        _altitude_logits=alt_logits,
    )
    teacher = torch.tensor([[[0.0, 0.5, 0.0]]])
    mask = torch.ones(1, 1, dtype=torch.bool)
    loss = _projection_loss(pol, teacher, mask)
    loss.backward()
    # Gradient w.r.t. l_up should be negative (pushing l_up UP) and w.r.t. l_down positive (pushing l_down DOWN).
    assert alt_logits.grad[0, 0, 2].item() < 0 and alt_logits.grad[0, 0, 0].item() > 0


def test_v3_vertical_context_is_mirror_even_permutation_equivariant_and_detects_occupied_layers():
    from models.graphformer import VERTICAL_CONTEXT_DIM, mirror_observations, vertical_layer_context

    # Ego 0 at alt=0 (sel_alt=+0.5 climbing); neighbor 1 at alt=+1.0 (sel=+1.0), neighbor 2 at alt=-2.0 (sel=-2.0)
    nodes = torch.zeros(1, 3, 24)
    nodes[0, :, 0] = torch.tensor([0.8, 0.75, 0.85])
    nodes[0, :, 4] = torch.tensor([0.5, 0.0, 0.0])  # ego 0 is climbing
    nodes[0, :, 5] = torch.tensor([0.3, -0.2, 0.1])  # odd heading sin
    nodes[0, :, 7] = torch.tensor([0.6, 0.4, 0.8])
    nodes[0, :, 8] = torch.tensor([1.0, 0.0, 1.0])
    nodes[0, :, 9] = torch.tensor([-0.4, 0.5, -0.1])  # odd cross-track
    edges = torch.zeros(1, 3, 3, 18)
    edges[0, 0, 1, 2] = 1.0    # nbr 1 at +1 layer
    edges[0, 0, 1, 13] = 0.5   # sel_1 - sel_0 = 1.0 - 0.5 = +0.5 -> rel_tgt = +1.0
    edges[0, 0, 2, 2] = -2.0   # nbr 2 at -2 layer
    edges[0, 0, 2, 13] = -2.5  # sel_2 - sel_0 = -2.0 - 0.5 = -2.5 -> rel_tgt = -2.0
    edges[0, 0, 1, 8] = -0.1   # horizontal overlap!
    edges[0, 0, 2, 8] = -0.05  # horizontal overlap!
    edges[0, :, :, 1] = 0.25   # odd cross-pos
    edges[0, :, :, 4] = -0.3   # odd cross-vel
    adj = torch.tensor([[[False, True, True], [True, False, False], [True, False, False]]])
    active = torch.ones(1, 3, dtype=torch.bool)
    ctx = vertical_layer_context(nodes, edges, adj, active)
    assert ctx.shape == (1, 3, VERTICAL_CONTEXT_DIM) and torch.isfinite(ctx).all()
    # Ego 0 sees +1 layer (index 3 in [-2,-1,0,+1,+2]) and -2 layer (index 0) occupied, while -1 (index 1) is free!
    count_tgt = ctx[0, 0, :5]
    assert count_tgt[3].item() > 0.2 and count_tgt[0].item() > 0.2 and count_tgt[1].item() == 0.0
    # Mirror invariance must be EXACT (0.0 error).
    m_nodes, m_edges = mirror_observations(nodes, edges)
    m_ctx = vertical_layer_context(m_nodes, m_edges, adj, active)
    torch.testing.assert_close(ctx, m_ctx, atol=0.0, rtol=0.0)
    # Permutation equivariance must be EXACT.
    perm = torch.tensor([2, 0, 1])
    p_ctx = vertical_layer_context(nodes[:, perm], edges[:, perm][:, :, perm], adj[:, perm][:, :, perm], active[:, perm])
    torch.testing.assert_close(p_ctx, ctx[:, perm], atol=1e-6, rtol=1e-6)


def test_v3_actor_warm_starts_from_legacy_checkpoint_and_is_exactly_mirror_equivariant(tmp_path):
    from dataclasses import fields
    from eval.bluesky_pair import _load
    from models.graphformer import mirror_observations
    from train.td3 import TD3

    torch.manual_seed(41)
    legacy = Actor(width=32, equivariant_actor=True)
    # Warm-start v3 (without decoupled_altitude first) must match legacy outputs BIT-FOR-BIT due to zero-init!
    v3_same_alt = dict(vertical_context=True, global_context=True, policy_refinement=True)
    learner_same = TD3(device="cpu", width=32, actor_state=legacy.state_dict(),
                       equivariant_actor=True, actor_architecture=v3_same_alt)
    nodes = torch.randn(2, 5, 24)
    edges = torch.randn(2, 5, 5, 18)
    adj = torch.tensor([[
        [False, True, False, False, False],
        [True, False, True, False, False],
        [False, True, False, False, False],
        [False, False, False, False, True],
        [False, False, False, True, False],
    ]] * 2)
    active = torch.tensor([[True, True, True, True, False], [True, True, True, True, True]])
    legacy.eval()
    learner_same.actor.eval()
    out_legacy = legacy(nodes, edges, adj, active, deterministic=True)
    out_v3_init = learner_same.actor(nodes, edges, adj, active, deterministic=True)
    torch.testing.assert_close(out_v3_init.logits, out_legacy.logits, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_v3_init.altitude, out_legacy.altitude, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_v3_init.heading, out_legacy.heading, atol=1e-6, rtol=1e-6)

    # Full v3 (all 4 upgrades) warm-starts from legacy, saves/reloads via _load, and has 0.0 mirror error!
    v3_full = dict(decoupled_altitude=True, vertical_context=True, global_context=True, policy_refinement=True)
    learner = TD3(device="cpu", width=32, actor_state=legacy.state_dict(),
                  equivariant_actor=True, actor_architecture=v3_full)
    # Perturb the zero-init v3 weights so every new branch actively participates in the mirror test!
    with torch.no_grad():
        for name, param in learner.actor.named_parameters():
            if any(k in name for k in ("embed_vertical", "global_", "vertical_to_", "action_refine")):
                param.normal_(0.0, 0.1)
    ckpt = tmp_path / "v3.pt"
    torch.save({
        "width": 32, "equivariant_actor": True,
        "actor_architecture": learner.actor.architecture_config,
        "actor": learner.actor.state_dict(),
        "observation_profile": {"selected_altitude_observation": True},
    }, ckpt)
    reloaded = _load(ckpt, torch.device("cpu"))
    m_nodes, m_edges = mirror_observations(nodes, edges)
    one = reloaded(nodes, edges, adj, active, deterministic=True)
    two = reloaded(m_nodes, m_edges, adj, active, deterministic=True)
    odd = {"heading", "dual", "altitude_dual"}
    for member in fields(one):
        a, b = getattr(one, member.name), getattr(two, member.name)
        err = (a + b if member.name in odd else a - b).abs().max().item()
        assert err == 0.0, f"Mirror error on {member.name}: {err}"
    assert ((one.mode.argmax(-1) != two.mode.argmax(-1)) & active).sum().item() == 0

    # Also verify global_context propagates signal across disconnected components when non-zero!
    reloaded.eval()
    nodes2 = nodes.clone()
    nodes2[0, 3, 0] += 5.0  # component {3, 4}, NOT adjacent to component {0, 1, 2}
    out_orig = reloaded(nodes, edges, adj, active, deterministic=True)
    out_pert = reloaded(nodes2, edges, adj, active, deterministic=True)
    assert (out_orig.logits[0, 0] - out_pert.logits[0, 0]).abs().max().item() > 1e-4


def test_hold_act_balanced_projection_prevents_hold_flooding_without_hdg_blowup():
    from train.td3 import _projection_loss

    # 20 HOLD labels (loss ~0), 10 ALT labels (wrong), 1 rare HDG outlier (wrong):
    # hold_act_balanced must give ALT+HDG 50% total routing weight (preventing 20:11 HOLD flooding),
    # while keeping HDG at its natural 1/11 share inside ACT (unlike 4-class balanced which blows HDG up to 25%!).
    n = 31
    logits = torch.zeros(1, n, 4, requires_grad=True)
    with torch.no_grad():
        logits[0, :20, 0] = 10.0   # 20 easy HOLD
        logits[0, 20:30, 0] = 6.0  # 10 ALT misclassified as HOLD
        logits[0, 30, 0] = 6.0     # 1 rare HDG misclassified as HOLD
    teacher = torch.zeros(1, n, 3)
    teacher[0, 20:30, 1] = 1.0
    teacher[0, 30, 2] = 0.8
    mask = torch.ones(1, n, dtype=torch.bool)
    pol = SimpleNamespace(
        logits=logits,
        speed=torch.zeros(1, n, 2),
        altitude=torch.zeros(1, n),
        heading=torch.zeros(1, n),
    )
    loss_ha = _projection_loss(pol, teacher, mask, hold_act_balanced=True)
    grad_ha, = torch.autograd.grad(loss_ha, logits)
    loss_bal = _projection_loss(pol, teacher, mask, balanced=True)
    grad_bal, = torch.autograd.grad(loss_bal, logits)
    # In hold_act_balanced, per-sample gradient on ALT == per-sample gradient on HDG (no 10x HDG blowup!).
    torch.testing.assert_close(grad_ha[0, 20, 2], grad_ha[0, 30, 3], atol=1e-5, rtol=1e-5)
    # Whereas 4-class balanced blows up the single HDG outlier ~10x stronger than each ALT sample!
    assert grad_bal[0, 30, 3].abs().item() > 8.0 * grad_bal[0, 20, 2].abs().item()


def test_coordination_dual_reg_and_actor_risk_vertical_margin():
    pos = torch.tensor([[[-6000.0, 0.0, 91.44], [6000.0, 0.0, 182.88]]])  # exactly 91.44 m (1.0 layer) apart!
    direc = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    spd = torch.full((1, 2), 180.0)
    zero = torch.zeros_like(spd)
    active = torch.ones((1, 2), dtype=torch.bool)
    adj = torch.tensor([[[False, True], [True, False]]])
    phys = (pos, direc, spd, zero, spd, spd, pos[..., 2])
    # With vertical_margin=0.0, 91.44 m gap sits below the 85.44 m band; with +12.0 m, it sits inside the 97.44 m buffer!
    risk_base = lookahead_risk(phys, active, torch.zeros(1, 2, 3), dense=True, overlap=True, vertical_margin=0.0)
    risk_buf = lookahead_risk(phys, active, torch.zeros(1, 2, 3), dense=True, overlap=True, vertical_margin=12.0)
    assert risk_buf.mean().item() > 1.8 * risk_base.mean().item()
    # dual_reg penalizes blown-up altitude_dual cleanly with finite gradient pulling duals back toward 0.
    sd = torch.zeros(1, 2, 2, 2, requires_grad=True)
    ad = torch.full((1, 2, 2, 2), 5.0, requires_grad=True)
    rho = torch.full((1, 2, 2), 8.0, requires_grad=True)
    arho = torch.full((1, 2, 2), 8.0, requires_grad=True)
    mob = torch.ones(1, 2, requires_grad=True)
    loss_noreg = coordination_loss(torch.zeros(1, 2, 3), phys, adj, active, (sd, rho, mob, ad, arho), 2, 0, dual_reg=0.0)
    loss_reg = coordination_loss(torch.zeros(1, 2, 3), phys, adj, active, (sd, rho, mob, ad, arho), 2, 0, dual_reg=0.05)
    assert loss_reg.item() > loss_noreg.item() + 1.0
    g_ad, = torch.autograd.grad(loss_reg - loss_noreg, ad)
    assert (g_ad[adj] > 0).all()


def test_distillation_annealing_and_actor_q_takeover_schedule():
    from models.graphformer import TwinCritic
    from train.td3 import Rollout, TD3

    learner = TD3(
        device="cpu", width=32, equivariant_actor=True,
        projection_weight=1.0, projection_weight_final=0.2, projection_decay_updates=100,
        actor_q_weight=0.10, actor_q_weight_final=0.40, actor_q_ramp_updates=100,
        condition_raw_critic=True, raw_q_weight=0.35, critic_warmup_updates=20,
    )
    learner.anchor_start_update = 20
    # During critic warmup (updates <= 20), both schedules hold their initial values.
    learner.updates = 0
    assert learner.current_projection_weight == pytest.approx(1.0)
    assert learner.current_actor_q_weight == pytest.approx(0.10)
    learner.updates = 20
    assert learner.current_projection_weight == pytest.approx(1.0)
    assert learner.current_actor_q_weight == pytest.approx(0.10)
    # At exact midpoint (20 + 50 = 70), cosine interpolation hits the exact average.
    learner.updates = 70
    assert learner.current_projection_weight == pytest.approx(0.60, abs=1e-6)
    assert learner.current_actor_q_weight == pytest.approx(0.25, abs=1e-6)
    # At and past completion (updates >= 120), both hold their final values.
    learner.updates = 120
    assert learner.current_projection_weight == pytest.approx(0.20)
    assert learner.current_actor_q_weight == pytest.approx(0.40)
    learner.updates = 250
    assert learner.current_projection_weight == pytest.approx(0.20)
    assert learner.current_actor_q_weight == pytest.approx(0.40)

    # Legacy defaults keep constant weights regardless of update count.
    legacy = TD3(device="cpu", width=32, projection_weight=1.0, actor_q_weight=0.12)
    legacy.updates = 5000
    assert legacy.current_projection_weight == 1.0
    assert legacy.current_actor_q_weight == 0.12

    # Verify update() runs cleanly with condition_raw_critic + annealed projection_weight -> 0.0
    # and keeps TwinCritic state_dict keys 100% unchanged for frozen q_audit.py.
    learner_zero = TD3(
        device="cpu", width=32, equivariant_actor=True,
        projection_weight=1.0, projection_weight_final=0.0, projection_decay_updates=10,
        actor_q_weight=0.10, actor_q_weight_final=0.30, actor_q_ramp_updates=10,
        condition_raw_critic=True, raw_q_weight=0.35, critic_warmup_updates=0,
    )
    learner_zero.updates = 11  # triggers actor update on updates=12 with current_projection_weight == 0.0
    B, N = 4, 4
    nodes = torch.randn(B, N, 24)
    edges = torch.randn(B, N, N, 18)
    adj = ~torch.eye(N, dtype=torch.bool).unsqueeze(0).expand(B, -1, -1)
    active = torch.ones(B, N, dtype=torch.bool)
    pos = torch.randn(B, N, 3) * 1000.0
    pos[..., 2] = 150.0
    direc = torch.tensor([1.0, 0.0]).expand(B, N, 2).clone()
    spd = torch.full((B, N), 180.0)
    zero = torch.zeros(B, N)
    phys = (pos, direc, spd, zero, spd, spd, pos[..., 2])
    batch = Rollout(
        graph=(nodes, edges, adj, active),
        action=torch.zeros(B, N, 7),
        reward=torch.zeros(B, N),
        next_graph=(nodes, edges, adj, active),
        terminal=torch.zeros(B, N, dtype=torch.bool),
        teacher=torch.zeros(B, N, 3),
        teacher_mask=active,
        physical=phys,
        category=torch.zeros(B, dtype=torch.long),
        unprotected=torch.tensor([False, False, True, True]),
    )
    assert learner_zero.current_projection_weight == pytest.approx(0.0)
    c_loss, a_loss = learner_zero.update(
        batch,
        actor_projector=lambda act, p, a, m, c: (act[..., 4:], m),
    )
    assert torch.isfinite(c_loss) and a_loss is not None and torch.isfinite(a_loss)
    critic_check = TwinCritic(width=32, action_features=7)
    critic_check.load_state_dict(learner_zero.critic.state_dict())


def test_density_gated_lnav_heading_penalty_releases_vertically_saturated_conflicts():
    from models.graphformer import mirror_observations
    from train.td3 import _navigation_loss

    # World 0: 3-aircraft converging on-route crossing (overlap_degree == 2 <= 3).
    # World 1: 6-aircraft converging on-route crossing (overlap_degree == 5 > 3, exceeds 4 vertical layers!).
    B, N = 2, 6
    nodes = torch.zeros(B, N, 24)
    nodes[..., 6] = 1.0  # cos(heading_error) == 1.0 (aligned)
    nodes[..., 8] = 1.0  # LNAV == 1 (on-route)
    edges = torch.zeros(B, N, N, 18)
    edges[..., 8] = -0.1  # inside horizontal conflict cylinder (<= 0.05)
    active = torch.zeros(B, N, dtype=torch.bool)
    active[0, :3] = True
    active[1, :6] = True
    eye = torch.eye(N, dtype=torch.bool)
    adj = active.unsqueeze(-1) & active.unsqueeze(-2) & ~eye.unsqueeze(0)

    pos = torch.zeros(B, N, 3)
    direc = torch.tensor([1.0, 0.0]).expand(B, N, 2).clone()
    spd = torch.full((B, N), 180.0)
    zero = torch.zeros(B, N)
    phys = (pos, direc, spd, zero, spd, spd, zero)

    logits_raw = torch.zeros(B, N, 4)
    logits_raw[..., 3] = 2.0  # high HDG probability on all aircraft

    def hdg_grad(max_overlap):
        logits = logits_raw.clone().requires_grad_(True)
        pol = SimpleNamespace(logits=logits, heading=torch.zeros(B, N))
        loss = _navigation_loss(
            pol, (nodes, edges, adj, active), phys, safe_weight=0.0,
            lnav_heading_penalty=0.8, lnav_heading_max_overlap_degree=max_overlap,
        )
        grad, = torch.autograd.grad(loss, logits)
        return loss.item(), grad

    loss_uncond, g_uncond = hdg_grad(0)
    loss_gated, g_gated = hdg_grad(3)
    # Legacy (0): both 3-ac and 6-ac clusters receive positive gradient suppressing HDG logit.
    assert g_uncond[0, :3, 3].min().item() > 0.0
    assert g_uncond[1, :6, 3].min().item() > 0.0
    # Gated (3): 3-ac cluster (overlap_degree=2 <= 3) STILL penalized; 6-ac cluster (overlap_degree=5 > 3) released!
    assert g_gated[0, :3, 3].min().item() > 0.0
    assert g_gated[1, :6, 3].abs().max().item() == 0.0

    # Mirror invariance: left-right reflection produces identical gated navigation loss.
    m_nodes, m_edges = mirror_observations(nodes, edges)
    pol_m = SimpleNamespace(logits=logits_raw.clone(), heading=torch.zeros(B, N))
    loss_mir = _navigation_loss(
        pol_m, (m_nodes, m_edges, adj, active), phys, safe_weight=0.0,
        lnav_heading_penalty=0.8, lnav_heading_max_overlap_degree=3,
    ).item()
    assert loss_mir == pytest.approx(loss_gated, abs=1e-7)


def test_replay_crossing_topology_and_actor_collision_curriculum():
    from train.td3 import DeviceReplay, Rollout

    def make_replay(**kwargs):
        rep = DeviceReplay(
            capacity=300, device="cpu", seed=17, stratified=True,
            terminal_replay=True, route_counts=True, topology_replay=True, **kwargs,
        )
        # 100 transitions per family (0=crossing, 1=head_on, 2=yaw), only 4% collisions (event=2).
        B, N = 300, 2
        cats = torch.cat([torch.zeros(100, dtype=torch.long), torch.ones(100, dtype=torch.long),
                          torch.full((100,), 2, dtype=torch.long)])
        routes = torch.full((B,), 4, dtype=torch.long)
        routes[:20] = 6        # 20% of crossing are 6-route
        routes[100:200] = 2    # head_on
        routes[200:220] = 8    # 20% of yaw are 8-route
        events = torch.zeros(B, dtype=torch.long)
        events[0:4] = 2        # 4% crossing collisions
        events[100:104] = 2    # 4% head_on collisions
        events[200:204] = 2    # 4% yaw collisions
        events[10:20] = 1
        nodes = torch.zeros(B, N, 24)
        edges = torch.zeros(B, N, N, 18)
        adj = torch.zeros(B, N, N, dtype=torch.bool)
        active = torch.ones(B, N, dtype=torch.bool)
        pos = torch.zeros(B, N, 3)
        direc = torch.zeros(B, N, 2)
        spd = torch.ones(B, N)
        phys = (pos, direc, spd, spd, spd, spd, spd)
        rep.append(Rollout(
            graph=(nodes, edges, adj, active), action=torch.zeros(B, N, 7),
            reward=torch.zeros(B, N), next_graph=(nodes, edges, adj, active),
            terminal=torch.zeros(B, N, dtype=torch.bool), teacher=torch.zeros(B, N, 3),
            teacher_mask=active, physical=phys, category=cats, events=events, route_count=routes,
        ))
        return rep

    # 1. Default replay preserves exact legacy family budgets (13, 10, 9 for count=32).
    rep_default = make_replay()
    assert rep_default._family_budgets(32) == (13, 10, 9)
    critic_d, actor_d = rep_default.sample_for_learning(32, update_actor=True)
    assert (critic_d.category == 0).sum().item() == 13
    assert (actor_d.category == 0).sum().item() == 13

    # 2. Custom crossing_fraction=0.55, topology_fraction=0.50, actor_collision_fraction=0.25
    # boosts crossing share, high-route crossing quota, AND injects >=25% collision samples into actor_batch!
    rep_hard = make_replay(crossing_fraction=0.55, topology_fraction=0.50, actor_collision_fraction=0.25)
    c_budget, h_budget, y_budget = rep_hard._family_budgets(64)
    assert c_budget == 35 and c_budget + h_budget + y_budget == 64
    actor_col_counts, crossing_high_counts = [], []
    for _ in range(10):
        cb, ab = rep_hard.sample_for_learning(64, update_actor=True)
        actor_col_counts.append((ab.events == 2).float().mean().item())
        crossing_mask = cb.category == 0
        crossing_high_counts.append((cb.route_count[crossing_mask] >= 6).float().mean().item())
    assert sum(actor_col_counts) / len(actor_col_counts) >= 0.23
    assert sum(crossing_high_counts) / len(crossing_high_counts) >= 0.45


def test_rl_upgrade_cli_validation_and_plan_b_smoke(tmp_path):
    from dataclasses import fields
    import importlib.util
    from eval.bluesky_pair import _load
    from models.graphformer import TwinCritic, mirror_observations
    from train.bluesky_td3 import build_parser, train

    # Validation checks reject mismatched flag pairs.
    bad_cases = [
        ["--plan", "b", "--device", "cpu", "--output", str(tmp_path / "b1"),
         "--projection-weight", "1.0", "--projection-weight-final", "0.2"],
        ["--plan", "b", "--device", "cpu", "--output", str(tmp_path / "b2"),
         "--actor-q-weight", "0.1", "--actor-q-ramp-updates", "100"],
        ["--plan", "b", "--device", "cpu", "--output", str(tmp_path / "b3"),
         "--lnav-heading-max-overlap-degree", "3"],
        ["--plan", "b", "--device", "cpu", "--output", str(tmp_path / "b4"),
         "--stratified-replay", "--family", "full_mixture", "--actor-collision-replay-fraction", "0.15"],
        ["--plan", "b", "--device", "cpu", "--output", str(tmp_path / "b5"),
         "--crossing-replay-fraction", "0.5"],
        ["--plan", "b", "--device", "cpu", "--output", str(tmp_path / "b6"),
         "--stratified-replay", "--family", "full_mixture", "--topology-replay-fraction", "0.5"],
    ]
    for argv in bad_cases:
        with pytest.raises(ValueError):
            train(build_parser().parse_args(argv))

    # End-to-end Plan B CPU smoke combining all 3 RL upgrades + v3 architecture + condition_raw_critic.
    if importlib.util.find_spec("bluesky.rl_gpu") is None:
        pytest.skip("bluesky.rl_gpu not available in PYTHONPATH")
    out_dir = tmp_path / "rl_upgrades_smoke"
    args = build_parser().parse_args([
        "--plan", "b", "--device", "cpu", "--output", str(out_dir),
        "--equivariant-actor", "--v3-architecture",
        "--family", "full_mixture", "--timed-departures", "--envs", "8", "--aircraft", "8",
        "--width", "32", "--sim-dt", "0.5", "--control-dt", "6.0", "--max-steps", "40",
        "--decisions", "12", "--warmup", "4", "--updates", "2", "--batch", "8", "--inference-batch", "8",
        "--replay", "256", "--seed", "777",
        "--detection-km", "35", "--selected-altitude-observation", "--cross-track-observation",
        "--admm-k", "2", "--admm-fallback", "0", "--dense-extra-rounds", "1", "--directional-heading",
        "--batched-layer-search", "--early-layer-search", "--exact-layer-forecast", "--batched-layer-margin", "6",
        "--admm-communication-period", "12", "--admm-gap-policy", "mpc",
        "--executed-action-critic", "--projected-target-action", "--projected-actor-ste", "--mirror-replay",
        "--stratified-replay", "--terminal-replay", "--window-terminal-events", "--topology-replay",
        "--crossing-replay-fraction", "0.50", "--topology-replay-fraction", "0.50",
        "--actor-collision-replay-fraction", "0.20",
        "--return-window", "4", "--multi-step-return", "--unprotected-rollout-fraction", "0.25",
        "--condition-raw-critic", "--raw-q-weight", "0.35",
        "--distill-unprotected-projection", "--distill-gap-mpc", "--per-aircraft-distill-feasible",
        "--equivariant-distill-teacher", "--zero-proposal-distill-teacher", "--hold-act-balanced-projection",
        "--critic-huber-beta", "45.0", "--actor-q-weight", "0.10", "--actor-q-weight-final", "0.30",
        "--actor-q-ramp-updates", "8", "--shaped-reward", "--actor-dense-risk", "--actor-overlap-risk",
        "--raw-risk-weight", "0.85", "--navigation-weight", "1.5", "--safe-navigation-weight", "0.20",
        "--safe-navigation-min-cross-track", "0.50",
        "--lnav-heading-penalty", "0.7", "--lnav-heading-max-overlap-degree", "3",
        "--projection-weight", "1.0", "--projection-weight-final", "0.20", "--projection-decay-updates", "8",
        "--coordination-weight", "0.02", "--coordination-dual-reg", "0.08",
        "--critic-warmup-updates", "2", "--log-every", "6",
    ])
    train(args)
    metrics = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(metrics) >= 2
    assert metrics[-1]["projection_weight"] < 1.0
    assert metrics[-1]["actor_q_weight"] > 0.10
    ckpt_path = out_dir / "checkpoint.pt"
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert "raw_critic" in saved
    TwinCritic(width=32, action_features=7).load_state_dict(saved["critic"])
    actor = _load(ckpt_path, torch.device("cpu"))
    nodes = torch.randn(2, 6, 24)
    edges = torch.randn(2, 6, 6, 18)
    adj = ~torch.eye(6, dtype=torch.bool).unsqueeze(0).expand(2, -1, -1)
    active = torch.ones(2, 6, dtype=torch.bool)
    m_nodes, m_edges = mirror_observations(nodes, edges)
    one = actor(nodes, edges, adj, active, deterministic=True)
    two = actor(m_nodes, m_edges, adj, active, deterministic=True)
    for member in fields(one):
        a, b = getattr(one, member.name), getattr(two, member.name)
        err = (a + b if member.name in {"heading", "dual", "altitude_dual"} else a - b).abs().max().item()
        assert err == 0.0, f"Mirror error on {member.name}: {err}"


def test_expected_mode_risk_dense_overlap_margin_matches_lookahead_and_wakes_heading():
    # Two co-altitude converging aircraft + one inactive slot; verify dense+overlap+vertical_margin parity,
    # mirror invariance, finite gradients everywhere, and negative gradient pushing toward heading bypass.
    position = torch.tensor([[[-7000.0, 0.0, 152.4], [7000.0, 1500.0, 152.4], [0.0, 9000.0, 0.0]]])
    direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]]])
    speed = torch.full((1, 3), 180.0)
    zero = torch.zeros_like(speed)
    active = torch.tensor([[True, True, False]])
    state = PhysicalState(position, direction, speed, zero, speed, speed, position[..., 2])
    control = torch.tensor([[[0.2, 0.8, 0.9], [-0.3, -0.5, -0.7], [0.0, 0.0, 0.0]]], requires_grad=True)
    hard = torch.nn.functional.one_hot(torch.tensor([[2, 3, 0]]), 4).float()
    direct = lookahead_risk(state.tensors(), active, hard[..., 1:] * control,
                            dense=True, overlap=True, vertical_margin=3.0)
    averaged = expected_mode_risk(state.tensors(), active, hard, control,
                                  dense=True, overlap=True, vertical_margin=3.0)
    torch.testing.assert_close(averaged, direct, atol=1e-5, rtol=1e-5)

    # Mirror invariance under east-west reflection (x -> -x, dir.x -> -dir.x, heading -> -heading).
    m_pos = position.clone()
    m_pos[..., 0] *= -1
    m_dir = direction.clone()
    m_dir[..., 0] *= -1
    m_ctrl = control.detach().clone()
    m_ctrl[..., 2] *= -1
    m_state = PhysicalState(m_pos, m_dir, speed, zero, speed, speed, m_pos[..., 2])
    probs = torch.tensor([[[0.7, 0.1, 0.1, 0.1], [0.7, 0.1, 0.1, 0.1], [1.0, 0.0, 0.0, 0.0]]])
    orig_risk = expected_mode_risk(state.tensors(), active, probs, control.detach(),
                                   dense=True, overlap=True, vertical_margin=3.0)
    mir_risk = expected_mode_risk(m_state.tensors(), active, probs, m_ctrl,
                                  dense=True, overlap=True, vertical_margin=3.0)
    torch.testing.assert_close(orig_risk, mir_risk, atol=1e-5, rtol=1e-5)

    # When ALT is clamped at ceiling (0 vertical clearance) and HDG turns away (positive heading widens y-offset),
    # expected_mode_risk must give a finite negative gradient to HDG logit even when HOLD dominates.
    ceil_pos = torch.tensor([[[-8000.0, -500.0, 304.8], [8000.0, 500.0, 304.8], [0.0, 0.0, 304.8]]])
    ceil_state = PhysicalState(ceil_pos, direction, speed, zero, speed, speed, ceil_pos[..., 2])
    ctrl2 = torch.tensor([[[0.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0]]], requires_grad=True)
    logits = torch.tensor([[[3.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]], requires_grad=True)
    risk = expected_mode_risk(ceil_state.tensors(), active, logits.softmax(-1), ctrl2,
                              dense=True, overlap=True, vertical_margin=3.0)
    g_logits, g_ctrl = torch.autograd.grad(risk.sum(), (logits, ctrl2))
    assert torch.isfinite(g_logits).all() and torch.isfinite(g_ctrl).all()
    assert g_logits[0, 0, 3].item() < 0.0
    assert risk[0, 2].item() == 0.0 and g_logits[0, 2].count_nonzero().item() == 0


def test_navigation_safe_turn_yields_to_conflict_maneuver():
    point = torch.tensor([[[-10000.0, 0.0, 182.88], [10000.0, 2500.0, 182.88]]])
    direction = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    speed = torch.full((1, 2), 180.0)
    zero = torch.zeros_like(speed)
    active = torch.ones_like(speed, dtype=torch.bool)
    state = PhysicalState(point, direction, speed, zero, speed, speed, point[..., 2])
    adjacency = torch.tensor([[[False, True], [True, False]]])
    node = torch.zeros(1, 2, 24)
    node[..., 6] = 1.0
    node[0, 0, 5] = 0.176
    node[0, 0, 8] = 0.0
    node[0, 0, 9] = 0.60
    node[0, 1, 8] = 1.0
    graph = (node, None, adjacency, active)

    for has_conflict_maneuver, expect_grad in ((False, True), (True, False)):
        logits = torch.zeros(1, 2, 4, requires_grad=True)
        heading = torch.zeros(1, 2, requires_grad=True)
        policy = SimpleNamespace(logits=logits, heading=heading)
        cm = torch.tensor([[has_conflict_maneuver, False]])
        loss = _navigation_loss(policy, graph, state.tensors(), 0.25,
                                safe_min_cross_track=0.45, lnav_heading_penalty=0.5,
                                conflict_maneuver=cm)
        loss.backward()
        assert (heading.grad[0, 0].abs().item() > 0) == expect_grad


def test_saturated_projection_scale_and_mode_floor_wake_dead_modes():
    from train.td3 import _projection_loss, converging_neighbor_degree

    # World 0: 5 converging aircraft (overlap_degree=4 > 3, vertically saturated);
    # World 1: 2 converging aircraft (overlap_degree=1 <= 3, normal).
    node = torch.zeros(2, 5, 24)
    edges = torch.ones(2, 5, 5, 18)
    edges[0, :, :, 8] = -0.2  # all pairs converging in world 0 -> degree 4
    edges[1, 0, 1, 8] = -0.2
    edges[1, 1, 0, 8] = -0.2
    adj = ~torch.eye(5, dtype=torch.bool).unsqueeze(0).expand(2, -1, -1)
    active = torch.tensor([[True, True, True, True, True], [True, True, False, False, False]])
    deg = converging_neighbor_degree((node, edges, adj, active))
    assert deg[0].tolist() == [4, 4, 4, 4, 4]
    assert deg[1, :2].tolist() == [1, 1]

    # Sample-weighted _projection_loss attenuates saturated non-HDG while preserving saturated HDG at 1.0.
    teacher = torch.zeros(2, 5, 3)
    teacher[0, 0, 1] = 1.0   # saturated ALT (attenuated)
    teacher[0, 1, 2] = 1.0   # saturated HDG (kept at 1.0)
    teacher[1, 0, 1] = 1.0   # normal ALT (kept at 1.0)
    mask = torch.zeros(2, 5, dtype=torch.bool)
    mask[0, 0] = mask[0, 1] = mask[1, 0] = True
    saturated = active & (deg > 3)
    weight = torch.where(saturated & ~(teacher[..., 2].abs() > 0.05),
                         torch.full_like(teacher[..., 0], 0.2), torch.ones_like(teacher[..., 0]))
    logits_w = torch.zeros(2, 5, 4, requires_grad=True)
    logits_u = torch.zeros(2, 5, 4, requires_grad=True)
    pol_w = SimpleNamespace(logits=logits_w, speed=torch.zeros(2, 5, 1), altitude=torch.zeros(2, 5), heading=torch.zeros(2, 5))
    pol_u = SimpleNamespace(logits=logits_u, speed=torch.zeros(2, 5, 1), altitude=torch.zeros(2, 5), heading=torch.zeros(2, 5))
    _projection_loss(pol_w, teacher, mask, hold_act_balanced=True, sample_weight=weight).backward()
    _projection_loss(pol_u, teacher, mask, hold_act_balanced=True).backward()
    # Saturated ALT grad is scaled down 5x; saturated HDG and normal ALT keep full 1x grad.
    torch.testing.assert_close(logits_w.grad[0, 0], 0.2 * logits_u.grad[0, 0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(logits_w.grad[0, 1], logits_u.grad[0, 1], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(logits_w.grad[1, 0], logits_u.grad[1, 0], atol=1e-6, rtol=1e-6)

    # Dead HDG/SPD logits (-10.0) still receive strong non-vanishing negative gradient under uniform-prior floor.
    dead_logits = torch.tensor([[[4.0, -10.0, 2.0, -10.0]] * 5, [[4.0, -10.0, 2.0, -10.0]] * 5], requires_grad=True)
    floor = (-torch.nn.functional.log_softmax(dead_logits, dim=-1).mean(dim=-1)).masked_fill(~saturated, 0.0).sum() / saturated.sum()
    floor.backward()
    assert dead_logits.grad[0, 0, 3].item() < -0.04  # non-vanishing wakeup gradient for dead HDG!
    assert dead_logits.grad[0, 0, 1].item() < -0.04  # non-vanishing wakeup gradient for dead SPD!
    assert dead_logits.grad[1].abs().max().item() == 0.0  # untouched on non-saturated aircraft!


def test_protection_balanced_terminal_replay_and_v35_smoke(tmp_path):
    from dataclasses import fields
    import importlib.util
    from eval.bluesky_pair import _load
    from models.graphformer import TwinCritic, mirror_observations
    from train.bluesky_td3 import build_parser, train

    # 1. Protection-balanced terminal replay gives protected collisions 50% even under 19:1 unprotected skew.
    n = 60
    category = torch.cat((torch.zeros(20, dtype=torch.long), torch.ones(20, dtype=torch.long),
                          torch.full((20,), 2, dtype=torch.long)))
    events = torch.full((n,), 2, dtype=torch.long)
    events[[0, 20, 40]] = 1  # arrivals
    unprotected = torch.ones(n, dtype=torch.bool)
    unprotected[[1, 21, 41]] = False  # only 1 protected collision per family vs 18 unprotected!
    routes = torch.full((n,), 6, dtype=torch.long)
    ids = torch.arange(n)
    graph = (ids,) * 4
    rollout = Rollout(graph, ids, ids, graph, ids, ids, ids, (ids,), category, events,
                      route_count=routes, unprotected=unprotected)

    rep_unbal = DeviceReplay(n, "cpu", 13, stratified=True, terminal_replay=True,
                             protection_labels=True, route_counts=True, actor_collision_fraction=0.25)
    rep_bal = DeviceReplay(n, "cpu", 13, stratified=True, terminal_replay=True,
                           protection_labels=True, route_counts=True, actor_collision_fraction=0.25,
                           balance_protection_events=True)
    rep_unbal.append(rollout)
    rep_bal.append(rollout)
    prot_c_unbal = prot_c_bal = prot_a_bal = tot_c = tot_a = 0
    for _ in range(10):
        cu, _ = rep_unbal.sample_for_learning(64, update_actor=True)
        cb, ab = rep_bal.sample_for_learning(64, update_actor=True)
        # Critic collision slots are indices [3:6], [28:30], [47:49] (quotas 3, 2, 2 -> 7 total, prot_q = 1, 1, 1 -> 3).
        c_slots = torch.tensor([3, 4, 5, 28, 29, 47, 48])
        prot_c_unbal += int((~cu.unprotected[c_slots]).sum())
        prot_c_bal += int((~cb.unprotected[c_slots]).sum())
        tot_c += len(c_slots)
        # Actor collision slots: budgets 26, 19, 19 -> actor_quotas 6, 5, 5 -> prot_q = 3, 2, 2 -> 7 of 16.
        a_slots = torch.cat((torch.arange(0, 6), torch.arange(26, 31), torch.arange(45, 50)))
        prot_a_bal += int((~ab.unprotected[a_slots]).sum())
        tot_a += len(a_slots)
    assert prot_c_unbal < 15  # ~5% under 18:1 skew
    assert prot_c_bal == 30   # exact 3/7 * 10 = 30 protected collisions
    assert prot_a_bal == 70   # exact 7/16 * 10 = 70 protected collisions

    # 2. Validation checks for v3.5 flags (and verify expected_mode_risk works WITH dense+overlap!).
    for argv in (
        ["--plan", "b", "--device", "cpu", "--output", str(tmp_path / "bad1"),
         "--saturated-projection-scale", "0.2"],
        ["--plan", "b", "--device", "cpu", "--output", str(tmp_path / "bad2"),
         "--saturated-mode-floor-weight", "0.02"],
        ["--plan", "b", "--device", "cpu", "--output", str(tmp_path / "bad3"),
         "--stratified-replay", "--family", "full_mixture", "--terminal-replay",
         "--balance-protection-terminal-replay"],
    ):
        with pytest.raises(ValueError):
            train(build_parser().parse_args(argv))

    # 3. Real Plan B CPU smoke combining ALL v3.5 bug fixes.
    if importlib.util.find_spec("bluesky.rl_gpu") is None:
        pytest.skip("bluesky.rl_gpu not available in PYTHONPATH")
    out_dir = tmp_path / "v35_bugfix_smoke"
    args = build_parser().parse_args([
        "--plan", "b", "--device", "cpu", "--output", str(out_dir),
        "--equivariant-actor", "--v3-architecture",
        "--family", "full_mixture", "--timed-departures", "--envs", "8", "--aircraft", "8",
        "--width", "32", "--sim-dt", "0.5", "--control-dt", "6.0", "--max-steps", "40",
        "--decisions", "12", "--warmup", "4", "--updates", "2", "--batch", "8", "--inference-batch", "8",
        "--replay", "256", "--seed", "778",
        "--detection-km", "35", "--selected-altitude-observation", "--cross-track-observation",
        "--admm-k", "2", "--admm-fallback", "0", "--dense-extra-rounds", "1", "--directional-heading",
        "--batched-layer-search", "--early-layer-search", "--exact-layer-forecast", "--batched-layer-margin", "6",
        "--admm-communication-period", "12", "--admm-gap-policy", "mpc",
        "--executed-action-critic", "--projected-target-action", "--projected-actor-ste", "--mirror-replay",
        "--stratified-replay", "--terminal-replay", "--balance-protection-terminal-replay",
        "--window-terminal-events", "--topology-replay",
        "--crossing-replay-fraction", "0.45", "--topology-replay-fraction", "0.35",
        "--actor-collision-replay-fraction", "0.08",
        "--return-window", "4", "--multi-step-return", "--unprotected-rollout-fraction", "0.25",
        "--distill-unprotected-projection", "--distill-gap-mpc", "--per-aircraft-distill-feasible",
        "--equivariant-distill-teacher", "--zero-proposal-distill-teacher", "--hold-act-balanced-projection",
        "--critic-huber-beta", "45.0", "--actor-q-weight", "0.10", "--shaped-reward",
        "--expected-mode-risk", "--actor-dense-risk", "--actor-overlap-risk", "--actor-risk-vertical-margin", "3.0",
        "--raw-risk-weight", "0.85", "--navigation-weight", "1.5", "--safe-navigation-weight", "0.20",
        "--safe-navigation-min-cross-track", "0.50",
        "--lnav-heading-penalty", "0.7", "--lnav-heading-max-overlap-degree", "3",
        "--saturated-projection-scale", "0.20", "--saturated-mode-floor-weight", "0.025",
        "--projection-weight", "1.0", "--coordination-weight", "0.02", "--coordination-dual-reg", "0.08",
        "--critic-warmup-updates", "2", "--log-every", "6",
    ])
    train(args)
    ckpt_path = out_dir / "checkpoint.pt"
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    TwinCritic(width=32, action_features=7).load_state_dict(saved["critic"])
    actor = _load(ckpt_path, torch.device("cpu"))
    nodes = torch.randn(2, 6, 24)
    edges = torch.randn(2, 6, 6, 18)
    adj = ~torch.eye(6, dtype=torch.bool).unsqueeze(0).expand(2, -1, -1)
    active = torch.ones(2, 6, dtype=torch.bool)
    m_nodes, m_edges = mirror_observations(nodes, edges)
    one = actor(nodes, edges, adj, active, deterministic=True)
    two = actor(m_nodes, m_edges, adj, active, deterministic=True)
    for member in fields(one):
        a, b = getattr(one, member.name), getattr(two, member.name)
        err = (a + b if member.name in {"heading", "dual", "altitude_dual"} else a - b).abs().max().item()
        assert err == 0.0, f"Mirror error on {member.name}: {err}"


def test_extended_scenarios_geometry_spawn_safety_and_mirror_pair():
    from math import cos as mcos
    from envs.bluesky_graph import METRES_PER_DEGREE, RADIANS
    from envs.bluesky_traffic import EXTENDED_SCENARIOS, sample_routes

    lat0, lon0 = 41.0, -92.5
    mlon = METRES_PER_DEGREE * mcos(lat0 * RADIANS)

    for family in EXTENDED_SCENARIOS:
        for half_km in (75.0, 150.0, 250.0):
            for aircraft in (8, 12, 24):
                for timed in (False, True):
                    rng = torch.Generator().manual_seed(1234)
                    r = sample_routes(family, 6, aircraft, lat0, lon0, half_km, rng, "cpu",
                                      timed_departures=timed)
                    assert r.latitude.shape == (6, aircraft)
                    assert torch.isfinite(r.latitude).all() and torch.isfinite(r.goal_latitude).all()
                    # Check zero spawn collisions among t=0 active aircraft.
                    spawn_now = r.active & (r.departure_seconds == 0.0)
                    x = (r.longitude - lon0) * mlon
                    y = (r.latitude - lat0) * METRES_PER_DEGREE
                    pos = torch.stack((x, y), dim=-1)
                    d_h = torch.linalg.vector_norm(pos.unsqueeze(-2) - pos.unsqueeze(-3), dim=-1)
                    d_v = (r.altitude_ft.unsqueeze(-1) - r.altitude_ft.unsqueeze(-2)).abs()
                    pairs = spawn_now.unsqueeze(-1) & spawn_now.unsqueeze(-2) & ~torch.eye(aircraft, dtype=torch.bool).unsqueeze(0)
                    pre_collide = pairs & (d_h < 5000.0) & (d_v < 299.9)
                    assert not pre_collide.any(), f"Pre-collision in {family} half={half_km} ac={aircraft} timed={timed}"

    # Verify scenario-specific defining properties.
    rng = torch.Generator().manual_seed(42)
    mf = sample_routes("merge_funnel", 4, 12, lat0, lon0, 150.0, rng, "cpu")
    gx = (mf.goal_longitude - lon0) * mlon
    gy = (mf.goal_latitude - lat0) * METRES_PER_DEGREE
    # All exits of a merge_funnel world cluster tightly within ~3.5 km along the single exit corridor.
    exit_spread = torch.linalg.vector_norm(torch.stack((gx, gy), dim=-1) - torch.stack((gx, gy), dim=-1).mean(dim=1, keepdim=True), dim=-1)
    assert exit_spread.max().item() < 2000.0

    co = sample_routes("corridor_overtake", 4, 12, lat0, lon0, 150.0, torch.Generator().manual_seed(42), "cpu")
    assert set(co.altitude_ft.unique().tolist()).issubset({20300.0, 20600.0})
    # Leading waves (slots 0,1, 4,5, 8,9) slow (<230 kt), trailing waves (2,3, 6,7, 10,11) fast (>270 kt).
    assert co.cas_kts[:, [0, 1, 4, 5]].max().item() <= 228.01
    assert co.cas_kts[:, [2, 3, 6, 7]].min().item() >= 271.99

    b2 = sample_routes("bottleneck_alt2", 4, 16, lat0, lon0, 150.0, torch.Generator().manual_seed(42), "cpu")
    assert set(b2.altitude_ft.unique().tolist()).issubset({20300.0, 20600.0})
    assert (b2.route_count == 8).all()

    gy_r = sample_routes("gust_yaw_mixed", 8, 12, lat0, lon0, 150.0, torch.Generator().manual_seed(42), "cpu")
    assert gy_r.yaw_deg.abs().min().item() >= 10.0 - 1e-4
    assert gy_r.yaw_deg.abs().max().item() <= 22.0 + 1e-4
    assert (gy_r.yaw_deg > 0).any() and (gy_r.yaw_deg < 0).any()

    # ring_cw vs ring_ccw have opposite tangential angular momentum around center.
    rcw = sample_routes("ring_cw", 4, 12, lat0, lon0, 150.0, torch.Generator().manual_seed(99), "cpu")
    rccw = sample_routes("ring_ccw", 4, 12, lat0, lon0, 150.0, torch.Generator().manual_seed(99), "cpu")
    def ang_mom(rt):
        sx, sy = (rt.longitude - lon0) * mlon, (rt.latitude - lat0) * METRES_PER_DEGREE
        ex, ey = (rt.goal_longitude - lon0) * mlon, (rt.goal_latitude - lat0) * METRES_PER_DEGREE
        dx, dy = ex - sx, ey - sy
        return (sx * dy - sy * dx).mean().item()
    assert ang_mom(rcw) * ang_mom(rccw) < 0.0


def test_extended_scenarios_plan_b_multiscale_rollout_and_benchmark_matrix(tmp_path):
    import importlib.util
    from eval.bluesky_pair import build_parser as pair_parser
    from eval.multiscale_benchmark import DEFAULT_SAFETY, build_matrix
    from envs.bluesky_traffic import EXTENDED_SCENARIOS

    # Verify every cell in full and quick matrices parses cleanly with bluesky_pair parser.
    for preset in ("quick", "full"):
        cells = build_matrix(preset)
        assert len(cells) >= 5
        for cell in cells:
            argv = [
                "--baseline", str(tmp_path / "b.pt"), "--output", str(tmp_path / cell.name),
                "--family", *cell.families, "--aircraft", str(cell.aircraft),
                "--airspace-half-km", str(cell.airspace_half_km),
                "--max-steps", str(cell.max_steps), "--seed", str(cell.seed), "--seeds", str(cell.seeds),
                "--parallel-pairs", "6", *DEFAULT_SAFETY, *cell.extra_args,
            ]
            if cell.timed_departures:
                argv.append("--timed-departures")
            parsed = pair_parser().parse_args(argv)
            assert parsed.airspace_half_km == cell.airspace_half_km
            assert parsed.aircraft == cell.aircraft
            if cell.name == "comm_loss30_period24_12ac":
                assert parsed.admm_communication_period == 24.0
                assert parsed.admm_packet_loss == 0.3

    if importlib.util.find_spec("bluesky.rl_gpu") is None:
        pytest.skip("bluesky.rl_gpu not available in PYTHONPATH")
    from bluesky.rl_gpu import TorchVecEnvConfig
    from envs.bluesky_plan_b import GeoTorchBlueSky

    for family, half_km, aircraft, timed in (
        ("merge_funnel", 75.0, 12, False),
        ("corridor_overtake", 150.0, 16, False),
        ("multi_hotspot", 250.0, 20, True),
        ("ring_cw", 150.0, 12, False),
        ("bottleneck_alt2", 150.0, 16, False),
        ("gust_yaw_mixed", 150.0, 12, False),
    ):
        cfg = TorchVecEnvConfig(num_envs=4, max_aircraft=aircraft, sim_dt=0.5, control_dt=6.0, max_steps=30,
                                airspace_half_km=half_km, device="cpu", seed=77)
        env = GeoTorchBlueSky(cfg, family=family, timed_departures=timed,
                              detection_metres=35000.0, cross_track_observation=True,
                              selected_altitude_observation=True)
        graph = env.reset()
        assert torch.isfinite(graph[0]).all() and torch.isfinite(graph[1]).all()
        zero_act = torch.zeros(4, aircraft, 3)
        for _ in range(3):
            graph, reward, done, info = env.step(zero_act)
            assert torch.isfinite(graph[0]).all() and torch.isfinite(reward).all()


def test_v4_architecture_parity_warmstart_and_exact_mirror_equivariance():
    from dataclasses import fields
    from models.graphformer import (
        HORIZONTAL_CONTEXT_DIM, HORIZONTAL_ODD_DIM, SPATIAL_BIAS_DIM,
        Actor, horizontal_speed_context, mirror_observations, pairwise_spatial_features,
    )

    torch.manual_seed(2026)
    B, N = 4, 8
    nodes = torch.randn(B, N, 24) * 0.5
    nodes[..., 6] = nodes[..., 6].clamp(-1.0, 1.0)
    nodes[..., 10:12] = nodes[..., 10:12].abs()
    edges = torch.randn(B, N, N, 18) * 0.5
    edges[..., 6:8] = edges[..., 6:8].abs()
    edges[..., 9:11] = edges[..., 9:11].sigmoid()
    edges[..., 11:13] = (edges[..., 11:13] > 0).float()
    adj = torch.rand(B, N, N) > 0.55
    adj = (adj | adj.transpose(-1, -2)) & ~torch.eye(N, dtype=torch.bool).unsqueeze(0)
    active = torch.ones(B, N, dtype=torch.bool)
    active[0, -1] = False

    # 1. Parity check on horizontal_speed_context & pairwise_spatial_features
    m_nodes, m_edges = mirror_observations(nodes, edges)
    hctx = horizontal_speed_context(nodes, edges, adj, active)
    hctx_m = horizontal_speed_context(m_nodes, m_edges, adj, active)
    assert hctx.shape == (B, N, HORIZONTAL_CONTEXT_DIM)
    torch.testing.assert_close(hctx_m[..., :HORIZONTAL_ODD_DIM], -hctx[..., :HORIZONTAL_ODD_DIM], atol=1e-6, rtol=0)
    torch.testing.assert_close(hctx_m[..., HORIZONTAL_ODD_DIM:], hctx[..., HORIZONTAL_ODD_DIM:], atol=1e-6, rtol=0)
    assert (hctx[0, -1] == 0).all()

    sfeat = pairwise_spatial_features(edges, adj, active)
    sfeat_m = pairwise_spatial_features(m_edges, adj, active)
    assert sfeat.shape == (B, N, N, SPATIAL_BIAS_DIM)
    torch.testing.assert_close(sfeat_m, sfeat, atol=1e-6, rtol=0)
    # Strict zero leakage outside observed conflict graph adjacency
    assert (sfeat[~adj] == 0).all()

    # 2. Warm-start v3 -> v4 preserves policy at step 0 and achieves exact 0.0 mirror equivariance
    v3_arch = dict(decoupled_altitude=True, vertical_context=True, global_context=True, policy_refinement=True)
    v4_arch = dict(v3_arch, horizontal_context=True, spatial_global_context=True,
                   mode_conditioned_heads=True, encoder_layers=4)
    v3_actor = Actor(width=32, equivariant_actor=True, **v3_arch).eval()
    learner = TD3(device="cpu", width=32, actor_state=v3_actor.state_dict(),
                  equivariant_actor=True, actor_architecture=v4_arch)
    v4_actor = learner.actor.eval()
    assert v4_actor.architecture_config == v4_arch

    with torch.no_grad():
        p_v3 = v3_actor(nodes, edges, adj, active)
        p_v4 = v4_actor(nodes, edges, adj, active)
        torch.testing.assert_close(p_v4.logits, p_v3.logits, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p_v4.speed, p_v3.speed, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p_v4.altitude, p_v3.altitude, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p_v4.heading, p_v3.heading, atol=1e-5, rtol=1e-5)

        # Exact 0.0 IEEE-754 mirror equivariance across all Policy fields
        p_orig = v4_actor(nodes, edges, adj, active)
        p_mir = v4_actor(m_nodes, m_edges, adj, active)
        odd_fields = {"heading", "dual", "altitude_dual"}
        for f in fields(p_orig):
            a, b = getattr(p_orig, f.name), getattr(p_mir, f.name)
            diff = (a + b) if f.name in odd_fields else (a - b)
            assert float(diff.abs().max()) == 0.0, f"Mirror error in v4 {f.name}: {diff.abs().max()}"

    # 3. Verify gradients flow into all new v4 residual modules (2 steps covers cascaded zero-init global_out -> spatial_bias)
    v4_actor.train()
    opt = torch.optim.SGD(v4_actor.parameters(), lr=1e-2)
    for _ in range(2):
        opt.zero_grad()
        pol = v4_actor(nodes, edges, adj, active)
        loss = (pol.logits.square().mean() + pol.speed.square().mean()
                + pol.altitude.square().mean() + pol.heading.square().mean()
                + pol.dual.square().mean())
        loss.backward()
        if _ == 0:
            opt.step()
    for name in ("encoder.embed_horizontal.2.weight", "encoder.layers.0.spatial_bias.2.weight",
                 "encoder.layers.3.output.weight", "encoder.layers.3.ff_out.weight",
                 "router_branch.3.weight", "speed_branch.3.weight",
                 "altitude_branch.3.weight", "heading_branch.3.weight"):
        param = dict(v4_actor.named_parameters())[name]
        assert param.grad is not None and param.grad.abs().sum().item() > 0.0, f"Zero grad on {name}"


def test_heterogeneous_fleet_sensing_horizon_and_complex_airspace(tmp_path):
    import importlib.util
    import math
    from envs.bluesky_fleet import (
        FLEET_PROFILES, fleet_icaos, fleet_kinematics_tensors, is_legacy_fleet,
        sample_fleet_cas_kts, sample_fleet_indices,
    )
    from envs.bluesky_graph import METRES_PER_DEGREE, ObservationProfile, SCALE
    from envs.bluesky_traffic import sample_routes
    from eval.bluesky_pair import build_parser as pair_parser
    from eval.multiscale_benchmark import DEFAULT_SAFETY, build_matrix

    # 1. ObservationProfile backwards compatibility (5 keys) + custom horizon_seconds (6 keys)
    legacy_prof = ObservationProfile(**{"detection_metres": 35000.0, "geodesic_navigation": False,
                                        "cross_track_observation": True, "far_conflict_observation": False,
                                        "selected_altitude_observation": True})
    assert legacy_prof.horizon_seconds == SCALE.horizon
    assert "horizon_seconds" not in legacy_prof.checkpoint_dict()
    long_prof = ObservationProfile(detection_metres=55000.0, horizon_seconds=180.0)
    assert long_prof.to_scale().horizon == 180.0
    assert long_prof.checkpoint_dict()["horizon_seconds"] == 180.0

    # 2. Fleet profiles & kinematics sanity
    assert is_legacy_fleet("b737") and not is_legacy_fleet("mixed_full")
    rng = torch.Generator().manual_seed(123)
    idx = sample_fleet_indices("mixed_full", 8, 20, rng, "cpu")
    cas = sample_fleet_cas_kts("mixed_full", idx, rng)
    assert cas.min().item() >= 192.0 and cas.max().item() <= 288.0
    assert (cas.max() - cas.min()).item() > 50.0  # Real widebody vs turboprop speed spread!
    icaos = set(fleet_icaos("mixed_full", idx[0].tolist()))
    assert icaos.issubset(set(FLEET_PROFILES["mixed_full"]))
    kin = fleet_kinematics_tensors("mixed_full", idx)
    assert kin["vs_def_mps"].shape == (8, 20)
    assert kin["vs_def_mps"].max().item() > kin["vs_def_mps"].min().item()

    # 3. Complex airspace zero spawn collisions + complex_mixture category coverage
    lat0, lon0 = 52.0, 4.5
    mlon = METRES_PER_DEGREE * math.cos(math.radians(lat0))
    for half_km in (75.0, 150.0, 250.0):
        for ac in (12, 24, 30):
            for timed in (False, True):
                r = sample_routes("complex_airspace", 4, ac, lat0, lon0, half_km,
                                  torch.Generator().manual_seed(17), "cpu", timed_departures=timed)
                spawn_now = r.active & (r.departure_seconds == 0)
                x, y = (r.longitude - lon0) * mlon, (r.latitude - lat0) * METRES_PER_DEGREE
                pos = torch.stack((x, y), dim=-1)
                d_h = torch.linalg.vector_norm(pos.unsqueeze(-2) - pos.unsqueeze(-3), dim=-1)
                d_v = (r.altitude_ft.unsqueeze(-1) - r.altitude_ft.unsqueeze(-2)).abs()
                pairs = spawn_now.unsqueeze(-1) & spawn_now.unsqueeze(-2) & ~torch.eye(ac, dtype=torch.bool).unsqueeze(0)
                assert not (pairs & (d_h < 5000.0) & (d_v < 299.9)).any()

    cmix = sample_routes("complex_mixture", 64, 20, lat0, lon0, 150.0,
                         torch.Generator().manual_seed(9), "cpu", timed_departures=True)
    assert set(cmix.category.tolist()) == {0, 1, 2}

    # 4. Complex & full benchmark matrices parse cleanly (including Dimensions F, G, H)
    complex_cells = build_matrix("complex")
    assert len(complex_cells) == 7
    for cell in build_matrix("full"):
        argv = [
            "--baseline", str(tmp_path / "b.pt"), "--output", str(tmp_path / cell.name),
            "--family", *cell.families, "--aircraft", str(cell.aircraft),
            "--airspace-half-km", str(cell.airspace_half_km),
            "--max-steps", str(cell.max_steps), "--seed", str(cell.seed), "--seeds", str(cell.seeds),
            "--parallel-pairs", "4", *DEFAULT_SAFETY, *cell.extra_args,
        ]
        if cell.timed_departures:
            argv.append("--timed-departures")
        parsed = pair_parser().parse_args(argv)
        assert parsed.aircraft == cell.aircraft

    # 5. Plan B heterogeneous fleet + long-range sensing rollout
    if importlib.util.find_spec("bluesky.rl_gpu") is None:
        pytest.skip("bluesky.rl_gpu not available in PYTHONPATH")
    from bluesky.rl_gpu import TorchVecEnvConfig
    from envs.bluesky_plan_b import GeoTorchBlueSky

    cfg = TorchVecEnvConfig(num_envs=4, max_aircraft=16, sim_dt=0.5, control_dt=6.0, max_steps=30,
                            airspace_half_km=150.0, device="cpu", seed=101)
    env = GeoTorchBlueSky(cfg, family="complex_mixture", timed_departures=True,
                          detection_metres=55000.0, horizon_seconds=160.0, fleet_profile="mixed_full",
                          cross_track_observation=True, selected_altitude_observation=True)
    graph = env.reset()
    assert env.kinematics is not None
    assert torch.isfinite(graph[0]).all() and torch.isfinite(graph[1]).all()
    for _ in range(4):
        graph, reward, done, info = env.step(torch.zeros(4, 16, 3))
        assert torch.isfinite(graph[0]).all() and torch.isfinite(reward).all()


def test_equivariant_anchor_and_distill_act_only(tmp_path):
    from models.graphformer import mirror_observations
    from train.bluesky_td3 import build_parser, train

    torch.manual_seed(77)
    ref = Actor(width=32, equivariant_actor=True, horizontal_context=True, spatial_global_context=True,
                mode_conditioned_heads=True, encoder_layers=4)
    learner = TD3(
        device="cpu", width=32, equivariant_actor=True,
        actor_architecture=dict(ref.architecture_config),
        anchor_state=ref.state_dict(), anchor_weight=0.1,
        anchor_architecture=dict(ref.architecture_config),
        anchor_equivariant=True,
    )
    assert learner.anchor is not None and learner.anchor.equivariant_actor is True
    node = torch.randn(2, 4, 24)
    edge = torch.randn(2, 4, 4, 18)
    adj = torch.ones(2, 4, 4, dtype=torch.bool)
    adj[:, range(4), range(4)] = False
    active = torch.ones(2, 4, dtype=torch.bool)
    p1 = learner.anchor(node, edge, adj, active, deterministic=True)
    mnode, medge = mirror_observations(node, edge)
    p2 = learner.anchor(mnode, medge, adj, active, deterministic=True)
    assert (p1.logits - p2.logits).abs().max().item() < 1e-5
    assert (p1.heading + p2.heading).abs().max().item() < 1e-5

    parser = build_parser()
    args = parser.parse_args(["--plan", "b", "--output", str(tmp_path / "out"), "--distill-act-only"])
    assert args.distill_act_only is True
    bad = parser.parse_args([
        "--plan", "b", "--output", str(tmp_path / "bad"),
        "--distill-act-only", "--hold-act-balanced-projection",
    ])
    with pytest.raises(ValueError, match="distill-act-only"):
        train(bad)

    from types import SimpleNamespace
    from train.td3 import _projection_loss

    logits = torch.tensor([[[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]]])
    policy = SimpleNamespace(
        logits=logits,
        speed=torch.zeros(1, 2, 1),
        altitude=torch.tensor([[0.0, 0.5]]),
        heading=torch.zeros(1, 2),
    )
    teacher = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    tmask = torch.tensor([[True, True]])
    l_bal = _projection_loss(policy, teacher, tmask, hold_act_balanced=True)
    l_half = _projection_loss(policy, teacher, tmask, hold_fraction=0.5)
    l_20 = _projection_loss(policy, teacher, tmask, hold_fraction=0.2)
    l_zero = _projection_loss(policy, teacher, tmask, hold_fraction=0.0)
    torch.testing.assert_close(l_bal, l_half)
    assert torch.isfinite(l_20) and torch.isfinite(l_zero)
    p_args = parser.parse_args(["--plan", "b", "--output", str(tmp_path / "hf"), "--projection-hold-fraction", "0.2"])
    assert p_args.projection_hold_fraction == pytest.approx(0.2)
    bad_hf = parser.parse_args([
        "--plan", "b", "--output", str(tmp_path / "badhf"),
        "--projection-hold-fraction", "0.2", "--distill-act-only",
    ])
    with pytest.raises(ValueError, match="projection-hold-fraction"):
        train(bad_hf)

    import importlib.util

    if importlib.util.find_spec("bluesky.rl_gpu") is not None:
        from bluesky.rl_gpu import TorchVecEnvConfig
        from envs.bluesky_plan_b import GeoTorchBlueSky

        cfg = TorchVecEnvConfig(num_envs=8, max_aircraft=12, sim_dt=0.5, control_dt=6.0, max_steps=30,
                                airspace_half_km=150.0, device="cpu", seed=123)
        env = GeoTorchBlueSky(cfg, family="full_mixture", timed_departures=True,
                              detection_metres=50000.0, horizon_seconds=150.0,
                              cross_track_observation=True, selected_altitude_observation=True,
                              multi_scale_sensing_fraction=0.25)
        g = env.reset()
        assert g[0].shape == (8, 12, 24) and g[1].shape == (8, 12, 12, 18)
        assert torch.isfinite(g[0]).all() and torch.isfinite(g[1]).all()
        ms_args = parser.parse_args([
            "--plan", "b", "--output", str(tmp_path / "ms"), "--multi-scale-sensing-fraction", "0.25",
        ])
        assert ms_args.multi_scale_sensing_fraction == pytest.approx(0.25)


def test_reobserve_at_scale_matches_traffic_graph_and_critic_short_scale_update(tmp_path):
    from envs.bluesky_graph import ALTITUDE_REFERENCE, SCALE, ObservationProfile, reobserve_at_scale, traffic_graph
    from train.bluesky_td3 import build_parser
    from train.td3 import mirror_replay_batch

    # 1. Exact parity between reobserve_at_scale(graph_50km, physical) and direct traffic_graph(scale=SCALE),
    #    both normal and east-west mirrored.
    lat0, lon0 = 40.0, -75.0
    lat = torch.tensor([[40.0, 40.05, 40.18, 39.96]])
    lon = torch.tensor([[-75.08, -74.98, -74.70, -75.02]])
    alt = torch.tensor([[ALTITUDE_REFERENCE, ALTITUDE_REFERENCE + 91.44, ALTITUDE_REFERENCE, ALTITUDE_REFERENCE - 91.44]])
    hdg = torch.tensor([[90.0, 270.0, 180.0, 45.0]])
    east = torch.tensor([[190.0, -185.0, 0.0, 130.0]])
    north = torch.tensor([[0.0, 5.0, -195.0, 130.0]])
    vert = torch.tensor([[0.0, -3.5, 0.0, 4.0]])
    glat = torch.tensor([[40.0, 40.05, 39.80, 40.20]])
    glon = torch.tensor([[-74.5, -75.5, -74.70, -74.70]])
    palt = torch.full_like(alt, ALTITUDE_REFERENCE)
    salt = alt + torch.tensor([[0.0, -91.44, 0.0, 91.44]])
    lnav = torch.ones_like(alt)
    active = torch.ones((1, 4), dtype=torch.bool)
    cas = torch.full_like(alt, 185.0)
    tas = torch.full_like(alt, 190.0)
    origin = (lat - 0.02, lon - 0.02)
    long_scale = ObservationProfile(detection_metres=50_000.0, horizon_seconds=150.0).to_scale()

    g_long, phys = traffic_graph(
        latitude=lat, longitude=lon, altitude=alt, heading=hdg, east=east, north=north, vertical=vert,
        goal_latitude=glat, goal_longitude=glon, planned_altitude=palt, lnav=lnav, active=active,
        center_latitude=lat0, center_longitude=lon0, airspace_half_km=150.0,
        cas=cas, tas=tas, selected_altitude=salt, scale=long_scale, route_origin=origin,
        selected_altitude_observation=True,
    )
    g_short_ref, _ = traffic_graph(
        latitude=lat, longitude=lon, altitude=alt, heading=hdg, east=east, north=north, vertical=vert,
        goal_latitude=glat, goal_longitude=glon, planned_altitude=palt, lnav=lnav, active=active,
        center_latitude=lat0, center_longitude=lon0, airspace_half_km=150.0,
        cas=cas, tas=tas, selected_altitude=salt, scale=SCALE, route_origin=origin,
        selected_altitude_observation=True,
    )
    g_short_reobs = reobserve_at_scale(g_long, phys, scale=SCALE, selected_altitude_observation=True)
    torch.testing.assert_close(g_short_reobs[0], g_short_ref[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_short_reobs[1], g_short_ref[1], atol=1e-5, rtol=1e-5)
    assert torch.equal(g_short_reobs[2], g_short_ref[2])
    assert torch.equal(g_short_reobs[3], g_short_ref[3])
    # Verify 50km graph really had more edges than 20km short-scale graph
    assert g_long[2].sum().item() > g_short_reobs[2].sum().item()

    # 2. Mirror consistency + TD3 update with critic_short_scale_weight=0.35 (actor stays untouched on warmup)
    action = torch.zeros(1, 4, 7)
    action[..., 0] = 1.0
    batch = Rollout(
        g_long, action, torch.ones(1, 4), g_long, torch.zeros(1, 4, dtype=torch.bool),
        torch.zeros(1, 4, 3), torch.zeros(1, 4, dtype=torch.bool), phys,
        torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long),
        next_physical=phys,
    )
    mbatch = mirror_replay_batch(batch)
    mshort = reobserve_at_scale(mbatch.graph, mbatch.physical)
    from models.graphformer import mirror_observations
    m_node_ref, m_edge_ref = mirror_observations(g_short_ref[0], g_short_ref[1])
    torch.testing.assert_close(mshort[0][1:2], m_node_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mshort[1][1:2], m_edge_ref, atol=1e-5, rtol=1e-5)

    learner = TD3(device="cpu", width=32, critic_warmup_updates=2, critic_short_scale_weight=0.35)
    actor_before = [p.detach().clone() for p in learner.actor.parameters()]
    critic_before = [p.detach().clone() for p in learner.critic.parameters()]
    loss, actor_loss = learner.update(mbatch)
    assert torch.isfinite(loss) and actor_loss is None
    assert all(torch.equal(a, b) for a, b in zip(learner.actor.parameters(), actor_before, strict=True))
    assert any(not torch.equal(a, b) for a, b in zip(learner.critic.parameters(), critic_before, strict=True))

    args = build_parser().parse_args([
        "--plan", "b", "--output", str(tmp_path / "css"), "--critic-short-scale-weight", "0.35",
    ])
    assert args.critic_short_scale_weight == pytest.approx(0.35)


def test_v5_maneuver_clearance_risk_upgrade_and_horizontal_shield_escape(tmp_path):
    from envs.bluesky_graph import ALTITUDE_REFERENCE, SCALE, traffic_graph
    from envs.bluesky_safety import expected_mode_risk, protected_command
    from eval.admm_gap_mpc import plan_gap_maneuver
    from eval.bluesky_pair import build_parser as pair_parser
    from models.graphformer import (
        MANEUVER_CONTEXT_DIM, MANEUVER_ODD_DIM, Actor, maneuver_clearance_context, mirror_observations,
    )
    from train.bluesky_td3 import build_parser as train_parser
    from train.td3 import _load_actor_state

    # 1. maneuver_clearance_context exact mirror parity (10 odd + 14 even)
    lat0, lon0 = 40.0, -75.0
    lat = torch.tensor([[40.0, 40.04, 40.02, 39.97]])
    lon = torch.tensor([[-75.06, -74.99, -74.95, -75.01]])
    alt = torch.full((1, 4), ALTITUDE_REFERENCE)
    hdg = torch.tensor([[90.0, 225.0, 270.0, 10.0]])
    east = torch.tensor([[190.0, -135.0, -185.0, 30.0]])
    north = torch.tensor([[0.0, -135.0, 10.0, 185.0]])
    vert = torch.zeros_like(alt)
    glat = torch.tensor([[40.0, 39.8, 40.02, 40.2]])
    glon = torch.tensor([[-74.5, -75.3, -75.5, -74.9]])
    lnav = torch.ones_like(alt)
    active = torch.ones((1, 4), dtype=torch.bool)
    cas = torch.full_like(alt, 185.0)
    tas = torch.full_like(alt, 190.0)
    g, phys = traffic_graph(
        latitude=lat, longitude=lon, altitude=alt, heading=hdg, east=east, north=north, vertical=vert,
        goal_latitude=glat, goal_longitude=glon, planned_altitude=alt, lnav=lnav, active=active,
        center_latitude=lat0, center_longitude=lon0, airspace_half_km=150.0,
        cas=cas, tas=tas, selected_altitude=alt, scale=SCALE, selected_altitude_observation=True,
    )
    mctx = maneuver_clearance_context(*g)
    assert mctx.shape == (1, 4, MANEUVER_CONTEXT_DIM) and torch.isfinite(mctx).all()
    mn, me = mirror_observations(g[0], g[1])
    mctx_mir = maneuver_clearance_context(mn, me, g[2], g[3])
    torch.testing.assert_close(mctx[..., :MANEUVER_ODD_DIM], -mctx_mir[..., :MANEUVER_ODD_DIM], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mctx[..., MANEUVER_ODD_DIM:], mctx_mir[..., MANEUVER_ODD_DIM:], atol=1e-5, rtol=1e-5)

    # 2. v4 -> v5 zero-init warm-start exact output parity + post-training mirror equivariance
    torch.manual_seed(101)
    v4_cfg = dict(decoupled_altitude=True, vertical_context=True, global_context=True, policy_refinement=True,
                  horizontal_context=True, spatial_global_context=True, mode_conditioned_heads=True, encoder_layers=4)
    v4_actor = Actor(width=32, equivariant_actor=True, **v4_cfg).eval()
    v5_actor = Actor(width=32, equivariant_actor=True, maneuver_clearance=True, **v4_cfg).eval()
    _load_actor_state(v5_actor, v4_actor.state_dict())
    with torch.no_grad():
        o4 = v4_actor(*g, deterministic=True)
        o5 = v5_actor(*g, deterministic=True)
        torch.testing.assert_close(o4.logits, o5.logits, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(o4.heading, o5.heading, atol=1e-5, rtol=1e-5)
        # Perturb new v5 weights and verify exact mirror equivariance still holds
        for name, param in v5_actor.named_parameters():
            if "maneuver" in name:
                param.normal_(0.0, 0.2)
        p1 = v5_actor(*g, deterministic=True)
        p2 = v5_actor(mn, me, g[2], g[3], deterministic=True)
        torch.testing.assert_close(p1.logits, p2.logits, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p1.heading, -p2.heading, atol=1e-5, rtol=1e-5)

    # 3. Upgraded expected_mode_risk (horizontal_margin, topk_neighbors, heading_scale)
    probs = torch.full((1, 4, 4), 0.25)
    controls = torch.zeros((1, 4, 3), requires_grad=True)
    r_base = expected_mode_risk(phys, active, probs, controls, dense=True, overlap=True, vertical_margin=3.0)
    r_v5 = expected_mode_risk(phys, active, probs, controls, dense=True, overlap=True, vertical_margin=3.0,
                              horizontal_margin=500.0, topk_neighbors=8, heading_scale=2.5)
    assert torch.isfinite(r_v5).all() and (r_v5 >= r_base - 1e-5).all()
    r_v5.mean().backward()
    assert controls.grad is not None and torch.isfinite(controls.grad).all()

    # 4. Gap-MPC horizontal_progress breaks co-altitude vertical-sandwich deadlock + exact mirror equivariance
    # Aircraft 0 at z=91.44m sandwiched by ac1 at z=182.88m (above) and ac2 at z=0m (below), PLUS ac3 co-altitude offset!
    pos_s = torch.tensor([[
        [0.0, 0.0, 91.44],
        [0.0, 2000.0, 182.88],
        [0.0, -2000.0, 0.0],
        [15000.0, 1500.0, 91.44],
    ]])
    dir_s = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]])
    spd_s = torch.full((1, 4), 185.0)
    vs_s = torch.zeros((1, 4))
    phys_s = (pos_s, dir_s, spd_s, vs_s, spd_s, spd_s, pos_s[..., 2].clone())
    prop_s = torch.zeros((1, 4, 3))
    cmd_hp, _, _ = plan_gap_maneuver(phys_s, active, prop_s, horizontal_progress=True)
    assert torch.isfinite(cmd_hp).all()
    # Mirror X (reflect east-west): heading sign must flip cleanly
    pos_m = pos_s.clone(); pos_m[..., 0] *= -1
    dir_m = dir_s.clone(); dir_m[..., 0] *= -1
    phys_m = (pos_m, dir_m, spd_s, vs_s, spd_s, spd_s, pos_m[..., 2].clone())
    cmd_hp_m, _, _ = plan_gap_maneuver(phys_m, active, prop_s, horizontal_progress=True)
    torch.testing.assert_close(cmd_hp[..., 2], -cmd_hp_m[..., 2], atol=1e-5, rtol=1e-5)

    # 5. Tier-3 infeasible_heading_escape exact mirror equivariance + CLI parser flags
    act7 = torch.zeros((1, 4, 7)); act7[..., 0] = 1.0
    adj = ~torch.eye(4, dtype=torch.bool).unsqueeze(0)
    c_orig, _ = protected_command(act7, phys_s, adj, active, None, 2, 0,
                                  directional_heading=True, batched_layer_search=True, infeasible_heading_escape=True)
    c_mir, _ = protected_command(act7, phys_m, adj, active, None, 2, 0,
                                 directional_heading=True, batched_layer_search=True, infeasible_heading_escape=True)
    torch.testing.assert_close(c_orig[..., 2], -c_mir[..., 2], atol=1e-5, rtol=1e-5)

    targs = train_parser().parse_args([
        "--plan", "b", "--output", str(tmp_path / "v5"), "--v5-architecture",
        "--actor-risk-horizontal-margin", "500", "--actor-risk-topk", "8", "--actor-risk-heading-scale", "2.5",
    ])
    assert targs.v5_architecture and targs.actor_risk_horizontal_margin == 500.0 and targs.actor_risk_topk == 8
    pargs = pair_parser().parse_args([
        "--baseline", str(tmp_path / "a.pt"), "--output", str(tmp_path / "o"),
        "--infeasible-heading-escape", "--gap-mpc-horizontal-progress",
    ])
    assert pargs.infeasible_heading_escape and pargs.gap_mpc_horizontal_progress

    # 6. Differential maneuver_lr_scale + raw_collision_critic update
    lr_learner = TD3(
        device="cpu", width=32, equivariant_actor=True, actor_architecture=dict(v5_actor.architecture_config),
        actor_learning_rate=1e-5, maneuver_lr_scale=10.0,
        collision_critic_weight=1.5, collision_critic_warmup=0, collision_critic_target="observed",
        raw_collision_critic=True, critic_warmup_updates=0,
    )
    assert len(lr_learner.actor_optimizer.param_groups) == 2
    assert lr_learner.actor_optimizer.param_groups[1]["lr"] == pytest.approx(1e-4)
    a_act = torch.zeros(2, 4, 7); a_act[..., 0] = 1.0
    g2 = tuple(torch.cat((x, x), dim=0) for x in g)
    p2 = tuple(torch.cat((x, x), dim=0) for x in phys)
    rb = Rollout(
        g2, a_act, torch.zeros(2, 4), g2, torch.zeros(2, 4, dtype=torch.bool),
        torch.zeros(2, 4, 3), torch.zeros(2, 4, dtype=torch.bool), p2,
        torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long),
        collision_aircraft=torch.zeros(2, 4, dtype=torch.bool),
        observed_collision=torch.tensor([[False, False, False, False], [True, False, True, False]]),
        unprotected=torch.tensor([False, True]), next_physical=p2,
    )
    cl1, _ = lr_learner.update(rb)
    cl2, al2 = lr_learner.update(rb)
    assert torch.isfinite(cl1) and torch.isfinite(cl2) and al2 is not None and torch.isfinite(al2)


def test_s52_imminent_escape_and_distill_heading_escape(tmp_path):
    from envs.bluesky_safety import PhysicalState, _infeasible_heading_escape
    from eval.admm_gap_mpc import plan_gap_maneuver
    from train.bluesky_td3 import build_parser as train_parser

    # 1. Imminent (~20 s) co-altitude collision + far (~125 s) bystander on the escape side:
    # ac0 at (0, 0) heading east (+x), ac1 at (7400, 1200) heading west (-x) -> imminent ~20 s CPA=1200 m (turn right/south increases CPA!),
    # ac2 at (46000, -5200) heading west (-x) -> far ~125 s bystander along the south/right escape line!
    pos = torch.tensor([[
        [0.0, 0.0, 91.44],
        [7400.0, 1200.0, 91.44],
        [46000.0, -5200.0, 91.44],
    ]])
    vel_dir = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]]])
    spd = torch.full((1, 3), 185.0)
    vs = torch.zeros((1, 3))
    phys = (pos, vel_dir, spd, vs, spd, spd, pos[..., 2].clone())
    active = torch.ones((1, 3), dtype=torch.bool)
    infeas = torch.tensor([[False, True, True]])
    controls = torch.zeros((1, 3, 3))
    escaped = _infeasible_heading_escape(PhysicalState(*phys), controls, active, infeas)
    assert abs(float(escaped[0, 0, 2])) == 1.0  # must escape the imminent 20 s crash despite far 125 s bystander!
    # Mirror X (reflect east-west): heading sign must flip cleanly
    pos_m = pos.clone(); pos_m[..., 0] *= -1
    dir_m = vel_dir.clone(); dir_m[..., 0] *= -1
    phys_m = (pos_m, dir_m, spd, vs, spd, spd, pos_m[..., 2].clone())
    escaped_m = _infeasible_heading_escape(PhysicalState(*phys_m), controls, active, infeas)
    torch.testing.assert_close(escaped[..., 2], -escaped_m[..., 2], atol=1e-5, rtol=1e-5)

    # 2. Exact colinear symmetry tie in both _infeasible_heading_escape and plan_gap_maneuver -> must output 0.0 heading!
    pos_sym = torch.tensor([[
        [0.0, 0.0, 91.44],
        [0.0, 10000.0, 91.44],
        [0.0, 5000.0, 182.88],
        [0.0, 5000.0, 0.0],
    ]])
    dir_sym = torch.tensor([[[0.0, 1.0], [0.0, -1.0], [0.0, -1.0], [0.0, -1.0]]])
    spd4 = torch.full((1, 4), 185.0)
    vs4 = torch.zeros((1, 4))
    phys_sym = (pos_sym, dir_sym, spd4, vs4, spd4, spd4, pos_sym[..., 2].clone())
    act4 = torch.ones((1, 4), dtype=torch.bool)
    esc_sym = _infeasible_heading_escape(PhysicalState(*phys_sym), torch.zeros((1, 4, 3)), act4, torch.zeros((1, 4), dtype=torch.bool))
    assert float(esc_sym[0, 0, 2]) == 0.0
    cmd_sym, hold_c, plan_c = plan_gap_maneuver(phys_sym, act4, torch.zeros((1, 4, 3)), horizontal_progress=True)
    assert float(cmd_sym[0, 0, 2]) == 0.0 and int(plan_c) <= int(hold_c)

    # 3. Asymmetric gap-MPC horizontal_progress mirror equivariance + zero prediction failure
    cmd_a, hc_a, pc_a = plan_gap_maneuver(phys, active, torch.zeros((1, 3, 3)), horizontal_progress=True)
    cmd_m, hc_m, pc_m = plan_gap_maneuver(phys_m, active, torch.zeros((1, 3, 3)), horizontal_progress=True)
    torch.testing.assert_close(cmd_a[..., 2], -cmd_m[..., 2], atol=1e-5, rtol=1e-5)
    assert int(pc_a) <= int(hc_a) and int(pc_m) <= int(hc_m)

    # 4. --distill-heading-escape CLI flag
    targs = train_parser().parse_args([
        "--plan", "b", "--output", str(tmp_path / "v51"), "--v5-architecture",
        "--maneuver-lr-scale", "12.0", "--raw-collision-critic", "--distill-heading-escape",
    ])
    assert targs.distill_heading_escape and targs.maneuver_lr_scale == 12.0 and targs.raw_collision_critic


def test_v6_corridor_guard_barrier_and_universal_curriculum(tmp_path):
    from envs.bluesky_fleet import FLEET_PROFILES, fleet_kinematics_tensors, sample_fleet_indices
    from envs.bluesky_graph import CROSS_TRACK_NODE_FEATURE
    from envs.bluesky_safety import _outward_wall_risk
    from envs.bluesky_traffic import sample_routes
    from models.graphformer import mirror_observations
    from train.bluesky_td3 import build_parser as train_parser
    from train.td3 import Rollout, TD3

    # 1. universal_mixture + mixed_curriculum cover variable densities and all heterogeneous specs incl. B737 & DH8D
    rng = torch.Generator().manual_seed(60001)
    routes = sample_routes("universal_mixture", 64, 26, 45.0, 0.0, 150.0, rng, "cpu", timed_departures=True)
    counts = routes.active.sum(dim=-1)
    assert int(counts.min()) < 20 and int(counts.max()) == 26
    assert (routes.category == 0).any() and (routes.category == 1).any() and (routes.category == 2).any()
    assert "B737" in FLEET_PROFILES["mixed_curriculum"] and "DH8D" in FLEET_PROFILES["mixed_curriculum"]
    fidx = sample_fleet_indices("mixed_curriculum", 16, 26, rng, "cpu")
    kin = fleet_kinematics_tensors("mixed_curriculum", fidx)
    assert kin["vs_def_mps"].shape == (16, 26) and float(kin["vs_def_mps"].min()) < 6.0 < float(kin["vs_def_mps"].max())

    # 2. S6 _outward_wall_risk blocks outward turns near the +20 km wall, allows inward turns, and is strictly mirror-equivariant
    nodes = torch.zeros(1, 2, 24)
    nodes[0, 0, 0] = 0.90  # speed ~198 m/s
    nodes[0, 0, CROSS_TRACK_NODE_FEATURE] = 0.88  # +17.6 km (near right wall!)
    nodes[0, 0, 5] = -0.15  # heading_error < 0 (already slightly outward or parallel)
    nodes[0, 0, 6] = 0.988
    nodes[0, 1, 0] = 0.90
    nodes[0, 1, CROSS_TRACK_NODE_FEATURE] = 0.10  # inside safe inner corridor (+2 km)
    nodes[0, 1, 6] = 1.0
    cand_hdg = torch.tensor([[[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]]])  # [B=1, C=3, N=2]
    risk = _outward_wall_risk(nodes, cand_hdg)
    assert bool(risk[0, 2, 0]) and not bool(risk[0, 0, 0])  # right turn blocked, left (inward) allowed!
    assert not risk[0, :, 1].any()  # inner-corridor aircraft completely unrestricted!
    mn, _ = mirror_observations(nodes, torch.zeros(1, 2, 2, 18))
    risk_m = _outward_wall_risk(mn, cand_hdg)
    assert torch.equal(risk[:, 0], risk_m[:, 2]) and torch.equal(risk[:, 2], risk_m[:, 0])

    # 3. Differentiable corridor_barrier_weight trains cleanly & CLI flag parses
    targs = train_parser().parse_args([
        "--plan", "b", "--output", str(tmp_path / "v60"),
        "--family", "universal_mixture", "--fleet-profile", "mixed_curriculum",
        "--corridor-barrier-weight", "0.60",
    ])
    assert targs.family == "universal_mixture" and targs.fleet_profile == "mixed_curriculum" and targs.corridor_barrier_weight == 0.60
    learner = TD3("cpu", width=32, equivariant_actor=True, corridor_barrier_weight=0.60, critic_warmup_updates=0)
    active = torch.ones(2, 2, dtype=torch.bool)
    edges = torch.zeros(2, 2, 2, 18)
    adj = torch.zeros(2, 2, 2, dtype=torch.bool)
    g = (torch.cat((nodes, mn), dim=0), edges, adj, active)
    a_act = torch.zeros(2, 2, 7); a_act[..., 0] = 1.0
    pos = torch.zeros(2, 2, 3); ddir = torch.zeros(2, 2, 2); ddir[..., 1] = 1.0
    sc = torch.full((2, 2), 185.0)
    phys = (pos, ddir, sc, torch.zeros_like(sc), sc, sc, torch.zeros_like(sc))
    rb = Rollout(g, a_act, torch.zeros(2, 2), g, torch.zeros(2, 2, dtype=torch.bool),
                 torch.zeros(2, 2, 3), torch.zeros(2, 2, dtype=torch.bool), phys,
                 torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long), next_physical=phys)
    c1, _ = learner.update(rb)
    c2, a2 = learner.update(rb)
    assert torch.isfinite(c1) and torch.isfinite(c2) and a2 is not None and torch.isfinite(a2)



def test_s61_colinear_inward_tiebreak_and_safe_lnav_recovery():
    from envs.bluesky_graph import CROSS_TRACK_NODE_FEATURE
    from envs.bluesky_safety import PhysicalState, _infeasible_heading_escape
    from eval.admm_gap_mpc import corridor_recovery_heading, plan_gap_maneuver
    from models.graphformer import mirror_observations

    # 1. Colinear overtake/head-on vertically saturated conflict: exact CPA tie between left & right.
    pos = torch.tensor([[
        [0.0, 0.0, 152.4],
        [0.0, 5000.0, 152.4],
        [0.0, 5000.0, 304.8],
        [0.0, 5000.0, 0.0],
    ]])
    direction = torch.tensor([[[0.0, 1.0], [0.0, -1.0], [0.0, -1.0], [0.0, -1.0]]])
    spd = torch.full((1, 4), 185.0)
    vs = torch.zeros((1, 4))
    phys = (pos, direction, spd, vs, spd, spd, pos[..., 2].clone())
    active = torch.ones((1, 4), dtype=torch.bool)

    # Slightly right of centerline (ct = +0.25): S6.1 breaks tie INWARD (left = -1.0); mirrored turns right (+1.0)!
    nodes = torch.zeros(1, 4, 24)
    nodes[..., 0] = 0.85
    nodes[..., 6] = 1.0
    nodes[0, 0, CROSS_TRACK_NODE_FEATURE] = 0.25
    mn, _ = mirror_observations(nodes, torch.zeros(1, 4, 4, 18))

    esc = _infeasible_heading_escape(PhysicalState(*phys), torch.zeros((1, 4, 3)), active, torch.zeros((1, 4), dtype=torch.bool), nodes=nodes)
    esc_m = _infeasible_heading_escape(PhysicalState(*phys), torch.zeros((1, 4, 3)), active, torch.zeros((1, 4), dtype=torch.bool), nodes=mn)
    assert float(esc[0, 0, 2]) == -1.0 and float(esc_m[0, 0, 2]) == 1.0

    cmd, hc, pc = plan_gap_maneuver(phys, active, torch.zeros((1, 4, 3)), horizontal_progress=True, nodes=nodes)
    cmd_m, hc_m, pc_m = plan_gap_maneuver(phys, active, torch.zeros((1, 4, 3)), horizontal_progress=True, nodes=mn)
    assert float(cmd[0, 0, 2]) == -1.0 and float(cmd_m[0, 0, 2]) == 1.0
    assert int(pc) <= int(hc) and int(pc_m) <= int(hc_m)

    # Exact centerline (ct = 0) with actor proposal preference: breaks by mirror-ODD proposal sign, else HOLD.
    nodes_zero = nodes.clone()
    nodes_zero[0, 0, CROSS_TRACK_NODE_FEATURE] = 0.0
    prop = torch.zeros((1, 4, 3)); prop[0, 0, 2] = 0.2
    cmd_p, _, _ = plan_gap_maneuver(phys, active, prop, horizontal_progress=True, nodes=nodes_zero)
    cmd_pm, _, _ = plan_gap_maneuver(phys, active, -prop, horizontal_progress=True, nodes=nodes_zero)
    assert float(cmd_p[0, 0, 2]) == 1.0 and float(cmd_pm[0, 0, 2]) == -1.0
    cmd_fp, _, _ = plan_gap_maneuver(phys, active, torch.zeros((1, 4, 3)), horizontal_progress=True, nodes=nodes_zero)
    assert float(cmd_fp[0, 0, 2]) == 0.0

    # 2. Safe off-course LNAV recovery (recover_off_course=True) vs untouched frozen behavior (recover_off_course=False).
    off = torch.zeros(1, 2, 24)
    off[0, 0, 5] = 0.2588  # sin(+15 deg)
    off[0, 0, 6] = 0.9659  # cos(+15 deg)
    off[0, 0, CROSS_TRACK_NODE_FEATURE] = 0.20
    prev_ct = torch.tensor([[0.20, 0.0]])
    frozen_rec = corridor_recovery_heading(off, prev_ct, 6.0, recover_off_course=False)
    s61_rec = corridor_recovery_heading(off, prev_ct, 6.0, recover_off_course=True)
    off_m, _ = mirror_observations(off, torch.zeros(1, 2, 2, 18))
    s61_rec_m = corridor_recovery_heading(off_m, -prev_ct, 6.0, recover_off_course=True)
    assert float(frozen_rec[0, 0]) == 0.0
    assert float(s61_rec[0, 0]) == 1.0 and float(s61_rec_m[0, 0]) == -1.0
    assert float(s61_rec[0, 1]) == 0.0

    # 3. --safe-hold-weight CLI flag and mirror-even safe-idle HOLD loss
    from train.bluesky_td3 import build_parser as train_parser
    from train.td3 import Rollout, TD3
    targs = train_parser().parse_args([
        "--plan", "b", "--output", "/tmp/v61-test", "--safe-hold-weight", "0.12",
    ])
    assert targs.safe_hold_weight == 0.12
    learner = TD3("cpu", width=32, equivariant_actor=True, safe_hold_weight=0.12, critic_warmup_updates=0)
    n_idle = torch.zeros(2, 2, 24)
    n_idle[..., 6] = 1.0
    n_idle[..., 8] = 1.0  # LNAV on-route, ct=0, no conflicts
    g = (n_idle, torch.zeros(2, 2, 2, 18), torch.zeros(2, 2, 2, dtype=torch.bool), torch.ones(2, 2, dtype=torch.bool))
    a_act = torch.zeros(2, 2, 7); a_act[..., 0] = 1.0
    p0 = torch.zeros(2, 2, 3); d0 = torch.zeros(2, 2, 2); d0[..., 1] = 1.0
    sc0 = torch.full((2, 2), 185.0)
    ph = (p0, d0, sc0, torch.zeros_like(sc0), sc0, sc0, torch.zeros_like(sc0))
    rb = Rollout(g, a_act, torch.zeros(2, 2), g, torch.zeros(2, 2, dtype=torch.bool),
                 torch.zeros(2, 2, 3), torch.zeros(2, 2, dtype=torch.bool), ph,
                 torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long), next_physical=ph)
    c1, _ = learner.update(rb)
    c2, a2 = learner.update(rb)
    assert torch.isfinite(c1) and torch.isfinite(c2) and a2 is not None and torch.isfinite(a2)


def test_s7_shield_and_v7_upstream_decongestion(tmp_path):
    from math import radians
    from core.layer_search import layer_clearance
    from core.native_vertical import altitude_paths
    from envs.bluesky_graph import CROSS_TRACK_NODE_FEATURE
    from envs.bluesky_safety import (
        PhysicalState, accelerated_vertical_clearance, emergency_3d_escape,
        protected_command, upstream_decongestion_risk,
    )
    from eval.admm_gap_mpc import plan_gap_maneuver
    from eval.bluesky_pair import build_parser as pair_parser
    from models.graphformer import mirror_observations
    from train.bluesky_td3 import build_parser as train_parser
    from train.td3 import Rollout, TD3

    # 1. S7.1: Heterogeneous vertical rate in altitude_paths, layer_clearance, and accelerated_vertical_clearance
    h = torch.tensor([[0.0, 0.0]])
    vs = torch.zeros((1, 2))
    sel = torch.zeros((1, 2))
    cmds = torch.tensor([[[1.0], [0.0]]])
    fast_path = altitude_paths(h[0], vs[0], sel[0], cmds[0], 240, vertical_rate=torch.tensor([7.62, 7.62]))
    slow_path = altitude_paths(h[0], vs[0], sel[0], cmds[0], 240, vertical_rate=torch.tensor([5.60, 5.60]))
    assert float(slow_path[0, 0, -1]) < float(fast_path[0, 0, -1]) - 15.0

    tgt = torch.tensor([[[91.44], [0.0]]])
    lo = torch.tensor([[[0.0, 12.0], [12.0, 0.0]]])
    hi = torch.tensor([[[0.0, 14.0], [14.0, 0.0]]])
    c_fast = layer_clearance(h, vs, tgt, lo, hi, accelerated=True, vertical_rate=torch.tensor([[7.62, 7.62]]))
    c_slow = layer_clearance(h, vs, tgt, lo, hi, accelerated=True, vertical_rate=torch.tensor([[5.60, 5.60]]))
    assert float(c_slow[0, 0, 1, 0, 0]) < float(c_fast[0, 0, 1, 0, 0]) - 15.0
    avc_slow = accelerated_vertical_clearance(
        h, vs, tgt[..., 0], h, vs, tgt[..., 0], lo, hi,
        rate_a=torch.tensor([[5.60, 5.60]]), rate_b=torch.tensor([[5.60, 5.60]]),
    )
    torch.testing.assert_close(avc_slow[0, 0, 1], c_slow[0, 0, 1, 0, 0], atol=1e-4, rtol=1e-4)

    # 2. S7.2: Horizon alignment catches a 165 s conflict missed by 120 s
    pos_far = torch.tensor([[[0.0, 0.0, 91.44], [61_050.0, 0.0, 91.44]]])  # closing 370 m/s -> CPA at 165 s
    dir_far = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    spd_far = torch.full((1, 2), 185.0)
    vs_far = torch.zeros((1, 2))
    phys_far = (pos_far, dir_far, spd_far, vs_far, spd_far, spd_far, pos_far[..., 2].clone())
    act2 = torch.ones((1, 2), dtype=torch.bool)
    _, hc_120, _ = plan_gap_maneuver(phys_far, act2, torch.zeros((1, 2, 3)))
    cmd_200, hc_200, pc_200 = plan_gap_maneuver(
        phys_far, act2, torch.zeros((1, 2, 3)), horizon=200.0, align_horizon=True,
    )
    assert int(hc_120) == 0 and int(hc_200) == 1 and int(pc_200) == 0
    assert cmd_200[..., 1].abs().sum() > 0.5

    # 3. S7.3: Emergency 3D escape: zero-op when safe, resolves imminent collision, exact mirror equivariance
    pos_safe = torch.tensor([[[0.0, 0.0, 91.44], [25_000.0, 0.0, 91.44]]])  # ~67 s away (> 36 s)
    phys_safe = (pos_safe, dir_far, spd_far, vs_far, spd_far, spd_far, pos_safe[..., 2].clone())
    ctrl0 = torch.tensor([[[0.1, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    out_safe = emergency_3d_escape(PhysicalState(*phys_safe), ctrl0, act2)
    assert torch.equal(out_safe, ctrl0)

    # Imminent (~18 s) sandwiched conflict with asymmetric lateral offset (1200 m)
    pos_em = torch.tensor([[
        [0.0, 0.0, 152.4],
        [6660.0, 1200.0, 152.4],
        [6660.0, 1200.0, 304.8],
        [6660.0, 1200.0, 0.0],
    ]])
    dir_em = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]]])
    spd4 = torch.full((1, 4), 185.0)
    vs4 = torch.zeros((1, 4))
    phys_em = (pos_em, dir_em, spd4, vs4, spd4, spd4, pos_em[..., 2].clone())
    act4 = torch.ones((1, 4), dtype=torch.bool)
    kin4 = torch.tensor([[[5.85, 102.9, 154.3, radians(20.0)]] * 4])
    esc_em = emergency_3d_escape(PhysicalState(*phys_em), torch.zeros((1, 4, 3)), act4, kinematics=kin4)
    assert esc_em[0, 0].abs().sum() > 0.5  # must take emergency escape!
    # Mirror X (east-west reflection) -> heading flips sign identically, speed & alt identical!
    pos_em_m = pos_em.clone(); pos_em_m[..., 0] *= -1
    dir_em_m = dir_em.clone(); dir_em_m[..., 0] *= -1
    phys_em_m = (pos_em_m, dir_em_m, spd4, vs4, spd4, spd4, pos_em_m[..., 2].clone())
    esc_em_m = emergency_3d_escape(PhysicalState(*phys_em_m), torch.zeros((1, 4, 3)), act4, kinematics=kin4)
    torch.testing.assert_close(esc_em[..., :2], esc_em_m[..., :2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(esc_em[..., 2], -esc_em_m[..., 2], atol=1e-5, rtol=1e-5)

    # Full protected_command + plan_gap_maneuver with all S7 flags: exact mirror equivariance
    adj4 = ~torch.eye(4, dtype=torch.bool).unsqueeze(0)
    act7 = torch.zeros((1, 4, 7)); act7[..., 0] = 1.0
    p_orig, _ = protected_command(
        act7, phys_em, adj4, act4, None, 2, 0, directional_heading=True, batched_layer_search=True,
        infeasible_heading_escape=True, horizon=180.0, kinematics=kin4, emergency_3d_escape_enabled=True,
    )
    p_mir, _ = protected_command(
        act7, phys_em_m, adj4, act4, None, 2, 0, directional_heading=True, batched_layer_search=True,
        infeasible_heading_escape=True, horizon=180.0, kinematics=kin4, emergency_3d_escape_enabled=True,
    )
    torch.testing.assert_close(p_orig[..., :2], p_mir[..., :2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p_orig[..., 2], -p_mir[..., 2], atol=1e-5, rtol=1e-5)

    g_orig, _, _ = plan_gap_maneuver(
        phys_em, act4, torch.zeros((1, 4, 3)), horizontal_progress=True,
        horizon=180.0, align_horizon=True, kinematics=kin4, emergency_3d_escape_enabled=True,
    )
    g_mir, _, _ = plan_gap_maneuver(
        phys_em_m, act4, torch.zeros((1, 4, 3)), horizontal_progress=True,
        horizon=180.0, align_horizon=True, kinematics=kin4, emergency_3d_escape_enabled=True,
    )
    torch.testing.assert_close(g_orig[..., :2], g_mir[..., :2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_orig[..., 2], -g_mir[..., 2], atol=1e-5, rtol=1e-5)

    # Exact symmetric centerline emergency tie -> heading must remain 0.0 (zero mirror bias!)
    pos_sym = torch.tensor([[[0.0, 0.0, 152.4], [0.0, 6660.0, 152.4], [0.0, 6660.0, 304.8], [0.0, 6660.0, 0.0]]])
    dir_sym = torch.tensor([[[0.0, 1.0], [0.0, -1.0], [0.0, -1.0], [0.0, -1.0]]])
    phys_sym = (pos_sym, dir_sym, spd4, vs4, spd4, spd4, pos_sym[..., 2].clone())
    esc_sym = emergency_3d_escape(PhysicalState(*phys_sym), torch.zeros((1, 4, 3)), act4)
    assert float(esc_sym[0, 0, 2]) == 0.0

    # 4. v7 upstream_decongestion_risk: mirror invariance, hub > sparse, smooth gradients, TD3 update & CLI flags
    angles = torch.linspace(0.0, 2.0 * torch.pi * 4 / 5, 5)
    dist0 = 185.0 * 150.0  # all 5 converge on origin at t = 150 s!
    pos_hub = torch.stack((dist0 * angles.cos(), dist0 * angles.sin(), torch.full_like(angles, 152.4)), dim=-1).unsqueeze(0)
    dir_hub = torch.stack((-angles.cos(), -angles.sin()), dim=-1).unsqueeze(0)
    spd5 = torch.full((1, 5), 185.0)
    vs5 = torch.zeros((1, 5))
    phys_hub = (pos_hub, dir_hub, spd5, vs5, spd5, spd5, pos_hub[..., 2].clone())
    act5 = torch.ones((1, 5), dtype=torch.bool)
    probs5 = torch.full((1, 5, 4), 0.25, requires_grad=True)
    ctrls5 = torch.zeros((1, 5, 3), requires_grad=True)
    u_hub = upstream_decongestion_risk(phys_hub, act5, probs5, ctrls5)
    assert torch.isfinite(u_hub).all() and float(u_hub.mean()) > 0.5
    u_hub.mean().backward()
    assert ctrls5.grad is not None and torch.isfinite(ctrls5.grad).all() and float(ctrls5.grad.abs().sum()) > 1e-4
    # Mirror invariance of upstream_decongestion_risk
    pos_hm = pos_hub.clone(); pos_hm[..., 0] *= -1
    dir_hm = dir_hub.clone(); dir_hm[..., 0] *= -1
    phys_hm = (pos_hm, dir_hm, spd5, vs5, spd5, spd5, pos_hm[..., 2].clone())
    c_test = torch.tensor([[[0.4, 0.2, 0.5], [-0.3, -0.1, -0.4], [0.1, 0.0, 0.2], [0.0, 0.3, -0.2], [-0.2, 0.0, 0.3]]])
    c_test_m = c_test.clone(); c_test_m[..., 2] *= -1
    u_orig = upstream_decongestion_risk(phys_hub, act5, probs5.detach(), c_test)
    u_mir = upstream_decongestion_risk(phys_hm, act5, probs5.detach(), c_test_m)
    torch.testing.assert_close(u_orig, u_mir, atol=1e-5, rtol=1e-5)
    # Sparse diverging traffic has near-zero upstream risk
    phys_div = (pos_hub, -dir_hub, spd5, vs5, spd5, spd5, pos_hub[..., 2].clone())
    u_div = upstream_decongestion_risk(phys_div, act5, probs5.detach(), torch.zeros((1, 5, 3)))
    assert float(u_div.mean()) < 0.05 * float(u_hub.mean())

    # CLI flags and TD3 update with upstream_congestion_weight
    pargs = pair_parser().parse_args([
        "--baseline", str(tmp_path / "b.pt"), "--output", str(tmp_path / "o"),
        "--heterogeneous-safety", "--align-safety-horizon", "--emergency-3d-escape",
    ])
    assert pargs.heterogeneous_safety and pargs.align_safety_horizon and pargs.emergency_3d_escape
    targs = train_parser().parse_args([
        "--plan", "b", "--output", str(tmp_path / "v7"),
        "--upstream-congestion-weight", "0.30", "--upstream-hub-threshold", "2.2",
        "--heterogeneous-safety", "--align-safety-horizon",
    ])
    assert targs.upstream_congestion_weight == 0.30 and targs.heterogeneous_safety and targs.align_safety_horizon
    learner = TD3("cpu", width=32, equivariant_actor=True, upstream_congestion_weight=0.30, critic_warmup_updates=0)
    nodes2 = torch.zeros(2, 5, 24); nodes2[..., 6] = 1.0
    g2 = (nodes2, torch.zeros(2, 5, 5, 18), torch.zeros(2, 5, 5, dtype=torch.bool), torch.ones(2, 5, dtype=torch.bool))
    p2 = tuple(torch.cat((x, x), dim=0) for x in phys_hub)
    a2 = torch.zeros(2, 5, 7); a2[..., 0] = 1.0
    rb = Rollout(g2, a2, torch.zeros(2, 5), g2, torch.zeros(2, 5, dtype=torch.bool),
                 torch.zeros(2, 5, 3), torch.zeros(2, 5, dtype=torch.bool), p2,
                 torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long), next_physical=p2)
    c1, _ = learner.update(rb)
    c2, al2 = learner.update(rb)
    assert torch.isfinite(c1) and torch.isfinite(c2) and al2 is not None and torch.isfinite(al2)


def test_s8_geodesic_4stack_anti_oscillation_and_decoupled_v8(tmp_path):
    from math import radians
    from eval.admm_gap_mpc import corridor_recovery_heading, plan_gap_maneuver
    from eval.bluesky_pair import build_parser as pair_parser
    from train.bluesky_td3 import build_parser as train_parser
    from envs.bluesky_safety import emergency_3d_escape, upstream_decongestion_risk

    # 1. S8.1: Geodesic +220m buffer catches a 5,080 m planar grazing pass missed by nominal 5,000 m
    pos_graze = torch.tensor([[[-6000.0, 0.0, 91.44], [6000.0, 5080.0, 91.44]]])
    dir_graze = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    spd2 = torch.full((1, 2), 185.0)
    vs2 = torch.zeros((1, 2))
    phys_graze = (pos_graze, dir_graze, spd2, vs2, spd2, spd2, pos_graze[..., 2].clone())
    act2 = torch.ones((1, 2), dtype=torch.bool)
    adj2 = torch.tensor([[[False, True], [True, False]]])
    act7_2 = torch.zeros((1, 2, 7)); act7_2[..., 0] = 1.0
    cmd_s7, _ = protected_command(act7_2, phys_graze, adj2, act2, None, 2, 0,
                                  directional_heading=True, batched_layer_search=True, batched_layer_margin=6.0)
    cmd_s8, _ = protected_command(act7_2, phys_graze, adj2, act2, None, 2, 0,
                                  directional_heading=True, batched_layer_search=True, batched_layer_margin=6.0,
                                  s8_shield=True)
    assert float(cmd_s7.abs().sum()) < 1e-4  # S7 misses 5,080 m planar grazing
    assert float(cmd_s8.abs().sum()) > 0.1   # S8 catches and resolves it!
    g_s7, _, _ = plan_gap_maneuver(phys_graze, act2, torch.zeros((1, 2, 3)), margin=6.0, horizontal_progress=True)
    g_s8, _, _ = plan_gap_maneuver(phys_graze, act2, torch.zeros((1, 2, 3)), margin=6.0, s8_shield=True)
    assert float(g_s7.abs().sum()) < 1e-4
    assert float(g_s8.abs().sum()) > 0.1

    # 2. S8.2: Exact forensic reproduction of crossing8 88203 (z=227.7 vs 304.8 with blockers at 101.6 and 0.0)
    # Full +/-91.44 m hits 101.6 m blocker; +/-12 m only reaches 215.7 m (< 91.44 m from 304.8 m).
    # S8 4-stack lattice snaps 227.7 -> 203.2 m (101.6 m from BOTH 304.8 m and 101.6 m)!
    pos_stack = torch.tensor([[
        [-10_000.0, 0.0, 227.7],
        [10_000.0, 0.0, 304.8],
        [0.0, -10_000.0, 101.6],
        [0.0, 10_000.0, 0.0],
    ]])
    dir_stack = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]])
    spd4 = torch.full((1, 4), 185.0)
    vs4 = torch.zeros((1, 4))
    phys_stack = (pos_stack, dir_stack, spd4, vs4, spd4, spd4, pos_stack[..., 2].clone())
    act4 = torch.ones((1, 4), dtype=torch.bool)
    adj4 = ~torch.eye(4, dtype=torch.bool).unsqueeze(0)
    act7_4 = torch.zeros((1, 4, 7)); act7_4[..., 0] = 1.0
    p_stack_s8, feas_s8, ac_feas_s8 = protected_command(
        act7_4, phys_stack, adj4, act4, None, 2, 0, by_component=True, directional_heading=True,
        batched_layer_search=True, batched_layer_margin=6.0, accelerated_layer_forecast=True,
        exact_layer_forecast=True, joint_layer_search=True, infeasible_heading_escape=True,
        return_aircraft_feasible=True, s8_shield=True,
    )
    assert bool(ac_feas_s8.all())  # all 4 aircraft resolved cleanly onto the 4-stack lattice!
    target_z0 = 227.7 + float(p_stack_s8[0, 0, 1]) * 91.44
    assert 195.0 <= target_z0 <= 212.0  # snapped right onto 203.2 m slot!

    # 3. Exact 0.0 mirror equivariance for full S8 protected_command, plan_gap_maneuver, and emergency_3d_escape
    pos_em = torch.tensor([[
        [0.0, 0.0, 152.4],
        [6660.0, 1200.0, 152.4],
        [6660.0, 1200.0, 304.8],
        [6660.0, 1200.0, 0.0],
    ]])
    dir_em = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]]])
    phys_em = (pos_em, dir_em, spd4, vs4, spd4, spd4, pos_em[..., 2].clone())
    pos_em_m = pos_em.clone(); pos_em_m[..., 0] *= -1
    dir_em_m = dir_em.clone(); dir_em_m[..., 0] *= -1
    phys_em_m = (pos_em_m, dir_em_m, spd4, vs4, spd4, spd4, pos_em_m[..., 2].clone())
    kin4 = torch.tensor([[[5.85, 102.9, 154.3, radians(20.0)]] * 4])
    ps8_o, _ = protected_command(
        act7_4, phys_em, adj4, act4, None, 2, 0, directional_heading=True, batched_layer_search=True,
        batched_layer_margin=6.0, infeasible_heading_escape=True, horizon=180.0, kinematics=kin4, s8_shield=True,
    )
    ps8_m, _ = protected_command(
        act7_4, phys_em_m, adj4, act4, None, 2, 0, directional_heading=True, batched_layer_search=True,
        batched_layer_margin=6.0, infeasible_heading_escape=True, horizon=180.0, kinematics=kin4, s8_shield=True,
    )
    torch.testing.assert_close(ps8_o[..., :2], ps8_m[..., :2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ps8_o[..., 2], -ps8_m[..., 2], atol=1e-5, rtol=1e-5)
    gs8_o, _, _ = plan_gap_maneuver(phys_em, act4, torch.zeros((1, 4, 3)), horizon=180.0, align_horizon=True,
                                    kinematics=kin4, s8_shield=True)
    gs8_m, _, _ = plan_gap_maneuver(phys_em_m, act4, torch.zeros((1, 4, 3)), horizon=180.0, align_horizon=True,
                                    kinematics=kin4, s8_shield=True)
    torch.testing.assert_close(gs8_o[..., :2], gs8_m[..., :2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gs8_o[..., 2], -gs8_m[..., 2], atol=1e-5, rtol=1e-5)

    # S8.4 corridor recovery kicks in at |ct|=0.75 even when non-isolated (nodes[..., 21] > 0)
    nodes_w = torch.zeros((1, 2, 24))
    nodes_w[..., 5] = torch.tensor([[-0.25, 0.25]])  # sin(hdg_err)
    nodes_w[..., 6] = 0.968
    nodes_w[..., 8] = 0.0  # off-route
    nodes_w[..., 9] = torch.tensor([[0.75, -0.75]])  # cross-track
    nodes_w[..., 21] = 2.0  # non-isolated
    prev_ct = torch.tensor([[0.74, -0.74]])
    rh_s8 = corridor_recovery_heading(nodes_w, prev_ct, 6.0, recover_off_course=True, s8_shield=True)
    assert float(rh_s8[0, 0]) < -0.5 and float(rh_s8[0, 1]) > 0.5
    torch.testing.assert_close(rh_s8[0, 0], -rh_s8[0, 1], atol=1e-6, rtol=1e-6)

    # 4. v8.0 axis-decoupled upstream_decongestion_risk(speed_alt_only=True):
    # Exact ZERO gradient on heading magnitude AND heading mode logit, nonzero gradients on speed & altitude!
    angles = torch.linspace(0.0, 2.0 * torch.pi * 4 / 5, 5)
    dist0 = 185.0 * 150.0
    pos_hub = torch.stack((dist0 * angles.cos(), dist0 * angles.sin(), torch.full_like(angles, 152.4)), dim=-1).unsqueeze(0)
    dir_hub = torch.stack((-angles.cos(), -angles.sin()), dim=-1).unsqueeze(0)
    spd5 = torch.full((1, 5), 185.0)
    vs5 = torch.zeros((1, 5))
    phys_hub = (pos_hub, dir_hub, spd5, vs5, spd5, spd5, pos_hub[..., 2].clone())
    act5 = torch.ones((1, 5), dtype=torch.bool)
    logits5 = torch.zeros((1, 5, 4), requires_grad=True)
    ctrls5 = torch.tensor([[[0.1, 0.1, 0.2], [-0.1, -0.1, -0.2], [0.05, 0.0, 0.1], [0.0, 0.05, -0.1], [-0.05, 0.0, 0.15]]],
                          requires_grad=True)
    u_sa = upstream_decongestion_risk(phys_hub, act5, logits5.softmax(dim=-1), ctrls5, speed_alt_only=True)
    u_sa.mean().backward()
    assert float(ctrls5.grad[..., 2].abs().max()) == 0.0
    assert float(logits5.grad[..., 3].abs().max()) < 1e-7
    assert float(ctrls5.grad[..., :2].abs().sum()) > 1e-4
    assert float(logits5.grad[..., :3].abs().sum()) > 1e-4

    # CLI flags
    pargs = pair_parser().parse_args(["--baseline", str(tmp_path / "b.pt"), "--output", str(tmp_path / "o"), "--s8-shield"])
    assert pargs.s8_shield
    targs = train_parser().parse_args([
        "--plan", "b", "--output", str(tmp_path / "v8"),
        "--upstream-congestion-weight", "0.12", "--upstream-speed-alt-only", "--s8-shield",
    ])
    assert targs.upstream_speed_alt_only and targs.s8_shield


def test_entry_gate_metering_prevents_spawn_overlap():
    rl_gpu = pytest.importorskip("bluesky.rl_gpu")
    from envs.bluesky_plan_b import GeoTorchBlueSky

    cfg = rl_gpu.TorchVecEnvConfig(num_envs=1, max_aircraft=4, sim_dt=0.5, control_dt=6.0,
                                   device="cpu", dtype=torch.float64, seed=42)
    env = GeoTorchBlueSky(cfg, family="full_mixture", timed_departures=True)
    env.reset()
    # Place slot 1 queued at t=0.5s directly on top of live slot 0 (4.5 km away, same altitude)
    env.state.active[0] = torch.tensor([True, False, False, False])
    env.pending[0] = torch.tensor([False, True, False, False])
    env.departures[0] = torch.tensor([0.0, 0.5, 0.0, 0.0])
    env.state.lat[0, 1] = env.state.lat[0, 0] + (4500.0 / 111_194.9)
    env.state.lon[0, 1] = env.state.lon[0, 0]
    env.state.alt[0, 1] = env.state.alt[0, 0]
    env.state.sel_alt[0, 1] = env.state.alt[0, 0]
    env.state.hdg[0, 0] = 0.0; env.state.hdg[0, 1] = 180.0
    env.state.gseast[0, 0] = 0.0; env.state.gsnorth[0, 0] = 0.0
    env.distinct = ~torch.eye(4, dtype=torch.bool)
    due = torch.tensor([[False, True, False, False]])
    # Must HOLD slot 1 (not release on top of slot 0!)
    assert not bool(env._filter_entry_gate(env.state, due)[0, 1])
    # Once vertically separated by >= 300 ft (91.44 m), release is cleared immediately!
    env.state.alt[0, 1] = env.state.alt[0, 0] + 91.5
    assert bool(env._filter_entry_gate(env.state, due)[0, 1])
    # Same altitude but >= 10 km away and diverging -> release is cleared immediately!
    env.state.alt[0, 1] = env.state.alt[0, 0]
    env.state.lat[0, 1] = env.state.lat[0, 0] + (10_000.0 / 111_194.9)
    env.state.hdg[0, 1] = 0.0
    assert bool(env._filter_entry_gate(env.state, due)[0, 1])


def test_corridor_boundary_shield_stops_wall_exit_and_preserves_mirror_symmetry():
    from envs.bluesky_safety import corridor_boundary_shield
    from models.graphformer import mirror_observations

    pos = torch.tensor([[[-50_000.0, 0.0, 152.4], [50_000.0, 0.0, 152.4]]])
    dir_ = torch.tensor([[[0.34, 0.94], [-0.34, 0.94]]])
    spd = torch.full((1, 2), 200.0)
    vs = torch.zeros((1, 2))
    state = PhysicalState(pos, dir_, spd, vs, spd, spd, pos[..., 2].clone())
    active = torch.ones((1, 2), dtype=torch.bool)
    # Aircraft 0 at +0.86 cross-track drifting outward (+15 deg); aircraft 1 mirror image at -0.86 drifting -15 deg
    nodes = torch.zeros((1, 2, 24))
    nodes[..., 0] = 200.0 / 220.0
    nodes[..., 5] = torch.tensor([[-0.26, 0.26]])  # sin(hdg_err)
    nodes[..., 6] = 0.966
    nodes[..., 8] = 0.0  # off-route
    nodes[..., 9] = torch.tensor([[0.86, -0.86]])  # near corridor wall
    ctrl0 = torch.zeros((1, 2, 3))
    out = corridor_boundary_shield(state, ctrl0, active, nodes)
    # Aircraft 0 must turn sharply left (negative hdg) and aircraft 1 symmetrically right (positive hdg)!
    assert float(out[0, 0, 2]) <= -1.0 and float(out[0, 1, 2]) >= 1.0
    torch.testing.assert_close(out[0, 0, :2], out[0, 1, :2], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out[0, 0, 2], -out[0, 1, 2], atol=1e-6, rtol=1e-6)
    # Full east-west mirror check
    mn, _ = mirror_observations(nodes, torch.zeros((1, 2, 2, 18)))
    pos_m = pos.clone(); pos_m[..., 0] *= -1
    dir_m = dir_.clone(); dir_m[..., 0] *= -1
    state_m = PhysicalState(pos_m, dir_m, spd, vs, spd, spd, pos_m[..., 2].clone())
    out_m = corridor_boundary_shield(state_m, ctrl0, active, mn)
    torch.testing.assert_close(out[..., :2], out_m[..., :2], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out[..., 2], -out_m[..., 2], atol=1e-6, rtol=1e-6)


def test_non_symmetric_random_airspace_scenarios_and_real_mixture():
    from math import cos, radians
    from envs.bluesky_graph import METRES_PER_DEGREE

    lat0, lon0 = 41.0, -92.5
    mlon = METRES_PER_DEGREE * cos(radians(lat0))
    for fam in ("random_free_flight", "asymmetric_multi_hub", "terminal_mixed_flow"):
        for ac, half_km, timed in ((24, 150.0, False), (50, 200.0, True), (80, 200.0, True)):
            rng = torch.Generator().manual_seed(95001)
            r = sample_routes(fam, 4, ac, lat0, lon0, half_km, rng, "cpu", timed_departures=timed)
            assert r.latitude.shape == (4, ac) and torch.isfinite(r.latitude).all()
            # Zero t=0 spawn overlap (< 8.4 km at same altitude) even at 80 aircraft/scene!
            spawn_now = r.active & (r.departure_seconds <= 0.0)
            pos = torch.stack(((r.longitude - lon0) * mlon, (r.latitude - lat0) * METRES_PER_DEGREE), dim=-1)
            dh = torch.linalg.vector_norm(pos.unsqueeze(-2) - pos.unsqueeze(-3), dim=-1)
            dv = (r.altitude_ft.unsqueeze(-1) - r.altitude_ft.unsqueeze(-2)).abs()
            pairs = spawn_now.unsqueeze(-1) & spawn_now.unsqueeze(-2) & ~torch.eye(ac, dtype=torch.bool).unsqueeze(0)
            assert not (pairs & (dh < 8400.0) & (dv < 299.9)).any(), f"Spawn overlap in {fam} ac={ac}"
            # Verify true non-symmetry (varied start radii & non-zero altitude diversity)
            radii = pos.norm(dim=-1)
            assert float(radii.std()) > 5_000.0
    # Verify real_airspace_mixture spans variable counts and all 3 categories
    rm = sample_routes("real_airspace_mixture", 128, 36, lat0, lon0, 150.0, torch.Generator().manual_seed(77), "cpu", timed_departures=True)
    counts = rm.active.sum(dim=-1)
    assert int(counts.min()) >= 8 and int(counts.max()) == 36
    assert set(rm.category.unique().tolist()) == {0, 1, 2}


def test_plan_a_applies_per_aircraft_vsdef_and_bankdef_kinematics(monkeypatch):
    """Verify GeoNativeBlueSky._create_aircraft & _build_observations wire per-ICAO vs_def & bank_def."""
    import importlib
    import sys
    import types
    import numpy as np
    from envs.bluesky_fleet import AIRCRAFT_SPECS

    if "bluesky.rl" not in sys.modules:
        try:
            importlib.import_module("bluesky.rl")
        except ModuleNotFoundError:
            fake_bs = sys.modules.get("bluesky") or types.ModuleType("bluesky")
            fake_rl = types.ModuleType("bluesky.rl")
            fake_rl.BatchedBlueSkyEnv = object
            fake_rl.set_commands_direct = lambda *a, **kw: None
            fake_be = types.ModuleType("bluesky.rl.batched_env")
            fake_be._bearing_deg = lambda *a, **kw: np.zeros_like(a[0], dtype=np.float64)
            fake_be._haversine_km = lambda *a, **kw: np.zeros_like(a[0], dtype=np.float64)
            fake_tools = types.ModuleType("bluesky.tools")
            fake_aero = types.ModuleType("bluesky.tools.aero")
            fake_aero.Rearth = 6371000.0
            fake_aero.ft = 0.3048
            fake_aero.kts = 0.514444
            monkeypatch.setitem(sys.modules, "bluesky", fake_bs)
            monkeypatch.setitem(sys.modules, "bluesky.rl", fake_rl)
            monkeypatch.setitem(sys.modules, "bluesky.rl.batched_env", fake_be)
            monkeypatch.setitem(sys.modules, "bluesky.tools", fake_tools)
            monkeypatch.setitem(sys.modules, "bluesky.tools.aero", fake_aero)
    from envs import bluesky_plan_a as bpa

    class _FakeRoute:
        def __init__(self):
            self.wpname = []
        def addwpt_simple(self, idx, name, *_args):
            self.wpname.append(name)
            return len(self.wpname) - 1
        def direct(self, idx, name):
            pass

    class _FakeAP:
        def __init__(self, n):
            self.vsdef = np.full(n, 7.62, dtype=np.float64)
            self.bankdef = np.full(n, np.deg2rad(25.0), dtype=np.float64)
            self.route = [_FakeRoute() for _ in range(n)]
        def selhdgcmd(self, idx, hdg):
            pass

    class _FakeTraf:
        def __init__(self):
            self.ntraf = 0
            self.ap = _FakeAP(0)
            self.swlnav = np.zeros(0, dtype=bool)
        def cre(self, acids, actype, **_kwargs):
            n = len(acids)
            self.ntraf = n
            self.ap = _FakeAP(n)
            self.swlnav = np.ones(n, dtype=bool)

    fake_traf = _FakeTraf()
    monkeypatch.setattr(bpa.bs, "traf", fake_traf, raising=False)

    env = bpa.GeoNativeBlueSky.__new__(bpa.GeoNativeBlueSky)
    env.cfg = type("Cfg", (), {"actype": "B737"})()
    env._uid_counter = 0
    env.launched_aircraft = 0
    for name in ("ac_env_id", "ac_slot", "ac_orig_lat", "ac_orig_lon", "ac_goal_lat", "ac_goal_lon",
                 "ac_route_hdg", "ac_target_alt_ft"):
        setattr(env, name, np.zeros(0, dtype=np.float64))

    types = ["DH8D", "0B744", "B737", "C550"]
    n = len(types)
    env._create_aircraft(
        0, np.arange(n, dtype=np.int32),
        np.full(n, 52.0), np.full(n, 4.0),
        np.full(n, 52.5), np.full(n, 4.5),
        np.full(n, 20000.0), np.full(n, 230.0), np.zeros(n),
        actypes=types,
    )
    for i, tname in enumerate(types):
        spec = AIRCRAFT_SPECS[tname]
        assert abs(float(fake_traf.ap.vsdef[i]) - spec.vs_def_mps) < 1e-6
        assert abs(float(np.rad2deg(fake_traf.ap.bankdef[i])) - spec.bank_def_deg) < 1e-6






















