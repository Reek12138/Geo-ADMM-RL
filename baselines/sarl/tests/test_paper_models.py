from io import BytesIO
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from queue import Queue
import random
import sys
from threading import Event
from types import SimpleNamespace

import torch
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "third_party" / "SARL")]

from device_replay import DeviceReplay
import summarize_evaluation
from paper_alignment import GraphAttention, SparseActor, apply_sparse_commands
from paper_ctde import (
    CentralAgent, JointCritic, Observation, PerAgentCritic, goal_heading_error,
    pack_learner_batch, pack_observations, populate_navigation, populate_physics_neighbors, route_correction,
    secondary_altitude_penalty, small_clear_heading,
)
from parallel_ctde import RolloutCollector, publish_latest
from prepare_figure4_routes import REVERSED_ROWS, corrected_route_bytes
from run_sarl import install_atmosphere_cache, paper_neighbors, public_route, route_payload
from plugins.Multi_Agent.Normalizer_GAT import AircraftStateNormalizer


def test_paper_neighbors_preserve_cutoff_ties_and_independent_records():
    lon = np.degrees(np.array([0, 10, -10, 20, 20.0001, -19]) / 6371)
    traffic = SimpleNamespace(id=["own", "first", "second", "edge", "outside", "near"],
                              lat=np.zeros(len(lon)), lon=lon,
                              cas=np.arange(len(lon)), alt=np.zeros(len(lon)), hdg=np.zeros(len(lon)))

    def distance_km(_lat1, lon1, _lat2, lon2):
        # Make the intended 20 km comparison exact on the equator.
        return round(abs(math.radians(lon2 - lon1)) * 6371, 8)

    result = paper_neighbors(traffic, 6, distance_km)
    assert [row[5] for row in result["own"]] == ["first", "second", "near", "edge"]
    assert [row[5] for row in paper_neighbors(traffic, 2, distance_km)["own"]] == ["first", "second"]
    result["own"][0].append(1.0)
    assert all(len(row) == 6 for row in result["edge"])


def test_atmosphere_cache_preserves_exact_conversion_and_independent_arrays(tmp_path):
    original = ROOT / "third_party/SARL/bluesky/tools/aero.py"
    copied = tmp_path / "aero.py"
    copied.write_bytes(original.read_bytes())
    install_atmosphere_cache(copied)
    baseline = {"__name__": "reference_aero"}
    optimized = {"__name__": "cached_aero"}
    exec(compile(original.read_bytes(), str(original), "exec"), baseline)
    exec(compile(copied.read_bytes(), str(copied), "exec"), optimized)

    altitude = np.array([-200.0, 6200.0, 11000.0, 16500.0])
    cas = np.array([100.0, 125.0, 155.0, 180.0])
    for values in (altitude, altitude[::-1], altitude.astype(np.float32), altitude[0]):
        left = baseline["vatmos"](values)
        right = optimized["vatmos"](values)
        for old, cached in zip(left, right, strict=True):
            np.testing.assert_array_equal(old, cached)
    pressure, _, _ = optimized["vatmos"](altitude)
    pressure[0] = 0
    np.testing.assert_equal(optimized["vatmos"](altitude)[0][0], baseline["vatmos"](altitude)[0][0])
    altitude[0] += 100
    np.testing.assert_array_equal(optimized["vcas2tas"](cas, altitude), baseline["vcas2tas"](cas, altitude))
    assert optimized["_cached_vatmos"].cache_info().hits > 0


def test_device_replay_preserves_fifo_and_exact_batches_with_staging_and_restore():
    rng = np.random.default_rng(19)

    def make_observation(count, width):
        ego = rng.normal(size=(count, 20)).astype(np.float32)
        mask = np.zeros((count, 4), dtype=np.bool_)
        mask[:, :width] = True
        neighbors = rng.normal(size=(count, 4, 15)).astype(np.float32) * mask[..., None]
        labels = np.tile(np.array([3, 0.25], dtype=np.float32), (count, 1))
        return Observation(ego, neighbors, mask, labels, None)

    def transition(index):
        count = index % 5 + 1
        current = make_observation(count, index % count)
        following = make_observation(index % (count + 1), index % count)
        return (current, rng.normal(size=(count, 3)).astype(np.float32), list(range(count)),
                following, [-1] * (count - 1) + [0 if len(following.ego) else -1])

    def compare_batches(expected, actual):
        for expected_state, actual_state in ((expected.current, actual.current), (expected.following, actual.following)):
            for first, second in zip(expected_state, actual_state, strict=True):
                assert torch.equal(first, second)
        for field in ("action", "reward", "terminal", "navigation", "shield_reference"):
            assert torch.equal(getattr(expected, field), getattr(actual, field))

    replay = DeviceReplay(7, 3, "cpu", True, True)
    committed = []
    for offset in range(0, 30, 3):
        incoming = [transition(i) for i in range(offset, offset + 3)]
        replay.stage(incoming)
        for item in incoming:
            replay.commit(item)
            committed = (*committed[-6:], item)
            random.seed(offset)
            baseline = pack_learner_batch(random.sample(committed, len(committed)), "cpu", True, True, True)
            random.seed(offset)
            sampled = replay.sample(len(committed))
            compare_batches(baseline, sampled)
    restored = DeviceReplay(7, 2, "cpu", True, True)
    restored.restore(replay.buffer)
    random.seed(offset)
    compare_batches(baseline, restored.sample(7))

    agent = CentralAgent(20, 15, 32, 3, "cpu")
    agent.enable_per_agent_critic()
    agent.route_aux_weight = agent.shield_aux_weight = 10
    agent.lr_decay_updates = 20
    agent.optimizer_updates = 10
    second = deepcopy(agent)
    torch.manual_seed(15)
    expected = agent.update_batch(baseline)
    torch.manual_seed(15)
    actual = second.update_batch(sampled)
    assert expected == actual
    assert actual["actor_learning_rate"] == pytest.approx(0.55e-4)
    assert actual["critic_learning_rate"] == pytest.approx(1.65e-4)
    assert all(torch.equal(p, q) for p, q in zip(agent.actor.parameters(), second.actor.parameters(), strict=True))


def test_rollout_collector_keeps_episode_boundary_with_terminal_tick():
    inbox, outbox = Queue(), Queue()
    collector = RolloutCollector(inbox, outbox, 0, None, 2, Event())
    collector.version = 7
    first, terminal = object(), object()
    collector.record(first)
    collector.tick(episode_finished=False)
    collector.record(terminal)
    collector.tick(episode_finished=True)
    assert outbox.get_nowait() == ("ticks", 0, 7, [(first, False), (terminal, True)])
    assert collector.transition is None and not collector.ticks


def test_publish_latest_replaces_queued_policy():
    inbox = Queue(maxsize=1)
    publish_latest(inbox, (10, 1.0, b"old"))
    publish_latest(inbox, (42, 0.9, b"new"))
    assert inbox.get_nowait() == (42, 0.9, b"new")


def test_paper_profiles_default_to_corrected_routes_with_upstream_opt_out():
    for case in (2, 3):
        original = np.load(public_route(case), allow_pickle=False)
        options = SimpleNamespace(case=case, mode="evaluate", route_file=None,
                                  inference_profile="paper-ctde", upstream_routes=False)
        payload, directions = route_payload(options)
        assert directions == "figure4"
        corrected = np.load(BytesIO(payload), allow_pickle=False)
        flipped = list(REVERSED_ROWS[case])
        unchanged = [row for row in range(len(original)) if row not in flipped]
        np.testing.assert_array_equal(corrected[flipped, :2], original[flipped, 2:4])
        np.testing.assert_array_equal(corrected[flipped, 2:4], original[flipped, :2])
        np.testing.assert_array_equal(corrected[unchanged], original[unchanged])
        options.upstream_routes = True
        assert route_payload(options) == (None, "upstream")
        options.upstream_routes = False
        options.inference_profile = "source"
        assert route_payload(options) == (None, "upstream")
        options.inference_profile = "paper-ctde"
        options.route_file = public_route(case)
        assert route_payload(options) == (options.route_file.read_bytes(), "explicit")


def test_attention_ignores_padding_and_handles_empty_neighbors():
    torch.manual_seed(0)
    attention = GraphAttention(20, 15, 128)
    ego = torch.randn(2, 20)
    neighbors = torch.randn(2, 3, 15)
    mask = torch.tensor([[True, False, True], [False, False, False]])
    context, weights = attention(ego, neighbors, mask)
    assert torch.count_nonzero(context[1]) == 0
    assert torch.count_nonzero(weights[~mask]) == 0
    permutation = [2, 0, 1]
    reordered, _ = attention(ego, neighbors[:, permutation], mask[:, permutation])
    torch.testing.assert_close(context, reordered)


def test_joint_attention_matches_repeated_peers_and_gradients():
    torch.manual_seed(17)
    attention = GraphAttention(23, 23, 128)
    nodes = torch.randn(3, 5, 23, requires_grad=True)
    alive = torch.tensor([[True, True, True, False, False],
                          [True, False, False, False, False],
                          [False, False, False, False, False]])
    adjacency = alive[:, None, :] & ~torch.eye(5, dtype=torch.bool)
    peers = nodes[:, None].expand(-1, 5, -1, -1).flatten(0, 1)
    reference, _ = attention(nodes.flatten(0, 1), peers, adjacency.flatten(0, 1))
    reference = reference.reshape(3, 5, -1)
    context = attention.joint_context(nodes, adjacency)
    torch.testing.assert_close(context, reference)
    assert torch.count_nonzero(context[1, 0]) == 0
    assert torch.count_nonzero(context[2]) == 0
    coefficients = torch.randn_like(context)
    inputs = (nodes, *attention.parameters())
    old_gradients = torch.autograd.grad((reference * coefficients).sum(), inputs)
    new_gradients = torch.autograd.grad((context * coefficients).sum(), inputs)
    for actual, expected in zip(new_gradients, old_gradients, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)


def test_router_executes_sampled_axis_and_retains_gradient():
    torch.manual_seed(0)
    actor = SparseActor(20, 15, 128)
    ego = torch.randn(32, 20)
    neighbors = torch.randn(32, 3, 15)
    mask = torch.ones(32, 3, dtype=torch.bool)
    action, mode, _, _ = actor.route(ego, neighbors, mask)
    for row, chosen in zip(action, mode, strict=True):
        nonzero = row.nonzero().flatten()
        assert nonzero.numel() <= 1
        if nonzero.numel():
            assert nonzero.item() == chosen.item() - 1
    action.sum().backward()
    assert torch.count_nonzero(actor.router.weight.grad) > 0
    actor.eval()
    torch.testing.assert_close(actor.route(ego, neighbors, mask)[0],
                               actor.route(ego, neighbors, mask)[0])


def test_centralized_value_is_permutation_and_padding_invariant():
    torch.manual_seed(0)
    critic = JointCritic(128)
    ego = torch.randn(2, 4, 20)
    actions = torch.randn(2, 4, 3)
    active = torch.tensor([[True, True, True, False], [True, False, True, False]])
    value = critic(ego, actions, active)
    permutation = [3, 0, 2, 1]
    torch.testing.assert_close(value, critic(ego[:, permutation], actions[:, permutation],
                                              active[:, permutation]))
    ego[:, 3] = 1e3
    actions[:, 3] = 1e3
    torch.testing.assert_close(value, critic(ego, actions, active))


def test_per_agent_value_uses_local_edges_and_masks_joint_padding():
    torch.manual_seed(0)
    critic = PerAgentCritic(32)
    ego = torch.randn(1, 3, 20)
    action = torch.randn(1, 3, 3)
    alive = torch.tensor([[True, True, False]])
    edges = torch.randn(1, 3, 2, 15)
    mask = torch.tensor([[[True, False], [True, False], [False, False]]])
    original = critic(ego, action, alive, edges, mask)
    ego[:, 2] = 999
    edges[:, :, 1] = 999
    torch.testing.assert_close(original[alive], critic(ego, action, alive, edges, mask)[alive])
    edges[:, 0, 0] = 0
    changed = critic(ego, action, alive, edges, mask)
    assert not torch.isclose(original[0, 0], changed[0, 0])
    torch.testing.assert_close(original[0, 1], changed[0, 1])


def test_training_pack_removes_only_universally_masked_neighbor_suffix():
    rng = np.random.default_rng(17)
    ego = rng.standard_normal((2, 20), dtype=np.float32)
    neighbors = rng.standard_normal((2, 17, 15), dtype=np.float32)
    mask = np.zeros((2, 17), dtype=np.bool_)
    mask[1, 3] = True
    observation = Observation(ego, neighbors, mask)
    empty = Observation(ego[:0], neighbors[:0], mask[:0])
    device = torch.device("cpu")
    packed_ego, packed_neighbors, packed_mask, alive = pack_observations([empty, observation], device)
    assert packed_neighbors.shape == (2, 2, 4, 15)
    assert alive.tolist() == [[False, False], [True, True]]
    torch.testing.assert_close(packed_mask[1], torch.from_numpy(mask[:, :4]))
    torch.testing.assert_close(packed_neighbors[1], torch.from_numpy(neighbors[:, :4]))

    attention = GraphAttention(20, 15, 32)
    old, _ = attention(torch.from_numpy(ego), torch.from_numpy(neighbors), torch.from_numpy(mask))
    new, _ = attention(packed_ego[1], packed_neighbors[1], packed_mask[1])
    torch.testing.assert_close(old, new)
    _, all_empty, empty_mask, _ = pack_observations([empty, empty], device)
    assert all_empty.shape == (2, 1, 1, 15) and not empty_mask.any()


def test_secondary_altitude_penalty_only_applies_to_new_close_approaches():
    ego = torch.zeros(1, 6, 20)
    ego[..., 3] = (20510 - 20500) / 500
    neighbors = torch.zeros(1, 6, 1, 15)
    neighbors[..., 3] = -1  # 20,000 ft
    neighbors[0, 2, 0, 14] = 0.15  # 3 km DCPA
    neighbors[0, 3, 0, 6] = 1  # initial altitude proximity
    neighbors[0, 4, 0, 13] = .75  # 90 s TCPA
    mask = torch.tensor([[[True], [True], [True], [True], [True], [False]]])
    actions = torch.zeros(1, 6, 3)
    actions[..., 1] = torch.tensor([-.97, .97, -.97, -.97, -.97, -.97])
    actions.requires_grad_()
    loss, count = secondary_altitude_penalty(ego, neighbors, mask, actions)
    assert count.item() == 1
    torch.testing.assert_close(loss, torch.tensor((300 - 219) / 300))
    loss.backward()
    assert actions.grad[0, 0, 1] < 0
    assert torch.count_nonzero(actions.grad) == 1


def test_per_agent_update_handles_departures_and_empty_next_state():
    def observations(count):
        return Observation(np.zeros((count, 20), np.float32),
                           np.zeros((count, 2, 15), np.float32),
                           np.zeros((count, 2), np.bool_))

    agent = CentralAgent(20, 15, 32, 3, torch.device("cpu"))
    agent.enable_per_agent_critic()
    conflict = observations(2)
    conflict.neighbors[0, 0, 6] = 1
    conflict.mask[0, 0] = True
    conflict.shield_reference = np.array([[2, 1.0], [-1, 0.0]], dtype=np.float32)
    transitions = [
        (conflict, np.zeros((2, 3)), [-50, 0], observations(1), [-1, 0]),
        (observations(1), np.zeros((1, 3)), [200], observations(0), [-1]),
    ]
    metrics = agent.update(transitions)
    assert all(np.isfinite(x) for x in metrics.values())
    agent.risk_loss_multiplier = 8
    agent.shield_aux_weight = 3
    agent.route_aux_weight = 2
    conflict.navigation = np.array([[-1, 0.0], [0, 0.0]], dtype=np.float32)
    critic_gradient_calls = []
    parameter = next(agent.critic.parameters())
    hook = parameter.register_hook(lambda gradient: critic_gradient_calls.append(gradient))
    metrics = agent.update(transitions)
    hook.remove()
    assert all(np.isfinite(x) for x in metrics.values())
    assert len(critic_gradient_calls) == 1 and parameter.requires_grad
    assert metrics["conflict_aircraft_in_batch"] == 1
    np.testing.assert_allclose(metrics["conflict_loss_weight_share"], 8 / 10)
    assert metrics["shield_reference_labels"] == 1
    assert metrics["navigation_hold_labels"] == 1
    assert metrics["shield_reference_loss"] > 0


def test_physics_neighbor_head_on_closest_approach_and_padding():
    traffic = SimpleNamespace(id=["KL0", "KL1"], lat=np.zeros(2), lon=np.array([0.0, 0.01]),
                              trk=np.array([90, 270]), gs=np.array([100.0, 100.0]))
    states = {"KL0": {"neigh": np.zeros((2, 15), dtype=np.float32)}}
    populate_physics_neighbors(states, {"KL0": [[0, 0.01, 0, 0, 270, "KL1"]]}, traffic, 120)
    values = states["KL0"]["neigh"]
    np.testing.assert_allclose(values[0, 12:], [1, np.deg2rad(0.01) * 6_371_000 / 200 / 120, 0], atol=1e-7)
    assert not values[1].any()


def test_navigation_teacher_distinguishes_hold_correction_and_conflict():
    route = [40, -95, 40, -92, 90]
    assert route_correction(40, -94, 90, route, 15) == 0
    assert route_correction(40.05, -94, 90, route, 15) > 0
    assert route_correction(39.95, -94, 90, route, 15) < 0
    traffic = SimpleNamespace(id2idx=lambda acid: 0, swlnav=[True], lat=[40], lon=[-94], hdg=[90])
    state = {"ego": np.zeros(20), "neigh": np.zeros((1, 15)), "mask": np.ones(1)}
    populate_navigation({"KL0": state}, traffic, [route], {}, 15, teach=True)
    assert state["navigation"] == (0, 0) and state["ego"][17] == 1
    state["neigh"][0, 6] = 1
    populate_navigation({"KL0": state}, traffic, [route], {}, 15, teach=True)
    assert state["navigation"] == (-1, 0)
    traffic.swlnav[0] = False
    state["neigh"][0, 6] = 0
    normalizer = AircraftStateNormalizer()
    state["ego"], _ = normalizer.normalize_own_state_with_route(
        [40, -94, 250, 20500, 90, 0, 100, 96, 6], route[:4], 20500, 0,
    )
    state["ego"] = np.asarray(state["ego"])
    populate_navigation({"KL0": state}, traffic, [route], {}, 15, teach=True, goal_reference=True)
    assert state["navigation"][0] == 3
    np.testing.assert_allclose(state["navigation"][1], 6 / 15)


@pytest.mark.parametrize("heading,bearing,wanted", [(90, 90, 0), (90, 84, -6), (355, 4, 9), (4, 355, -9)])
def test_goal_heading_error_uses_aircraft_relative_bearing(heading, bearing, wanted):
    normalizer = AircraftStateNormalizer()
    ego, _ = normalizer.normalize_own_state_with_route(
        [40, -94, 250, 20500, heading, 0, 100, bearing, wanted],
        (40, -95, 40, -92), 20500, 0,
    )
    ego[17] = 0.0  # Manual flight replaces the upstream ego flag with LNAV.
    np.testing.assert_allclose(goal_heading_error(np.asarray([ego])), [wanted], atol=1e-12)


def test_heading_deadzone_preserves_conflicts_and_manual_course_correction():
    raw = np.array([[0, 0, 0.04], [0, 0, -0.04], [0, 0, 0.04],
                    [0, 0, 0.04], [0, 0, 0.08], [0, 1, 0]])
    modes = np.array([3, 3, 3, 3, 3, 2])
    ego = np.zeros((6, 20))
    ego[:, 17] = [1, 0, 0, 1, 1, 1]
    yaw = np.radians([20, 1, 20, 0, 0, 0])
    ego[:, 14:16] = np.column_stack((np.sin(yaw), np.cos(yaw)))
    conflicts = np.array([False, False, False, True, False, False])
    np.testing.assert_array_equal(small_clear_heading(raw, modes, ego, conflicts, 5, 0.25),
                                  [True, True, False, False, False, False])


def test_table1_uses_independent_training_seed_means_and_paired_flows(tmp_path, monkeypatch):
    flows = [41, 42]
    protocol = {"flow_seeds": flows, "recover_kss_route": True, "cases": {}}
    simulations = {}

    def create_evaluations(folder, case, route_hash, actor, shield, base):
        folders = []
        for offset, seed in enumerate(flows):
            run = folder / f"sim-{seed}"
            run.mkdir(parents=True)
            (run / "config_resolved.json").write_text(json.dumps({
                "physics_neighbors": True, "navigation_state": True,
            }))
            group = (case, "actor" if actor else "hold-control", shield, shield, 0.05, False, 0,
                     route_hash, "deterministic", 0.0, 0.0)
            simulations[run] = group, {
                "seed": seed, "run": str(run), "checkpoint": str(actor) if actor else None,
                "success_percent": base + offset,
            }
            folders.append(str(run))
        return folders

    for case in (1, 2, 3):
        folder = tmp_path / str(case)
        route_hash = sha256(corrected_route_bytes(public_route(case), case)).hexdigest() if case != 1 else ""
        section = {"hold_kss": create_evaluations(folder / "hold", case, route_hash, None, True, 85)}
        for role in ("sarl", "no_kss"):
            section[role] = []
            for index in range(5):
                training = folder / role / str(index)
                training.mkdir(parents=True)
                (training / "learner_config.json").write_text(json.dumps({"environment": {
                    "case": case, "seed": index, "init_actor": None, "resume_from": None,
                    "physics_neighbors": True, "navigation_state": True, "per_agent_critic": True,
                    "upstream_routes": False, "route_file": None, "without_kss": role == "no_kss",
                }}))
                actor = training / "actor.pth"
                actor.write_bytes(str(training).encode())
                evaluations = create_evaluations(training, case, route_hash, actor, role == "sarl", 80 + 2 * index)
                section[role].append({"training": str(training), "evaluations": evaluations})
        protocol["cases"][str(case)] = section

    monkeypatch.setattr(summarize_evaluation, "read_run", lambda path, weights: simulations[path])
    manifest = tmp_path / "table.json"
    manifest.write_text(json.dumps(protocol))
    result = summarize_evaluation.table1_comparison(manifest, None)
    assert result["paper_operational_cost"] is None
    assert len(result["table"]) == 9
    case1_sarl = result["table"][1]
    estimate = case1_sarl["scores"]["success_percent"]
    assert estimate["mean"] == 84.5
    assert estimate["sample_std"] == pytest.approx(10 ** 0.5)
    assert estimate["measured_seeds"] == 5

    protocol["cases"]["1"]["sarl"][1] = protocol["cases"]["1"]["sarl"][0]
    manifest.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="Duplicate training seed or Actor"):
        summarize_evaluation.table1_comparison(manifest, None)


def test_hold_keeps_autopilot_and_speed_cost_reflects_clipping():
    commands = []
    cfg = SimpleNamespace(max_speed_delta=4.5, max_alt_delta=300, max_hdg_delta=5,
                          limits={"speed": (200, 300), "alt": (20000, 21000)})
    controller = SimpleNamespace(cfg=cfg, _write_scn_log=lambda command: None)
    traffic = SimpleNamespace(id2idx=lambda acid: 0, cas=[299 / 1.9439],
                              alt=[20500 / 3.28084], hdg=[90])
    stack = SimpleNamespace(stack=commands.append)
    assert apply_sparse_commands(controller, traffic, stack, "KL0", [0, 0, 0]) == [0, 0, 0]
    assert commands == []
    applied = apply_sparse_commands(controller, traffic, stack, "KL0", [1, 0, 0])
    assert commands == ["SPD KL0 300.000000"]
    torch.testing.assert_close(torch.tensor(applied), torch.tensor([1 / 4.5, 0, 0]))
