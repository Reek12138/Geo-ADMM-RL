"""Run the public SARL controller in an isolated, bounded BlueSky session."""

import argparse
from hashlib import sha256
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "third_party" / "SARL"
ACTION_NAMES = ("speed", "altitude", "heading")


def install_atmosphere_cache(source_file):
    source = source_file.read_text()
    definition = "def vatmos(h):  # h in m"
    next_function = "def vtemp(h):"
    if source.count(definition) != 1 or source.count(next_function) != 1:
        raise RuntimeError("Unexpected atmosphere implementation in the BlueSky copy")
    source = source.replace(definition, "def _uncached_vatmos(h):  # h in m")
    source = source.replace(next_function, """from functools import lru_cache


@lru_cache(maxsize=8)
def _cached_vatmos(altitudes):
    return _uncached_vatmos(np.frombuffer(altitudes, dtype=np.float64))


def vatmos(h):
    # Exact input values and array length are encoded by the byte key.
    # Return independent results because BlueSky callers may keep or edit them.
    if type(h) is np.ndarray and h.ndim == 1 and h.dtype == np.float64:
        return tuple(value.copy() for value in _cached_vatmos(h.tobytes()))
    return _uncached_vatmos(h)


def vtemp(h):""")
    compile(source, str(source_file), "exec")
    source_file.write_text(source)


def prepare_simulation(output, case, sim_dt=0.05, cache_atmosphere=False):
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(output)
    Path("data").mkdir()
    for name in ("graphics", "html", "navdata", "performance"):
        Path("data", name).symlink_to(UPSTREAM / "data" / name, target_is_directory=True)
    for name in ("plugins", "routes"):
        Path(name).symlink_to(UPSTREAM / name, target_is_directory=True)

    scenario = f"Route{case}.scn"
    Path("scenario").mkdir()
    Path("scenario", scenario).symlink_to(UPSTREAM / "scenario" / scenario)
    # The public controller queues this missing filename on each episode reset.
    Path("scenario/DQN_3D.scn").symlink_to(scenario)
    settings = (UPSTREAM / "data/default.cfg").read_text()
    # The upstream default is a Python syntax error (an assignment to a comment).
    settings, replacements = re.subn(r"(?m)^enabled_plugins\s*=.*$", "enabled_plugins = []", settings)
    if replacements != 1:
        raise RuntimeError("Unexpected plugin setting in upstream default.cfg")
    settings, replacements = re.subn(r"(?m)^simdt\s*=.*$", f"simdt = {sim_dt}", settings)
    if replacements != 1:
        raise RuntimeError("Unexpected simulator step setting in upstream default.cfg")
    Path("settings.cfg").write_text(settings)
    # Both conflict hunks have an empty HEAD side. Retain the surrounding
    # complete limit-matrix implementation in a disposable BlueSky copy.
    shutil.copytree(UPSTREAM / "bluesky", Path("bluesky"))
    if cache_atmosphere:
        install_atmosphere_cache(Path("bluesky/tools/aero.py"))
    openap = Path("bluesky/traffic/performance/openap/perfoap.py")
    resolved, conflicts = re.subn(
        r"(?ms)^<<<<<<< HEAD\n=======\n.*?^>>>>>>> 0e26ca3fb6ff0a608117e16118273b3d309ebfc1\n",
        "",
        openap.read_text(),
    )
    if conflicts != 2:
        raise RuntimeError("Unexpected merge-conflict layout in upstream OpenAP")
    compile(resolved, str(openap), "exec")
    openap.write_text(resolved)
    if sys.version_info >= (3, 12):
        plugin_loader = Path("bluesky/tools/plugin.py")
        loader_source = plugin_loader.read_text()
        legacy = (
            "        mod    = imp.find_module(descr.module_name, [descr.module_path])\n"
            "        plugin = imp.load_module(descr.module_name, *mod)"
        )
        if loader_source.count(legacy) != 1:
            raise RuntimeError("Unexpected legacy BlueSky plugin loader")
        modern = (
            "        filename = path.join(descr.module_path, descr.module_name + '.py')\n"
            "        spec = importlib.util.spec_from_file_location(descr.module_name, filename)\n"
            "        plugin = importlib.util.module_from_spec(spec)\n"
            "        sys.modules[descr.module_name] = plugin\n"
            "        spec.loader.exec_module(plugin)"
        )
        loader_source = loader_source.replace("import imp\n", "import importlib.util\n")
        loader_source = loader_source.replace(legacy, modern)
        compile(loader_source, str(plugin_loader), "exec")
        plugin_loader.write_text(loader_source)
    return scenario


def configure_backend(requested_device, seed):
    import numpy as np
    import torch

    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but no CUDA GPU is visible")
        device_name = torch.cuda.get_device_name(0)
        device = torch.device("cuda:0")
    else:
        device_name = "CPU"
        device = torch.device("cpu")

    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # BlueSky predates NumPy 1.24. Scope alias restoration to this process.
    for alias, value in (("bool", np.bool_), ("int", int), ("float", float)):
        if alias not in np.__dict__:
            setattr(np, alias, value)
    return np, torch, device, device_name


def weights_changed(torch, initial, module):
    return any(
        not torch.equal(before, after.detach().cpu())
        for before, after in zip(initial, module.parameters(), strict=True)
    )


def package_versions():
    versions = {}
    for name in ("torch", "numpy", "matplotlib", "pandas", "scipy", "pyzmq", "msgpack"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def public_route(case):
    return UPSTREAM / "routes" / f"case_study_init_{case}.npy"


def route_payload(args):
    if args.route_file:
        return args.route_file.read_bytes(), "explicit"
    paper_profile = args.mode.startswith("train-paper-") or args.inference_profile.startswith("paper-")
    if args.case in (2, 3) and paper_profile and not args.upstream_routes:
        from prepare_figure4_routes import corrected_route_bytes

        return corrected_route_bytes(public_route(args.case), args.case), "figure4"
    return None, "upstream"


def paper_neighbors(traffic, limit, distance_km):
    import numpy as np

    if len(traffic.id) < 2 or limit == 0:
        return {acid: [] for acid in traffic.id}
    lat, lon = traffic.lat, traffic.lon
    radians = np.radians(lat.astype(np.float64, copy=False))
    delta_lat = np.radians((lat[None, :] - lat[:, None]).astype(np.float64, copy=False))
    delta_lon = np.radians((lon[None, :] - lon[:, None]).astype(np.float64, copy=False))
    cos_lat = np.cos(radians)
    hav = np.sin(delta_lat / 2) ** 2 + cos_lat[:, None] * cos_lat[None, :] * np.sin(delta_lon / 2) ** 2
    # Use the vector filter only to reject distant pairs. The original scalar
    # distance determines the inclusive cutoff and the ordering of candidates.
    prefilter = np.sin((20.0 + 1e-6) / (2 * 6371.0)) ** 2
    left, right = np.nonzero(np.triu(hav <= prefilter, 1))
    ranked = [[] for _ in traffic.id]
    for i, j in zip(left, right, strict=True):
        distance = distance_km(lat[i], lon[i], lat[j], lon[j])
        if distance <= 20.0:
            ranked[i].append((distance, j))
            ranked[j].append((distance, i))

    rows = [[lat[i], lon[i], traffic.cas[i] * 1.9439, traffic.alt[i] * 3.28084,
             traffic.hdg[i], acid] for i, acid in enumerate(traffic.id)]
    return {
        acid: [rows[j].copy() for _, j in sorted(ranked[i])[:limit]]
        for i, acid in enumerate(traffic.id)
    }


def run(args, collector=None):
    sys.dont_write_bytecode = True
    output = args.output.resolve()
    scenario = prepare_simulation(output, args.case, args.sim_dt, args.cache_atmosphere)
    np, torch, device, device_name = configure_backend(args.device, args.seed)
    route_path = public_route(args.case)
    route_override_hash = None
    payload, route_directions = route_payload(args)
    if payload is not None:
        route_path = output / "route_override.npy"
        route_path.write_bytes(payload)
        routes = np.load(route_path, allow_pickle=False)
        if routes.ndim != 2 or routes.shape[1] != 5 or not len(routes) or not np.isfinite(routes).all():
            raise ValueError("Expected a nonempty finite route array with five columns")
        route_override_hash = sha256(payload).hexdigest()
    evaluation = args.mode in ("infer", "evaluate")
    central = args.mode == "train-paper-ctde" or args.inference_profile == "paper-ctde"
    aligned = central or args.mode == "train-paper-aligned" or args.inference_profile == "paper-aligned"
    paper_params = aligned or args.mode == "train-paper-params" or args.inference_profile == "paper-params"
    sparse_controls = aligned or args.sparse_controls
    sys.path.insert(0, str(UPSTREAM))
    sys.path.insert(0, str(output))

    import bluesky as bs

    bs.init("sim-detached", cfgfile="settings.cfg", scnfile=scenario)
    from bluesky.tools import plugin
    from plugins import case_step3_SARL as source
    from paper_alignment import AlignedLocalAgent, apply_sparse_commands

    controller_base = source.ACREnvironmentController
    shield_reference = controller_base._apply_phase2_shield
    if central:
        from paper_ctde import (
            CentralAgent, JointControl, JointReplay, observed_conflict,
            populate_navigation, populate_physics_neighbors,
        )

        class JointController(JointControl, source.ACREnvironmentController):
            pass

        controller_base = JointController
        source.GAT_DDPG = CentralAgent
        source.ReplayBuffer = JointReplay
        traffic_rng = random.Random(args.seed)
        source.random = traffic_rng
    elif aligned:
        source.GAT_DDPG = AlignedLocalAgent

    class RunConfig(source.Config):
        def __init__(self):
            super().__init__()
            self.device = device
            self.scn_source = f"./scenario/{scenario}"
            self.route_file = str(route_path)
            if evaluation:
                self.mode = "eval"
                self.scn_log_dir = os.path.join(self.output_path, "eval_scn")
                os.makedirs(self.scn_log_dir)
            if args.mode != "infer":
                self.curriculum = [(threshold, aircraft, args.steps, total)
                                   for threshold, aircraft, _, total in self.curriculum]
            if paper_params:
                self.batch_size = 256
                self.reward_weights.update(collision=-50.0, shield_intervention=-10.0)
            if central:
                self.num_intruders = self.curriculum[0][1] - 1
                self.recover_kss_route = args.recover_kss_route
                self.recover_policy_route = args.recover_policy_route
                self.physics_neighbors = args.physics_neighbors
                self.update_every_controls = args.update_every_controls
                self.expert_rewards = args.expert_rewards
                self.clear_hold_bonus = args.clear_hold_bonus
                self.heading_deadzone_deg = args.heading_deadzone_deg
                if args.action_smooth is not None:
                    self.reward_weights["action_smooth"] = args.action_smooth

    class Controller(controller_base):
        def _init_log_file(self):
            if collector is None:
                super()._init_log_file()
            else:
                self.log_file_path = None

        def _create_aircraft(self, route_idx):
            acid = f"KL{self.num_ac_generated_total}"
            super()._create_aircraft(route_idx)
            if args.spawn_heading_offset:
                lat, lon, glat, glon, _ = self.routes[route_idx]
                heading = source.MathUtils.calculate_bearing(lat, lon, glat, glon)
                target = (heading + args.spawn_heading_offset) % 360
                command = f"HDG {acid} {target:.6f}"
                bs.stack.stack(command)
                self._write_scn_log(command)
                self.flight_stats[acid]["spawn_heading_offset_degrees"] = args.spawn_heading_offset

        def _collect_gat_states(self, neighbor_map):
            states = super()._collect_gat_states(neighbor_map)
            if args.spawn_heading_offset:
                for acid in states:
                    # Simulator deletions are queued until after this callback.
                    stats = self.flight_stats.get(acid)
                    if stats is not None and "initial_lnav" not in stats:
                        stats["initial_lnav"] = bool(bs.traf.swlnav[bs.traf.id2idx(acid)])
                        if stats["initial_lnav"]:
                            raise RuntimeError(f"Initial heading override did not disengage LNAV for {acid}")
            if args.physics_neighbors:
                populate_physics_neighbors(states, neighbor_map, bs.traf, self.cfg.reward_params["lookahead_time"])
            if args.navigation_state:
                populate_navigation(states, bs.traf, self.routes, self.route_assignments,
                                    self.cfg.max_hdg_delta, bool(args.route_aux_weight),
                                    goal_reference=args.route_reference == "goal")
            if args.shield_aux_weight:
                for acid, state in states.items():
                    state["shield_reference"] = (-1, 0.0)
                    if observed_conflict(state["neigh"], state["mask"] > 0):
                        proposal, level = shield_reference(self, acid, np.zeros(3), neighbor_map[acid])
                        # The native KSS may propose multiple axes. Keep the strongest
                        # intervention as a target for the single-axis policy.
                        axis = int(np.argmax(np.abs(proposal)))
                        if level > 0 and proposal[axis] != 0:
                            state["shield_reference"] = (axis + 1, proposal[axis])
            return states

        def step(self):
            if aligned and not evaluation and collector is None and not args.anneal_updates:
                # Use a linear anneal across the declared 50k paper episodes.
                fraction = min(1.0, (self.episode_count - 1) / 49_999)
                self.agent.actor.temperature = 1.0 - 0.9 * fraction
            episode_before = self.episode_count if collector is not None else None
            result = super().step()
            if collector is not None:
                collector.tick(self.episode_count > episode_before)
            return result

        def _apply_incremental_action(self, acid, action):
            if sparse_controls:
                return apply_sparse_commands(self, bs.traf, bs.stack, acid, action)
            return super()._apply_incremental_action(acid, action)

        def _get_neighbors_info_with_id(self):
            if not paper_params:
                return super()._get_neighbors_info_with_id()
            return paper_neighbors(bs.traf, self.cfg.num_intruders, source.MathUtils.calculate_haversine_distance)

    # The vendored plugin's loader imports by bare module name. Register its
    # original callback here to use the same clock without importing it twice.
    source.Config = RunConfig
    source.ACREnvironmentController = Controller
    registration, _ = source.init_plugin()
    controller = source.controller
    if central:
        controller.traffic_rng = traffic_rng
        controller.collector = collector
        if args.spawn_interval:
            controller.spawn_choices = [args.spawn_interval]
            controller.route_timers = [args.spawn_interval] * len(controller.routes)
    interval = registration["update_interval"]
    plugin.update_funs[registration["plugin_name"]] = [
        interval, interval, registration["update"]
    ]
    agent = controller.agent
    if args.init_actor:
        state = torch.load(args.init_actor, map_location=device, weights_only=True)
        agent.actor.load_state_dict(state)
        agent.target_actor.load_state_dict(state)
    if paper_params:
        agent.tau = 0.005
        for group in agent.critic_optimizer.param_groups:
            group["lr"] = 3e-4

    if evaluation:
        agent.actor.eval()
        if args.gumbel_evaluation:
            agent.actor.sample_eval_modes = True
        if args.actor_checkpoint is not None:
            state = torch.load(args.actor_checkpoint, map_location=device, weights_only=True)
            agent.actor.load_state_dict(state)
    if args.per_agent_critic:
        agent.enable_per_agent_critic()
    if central:
        agent.route_aux_weight = args.route_aux_weight
        agent.risk_loss_multiplier = args.risk_loss_multiplier
        agent.shield_aux_weight = args.shield_aux_weight
        agent.secondary_altitude_weight = args.secondary_altitude_weight
        agent.lr_decay_updates = args.lr_decay_updates
    if collector is not None:
        collector.connect(agent.actor)
    stats = {"decisions": 0, "zero_actions": 0, "nonzero_axes": dict.fromkeys(ACTION_NAMES, 0),
             "shield_interventions": 0, "optimizer_updates": 0}
    take_action = agent.take_action
    update = agent.update
    shield = controller._apply_phase2_shield

    def record_action(action):
        nonzero = np.flatnonzero(action)
        if not np.isfinite(action).all() or len(nonzero) > 1:
            raise RuntimeError(f"Invalid sparse raw action: {action}")
        stats["decisions"] += 1
        if len(nonzero):
            stats["nonzero_axes"][ACTION_NAMES[nonzero[0]]] += 1
        else:
            stats["zero_actions"] += 1

    def observe_action(*inputs, **kwargs):
        if args.hold_baseline:
            action, mode = np.zeros(3, dtype=np.float32), 0
        else:
            with torch.no_grad():
                action, mode = take_action(*inputs, **kwargs)
        record_action(action)
        return action, mode

    def observe_shield(*inputs):
        if args.without_kss:
            _, action, _ = inputs
            return action, 0
        if args.shield_dropout == 1.0 or (args.shield_dropout and random.random() < args.shield_dropout):
            stats["shield_dropout_skips"] = stats.get("shield_dropout_skips", 0) + 1
            _, action, _ = inputs
            return action, 0
        action, level = shield(*inputs)
        stats["shield_interventions"] += int(level > 0)
        return action, level

    def set_learner_temperature():
        fraction = min(1.0, agent.optimizer_updates / args.anneal_updates)
        agent.actor.temperature = 1.0 - 0.9 * fraction
        agent.target_actor.temperature = agent.actor.temperature

    def observe_update(transition):
        diagnostics = update(transition)
        stats["optimizer_updates"] += 1
        if central:
            agent.optimizer_updates += 1
        if diagnostics is not None:
            diagnostics.update(episode=controller.episode_count, control_step=controller.step_count,
                               update=stats["optimizer_updates"], temperature=agent.actor.temperature)
            if not all(np.isfinite(value) for value in diagnostics.values()):
                raise RuntimeError(f"Non-finite optimization diagnostics: {diagnostics}")
            with Path("optimizer_metrics.jsonl").open("a", encoding="utf-8") as metric_log:
                metric_log.write(json.dumps(diagnostics) + "\n")
        if args.anneal_updates:
            set_learner_temperature()

    agent.take_action = observe_action
    if central:
        take_actions = agent.take_actions

        def observe_batch(observation):
            if args.hold_baseline:
                count = len(observation.ego)
                actions = np.zeros((count, 3), dtype=np.float32)
                modes = np.zeros(count, dtype=np.int64)
            else:
                actions, modes = take_actions(observation)
            for action in actions:
                record_action(action)
            return actions, modes

        agent.take_actions = observe_batch
    agent.update = observe_update
    controller._apply_phase2_shield = observe_shield
    provenance = {
        "mode": args.mode,
        "sampler_only": collector is not None,
        "scn_trajectory_logs": collector is None,
        "cache_atmosphere": args.cache_atmosphere,
        "agent": "paper-ctde" if central else ("paper-aligned-local-critic" if aligned else "author"),
        "policy": "hold-control" if args.hold_baseline else "actor",
        "sparse_controls": sparse_controls,
        "kss_enabled": not args.without_kss and args.shield_dropout < 1.0,
        "shield_dropout": args.shield_dropout,
        "recover_kss_route": args.recover_kss_route,
        "policy_route_recovery": args.recover_policy_route,
        "inference_router": ("gumbel" if args.gumbel_evaluation else "deterministic") if aligned and evaluation else None,
        "route_file_override_sha256": route_override_hash,
        "route_directions": route_directions,
        "spawn_interval": args.spawn_interval,
        "spawn_heading_offset_degrees": args.spawn_heading_offset,
        "physics_neighbors": args.physics_neighbors,
        "navigation_state": args.navigation_state,
        "route_aux_weight": args.route_aux_weight,
        "route_reference": args.route_reference,
        "risk_loss_multiplier": args.risk_loss_multiplier,
        "shield_aux_weight": args.shield_aux_weight,
        "secondary_altitude_weight": args.secondary_altitude_weight,
        "clear_hold_bonus": args.clear_hold_bonus,
        "heading_deadzone_deg": args.heading_deadzone_deg,
        "lr_decay_updates": args.lr_decay_updates,
        "update_every_controls": args.update_every_controls,
        "anneal_updates": args.anneal_updates,
        "per_agent_critic": args.per_agent_critic,
        "expert_rewards": args.expert_rewards,
        "action_smooth_override": args.action_smooth,
        "case": args.case,
        "seed": args.seed,
        "resumed_from": str(args.resume_from) if args.resume_from else None,
        "initialized_actor": str(args.init_actor) if args.init_actor else None,
        "device": str(device),
        "device_name": device_name,
        "python": sys.version.split()[0],
        "packages": package_versions(),
        "actor_checkpoint": str(args.actor_checkpoint) if args.actor_checkpoint else None,
        "actor_parameters": sum(p.numel() for p in agent.actor.parameters()),
        "critic_parameters": sum(p.numel() for p in agent.critic.parameters()),
        "decision_interval_seconds": interval,
        "sim_dt_seconds": bs.sim.simdt,
        "batch_size": controller.cfg.batch_size,
        "replay_capacity": controller.cfg.buffer_size,
        "actor_learning_rate": agent.actor_optimizer.param_groups[0]["lr"],
        "critic_learning_rate": agent.critic_optimizer.param_groups[0]["lr"],
        "gamma": agent.gamma,
        "target_tau": agent.tau,
        "reward_weights": controller.cfg.reward_weights,
        "reward_params": controller.cfg.reward_params,
        "neighbor_limit": controller.cfg.num_intruders,
        "detection_range_km": 20 if paper_params else 50,
        "steps": args.steps,
        "episodes": args.episodes,
        "upstream_commit": subprocess.check_output(
            ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    if central and not evaluation and collector is None:
        from paper_checkpoint import restore_training_state, save_training_state

        if args.resume_from:
            restore_training_state(controller, provenance, args.resume_from)
        if args.anneal_updates:
            set_learner_temperature()

        def checkpoint():
            completed = controller.episode_count - 1
            if completed % args.checkpoint_every == 0 or completed == args.episodes:
                save_training_state(controller, provenance)

        controller.checkpoint = checkpoint
        provenance["checkpoint_every"] = args.checkpoint_every
    provenance["first_episode"] = controller.episode_count
    initial_actor = [p.detach().cpu().clone() for p in agent.actor.parameters()]
    initial_critic = [p.detach().cpu().clone() for p in agent.critic.parameters()]
    Path("config_resolved.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance), flush=True)

    start = time.monotonic()
    ticks = 0
    # A bounded number of physics ticks also detects a suspended simulation.
    episodes_remaining = args.episodes - controller.episode_count + 1
    max_ticks = int((args.steps + 5) * episodes_remaining * interval / bs.sim.simdt)
    for _ in range(max_ticks):
        bs.sim.step()
        ticks += 1
        if collector is not None and collector.stopping:
            break
        if args.mode == "infer":
            if controller.step_count >= args.steps:
                break
        elif controller.episode_count > args.episodes:
            break
    else:
        raise RuntimeError("Simulation did not reach its requested decision/episode count")

    stats.update(
        finished_episodes=controller.episode_count - 1,
        stopped_by_learner=bool(collector is not None and collector.stopping),
        control_steps_in_current_episode=controller.step_count,
        physics_ticks=ticks,
        wall_seconds=round(time.monotonic() - start, 3),
        replay_size=controller.replay_buffer.size(),
        actor_changed=weights_changed(torch, initial_actor, agent.actor),
        critic_changed=weights_changed(torch, initial_critic, agent.critic),
        final_parameters_finite=all(
            bool(torch.isfinite(p).all().item())
            for model in (agent.actor, agent.critic, agent.target_actor, agent.target_critic)
            for p in model.parameters()
        ),
    )
    Path("summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)
    if (not stats["decisions"] and not stats["stopped_by_learner"]) or not stats["final_parameters_finite"]:
        raise RuntimeError("Run did not produce valid policy decisions")
    if not evaluation and collector is None and not (
        stats["optimizer_updates"] and stats["actor_changed"] and stats["critic_changed"]
    ):
        raise RuntimeError("Training did not perform a verified actor and critic update")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("infer", "evaluate", "train-source", "train-paper-params",
                 "train-paper-aligned", "train-paper-ctde"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--case", choices=(1, 2, 3), type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--sim-dt", type=float, choices=(0.05, 0.1, 0.25, 0.5, 1.0), default=0.05)
    parser.add_argument("--cache-atmosphere", action="store_true",
                        help="Reuse exact atmosphere calculations in the private simulator copy")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--actor-checkpoint", type=Path)
    parser.add_argument(
        "--inference-profile",
        choices=("source", "paper-params", "paper-aligned", "paper-ctde"),
        default="source",
    )
    parser.add_argument("--hold-baseline", action="store_true")
    parser.add_argument("--sparse-controls", action="store_true")
    parser.add_argument("--without-kss", action="store_true")
    parser.add_argument("--shield-dropout", type=float, default=0.0,
                        help="Probability of bypassing KSS for an individual CTDE training decision")
    parser.add_argument("--recover-kss-route", action="store_true")
    parser.add_argument("--recover-policy-route", action="store_true")
    parser.add_argument("--gumbel-evaluation", action="store_true")
    parser.add_argument("--route-file", type=Path)
    parser.add_argument("--upstream-routes", action="store_true",
                        help="Keep upstream route directions for an old comparison or checkpoint")
    parser.add_argument("--spawn-interval", type=int, default=0)
    parser.add_argument("--spawn-heading-offset", type=float, default=0.0,
                        help="Apply one heading offset in degrees at spawn in an independent CTDE evaluation")
    parser.add_argument("--physics-neighbors", action="store_true")
    parser.add_argument("--navigation-state", action="store_true")
    parser.add_argument("--route-aux-weight", type=float, default=0.0)
    parser.add_argument("--route-reference", choices=("intercept", "goal"), default="intercept")
    parser.add_argument("--risk-loss-multiplier", type=float, default=1.0)
    parser.add_argument("--shield-aux-weight", type=float, default=0.0)
    parser.add_argument("--secondary-altitude-weight", type=float, default=0.0)
    parser.add_argument("--clear-hold-bonus", type=float, default=0.0)
    parser.add_argument("--heading-deadzone-deg", type=float, default=0.0)
    parser.add_argument("--lr-decay-updates", type=int, default=0,
                        help="Cosine decay to 10%% of the starting actor and critic learning rates")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--init-actor", type=Path)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--update-every-controls", type=int, default=0)
    parser.add_argument("--anneal-updates", type=int, default=0)
    parser.add_argument("--per-agent-critic", action="store_true")
    parser.add_argument("--expert-rewards", action="store_true")
    parser.add_argument("--action-smooth", type=float)
    args = parser.parse_args(argv)
    if args.route_file:
        if args.upstream_routes:
            parser.error("Choose either an explicit route file or upstream routes")
        args.route_file = args.route_file.resolve(strict=True)
    if args.spawn_interval < 0:
        parser.error("Spawn interval must be nonnegative")
    if not -180 <= args.spawn_heading_offset <= 180:
        parser.error("Spawn heading offset must be between -180 and 180 degrees")
    if args.spawn_heading_offset and not (
        args.mode == "evaluate" and args.inference_profile == "paper-ctde" and args.without_kss
        and not args.recover_kss_route and not args.recover_policy_route
    ):
        parser.error("Spawn heading perturbations require CTDE evaluation without KSS or route recovery")
    if args.gumbel_evaluation and not (
        args.mode in ("infer", "evaluate") and args.inference_profile in ("paper-aligned", "paper-ctde")
    ):
        parser.error("Gumbel evaluation requires an aligned inference profile")
    if (args.recover_policy_route or args.spawn_interval or args.physics_neighbors or args.navigation_state) and not (
        args.mode == "train-paper-ctde" or args.inference_profile == "paper-ctde"
    ):
        parser.error("Policy recovery, spawn interval and additional observations require CTDE")
    if not 0 <= args.route_aux_weight < float("inf"):
        parser.error("Route auxiliary weight must be finite and nonnegative")
    if args.route_aux_weight and not (
        args.mode == "train-paper-ctde" and args.navigation_state and args.physics_neighbors
    ):
        parser.error("Route auxiliary training requires CTDE, navigation state and physics neighbors")
    if args.route_reference == "goal" and not args.route_aux_weight:
        parser.error("Goal bearing reference requires route auxiliary training")
    if not 1 <= args.risk_loss_multiplier < float("inf"):
        parser.error("Risk loss multiplier must be finite and at least one")
    if args.risk_loss_multiplier > 1 and not (
        args.mode == "train-paper-ctde" and args.per_agent_critic and args.physics_neighbors
    ):
        parser.error("Risk loss weighting requires CTDE training, per-agent critic and physics neighbors")
    if not 0 <= args.shield_aux_weight < float("inf"):
        parser.error("Shield reference weight must be finite and nonnegative")
    if not 0 <= args.shield_dropout <= 1:
        parser.error("Shield dropout probability must be between zero and one")
    if args.shield_dropout and (args.mode != "train-paper-ctde" or args.without_kss
                                or args.recover_kss_route or args.recover_policy_route):
        parser.error("Shield dropout requires CTDE training with KSS available and route recovery disabled")
    if args.shield_aux_weight and not (
        args.mode == "train-paper-ctde" and args.per_agent_critic and args.physics_neighbors
        and (args.without_kss or args.shield_dropout) and not args.recover_policy_route
    ):
        parser.error("Shield reference training requires per-agent CTDE with physics neighbors and KSS disabled or dropped out")
    if not 0 <= args.secondary_altitude_weight < float("inf"):
        parser.error("Secondary altitude weight must be finite and nonnegative")
    if args.secondary_altitude_weight and not (
        args.mode == "train-paper-ctde" and args.per_agent_critic and args.physics_neighbors
    ):
        parser.error("Secondary altitude training requires per-agent CTDE and physics neighbors")
    if not 0 <= args.clear_hold_bonus < float("inf") or not 0 <= args.heading_deadzone_deg <= 5:
        parser.error("Hold bonus must be finite and nonnegative, and heading deadzone must be between 0 and 5 degrees")
    if (args.clear_hold_bonus or args.heading_deadzone_deg) and not (
        args.physics_neighbors and args.navigation_state
        and (args.mode == "train-paper-ctde" or args.inference_profile == "paper-ctde")
    ):
        parser.error("Hold bonus and heading deadzone require CTDE, navigation state and physics neighbors")
    if (args.clear_hold_bonus or args.lr_decay_updates) and args.mode != "train-paper-ctde":
        parser.error("Hold bonus and learning-rate decay require CTDE training")
    if min(args.update_every_controls, args.anneal_updates, args.lr_decay_updates) < 0:
        parser.error("Update cadence and annealing horizon must be nonnegative")
    if (args.update_every_controls or args.anneal_updates or args.per_agent_critic
            or args.expert_rewards or args.action_smooth is not None) and args.mode != "train-paper-ctde":
        parser.error("Learner options require --mode train-paper-ctde")
    if args.steps < 2 or args.episodes < 1 or args.checkpoint_every < 1:
        parser.error("Require positive episodes and checkpoint cadence, and at least two decision steps")
    if args.episodes >= 999 and not (
        args.mode == "train-paper-ctde" or args.inference_profile == "paper-ctde"
    ):
        parser.error("The author controller accepts at most 998 episodes per invocation")
    if args.resume_from:
        if args.mode != "train-paper-ctde":
            parser.error("--resume-from requires --mode train-paper-ctde")
        args.resume_from = args.resume_from.resolve(strict=True)
    if args.init_actor:
        if args.mode != "train-paper-ctde" or args.resume_from:
            parser.error("--init-actor requires a fresh CTDE training run")
        args.init_actor = args.init_actor.resolve(strict=True)
    if args.recover_kss_route and (
        args.without_kss or not (args.mode == "train-paper-ctde" or args.inference_profile == "paper-ctde")
    ):
        parser.error("--recover-kss-route requires the CTDE profile with KSS")
    if args.mode == "infer" and (args.steps >= 2000 or args.episodes != 1):
        parser.error("Inference accepts a single rollout of at most 1999 decisions")
    if args.mode not in ("infer", "evaluate") and args.inference_profile != "source":
        parser.error("--inference-profile is for inference and evaluation")
    if args.hold_baseline and (args.mode != "evaluate" or args.actor_checkpoint):
        parser.error("--hold-baseline requires evaluation without a checkpoint")
    if args.mode == "evaluate" and not (args.hold_baseline or args.actor_checkpoint):
        parser.error("Evaluation requires a checkpoint or --hold-baseline")
    if args.actor_checkpoint:
        if args.mode not in ("infer", "evaluate"):
            parser.error("--actor-checkpoint is for inference and evaluation")
        args.actor_checkpoint = args.actor_checkpoint.resolve(strict=True)
    return args


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
