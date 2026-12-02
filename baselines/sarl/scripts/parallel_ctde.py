"""Collect BlueSky transitions on CPU workers and optimize on one Learner."""

import argparse
from hashlib import sha256
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty, Full
import random
import subprocess
import sys
import time
import traceback

from run_sarl import UPSTREAM, configure_backend, parse_args, public_route, route_payload, run, weights_changed


class RolloutCollector:
    def __init__(self, inbox, outbox, worker_id, initial_policy, chunk_size, stop):
        self.inbox = inbox
        self.outbox = outbox
        self.worker_id = worker_id
        self.initial_policy = initial_policy
        self.chunk_size = chunk_size
        self.ticks = []
        self.transition = None
        self.stop = stop
        self.stopping = False

    def connect(self, actor):
        self.actor = actor
        self.set_policy(self.initial_policy)

    def set_policy(self, policy):
        import torch

        self.version, temperature, payload = policy
        self.actor.load_state_dict(torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True))
        self.actor.temperature = temperature

    def record(self, transition):
        self.transition = transition

    def tick(self, episode_finished):
        self.ticks.append((self.transition, episode_finished))
        self.transition = None
        self.stopping = self.stop.is_set()
        if len(self.ticks) >= self.chunk_size:
            self.flush()
            try:
                self.set_policy(self.inbox.get_nowait())
            except Empty:
                pass

    def flush(self):
        if self.ticks:
            self.outbox.put(("ticks", self.worker_id, self.version, self.ticks))
            self.ticks = []


def worker(args, inbox, outbox, worker_id, rollout_seed, initial_policy, chunk_size, stop):
    from copy import copy

    options = copy(args)
    options.device = "cpu"
    options.seed = rollout_seed
    options.resume_from = None
    options.init_actor = None
    options.output /= f"worker-{worker_id:02d}"
    collector = RolloutCollector(inbox, outbox, worker_id, initial_policy, chunk_size, stop)
    try:
        run(options, collector)
        collector.flush()
        outbox.put(("done", worker_id, None, None))
    except BaseException:
        outbox.put(("error", worker_id, None, traceback.format_exc()))
        raise


def snapshot(torch, agent):
    buffer = io.BytesIO()
    torch.save({key: tensor.detach().cpu() for key, tensor in agent.actor.state_dict().items()}, buffer)
    return agent.optimizer_updates, agent.actor.temperature, buffer.getvalue()


def publish_latest(inbox, policy):
    try:
        inbox.put_nowait(policy)
    except Full:
        try:
            inbox.get_nowait()
        except Empty:
            # Multiprocessing's queue slot can be reserved by its feeder thread.
            return
        inbox.put_nowait(policy)


def automatic_worker_count():
    available = len(os.sched_getaffinity(0))
    cgroups = Path("/sys/fs/cgroup")
    unified = cgroups / "cpu.max"
    quota_file = cgroups / "cpu/cpu.cfs_quota_us"
    if unified.is_file():
        quota, period = unified.read_text().split()
        quota = -1 if quota == "max" else int(quota)
    elif quota_file.is_file():
        quota = int(quota_file.read_text())
        period = (quota_file.parent / "cpu.cfs_period_us").read_text()
    else:
        quota = -1
    if quota > 0:
        available = min(available, quota // int(period))
    return max(1, available - 2)


def learn(args, workers, chunk_size, publish_every, replay_capacity, snapshot_every_updates,
          state_every_updates, max_updates, max_rollout_episodes=0, replay_backend="host",
          metrics_flush_every=1, curriculum_gate=None):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    args.output = output
    np, torch, device, device_name = configure_backend(args.device, args.seed)
    sys.path.insert(0, str(UPSTREAM))
    from paper_checkpoint import NETWORKS, OPTIMIZERS, save_atomic
    from paper_ctde import CentralAgent, JointReplay, pack_learner_batch

    agent = CentralAgent(20, 15, 128, 3, device)
    if args.init_actor:
        initial_actor_state = torch.load(args.init_actor, map_location=device, weights_only=True)
        agent.actor.load_state_dict(initial_actor_state)
        agent.target_actor.load_state_dict(initial_actor_state)
    if args.per_agent_critic:
        agent.enable_per_agent_critic()
    agent.route_aux_weight = args.route_aux_weight
    agent.risk_loss_multiplier = args.risk_loss_multiplier
    agent.shield_aux_weight = args.shield_aux_weight
    agent.secondary_altitude_weight = args.secondary_altitude_weight
    agent.lr_decay_updates = args.lr_decay_updates
    use_device_replay = replay_backend == "device"
    if use_device_replay:
        from device_replay import DeviceReplay

        replay = DeviceReplay(replay_capacity, chunk_size, device, args.route_aux_weight, args.shield_aux_weight)
    else:
        replay = JointReplay(replay_capacity)
    keys = ("case", "seed", "steps", "sim_dt", "spawn_interval", "without_kss", "recover_kss_route",
            "recover_policy_route", "per_agent_critic", "expert_rewards", "action_smooth",
            "update_every_controls", "anneal_updates", "physics_neighbors", "navigation_state", "route_aux_weight",
            "risk_loss_multiplier", "shield_aux_weight", "route_reference", "secondary_altitude_weight",
            "clear_hold_bonus", "heading_deadzone_deg", "lr_decay_updates", "shield_dropout")
    route, _ = route_payload(args)
    if route is None:
        route = public_route(args.case).read_bytes()
    identity = {
        **{key: getattr(args, key) for key in keys}, "device": str(device), "device_name": device_name,
        "route_sha256": sha256(route).hexdigest(), "replay_capacity": replay_capacity,
        "upstream_commit": subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip(),
    }
    next_worker_seed = args.seed
    ticks = transitions = 0
    initial_completed_episodes = 0
    advance = None
    if args.resume_from:
        state = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        saved_identity = state.get("identity", {})
        saved_identity.setdefault("physics_neighbors", False)
        saved_identity.setdefault("navigation_state", False)
        saved_identity.setdefault("route_aux_weight", 0.0)
        saved_identity.setdefault("risk_loss_multiplier", 1.0)
        saved_identity.setdefault("shield_aux_weight", 0.0)
        saved_identity.setdefault("secondary_altitude_weight", 0.0)
        saved_identity.setdefault("route_reference", "intercept")
        saved_identity.setdefault("clear_hold_bonus", 0.0)
        saved_identity.setdefault("heading_deadzone_deg", 0.0)
        saved_identity.setdefault("lr_decay_updates", 0)
        saved_identity.setdefault("shield_dropout", 0.0)
        if state.get("format") != "parallel-ctde-v1":
            raise ValueError("Incompatible parallel learner checkpoint")
        if curriculum_gate is not None:
            from curriculum_gate import validate_transition

            advance = validate_transition(saved_identity, identity, args.resume_from, curriculum_gate)
        elif saved_identity != identity:
            raise ValueError("Incompatible parallel learner checkpoint")
        for name in (*NETWORKS, *OPTIMIZERS):
            getattr(agent, name).load_state_dict(state["state_dicts"][name])
        # New density or shielding changes the environment dynamics.
        # Retain the optimizer state and counters, then refill replay in that phase.
        if advance is None:
            if use_device_replay:
                replay.restore(state["replay"])
            else:
                replay.buffer = state["replay"]
        ticks, transitions = state["ticks"], state["transitions"]
        next_worker_seed = state["next_worker_seed"]
        agent.optimizer_updates = state["updates"]
        initial_completed_episodes = state.get("completed_episodes")
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["rng"]["accelerator"], device)
        del state
    if args.anneal_updates:
        fraction = min(1.0, agent.optimizer_updates / args.anneal_updates)
        agent.actor.temperature = agent.target_actor.temperature = 1.0 - 0.9 * fraction
    initial_actor = [param.detach().cpu().clone() for param in agent.actor.parameters()]
    initial_critic = [param.detach().cpu().clone() for param in agent.critic.parameters()]
    initial_updates = agent.optimizer_updates
    if max_updates and initial_updates >= max_updates:
        raise ValueError("The checkpoint has already met the cumulative update budget")
    if max_rollout_episodes:
        if initial_completed_episodes is None:
            raise ValueError("A cumulative episode budget requires a checkpoint with a recorded episode count")
        if initial_completed_episodes >= max_rollout_episodes:
            raise ValueError("The checkpoint has already met the cumulative episode budget")

    episodes_this_run = 0
    completed_episodes = initial_completed_episodes

    def save_learner():
        save_atomic({
            "format": "parallel-ctde-v1", "identity": identity,
            "updates": agent.optimizer_updates, "ticks": ticks, "transitions": transitions,
            "completed_episodes": completed_episodes,
            "next_worker_seed": next_worker_seed + workers, "replay": replay.buffer,
            "state_dicts": {name: getattr(agent, name).state_dict() for name in (*NETWORKS, *OPTIMIZERS)},
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                    "accelerator": torch.cuda.get_rng_state(device) if device.type == "cuda" else None},
        }, output / "learner_state.pt")

    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    outbox = ctx.Queue(maxsize=2 * workers)
    inboxes = [ctx.Queue(maxsize=1) for _ in range(workers)]
    initial_policy = snapshot(torch, agent)
    processes = [
        ctx.Process(target=worker, args=(args, q, outbox, i, next_worker_seed + i, initial_policy, chunk_size, stop))
        for i, q in enumerate(inboxes)
    ]
    (output / "learner_config.json").write_text(json.dumps({
        "environment": vars(args), "workers": workers, "device_name": device_name,
        "controls_per_update": args.update_every_controls, "batch_size": 256,
        "chunk_size": chunk_size, "publish_every": publish_every, "replay_capacity": replay_capacity,
        "snapshot_every_updates": snapshot_every_updates,
        "state_every_updates": state_every_updates, "first_worker_seed": next_worker_seed,
        "replay_backend": replay_backend, "metrics_flush_every": metrics_flush_every,
        "curriculum_advance": advance, "initial_replay_rows": replay.size(),
        "initial_updates": initial_updates,
        "max_updates": max_updates,
        "initial_completed_episodes": initial_completed_episodes,
        "max_rollout_episodes": max_rollout_episodes,
    }, default=str, indent=2) + "\n")
    start = time.monotonic()
    queue_receive_seconds = learner_update_seconds = checkpoint_seconds = 0.0
    replay_stage_seconds = sample_pack_seconds = update_compute_seconds = 0.0
    metrics_write_seconds = policy_publish_seconds = 0.0
    started = []
    max_policy_lag = max_policy_version = 0
    policy_lag_total = policy_samples = 0
    done = set()
    try:
        for process in processes:
            process.start()
            started.append(process)
        with (output / "learner_metrics.jsonl").open("w", buffering=65536) as metrics:
            while len(done) < workers:
                receive_start = time.monotonic()
                try:
                    kind, worker_id, version, payload = outbox.get(timeout=5)
                except Empty:
                    missing = [i for i, proc in enumerate(processes)
                               if i not in done and proc.exitcode is not None]
                    if missing:
                        raise RuntimeError(f"Workers exited before completing collection: {missing}")
                    continue
                finally:
                    queue_receive_seconds += time.monotonic() - receive_start
                if kind == "error":
                    raise RuntimeError(f"Rollout worker {worker_id}:\n{payload}")
                if kind == "done":
                    done.add(worker_id)
                    continue
                if use_device_replay and not stop.is_set():
                    stage_start = time.monotonic()
                    replay.stage([transition for transition, _ in payload if transition is not None])
                    replay_stage_seconds += time.monotonic() - stage_start
                for transition, episode_finished in payload:
                    if stop.is_set():
                        break
                    ticks += 1
                    if transition is not None:
                        lag = agent.optimizer_updates - version
                        max_policy_lag = max(max_policy_lag, lag)
                        max_policy_version = max(max_policy_version, version)
                        policy_lag_total += lag
                        policy_samples += 1
                        if use_device_replay:
                            replay.commit(transition)
                        else:
                            replay.buffer.append(transition)
                        transitions += 1
                    if episode_finished:
                        episodes_this_run += 1
                        if initial_completed_episodes is not None:
                            completed_episodes = initial_completed_episodes + episodes_this_run
                            if max_rollout_episodes and completed_episodes == max_rollout_episodes:
                                stop.set()
                    if ticks % args.update_every_controls or replay.size() < 256:
                        continue
                    update_start = time.monotonic()
                    batch = replay.sample(256)
                    if not use_device_replay:
                        batch = pack_learner_batch(
                            batch, device, agent.per_agent, agent.route_aux_weight, agent.shield_aux_weight,
                        )
                    compute_start = time.monotonic()
                    sample_pack_seconds += compute_start - update_start
                    diagnostics = agent.update_batch(batch)
                    update_compute_seconds += time.monotonic() - compute_start
                    learner_update_seconds += time.monotonic() - update_start
                    if not all(np.isfinite(value) for value in diagnostics.values()):
                        raise RuntimeError(f"Non-finite optimization diagnostics: {diagnostics}")
                    agent.optimizer_updates += 1
                    if args.anneal_updates:
                        fraction = min(1.0, agent.optimizer_updates / args.anneal_updates)
                        agent.actor.temperature = 1.0 - 0.9 * fraction
                        agent.target_actor.temperature = agent.actor.temperature
                    metrics_start = time.monotonic()
                    metrics.write(json.dumps({
                        **diagnostics, "updates": agent.optimizer_updates, "ticks": ticks,
                        "completed_episodes": completed_episodes,
                        "temperature": agent.actor.temperature, "policy_version": version,
                    }) + "\n")
                    if agent.optimizer_updates % metrics_flush_every == 0:
                        metrics.flush()
                    metrics_write_seconds += time.monotonic() - metrics_start
                    if agent.optimizer_updates % publish_every == 0:
                        publish_start = time.monotonic()
                        policy = snapshot(torch, agent)
                        for i, q in enumerate(inboxes):
                            if i not in done:
                                publish_latest(q, policy)
                        policy_publish_seconds += time.monotonic() - publish_start
                    if agent.optimizer_updates % snapshot_every_updates == 0:
                        checkpoint_start = time.monotonic()
                        archive = output / "actor_checkpoints"
                        archive.mkdir(exist_ok=True)
                        save_atomic(agent.actor.state_dict(), archive / f"update-{agent.optimizer_updates:08}.pth")
                        checkpoint_seconds += time.monotonic() - checkpoint_start
                    if agent.optimizer_updates % state_every_updates == 0:
                        checkpoint_start = time.monotonic()
                        save_learner()
                        checkpoint_seconds += time.monotonic() - checkpoint_start
                    if max_updates and agent.optimizer_updates == max_updates:
                        stop.set()
        for process in started:
            process.join(timeout=15)
            if process.exitcode != 0:
                raise RuntimeError(f"Worker did not exit cleanly: {process.pid}, {process.exitcode}")
    finally:
        for process in started:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
        for q in (*inboxes, outbox):
            q.cancel_join_thread()
            q.close()
    if agent.optimizer_updates == initial_updates:
        raise RuntimeError("No learner updates. Increase rollout length beyond replay warmup.")
    if not (weights_changed(torch, initial_actor, agent.actor)
            and weights_changed(torch, initial_critic, agent.critic)):
        raise RuntimeError("Learner weights did not update")
    checkpoint_start = time.monotonic()
    save_atomic(agent.actor.state_dict(), output / "actor.pth")
    save_atomic(agent.critic.state_dict(), output / "critic.pth")
    save_learner()
    checkpoint_seconds += time.monotonic() - checkpoint_start
    worker_completed_episodes = sum(
        json.loads((output / f"worker-{worker_id:02d}" / "summary.json").read_text())["finished_episodes"]
        for worker_id in done
    )
    if episodes_this_run > worker_completed_episodes:
        raise RuntimeError("Learner counted more episode boundaries than the workers completed")
    result = {
        "workers_completed": len(done), "control_ticks": ticks,
        "rollout_episodes_completed": worker_completed_episodes,
        "initial_completed_episodes": initial_completed_episodes,
        "learner_completed_episodes": completed_episodes,
        "learner_episodes_this_run": episodes_this_run,
        "transitions": transitions, "learner_updates": agent.optimizer_updates,
        "initial_updates": initial_updates, "updates_this_run": agent.optimizer_updates - initial_updates,
        "maximum_observed_policy_lag_updates": max_policy_lag,
        "mean_observed_policy_lag_updates": policy_lag_total / policy_samples if policy_samples else None,
        "maximum_policy_version_used": max_policy_version,
        "queue_receive_seconds": queue_receive_seconds,
        "learner_update_seconds": learner_update_seconds,
        "replay_stage_seconds": replay_stage_seconds,
        "sample_pack_seconds": sample_pack_seconds,
        "update_compute_seconds": update_compute_seconds,
        "metrics_write_seconds": metrics_write_seconds,
        "policy_publish_seconds": policy_publish_seconds,
        "checkpoint_seconds": checkpoint_seconds,
        "wall_seconds": time.monotonic() - start,
    }
    (output / "learner_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8,
                        help="Rollout workers; 0 uses the affinity and cgroup quota with two CPUs reserved")
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--publish-every", type=int, default=32)
    parser.add_argument("--replay-capacity", type=int, default=50_000)
    parser.add_argument("--snapshot-every-updates", type=int, default=128)
    parser.add_argument("--state-every-updates", type=int, default=4096)
    parser.add_argument("--max-updates", type=int, default=0)
    parser.add_argument("--max-rollout-episodes", type=int, default=0,
                        help="Stop after consuming this cumulative number of complete rollouts")
    parser.add_argument("--replay-backend", choices=("host", "device"), default="host")
    parser.add_argument("--metrics-flush-every", type=int, default=1)
    parser.add_argument("--curriculum-gate", type=Path,
                        help="Completed autonomous validation permitting a denser phase from --resume-from")
    parallel, remaining = parser.parse_known_args()
    args = parse_args(remaining)
    if parallel.workers == 0:
        parallel.workers = automatic_worker_count()
    if (min(parallel.workers, parallel.chunk_size, parallel.publish_every, parallel.snapshot_every_updates,
            parallel.state_every_updates, parallel.metrics_flush_every) < 1
            or parallel.replay_capacity < 256):
        parser.error("Positive worker, chunk, and publication settings and replay capacity >= 256 required")
    if min(parallel.max_updates, parallel.max_rollout_episodes) < 0:
        parser.error("Training budgets must be nonnegative")
    if args.mode != "train-paper-ctde" or not args.update_every_controls:
        parser.error("Parallel collection requires CTDE training with --update-every-controls")
    if parallel.replay_backend == "device" and not args.per_agent_critic:
        parser.error("Device replay requires --per-agent-critic")
    if parallel.curriculum_gate and (args.resume_from is None or not args.per_agent_critic):
        parser.error("Curriculum handoff requires a per-agent checkpoint and --resume-from")
    learn(args, **vars(parallel))
