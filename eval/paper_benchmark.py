"""Unified 5-tier (12 -> 80 ac, 2,106 ac/method) native BlueSky 0.05 s paper benchmark runner.

Evaluates Geo-ADMM-RL policies (Eco v6.1a / Fast v10.0 / ablations) alongside all classical and
MARL comparison baselines under identical strict per-ICAO kinematics (``vs_def`` & ``bank_def``):

Supported ``--method`` arms:
  - ``uncontrolled`` : Zero-control straight-line lower bound
  - ``mvp_3d``       : BlueSky 3D Modified Voltage Potential (``baselines.classical_3d``)
  - ``vo_3d``        : 3D Reciprocal Velocity Obstacle / ORCA-3D (``baselines.classical_3d``)
  - ``sarl``         : ICML 2026 SARL SparseActor (``--shield none`` or ``--shield kss``)
  - ``pure_s85``     : Zero-RL constant HOLD proposal + S8.5 shield
  - ``rl``           : Geo-ADMM-RL or Vanilla TD3 checkpoint (``--shield none|frozen|s62|s8_nowall|coldstart_s85|s85``)

Example:
  PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.paper_benchmark \\
    --method rl --shield s85 --checkpoint outputs/v10_eff_run/training/checkpoint-0003000.pt \\
    --tiers dev_12ac ood_24ac_b744 ood_36ac rand_50ac_mixed rand_80ac_mixed \\
    --workers 8 --device cuda --output outputs/bench_fast_s85.json
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import tempfile
from collections import defaultdict
from dataclasses import replace
from multiprocessing.connection import wait
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from baselines.classical_3d import mvp_3d_commands, uncontrolled_commands, vo_3d_commands
from baselines.sarl_evaluator import (
    apply_sarl_kss_and_recovery,
    build_sarl_actor,
    extract_sarl_obs,
)

# 5-Tier, 20-Cell (density x topology), 60-Episode (2,106 aircraft) Benchmark Matrix
BENCHMARK_TIERS: dict[str, dict] = {
    "dev_12ac": dict(
        families=("crossing3", "crossing4", "crossing6", "head_on", "yaw_plus15", "yaw_minus15"),
        aircraft=12,
        seeds=(61231, 61232, 61233),
        half_km=150.0,
        fleet="b737",
        det_km=50.0,
        horizon=150.0,
        max_steps=360,
    ),
    "ood_24ac_b744": dict(
        families=("crossing6", "merge_funnel", "multi_hotspot", "complex_airspace"),
        aircraft=24,
        seeds=(91001, 91002, 91003),
        half_km=150.0,
        fleet="b744",
        det_km=50.0,
        horizon=150.0,
        max_steps=400,
    ),
    "ood_36ac": dict(
        families=("crossing6", "merge_funnel", "multi_hotspot", "complex_airspace"),
        aircraft=36,
        seeds=(91001, 91002, 91003),
        half_km=150.0,
        fleet="b737",
        det_km=50.0,
        horizon=150.0,
        max_steps=400,
    ),
    "rand_50ac_mixed": dict(
        families=("random_free_flight", "asymmetric_multi_hub", "terminal_mixed_flow"),
        aircraft=50,
        seeds=(95001, 95002, 95003),
        half_km=200.0,
        fleet="mixed_full",
        det_km=45.0,
        horizon=150.0,
        max_steps=450,
    ),
    "rand_80ac_mixed": dict(
        families=("random_free_flight", "asymmetric_multi_hub", "terminal_mixed_flow"),
        aircraft=80,
        seeds=(95001, 95002, 95003),
        half_km=200.0,
        fleet="mixed_full",
        det_km=45.0,
        horizon=150.0,
        max_steps=500,
    ),
}


def _persistent_worker(conn, navdata_path: str | None) -> None:
    """Persistent native 0.05 s BlueSky worker (initializes BlueSky once, reuses via bs.sim.reset())."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    import bluesky as bs
    from bluesky.rl import BatchedBlueSkyConfig, BatchedBlueSkyEnv, enable_rl_fast_mode
    from envs.bluesky_fleet import validate_fleet_profile
    from envs.bluesky_graph import METRES_PER_DEGREE, RADIANS, SCALE, graph_from_state
    from envs.bluesky_plan_a import GeoNativeBlueSky

    class _ReusedEnv(GeoNativeBlueSky):
        def __init__(self, config, **kw):
            bs.sim.reset()
            BatchedBlueSkyEnv.__init__(self, config, init_bluesky=False)
            self.family = kw["family"]
            self.timed_departures = True
            self.correlated_yaw = False
            self.training_yaw_degrees = None
            self.observation_scale = replace(
                SCALE,
                detection=kw["detection_metres"],
                horizon=kw["horizon_seconds"],
            )
            self.fleet_profile = validate_fleet_profile(kw["fleet_profile"])
            self.geodesic_navigation = kw.get("geodesic_navigation", False)
            self.cross_track_observation = True
            self.far_conflict_observation = kw.get("far_conflict_observation", False)
            self.selected_altitude_observation = kw.get("selected_altitude_observation", True)
            self.include_potential = True
            self.pending_departures = {}
            self.launched_aircraft = 0
            self.scene_category = np.zeros(config.num_envs, dtype=np.int64)
            self.scene_route_count = np.zeros_like(self.scene_category)
            self.layout_generator = torch.Generator().manual_seed(config.seed)
            self.traffic_draws = np.zeros((1, 3), dtype=np.int64)

    tmp_dir = Path(tempfile.mkdtemp(prefix="geo_bench_"))
    try:
        if navdata_path and Path(navdata_path).is_file():
            cache = tmp_dir / "cache"
            cache.mkdir(parents=True, exist_ok=True)
            try:
                (cache / "navdata.p").symlink_to(navdata_path)
            except OSError:
                shutil.copy2(navdata_path, cache / "navdata.p")
        bs.init(mode="sim", detached=True, workdir=str(tmp_dir))
        conn.send(("ready", None))

        while True:
            req = conn.recv()
            if req is None:
                break
            _, jcfg = req
            is_sarl = jcfg["is_sarl"]
            use_kss = jcfg["use_kss"]
            noise_pos_m = float(jcfg.get("noise_pos_m", 0.0))
            noise_vel_mps = float(jcfg.get("noise_vel_mps", 0.0))
            noise_alt_m = float(jcfg.get("noise_alt_ft", 0.0)) * 0.3048
            rng = np.random.default_rng(jcfg["seed"] + 777_001)

            cfg = BatchedBlueSkyConfig(
                num_envs=1,
                aircraft_per_env=jcfg["aircraft"],
                sim_dt=0.05,
                control_dt=6.0,
                max_steps=jcfg["max_steps"],
                hdg_deadband_deg=0.25,
                seed=jcfg["seed"],
                airspace_half_km=jcfg["half_km"],
            )
            env = _ReusedEnv(
                cfg,
                family=jcfg["family"],
                detection_metres=jcfg["det_km"] * 1000.0,
                horizon_seconds=jcfg["horizon"],
                fleet_profile=jcfg["fleet"],
                geodesic_navigation=jcfg.get("geodesic_navigation", is_sarl),
                far_conflict_observation=jcfg.get("far_conflict_observation", False),
                selected_altitude_observation=jcfg.get("selected_altitude_observation", not is_sarl),
            )
            enable_rl_fast_mode(False, simdt=0.05)
            rejoin_set: set[int] = set()
            graph = env.reset()

            def pack_obs(g):
                if is_sarl:
                    return dict(sarl=extract_sarl_obs(bs.traf, env, cfg.aircraft_per_env))
                phys = env.physical
                if noise_pos_m > 0.0 or noise_vel_mps > 0.0 or noise_alt_m > 0.0:
                    pos, dir_, spd, vz = (t.clone() for t in phys[:4])
                    n_ac = pos.shape[1]
                    pos[0, :, :2] += torch.from_numpy(rng.normal(0.0, noise_pos_m, (n_ac, 2)).astype(np.float32))
                    pos[0, :, 2] += torch.from_numpy(rng.normal(0.0, noise_alt_m, (n_ac,)).astype(np.float32))
                    spd[0] = (spd[0] + torch.from_numpy(rng.normal(0.0, noise_vel_mps, (n_ac,)).astype(np.float32))).clamp_min(50.0)
                    phys = (pos, dir_, spd, vz) + phys[4:]
                    g = graph_from_state(
                        pos, dir_, spd, vz, *env.route_geometry, g[-1],
                        scale=env.observation_scale,
                        include_potential=True,
                        cross_track=True,
                        far_conflict=env.far_conflict_observation,
                        selected_altitude=env.selected_altitude_observation,
                        selected_alt_m=env.selected_alt_m,
                        kinematics=env.aircraft_kinematics,
                    )
                return dict(
                    graph=tuple(t.numpy() for t in g),
                    physical=tuple(t.numpy() for t in phys),
                    kin=env.aircraft_kinematics.numpy(),
                )

            live_ticks = 0
            cas_sum = 0.0
            conn.send(("init", pack_obs(graph)))

            while True:
                cmd = conn.recv()
                if cmd is None:
                    return
                if is_sarl and use_kss:
                    cmd, _ = apply_sarl_kss_and_recovery(bs.traf, env, cmd, rejoin_set)
                step_cost = float(np.sum(np.abs(cmd[0]) * np.array([1.0, 2.0, 4.0])))
                n_live = int(bs.traf.ntraf)
                if n_live > 0:
                    live_ticks += n_live
                    cas_sum += float(np.sum(bs.traf.cas * 1.94384449))
                graph, _rew, terminal, info = env.step_native_audited(cmd, fast=False, track_separation=False)
                term = bool(terminal[0])
                payload = dict(
                    terminal=term,
                    arrivals=int(info["arrivals"][0]),
                    collisions=int(info["collisions"][0]),
                    exits=int(info["exits"][0]),
                    step_cost=step_cost,
                    live_ticks=live_ticks,
                    mean_cas_kts=round(cas_sum / max(1, live_ticks), 2),
                )
                if not term:
                    payload.update(pack_obs(graph))
                conn.send(("step", payload))
                if term:
                    break
    except Exception:
        import traceback
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        conn.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_benchmark(args: argparse.Namespace) -> dict:
    t0 = perf_counter()
    device = torch.device("cuda:0" if args.device == "cuda" and torch.cuda.is_available() else "cpu")

    from envs import bluesky_safety as bsafe
    from envs.bluesky_graph import CROSS_TRACK_NODE_FEATURE
    from eval import admm_gap_mpc as gapmod
    from models.graphformer import Actor
    from train.td3 import encode_action

    actor = None
    if args.method == "sarl":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for --method sarl")
        actor = build_sarl_actor(args.checkpoint, device)
    elif args.method == "rl":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for --method rl")
        st = torch.load(args.checkpoint, map_location=device, weights_only=True)
        actor = Actor(
            width=st["width"],
            equivariant_actor=False if args.disable_mirror else st.get("equivariant_actor", False),
            **st.get("actor_architecture", {}),
        ).to(device)
        actor.load_state_dict(st["actor"], strict=True)
        actor.eval()

    jobs = []
    for tier in args.tiers:
        spec = BENCHMARK_TIERS[tier]
        for fam in spec["families"]:
            for seed in spec["seeds"]:
                jobs.append(dict(
                    tier=tier, family=fam, seed=seed,
                    aircraft=spec["aircraft"], half_km=spec["half_km"],
                    fleet=spec["fleet"], det_km=spec["det_km"],
                    horizon=spec["horizon"], max_steps=spec["max_steps"],
                    is_sarl=(args.method == "sarl"),
                    use_kss=(args.method == "sarl" and args.shield == "kss"),
                    noise_pos_m=args.noise_pos_m,
                    noise_vel_mps=args.noise_vel_mps,
                    noise_alt_ft=args.noise_alt_ft,
                ))
    jobs.sort(key=lambda j: (-j["aircraft"], j["tier"], j["family"], j["seed"]))

    ctx = mp.get_context("spawn")
    workers = []
    for _ in range(args.workers):
        p_conn, c_conn = ctx.Pipe()
        proc = ctx.Process(target=_persistent_worker, args=(c_conn, str(args.navdata) if args.navdata else None), daemon=True)
        proc.start()
        c_conn.close()
        workers.append((proc, p_conn))
    for _, c in workers:
        tag, payload = c.recv()
        if tag == "error":
            raise RuntimeError(payload)

    free = list(range(len(workers)))
    active = {}
    rows = []
    comm_steps = max(1, int(round(args.comm_period / 6.0)))

    def compute_cmd(sess, payload):
        jcfg = sess["job"]
        n_ac = jcfg["aircraft"]
        if args.method == "uncontrolled":
            return uncontrolled_commands(n_ac)
        if args.method == "mvp_3d":
            return mvp_3d_commands(payload["physical"], payload["graph"][0], payload["graph"][-1][0], horizon_s=jcfg["horizon"])
        if args.method == "vo_3d":
            return vo_3d_commands(payload["physical"], payload["graph"][0], payload["graph"][-1][0], kin_np=payload["kin"], horizon_s=jcfg["horizon"])
        if args.method == "sarl":
            ego_np, neigh_np, mask_np, active_np = payload["sarl"]
            cmd_np = np.zeros((1, n_ac, 3), dtype=np.float32)
            live_idx = np.flatnonzero(active_np)
            if len(live_idx):
                with torch.inference_mode():
                    act_t = actor(
                        torch.from_numpy(ego_np[live_idx]).to(device),
                        torch.from_numpy(neigh_np[live_idx]).to(device),
                        torch.from_numpy(mask_np[live_idx]).to(device),
                    )
                    cmd_np[0, live_idx] = act_t.detach().cpu().numpy()
            return cmd_np

        graph = tuple(torch.from_numpy(a).to(device) for a in payload["graph"])
        phys = tuple(torch.from_numpy(a).to(device) for a in payload["physical"])
        kin = torch.from_numpy(payload["kin"]).to(device)
        with torch.inference_mode():
            if args.method == "pure_s85":
                action = torch.zeros((1, n_ac, 7), dtype=torch.float32, device=device)
                action[..., 0] = 1.0
                cons = None
            else:
                out = actor(*graph)
                action = encode_action(out)
                cons = None if args.shield == "coldstart_s85" else out.consensus_inputs
            commands = action[..., 4:].clone()
            if args.shield in ("s85", "coldstart_s85", "s8_nowall", "s62", "frozen"):
                use_s8 = args.shield in ("s85", "coldstart_s85", "s8_nowall")
                use_wall = args.shield in ("s85", "coldstart_s85")
                use_escape = args.shield != "frozen"
                if sess["step"] % comm_steps == 0:
                    commands, _ = bsafe.protected_command(
                        action, phys, graph[2], graph[3], cons, 2, 1,
                        by_component=True, vertical_heading=True, directional_heading=True,
                        extra_rounds=4 if use_s8 else 2,
                        batched_layer_search=True, batched_layer_margin=6.0,
                        accelerated_layer_forecast=True, preserve_imminent_clearance=True,
                        early_layer_search=True, exact_layer_forecast=True,
                        joint_layer_search=True, joint_layer_reserve=10.0,
                        infeasible_heading_escape=use_escape, nodes=graph[0],
                        horizon=jcfg["horizon"],
                        emergency_3d_escape_enabled=use_s8,
                        s8_shield=use_wall,
                        packet_loss=args.packet_loss,
                        kinematics=kin,
                    )
                else:
                    rh = gapmod.corridor_recovery_heading(
                        graph[0], sess["prev_ct"], 6.0, recover_off_course=True,
                        horizon=jcfg["horizon"], s8_shield=use_wall,
                    )
                    commands, _, after = gapmod.plan_gap_maneuver(
                        phys, graph[-1], commands, route_heading=rh,
                        horizontal_progress=use_escape, nodes=graph[0],
                        horizon=jcfg["horizon"], align_horizon=True,
                        emergency_3d_escape_enabled=use_s8,
                        s8_shield=use_wall, kinematics=kin,
                    )
                    sess["pf"] += int(after[0])
                sess["prev_ct"] = graph[0][..., CROSS_TRACK_NODE_FEATURE].clone()
            commands = commands.masked_fill(~graph[-1].unsqueeze(-1), 0.0)
            return commands.detach().cpu().numpy()

    def dispatch():
        while free and jobs:
            slot = free.pop(0)
            job = jobs.pop(0)
            conn = workers[slot][1]
            conn.send(("start", job))
            active[conn] = dict(slot=slot, job=job, step=0, arr=0, col=0, ex=0, pf=0, cost=0.0, prev_ct=None)

    try:
        dispatch()
        while active:
            for c in wait(list(active.keys()), timeout=30.0):
                sess = active[c]
                tag, payload = c.recv()
                if tag == "error":
                    raise RuntimeError(payload)
                if tag == "init":
                    c.send(compute_cmd(sess, payload))
                elif tag == "step":
                    sess["step"] += 1
                    sess["arr"] += payload["arrivals"]
                    sess["col"] += payload["collisions"]
                    sess["ex"] += payload["exits"]
                    sess["cost"] += payload["step_cost"]
                    if payload["terminal"]:
                        jcfg = sess["job"]
                        n_ac = jcfg["aircraft"]
                        mksp = round(sess["step"] * 0.1, 2)
                        flt = round((payload["live_ticks"] * 0.1) / n_ac, 2)
                        row = dict(
                            tier=jcfg["tier"], family=jcfg["family"], seed=jcfg["seed"],
                            aircraft=n_ac, arrivals=sess["arr"], collisions=sess["col"],
                            exits=sess["ex"], unresolved=n_ac - sess["arr"] - sess["col"] - sess["ex"],
                            pf=sess["pf"], cost=round(sess["cost"] / n_ac, 2),
                            flight_min=flt, makespan_min=mksp,
                            effective_throughput=round(sess["arr"] / max(0.1, mksp), 3),
                            mean_cas_kts=payload["mean_cas_kts"],
                        )
                        rows.append(row)
                        print(f"[{row['tier']:15s}] {row['family']:20s} s={row['seed']} | "
                              f"{row['arrivals']:2d}/{n_ac:2d} col={row['collisions']:2d} ex={row['exits']:2d} "
                              f"flt={flt:5.2f}m mksp={mksp:5.2f}m cost={row['cost']:5.2f}", flush=True)
                        del active[c]
                        free.append(sess["slot"])
                        dispatch()
                    else:
                        c.send(compute_cmd(sess, payload))
    finally:
        for _, c in workers:
            try:
                c.send(None)
                c.close()
            except Exception:
                pass
        for proc, _ in workers:
            if proc.is_alive():
                proc.join(timeout=2)
                if proc.is_alive():
                    proc.terminate()

    def aggregate(subset):
        ac = sum(r["aircraft"] for r in subset)
        arr = sum(r["arrivals"] for r in subset)
        return dict(
            aircraft=ac,
            arrivals=arr,
            arrival_rate=round(arr / max(1, ac), 6),
            collisions=sum(r["collisions"] for r in subset),
            exits=sum(r["exits"] for r in subset),
            unresolved=sum(r["unresolved"] for r in subset),
            pf=sum(r["pf"] for r in subset),
            mean_cost=round(float(np.mean([r["cost"] for r in subset])), 2),
            mean_flight_min=round(float(np.mean([r["flight_min"] for r in subset])), 2),
            mean_makespan_min=round(float(np.mean([r["makespan_min"] for r in subset])), 2),
            mean_throughput=round(float(np.mean([r["effective_throughput"] for r in subset])), 3),
            mean_cas_kts=round(float(np.mean([r["mean_cas_kts"] for r in subset])), 1),
        )

    by_tier = {}
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["tier"]].append(r)
    for tier, subset in grouped.items():
        by_tier[tier] = aggregate(subset)

    result = dict(
        method=args.method,
        shield=args.shield,
        comm_period=args.comm_period,
        packet_loss=args.packet_loss,
        wall_seconds=round(perf_counter() - t0, 2),
        summary=aggregate(rows),
        by_tier=by_tier,
        rows=rows,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"DONE in {result['wall_seconds']}s: {result['summary']}", flush=True)
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True, choices=("uncontrolled", "mvp_3d", "vo_3d", "sarl", "pure_s85", "rl"))
    p.add_argument("--shield", default="s85", choices=("none", "kss", "frozen", "s62", "s8_nowall", "coldstart_s85", "s85"))
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--tiers", nargs="+", default=list(BENCHMARK_TIERS.keys()), choices=list(BENCHMARK_TIERS.keys()))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--navdata", type=Path, default=None)
    p.add_argument("--comm-period", type=float, default=12.0)
    p.add_argument("--packet-loss", type=float, default=0.0)
    p.add_argument("--noise-pos-m", type=float, default=0.0)
    p.add_argument("--noise-vel-mps", type=float, default=0.0)
    p.add_argument("--noise-alt-ft", type=float, default=0.0)
    p.add_argument("--disable-mirror", action="store_true")
    p.add_argument("--output", type=Path, default=None)
    return p


if __name__ == "__main__":
    run_benchmark(build_parser().parse_args())
