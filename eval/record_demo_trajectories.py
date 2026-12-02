"""Record 20 distinct (density x topology) scenarios x 9 algorithms (180 real BlueSky 0.05 s trajectories)
for the interactive HTML technical report (``docs/v10-technical-report.html``).

Reuses already-recorded (scenario, mode) entries when ``--output`` already exists.

Example:
  PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.record_demo_trajectories \\
    --eco-checkpoint path/to/v61a_8k.pt \\
    --fast-checkpoint path/to/v10_3k.pt \\
    --sarl-checkpoint path/to/sarl_press_actor.pth \\
    --workers 8 --device cuda --output outputs/report_demos_v10.json
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import tempfile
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

DEMO_SCENARIOS = [
    dict(id="dev12_crossing3", title="3向交叉 (crossing3)", tier="dev_12ac",
         family="crossing3", seed=61231, aircraft=12, half_km=150.0, fleet="b737",
         det_km=50.0, horizon=150.0, max_steps=360),
    dict(id="dev12_crossing4", title="4向交叉 (crossing4)", tier="dev_12ac",
         family="crossing4", seed=61231, aircraft=12, half_km=150.0, fleet="b737",
         det_km=50.0, horizon=150.0, max_steps=360),
    dict(id="dev12_crossing6", title="6向交叉 (crossing6)", tier="dev_12ac",
         family="crossing6", seed=61231, aircraft=12, half_km=150.0, fleet="b737",
         det_km=50.0, horizon=150.0, max_steps=360),
    dict(id="dev12_head_on", title="双向对头 (head_on)", tier="dev_12ac",
         family="head_on", seed=61231, aircraft=12, half_km=150.0, fleet="b737",
         det_km=50.0, horizon=150.0, max_steps=360),
    dict(id="dev12_yaw_plus15", title="+15° 偏航对称 (yaw_plus15)", tier="dev_12ac",
         family="yaw_plus15", seed=61231, aircraft=12, half_km=150.0, fleet="b737",
         det_km=50.0, horizon=150.0, max_steps=360),
    dict(id="dev12_yaw_minus15", title="−15° 偏航对称 (yaw_minus15)", tier="dev_12ac",
         family="yaw_minus15", seed=61231, aircraft=12, half_km=150.0, fleet="b737",
         det_km=50.0, horizon=150.0, max_steps=360),
    dict(id="ood24_b744_crossing6", title="6向交叉 · 重型0B744", tier="ood_24ac_b744",
         family="crossing6", seed=91001, aircraft=24, half_km=150.0, fleet="b744",
         det_km=50.0, horizon=150.0, max_steps=400),
    dict(id="ood24_b744_merge_funnel", title="漏斗合流 · 重型0B744", tier="ood_24ac_b744",
         family="merge_funnel", seed=91001, aircraft=24, half_km=150.0, fleet="b744",
         det_km=50.0, horizon=150.0, max_steps=400),
    dict(id="ood24_b744_multi_hotspot", title="多热点交叉 · 重型0B744", tier="ood_24ac_b744",
         family="multi_hotspot", seed=91001, aircraft=24, half_km=150.0, fleet="b744",
         det_km=50.0, horizon=150.0, max_steps=400),
    dict(id="ood24_b744_complex", title="复杂空域 · 重型0B744", tier="ood_24ac_b744",
         family="complex_airspace", seed=91001, aircraft=24, half_km=150.0, fleet="b744",
         det_km=50.0, horizon=150.0, max_steps=400),
    dict(id="ood36_crossing6", title="6向密集交叉 (36机)", tier="ood_36ac",
         family="crossing6", seed=91001, aircraft=36, half_km=150.0, fleet="b737",
         det_km=50.0, horizon=150.0, max_steps=400),
    dict(id="ood36_merge_funnel", title="漏斗合流瓶颈 (36机)", tier="ood_36ac",
         family="merge_funnel", seed=91002, aircraft=36, half_km=150.0, fleet="b737",
         det_km=50.0, horizon=150.0, max_steps=400),
    dict(id="ood36_multi_hotspot", title="多热点密集交汇 (36机)", tier="ood_36ac",
         family="multi_hotspot", seed=91001, aircraft=36, half_km=150.0, fleet="b737",
         det_km=50.0, horizon=150.0, max_steps=400),
    dict(id="ood36_complex", title="复杂混合空域 (36机)", tier="ood_36ac",
         family="complex_airspace", seed=91001, aircraft=36, half_km=150.0, fleet="b737",
         det_km=50.0, horizon=150.0, max_steps=400),
    dict(id="rand50_free_flight", title="随机自由飞行 (50机混杂)", tier="rand_50ac_mixed",
         family="random_free_flight", seed=95001, aircraft=50, half_km=200.0, fleet="mixed_full",
         det_km=45.0, horizon=150.0, max_steps=450),
    dict(id="rand50_multi_hub", title="非对称多枢纽 (50机混杂)", tier="rand_50ac_mixed",
         family="asymmetric_multi_hub", seed=95002, aircraft=50, half_km=200.0, fleet="mixed_full",
         det_km=45.0, horizon=150.0, max_steps=450),
    dict(id="rand50_terminal", title="终端进离场混杂 (50机)", tier="rand_50ac_mixed",
         family="terminal_mixed_flow", seed=95001, aircraft=50, half_km=200.0, fleet="mixed_full",
         det_km=45.0, horizon=150.0, max_steps=450),
    dict(id="rand80_free_flight", title="极密自由飞行 (80机混杂)", tier="rand_80ac_mixed",
         family="random_free_flight", seed=95001, aircraft=80, half_km=200.0, fleet="mixed_full",
         det_km=45.0, horizon=150.0, max_steps=500),
    dict(id="rand80_multi_hub", title="极密非对称多枢纽 (80机)", tier="rand_80ac_mixed",
         family="asymmetric_multi_hub", seed=95001, aircraft=80, half_km=200.0, fleet="mixed_full",
         det_km=45.0, horizon=150.0, max_steps=500),
    dict(id="rand80_terminal", title="极密终端进离场 (80机盲测)", tier="rand_80ac_mixed",
         family="terminal_mixed_flow", seed=95001, aircraft=80, half_km=200.0, fleet="mixed_full",
         det_km=45.0, horizon=150.0, max_steps=500),
]

DEMO_MODES = [
    ("uncontrolled", "Uncontrolled (无控直飞下界)",     "uncontrolled", "none"),
    ("mvp_3d",       "MVP-3D (BlueSky 经典3D势场法)",    "mvp_3d",       "none"),
    ("vo_3d",        "VO-3D (ORCA-3D 速度障碍法)",       "vo_3d",        "none"),
    ("sarl_kss",     "SARL + KSS (ICML'26 最强压力版)",  "sarl_press",   "kss"),
    ("pure_s85",     "Pure-S8.5 (纯兜底无RL)",           "pure",         "s85"),
    ("eco_raw",      "Eco Raw (v6.1a 不加护盾)",         "v61",          "none"),
    ("eco_s85",      "Eco + S8.5 (v6.1a 省油版)",        "v61",          "s85"),
    ("fast_raw",     "Fast Raw (v10.0 不加护盾)",        "v10",          "none"),
    ("fast_s85",     "Fast + S8.5 (v10.0 高效版)",       "v10",          "s85"),
]


def _target_stride(aircraft: int) -> int:
    if aircraft >= 80:
        return 3
    if aircraft >= 24:
        return 2
    return 1


def _record_worker(conn, navdata_path: str | None) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    import bluesky as bs
    from bluesky.rl import BatchedBlueSkyConfig, BatchedBlueSkyEnv, enable_rl_fast_mode
    from envs.bluesky_fleet import validate_fleet_profile
    from envs.bluesky_graph import METRES_PER_DEGREE, RADIANS, SCALE
    from envs.bluesky_plan_a import GeoNativeBlueSky

    class _ReusedEnv(GeoNativeBlueSky):
        def __init__(self, config, **kw):
            bs.sim.reset()
            BatchedBlueSkyEnv.__init__(self, config, init_bluesky=False)
            self.family = kw["family"]
            self.timed_departures = True
            self.correlated_yaw = False
            self.training_yaw_degrees = None
            self.observation_scale = replace(SCALE, detection=kw["detection_metres"], horizon=kw["horizon_seconds"])
            self.fleet_profile = validate_fleet_profile(kw["fleet_profile"])
            self.geodesic_navigation = kw.get("geodesic_navigation", False)
            self.cross_track_observation = True
            self.far_conflict_observation = False
            self.selected_altitude_observation = True
            self.include_potential = True
            self.pending_departures = {}
            self.launched_aircraft = 0
            self.scene_category = np.zeros(config.num_envs, dtype=np.int64)
            self.scene_route_count = np.zeros_like(self.scene_category)
            self.layout_generator = torch.Generator().manual_seed(config.seed)
            self.traffic_draws = np.zeros((1, 3), dtype=np.int64)

    tmp_dir = Path(tempfile.mkdtemp(prefix="geo_demo_"))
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
            is_sarl = jcfg.get("is_sarl", False)
            use_kss = jcfg.get("use_kss", False)
            cfg = BatchedBlueSkyConfig(
                num_envs=1, aircraft_per_env=jcfg["aircraft"], sim_dt=0.05, control_dt=6.0,
                max_steps=jcfg["max_steps"], hdg_deadband_deg=0.25, seed=jcfg["seed"],
                airspace_half_km=jcfg["half_km"],
            )
            env = _ReusedEnv(
                cfg, family=jcfg["family"], detection_metres=jcfg["det_km"] * 1000.0,
                horizon_seconds=jcfg["horizon"], fleet_profile=jcfg["fleet"],
                geodesic_navigation=is_sarl,
            )
            enable_rl_fast_mode(False, simdt=0.05)
            rejoin_set: set[int] = set()
            graph = env.reset()
            m_lon = METRES_PER_DEGREE * math.cos(cfg.center_lat * RADIANS)

            def snap_frame():
                traf = bs.traf
                n = int(traf.ntraf)
                return [
                    [
                        int(env.ac_slot[i]),
                        round(float((traf.lon[i] - cfg.center_lon) * m_lon / 1000.0), 1),
                        round(float((traf.lat[i] - cfg.center_lat) * METRES_PER_DEGREE / 1000.0), 1),
                        int(round(float(traf.alt[i] * 3.28084))),
                        int(round(float(traf.cas[i] * 1.94384))),
                        int(round(float(traf.hdg[i]))) % 360,
                    ]
                    for i in range(n)
                ]

            def snap_goals():
                traf = bs.traf
                return {
                    int(env.ac_slot[i]): [
                        round(float((env.ac_orig_lon[i] - cfg.center_lon) * m_lon / 1000.0), 1),
                        round(float((env.ac_orig_lat[i] - cfg.center_lat) * METRES_PER_DEGREE / 1000.0), 1),
                        round(float((env.ac_goal_lon[i] - cfg.center_lon) * m_lon / 1000.0), 1),
                        round(float((env.ac_goal_lat[i] - cfg.center_lat) * METRES_PER_DEGREE / 1000.0), 1),
                        str(traf.type[i]),
                    ]
                    for i in range(int(traf.ntraf))
                }

            def pack_obs(g):
                if is_sarl:
                    return dict(sarl=extract_sarl_obs(bs.traf, env, cfg.aircraft_per_env))
                return dict(
                    graph=tuple(t.numpy() for t in g),
                    physical=tuple(t.numpy() for t in env.physical),
                    kin=env.aircraft_kinematics.numpy(),
                )

            stride = _target_stride(jcfg["aircraft"])
            frames = [snap_frame()]
            goals_map = snap_goals()
            col_events = []
            live_ticks = 0
            cas_sum = 0.0
            step_idx = 0
            conn.send(("init", pack_obs(graph)))

            while True:
                cmd = conn.recv()
                if cmd is None:
                    return
                if is_sarl and use_kss:
                    cmd, _ = apply_sarl_kss_and_recovery(bs.traf, env, cmd, rejoin_set)
                step_cost = float(np.sum(np.abs(cmd[0]) * np.array([1.0, 2.0, 4.0])))
                pre_pos = {}
                traf = bs.traf
                n_live = int(traf.ntraf)
                if n_live > 0:
                    live_ticks += n_live
                    cas_sum += float(np.sum(traf.cas * 1.94384449))
                    for i in range(n_live):
                        s = int(env.ac_slot[i])
                        pre_pos[s] = (
                            round(float((traf.lon[i] - cfg.center_lon) * m_lon / 1000.0), 1),
                            round(float((traf.lat[i] - cfg.center_lat) * METRES_PER_DEGREE / 1000.0), 1),
                        )
                        if s not in goals_map:
                            goals_map[s] = [
                                round(float((env.ac_orig_lon[i] - cfg.center_lon) * m_lon / 1000.0), 1),
                                round(float((env.ac_orig_lat[i] - cfg.center_lat) * METRES_PER_DEGREE / 1000.0), 1),
                                round(float((env.ac_goal_lon[i] - cfg.center_lon) * m_lon / 1000.0), 1),
                                round(float((env.ac_goal_lat[i] - cfg.center_lat) * METRES_PER_DEGREE / 1000.0), 1),
                                str(traf.type[i]),
                            ]

                graph, _rew, terminal, info = env.step_native_audited(cmd, fast=False, track_separation=False)
                step_idx += 1
                term = bool(terminal[0])
                col_mask = info["collision_aircraft"][0]
                if col_mask.any():
                    f_i = round(step_idx / stride, 2)
                    for s in np.flatnonzero(col_mask):
                        if int(s) in pre_pos:
                            col_events.append([f_i, pre_pos[int(s)][0], pre_pos[int(s)][1]])
                if not term and (step_idx % stride == 0):
                    frames.append(snap_frame())
                elif term:
                    frames.append([])

                payload = dict(
                    terminal=term,
                    arrivals=int(info["arrivals"][0]),
                    collisions=int(info["collisions"][0]),
                    exits=int(info["exits"][0]),
                    step_cost=step_cost,
                    rec=None if not term else dict(
                        stride_s=6 * stride,
                        frames=frames,
                        goals=goals_map,
                        col_events=col_events,
                        live_ticks=live_ticks,
                        mean_cas_kts=round(cas_sum / max(1, live_ticks), 1),
                    ),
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


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eco-checkpoint", type=Path, required=True)
    parser.add_argument("--fast-checkpoint", type=Path, required=True)
    parser.add_argument("--sarl-checkpoint", type=Path, required=True)
    parser.add_argument("--navdata", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)

    t0 = perf_counter()
    existing = json.loads(args.output.read_text()) if args.output.is_file() else {}
    out_data = {}
    jobs = []
    for sc in DEMO_SCENARIOS:
        sid = sc["id"]
        out_data[sid] = dict(meta=sc, modes={})
        prev = existing.get(sid, {}).get("modes", {})
        for mid, mlabel, method, sh in DEMO_MODES:
            if mid in prev and prev[mid].get("frames"):
                out_data[sid]["modes"][mid] = prev[mid]
            else:
                jobs.append((sc, mid, mlabel, method, sh))

    if jobs:
        device = torch.device("cuda:0" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
        from envs import bluesky_safety as bsafe
        from envs.bluesky_graph import CROSS_TRACK_NODE_FEATURE
        from eval import admm_gap_mpc as gapmod
        from models.graphformer import Actor
        from train.td3 import encode_action

        needed = {j[3] for j in jobs}
        actors = {}
        for key, path in (("v61", args.eco_checkpoint), ("v10", args.fast_checkpoint)):
            if key in needed:
                st = torch.load(path, map_location=device, weights_only=True)
                act = Actor(
                    width=st["width"],
                    equivariant_actor=st.get("equivariant_actor", False),
                    **st.get("actor_architecture", {}),
                ).to(device)
                act.load_state_dict(st["actor"], strict=True)
                actors[key] = act.eval()
        if "sarl_press" in needed:
            actors["sarl_press"] = build_sarl_actor(args.sarl_checkpoint, device)

        jobs.sort(key=lambda j: (-j[0]["aircraft"], j[0]["id"], j[1]))
        ctx = mp.get_context("spawn")
        workers = []
        for _ in range(args.workers):
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(target=_record_worker, args=(c_conn, str(args.navdata) if args.navdata else None), daemon=True)
            proc.start()
            c_conn.close()
            workers.append((proc, p_conn))
        for _, c in workers:
            tag, payload = c.recv()
            if tag == "error":
                raise RuntimeError(payload)

        free = list(range(len(workers)))
        active = {}

        def compute_cmd(sess, payload):
            sc, _, _, method, sh = sess["job"]
            n_ac = sc["aircraft"]
            if method == "uncontrolled":
                return uncontrolled_commands(n_ac)
            if method == "mvp_3d":
                return mvp_3d_commands(payload["physical"], payload["graph"][0], payload["graph"][-1][0], horizon_s=sc["horizon"])
            if method == "vo_3d":
                return vo_3d_commands(payload["physical"], payload["graph"][0], payload["graph"][-1][0], kin_np=payload["kin"], horizon_s=sc["horizon"])
            if method == "sarl_press":
                ego_np, neigh_np, mask_np, active_np = payload["sarl"]
                cmd_np = np.zeros((1, n_ac, 3), dtype=np.float32)
                live_idx = np.flatnonzero(active_np)
                if len(live_idx):
                    with torch.inference_mode():
                        act_t = actors["sarl_press"](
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
                if method == "pure":
                    action = torch.zeros((1, n_ac, 7), dtype=torch.float32, device=device)
                    action[..., 0] = 1.0
                    cons = None
                else:
                    out = actors[method](*graph)
                    action = encode_action(out)
                    cons = out.consensus_inputs
                commands = action[..., 4:].clone()
                if sh == "s85":
                    if sess["step"] % 2 == 0:
                        commands, _ = bsafe.protected_command(
                            action, phys, graph[2], graph[3], cons, 2, 1,
                            by_component=True, vertical_heading=True, directional_heading=True,
                            extra_rounds=4, batched_layer_search=True, batched_layer_margin=6.0,
                            accelerated_layer_forecast=True, preserve_imminent_clearance=True,
                            early_layer_search=True, exact_layer_forecast=True,
                            joint_layer_search=True, joint_layer_reserve=10.0,
                            infeasible_heading_escape=True, nodes=graph[0],
                            horizon=sc["horizon"], emergency_3d_escape_enabled=True, s8_shield=True,
                            kinematics=kin,
                        )
                    else:
                        rh = gapmod.corridor_recovery_heading(
                            graph[0], sess["prev_ct"], 6.0, recover_off_course=True,
                            horizon=sc["horizon"], s8_shield=True,
                        )
                        commands, _, after = gapmod.plan_gap_maneuver(
                            phys, graph[-1], commands, route_heading=rh, horizontal_progress=True,
                            nodes=graph[0], horizon=sc["horizon"], align_horizon=True,
                            emergency_3d_escape_enabled=True, s8_shield=True, kinematics=kin,
                        )
                        sess["pf"] += int(after[0])
                    sess["prev_ct"] = graph[0][..., CROSS_TRACK_NODE_FEATURE].clone()
                commands = commands.masked_fill(~graph[-1].unsqueeze(-1), 0.0)
                return commands.detach().cpu().numpy()

        def dispatch():
            while free and jobs:
                slot = free.pop(0)
                job = jobs.pop(0)
                sc, _, _, method, sh = job
                conn = workers[slot][1]
                conn.send(("start", dict(sc, is_sarl=(method == "sarl_press"), use_kss=(sh == "kss"))))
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
                            sc, mid, mlabel, _, _ = sess["job"]
                            n_ac = sc["aircraft"]
                            rec = payload["rec"]
                            mksp = round(sess["step"] * 0.1, 2)
                            flt = round((rec["live_ticks"] * 0.1) / n_ac, 2)
                            out_data[sc["id"]]["modes"][mid] = dict(
                                summary=dict(
                                    label=mlabel, aircraft=n_ac, arrivals=sess["arr"],
                                    collisions=sess["col"], exits=sess["ex"],
                                    unresolved=n_ac - sess["arr"] - sess["col"] - sess["ex"],
                                    pf=sess["pf"], cost=round(sess["cost"] / n_ac, 2),
                                    makespan_min=mksp, flight_min=flt,
                                    cas_kts=rec["mean_cas_kts"],
                                    thr=round(sess["arr"] / max(0.1, mksp), 2),
                                ),
                                stride_s=rec["stride_s"],
                                frames=rec["frames"],
                                goals=rec["goals"],
                                col_events=rec["col_events"],
                            )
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

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_data, separators=(",", ":")))
    print(f"SAVED {args.output} ({len(out_data)} scenarios x {len(DEMO_MODES)} modes) in {perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
