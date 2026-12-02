# AGENTS.md — Reproduction & Engineering Guide for AI Agents

This file instructs autonomous coding and research agents on how to set up, verify, evaluate, benchmark baselines, and reproduce training for **Geo-ADMM-RL** (through **`v10.0 + S8.5`**, Eco & Fast dual-regime) without breaking physical fidelity, strict per-ICAO kinematics, mirror equivariance, or anti-hack seed isolation.

---

## 1. Repository Architecture & Non-Negotiable Invariants

### Core Directory Map

| Path | Responsibility |
| --- | --- |
| `core/rstd.py` | Continuous-time analytical CPA distance and forbidden speed intervals (RSTD). |
| `core/conflict_graph.py` | Multi-scale (35–75 km) conflict graph builder (existing + potential edges), graph coloring, connected components. |
| `core/native_vertical.py` | Exact `0.05 s` per-ICAO vertical acceleration & altitude-capture trajectory model (`vs_def` `5.60–9.00 m/s`, `4.1 μm` parity with native BlueSky). |
| `core/layer_search.py` | Batched paired and joint 3-aircraft discrete altitude layer search (`6 m` margin, `10 m` 3-ac reserve). |
| `core/admm_layer.py` | Distributed ADMM safety projection (`K=2` + `extra_rounds=4` on dense cliques, canonical `8/ρ` warm-start, packet loss & delay resilience). |
| `models/graphformer.py` | Edge-Biased `GraphFormer` (`v5`: 6.04M actor / 6.89M twin critic with `maneuver_clearance`, `global_context`, `vertical_context`, `horizontal_context`, `decoupled_altitude`, `policy_refinement`), sparse 4-mode SC-MoE `Actor` with exact Z₂ left-right mirror equivariance (`--equivariant-actor`), and `TwinCritic`. |
| `envs/bluesky_fleet.py` | 9 native BlueSky ICAO aircraft profiles (`B737`, `B738`, `A320`, `B772`, `A333`, `0B744`, `E190`, `C550`, `DH8D`) with exact per-ICAO `vs_def` (`5.60–9.00 m/s`) and `bank_def` (`20°–28°`), plus `mixed_commercial`, `mixed_full`, `mixed_curriculum`. |
| `envs/bluesky_traffic.py` | 21 named airspace topologies (6 core + 12 extended including `random_free_flight`, `asymmetric_multi_hub`, `terminal_mixed_flow` + 3 held `crossing13/15/17`) and training mixtures (`universal_mixture`, `real_airspace_mixture`). |
| `envs/bluesky_graph.py` | 24D node + 18D edge observation features, multi-scale sensing normalization, `CROSS_TRACK_NODE_FEATURE = 9`. |
| `envs/bluesky_plan_a.py` | Native BlueSky CPU batched rollout adapter (`BatchedBlueSkyEnv`) with ATC entry-gate metering and strict per-ICAO `vs_def`/`bank_def` autopilot wiring. |
| `envs/bluesky_plan_b.py` | GPU-resident vectorized heterogeneous rollout adapter (`TorchVecAirspaceEnv`, ~2,915× simulation speedup). |
| `envs/bluesky_safety.py` | **S8.5 5-Tier Decoupled Safety Shield**: T1 component ADMM (`K=2+4`) → T2 batched 4-stack / joint-3 exact vertical layer search → T3 infeasible heading escape → T4 last-28s 3D TCAS-RA emergency escape → T5 Z₂ mirror-equivariant corridor boundary wall shield. |
| `eval/admm_gap_mpc.py` | Zero-communication odd-step Gap-MPC (Nominal + Sense dual-track pessimistic forecast, 12–24 s comm periods), last-28s 3D escape, and Z₂ corridor recovery. |
| `baselines/classical_3d.py` | Classical geometric baselines: `uncontrolled_commands`, `mvp_3d_commands` (BlueSky 3D potential field), `vo_3d_commands` (ORCA-3D). |
| `baselines/sarl_evaluator.py` | ICML 2026 SARL (`Gu et al.`) `SparseActor` (20D ego / 15D neighbor / PERG / SC-MoE), live BlueSky observation extractor, and official KSS + LNAV recovery bridge. |
| `baselines/sarl/` | Full audited SARL (ICML 2026) reproduction sub-project (`scripts/`, `variants/`, `tests/test_paper_models.py`, `reports/`, `README.md`). |
| `eval/paper_benchmark.py` | Unified persistent-worker 5-tier 20-cell (`12 → 80 ac`, 60 episodes, 2,106 ac/method) benchmark runner supporting all 9 algorithms, shield ablations, comms loss, and ADS-B observation noise. |
| `eval/record_demo_trajectories.py` | Records all 20 scenarios × 9 algorithms (180 real `0.05 s` trajectories) for `docs/v10-technical-report.html`. |
| `eval/bluesky_pair.py` / `eval/multiscale_benchmark.py` | Paired native `0.05 s` evaluator and multi-scale (`75/150/250 km`) matrix runner. |
| `train/td3.py` / `train/bluesky_td3.py` | Multi-step Twin-Critic TD3 learner with calibrated raw collision critic, axis-decoupled upstream decongestion (`--upstream-speed-alt-only`), and **v10.0 mirror-even free-flow cruise efficiency synergy** (`_cruise_clear_masks`, `--cruise-efficiency-weight`, `--cruise-target-speed`, `--efficiency-reward-weight`, `exclude_hold`/`exclude_mask`). |
| `scripts/train_v10.sh` | Clean parameterized single-GPU launch script for reproducing `v10.0` (Fast) from `v6.1a@8k` (Eco). |
| `reports/v10_paper_benchmark_summary.json` | Canonical machine-readable summary of Suites 1–5 + `v10.0` (`Eco` vs `Fast` vs `Pure-S8.5` vs all baselines, ablations, comms/noise/latency). |
| `docs/v10-technical-report.html` | Self-contained 9-section (`§0–§8`) interactive HTML technical report with 7 inline SVGs, full glossary, and 20-scenario × 9-algorithm 60 FPS animations. |
| `tests/` | Full regression test suite covering geometry, S8.5 shield, mirror equivariance, `v10.0` efficiency synergy (`test_td3_v10_efficiency.py`), and baselines (`test_baselines.py`). |

### Physical & Protocol Invariants (DO NOT VIOLATE)

- **Separation thresholds**: Horizontal `< 5.0 km` AND Vertical `< 300 ft (91.44 m)` = collision.
- **Arrival / Exit thresholds**: `< 5.0 km` to destination = arrival; `> 20.0 km` cross-track deviation (`xtk`, node index `CROSS_TRACK_NODE_FEATURE = 9`) = exit.
- **Official evaluation step size**: Native BlueSky `bs.sim.step()` with `fast=False`, `sim_dt = 0.05 s`, frame-by-frame event check (`0.05 s`), `control_dt = 6.0 s`.
- **Strict per-ICAO kinematics**: Never hardcode homogeneous `7.62 m/s` / `25°` assumptions inside safety forecast or autopilot; always propagate per-aircraft `vs_def` (`5.60–9.00 m/s`) and `bank_def` (`20°–28°`).
- **Action cost proxy**: Per-aircraft cumulative normalized command magnitudes weighted by `(speed, altitude, heading) = (1, 2, 4)`.
- **Mirror equivariance (Exact Z₂ Parity)**: Under `--equivariant-actor`, left-right mirror reflection MUST produce `0.0` error on raw actor outputs, discrete mode routing, ADMM warm-start heads (`even` parity), `v10.0` `_cruise_clear_masks` (`even` parity), and S8.5 projected commands.
- **Strict Anti-Hack Seed Isolation**:
  - **Tier-0 Training**: Random episode seeds on Plan B (`universal_mixture` / `real_airspace_mixture`, `mixed_curriculum` — deliberately excluding `0B744`).
  - **Tier-1 Dev (`dev_12ac`)**: `61231–61233` (and `61231–61235` / `75121–75125`).
  - **Tier-2B Blind OOD (`ood_24ac_b744`, `ood_36ac`)**: `91001–91003` (unseen `0B744` heavy quad & 36-ac bottleneck).
  - **Tier-2C High-Density Random Heterogeneous (`rand_50ac_mixed`, `rand_80ac_mixed`)**: `95001–95003` (400 km random free-flight, asymmetric multi-hub, blind terminal mixed flow).
  - **Tier-3 Formal Holdout**: **`12001–12005` — 100% SEALED** (never tune on these).

---

## 2. Environment & Dependency Setup

### Python Requirements

- Python `3.10` – `3.12`
- `torch` (CUDA or CPU), `numpy`, `scipy`, `pytest`, plus BlueSky's lightweight runtime dependencies (`msgpack`, `pyzmq`, etc.).

### Clone External BlueSky Accelerator Branches

`third_party/` and `baselines/sarl/third_party/` are excluded from git. Clone the two branches of [`Reek12138/bluesky-for-rl`](https://github.com/Reek12138/bluesky-for-rl):

```bash
mkdir -p third_party
git clone -b plan-a-batched-cpu https://github.com/Reek12138/bluesky-for-rl.git third_party/bluesky-plan-a
git clone -b plan-b-pytorch-gpu https://github.com/Reek12138/bluesky-for-rl.git third_party/bluesky-plan-b
```

Optional (only needed when running standalone training scripts inside `baselines/sarl/`):

```bash
mkdir -p baselines/sarl/third_party
git clone https://github.com/Gu-2002/SARL.git baselines/sarl/third_party/SARL
```

### `PYTHONPATH` Selection Rule

Because both BlueSky branches expose top-level package `bluesky`, set `PYTHONPATH` strictly per backend:
- **Native `0.05 s` evaluation / Plan A (`eval.paper_benchmark`, `eval.bluesky_pair`, `--plan a`)**:
  ```bash
  export PYTHONPATH="third_party/bluesky-plan-a:."
  ```
- **Plan B GPU training (`--plan b`, `scripts/train_v10.sh`) and full pytest**:
  ```bash
  export PYTHONPATH="third_party/bluesky-plan-b:."
  ```

### Navigation Cache Deduplication Tip

BlueSky generates a ~15.7 MiB `navdata.p` cache per fresh working directory. Reuse a single pre-generated cache across parallel workers by passing `--navdata /path/to/navdata.p`.

---

## 3. Fast Verification Gate (Run Before & After Any Code Edit)

### 3.1 Full Unit & Regression Suite (136 Tests)

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=third_party/bluesky-plan-b:. \
  python -B -m pytest tests -q -p no:cacheprovider
```

Expected: `136 passed` (covers geometry, S8.5 shield, mirror equivariance, `v10.0` efficiency synergy, and `baselines.classical_3d` / `baselines.sarl_evaluator`). Always pass `tests` explicitly so pytest does not collect duplicate `third_party/` BlueSky test suites.

To additionally verify the standalone SARL reproduction tests after cloning `Gu-2002/SARL` into `baselines/sarl/third_party/SARL`:

```bash
PYTHONPATH=baselines/sarl/third_party/SARL:. \
  python -B -m pytest baselines/sarl/tests -q -p no:cacheprovider
```

### 3.2 Simulator Parity & Geometry Micro-Benchmark

```bash
python -B -m eval.benchmark_geometry --device cuda --batch 512 --repeat 20
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.verify_plan_a
PYTHONPATH=third_party/bluesky-plan-b:. python -B -m eval.verify_plan_b_ppu
```

---

## 4. Reproducing Benchmarks, Baselines & Demos

### 4.1 Unified 5-Tier (2,106-ac) Paper Benchmark (`eval.paper_benchmark`)

```bash
# 1) Ours-Fast (v10.0@3k + S8.5) — expected 100.00% (2106/2106, 0 col, 0 ex, 0 un, flt 18.38m, mksp 23.73m, thr 1.37/m)
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.paper_benchmark \
  --method rl --shield s85 --checkpoint <v10_checkpoint_0003000.pt> \
  --workers 8 --device cuda --output outputs/bench_fast_s85.json

# 2) Ours-Eco (v6.1a@8k + S8.5) — expected 100.00% (2106/2106, 0 col, 0 ex, 0 un, cost 11.81)
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.paper_benchmark \
  --method rl --shield s85 --checkpoint <v61a_checkpoint_0008000.pt> \
  --workers 8 --device cuda --output outputs/bench_eco_s85.json

# 3) Pure-S8.5 (Zero-RL Shield Baseline)
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.paper_benchmark \
  --method pure_s85 --shield s85 --workers 8 --device cuda --output outputs/bench_pure_s85.json

# 4) Classical geometric baselines: uncontrolled / mvp_3d / vo_3d
for m in uncontrolled mvp_3d vo_3d; do
  PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.paper_benchmark \
    --method "$m" --shield none --workers 8 --device cpu --output "outputs/bench_${m}.json"
done

# 5) ICML 2026 SARL + KSS baseline (using checkpoint trained via baselines/sarl/)
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.paper_benchmark \
  --method sarl --shield kss --checkpoint <sarl_actor.pth> \
  --workers 8 --device cuda --output outputs/bench_sarl_kss.json

# 6) Stress suites: Comms loss (60% / 24s) or ADS-B noise (100m / 1.5 m/s / 25ft)
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.paper_benchmark \
  --method rl --shield s85 --checkpoint <ckpt.pt> \
  --comm-period 24.0 --packet-loss 0.60 --workers 8 --device cuda --output outputs/bench_comm60.json

PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.paper_benchmark \
  --method rl --shield s85 --checkpoint <ckpt.pt> \
  --noise-pos-m 100 --noise-vel-mps 1.5 --noise-alt-ft 25 \
  --workers 8 --device cuda --output outputs/bench_adsb100m.json
```

### 4.2 Recording 20-Scenario × 9-Algorithm Interactive Demos (`eval.record_demo_trajectories`)

```bash
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.record_demo_trajectories \
  --eco-checkpoint <v61a_checkpoint_0008000.pt> \
  --fast-checkpoint <v10_checkpoint_0003000.pt> \
  --sarl-checkpoint <sarl_press_actor.pth> \
  --workers 8 --device cuda --output outputs/report_demos_v10.json
```

### 4.3 SARL (ICML 2026) Standalone Sub-Project (`baselines/sarl/`)

See [`baselines/sarl/README.md`](baselines/sarl/README.md) for standalone Case 1/2/3 CTDE training, Figure 4 route preparation, and no-rejoin ablation reproduction.

---

## 5. Reproducing Training (v6.1a Eco → v10.0 Fast)

### 5.1 Stage 1 Eco Base (`v6.1a`)

Train the sparse low-cost `v6.1a` equivariant `v5` GraphFormer base (`512` GPU airspaces, `universal_mixture` + `mixed_curriculum`, `--safe-hold-weight 0.12 --corridor-barrier-weight 0.25`) for 12,000 updates and select the balanced `checkpoint-0008000.pt` via native dev panels + 4-case Critic Q audit + `0.0` mirror error audit.

### 5.2 Stage 1b Fast Efficiency-Synergy (`v10.0`, ~32 min on single RTX 4090)

Run the parameterized launcher [`scripts/train_v10.sh`](scripts/train_v10.sh):

```bash
INIT_CKPT=<v61a_checkpoint_0008000.pt> \
OUT_DIR=outputs/v10_eff_run \
DEVICE=cuda \
bash scripts/train_v10.sh
```

Key `v10.0` design flags (implemented in `train/td3.py` & `train/bluesky_td3.py`, verified by `tests/test_td3_v10_efficiency.py`):
- `--efficiency-reward-weight 0.60`: rewards rapid collision-free forward progress.
- `--cruise-efficiency-weight 0.35 --cruise-target-speed 0.925`: mirror-even cruise acceleration loss active ONLY on `_cruise_clear_masks` (zero 3D conflict risk within 150 s lookahead).
- `exclude_hold` in `_navigation_loss` & `exclude_mask` in `_anchor_loss`: prevents HOLD/Eco-anchor losses from fighting cruise speedup on clear aircraft while preserving full anchor stability on conflicting aircraft.
- `--intervention-penalty 0.10`: penalizes fighting the S8.5 shield so safety interventions stay low (`PF 298 → 164`).
- Evaluate checkpoints at `1500 / 3000 / 4500` updates on native `0.05 s` benchmark; **`checkpoint-0003000.pt`** achieves the `100.00%` zero-collision Pareto optimum.

---

## 6. Hard-Won Engineering Pitfalls for Agents

1. **NEVER report Plan B (`dt=0.25 s`) or 6 s control-frame checks as final metrics.** All publishable results MUST come from native `bs.sim.step()` (`dt=0.05 s`, frame-by-frame audit).
2. **NEVER tune on Blind OOD (`91001–91003`) or Formal Holdout (`12001–12005`).** Keep `12001–12005` sealed until final release evaluation.
3. **NEVER read cross-track from the wrong node index.** `CROSS_TRACK_NODE_FEATURE = 9` in `envs/bluesky_graph.py` (never index `23`).
4. **NEVER break exact Z₂ mirror equivariance.** After modifying `envs/bluesky_graph.py`, `envs/bluesky_safety.py`, `eval/admm_gap_mpc.py`, `models/graphformer.py`, or `train/td3.py` (`_cruise_clear_masks`), run `pytest tests/test_td3_v10_efficiency.py tests/test_geometry.py`.
5. **Preserve S8.5 lexicographic priority.** Collision avoidance and CPA clearance MUST strictly dominate corridor-wall distance; corridor-wall preference is only a safe tie-breaker, and Tier 5 corridor wall shield never introduces a new 3D conflict.
6. **Keep git 100% clean & open-source safe.** Never commit `third_party/`, `baselines/sarl/third_party/`, `*.pt`/`*.pth` weights, `navdata.p` caches, logs, `.DS_Store`, internal cluster paths, usernames, or tokens/credentials. Always run `python -B` and `-p no:cacheprovider`.
