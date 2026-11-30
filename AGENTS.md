# AGENTS.md — Reproduction & Engineering Guide for AI Agents

This file instructs autonomous coding and research agents on how to set up, verify, evaluate, and reproduce training for **Geo-ADMM-RL** (through **`v6.1 + S6.2`**) faithfully without breaking physical fidelity, safety invariants, or evaluation hygiene.

---

## 1. Repository Architecture & Non-Negotiable Invariants

### Core Directory Map

| Path | Responsibility |
| --- | --- |
| `core/rstd.py` | Continuous-time analytical CPA distance and forbidden speed intervals (RSTD). |
| `core/conflict_graph.py` | Multi-scale (35–75 km) conflict graph builder (existing + potential edges), graph coloring, connected components. |
| `core/native_vertical.py` | Exact `0.05 s` vertical acceleration & altitude-capture trajectory model (`4.1 μm` parity with native BlueSky). |
| `core/layer_search.py` | Batched paired and joint 3-aircraft discrete altitude layer search (`6 m` margin, `10 m` 3-ac reserve). |
| `core/admm_layer.py` | Distributed ADMM safety projection (Jacobi / colored schedules, canonical `8/ρ` warm-start, unscaled delayed transport, packet loss & delay). |
| `models/graphformer.py` | Edge-Biased `GraphFormer` (`v1`: 3.38M → `v5`: 6.04M actor / 6.89M twin critic with `maneuver_clearance`, `global_context`, `vertical_context`, `horizontal_context`, `decoupled_altitude`, `policy_refinement`), sparse 4-mode SC-MoE `Actor` with exact left-right mirror equivariance (`--equivariant-actor`), and `TwinCritic`. |
| `envs/bluesky_fleet.py` | 9 native BlueSky ICAO aircraft profiles (`B737`, `B738`, `A320`, `B772`, `A333`, `0B744`, `E190`, `C550`, `DH8D`) and named fleet mixtures (`mixed_commercial`, `mixed_full`, `mixed_curriculum`). |
| `envs/bluesky_traffic.py` | 15 traffic scenarios (6 core + 9 extended complex airspace), 3 held topologies (`crossing13/15/17`), and training mixtures (`full_mixture`, `complex_mixture`, `universal_mixture`). |
| `envs/bluesky_graph.py` | 24D node + 18D edge observation features, multi-scale sensing normalization, and `reobserve_at_scale`. |
| `envs/bluesky_plan_a.py` | Native BlueSky CPU batched rollout adapter (`BatchedBlueSkyEnv` from `bluesky-for-rl` `plan-a-batched-cpu`). |
| `envs/bluesky_plan_b.py` | Accelerator-resident vectorized heterogeneous rollout adapter (`TorchVecAirspaceEnv` from `bluesky-for-rl` `plan-b-pytorch-gpu`). |
| `envs/bluesky_safety.py` | Runtime safety wrapper combining actor output, ADMM projection, directional heading guard, layer search, symmetric vertically-infeasible horizontal escape (`S5.2–S6.2`), and lexicographic corridor guard. |
| `eval/admm_gap_mpc.py` | Zero-communication decentralized MPC during ADMM communication gaps (`12 s / 18 s / 24 s / 30 s`), S6.1/S6.2 mirror-equivariant colinear inward tie-break, and isolated zero-pf LNAV corridor recovery. |
| `eval/bluesky_pair.py` | Official native `0.05 s` frame-by-frame paired evaluator across core, extended, multi-scale, and heterogeneous fleet scenarios. |
| `eval/multiscale_benchmark.py` | Structured multi-scale (`75/150/250 km`), multi-count (`8–36 ac`), heterogeneous fleet, and communication-loss matrix runner with `--parallel-pairs` and multi-PPU sharding. |
| `eval/stage_acceptance.py` | Frozen operational acceptance gates (`EXACT_NATIVE_PROTOCOL`, `MPC_COMMUNICATION`). |
| `eval/bluesky_figure4_matrix.py` | Exp 1 Figure 4 benchmark (`geo` vs `sarl-kss` vs `hold-kss`, 15 manifests). |
| `eval/bluesky_paper_*.py` | Paper evaluation suite: Exp 2 & 3 (`generalization`), Exp 4 (`exp4`), Exp 5 (`exp5`), Exp 6 (`exp6`), and SHA-256 auditor (`audit`). |
| `train/td3.py` | Multi-step Twin-Critic TD3 learner, calibrated multi-step raw collision head, 7-term coordinated loss (safe-hold regularizer, corridor wall barrier, S6.1 heading-escape distillation, hold/act thermostat), stratified/terminal/topology replay, mirror replay. |
| `train/bluesky_td3.py` | Unified RL training CLI (`--plan a|b|native`). |
| `train/bluesky_stage2.py` | Stage 2 gated admission, dual-panel native dev checkpoint selection, and early stopping. |
| `configs/b737_legacy_cruise.json` | Measured native BlueSky B737 legacy cruise calibration (`a=2.0 m/s^2`, `bank=25 deg`, `vs=7.62 m/s`). |
| `reports/v61_s62_benchmark_summary.json` | Canonical machine-readable summary of the `v6.1 + S6.2` 20-cell stress & blind OOD benchmark (`6,768 ac/model × 4`) with checkpoint SHA-256 digests. |
| `docs/v6-technical-report.html` | Standalone interactive HTML technical report covering `v1 → v6.1 + S6.2`, 15 scenarios, 9 aircraft, training paradigm, and 20-cell dashboard. |
| `tests/test_geometry.py` | **123** unit, geometry, safety-layer, v5 architecture, S6.2 shield, equivariance, fleet, and protocol regression tests. |

### Physical & Protocol Invariants (DO NOT VIOLATE)

- **Separation thresholds**: Horizontal `< 5.0 km` AND Vertical `< 300 ft (91.44 m)` = collision.
- **Arrival / Exit thresholds**: `< 5.0 km` to destination = arrival; `> 20.0 km` cross-track deviation = exit.
- **Official evaluation step size**: Native BlueSky `bs.sim.step()` with `fast=False`, `sim_dt = 0.05 s`, frame-by-frame event check (`0.05 s`), `control_dt = 6.0 s`, `max_steps = 400`.
- **Action cost proxy**: Per-aircraft cumulative normalized command magnitudes weighted by `(speed, altitude, heading) = (1, 2, 4)`.
- **Mirror equivariance**: Under `--equivariant-actor`, left-right mirror reflection must produce exact `0.0` error on raw actor outputs, discrete mode routing, ADMM warm-start heads (`even` parity), and S6.2 projected commands.
- **4-Tier Seed & Evaluation Discipline (Strict Anti-Hack Isolation)**:
  - **Tier-0 Training**: Random episode seeds on Plan B (`universal_mixture`, `mixed_curriculum` — deliberately excluding `0B744`).
  - **Tier-1 Frozen Development Panels** (checkpoint selection & tuning): `61231–61235` and `75121–75125` (evaluated under unmodified frozen safety layer AND S6.2).
  - **Tier-2 Stress Matrix**: `81001–81003` (30-ac dense/complex, `mixed_full`, `65 km / 180 s` sensing).
  - **Tier-2B Blind OOD Matrix** (never tuned against): `91001–91003` (36-ac ultra-dense, unseen `0B744` heavy quad, 40% packet loss + 24 s comm, `75 km / 200 s` sensing, hard 24-ac `mixed_full`).
  - **Tier-3 Formal Holdout** (**SEALED — final reporting ONLY, never tune on these**): `12001–12005`.

---

## 2. Environment & Dependency Setup

### Python Requirements

- Python `3.10` – `3.12`
- `torch` (CPU, CUDA, or PPU PyTorch build), `numpy`, `scipy`, `pytest`, plus BlueSky's lightweight runtime dependencies (`msgpack`, `pyzmq`, etc., listed in `bluesky-for-rl`).

### Clone External BlueSky Accelerator Branches

This repo intentionally excludes `third_party/`. Clone the two branches of [`Reek12138/bluesky-for-rl`](https://github.com/Reek12138/bluesky-for-rl) into `third_party/`:

```bash
mkdir -p third_party
git clone -b plan-a-batched-cpu https://github.com/Reek12138/bluesky-for-rl.git third_party/bluesky-plan-a
git clone -b plan-b-pytorch-gpu https://github.com/Reek12138/bluesky-for-rl.git third_party/bluesky-plan-b
```

Verified reference commits:
- `plan-a-batched-cpu`: `406a22fbf31c4e141442e1fc745b6b3c1c35fbd2`
- `plan-b-pytorch-gpu`: `f38a7d9b200750b226c49af149b2d0b49b0e4772`

### `PYTHONPATH` Selection Rule

Because both branches expose top-level package `bluesky`, set `PYTHONPATH` strictly per backend:
- **Native evaluation / Plan A training (`--plan a` or `--plan native`)**:
  ```bash
  export PYTHONPATH="third_party/bluesky-plan-a:."
  ```
- **Plan B GPU/PPU training (`--plan b`) and full 123-test pytest run**:
  ```bash
  export PYTHONPATH="third_party/bluesky-plan-b:."
  ```

### Hardware Device Note (`--device cpu | ppu | cuda`)

- All training and evaluation entrypoints accept `--device cpu`, `--device ppu`, or `--device cuda`.
- `--device ppu` enforces the strict single **PPU-ZW810E** allocation guard used for published benchmarks; `--device cuda` runs directly on any NVIDIA CUDA GPU (`cuda:0`).
- When running pytest on high-core CPU machines, set `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` to avoid OpenMP spinlock contention.

### Navigation Cache Deduplication Tip

BlueSky generates a ~15.73 MiB navdata cache per fresh working directory. Reuse a single pre-generated navdata cache file across evaluation runs by passing `--navdata /path/to/navdata.dat`.

---

## 3. Fast Verification Gate (Run Before & After Any Code Edit)

### 3.1 Full Unit & Regression Suite (123 Tests)

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=third_party/bluesky-plan-b:. \
  python -B -m pytest tests -q -p no:cacheprovider
```

Expected: `123 passed` (always pass `tests` explicitly so pytest does not collect duplicate `third_party/` BlueSky test suites).

### 3.2 Geometry Kernel Micro-Benchmark

```bash
python -B -m eval.benchmark_geometry --device cpu --batch 32 --repeat 5
# On accelerator (PPU / CUDA):
python -B -m eval.benchmark_geometry --device ppu --batch 512 --repeat 20
```

### 3.3 Simulator Parity Checks

```bash
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.verify_plan_a
PYTHONPATH=third_party/bluesky-plan-b:. python -B -m eval.verify_plan_b_ppu
```

---

## 4. Reproducing Inference & Evaluation

### 4.1 Native `0.05 s` Paired Evaluation (`eval.bluesky_pair`)

**Frozen safety protocol** (unmodified release gate) vs **S6.2 lexicographic shield** (add `--infeasible-heading-escape --gap-mpc-horizontal-progress`):

```bash
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.bluesky_pair \
  --baseline <baseline.pt> \
  --candidates <v61a_8k.pt> <v61_soup_40_60.pt> \
  --output outputs/eval_dev_s62 \
  --device cpu \
  --seed 61231 --seeds 5 \
  --aircraft 12 --control-dt 6.0 --max-steps 400 \
  --admm-k 2 --admm-fallback 0 --component-projection \
  --vertical-heading --directional-heading --dense-extra-rounds 2 \
  --batched-layer-search --early-layer-search \
  --exact-layer-forecast --batched-layer-margin 6.0 \
  --joint-layer-search --joint-layer-reserve 10.0 \
  --admm-communication-period 12.0 --admm-gap-policy mpc \
  --infeasible-heading-escape --gap-mpc-horizontal-progress \
  --ablation --ablate-baseline \
  --parallel-pairs 6
```

- **Development panels**: `--seed 61231` (Panel 1) and `--seed 75121` (Panel 2).
- **Cold-start ADMM ablation**: add `--cold-start-admm`.
- **Heterogeneous / OOD sweeps**: add `--fleet-profile mixed_full` (or `b744`), `--detection-km 75 --horizon-seconds 200`, `--aircraft 36`, or `--admm-packet-loss 0.4 --admm-communication-period 24`.
- **Formal holdout** (final reporting ONLY): `--seed 12001` (currently **sealed** for v2–v6).

### 4.2 Multi-Scale, Multi-Count & Complex-Airspace Matrix (`eval.multiscale_benchmark`)

```bash
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.multiscale_benchmark \
  --baseline <baseline.pt> \
  --candidates <v61a_8k.pt> \
  --output outputs/multiscale_matrix \
  --device cpu --parallel-pairs 6
```

### 4.3 Verifying the Stage Acceptance Gate & Paper Suite (Exp 1–6)

```bash
python -B -m eval.stage_acceptance <outputs/eval_formal_holdout/comparison.json>
```

Paper matrix runners (all require a verified `acceptance.json` and matching checkpoint):
- `eval.bluesky_figure4_matrix` (Exp 1 Figure 4: Geo vs SARL+KSS vs Hold+KSS)
- `eval.bluesky_paper_generalization` (Exp 2 unseen 13/15/17 routes & Exp 3 30/50/80-ac scaling)
- `eval.bluesky_paper_exp4` (Exp 4 30-ac head-on, ±15° yaw, 25 perturbations)
- `eval.bluesky_paper_exp5` (Exp 5 61-config ADMM communication matrix)
- `eval.bluesky_paper_exp6` (Exp 6 ablations: 24-step vs 1-step, no projection, no potential edges, KSS substitution)
- `eval.bluesky_paper_audit` (Full SHA-256 artifact & protocol audit)

---

## 5. Reproducing Training (Stage 0 → Stage 1 v6.1 → Stage 2)

### Stage 0: Analytical Expert Data Generation & Behavior Cloning (BC Initialization)

```bash
python -B -m train.pilot_data \
  --reference <reference_geometry_solver_dir> \
  --output outputs/stage0/data \
  --train 2048 --validation 384 --ood 384 \
  --aircraft 6 --workers 6 --with-altitude

python -B -m train.behavior_clone \
  --data outputs/stage0/data \
  --output outputs/stage0/bc_model \
  --device ppu --epochs 12 --batch 32 --width 256 --seed 21701
```

### Stage 1: Plan B Single-PPU `v6.1` Equivariant v5 GraphFormer Training

Runs on a single PPU/GPU (`512` device-resident airspaces, `v5` 6.04M equivariant GraphFormer, `universal_mixture` 65/35 + `mixed_curriculum` heterogeneous fleet + multi-scale sensing + 7-term coordinated loss + S6.1/S6.2 heading-escape distillation):

```bash
PYTHONPATH=third_party/bluesky-plan-b:. python -B -m train.bluesky_td3 \
  --plan b --device ppu \
  --output outputs/v61a_univ65_mc24_12k \
  --initialize <v5_or_v4_init_checkpoint.pt> \
  --initialize-critic \
  --v5-architecture --equivariant-actor \
  --family universal_mixture --fleet-profile mixed_curriculum \
  --timed-departures --physics64 \
  --envs 512 --aircraft 24 \
  --sim-dt 0.25 --control-dt 6.0 --max-steps 400 \
  --performance-calibration configs/b737_legacy_cruise.json \
  --detection-km 50 --multi-scale-sensing-fraction 0.35 \
  --selected-altitude-observation --cross-track-observation \
  --admm-k 2 --admm-fallback 0 --component-projection \
  --vertical-heading --directional-heading --dense-extra-rounds 2 \
  --batched-layer-search --early-layer-search \
  --exact-layer-forecast --batched-layer-margin 6.0 \
  --joint-layer-search --joint-layer-reserve 10.0 \
  --admm-communication-period 12 --admm-gap-policy mpc \
  --infeasible-heading-escape --gap-mpc-horizontal-progress \
  --projected-target-action --projected-actor-ste \
  --executed-action-critic --condition-raw-critic --raw-collision-critic \
  --mirror-replay --stratified-replay --balance-protection-terminal-replay \
  --return-window 24 --multi-step-return --window-terminal-events \
  --distill-unprotected-projection --distill-gap-mpc \
  --per-aircraft-distill-feasible --equivariant-distill-teacher \
  --zero-proposal-distill-teacher --distill-heading-escape \
  --hold-act-balanced-projection --projection-hold-fraction 0.35 \
  --actor-dense-risk --actor-overlap-risk \
  --actor-risk-vertical-margin 3.0 --actor-risk-horizontal-margin 500 \
  --actor-risk-topk 8 --actor-risk-heading-scale 2.5 \
  --shaped-reward --lookahead-weight 0.7 --raw-risk-weight 0.85 \
  --navigation-weight 1.5 --safe-navigation-weight 0.20 \
  --projection-weight 0.14 --coordination-weight 0.15 \
  --safe-hold-weight 0.12 --corridor-barrier-weight 0.25 \
  --actor-q-weight 0.45 --raw-q-weight 0.20 \
  --maneuver-lr-scale 1.5 --critic-huber-beta 1.0 \
  --batch 64 --inference-batch 256 --updates 10 --replay 8192 \
  --learning-rate 1.0e-4 --cosine-updates 12000 \
  --target-updates 12000 --checkpoint-every 2000
```

**Checkpoint Selection & Model-Soup Protocol (Critical)**:
- Evaluate every `2,000` updates (`2k..12k`) on **both** native `0.05 s` frozen development panels (`61231–61235` and `75121–75125`, protected & raw), 4-case native Critic Q ranking (`eval.bluesky_team_preference_audit`), and 256-state mirror symmetry audit.
- Never select solely by final update step: in `v6.1a`, **`8k`** achieved the balanced optimum (`Frozen Dev 718/720 c=0`, `Q=4/4`, `Mirror=0.0`, `Raw 665/720`), and a zero-compute linear soup `0.4 * v5.1a@8k + 0.6 * v6.1a@8k` (`v6.1-Soup-40-60`) lifted Dev Raw to `680/720 (94.44%, dev-61231 96.94%)` while retaining `Q=4/4` and `Mirror=0.0`.

### Stage 2: Plan A Native `0.05 s` High-Fidelity Refinement (`train.bluesky_stage2`)

Optional short high-fidelity refinement using native Plan A (`9 workers × 8 envs`, `dt=0.05 s`, LR = `1/5` of Stage 1), gated by dual-panel native development evaluation and 4-case Critic Q early stopping (`< 3/4` or 2 consecutive regressions retains the incoming Stage 1 checkpoint).

---

## 6. Hard-Won Engineering Pitfalls for Agents

1. **NEVER report Plan B (`dt=0.25 s`) or 6 s control-frame checks as final metrics.** Plan B can hide brief mid-step intrusions; all publishable metrics MUST come from native `bs.sim.step()` (`dt=0.05 s`, frame-by-frame audit).
2. **NEVER tune on Blind OOD (`91001–91003`) or Formal Holdout (`12001–12005`).** Keep `12001–12005` sealed until final release evaluation.
3. **NEVER disable `--exact-layer-forecast` or `--batched-layer-margin 6.0` in release evaluations.** Linear altitude extrapolation underestimates climb inertia by `2 mm – 25 cm`, causing false-safe grazing collisions during dense crossings.
4. **NEVER break `--equivariant-actor` or ADMM warm-start reflection parity.** After any change to `envs/observations.py`, `envs/bluesky_graph.py`, `envs/bluesky_safety.py`, `eval/admm_gap_mpc.py`, or `models/graphformer.py`, verify exact `0.0` mirror error via `pytest` and a frozen-state symmetry audit.
5. **Preserve S6.2 lexicographic priority.** In `envs/bluesky_safety.py` and `eval/admm_gap_mpc.py`, collision avoidance and CPA maximization MUST strictly dominate corridor-wall distance; corridor-wall preference is only a safe tie-breaker.
6. **Keep git clean.** Never commit `third_party/`, `*.pt` weights, `navdata` caches, logs, internal cluster paths in Python code, or tokens/credentials. Always run `python -B` and `-p no:cacheprovider`.
