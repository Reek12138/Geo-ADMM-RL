# SARL (ICML 2026) Reproduction Sub-Project

Clean, audited reproduction of **SARL: Structure-Aligned Reinforcement Learning for Bridging the Perception-Action Gap in Airspace** (Binhao Gu et al., ICML 2026, PMLR vol. 306), maintained inside `Geo-ADMM-RL/baselines/sarl/` as a standalone comparison baseline.

## 1. Upstream Audit & Fixes

During reproduction of the upstream repository (`https://github.com/Gu-2002/SARL.git`, commit `e7bc9f2`), four blocking defects were identified and fixed cleanly without modifying upstream git history (see [`reports/upstream_audit.md`](reports/upstream_audit.md) and [`reports/implementation_assumptions.md`](reports/implementation_assumptions.md)):

1. **Broken runtime config & missing scenario files**: Fixed malformed BlueSky config files, removed leftover git merge conflict markers in performance modules, replaced removed Python 3.12 `imp` calls with `importlib.util`, and mapped missing reset scenario paths cleanly to Case 1/2/3 routes.
2. **Missing PyTorch checkpoints**: Upstream only bundled legacy Keras files; all reproduced SARL weights (`SARL-5k`, `SARL-Press`) are trained from scratch in PyTorch with full paper-aligned CTDE architecture.
3. **Architecture & inference alignment (`scripts/paper_alignment.py`, `scripts/paper_ctde.py`)**: Implemented paper-aligned CTDE Critic over joint agent states, empty-neighbor attention masking, and deterministic inference routing matching SC-MoE expert indices to execution axes.
4. **Figure 4 route calibration & sealed holdout seeds (`scripts/prepare_figure4_routes.py`)**: Calibrated Case 2/3 route headings against paper Figure 4 and evaluated on 5 independent held-out flow seeds (`12001–12005`).

## 2. Reproduction & Ablation Summary (Native BlueSky `0.05 s`)

| Benchmark Scenario | Paper Table 1 | Reproduced Frozen Test (`750` ac) | Hold Raw | Hold + KSS (Cost) | SARL + KSS (Cost) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Case 1 (3 Routes, 50 ac)** | 99.28% | **99.87% (0 col)** | 96.0% | 100.0% (0.31) | 100.0% (1.53) |
| **Case 2 (4 Routes, 50 ac)** | 99.06% | **100.0% (0 col)** | 98.4% | 100.0% (0.45) | 100.0% (1.05) |
| **Case 3 (6 Routes, 50 ac)** | 97.00% | **99.07% (0 col)** | 96.0% | 100.0% (0.20) | 100.0% (0.43) |

- **No-Rejoin Ablation**: Keeping KSS enabled while disabling external automatic LNAV route rejoin drops Case 1 arrival rate from **100% (250/250)** to **0% (0/250, all 250 exit ±20 km corridor)**.
- **High-Density Heterogeneous Transfer (Geo-ADMM-RL 5-Tier 2,106-ac Benchmark, `12 → 80 ac`)**: Evaluated via `baselines/sarl_evaluator.py` and `eval/paper_benchmark.py`:
  - `SARL-5k Raw`: `44.35%` (1,078 collisions)
  - `SARL-5k + KSS`: `58.88%` (630 collisions, 232 exits, cost `102.26`)
  - `SARL-Press + KSS`: `59.40%` (834 collisions, 15 exits, cost `141.59`)

## 3. Setup & Usage

Clone upstream SARL into `third_party/SARL` (excluded from git to avoid committing the 240 MB upstream BlueSky checkout):

```bash
mkdir -p baselines/sarl/third_party
git clone https://github.com/Gu-2002/SARL.git baselines/sarl/third_party/SARL
```

### Run Unit Tests (After Cloning Upstream SARL Above)

```bash
PYTHONPATH=baselines/sarl/third_party/SARL:. \
  python -B -m pytest baselines/sarl/tests -q -p no:cacheprovider
```

### Train / Evaluate Paper-Aligned CTDE SARL

```bash
# Train paper-aligned CTDE on Case 1 (GPU)
python -B baselines/sarl/scripts/run_sarl.py \
  --mode train-paper-ctde --case 1 --seed 0 --steps 2000 --episodes 8 \
  --device cuda --output outputs/sarl_case1

# Parallel multi-worker CTDE sampling (8 CPU BlueSky workers + 1 GPU learner)
python -B baselines/sarl/scripts/parallel_ctde.py \
  --case 3 --workers 8 --episodes 500 --device cuda --output outputs/sarl_case3_parallel

# Evaluate frozen checkpoint on held-out flow seeds
python -B baselines/sarl/scripts/run_sarl.py \
  --mode evaluate --inference-profile paper-ctde --case 1 --seed 12001 \
  --actor-checkpoint outputs/sarl_case1/experiment/actor.pth \
  --device cuda --output outputs/sarl_eval
```

### Directory Map

- `scripts/` — Paper-aligned `SparseActor`/PERG/SC-MoE/CTDE trainer (`paper_alignment.py`, `paper_ctde.py`, `parallel_ctde.py`, `run_sarl.py`), Figure 4 route generator (`prepare_figure4_routes.py`), checkpoint selector, curriculum runner, and evaluation summarizer.
- `variants/` — 10 self-contained `.patch` files documenting controlled research ablations (`bellman-kss-projection.patch`, `figure4-route-overrides.patch`, `density-curriculum.patch`, etc.).
- `tests/test_paper_models.py` — Unit tests verifying SARL model alignment and tensor shapes.
- `reports/` — Upstream code audit (`upstream_audit.md`), implementation assumptions (`implementation_assumptions.md`), and scenario integrity hashes (`scenario.sha256`).
