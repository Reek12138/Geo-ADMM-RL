#!/usr/bin/env bash
# Reproduce Geo-ADMM-RL v10.0 (Fast Efficiency-Synergistic Policy) on a single GPU.
#
# Usage:
#   INIT_CKPT=/path/to/v61a_checkpoint_0008000.pt \
#   OUT_DIR=outputs/v10_eff_run \
#   DEVICE=cuda \
#   bash scripts/train_v10.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
PLAN_B="${PLAN_B:-$REPO_ROOT/third_party/bluesky-plan-b}"
INIT_CKPT="${INIT_CKPT:?Please set INIT_CKPT to the v6.1a@8k Eco checkpoint path}"
PERF="${PERF:-$REPO_ROOT/configs/b737_legacy_cruise.json}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/outputs/v10_eff_run}"
DEVICE="${DEVICE:-cuda}"

mkdir -p "$OUT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PLAN_B:$REPO_ROOT"

echo "=== Running unit & mirror-equivariance tests ==="
"$PYTHON" -B -m pytest -q -p no:cacheprovider "$REPO_ROOT/tests"

echo "=== Starting v10.0 Efficiency-Synergistic RL Training (4,500 updates, 256 envs x 32 ac) ==="
exec "$PYTHON" -u -B -m train.bluesky_td3 \
  --plan b \
  --device "$DEVICE" \
  --output "$OUT_DIR/training" \
  --initialize "$INIT_CKPT" \
  --initialize-critic \
  --anchor "$INIT_CKPT" \
  --anchor-weight 0.08 \
  --anchor-decay-updates 3500 \
  --anchor-all-active \
  --equivariant-actor \
  --v5-architecture \
  --family real_airspace_mixture \
  --fleet-profile mixed_curriculum \
  --timed-departures \
  --airspace-half-km 150.0 \
  --envs 256 \
  --aircraft 32 \
  --sim-dt 0.25 \
  --control-dt 6.0 \
  --max-steps 400 \
  --physics64 \
  --performance-calibration "$PERF" \
  --detection-km 50.0 \
  --lookahead-horizon 150.0 \
  --multi-scale-sensing-fraction 0.25 \
  --cross-track-observation \
  --selected-altitude-observation \
  --no-geodesic-navigation \
  --no-far-conflict-observation \
  --s8-shield \
  --decisions 1200 \
  --warmup 180 \
  --updates 12 \
  --target-updates 4500 \
  --cosine-updates 4500 \
  --checkpoint-every 1500 \
  --critic-warmup-updates 400 \
  --learning-rate 1.8e-5 \
  --actor-learning-rate 3.0e-6 \
  --maneuver-lr-scale 4.0 \
  --crossing-exploration-steps 8 \
  --batch 64 \
  --inference-batch 256 \
  --replay 8192 \
  --stratified-replay \
  --terminal-replay \
  --balance-protection-terminal-replay \
  --actor-collision-replay-fraction 0.10 \
  --topology-replay \
  --crossing-replay-fraction 0.45 \
  --topology-replay-fraction 0.35 \
  --width 256 \
  --admm-k 2 \
  --admm-fallback 0 \
  --admm-communication-period 12.0 \
  --admm-gap-policy mpc \
  --directional-heading \
  --dense-extra-rounds 2 \
  --batched-layer-search \
  --joint-layer-search \
  --batched-layer-margin 6.0 \
  --early-layer-search \
  --exact-layer-forecast \
  --joint-layer-reserve 10.0 \
  --executed-action-critic \
  --projected-target-action \
  --projected-actor-ste \
  --mirror-replay \
  --unprotected-rollout-fraction 0.30 \
  --distill-unprotected-projection \
  --distill-gap-mpc \
  --per-aircraft-distill-feasible \
  --equivariant-distill-teacher \
  --zero-proposal-distill-teacher \
  --distill-heading-escape \
  --projection-hold-fraction 0.24 \
  --intervention-penalty 0.10 \
  --critic-huber-beta 45.0 \
  --critic-short-scale-weight 0.5 \
  --actor-q-weight 0.16 \
  --window-terminal-events \
  --shaped-reward \
  --efficiency-reward-weight 0.60 \
  --cruise-efficiency-weight 0.35 \
  --cruise-target-speed 0.925 \
  --lookahead-weight 0.35 \
  --raw-risk-weight 1.40 \
  --expected-mode-risk \
  --actor-dense-risk \
  --actor-overlap-risk \
  --actor-risk-vertical-margin 5.0 \
  --actor-risk-horizontal-margin 500.0 \
  --actor-risk-topk 8 \
  --upstream-congestion-weight 0.08 \
  --upstream-hub-threshold 2.2 \
  --upstream-speed-alt-only \
  --collision-critic-weight 2.2 \
  --collision-critic-warmup 400 \
  --collision-label-horizon 16 \
  --collision-critic-target observed \
  --raw-collision-critic \
  --return-window 24 \
  --multi-step-return \
  --navigation-weight 1.5 \
  --safe-navigation-weight 0.34 \
  --safe-navigation-min-cross-track 0.38 \
  --lnav-heading-penalty 0.8 \
  --lnav-heading-max-overlap-degree 2 \
  --saturated-projection-scale 0.08 \
  --saturated-mode-floor-weight 0.04 \
  --cross-track-weight 0.65 \
  --corridor-barrier-weight 0.35 \
  --safe-hold-weight 0.24 \
  --projection-weight 0.85 \
  --projection-weight-final 0.42 \
  --projection-decay-updates 3500 \
  --coordination-weight 0.02 \
  --coordination-dual-reg 0.08 \
  --seed 110001 \
  --log-every 50
