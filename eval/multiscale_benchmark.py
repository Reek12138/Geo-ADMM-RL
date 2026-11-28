"""Multi-scale, multi-count, multi-scenario native BlueSky evaluation matrix runner.

Runs structured experiments across spatial scales (75 / 150 / 250 km), aircraft counts
(8 / 12 / 20 / 30), diverse traffic geometries (core 6 + 8 extended scenarios),
staggered continuous streams, and communication-degradation stress tests, with
cross-family parallelism (--parallel-pairs) and multi-PPU sharding (--shard-index / --num-shards).
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from eval.bluesky_pair import FAMILIES, build_parser as pair_parser, compare
from envs.bluesky_traffic import EXTENDED_SCENARIOS


DEFAULT_SAFETY = (
    "--admm-k", "2", "--admm-fallback", "0", "--component-projection",
    "--vertical-heading", "--directional-heading", "--dense-extra-rounds", "2",
    "--batched-layer-search", "--early-layer-search", "--exact-layer-forecast",
    "--batched-layer-margin", "6", "--joint-layer-search", "--joint-layer-reserve", "10",
    "--admm-communication-period", "12", "--admm-gap-policy", "mpc",
)


@dataclass(frozen=True)
class SuiteCell:
    name: str
    dimension: str
    families: tuple[str, ...]
    aircraft: int = 12
    airspace_half_km: float = 150.0
    max_steps: int = 400
    seeds: int = 3
    seed: int = 81001
    timed_departures: bool = False
    extra_args: tuple[str, ...] = ()


def build_matrix(preset: str = "full") -> list[SuiteCell]:
    """Return the ordered multi-scale / multi-count / multi-scenario experiment matrix."""
    seeds_small = 2 if preset == "quick" else 3
    cells = [
        # Dimension A: Spatial Scale Sweep (75 km compact terminal vs 150 km standard vs 250 km wide)
        SuiteCell(
            name="scale_75km_compact_12ac",
            dimension="spatial_scale",
            families=("crossing4", "crossing6", "head_on", "merge_funnel", "yaw_plus15", "yaw_minus15"),
            aircraft=12, airspace_half_km=75.0, max_steps=300, seeds=seeds_small, seed=81101,
        ),
        SuiteCell(
            name="scale_250km_wide_12ac",
            dimension="spatial_scale",
            families=("crossing4", "crossing6", "head_on", "merge_funnel", "yaw_plus15", "yaw_minus15"),
            aircraft=12, airspace_half_km=250.0, max_steps=560, seeds=seeds_small, seed=81201,
        ),
        # Dimension B: Aircraft Count / Density Scalability Sweep (8 -> 16 -> 20 -> 30 ac)
        SuiteCell(
            name="count_8ac_sparse",
            dimension="aircraft_count",
            families=("crossing4", "crossing6", "head_on", "merge_funnel"),
            aircraft=8, airspace_half_km=150.0, max_steps=400, seeds=seeds_small, seed=82101,
        ),
        SuiteCell(
            name="count_20ac_dense",
            dimension="aircraft_count",
            families=("crossing4", "crossing6", "crossing8", "head_on", "merge_funnel", "yaw_plus15"),
            aircraft=20, airspace_half_km=150.0, max_steps=460, seeds=seeds_small, seed=82201,
        ),
        SuiteCell(
            name="count_30ac_extrapolation",
            dimension="aircraft_count",
            families=("crossing6", "crossing8", "merge_funnel", "multi_hotspot"),
            aircraft=30, airspace_half_km=150.0, max_steps=520, seeds=seeds_small, seed=82301,
            timed_departures=True,
        ),
        # Dimension C: Diverse New Traffic Geometries (all 8 extended scenarios at standard 150 km / 12 ac)
        SuiteCell(
            name="scenarios_extended_12ac",
            dimension="diverse_scenarios",
            families=EXTENDED_SCENARIOS,
            aircraft=12, airspace_half_km=150.0, max_steps=420, seeds=seeds_small, seed=83101,
        ),
        # Dimension D: Continuous Staggered High-Throughput Stream (24 ac)
        SuiteCell(
            name="stream_staggered_24ac",
            dimension="continuous_stream",
            families=("crossing6", "merge_funnel", "corridor_overtake", "multi_hotspot", "gust_yaw_mixed"),
            aircraft=24, airspace_half_km=150.0, max_steps=520, seeds=seeds_small, seed=84101,
            timed_departures=True,
        ),
        # Dimension E: Communication Degradation & Cold-Start Stress (24s gap + 30% packet loss)
        SuiteCell(
            name="comm_loss30_period24_12ac",
            dimension="comm_robustness",
            families=("crossing4", "crossing6", "merge_funnel", "ring_cw", "ring_ccw", "bottleneck_alt2"),
            aircraft=12, airspace_half_km=150.0, max_steps=420, seeds=seeds_small, seed=85101,
            extra_args=("--admm-communication-period", "24", "--admm-packet-loss", "0.3"),
        ),
        # Dimension F: Sensing Range & Lookahead Horizon Sweep (20 km short vs 50 km long vs 65 km / 180s strategic)
        SuiteCell(
            name="sensing_20km_short_12ac",
            dimension="sensing_range",
            families=("crossing4", "crossing6", "head_on", "merge_funnel", "complex_airspace"),
            aircraft=12, airspace_half_km=150.0, max_steps=420, seeds=seeds_small, seed=86101,
            extra_args=("--detection-km", "20"),
        ),
        SuiteCell(
            name="sensing_50km_long_20ac",
            dimension="sensing_range",
            families=("crossing6", "crossing8", "merge_funnel", "multi_hotspot", "complex_airspace"),
            aircraft=20, airspace_half_km=150.0, max_steps=460, seeds=seeds_small, seed=86201,
            extra_args=("--detection-km", "50", "--horizon-seconds", "150"),
        ),
        SuiteCell(
            name="sensing_65km_h180_24ac",
            dimension="sensing_range",
            families=("crossing6", "crossing8", "merge_funnel", "multi_hotspot", "complex_airspace"),
            aircraft=24, airspace_half_km=200.0, max_steps=540, seeds=seeds_small, seed=86301,
            timed_departures=True,
            extra_args=("--detection-km", "65", "--horizon-seconds", "180"),
        ),
        # Dimension G: Heterogeneous Aircraft Models (mixed commercial & full widebody+narrowbody+regional+bizjet+turboprop)
        SuiteCell(
            name="fleet_mixed_commercial_16ac",
            dimension="heterogeneous_fleet",
            families=("crossing6", "merge_funnel", "corridor_overtake", "multi_hotspot", "complex_airspace"),
            aircraft=16, airspace_half_km=150.0, max_steps=460, seeds=seeds_small, seed=87101,
            extra_args=("--fleet-profile", "mixed_commercial"),
        ),
        SuiteCell(
            name="fleet_mixed_full_20ac",
            dimension="heterogeneous_fleet",
            families=("crossing6", "merge_funnel", "corridor_overtake", "gust_yaw_mixed", "complex_airspace"),
            aircraft=20, airspace_half_km=150.0, max_steps=520, seeds=seeds_small, seed=87201,
            timed_departures=True,
            extra_args=("--fleet-profile", "mixed_full"),
        ),
        # Dimension H: Composite Realistic Complex Airspace (heterogeneous fleet + long-range sensing + staggered 24-30 ac)
        SuiteCell(
            name="complex_airspace_mixed_24ac_50km",
            dimension="complex_airspace",
            families=("complex_airspace", "multi_hotspot", "merge_funnel", "corridor_overtake", "gust_yaw_mixed"),
            aircraft=24, airspace_half_km=150.0, max_steps=540, seeds=seeds_small, seed=88101,
            timed_departures=True,
            extra_args=("--fleet-profile", "mixed_full", "--detection-km", "50", "--horizon-seconds", "150"),
        ),
        SuiteCell(
            name="complex_airspace_dense_30ac_200km",
            dimension="complex_airspace",
            families=("complex_airspace", "crossing8", "multi_hotspot", "merge_funnel"),
            aircraft=30, airspace_half_km=200.0, max_steps=600, seeds=seeds_small, seed=88201,
            timed_departures=True,
            extra_args=("--fleet-profile", "mixed_commercial", "--detection-km", "55", "--horizon-seconds", "160"),
        ),
    ]
    if preset == "quick":
        return [c for c in cells if c.name in {
            "scale_75km_compact_12ac", "count_20ac_dense", "count_30ac_extrapolation",
            "scenarios_extended_12ac", "stream_staggered_24ac",
        }]
    if preset == "complex":
        return [c for c in cells if c.dimension in {"sensing_range", "heterogeneous_fleet", "complex_airspace"}]
    return cells


def summarize_comparison(path: Path) -> dict:
    data = json.loads(path.read_text())
    summary = {
        "airspace_half_km": data.get("airspace_half_km", 150.0),
        "timed_departures": data.get("timed_departures", False),
        "wall_seconds": data.get("execution_wall_seconds"),
        "arms": {},
    }
    arm_names = []
    for fam_arms in data.get("families", {}).values():
        for arm in fam_arms:
            if arm not in arm_names:
                arm_names.append(arm)
    for arm in arm_names:
        totals = {"aircraft": 0, "arrivals": 0, "collisions": 0, "exits": 0, "unresolved": 0}
        by_family = {}
        costs, lat_ms = [], []
        for family, fam_arms in data["families"].items():
            if arm not in fam_arms:
                continue
            group = fam_arms[arm]
            rows = group["rows"]
            fam_t = {k: sum(r[k] for r in rows) for k in totals}
            fam_t["arrival_rate"] = fam_t["arrivals"] / max(1, fam_t["aircraft"])
            fam_t["mean_action_cost"] = mean(r["action_cost_per_aircraft"] for r in rows)
            fam_t["p95_decision_ms"] = group.get("p95_decision_ms_per_batch")
            by_family[family] = fam_t
            for k in totals:
                totals[k] += fam_t[k]
            costs.append(fam_t["mean_action_cost"])
            if group.get("p95_decision_ms_per_batch") is not None:
                lat_ms.append(group["p95_decision_ms_per_batch"])
        totals["arrival_rate"] = totals["arrivals"] / max(1, totals["aircraft"])
        totals["mean_action_cost"] = mean(costs) if costs else 0.0
        totals["max_p95_decision_ms"] = max(lat_ms) if lat_ms else None
        summary["arms"][arm] = {"totals": totals, "families": by_family}
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, default=[], nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--navdata", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "ppu", "cuda"), default="ppu")
    parser.add_argument("--preset", choices=("quick", "complex", "full"), default="full")
    parser.add_argument("--parallel-pairs", type=int, default=6)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--cells", nargs="+", default=None, help="Optional subset of cell names to run")
    parser.add_argument("--no-ablation", action="store_true", help="Skip unprojected raw ablation arm")
    args = parser.parse_args(argv)

    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard index / count")

    cells = build_matrix(args.preset)
    if args.cells:
        wanted = set(args.cells)
        cells = [c for c in cells if c.name in wanted]
    selected = [cell for i, cell in enumerate(cells) if i % args.num_shards == args.shard_index]

    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    results = {}
    for cell in selected:
        cell_out = args.output / cell.name
        if (cell_out / "comparison.json").is_file():
            results[cell.name] = {"dimension": cell.dimension, **summarize_comparison(cell_out / "comparison.json")}
            continue
        pair_argv = [
            "--baseline", str(args.baseline),
            *(["--candidates", *(str(p) for p in args.candidates)] if args.candidates else []),
            "--output", str(cell_out),
            "--device", args.device,
            "--navdata", str(args.navdata),
            "--family", *cell.families,
            "--aircraft", str(cell.aircraft),
            "--airspace-half-km", str(cell.airspace_half_km),
            "--max-steps", str(cell.max_steps),
            "--seed", str(cell.seed),
            "--seeds", str(cell.seeds),
            "--parallel-pairs", str(args.parallel_pairs),
            *DEFAULT_SAFETY,
            *cell.extra_args,
        ]
        if cell.timed_departures:
            pair_argv.append("--timed-departures")
        if not args.no_ablation:
            pair_argv.extend(["--ablation", "--ablate-baseline"])
        print(f"=== RUNNING CELL {cell.name} ({cell.dimension}, {cell.aircraft} ac, {cell.airspace_half_km} km) ===", flush=True)
        compare(pair_parser().parse_args(pair_argv))
        results[cell.name] = {"dimension": cell.dimension, **summarize_comparison(cell_out / "comparison.json")}
        summary_file = args.output / f"matrix-summary-shard{args.shard_index}.json"
        summary_file.write_text(json.dumps({
            "preset": args.preset, "shard_index": args.shard_index, "num_shards": args.num_shards,
            "wall_seconds": perf_counter() - start, "cells": results,
        }, indent=2) + "\n")
    print(f"MULTISCALE_BENCHMARK_DONE shard={args.shard_index}/{args.num_shards} cells={len(results)} elapsed={perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
