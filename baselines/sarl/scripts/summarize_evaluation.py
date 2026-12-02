"""Summarize fixed-seed CTDE evaluations without conflating cost definitions."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np


def read_run(path, cost_weights=None):
    config = json.loads((path / "config_resolved.json").read_text())
    if config["mode"] != "evaluate" or config["agent"] != "paper-ctde":
        raise ValueError(f"Expected a full-episode CTDE evaluation: {path}")
    rows = [json.loads(line) for line in (path / "episode_metrics.jsonl").read_text().splitlines()]
    if len(rows) != config["episodes"]:
        raise ValueError(f"Incomplete evaluation: {path}")
    for row in rows:
        terminal_counts = sum(row[key] for key in ("arrivals", "collisions", "boundary", "timeouts"))
        if terminal_counts != row["aircraft"]:
            raise ValueError(f"Outcome counts do not account for every aircraft: {path}")
    aircraft = sum(row["aircraft"] for row in rows)
    pairs = sum(row["separation_samples"] for row in rows)
    if not aircraft or not pairs:
        raise ValueError(f"No aircraft or pairwise observations: {path}")

    result = {
        "seed": config["seed"],
        "aircraft": aircraft,
        "episodes": len(rows),
        "success_percent": 100 * sum(row["arrivals"] for row in rows) / aircraft,
        "collision_percent": 100 * sum(row["collisions"] for row in rows) / aircraft,
        "boundary_percent": 100 * sum(row["boundary"] for row in rows) / aircraft,
        "timeout_percent": 100 * sum(row["timeouts"] for row in rows) / aircraft,
        "mean_global_min_horizontal_km": sum(row["minimum_horizontal_km_sum"] for row in rows) / pairs,
        "mean_global_min_3d_km": sum(row["minimum_3d_km_sum"] for row in rows) / pairs,
        "shield_per_aircraft": sum(row["shield_count"] for row in rows) / aircraft,
        "checkpoint": config["actor_checkpoint"],
        "run": str(path.resolve()),
    }
    author_stats = np.load(path / "output/result/SARL/result.npy", allow_pickle=False)
    successful_flights = int(author_stats["cost_sample_count"].sum())
    result["source_raw_l2_cost_per_arrival"] = (
        float(author_stats["total_cost"].sum()) / successful_flights
        if successful_flights else None
    )
    result["source_mean_min_separation_km"] = float(author_stats["total_min_sep"].sum()) / aircraft
    for action in ("raw", "executed"):
        key = f"{action}_normalized_cost_by_axis"
        result[f"{action}_normalized_l1_per_aircraft"] = sum(sum(row[key]) for row in rows) / aircraft
    clip_key = "clipped_command_normalized_cost_by_axis"
    if all(clip_key in row for row in rows):
        clipped = np.sum([row[clip_key] for row in rows], axis=0) / aircraft
        result["clipped_normalized_cost_by_axis"] = clipped.tolist()
        result["clipped_normalized_l1_per_aircraft"] = float(clipped.sum())
        if cost_weights is not None:
            result["weighted_clipped_normalized_cost_per_aircraft"] = float(clipped @ cost_weights)
    elif cost_weights is not None:
        raise ValueError(f"Missing clipped action magnitudes for weighted proxy: {path}")
    context_key = "clipped_command_cost_by_context"
    if all(context_key in row for row in rows):
        result[context_key] = {}
        for name in rows[0][context_key]:
            contexts = [row[context_key][name] for row in rows]
            result[context_key][name] = {
                "decisions": sum(entry["decisions"] for entry in contexts),
                "axis_cost_per_aircraft": (np.sum([entry["axis_costs"] for entry in contexts], axis=0)
                                           / aircraft).tolist(),
                "heading_cost_at_most_one_degree_per_aircraft": sum(
                    entry["heading_cost_at_most_one_degree"] for entry in contexts) / aircraft,
            }
    group = (config["case"], config["policy"], config["kss_enabled"],
             config.get("recover_kss_route", False), config["sim_dt_seconds"],
             config.get("policy_route_recovery", False), config.get("spawn_interval", 0),
             config.get("route_file_override_sha256") or "", config.get("inference_router") or "unspecified",
             config.get("spawn_heading_offset_degrees", 0.0), config.get("heading_deadzone_deg", 0.0))
    return group, result


def summarize_seeds(runs):
    measurements = {}
    for name in runs[0]:
        if not name.endswith(("_percent", "_km", "_per_aircraft", "_per_arrival")):
            continue
        values = [run[name] for run in runs if run.get(name) is not None]
        measurements[name] = {
            "mean": mean(values) if values else None,
            "sample_std": stdev(values) if len(values) > 1 else None,
            "measured_seeds": len(values),
        }
    return measurements


def independent_training_seed(training, case, no_kss):
    current = training
    visited = set()
    seed = None
    while current is not None:
        if current in visited:
            raise ValueError(f"Cyclic training checkpoint lineage: {training}")
        visited.add(current)
        env = json.loads((current / "learner_config.json").read_text())["environment"]
        if seed is None:
            seed = env["seed"]
        if not (env["case"] == case and env["seed"] == seed and env["physics_neighbors"]
                and env["navigation_state"] and env["per_agent_critic"] and not env["init_actor"]
                and not env["upstream_routes"] and not env["route_file"]):
            raise ValueError(f"Unmatched or warm-started training lineage: {current}")
        if no_kss and not env["without_kss"]:
            raise ValueError(f"No-KSS ablation requires shield-free training throughout: {current}")
        predecessor = env["resume_from"]
        current = Path(predecessor).resolve(strict=True).parent if predecessor else None
    return seed


def table1_comparison(manifest, weights):
    from prepare_figure4_routes import corrected_route_bytes
    from run_sarl import public_route

    protocol = json.loads(manifest.read_text())
    flows = protocol["flow_seeds"]
    if len(flows) < 2 or len(set(flows)) != len(flows):
        raise ValueError("The table requires a fixed list of distinct test flows")
    recovery = protocol["recover_kss_route"]
    if type(recovery) is not bool:
        raise ValueError("recover_kss_route must be a boolean")
    table = []
    for case in (1, 2, 3):
        section = protocol["cases"][str(case)]
        route = public_route(case)
        route_hash = sha256(corrected_route_bytes(route, case)).hexdigest() if case != 1 else None

        def evaluate(paths, actor, use_kss):
            results = []
            for path in paths:
                group, result = read_run(manifest.parent / path, weights)
                expected = (case, "actor" if actor else "hold-control", use_kss, recovery and use_kss,
                            0.05, False, 0, route_hash or "", "deterministic", 0.0)
                config = json.loads((Path(result["run"]) / "config_resolved.json").read_text())
                checkpoint = Path(result["checkpoint"]).resolve() if result["checkpoint"] else None
                if (group[:-1] != expected or checkpoint != actor
                        or not config["physics_neighbors"] or not config["navigation_state"]):
                    raise ValueError(f"Evaluation disagrees with the common protocol: {path}")
                results.append(result)
            if sorted(row["seed"] for row in results) != sorted(flows):
                raise ValueError(f"Case {case} has incomplete or duplicate paired traffic flows")
            return results

        hold = evaluate(section["hold_kss"], None, True)
        table.append({"case": case, "policy": "hold_kss", "variation_across": "traffic_seeds",
                      "scores": summarize_seeds(hold)})
        prior_hashes = set()
        for policy in ("sarl", "no_kss"):
            entries = section[policy]
            if len(entries) != 5:
                raise ValueError(f"Case {case} {policy} requires five independent training seeds")
            seeds = set()
            checkpoint_hashes = set()
            learned = []
            deadzones = set()
            for entry in entries:
                training = (manifest.parent / entry["training"]).resolve(strict=True)
                seed = independent_training_seed(training, case, policy == "no_kss")
                actor = training / "actor.pth"
                checksum = sha256(actor.read_bytes()).hexdigest()
                if seed in seeds or checksum in checkpoint_hashes or checksum in prior_hashes:
                    raise ValueError(f"Duplicate training seed or Actor in Case {case} {policy}")
                seeds.add(seed)
                checkpoint_hashes.add(checksum)
                evaluated = evaluate(entry["evaluations"], actor, policy == "sarl")
                for run in evaluated:
                    cfg = json.loads((Path(run["run"]) / "config_resolved.json").read_text())
                    deadzones.add(cfg.get("heading_deadzone_deg", 0.0))
                learned.append({name: metric["mean"] for name, metric in summarize_seeds(evaluated).items()})
            if len(deadzones) != 1:
                raise ValueError(f"Case {case} {policy} mixes heading deadzone settings")
            prior_hashes.update(checkpoint_hashes)
            table.append({"case": case, "policy": policy, "training_seeds": sorted(seeds),
                          "variation_across": "training_seed_means", "heading_deadzone_deg": deadzones.pop(),
                          "scores": summarize_seeds(learned)})
    return {"flow_seeds": flows, "sim_dt_seconds": 0.05, "recover_kss_route": recovery,
            "paper_operational_cost": None, "normalized_cost_weights": weights, "table": table}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--table1-manifest", type=Path,
                        help="Aggregate cases and training seeds under one paired test protocol")
    parser.add_argument("--cost-weights", type=float, nargs=3, metavar=("SPEED", "ALTITUDE", "HEADING"),
                        help="Weights for the clipped normalized action proxy")
    args = parser.parse_args()
    if args.cost_weights is not None and (
        not np.isfinite(args.cost_weights).all() or min(args.cost_weights) < 0
    ):
        parser.error("Cost weights must be finite and nonnegative")
    if args.table1_manifest is not None:
        if args.runs:
            parser.error("Supply either evaluation folders or a Table 1 manifest")
        print(json.dumps(table1_comparison(args.table1_manifest, args.cost_weights), indent=2))
        return
    if not args.runs:
        parser.error("Supply evaluation folders or a Table 1 manifest")
    groups = defaultdict(dict)
    for path in args.runs:
        group, result = read_run(path, args.cost_weights)
        seed = result["seed"]
        if seed in groups[group]:
            raise ValueError(f"Duplicate seed {seed} for evaluation group {group}")
        groups[group][seed] = result

    report = []
    for (case, policy, shield, recovery, sim_dt, policy_recovery, spawn, route, router,
         spawn_heading, deadzone), seeds in sorted(groups.items()):
        runs = list(seeds.values())
        report.append(
            {"case": case, "policy": policy, "kss_enabled": shield,
             "recover_kss_route": recovery, "sim_dt_seconds": sim_dt,
             "policy_route_recovery": policy_recovery, "spawn_interval": spawn,
             "route_file_override_sha256": route or None, "inference_router": router,
             "spawn_heading_offset_degrees": spawn_heading,
             "heading_deadzone_deg": deadzone,
             "normalized_cost_weights": args.cost_weights,
             "runs": runs, "across_seeds": summarize_seeds(runs)}
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
