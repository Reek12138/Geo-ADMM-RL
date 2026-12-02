"""Keep the best evaluated Actor under one fixed validation protocol."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from summarize_evaluation import read_run


def assess(path, arm):
    report = json.loads(path.read_text())
    environments = []
    runs = []
    for item in report["metrics"][arm]["runs"]:
        location = Path(item["run"])
        environment, run = read_run(location)
        config = json.loads((location / "config_resolved.json").read_text())
        environments.append((*environment, config["physics_neighbors"], config["navigation_state"]))
        runs.append(run)
    if len(set(environments)) != 1 or environments[0][4] != 0.05:
        raise ValueError(f"Validation must use one protocol and 0.05 s physics: {path}")
    flows = sorted(run["seed"] for run in runs)
    if len(set(flows)) != len(flows):
        raise ValueError(f"Duplicate validation flow seeds: {path}")
    checkpoints = {run["checkpoint"] for run in runs}
    if len(checkpoints) != 1 or None in checkpoints:
        raise ValueError(f"Validation must evaluate one Actor: {path}")
    actor = Path(checkpoints.pop()).resolve(strict=True)
    digest = sha256(actor.read_bytes()).hexdigest()
    if digest != report["actor_sha256"]:
        raise ValueError(f"Actor differs from its evaluated hash: {actor}")
    details = {
        "evaluation": str(path.resolve()),
        "actor": str(actor),
        "sha256": digest,
        "rounds": report["learner"]["learner_completed_episodes"],
        "success_percent": mean(run["success_percent"] for run in runs),
        "clipped_normalized_cost_per_aircraft": mean(run["clipped_normalized_l1_per_aircraft"] for run in runs),
    }
    return (environments[0], tuple(flows)), details


def write_atomic(path, payload):
    with NamedTemporaryFile(dir=path.parent, prefix="selection-", delete=False) as pending:
        pending.write(payload)
    Path(pending.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("actor_without_kss", "actor_kss"), default="actor_without_kss")
    parser.add_argument("evaluations", nargs="+", type=Path)
    args = parser.parse_args()
    candidates = [assess(path, args.arm) for path in args.evaluations]
    protocol = candidates[0][0]
    if any(settings != protocol for settings, _ in candidates):
        raise ValueError("Checkpoint selection requires the same held-out flows and protocol for every Actor")
    details = [entry for _, entry in candidates]
    best = min(details, key=lambda item: (-item["success_percent"],
                                          item["clipped_normalized_cost_per_aircraft"], item["rounds"]))
    payload = Path(best["actor"]).read_bytes()
    if sha256(payload).hexdigest() != best["sha256"]:
        raise ValueError("Selected checkpoint changed after validation")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    weights = output / f"actor-{best['sha256']}.pth"
    if not weights.is_file():
        write_atomic(weights, payload)
    elif sha256(weights.read_bytes()).hexdigest() != best["sha256"]:
        raise ValueError(f"Previously selected Actor is corrupt: {weights}")
    report = {"arm": args.arm, "validation_seeds": protocol[1], "best": best,
              "saved_actor": str(weights), "candidates": details}
    write_atomic(output / "best.json", (json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
