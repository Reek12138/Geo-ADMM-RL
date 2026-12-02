"""Train Case 1 or Case 2 through success-gated traffic and KSS phases."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

from curriculum_gate import SUCCESS_THRESHOLD, assess_validation, file_digest
from prepare_figure4_routes import corrected_route_bytes
from run_sarl import public_route


SCRIPTS = Path(__file__).resolve().parent
PHASES = ((0, 0.25), (45, 0.5), (28, 0.75), (16, 1.0))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def call(script, flags, log_path):
    with log_path.open("x") as log:
        subprocess.run([sys.executable, "-B", str(SCRIPTS / script), *map(str, flags)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def train_segment(args, directory, spawn_interval, dropout, initial, gate, target):
    complete = directory / "training.json"
    if complete.is_file():
        train = json.loads(complete.read_text())
        run = Path(train["run"])
    else:
        attempt = Path(mkdtemp(prefix="training-", dir=directory))
        run = attempt / "experiment"
        flags = [
            "--mode", "train-paper-ctde", "--case", args.case, "--seed", args.seed,
            "--device", args.device, "--output", run, "--workers", args.workers,
            "--replay-backend", "device", "--replay-capacity", args.replay_capacity,
            "--steps", 2000, "--episodes", max(4, args.updates_per_segment),
            "--max-updates", target, "--update-every-controls", 8, "--sim-dt", 0.1,
            "--spawn-interval", spawn_interval, "--shield-dropout", dropout,
            "--per-agent-critic", "--physics-neighbors", "--navigation-state",
            "--expert-rewards", "--action-smooth", -4, "--route-aux-weight", 10,
            "--shield-aux-weight", 10, "--anneal-updates", 20000,
            "--publish-every", 64, "--metrics-flush-every", 64,
            "--state-every-updates", 4096, "--snapshot-every-updates", 8192,
        ]
        if initial is not None:
            flags += ["--resume-from", initial]
            if gate is not None:
                flags += ["--curriculum-gate", gate]
        elif args.init_actor:
            flags += ["--init-actor", args.init_actor]
        call("parallel_ctde.py", flags, attempt / "learner.log")
    summary = json.loads((run / "learner_summary.json").read_text())
    config = json.loads((run / "learner_config.json").read_text())
    env = config["environment"]
    if not (summary["learner_updates"] == target and env["case"] == args.case
            and env["spawn_interval"] == spawn_interval and env["shield_dropout"] == dropout
            and env["resume_from"] == (str(initial) if initial else None)):
        raise ValueError(f"Curriculum segment disagrees with its planned inputs: {run}")
    if gate is not None and (config["initial_replay_rows"] or not config["curriculum_advance"]["passed"]):
        raise ValueError(f"Curriculum segment reused stale replay or bypassed validation: {run}")
    if not complete.is_file():
        write_json(complete, {"run": str(run), "learner": summary})
    return run


def validate_seed(directory, case, spawn_interval, seed, actor):
    work = directory / f"validation-{seed}"
    work.mkdir(exist_ok=True)
    complete = work / "complete.json"
    if complete.is_file():
        return Path(json.loads(complete.read_text())["run"])
    attempt = Path(mkdtemp(prefix="attempt-", dir=work))
    run = attempt / "experiment"
    flags = [
        "--mode", "evaluate", "--inference-profile", "paper-ctde", "--device", "cpu",
        "--case", case, "--seed", seed, "--spawn-interval", spawn_interval,
        "--actor-checkpoint", actor, "--output", run, "--sim-dt", 0.05,
        "--without-kss", "--physics-neighbors", "--navigation-state",
    ]
    call("run_sarl.py", flags, attempt / "validation.log")
    write_json(complete, {"run": str(run)})
    return run


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.init_actor:
        args.init_actor = args.init_actor.resolve(strict=True)
    route = public_route(args.case)
    route_bytes = route.read_bytes() if args.case == 1 else corrected_route_bytes(route, args.case)
    phases = PHASES[:args.phases]
    plan = {
        "case": args.case, "seed": args.seed, "device": args.device, "workers": args.workers,
        "updates_per_segment": args.updates_per_segment, "validation_flows": args.validation_flows,
        "replay_capacity": args.replay_capacity, "phases": [list(phase) for phase in phases],
        "route_sha256": sha256(route_bytes).hexdigest(), "success_threshold": SUCCESS_THRESHOLD,
        "initialized_actor": file_digest(args.init_actor) if args.init_actor else None,
    }
    manifest = output / "protocol.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != plan:
        raise ValueError(f"Cannot change curriculum inputs at {output}")
    if not manifest.is_file():
        write_json(manifest, plan)
    initial = gate = None
    target = 0
    for phase, (spawn_interval, dropout) in enumerate(phases, start=1):
        first_seed = 13300 + 100 * args.case + 10 * phase
        seeds = range(first_seed, first_seed + args.validation_flows)
        for segment in range(1, args.segments_per_phase + 1):
            directory = output / f"phase-{phase}" / f"segment-{segment}"
            directory.mkdir(parents=True, exist_ok=True)
            target += args.updates_per_segment
            train = train_segment(args, directory, spawn_interval, dropout, initial, gate, target)
            actor = (train / "actor.pth").resolve(strict=True)
            initial = train / "learner_state.pt"
            with ThreadPoolExecutor(max_workers=args.eval_workers) as pool:
                pending = [pool.submit(validate_seed, directory, args.case, spawn_interval, seed, actor)
                           for seed in seeds]
                runs = [future.result() for future in pending]
            success = assess_validation(runs, {**plan, "spawn_interval": spawn_interval}, actor)
            gate_file = directory / "gate.json"
            write_json(gate_file, {
                **success, "checkpoint_sha256": file_digest(initial), "actor_sha256": file_digest(actor),
                "runs": list(map(str, runs)), "spawn_interval": spawn_interval, "shield_dropout": dropout,
            })
            decision = {"phase": phase, "segment": segment, **success, "receipt": str(gate_file)}
            write_json(output / "status.json", decision)
            print(json.dumps(decision), flush=True)
            gate = gate_file if success["passed"] else None
            if gate is not None:
                break
        if gate is None:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=(1, 2), type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=500)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--eval-workers", type=int, default=3)
    parser.add_argument("--phases", type=int, choices=range(1, len(PHASES) + 1), default=len(PHASES))
    parser.add_argument("--segments-per-phase", type=int, default=3)
    parser.add_argument("--updates-per-segment", type=int, default=20000)
    parser.add_argument("--validation-flows", type=int, choices=range(2, 6), default=5)
    parser.add_argument("--replay-capacity", type=int, default=50000)
    parser.add_argument("--init-actor", type=Path)
    args = parser.parse_args()
    if min(args.eval_workers, args.segments_per_phase, args.updates_per_segment) < 1 or args.workers < 0:
        parser.error("Specify positive budgets and nonnegative workers")
    run(args)


if __name__ == "__main__":
    main()
