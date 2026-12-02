"""Validate safe, monotone handoffs between traffic curriculum phases."""

from hashlib import sha256
import json
from pathlib import Path

from summarize_evaluation import read_run


SUCCESS_THRESHOLD = 0.90


def file_digest(path):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assess_validation(runs, identity, actor):
    expected_route = identity["route_sha256"] if identity["case"] in (2, 3) else None
    seeds = set()
    aircraft = arrivals = 0
    for location in runs:
        location = Path(location).resolve(strict=True)
        _, metrics = read_run(location)
        cfg = json.loads((location / "config_resolved.json").read_text())
        if not (cfg["case"] == identity["case"] and cfg["sim_dt_seconds"] == 0.05
                and cfg["spawn_interval"] == identity["spawn_interval"]
                and cfg["route_file_override_sha256"] == expected_route
                and cfg["physics_neighbors"] and cfg["navigation_state"]
                and not any(cfg[key] for key in ("kss_enabled", "recover_kss_route", "policy_route_recovery"))
                and cfg["inference_router"] == "deterministic"
                and cfg["actor_checkpoint"] and Path(cfg["actor_checkpoint"]).resolve() == actor):
            raise ValueError(f"Unexpected curriculum validation protocol in {location}")
        if metrics["seed"] in seeds:
            raise ValueError(f"Duplicated curriculum validation seed {metrics['seed']}")
        seeds.add(metrics["seed"])
        aircraft += metrics["aircraft"]
        arrivals += round(metrics["aircraft"] * metrics["success_percent"] / 100)
    if not seeds:
        raise ValueError("Missing autonomous evaluation in curriculum validation")
    return {"seeds": sorted(seeds), "arrivals": arrivals, "aircraft": aircraft,
            "success_rate": arrivals / aircraft, "passed": arrivals / aircraft >= SUCCESS_THRESHOLD}


def validate_transition(before, after, checkpoint, receipt):
    changes = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    if not changes or changes - {"spawn_interval", "shield_dropout"}:
        raise ValueError(f"Incompatible curriculum transition fields: {sorted(changes)}")
    old_interval = before["spawn_interval"] or 60
    new_interval = after["spawn_interval"]
    if not (0 < new_interval <= old_interval and before["shield_dropout"] <= after["shield_dropout"]
            and before["case"] in (1, 2) and not after["without_kss"]):
        raise ValueError("A curriculum transition must increase density or KSS dropout")
    evidence = json.loads(receipt.read_text())
    actor = checkpoint.with_name("actor.pth").resolve(strict=True)
    if (file_digest(checkpoint) != evidence["checkpoint_sha256"]
            or file_digest(actor) != evidence["actor_sha256"]):
        raise ValueError("Curriculum validation belongs to a different checkpoint")
    score = assess_validation(evidence["runs"], before, actor)
    if not score["passed"]:
        raise ValueError(f"Autonomous success {score['success_rate']:.1%} is below 90%")
    return score
