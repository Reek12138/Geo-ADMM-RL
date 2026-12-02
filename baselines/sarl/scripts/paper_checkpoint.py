"""Episode-boundary checkpoints for the CTDE trainer."""

import os
from pathlib import Path
import random

import numpy as np
import torch


NETWORKS = ("actor", "critic", "target_actor", "target_critic")
OPTIMIZERS = ("actor_optimizer", "critic_optimizer")
IDENTITY = ("case", "seed", "device", "steps", "sim_dt_seconds", "kss_enabled",
            "recover_kss_route", "shield_dropout", "upstream_commit", "update_every_controls", "anneal_updates",
            "per_agent_critic", "expert_rewards", "action_smooth_override",
            "policy_route_recovery", "route_file_override_sha256", "spawn_interval", "physics_neighbors",
            "navigation_state", "route_aux_weight", "risk_loss_multiplier", "shield_aux_weight", "route_reference",
            "secondary_altitude_weight", "clear_hold_bonus", "heading_deadzone_deg", "lr_decay_updates")


def save_atomic(state, path):
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(state, temporary)
    os.replace(temporary, path)


def save_training_state(controller, provenance):
    agent = controller.agent
    state = {
        "version": 1,
        "identity": {name: provenance[name] for name in IDENTITY},
        "next_episode": controller.episode_count,
        "control_ticks": controller.control_ticks,
        "optimizer_updates": agent.optimizer_updates,
        "route_timers": controller.route_timers,
        "stats": controller.global_stats,
        "models": {name: getattr(agent, name).state_dict() for name in NETWORKS},
        "optimizers": {name: getattr(agent, name).state_dict() for name in OPTIMIZERS},
        "replay": controller.replay_buffer.buffer,
        "rng": {
            "python": random.getstate(),
            "traffic": controller.traffic_rng.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "accelerator": (
                torch.cuda.get_rng_state(agent.device) if agent.device.type == "cuda" else None
            ),
        },
    }
    output = Path(controller.cfg.output_path)
    save_atomic(state, output / "training_state.pt")
    for name in ("actor", "critic"):
        save_atomic(state["models"][name], Path(f"{controller.cfg.model_save_path}_{name}.pth"))
    archive = output / "actor_checkpoints"
    archive.mkdir(exist_ok=True)
    episode = controller.episode_count - 1
    save_atomic(state["models"]["actor"], archive / f"episode-{episode:06}.pth")


def restore_training_state(controller, provenance, path):
    # Full trainer state contains NumPy arrays and replay records. Only resume
    # trusted files produced by this trainer, never an upstream policy weight.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["version"] != 1:
        raise ValueError("Unsupported SARL training state version")
    state["identity"].setdefault("sim_dt_seconds", 0.05)
    state["identity"].setdefault("recover_kss_route", False)
    state["identity"].setdefault("shield_dropout", 0.0)
    for name, default in (("update_every_controls", 0), ("anneal_updates", 0),
                          ("per_agent_critic", False), ("expert_rewards", False),
                          ("action_smooth_override", None), ("policy_route_recovery", False),
                          ("route_file_override_sha256", None), ("spawn_interval", 0),
                          ("physics_neighbors", False), ("navigation_state", False),
                          ("route_aux_weight", 0.0), ("risk_loss_multiplier", 1.0),
                          ("shield_aux_weight", 0.0), ("route_reference", "intercept"), ("secondary_altitude_weight", 0.0),
                          ("clear_hold_bonus", 0.0), ("heading_deadzone_deg", 0.0), ("lr_decay_updates", 0)):
        state["identity"].setdefault(name, default)
    for name in IDENTITY:
        if state["identity"][name] != provenance[name]:
            raise ValueError(f"Incompatible checkpoint field: {name}")
    if state["next_episode"] > provenance["episodes"]:
        raise ValueError("Requested final episode precedes the checkpoint")

    agent = controller.agent
    for name in NETWORKS:
        getattr(agent, name).load_state_dict(state["models"][name])
    for name in OPTIMIZERS:
        getattr(agent, name).load_state_dict(state["optimizers"][name])
    controller.episode_count = state["next_episode"]
    controller.control_ticks = state.get("control_ticks", 0)
    agent.optimizer_updates = state.get("optimizer_updates", 0)
    controller.route_timers = state["route_timers"]
    controller.global_stats = state["stats"]
    controller.replay_buffer.buffer = state["replay"]
    random.setstate(state["rng"]["python"])
    controller.traffic_rng.setstate(state["rng"]["traffic"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    if agent.device.type == "cuda":
        torch.cuda.set_rng_state(state["rng"]["accelerator"], agent.device)
