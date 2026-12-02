"""Initialize the CTDE Actor from navigation targets on training replay states."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from run_sarl import UPSTREAM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=600)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(UPSTREAM))
    from paper_alignment import SparseActor
    from paper_ctde import goal_heading_error

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    # This file is the trusted trainer output. Unpickling also imports the
    # JointReplay observation records in paper_ctde.py.
    state = torch.load(args.training_state, map_location="cpu", weights_only=False)
    observation = [row[0] for row in state["replay"]]
    ego = torch.from_numpy(np.concatenate([item.ego for item in observation]))
    neighbors = torch.from_numpy(np.concatenate([item.neighbors for item in observation]))
    mask = torch.from_numpy(np.concatenate([item.mask for item in observation]))
    heading_error = torch.from_numpy(goal_heading_error(ego.numpy()))
    turn = heading_error.abs() > 2.0
    hold_indices = torch.where(~turn)[0]
    turn_indices = torch.where(turn)[0]
    if not len(hold_indices) or not len(turn_indices):
        raise RuntimeError("Training replay must contain both aligned and off-heading aircraft")
    labels = torch.where(turn, 3, 0)
    heading_target = (heading_error / 5.0).clamp(-1.0, 1.0)

    actor = SparseActor(20, 15, 128)
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    total_loss = 0.0
    for step in range(args.updates):
        chosen = torch.cat(
            (
                hold_indices[torch.randint(len(hold_indices), (128,))],
                turn_indices[torch.randint(len(turn_indices), (128,))],
            )
        )
        context, _ = actor.gat(ego[chosen], neighbors[chosen], mask[chosen])
        shared = actor.shared(torch.cat((ego[chosen], context), dim=-1))
        routing_loss = F.cross_entropy(actor.router(shared), labels[chosen], label_smoothing=0.02)
        heading = actor.heading(shared[128:]).squeeze(-1).tanh()
        heading_loss = F.smooth_l1_loss(heading, heading_target[chosen[128:]])
        loss = routing_loss + 2.0 * heading_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach())
        if (step + 1) % 100 == 0:
            print(f"Navigation update {step + 1}: loss={float(loss.detach()):.6f}", flush=True)
    if not np.isfinite(total_loss):
        raise RuntimeError("Non-finite navigation training loss")

    torch.save(actor.state_dict(), args.output / "navigation_actor.pth")
    report = {
        "training_state": str(args.training_state.resolve()),
        "training_identity": state["identity"],
        "seed": args.seed,
        "updates": args.updates,
        "hold_examples": len(hold_indices),
        "heading_examples": len(turn_indices),
        "mean_training_loss": total_loss / args.updates,
        "teacher": "goal bearing relative to aircraft heading; Hold within 2 degrees; turn clipped at 5 degrees",
    }
    (args.output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
