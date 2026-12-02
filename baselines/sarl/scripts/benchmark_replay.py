"""Measure host and device replay on identical samples from a trusted SARL checkpoint."""

import argparse
from copy import deepcopy
from itertools import islice
import json
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter

from run_sarl import UPSTREAM, configure_backend


def benchmark(checkpoint, rows, batches, updates, backend):
    _, torch, device, device_name = configure_backend(backend, 0)
    sys.path.insert(0, str(UPSTREAM))
    from device_replay import DeviceReplay
    from paper_checkpoint import NETWORKS, OPTIMIZERS
    from paper_ctde import CentralAgent, JointReplay, pack_learner_batch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    replay_rows = list(islice(state["replay"], rows))
    settings = state["identity"]
    if not settings["per_agent_critic"] or len(replay_rows) < 256:
        raise ValueError("Benchmark requires at least 256 per-agent transitions")
    navigation = bool(settings.get("route_aux_weight"))
    shield = bool(settings.get("shield_aux_weight"))
    reference = CentralAgent(20, 15, 128, 3, device)
    reference.enable_per_agent_critic()
    for name in ("route_aux_weight", "shield_aux_weight", "risk_loss_multiplier", "secondary_altitude_weight"):
        setattr(reference, name, settings.get(name, getattr(reference, name)))
    for name in (*NETWORKS, *OPTIMIZERS):
        getattr(reference, name).load_state_dict(state["state_dicts"][name])
    if settings["anneal_updates"]:
        fraction = min(1.0, state["updates"] / settings["anneal_updates"])
        reference.actor.temperature = reference.target_actor.temperature = 1.0 - 0.9 * fraction
    del state
    host = JointReplay(rows)
    host.buffer.extend(replay_rows)
    resident = DeviceReplay(rows, 32, device, navigation, shield)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    synchronize()
    start = perf_counter()
    resident.restore(replay_rows)
    synchronize()
    ingest = perf_counter() - start

    def sample_host():
        return pack_learner_batch(host.sample(256), device, True, navigation, shield)

    def sample_resident():
        return resident.sample(256)

    def compare(left, right):
        for a, b in zip((*left.current, *left.following), (*right.current, *right.following), strict=True):
            assert torch.equal(a, b)
        for name in ("action", "reward", "terminal", "navigation", "shield_reference"):
            a, b = getattr(left, name), getattr(right, name)
            assert (a is b is None) or torch.equal(a, b), name

    for seed in range(4):
        random.seed(seed)
        left = sample_host()
        random.seed(seed)
        compare(left, sample_resident())

    # Exercise sampling while a full ring has staged a chunk across its end.
    # The new rows only become visible as the learner consumes them.
    evicted = 0
    for new_rows in (replay_rows[-7:], replay_rows[-39:-7]):
        resident.stage(new_rows)
        random.seed(91)
        left = sample_host()
        random.seed(91)
        compare(left, sample_resident())
        for row in new_rows:
            evicted += int(host.size() == rows)
            host.buffer.append(row)
            resident.commit(row)
        random.seed(92)
        left = sample_host()
        random.seed(92)
        compare(left, sample_resident())

    times = {"host": [], "device": []}
    for index in range(batches):
        samplers = (("host", sample_host), ("device", sample_resident))
        for name, sample in samplers if index % 2 == 0 else reversed(samplers):
            random.seed(index)
            synchronize()
            start = perf_counter()
            sample()
            synchronize()
            if index >= 8:
                times[name].append(perf_counter() - start)
    control = deepcopy(reference)
    # Optimizers must bind to the copied model parameters, not a separately
    # deep-copied module graph.
    learners = {"host": reference, "device": control}
    for name in OPTIMIZERS:
        original = getattr(reference, name)
        network = getattr(control, name.removesuffix("_optimizer"))
        copied = type(original)(network.parameters(), **original.defaults)
        copied.load_state_dict(deepcopy(original.state_dict()))
        setattr(control, name, copied)
    gradient_times = {"host": [], "device": []}
    for index in range(updates):
        diagnostics = {}
        samplers = (("host", sample_host), ("device", sample_resident))
        for name, sample in samplers if index % 2 == 0 else reversed(samplers):
            random.seed(index)
            torch.manual_seed(index)
            synchronize()
            start = perf_counter()
            diagnostics[name] = learners[name].update_batch(sample())
            synchronize()
            if index >= 4:
                gradient_times[name].append(perf_counter() - start)
        torch.testing.assert_close(diagnostics["host"], diagnostics["device"], rtol=1e-5, atol=1e-6)
    for name in NETWORKS:
        original = getattr(reference, name).state_dict()
        copied = getattr(control, name).state_dict()
        torch.testing.assert_close(original, copied, rtol=1e-5, atol=1e-6)
    storage = resident.storage
    tensors = (*storage.current, *storage.following, storage.action, storage.reward,
               storage.terminal, storage.navigation, storage.shield_reference)
    return {
        "checkpoint": str(checkpoint),
        "device": device_name,
        "identical_sampled_tensors": True,
        "rows": len(replay_rows),
        "evicted_rows_checked": evicted,
        "resident_tensor_bytes": sum(t.numel() * t.element_size() for t in tensors if t is not None),
        "batch_size": 256,
        "timed_batches_per_backend": batches - 8,
        "host_sample_seconds": median(times["host"]),
        "device_sample_seconds": median(times["device"]),
        "device_ingest_seconds": ingest,
        "matched_updates": updates,
        "host_sample_and_update_seconds": median(gradient_times["host"]),
        "device_sample_and_update_seconds": median(gradient_times["device"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--batches", type=int, default=72)
    parser.add_argument("--updates", type=int, default=16)
    args = parser.parse_args()
    if args.rows < 256 or args.batches <= 8 or args.updates <= 4:
        parser.error("At least 256 rows, 9 batches and 5 updates required")
    print(json.dumps(benchmark(args.checkpoint, args.rows, args.batches, args.updates, args.device), indent=2))


if __name__ == "__main__":
    main()
