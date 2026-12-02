"""Store per-agent replay tensors on the learner device."""

from itertools import islice
import random

import numpy as np
import torch

from paper_ctde import JointReplay, LearnerBatch, pack_learner_batch


class DeviceReplay(JointReplay):
    def __init__(self, capacity, chunk_size, device, navigation, shield_reference):
        super().__init__(capacity)
        self.chunk_size = chunk_size
        self.device = device
        self.navigation = navigation
        self.shield_reference = shield_reference
        # Staging ahead of the next update cannot overwrite a visible sample.
        self.storage_size = capacity + chunk_size
        self.committed = 0
        self.staged = 0
        self.storage = None
        self.shapes = np.empty((2, self.storage_size, 2), dtype=np.int32)

    def _allocate(self, intruders):
        aircraft = intruders + 1

        def tensor(shape, dtype=torch.float32):
            return torch.empty((self.storage_size, aircraft, *shape), dtype=dtype, device=self.device)

        def state():
            return (tensor((20,)), tensor((intruders, 15)),
                    tensor((intruders,), torch.bool), tensor((), torch.bool))

        self.storage = LearnerBatch(
            state(), state(), tensor((3,)), tensor(()), tensor((), torch.int64),
            tensor((2,)) if self.navigation else None,
            tensor((2,)) if self.shield_reference else None,
        )

    def restore(self, transitions):
        rows = iter(transitions)
        while batch := list(islice(rows, self.chunk_size)):
            self.stage(batch)
            for transition in batch:
                self.commit(transition)

    def stage(self, transitions):
        count = len(transitions)
        if not count:
            return
        if self.staged or count > self.chunk_size:
            raise ValueError("Uncommitted replay rows or oversized rollout chunk")
        if self.storage is None:
            self._allocate(transitions[0][0].neighbors.shape[1])
        packed = pack_learner_batch(transitions, "cpu", True, self.navigation, self.shield_reference)
        first = self.committed % self.storage_size
        contiguous = min(count, self.storage_size - first)
        self._store(packed, slice(0, contiguous), slice(first, first + contiguous))
        if contiguous < count:
            self._store(packed, slice(contiguous, count), slice(0, count - contiguous))
        self.staged = count

    def _store(self, batch, source, destination):
        def copy(target, value, padding=0):
            value = value[source]
            target = target[destination]
            if target.shape != value.shape:
                target.fill_(padding)
                target = target[tuple(slice(0, width) for width in value.shape)]
            target.copy_(value)

        for index, (target, value) in enumerate(((self.storage.current, batch.current),
                                                  (self.storage.following, batch.following))):
            for tensor, column in zip(target, value, strict=True):
                copy(tensor, column)
            mask = value[2][source].numpy().any(axis=1)
            widths = np.where(mask, np.arange(1, mask.shape[-1] + 1), 1).max(axis=1)
            self.shapes[index, destination, 0] = value[3][source].numpy().sum(axis=1)
            self.shapes[index, destination, 1] = widths
        copy(self.storage.action, batch.action)
        copy(self.storage.reward, batch.reward)
        copy(self.storage.terminal, batch.terminal, padding=-1)
        for target, labels in ((self.storage.navigation, batch.navigation),
                               (self.storage.shield_reference, batch.shield_reference)):
            if target is not None:
                # Unused aircraft slots carry mode -1 and zero target magnitude.
                target[destination].zero_()
                target[destination, :, 0].fill_(-1)
                selected = labels[source]
                target[destination, :selected.shape[1]].copy_(selected)

    def commit(self, transition):
        if not self.staged:
            raise RuntimeError("No staged replay row to commit")
        self.committed += 1
        self.staged -= 1
        # Preserve the existing portable checkpoint format.
        self.buffer.append(transition)

    def sample(self, batch_size):
        positions = np.asarray(random.sample(range(self.size()), batch_size), dtype=np.int64)
        positions = (positions + self.committed - self.size()) % self.storage_size
        limits = self.shapes[:, positions].max(axis=1)
        slots, peers = np.maximum(limits[0], 1)
        next_slots, next_peers = np.maximum(limits[1], 1)
        indices = torch.as_tensor(positions, device=self.device)

        def select(tensor):
            return tensor[:, :slots].index_select(0, indices) if tensor is not None else None

        def state(columns, aircraft, neighbors):
            ego, edges, mask, alive = columns
            return (ego[:, :aircraft].index_select(0, indices),
                    edges[:, :aircraft, :neighbors].index_select(0, indices),
                    mask[:, :aircraft, :neighbors].index_select(0, indices),
                    alive[:, :aircraft].index_select(0, indices))

        return LearnerBatch(
            state(self.storage.current, slots, peers), state(self.storage.following, next_slots, next_peers),
            select(self.storage.action), select(self.storage.reward), select(self.storage.terminal),
            select(self.storage.navigation), select(self.storage.shield_reference),
        )
