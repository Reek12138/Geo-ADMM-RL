"""Shared graph-policy learner for the BlueSky CPU and PPU rollout backends."""

from collections import deque
from dataclasses import dataclass, replace
from copy import deepcopy
from math import cos, pi, radians

import torch
from torch.nn import functional as F

from envs.bluesky_graph import CROSS_TRACK_NODE_FEATURE, ObservationProfile
from envs.bluesky_safety import (
    PhysicalState, _directional_heading, coordination_loss, expected_mode_risk, lookahead_risk,
    upstream_decongestion_risk,
)
from models.graphformer import Actor, TwinCritic, mirror_observations


REPLAY_EVENTS = ("ordinary", "arrival", "collision")


@dataclass
class Rollout:
    graph: tuple
    action: torch.Tensor
    reward: torch.Tensor
    next_graph: tuple
    terminal: torch.Tensor
    teacher: torch.Tensor
    teacher_mask: torch.Tensor
    physical: tuple
    category: torch.Tensor
    events: torch.Tensor | None = None
    collision_aircraft: torch.Tensor | None = None
    observed_collision: torch.Tensor | None = None
    route_count: torch.Tensor | None = None
    collision_return: torch.Tensor | None = None
    unprotected: torch.Tensor | None = None
    next_physical: tuple | None = None
    gap_phase: torch.Tensor | None = None

    def tensors(self):
        events = self.events if self.events is not None else torch.zeros_like(self.category)
        labels = tuple(label for label in (self.unprotected, self.gap_phase, self.collision_aircraft,
                                           self.observed_collision, self.collision_return, self.route_count)
                       if label is not None)
        return (*self.graph, self.action, self.reward, *self.next_graph, self.terminal, self.teacher,
                self.teacher_mask, *self.physical, *(self.next_physical or ()), *labels, self.category, events)

    @classmethod
    def from_tensors(cls, tensors, *, collision_labels=False, observed_collision_labels=False, route_counts=False,
                     collision_returns=False, protection_labels=False, successor_geometry=False, gap_labels=False):
        cursor = len(tensors) - 2
        if route_counts:
            cursor -= 1
            routes = tensors[cursor]
        else:
            routes = None
        if collision_returns:
            cursor -= 1
            collision_return = tensors[cursor]
        else:
            collision_return = None
        if observed_collision_labels:
            cursor -= 1
            observed = tensors[cursor]
        else:
            observed = None
        if collision_labels:
            cursor -= 1
            collision_aircraft = tensors[cursor]
        else:
            collision_aircraft = None
        if gap_labels:
            cursor -= 1
            gap_phase = tensors[cursor]
        else:
            gap_phase = None
        if protection_labels:
            cursor -= 1
            unprotected = tensors[cursor]
        else:
            unprotected = None
        physical = tensors[13:cursor]
        next_physical = None
        if successor_geometry:
            middle = len(physical) // 2
            physical, next_physical = physical[:middle], physical[middle:]
        return cls(tensors[:4], tensors[4], tensors[5], tensors[6:10], tensors[10], tensors[11], tensors[12],
                   physical, tensors[-2], tensors[-1], collision_aircraft, observed, routes,
                   collision_return, unprotected, next_physical, gap_phase)


def mirror_replay_batch(batch):
    """Pair each sampled airspace with its east-west reflection."""
    def signed_pair(value, columns):
        reflected = value.clone()
        reflected[..., columns] *= -1
        return torch.cat((value, reflected), dim=0)

    def pair(value):
        return None if value is None else torch.cat((value, value), dim=0)

    def graph_pair(graph):
        nodes, edges, adjacency, active = graph
        mirror_nodes, mirror_edges = mirror_observations(nodes, edges)
        return torch.cat((nodes, mirror_nodes)), torch.cat((edges, mirror_edges)), pair(adjacency), pair(active)

    def physical_pair(physical):
        position, direction, *scalars = physical
        return signed_pair(position, [0]), signed_pair(direction, [0]), *(pair(x) for x in scalars)

    return replace(
        batch, graph=graph_pair(batch.graph), next_graph=graph_pair(batch.next_graph),
        physical=physical_pair(batch.physical),
        next_physical=None if batch.next_physical is None else physical_pair(batch.next_physical),
        action=signed_pair(batch.action, [-1]), teacher=signed_pair(batch.teacher, [-1]),
        reward=pair(batch.reward), terminal=pair(batch.terminal), teacher_mask=pair(batch.teacher_mask),
        category=pair(batch.category), events=pair(batch.events), collision_aircraft=pair(batch.collision_aircraft),
        observed_collision=pair(batch.observed_collision), route_count=pair(batch.route_count),
        collision_return=pair(batch.collision_return), unprotected=pair(batch.unprotected),
        gap_phase=pair(batch.gap_phase),
    )


class CollisionHorizon:
    """Release a transition once its per-aircraft collision window is observed."""

    def __init__(self, steps):
        if steps < 1:
            raise ValueError("Collision horizon must be positive")
        self.steps = steps
        self.pending = deque()
        self.cursor = 0
        self.following = None

    @torch.no_grad()
    def append(self, rollout):
        collision = rollout.collision_aircraft
        if collision is None:
            raise ValueError("Collision horizon needs per-aircraft collision events")
        if self.following is None:
            self.following = collision.new_zeros((self.steps, *collision.shape))
            self.observed = torch.zeros_like(self.following)
        self.following[self.cursor].copy_(rollout.graph[-1])
        self.observed[self.cursor].zero_()
        self.observed.logical_or_(self.following & collision)
        # A terminal event applies to the current identity only, even if the slot is filled immediately.
        self.following.logical_and_(~rollout.terminal)
        self.pending.append(rollout)
        self.cursor = (self.cursor + 1) % self.steps
        if len(self.pending) < self.steps:
            return None
        return replace(self.pending.popleft(), observed_collision=self.observed[self.cursor].clone())


class MultiStepReturns:
    """Wait for a complete window and optionally aggregate per-aircraft returns."""

    def __init__(self, steps, discount, *, aggregate, collision_returns=False, window_events=False):
        if steps < 2:
            raise ValueError("Multi-step replay requires a window of at least two decisions")
        self.steps = steps
        self.discount = discount
        self.aggregate = aggregate
        self.collision_returns = collision_returns
        self.window_events = window_events
        self.pending = deque()

    @torch.no_grad()
    def append(self, transition):
        self.pending.append(transition)
        if len(self.pending) < self.steps:
            return None
        first = self.pending.popleft()
        if not self.aggregate:
            return first

        reward = torch.zeros_like(first.reward)
        terminal = torch.zeros_like(first.terminal)
        collision = torch.zeros_like(reward) if self.collision_returns else None
        for item in (*reversed(self.pending), first):
            keep = ~item.terminal
            reward = item.reward + self.discount * torch.where(keep, reward, 0.0)
            terminal = terminal | item.terminal
            if collision is not None:
                collision = torch.where(item.collision_aircraft, 1.0,
                                        self.discount * torch.where(keep, collision, 0.0))
        events = first.events
        if self.window_events and events is not None:
            events = events.clone()
            alive = first.graph[-1].clone()
            for item in (first, *self.pending):
                episode_alive = alive.any(dim=-1)
                if item.events is not None:
                    events = torch.where(episode_alive, torch.maximum(events, item.events), events)
                alive = alive & ~item.terminal
        last = self.pending[-1]
        gap_phase = (torch.stack((first.gap_phase[:, 0], last.gap_phase[:, 1]), dim=-1)
                     if first.gap_phase is not None and last.gap_phase is not None else first.gap_phase)
        return replace(first, reward=reward, terminal=terminal, next_graph=last.next_graph, events=events,
                       collision_return=collision, next_physical=last.next_physical, gap_phase=gap_phase)


class DeviceReplay:
    """Store full graph transitions on the learner device."""

    def __init__(self, capacity, device, seed, *, stratified=False, terminal_replay=False, collision_labels=False,
                 observed_collision_labels=False, route_counts=False, topology_replay=False, collision_returns=False,
                 protection_labels=False, successor_geometry=False, gap_labels=False,
                 crossing_fraction=0.4, topology_fraction=0.25, actor_collision_fraction=0.0,
                 balance_protection_events=False):
        if capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        if terminal_replay and not stratified:
            raise ValueError("Terminal replay requires family-stratified replay")
        if topology_replay and not stratified:
            raise ValueError("Topology replay requires family-stratified replay")
        if actor_collision_fraction < 0.0 or actor_collision_fraction > 0.5:
            raise ValueError("Actor collision replay fraction must be in [0, 0.5]")
        if actor_collision_fraction > 0.0 and not terminal_replay:
            raise ValueError("Actor collision replay requires terminal replay")
        if balance_protection_events and (not terminal_replay or not protection_labels):
            raise ValueError("Protection-balanced terminal replay requires terminal replay and protection labels")
        if not 0.1 <= crossing_fraction <= 0.8:
            raise ValueError("Crossing replay fraction must be in [0.1, 0.8]")
        if not 0.0 < topology_fraction <= 0.75:
            raise ValueError("Topology replay fraction must be in (0, 0.75]")
        if (observed_collision_labels or collision_returns) and not collision_labels:
            raise ValueError("Collision horizons require per-step collision labels")
        self.capacity = capacity
        self.device = torch.device(device)
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.size = 0
        self.cursor = 0
        self.storage = None
        self.stratified = stratified
        self.terminal_replay = terminal_replay
        self.collision_labels = collision_labels
        self.observed_collision_labels = observed_collision_labels
        self.collision_returns = collision_returns
        self.protection_labels = protection_labels
        self.successor_geometry = successor_geometry
        self.gap_labels = gap_labels
        self.route_counts = route_counts or topology_replay
        self.topology_replay = topology_replay
        self.crossing_fraction = float(crossing_fraction)
        self.topology_fraction = float(topology_fraction)
        self.actor_collision_fraction = float(actor_collision_fraction)
        self.balance_protection_events = bool(balance_protection_events)
        if topology_replay:
            self.topology_rng = torch.Generator(device=device).manual_seed(seed + 2)
        if terminal_replay:
            self.event_rng = torch.Generator(device=device).manual_seed(seed + 1)
        if actor_collision_fraction > 0.0:
            self.actor_event_rng = torch.Generator(device=device).manual_seed(seed + 3)

    @torch.no_grad()
    def append(self, rollout):
        if self.collision_labels != (rollout.collision_aircraft is not None):
            raise ValueError("Replay collision label configuration did not match the rollout")
        if self.observed_collision_labels != (rollout.observed_collision is not None):
            raise ValueError("Replay collision horizon configuration did not match the rollout")
        if self.route_counts != (rollout.route_count is not None):
            raise ValueError("Replay route counts did not match the rollout")
        if self.collision_returns != (rollout.collision_return is not None):
            raise ValueError("Replay discounted collision targets did not match the rollout")
        if self.protection_labels != (rollout.unprotected is not None):
            raise ValueError("Replay protection labels did not match the rollout")
        if self.gap_labels != (rollout.gap_phase is not None):
            raise ValueError("Replay communication gap labels did not match the rollout")
        if self.successor_geometry != (rollout.next_physical is not None):
            raise ValueError("Replay successor geometry did not match the rollout")
        if self.successor_geometry and len(rollout.next_physical) != len(rollout.physical):
            raise ValueError("Replay requires matching current and successor physical fields")
        data = rollout.tensors()
        count = len(rollout.action)
        if count > self.capacity:
            data = tuple(value[-self.capacity:] for value in data)
            count = self.capacity
        if self.storage is None:
            self.storage = tuple(torch.empty((self.capacity, *value.shape[1:]), dtype=value.dtype, device=self.device)
                                 for value in data)
        leading = min(count, self.capacity - self.cursor)
        trailing = count - leading
        for target, source in zip(self.storage, data, strict=True):
            target[self.cursor:self.cursor + leading].copy_(source[:leading])
            target[:trailing].copy_(source[leading:])
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def _family_budgets(self, count):
        if self.crossing_fraction == 0.4:
            crossing, opposing = (4 * count + 5) // 10, (3 * count + 5) // 10
            return crossing, opposing, count - crossing - opposing
        crossing = min(count, max(0, int(round(count * self.crossing_fraction))))
        remaining = count - crossing
        opposing = remaining // 2
        return crossing, opposing, remaining - opposing

    def _indices(self, count):
        if self.size == 0:
            raise ValueError("Replay is empty")
        if self.stratified:
            categories = self.storage[-2][:self.size]
            parts = []
            for category, budget in enumerate(self._family_budgets(count)):
                if budget > 0:
                    available = categories == category
                    weights = torch.where(available.any(), available, True).to(torch.float32)
                    selected = torch.multinomial(weights, budget, replacement=True, generator=self.rng)
                    quota = budget // 4 if self.topology_fraction == 0.25 else min(budget, int(budget * self.topology_fraction))
                    # Retain the near-head-on samples and their random stream.
                    if self.topology_replay and category != 1 and quota:
                        minimum_routes = 6 if category == 0 else 8
                        high_routes = available & (self.storage[-3][:self.size] >= minimum_routes)
                        present = high_routes.any()
                        weights = torch.where(present, high_routes, True).to(torch.float32)
                        difficult = torch.multinomial(weights, quota, replacement=True, generator=self.topology_rng)
                        selected[-quota:] = torch.where(present, difficult, selected[-quota:])
                    parts.append(selected)
            return torch.cat(parts)
        return torch.randint(self.size, (count,), device=self.device, generator=self.rng)

    def _take(self, indices):
        return Rollout.from_tensors(tuple(value[indices] for value in self.storage),
                                    collision_labels=self.collision_labels,
                                    observed_collision_labels=self.observed_collision_labels,
                                    route_counts=self.route_counts, collision_returns=self.collision_returns,
                                    protection_labels=self.protection_labels,
                                    successor_geometry=self.successor_geometry,
                                    gap_labels=self.gap_labels)

    def sample(self, count):
        return self._take(self._indices(count))

    def _unprotected_labels(self):
        offset = (
            2
            + int(self.route_counts)
            + int(self.collision_returns)
            + int(self.observed_collision_labels)
            + int(self.collision_labels)
            + int(self.gap_labels)
            + 1
        )
        return self.storage[-offset][:self.size]

    def _draw_matching(self, matches, quota, fallback, rng):
        available = matches.any()
        weights = torch.where(available, matches, True).to(torch.float32)
        selected = torch.multinomial(weights, quota, replacement=True, generator=rng)
        return torch.where(available, selected, fallback)

    def _draw_balanced_collisions(self, matches, unprotected, quota, fallback, rng):
        if quota < 2:
            return self._draw_matching(matches, quota, fallback, rng)
        prot_q = quota // 2
        unprot_q = quota - prot_q
        any_sel = self._draw_matching(matches, quota, fallback, rng)
        prot_sel = self._draw_matching(matches & ~unprotected, prot_q, any_sel[:prot_q], rng)
        unprot_sel = self._draw_matching(matches & unprotected, unprot_q, any_sel[prot_q:], rng)
        return torch.cat((prot_sel, unprot_sel))

    def sample_for_learning(self, count, *, update_actor):
        if not self.terminal_replay:
            return self.sample(count), None

        regular = self._indices(count)
        critic = regular.clone()
        actor = regular.clone() if (update_actor and self.actor_collision_fraction > 0.0) else regular
        categories, events = (value[:self.size] for value in self.storage[-2:])
        unprotected = self._unprotected_labels() if (self.balance_protection_events and self.protection_labels) else None
        start = 0
        for family, budget in enumerate(self._family_budgets(count)):
            # Reserve one eighth of each family for each available terminal event.
            quota = budget // 8
            if quota:
                belongs = categories == family
                for event in (1, 2):
                    matches = belongs & (events == event)
                    slots = slice(start + (event - 1) * quota, start + event * quota)
                    if event == 2 and unprotected is not None:
                        critic[slots] = self._draw_balanced_collisions(
                            matches, unprotected, quota, regular[slots], self.event_rng,
                        )
                    else:
                        critic[slots] = self._draw_matching(matches, quota, regular[slots], self.event_rng)
            if update_actor and self.actor_collision_fraction > 0.0 and budget >= 2:
                actor_quota = min(budget, max(1, int(round(budget * self.actor_collision_fraction))))
                matches = (categories == family) & (events == 2)
                slots = slice(start, start + actor_quota)
                if unprotected is not None:
                    actor[slots] = self._draw_balanced_collisions(
                        matches, unprotected, actor_quota, regular[slots], self.actor_event_rng,
                    )
                else:
                    actor[slots] = self._draw_matching(matches, actor_quota, regular[slots], self.actor_event_rng)
            start += budget
        return self._take(critic), self._take(actor) if update_actor else None


def encode_action(policy, noise=0.0):
    control = torch.stack((policy.speed[..., 0], policy.altitude, policy.heading), dim=-1)
    if noise:
        perturbation = (torch.randn_like(control) * noise).clamp(-0.5, 0.5)
        control = (control + perturbation).clamp(-1.0, 1.0)
    return torch.cat((policy.mode, policy.mode[..., 1:] * control), dim=-1)


class CrossingExploration:
    """Reuse exploration noise over several decisions of the same aircraft."""

    def __init__(self, active, steps, seed):
        self.steps = steps
        self.generator = torch.Generator(device=active.device).manual_seed(seed)
        self.remaining = torch.zeros_like(active, dtype=torch.int32)
        self.mode_noise = torch.zeros((*active.shape, 4), device=active.device)
        self.control_noise = torch.zeros((*active.shape, 3), device=active.device)

    def draw(self, active, category):
        crossing = active & (category == 0).unsqueeze(-1)
        fresh = crossing & (self.remaining == 0)
        modes = -torch.empty_like(self.mode_noise).exponential_(generator=self.generator).log_()
        controls = torch.empty_like(self.control_noise).normal_(generator=self.generator)
        self.mode_noise = torch.where(fresh.unsqueeze(-1), modes, self.mode_noise)
        self.control_noise = torch.where(fresh.unsqueeze(-1), controls, self.control_noise)
        self.remaining = torch.where(crossing, torch.where(fresh, self.steps - 1, self.remaining - 1), 0)
        return crossing, self.mode_noise, self.control_noise

    def end(self, terminal):
        self.remaining.masked_fill_(terminal, 0)


def _crossing_action(policy, original, exploration, temperature):
    mask, mode_noise, control_noise = exploration
    mode = F.one_hot((policy.logits / temperature + mode_noise).argmax(dim=-1), num_classes=4).to(original.dtype)
    control = torch.stack((policy.speed[..., 0], policy.altitude, policy.heading), dim=-1)
    control = (control + (0.1 * control_noise).clamp(-.5, .5)).clamp(-1, 1)
    alternative = torch.cat((mode, mode[..., 1:] * control), dim=-1)
    return torch.where(mask.unsqueeze(-1), alternative, original)


def encode_executed_action(proposal, commands):
    """Use the delivered commands and describe all axes changed by the projector."""
    changed = (commands - proposal[..., 4:]).abs().amax(dim=-1, keepdim=True) > 1e-5
    commanded = commands.abs() > 1e-5
    modes = torch.cat((~commanded.any(dim=-1, keepdim=True), commanded), dim=-1)
    modes = torch.where(changed, modes.to(proposal.dtype), proposal[..., :4])
    return torch.cat((modes, commands), dim=-1)


@torch.no_grad()
def project_critic_action(projector, policy, proposal, graph, physical, unprotected, *,
                          gap_projector=None, is_gap=None):
    consensus = policy.consensus_inputs
    if gap_projector is None or is_gap is None or not is_gap.any():
        commands, _ = projector(proposal, physical, graph[2], graph[-1], consensus)
    elif is_gap.all():
        commands = gap_projector(proposal, physical, graph[2], graph[-1])
    else:
        commands = torch.empty_like(proposal[..., 4:])
        admm_idx = (~is_gap).nonzero(as_tuple=True)[0]
        gap_idx = is_gap.nonzero(as_tuple=True)[0]
        commands[admm_idx], _ = projector(
            proposal[admm_idx], tuple(x[admm_idx] for x in physical),
            graph[2][admm_idx], graph[-1][admm_idx], tuple(x[admm_idx] for x in consensus),
        )
        commands[gap_idx] = gap_projector(
            proposal[gap_idx], tuple(x[gap_idx] for x in physical),
            graph[2][gap_idx], graph[-1][gap_idx],
        )
    if unprotected is not None:
        commands = torch.where(unprotected[:, None, None], proposal[..., 4:], commands)
    return encode_executed_action(proposal, commands)


def projected_action_ste(proposal, executed):
    """Use the delivered action forward and the proposal Jacobian backward."""
    return executed.detach() + (proposal - proposal.detach())


def _active_mean(value, active):
    return value.masked_fill(~active, 0.0).sum() / active.sum().clamp_min(1)


def _weighted_mean(value, active, weight=None):
    if weight is None:
        return _active_mean(value, active)
    return (value * weight).masked_fill(~active, 0.0).sum() / active.sum().clamp_min(1)


def converging_neighbor_degree(graph, *, clearance_threshold=0.05):
    """Count active adjacent neighbors with mirror-even horizontal CPA clearance <= threshold."""
    _, edges, adjacency, active = graph
    if edges is None:
        return torch.zeros_like(active, dtype=torch.long)
    overlap_pairs = adjacency & active.unsqueeze(-1) & active.unsqueeze(-2) & (edges[..., 8] <= clearance_threshold)
    return overlap_pairs.sum(dim=-1)


def _collision_target(collision, bootstrap, first_probability, second_probability, discount):
    future_risk = discount * bootstrap * torch.maximum(first_probability, second_probability)
    return torch.where(collision, 1.0, future_risk)


def _navigation_loss(policy, graph, physical, safe_weight, *, safe_min_cross_track=0.0, lnav_heading_penalty=0.0,
                     lnav_heading_max_overlap_degree=0, conflict_maneuver=None, exclude_hold=None):
    node, _, adjacency, active = graph
    heading_error = torch.atan2(node[..., 5], node[..., 6])
    want_heading = (node[..., 8] < 0.5) & (heading_error.abs() > radians(0.25))
    clear = active & ~adjacency.any(dim=-1)
    mode = want_heading.long() * 3
    target = (heading_error / radians(5.0)).clamp(-1, 1)
    route = F.cross_entropy(policy.logits.flatten(0, -2), mode.flatten(), reduction="none").reshape_as(active)
    tracking = F.smooth_l1_loss(policy.heading, target, reduction="none")
    turn = clear & want_heading
    hold = clear & ~want_heading
    if exclude_hold is not None:
        hold = hold & ~exclude_hold
    loss = 0.5 * (_active_mean(route, turn) + _active_mean(route, hold)) + _active_mean(tracking, turn)
    if safe_weight:
        linked_turn = active & ~clear & want_heading
        if safe_min_cross_track > 0.0:
            linked_turn = linked_turn & (node[..., 9].abs() >= safe_min_cross_track)
        proposed = target.masked_fill(~linked_turn, 0.0)
        with torch.no_grad():
            state = PhysicalState(*physical)
            permitted = _directional_heading(state, state.ground_speed, proposed, torch.zeros_like(proposed),
                                             adjacency, active)
        safe_turn = linked_turn & (permitted.abs() > 0.05)
        if conflict_maneuver is not None:
            safe_turn = safe_turn & ~conflict_maneuver
        loss = loss + safe_weight * _active_mean(route + tracking, safe_turn)
    if lnav_heading_penalty > 0.0:
        on_route_conflict = active & ~clear & (node[..., 8] > 0.5)
        if lnav_heading_max_overlap_degree > 0:
            # edge[..., 8] is mirror-even normalized horizontal CPA clearance; <= 0.05 covers converging pairs (~6.3 km).
            overlap_degree = converging_neighbor_degree(graph)
            on_route_conflict = on_route_conflict & (overlap_degree <= lnav_heading_max_overlap_degree)
        hdg_prob = policy.logits.softmax(dim=-1)[..., 3]
        loss = loss + lnav_heading_penalty * _active_mean(hdg_prob, on_route_conflict)
    return loss


def _projection_loss(policy, teacher, teacher_mask, *, balanced=False, hold_act_balanced=False,
                     hold_fraction=None, sample_weight=None):
    magnitude = teacher.abs() * teacher.new_tensor([1.0, 3.0, 1.0])
    axis = magnitude.argmax(dim=-1, keepdim=True)
    choice = torch.where(magnitude.amax(dim=-1) > 0.01, axis.squeeze(-1) + 1, 0)
    route = F.cross_entropy(policy.logits.flatten(0, -2), choice.flatten(), reduction="none").reshape_as(choice)
    control = torch.stack((policy.speed[..., 0], policy.altitude, policy.heading), dim=-1)
    predicted = control.gather(-1, axis).squeeze(-1)
    target = teacher.gather(-1, axis).squeeze(-1)
    deviation = F.smooth_l1_loss(predicted, target, reduction="none")
    alt_sign_loss = 0.0
    alt_logits = getattr(policy, "_altitude_logits", None)
    if alt_logits is not None:
        alt_sign_mask = teacher_mask & (choice == 2) & (target.abs() >= 0.15)
        if alt_sign_mask.any():
            dir_margin = alt_logits[..., 2] - alt_logits[..., 0]
            sign_target = (target > 0).to(dir_margin.dtype)
            sign_bce = F.binary_cross_entropy_with_logits(dir_margin, sign_target, reduction="none")
            alt_sign_loss = 0.5 * _weighted_mean(sign_bce, alt_sign_mask, sample_weight)
    if hold_fraction is not None:
        hold_mask = teacher_mask & (choice == 0)
        act_mask = teacher_mask & (choice > 0)
        hf = float(hold_fraction)
        if hf <= 0.0:
            route_loss = _weighted_mean(route, act_mask, sample_weight)
        elif hold_mask.any() and act_mask.any():
            route_loss = (
                hf * _weighted_mean(route, hold_mask, sample_weight)
                + (1.0 - hf) * _weighted_mean(route, act_mask, sample_weight)
            )
        elif act_mask.any():
            route_loss = (1.0 - hf) * _weighted_mean(route, act_mask, sample_weight)
        else:
            route_loss = hf * _weighted_mean(route, hold_mask, sample_weight)
        return route_loss + _weighted_mean(deviation, act_mask, sample_weight) + alt_sign_loss
    if hold_act_balanced:
        hold_mask = teacher_mask & (choice == 0)
        act_mask = teacher_mask & (choice > 0)
        if hold_mask.any() and act_mask.any():
            route_loss = 0.5 * (
                _weighted_mean(route, hold_mask, sample_weight)
                + _weighted_mean(route, act_mask, sample_weight)
            )
        else:
            route_loss = _weighted_mean(route, teacher_mask, sample_weight)
        return route_loss + _weighted_mean(deviation, act_mask, sample_weight) + alt_sign_loss
    if not balanced:
        return (
            _weighted_mean(route, teacher_mask, sample_weight)
            + _weighted_mean(deviation, teacher_mask & (choice > 0), sample_weight)
            + alt_sign_loss
        )
    mask_f = teacher_mask.to(route.dtype)
    weight_f = mask_f if sample_weight is None else mask_f * sample_weight.to(route.dtype)
    cls_oh = F.one_hot(choice, num_classes=4).to(route.dtype)
    cls_counts = (cls_oh * mask_f.unsqueeze(-1)).sum(dim=tuple(range(cls_oh.ndim - 1)))
    cls_present = (cls_counts > 0).to(route.dtype)
    route_per_cls = (route.unsqueeze(-1) * cls_oh * weight_f.unsqueeze(-1)).sum(dim=tuple(range(cls_oh.ndim - 1))) / cls_counts.clamp_min(1.0)
    route_loss = (route_per_cls * cls_present).sum() / cls_present.sum().clamp_min(1.0)
    dev_oh = cls_oh[..., 1:]
    dev_counts = cls_counts[1:]
    dev_present = cls_present[1:]
    dev_per_cls = (deviation.unsqueeze(-1) * dev_oh * weight_f.unsqueeze(-1)).sum(dim=tuple(range(cls_oh.ndim - 1))) / dev_counts.clamp_min(1.0)
    dev_loss = (dev_per_cls * dev_present).sum() / dev_present.sum().clamp_min(1.0)
    return route_loss + dev_loss + alt_sign_loss


def _teacher_loss(policy, commands, eligible):
    move = commands.abs().amax(dim=-1) > 0.01
    return _projection_loss(policy, commands, eligible & move) + _projection_loss(
        policy, commands, eligible & ~move,
    )


def load_teacher_data(paths, device, profile=None):
    datasets = []
    for path in paths:
        data = torch.load(path, map_location=device, weights_only=True)
        if profile is not None and ObservationProfile(**data.get("observation_profile", {})) != profile:
            raise ValueError(f"Teacher and learner observation profiles differ: {path}")
        commands = data["commands"]
        if (not len(commands) or not torch.isfinite(commands).all() or (commands.abs() > 1).any()
                or (commands.ne(0).sum(dim=-1) > 1).any()):
            raise ValueError(f"Teacher data needs bounded, single-axis commands: {path}")
        graph = data["graph"]
        mask = data.get("command_mask")
        if mask is None:
            mask = graph[-1] & (graph[2].any(dim=-1) | (commands[..., 2].abs() > 0.05))
        elif (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
              or mask.shape != commands.shape[:-1] or mask.shape != graph[-1].shape
              or (mask & ~graph[-1]).any() or (~mask.any(dim=-1)).any()
              or (commands.ne(0).any(dim=-1) & ~mask).any()):
            raise ValueError(f"Teacher command mask must label active aircraft and cover all commands: {path}")
        datasets.append((graph, commands, mask))
    return tuple(datasets)


def _anchored_aircraft(graph, *, include_off_route=False):
    node, _, adjacency, active = graph
    if include_off_route:
        return active
    return active & (adjacency.any(dim=-1) | (node[..., 8] > 0.5))


def _routing_divergence(policy, reference):
    return F.kl_div(policy.logits.log_softmax(dim=-1), reference.logits.softmax(dim=-1),
                    reduction="none").sum(dim=-1)


def _anchor_loss(policy, reference, graph, airspaces=None, *, include_off_route=False, exclude_mask=None):
    preserve = _anchored_aircraft(graph, include_off_route=include_off_route)
    if airspaces is not None:
        preserve = preserve & airspaces.unsqueeze(-1)
    if exclude_mask is not None:
        preserve = preserve & ~exclude_mask
    divergence = _routing_divergence(policy, reference)
    original = torch.stack((reference.speed[..., 0], reference.altitude, reference.heading), dim=-1)
    prediction = torch.stack((policy.speed[..., 0], policy.altitude, policy.heading), dim=-1)
    action_error = ((prediction - original).square() * reference.mode[..., 1:]).sum(dim=-1)
    return _active_mean(divergence + action_error, preserve)


def _cruise_clear_masks(graph, teacher_mask=None, target_speed_norm=0.925):
    """Strictly mirror-even masks for conflict-free free-flow acceleration vs cruise HOLD."""
    node, edge, adj, active = graph
    on_route = active & (node[..., 8] > 0.5) & (node[..., CROSS_TRACK_NODE_FEATURE].abs() < 0.35)
    rel_cur = edge[..., 2]
    rel_tgt = edge[..., 13] + node[..., 4].unsqueeze(-1)
    lo_z = torch.minimum(rel_cur, rel_tgt)
    hi_z = torch.maximum(rel_cur, rel_tgt)
    v_overlap = (lo_z <= 1.15) & (hi_z >= -1.15)
    ahead_slower = (edge[..., 0] > 0.0) & (edge[..., 1].abs() < 0.25) & (edge[..., 3] < -0.05)
    threat_pair = (
        adj & active.unsqueeze(-2) & v_overlap
        & ((edge[..., 8] < 0.08) | (edge[..., 6] < 0.35) | ahead_slower)
    )
    has_threat = threat_pair.any(dim=-1)
    clear = on_route & ~has_threat
    if teacher_mask is not None:
        clear = clear & ~teacher_mask
    need_speedup = clear & (node[..., 0] < float(target_speed_norm))
    at_cruise = clear & (node[..., 0] >= float(target_speed_norm))
    return need_speedup, at_cruise


_OPTIONAL_ACTOR_KEY_MARKERS = (
    "encoder.embed_vertical.",
    "encoder.embed_horizontal.",
    ".global_norm.",
    ".global_qkv.",
    ".global_adj_bias",
    ".global_out.",
    ".spatial_bias.",
    "encoder.layers.3.",
    "encoder.layers.4.",
    "encoder.layers.5.",
    "vertical_to_router.",
    "vertical_to_altitude.",
    "action_refine.",
    "router_branch.",
    "speed_branch.",
    "altitude_branch.",
    "heading_branch.",
    "encoder.embed_maneuver.",
    "maneuver_to_router.",
    "maneuver_to_heading.",
    "maneuver_to_speed.",
)


def _load_actor_state(actor, actor_state):
    if not actor.architecture_config:
        actor.load_state_dict(actor_state)
        return
    incompatible = actor.load_state_dict(actor_state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected actor checkpoint keys: {incompatible.unexpected_keys}")
    invalid_missing = [
        key for key in incompatible.missing_keys
        if not any(marker in key for marker in _OPTIONAL_ACTOR_KEY_MARKERS)
    ]
    if invalid_missing:
        raise RuntimeError(f"Missing non-optional actor checkpoint keys: {invalid_missing}")


class TD3:
    def __init__(self, device, width=256, actor_state=None, learning_rate=3e-4, discount=0.99, tau=0.005,
                 navigation_weight=0.0, projection_weight=0.0, anchor_state=None, anchor_weight=0.0,
                 raw_risk_weight=0.0, dense_risk=False, overlap_risk=False, head_on_anchor=False,
                 safe_navigation_weight=0.0, teacher_data=(), teacher_weight=0.0, rollout_router_temperature=1.0,
                 collision_critic_weight=0.0, collision_critic_warmup=600, expected_mode_risk_loss=False,
                 collision_critic_target="td", return_steps=1, coordination_weight=0.0, coordination_rounds=(2, 0),
                 coordination_margin=0.0, coordination_dual_reg=0.0, anchor_categories=(), equivariant_actor=False,
                 actor_learning_rate=None,
                 critic_warmup_updates=0, raw_q_weight=0.0, anchor_all_active=False, anchor_decay_updates=2000,
                 condition_raw_critic=False, critic_huber_beta=1.0, actor_q_weight=1.0,
                 safe_navigation_min_cross_track=0.0, lnav_heading_penalty=0.0,
                 lnav_heading_max_overlap_degree=0,
                 saturated_projection_scale=1.0, saturated_mode_floor_weight=0.0,
                 balanced_projection_loss=False, hold_act_balanced_projection=False,
                 projection_hold_fraction=None,
                 projection_weight_final=None, projection_decay_updates=0,
                 actor_q_weight_final=None, actor_q_ramp_updates=0,
                 actor_dense_risk=None, actor_overlap_risk=None, actor_risk_vertical_margin=0.0,
                 actor_risk_horizontal_margin=0.0, actor_risk_topk=3, actor_risk_heading_scale=1.0,
                 actor_architecture=None, anchor_architecture=None, anchor_equivariant=False,
                 critic_short_scale_weight=0.0, maneuver_lr_scale=1.0, raw_collision_critic=False,
                 corridor_barrier_weight=0.0, safe_hold_weight=0.0,
                 upstream_congestion_weight=0.0, upstream_hub_threshold=2.2,
                 upstream_speed_alt_only=False,
                 cruise_efficiency_weight=0.0, cruise_target_speed=0.925):
        self.actor = Actor(width=width, equivariant_actor=equivariant_actor,
                           **(actor_architecture or {})).to(device)
        if actor_state is not None:
            _load_actor_state(self.actor, actor_state)
        self.critic = TwinCritic(width=width, action_features=7).to(device)
        self.target_actor = deepcopy(self.actor).eval().requires_grad_(False)
        self.target_critic = deepcopy(self.critic).eval().requires_grad_(False)
        actor_lr = learning_rate if actor_learning_rate is None else actor_learning_rate
        self.maneuver_lr_scale = float(maneuver_lr_scale)
        if self.maneuver_lr_scale != 1.0:
            base_params = [p for n, p in self.actor.named_parameters() if "maneuver" not in n]
            maneuver_params = [p for n, p in self.actor.named_parameters() if "maneuver" in n]
            groups = [{"params": base_params, "lr": actor_lr, "lr_mult": 1.0}]
            if maneuver_params:
                groups.append({"params": maneuver_params, "lr": actor_lr * self.maneuver_lr_scale,
                               "lr_mult": self.maneuver_lr_scale})
            self.actor_optimizer = torch.optim.AdamW(groups)
        else:
            self.actor_optimizer = torch.optim.AdamW(self.actor.parameters(), lr=actor_lr)
        self.raw_collision_critic = bool(raw_collision_critic)
        self.raw_value_heads = None
        critic_parameters = list(self.critic.parameters())
        if condition_raw_critic:
            self.raw_value_heads = torch.nn.ModuleList(deepcopy(critic.value)
                                                       for critic in (self.critic.first, self.critic.second))
            self.target_raw_value_heads = deepcopy(self.raw_value_heads).requires_grad_(False)
            critic_parameters.extend(self.raw_value_heads.parameters())
        self.critic_optimizer = torch.optim.AdamW(critic_parameters, lr=learning_rate)
        self.critic_parameters = critic_parameters
        self.collision_critic_weight = collision_critic_weight
        self.collision_critic_warmup = collision_critic_warmup
        self.collision_critic_target = collision_critic_target
        self.collision_heads = None
        self.collision_updates = 0
        self.last_collision_loss = None
        if collision_critic_weight:
            with torch.random.fork_rng(devices=[]):
                self.collision_heads = torch.nn.ModuleList(torch.nn.Linear(width + 7, 1) for _ in range(2)).to(device)
            for head in self.collision_heads:
                torch.nn.init.zeros_(head.weight)
                torch.nn.init.constant_(head.bias, -2.944439)
            self.target_collision_heads = deepcopy(self.collision_heads).requires_grad_(False)
            self.collision_optimizer = torch.optim.AdamW(self.collision_heads.parameters(), lr=learning_rate)
        self.discount = discount
        self.bootstrap_discount = discount ** return_steps
        self.tau = tau
        self.navigation_weight = navigation_weight
        self.safe_navigation_weight = safe_navigation_weight
        self.projection_weight = projection_weight
        self.anchor = None
        self.anchor_weight = anchor_weight
        self.anchor_start_update = 0
        self.anchor_all_active = anchor_all_active
        self.anchor_decay_updates = anchor_decay_updates
        selected_categories = (1,) if head_on_anchor else anchor_categories
        self.anchor_categories = torch.tensor(selected_categories, device=device) if selected_categories else None
        self.raw_risk_weight = raw_risk_weight
        self.raw_q_weight = raw_q_weight
        self.critic_warmup_updates = critic_warmup_updates
        self.expected_mode_risk_loss = expected_mode_risk_loss
        self.dense_risk = dense_risk
        self.overlap_risk = overlap_risk
        self.actor_dense_risk = dense_risk if actor_dense_risk is None else bool(actor_dense_risk)
        self.actor_overlap_risk = overlap_risk if actor_overlap_risk is None else bool(actor_overlap_risk)
        self.actor_risk_vertical_margin = float(actor_risk_vertical_margin)
        self.actor_risk_horizontal_margin = float(actor_risk_horizontal_margin)
        self.actor_risk_topk = int(actor_risk_topk)
        self.actor_risk_heading_scale = float(actor_risk_heading_scale)
        self.balanced_projection_loss = bool(balanced_projection_loss)
        self.hold_act_balanced_projection = bool(hold_act_balanced_projection)
        self.projection_hold_fraction = None if projection_hold_fraction is None else float(projection_hold_fraction)
        self.teacher_data = teacher_data
        self.teacher_weight = teacher_weight
        self.rollout_router_temperature = rollout_router_temperature
        self.coordination_weight = coordination_weight
        self.coordination_rounds = coordination_rounds
        self.coordination_margin = coordination_margin
        self.coordination_dual_reg = float(coordination_dual_reg)
        self.last_coordination_loss = None
        self.teacher_rng = torch.Generator(device=device).manual_seed(torch.initial_seed()) if teacher_data else None
        if anchor_state is not None and anchor_weight:
            self.anchor = Actor(width=width, equivariant_actor=anchor_equivariant,
                                **(anchor_architecture or {})).to(device).eval().requires_grad_(False)
            self.anchor.load_state_dict(anchor_state)
        self.updates = 0
        self.critic_huber_beta = float(critic_huber_beta)
        self.actor_q_weight = float(actor_q_weight)
        self.actor_q_weight_final = None if actor_q_weight_final is None else float(actor_q_weight_final)
        self.actor_q_ramp_updates = int(actor_q_ramp_updates)
        self.projection_weight_final = None if projection_weight_final is None else float(projection_weight_final)
        self.projection_decay_updates = int(projection_decay_updates)
        self.safe_navigation_min_cross_track = float(safe_navigation_min_cross_track)
        self.lnav_heading_penalty = float(lnav_heading_penalty)
        self.lnav_heading_max_overlap_degree = int(lnav_heading_max_overlap_degree)
        self.saturated_projection_scale = float(saturated_projection_scale)
        self.saturated_mode_floor_weight = float(saturated_mode_floor_weight)
        self.critic_short_scale_weight = float(critic_short_scale_weight)
        self.corridor_barrier_weight = float(corridor_barrier_weight)
        self.safe_hold_weight = float(safe_hold_weight)
        self.upstream_congestion_weight = float(upstream_congestion_weight)
        self.upstream_hub_threshold = float(upstream_hub_threshold)
        self.upstream_speed_alt_only = bool(upstream_speed_alt_only)
        self.cruise_efficiency_weight = float(cruise_efficiency_weight)
        self.cruise_target_speed = float(cruise_target_speed)

    def collision_state(self):
        return {"heads": self.collision_heads.state_dict(), "target_heads": self.target_collision_heads.state_dict(),
                "optimizer": self.collision_optimizer.state_dict(), "updates": self.collision_updates,
                "target": self.collision_critic_target}

    def load_collision_state(self, state):
        if state.get("target", "td") != self.collision_critic_target:
            return
        self.collision_heads.load_state_dict(state["heads"])
        self.target_collision_heads.load_state_dict(state["target_heads"])
        self.collision_optimizer.load_state_dict(state["optimizer"])
        self.collision_updates = int(state["updates"])

    def initialize_raw_value_heads(self, state, *, resume=False):
        """Load a trained raw head, or start with the corresponding protected head."""
        if state is None:
            for raw, critic in zip(self.raw_value_heads, (self.critic.first, self.critic.second), strict=True):
                raw.load_state_dict(critic.value.state_dict())
            self.target_raw_value_heads.load_state_dict(self.raw_value_heads.state_dict())
        else:
            self.raw_value_heads.load_state_dict(state["value_heads"])
            target = state["target_value_heads"] if resume else state["value_heads"]
            self.target_raw_value_heads.load_state_dict(target)

    @torch.no_grad()
    def commands(self, graph, *, explore=False):
        return self.proposal_and_consensus(graph, explore=explore)[0]

    @torch.no_grad()
    def proposal_and_consensus(self, graph, *, explore=False, crossing_exploration=None):
        self.actor.train(explore)
        policy = self.actor(*graph, temperature=0.35, sampling_temperature=self.rollout_router_temperature)
        action = encode_action(policy, 0.1 if explore else 0.0)
        if crossing_exploration is not None:
            action = _crossing_action(policy, action, crossing_exploration, self.rollout_router_temperature)
        return (action, *policy.consensus_inputs)

    @property
    def current_anchor_weight(self):
        if self.anchor_decay_updates <= 0:
            return self.anchor_weight
        fraction = max(0, self.updates - self.anchor_start_update) / self.anchor_decay_updates
        return self.anchor_weight * max(0., 1. - fraction)

    @property
    def current_projection_weight(self):
        if self.projection_decay_updates <= 0 or self.projection_weight_final is None:
            return self.projection_weight
        progress = min(max(0, self.updates - self.anchor_start_update) / self.projection_decay_updates, 1.0)
        return self.projection_weight_final + 0.5 * (self.projection_weight - self.projection_weight_final) * (
            1.0 + cos(pi * progress)
        )

    @property
    def current_actor_q_weight(self):
        if self.actor_q_ramp_updates <= 0 or self.actor_q_weight_final is None:
            return self.actor_q_weight
        progress = min(max(0, self.updates - self.anchor_start_update) / self.actor_q_ramp_updates, 1.0)
        return self.actor_q_weight_final + 0.5 * (self.actor_q_weight - self.actor_q_weight_final) * (
            1.0 + cos(pi * progress)
        )

    def update(self, batch, *, actor_batch=None, target_projector=None, actor_projector=None, gap_projector=None):
        active = batch.graph[-1]
        value_options, target_value_options = {}, {}
        if self.raw_value_heads is not None:
            if batch.unprotected is None or (actor_batch is not None and actor_batch.unprotected is None):
                raise ValueError("Continuation-conditioned Q requires episode-level protection labels")
            value_options = dict(raw_value_heads=self.raw_value_heads, raw_airspaces=batch.unprotected)
            target_value_options = dict(raw_value_heads=self.target_raw_value_heads, raw_airspaces=batch.unprotected)
        with torch.no_grad():
            next_policy = self.target_actor(*batch.next_graph)
            next_action = encode_action(next_policy, 0.1)
            if target_projector is not None:
                next_gap = None if batch.gap_phase is None else batch.gap_phase[:, 1]
                next_action = project_critic_action(target_projector, next_policy, next_action, batch.next_graph,
                                                    batch.next_physical, batch.unprotected,
                                                    gap_projector=gap_projector, is_gap=next_gap)
            bootstrap = batch.next_graph[-1] & ~batch.terminal
            if self.collision_heads is None or self.collision_critic_target == "observed":
                q1, q2 = self.target_critic(*batch.next_graph, next_action, **target_value_options)
            else:
                (q1, risk1), (q2, risk2) = self.target_critic(*batch.next_graph, next_action,
                                                             risk_heads=self.target_collision_heads,
                                                             **target_value_options)
                if batch.collision_return is None:
                    risk_expected = _collision_target(batch.collision_aircraft, bootstrap, risk1.sigmoid(),
                                                      risk2.sigmoid(), self.bootstrap_discount)
                else:
                    future_risk = torch.maximum(risk1.sigmoid(), risk2.sigmoid())
                    risk_expected = batch.collision_return + self.bootstrap_discount * bootstrap * future_risk
            if self.collision_heads is not None and self.collision_critic_target == "observed":
                risk_expected = batch.observed_collision.float()
            expected = batch.reward + self.bootstrap_discount * bootstrap * torch.minimum(q1, q2)

        if self.collision_heads is None:
            first, second = self.critic(*batch.graph, batch.action, **value_options)
        else:
            (first, logits1), (second, logits2) = self.critic(*batch.graph, batch.action, risk_heads=self.collision_heads,
                                                             **value_options)
        error = (F.smooth_l1_loss(first, expected, reduction="none", beta=self.critic_huber_beta)
                 + F.smooth_l1_loss(second, expected, reduction="none", beta=self.critic_huber_beta))
        critic_loss = _active_mean(error, active)
        if (self.critic_short_scale_weight > 0.0 and batch.physical is not None
                and len(batch.physical) >= 7 and batch.next_physical is not None and len(batch.next_physical) >= 7):
            from envs.bluesky_graph import reobserve_at_scale
            with torch.no_grad():
                short_graph = reobserve_at_scale(batch.graph, batch.physical)
                short_next = reobserve_at_scale(batch.next_graph, batch.next_physical)
                sq1, sq2 = self.target_critic(*short_next, next_action, **target_value_options)
                short_expected = batch.reward + self.bootstrap_discount * bootstrap * torch.minimum(sq1, sq2)
            sf1, sf2 = self.critic(*short_graph, batch.action, **value_options)
            short_err = (F.smooth_l1_loss(sf1, short_expected, reduction="none", beta=self.critic_huber_beta)
                         + F.smooth_l1_loss(sf2, short_expected, reduction="none", beta=self.critic_huber_beta))
            critic_loss = critic_loss + self.critic_short_scale_weight * _active_mean(short_err, active)
        self.critic_optimizer.zero_grad(set_to_none=True)
        if self.collision_heads is None:
            critic_loss.backward()
        else:
            bce = F.binary_cross_entropy_with_logits
            risk_mask = active
            if self.raw_collision_critic and batch.unprotected is not None:
                raw_active = active & batch.unprotected.unsqueeze(-1)
                if raw_active.any():
                    risk_mask = raw_active
            risk_loss = _active_mean(bce(logits1, risk_expected, reduction="none")
                                     + bce(logits2, risk_expected, reduction="none"), risk_mask)
            self.collision_optimizer.zero_grad(set_to_none=True)
            (critic_loss + risk_loss).backward()
            torch.nn.utils.clip_grad_norm_(self.collision_heads.parameters(), 5.0)
            self.collision_optimizer.step()
            self.collision_updates += 1
            self.last_collision_loss = risk_loss.detach()
        torch.nn.utils.clip_grad_norm_(self.critic_parameters, 5.0)
        self.critic_optimizer.step()
        self.updates += 1

        actor_loss = None
        update_actor = self.updates > self.critic_warmup_updates and self.updates % 2 == 0
        if update_actor:
            if actor_batch is not None:
                batch = actor_batch
                active = batch.graph[-1]
            self.actor.train()
            self.critic.first.requires_grad_(False)
            collision_head = None
            if self.collision_heads is not None and self.collision_updates >= self.collision_critic_warmup:
                collision_head = self.collision_heads[0].requires_grad_(False)
            try:
                policy = self.actor(*batch.graph, temperature=0.35, detach_coordination=bool(self.coordination_weight))
                action = encode_action(policy)
                critic_action = action
                if actor_projector is not None:
                    current_gap = None if batch.gap_phase is None else batch.gap_phase[:, 0]
                    executed = project_critic_action(actor_projector, policy, action, batch.graph, batch.physical,
                                                     batch.unprotected, gap_projector=gap_projector,
                                                     is_gap=current_gap)
                    critic_action = projected_action_ste(action, executed)
                use_proj_risk_head = None if self.raw_collision_critic else collision_head
                objective = self.critic.first(*batch.graph, critic_action, risk_head=use_proj_risk_head)
                if use_proj_risk_head is not None:
                    value, logits = objective
                    objective = value - self.collision_critic_weight * logits.sigmoid()
                if self.raw_q_weight and actor_projector is not None:
                    raw_head = None if self.raw_value_heads is None else self.raw_value_heads[0]
                    if raw_head is not None:
                        raw_head.requires_grad_(False)
                    raw_objective = self.critic.first(*batch.graph, action, risk_head=use_proj_risk_head,
                                                      raw_value_head=raw_head)
                    if use_proj_risk_head is not None:
                        raw_value, raw_logits = raw_objective
                        raw_objective = raw_value - self.collision_critic_weight * raw_logits.sigmoid()
                    if self.raw_value_heads is None:
                        objective = (1.0 - self.raw_q_weight) * objective + self.raw_q_weight * raw_objective
                        actor_loss = -_active_mean(objective, active)
                    else:
                        raw_aircraft = batch.unprotected.unsqueeze(-1)
                        actor_loss = (-(1.0 - self.raw_q_weight) * _active_mean(objective, active & ~raw_aircraft)
                                      - self.raw_q_weight * _active_mean(raw_objective, active & raw_aircraft))
                elif self.raw_value_heads is not None:
                    raw_aircraft = batch.unprotected.unsqueeze(-1)
                    actor_loss = -_active_mean(objective, active & ~raw_aircraft)
                else:
                    actor_loss = -_active_mean(objective, active)
                actor_q_w = self.current_actor_q_weight
                if actor_q_w != 1.0:
                    actor_loss = actor_q_w * actor_loss
                if self.raw_collision_critic and collision_head is not None:
                    _, raw_col_logits = self.critic.first(*batch.graph, action, risk_head=collision_head)
                    actor_loss = actor_loss + self.collision_critic_weight * _active_mean(
                        raw_col_logits.sigmoid(), active,
                    )
                if self.raw_risk_weight:
                    if self.expected_mode_risk_loss:
                        controls = torch.stack((policy.speed[..., 0], policy.altitude, policy.heading), dim=-1)
                        risk = expected_mode_risk(batch.physical, active, policy.logits.softmax(dim=-1), controls,
                                                  dense=self.actor_dense_risk, overlap=self.actor_overlap_risk,
                                                  vertical_margin=self.actor_risk_vertical_margin,
                                                  horizontal_margin=self.actor_risk_horizontal_margin,
                                                  topk_neighbors=self.actor_risk_topk,
                                                  heading_scale=self.actor_risk_heading_scale)
                    else:
                        risk = lookahead_risk(batch.physical, active, action[..., 4:],
                                              dense=self.actor_dense_risk, overlap=self.actor_overlap_risk,
                                              vertical_margin=self.actor_risk_vertical_margin,
                                              horizontal_margin=self.actor_risk_horizontal_margin,
                                              topk_neighbors=self.actor_risk_topk)
                    actor_loss = actor_loss + self.raw_risk_weight * _active_mean(risk, active)
                if self.upstream_congestion_weight > 0.0:
                    controls_u = torch.stack((policy.speed[..., 0], policy.altitude, policy.heading), dim=-1)
                    u_risk = upstream_decongestion_risk(
                        batch.physical, active, policy.logits.softmax(dim=-1), controls_u,
                        hub_threshold=self.upstream_hub_threshold,
                        speed_alt_only=self.upstream_speed_alt_only,
                    )
                    actor_loss = actor_loss + self.upstream_congestion_weight * _active_mean(u_risk, active)
                saturated = None
                if self.lnav_heading_max_overlap_degree > 0 and (
                    self.saturated_projection_scale < 1.0 or self.saturated_mode_floor_weight > 0.0
                ):
                    saturated = active & (converging_neighbor_degree(batch.graph) > self.lnav_heading_max_overlap_degree)
                cruise_speedup = None
                cruise_at_target = None
                if self.cruise_efficiency_weight > 0.0:
                    cruise_speedup, cruise_at_target = _cruise_clear_masks(
                        batch.graph, batch.teacher_mask, self.cruise_target_speed,
                    )
                if self.navigation_weight:
                    conflict_maneuver = batch.teacher_mask & (batch.teacher[..., :2].abs().amax(dim=-1) > 0.01)
                    navigation = _navigation_loss(
                        policy, batch.graph, batch.physical, self.safe_navigation_weight,
                        safe_min_cross_track=self.safe_navigation_min_cross_track,
                        lnav_heading_penalty=self.lnav_heading_penalty,
                        lnav_heading_max_overlap_degree=self.lnav_heading_max_overlap_degree,
                        conflict_maneuver=conflict_maneuver,
                        exclude_hold=cruise_speedup,
                    )
                    actor_loss = actor_loss + self.navigation_weight * navigation
                if self.corridor_barrier_weight > 0.0:
                    node_b = batch.graph[0]
                    ct_b = node_b[..., CROSS_TRACK_NODE_FEATURE]
                    hdg_err_b = torch.atan2(node_b[..., 5], node_b[..., 6])
                    spd_b = node_b[..., 0].clamp(0.4, 1.3) * 220.0
                    exp_hdg = policy.logits.softmax(dim=-1)[..., 3] * policy.heading
                    pred_ct1 = ct_b + (spd_b * (45.0 / 20_000.0)) * (-hdg_err_b + exp_hdg * radians(5.0)).sin()
                    pred_ct3 = ct_b + (spd_b * (75.0 / 20_000.0)) * (-hdg_err_b + (3.0 * exp_hdg) * radians(5.0)).sin()
                    b1 = (F.softplus((pred_ct1.abs() - 0.74) * 12.0) / 12.0).square()
                    b3 = (F.softplus((pred_ct3.abs() - 0.84) * 12.0) / 12.0).square()
                    actor_loss = actor_loss + self.corridor_barrier_weight * _active_mean(b1 + 0.5 * b3, active)
                if self.cruise_efficiency_weight > 0.0 and cruise_speedup is not None and cruise_speedup.any():
                    spd_ce = -F.log_softmax(policy.logits, dim=-1)[..., 1]
                    spd_mag = (policy.speed[..., 0] - 1.0).square()
                    actor_loss = actor_loss + self.cruise_efficiency_weight * _active_mean(
                        spd_ce + 0.5 * spd_mag, cruise_speedup,
                    )
                if self.safe_hold_weight > 0.0:
                    if cruise_at_target is not None:
                        safe_idle = cruise_at_target
                    else:
                        node_s = batch.graph[0]
                        safe_idle = (
                            active & ~batch.graph[2].any(dim=-1) & (node_s[..., 8] > 0.5)
                            & (node_s[..., CROSS_TRACK_NODE_FEATURE].abs() < 0.35)
                        )
                    if safe_idle.any():
                        hold_ce = -F.log_softmax(policy.logits, dim=-1)[..., 0]
                        actor_loss = actor_loss + self.safe_hold_weight * _active_mean(hold_ce, safe_idle)
                proj_w = self.current_projection_weight
                if proj_w > 0.0:
                    proj_sample_weight = None
                    if saturated is not None and self.saturated_projection_scale < 1.0:
                        teacher_is_hdg = batch.teacher[..., 2].abs() > 0.05
                        proj_sample_weight = torch.where(
                            saturated & ~teacher_is_hdg,
                            torch.full_like(batch.teacher[..., 0], self.saturated_projection_scale),
                            torch.ones_like(batch.teacher[..., 0]),
                        )
                    actor_loss = actor_loss + proj_w * _projection_loss(
                        policy, batch.teacher, batch.teacher_mask,
                        balanced=self.balanced_projection_loss,
                        hold_act_balanced=self.hold_act_balanced_projection,
                        hold_fraction=self.projection_hold_fraction,
                        sample_weight=proj_sample_weight,
                    )
                if saturated is not None and self.saturated_mode_floor_weight > 0.0 and saturated.any():
                    floor_loss = -F.log_softmax(policy.logits, dim=-1).mean(dim=-1)
                    actor_loss = actor_loss + self.saturated_mode_floor_weight * _active_mean(floor_loss, saturated)
                if self.coordination_weight:
                    tuning = policy.consensus_inputs
                    geometry = coordination_loss(action[..., 4:], batch.physical, batch.graph[2], active, tuning,
                                                 *self.coordination_rounds, vertical_margin=self.coordination_margin,
                                                 dual_reg=self.coordination_dual_reg)
                    self.last_coordination_loss = geometry.detach()
                    actor_loss = actor_loss + self.coordination_weight * geometry
                if self.teacher_data:
                    example_losses = []
                    example_count = min(8, len(batch.action))
                    for graph, commands, mask in self.teacher_data:
                        selected = torch.randint(len(commands), (example_count,), device=commands.device,
                                                 generator=self.teacher_rng)
                        examples = tuple(value[selected] for value in graph)
                        prediction = self.actor(*examples, deterministic=True)
                        example_losses.append(_teacher_loss(prediction, commands[selected], mask[selected]))
                    actor_loss = actor_loss + self.teacher_weight * torch.stack(example_losses).mean()
                anchor_weight = self.current_anchor_weight
                if self.anchor is not None and anchor_weight > 0.:
                    with torch.no_grad():
                        reference = self.anchor(*batch.graph)
                    anchor_airspaces = None
                    if self.anchor_categories is not None:
                        anchor_airspaces = (batch.category.unsqueeze(-1) == self.anchor_categories).any(dim=-1)
                    anchor_kwargs = {"include_off_route": True} if self.anchor_all_active else {}
                    if cruise_speedup is not None:
                        anchor_kwargs["exclude_mask"] = cruise_speedup
                    actor_loss = actor_loss + anchor_weight * _anchor_loss(
                        policy, reference, batch.graph, anchor_airspaces, **anchor_kwargs,
                    )
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
                self.actor_optimizer.step()
            finally:
                self.critic.first.requires_grad_(True)
                if self.raw_value_heads is not None:
                    self.raw_value_heads[0].requires_grad_(True)
                if collision_head is not None:
                    collision_head.requires_grad_(True)
        if self.updates % 2 == 0:
            with torch.no_grad():
                targets = [(self.target_critic, self.critic)]
                if update_actor:
                    targets.insert(0, (self.target_actor, self.actor))
                if self.collision_heads is not None:
                    targets.append((self.target_collision_heads, self.collision_heads))
                if self.raw_value_heads is not None:
                    targets.append((self.target_raw_value_heads, self.raw_value_heads))
                for target_network, network in targets:
                    torch._foreach_lerp_(tuple(target_network.parameters()), tuple(network.parameters()), self.tau)
        return critic_loss.detach(), None if actor_loss is None else actor_loss.detach()
