"""Joint replay and centralized critic for the paper-derived BlueSky profile."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from paper_alignment import AlignedLocalAgent, GraphAttention, SparseActor


COST_CONTEXTS = ("observed_conflict", "clear_lnav", "clear_manual_off_course", "clear_manual_on_course")


@dataclass
class Observation:
    ego: np.ndarray
    neighbors: np.ndarray
    mask: np.ndarray
    navigation: np.ndarray | None = None
    shield_reference: np.ndarray | None = None

    @classmethod
    def collect(cls, ids, states, neighbor_limit):
        def labels(key):
            if ids and key in states[ids[0]]:
                return np.asarray([states[acid][key] for acid in ids], dtype=np.float32)
            return None

        return cls(
            np.asarray([states[acid]["ego"] for acid in ids], dtype=np.float32).reshape(-1, 20),
            np.asarray(
                [states[acid]["neigh"] for acid in ids], dtype=np.float32
            ).reshape(-1, neighbor_limit, 15),
            np.asarray([states[acid]["mask"] for acid in ids], dtype=np.bool_).reshape(
                -1, neighbor_limit
            ),
            labels("navigation"),
            labels("shield_reference"),
        )


@dataclass
class PendingActions:
    ids: tuple[str, ...]
    observation: Observation
    raw: np.ndarray
    executed: np.ndarray
    shielded: np.ndarray
    modes: np.ndarray


class JointReplay:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def size(self):
        return len(self.buffer)


def populate_physics_neighbors(states, neighbor_map, traffic, horizon):
    indices = {acid: i for i, acid in enumerate(traffic.id)}
    lat, lon = np.deg2rad(traffic.lat), np.deg2rad(traffic.lon)
    track = np.deg2rad(traffic.trk)
    velocity = traffic.gs[:, None] * np.stack((np.cos(track), np.sin(track)), axis=-1)
    for acid, obs in states.items():
        rows = obs["neigh"]
        peers = [indices[neighbor[5]] for neighbor in neighbor_map[acid][:len(rows)]]
        if not peers:
            continue
        i = indices[acid]
        north = lat[peers] - lat[i]
        east = (lon[peers] - lon[i]) * np.cos((lat[peers] + lat[i]) / 2)
        offset = 6_371_000 * np.stack((north, east), axis=-1)
        delta = velocity[peers] - velocity[i]
        speed_squared = np.sum(delta**2, axis=1)
        time = np.clip(-np.sum(offset * delta, axis=1) / np.maximum(speed_squared, 1e-9), 0, horizon)
        distance = np.linalg.norm(offset + time[:, None] * delta, axis=1)
        rows[:len(peers), 12] = np.clip(np.sqrt(speed_squared) / 200, 0, 3)
        rows[:len(peers), 13] = time / horizon
        rows[:len(peers), 14] = np.clip(distance / 20_000, 0, 3)


def normalized_heading_turn(error, max_delta):
    return float(np.clip(error / max_delta, -1, 1)) if abs(error) > 2 else 0.0


def goal_heading_error(ego):
    """Return destination bearing relative to aircraft heading in degrees."""
    # AircraftStateNormalizer encodes absolute bearing at 12:14
    # and the signed heading error at 14:16.
    return np.rad2deg(np.arctan2(ego[..., 14], ego[..., 15]))


def route_correction(lat, lon, heading, route, max_delta):
    """Turn towards a point 12 km ahead of the aircraft's route projection."""
    origin = np.asarray(route[:2], dtype=float)
    scale = 111.195 * np.array([1.0, np.cos(np.radians(origin[0]))])
    segment = (np.asarray(route[2:4]) - origin) * scale
    length = np.linalg.norm(segment)
    if length < 1e-6:
        return 0.0
    position = (np.asarray([lat, lon]) - origin) * scale
    course = segment / length
    aim = course * np.clip(position @ course + 12, 0, length) - position
    if np.linalg.norm(aim) < 0.01:
        return 0.0
    desired = np.degrees(np.arctan2(aim[1], aim[0]))
    error = (desired - heading + 180) % 360 - 180
    return normalized_heading_turn(error, max_delta)


def observed_conflict(neighbors, mask):
    return ((neighbors[..., 6] > 0) & (neighbors[..., 14] < 0.25) & mask).any(axis=-1)


def on_navigation_course(ego):
    return (ego[..., 17] > 0.5) | (np.abs(goal_heading_error(ego)) <= 2.0)


def small_clear_heading(raw, modes, ego, conflicts, max_delta, deadzone):
    magnitude = np.abs(raw[..., 2]) * max_delta
    return ((modes == 3) & (magnitude > 0) & (magnitude <= deadzone)
            & ~conflicts & on_navigation_course(ego))


def secondary_altitude_shortfall(ego, neighbors, mask, altitude):
    # The public observations normalize 20,000–21,000 ft to [-1, 1].
    # A normalized altitude action is a +/- 300 ft incremental command.
    own_ft = ego[..., 3] * 500 + 20500
    peer_ft = neighbors[..., 3] * 500 + 20500
    raw_target = own_ft + altitude * 300
    clipped_target = raw_target + (raw_target.clamp(20000, 21000) - raw_target).detach()
    old_gap = own_ft.unsqueeze(-1) - peer_ft
    projected_gap = old_gap.sign() * (clipped_target.unsqueeze(-1) - peer_ft)
    # CPA columns use a 120-second horizon and a 20 km distance scale.
    new_conflict = mask & (neighbors[..., 6] == 0) & (old_gap.abs() >= 299.99)
    new_conflict = new_conflict & (neighbors[..., 13] < 0.5) & (neighbors[..., 14] < 0.1)
    required_gap = old_gap.abs().clamp_max(300)
    return ((required_gap - projected_gap) / 300).clamp_min(0).masked_fill(~new_conflict, 0)


def secondary_altitude_penalty(ego, neighbors, mask, actions):
    violation = secondary_altitude_shortfall(ego, neighbors, mask, actions[..., 1])
    count = (violation > 0).sum()
    return violation.sum() / count.clamp_min(1), count


def populate_navigation(states, traffic, routes, assignments, max_delta, teach, goal_reference=False):
    for acid, state in states.items():
        i = traffic.id2idx(acid)
        lnav = bool(traffic.swlnav[i])
        # The public normalizer deliberately leaves the ego flag unused.
        state["ego"][17] = lnav
        if not teach:
            continue
        if observed_conflict(state["neigh"], state["mask"] > 0):
            state["navigation"] = (-1, 0.0)
            continue
        if lnav:
            turn = 0.0
        elif goal_reference:
            turn = normalized_heading_turn(goal_heading_error(state["ego"]), max_delta)
        else:
            turn = route_correction(traffic.lat[i], traffic.lon[i], traffic.hdg[i],
                                    routes[assignments.get(acid, 0)], max_delta)
        state["navigation"] = (3 if turn else 0, turn)


def pack_observations(observations, device):
    batch = len(observations)
    count = max(1, max(len(obs.ego) for obs in observations))
    neighbor_shape = observations[0].neighbors.shape[1:]
    ego = np.zeros((batch, count, 20), dtype=np.float32)
    mask = np.zeros((batch, count, neighbor_shape[0]), dtype=np.bool_)
    active = np.zeros((batch, count), dtype=np.bool_)
    for index, obs in enumerate(observations):
        stop = len(obs.ego)
        ego[index, :stop] = obs.ego
        mask[index, :stop] = obs.mask
        active[index, :stop] = True

    # Omit the universally masked suffix before allocating or transferring the feature tensor.
    valid_columns = np.flatnonzero(mask.any(axis=(0, 1)))
    limit = valid_columns[-1] + 1 if valid_columns.size else min(1, neighbor_shape[0])
    neighbors = np.zeros((batch, count, limit, neighbor_shape[1]), dtype=np.float32)
    for index, obs in enumerate(observations):
        neighbors[index, :len(obs.ego)] = obs.neighbors[:, :limit]
    mask = mask[..., :limit]
    return tuple(torch.as_tensor(array, device=device) for array in (ego, neighbors, mask, active))


def pack_action_labels(observations, shape, device, field):
    labels = np.zeros((*shape, 2), dtype=np.float32)
    labels[..., 0] = -1
    for row, observation in zip(labels, observations, strict=True):
        examples = getattr(observation, field)
        if examples is not None:
            row[:len(examples)] = examples
    return torch.as_tensor(labels, device=device)


@dataclass
class LearnerBatch:
    current: tuple[torch.Tensor, ...]
    following: tuple[torch.Tensor, ...]
    action: torch.Tensor
    reward: torch.Tensor
    terminal: torch.Tensor
    navigation: torch.Tensor | None
    shield_reference: torch.Tensor | None


def pack_learner_batch(transitions, device, per_agent, navigation, shield_reference):
    current, recorded_actions, reward, following, terminal = zip(*transitions)
    current_state = pack_observations(current, device)
    next_state = pack_observations(following, device)
    shape = current_state[0].shape[:2]
    actions = np.zeros((*shape, 3), dtype=np.float32)
    for row, action in zip(actions, recorded_actions, strict=True):
        row[:len(action)] = action
    if per_agent:
        rewards = np.zeros(shape, dtype=np.float32)
        successors = np.full(shape, -1, dtype=np.int64)
        for row, link, values, slots in zip(rewards, successors, reward, terminal, strict=True):
            row[:len(values)] = values
            link[:len(slots)] = slots
        reward = torch.as_tensor(rewards, device=device)
        terminal = torch.as_tensor(successors, device=device)
    else:
        reward = torch.as_tensor(reward, device=device, dtype=torch.float32).unsqueeze(-1)
        terminal = torch.as_tensor(terminal, device=device, dtype=torch.float32).unsqueeze(-1)
    return LearnerBatch(
        current_state, next_state, torch.as_tensor(actions, device=device), reward, terminal,
        pack_action_labels(current, shape, device, "navigation") if navigation else None,
        pack_action_labels(current, shape, device, "shield_reference") if shield_reference else None,
    )


class JointCritic(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.perg = GraphAttention(23, 23, width)
        self.value = nn.Sequential(
            nn.Linear(width + 23, width),
            nn.ReLU(),
            nn.Linear(width, width // 2),
            nn.ReLU(),
            nn.Linear(width // 2, 1),
        )

    def forward(self, ego, action, active):
        node = torch.cat((ego, action), dim=-1)
        count = node.shape[1]
        not_self = ~torch.eye(count, device=node.device, dtype=torch.bool)
        adjacency = active[:, None, :] & not_self
        context = self.perg.joint_context(node, adjacency)
        features = torch.cat((node, context), dim=-1)
        team = (features * active.unsqueeze(-1)).sum(dim=1)
        team = team / active.sum(dim=1, keepdim=True).clamp_min(1)
        return self.value(team)


class PerAgentCritic(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.local = GraphAttention(20, 15, width)
        self.joint = GraphAttention(23, 23, width)
        self.value = nn.Sequential(nn.Linear(23 + 2 * width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, ego, action, alive, neighbors, mask):
        batch, count, _ = ego.shape
        node = torch.cat((ego, action), dim=-1)
        local, _ = self.local(ego.flatten(0, 1), neighbors.flatten(0, 1), mask.flatten(0, 1))
        adjacency = alive[:, None, :] & ~torch.eye(count, dtype=torch.bool, device=ego.device)
        joint = self.joint.joint_context(node, adjacency).flatten(0, 1)
        return self.value(torch.cat((node.flatten(0, 1), local, joint), dim=-1)).reshape(batch, count)


def joint_actor_actions(actor, ego, neighbors, mask):
    batch, count, _ = ego.shape
    actions, _, _ = actor(ego.flatten(0, 1), neighbors.flatten(0, 1), mask.flatten(0, 1))
    return actions.reshape(batch, count, 3)


class CentralAgent(AlignedLocalAgent):
    def __init__(self, ego_dim, neighbor_dim, hidden_dim, action_dim, device):
        self.device = device
        self.gamma = 0.99
        self.tau = 0.005
        self.action_dim = action_dim
        self.actor = SparseActor(ego_dim, neighbor_dim, hidden_dim).to(device)
        self.target_actor = deepcopy(self.actor).eval()
        self.critic = JointCritic(hidden_dim).to(device)
        self.target_critic = deepcopy(self.critic).eval()
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
        self.per_agent = False
        self.optimizer_updates = 0
        self.route_aux_weight = 0.0
        self.risk_loss_multiplier = 1.0
        self.shield_aux_weight = 0.0
        self.secondary_altitude_weight = 0.0
        self.lr_decay_updates = 0

    def enable_per_agent_critic(self):
        self.per_agent = True
        self.critic = PerAgentCritic(self.actor.shared[0].out_features).to(self.device)
        self.target_critic = deepcopy(self.critic).eval()
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)

    @torch.no_grad()
    def take_actions(self, observation):
        tensors = [
            torch.as_tensor(value, device=self.device)
            for value in (observation.ego, observation.neighbors, observation.mask)
        ]
        action, mode, _, _ = self.actor.route(*tensors)
        return action.cpu().numpy(), mode.cpu().numpy()

    def update(self, transitions):
        return self.update_batch(pack_learner_batch(
            transitions, self.device, self.per_agent, self.route_aux_weight, self.shield_aux_weight,
        ))

    def update_batch(self, batch):
        if self.lr_decay_updates:
            phase = min(self.optimizer_updates / self.lr_decay_updates, 1.0)
            scale = 0.1 + 0.45 * (1.0 + math.cos(math.pi * phase))
            for optimizer in (self.actor_optimizer, self.critic_optimizer):
                for group in optimizer.param_groups:
                    group["lr"] = optimizer.defaults["lr"] * scale
        ego, neighbors, mask, alive = batch.current
        next_ego, next_neighbors, next_mask, _ = batch.following

        def value(critic, state, actions):
            own, peers, edges, active = state
            return critic(own, actions, active, peers, edges) if self.per_agent else critic(own, actions, active)

        with torch.no_grad():
            next_action = joint_actor_actions(self.target_actor, next_ego, next_neighbors, next_mask)
            next_value = value(self.target_critic, batch.following, next_action)
            if self.per_agent:
                # Successor slots follow aircraft identity as the active set changes.
                successors = batch.terminal
                continuation = next_value.gather(1, successors.clamp_min(0)).masked_fill(successors < 0, 0)
            else:
                continuation = (1 - batch.terminal) * next_value
            target = batch.reward + self.gamma * continuation
        predicted = value(self.critic, batch.current, batch.action)
        risk_metrics = {}
        label_counts = {}
        if self.per_agent:
            # Reduce over padded slots without a data-dependent accelerator gather.
            weights = alive.to(predicted.dtype)
            if self.risk_loss_multiplier > 1:
                conflict = observed_conflict(neighbors, mask) & alive
                weights = weights * torch.where(conflict, 1.0, 1.0 / self.risk_loss_multiplier)
                label_counts["conflict_aircraft_in_batch"] = conflict.sum()
                risk_metrics["conflict_loss_weight_share"] = (weights * conflict).sum() / weights.sum()
            weights = weights / weights.sum()
            critic_loss = ((predicted - target).square() * weights).sum()
        else:
            critic_loss = F.mse_loss(predicted, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        actions, _, logits, _, experts = self.actor.route_with_experts(
            ego.flatten(0, 1), neighbors.flatten(0, 1), mask.flatten(0, 1)
        )
        critic_parameters = [parameter for parameter in self.critic.parameters() if parameter.requires_grad]
        for parameter in critic_parameters:
            parameter.requires_grad_(False)
        try:
            # Actor gradients flow through the actions. Critic parameters were updated above.
            actor_value = value(self.critic, batch.current, actions.reshape(*ego.shape[:2], 3))
        finally:
            for parameter in critic_parameters:
                parameter.requires_grad_(True)
        actor_loss = -(actor_value * weights).sum() if self.per_agent else -actor_value.mean()
        auxiliary_losses = {}
        if self.route_aux_weight:
            labels = batch.navigation.flatten(0, 1)
            mode = labels[:, 0].long()
            hold = mode == 0
            heading = mode == 3
            route_loss = F.cross_entropy(logits, mode.clamp_min(0), reduction="none")
            heading_loss = F.smooth_l1_loss(experts[:, 2], labels[:, 1], reduction="none")
            hold_count, heading_count = hold.sum(), heading.sum()
            # Early exploration quickly disables LNAV, making Hold labels comparatively rare.
            active_classes = (hold_count > 0).long() + (heading_count > 0).long()
            aux_loss = ((route_loss * hold).sum() / hold_count.clamp_min(1)
                        + (route_loss * heading).sum() / heading_count.clamp_min(1)) / active_classes.clamp_min(1)
            aux_loss = aux_loss + (heading_loss * heading).sum() / heading_count.clamp_min(1)
            actor_loss = actor_loss + self.route_aux_weight * aux_loss
            auxiliary_losses["navigation_loss"] = aux_loss
            label_counts.update(navigation_hold_labels=hold_count, navigation_heading_labels=heading_count)
        if self.shield_aux_weight:
            labels = batch.shield_reference.flatten(0, 1)
            mode = labels[:, 0].long()
            valid = mode > 0
            axis = (mode - 1).clamp_min(0)
            expert_output = experts.gather(1, axis[:, None]).squeeze(-1)
            route_loss = F.cross_entropy(logits, mode.clamp_min(0), reduction="none")
            action_loss = F.smooth_l1_loss(expert_output, labels[:, 1], reduction="none")
            count = valid.sum()
            shield_loss = ((route_loss + action_loss) * valid).sum() / count.clamp_min(1)
            actor_loss = actor_loss + self.shield_aux_weight * shield_loss
            label_counts["shield_reference_labels"] = count
            auxiliary_losses["shield_reference_loss"] = shield_loss
        if self.secondary_altitude_weight:
            secondary_loss, secondary_count = secondary_altitude_penalty(
                ego, neighbors, mask, actions.reshape(*ego.shape[:2], 3),
            )
            actor_loss = actor_loss + self.secondary_altitude_weight * secondary_loss
            auxiliary_losses["secondary_altitude_loss"] = secondary_loss
            label_counts["secondary_altitude_violating_edges"] = secondary_count
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self._soft_update(self.actor, self.target_actor)
        self._soft_update(self.critic, self.target_critic)
        metrics = {"critic_loss": critic_loss, "actor_loss": actor_loss, "target_q_mean": target.mean()}
        metrics.update(auxiliary_losses)
        metrics.update(label_counts)
        metrics.update(risk_metrics)
        diagnostics = torch.stack(tuple(value.detach() for value in metrics.values())).cpu().tolist()
        result = dict(zip(metrics, diagnostics, strict=True))
        for name in label_counts:
            result[name] = int(result[name])
        if self.lr_decay_updates:
            result["actor_learning_rate"] = self.actor_optimizer.param_groups[0]["lr"]
            result["critic_learning_rate"] = self.critic_optimizer.param_groups[0]["lr"]
        return result


class JointControl:
    """Advance the author simulator with an explicit post-action transition."""

    def __init__(self):
        import bluesky

        super().__init__()
        self.simulator = bluesky
        self.pending = None
        self.control_ticks = 0
        self.previous_modes = {}
        self.collector = None
        self.checkpoint = None
        self._reset_measurements()

    def reset(self):
        self.episode_count += 1
        self.step_count = 0
        self.num_ac_generated_total = 0
        self.win_count = 0
        self.pending = None
        self.previous_modes.clear()
        self.route_assignments.clear()
        self.assigned_levels.clear()
        self.flight_stats.clear()
        self.efficiency_history.clear()
        self.effort_history.clear()
        self.episode_outcomes.clear()
        self.safety_stats = {"los_count": 0, "nmac_count": 0, "min_sep_dist": 50.0}
        self.route_timers = [self.traffic_rng.choice(self.spawn_choices) for _ in self.routes]
        self._reset_measurements()
        if (self.cfg.mode == "train" and self.collector is None and not self.cfg.update_every_controls
                and self.replay_buffer.size() >= self.cfg.batch_size):
            self._update_agent(10)
        print(f"\n=== Episode {self.episode_count} ===", flush=True)
        self._init_log_file()
        self.simulator.stack.stack("IC DQN_3D.scn")
        if self.checkpoint is not None:
            self.checkpoint()

    def _reset_measurements(self):
        self.separation_samples = 0
        self.min_horizontal_sum = 0.0
        self.min_3d_sum = 0.0
        self.raw_cost_by_axis = np.zeros(3)
        self.executed_cost_by_axis = np.zeros(3)
        self.clipped_cost_by_axis = np.zeros(3)
        self.modes = np.zeros(4, dtype=np.int64)
        self.modes_by_conflict = np.zeros((2, 4), dtype=np.int64)
        self.clipped_cost_by_context = np.zeros((len(COST_CONTEXTS), 3))
        self.decisions_by_context = np.zeros(len(COST_CONTEXTS), dtype=np.int64)
        self.small_heading_cost_by_context = np.zeros(len(COST_CONTEXTS))
        self.shield_count = 0
        self.rejoin_after_shield = set()
        self.route_reacquisitions = 0
        self.clear_hold_rewards = 0
        self.suppressed_small_headings = 0

    def _can_rejoin_route(self, acid, neighbors):
        from plugins.case_step3_SARL import MathUtils

        bs = self.simulator
        idx = bs.traf.id2idx(acid)
        lat, lon = bs.traf.lat[idx], bs.traf.lon[idx]
        route = self.routes[self.route_assignments[acid]]
        desired = math.radians(MathUtils.calculate_bearing(lat, lon, route[2], route[3]))
        own_n = bs.traf.gs[idx] * math.cos(desired)
        own_e = bs.traf.gs[idx] * math.sin(desired)
        for neighbor in neighbors:
            peer = bs.traf.id2idx(neighbor[5])
            if abs(bs.traf.alt[idx] - bs.traf.alt[peer]) >= 300 * 0.3048:
                continue
            bearing = math.radians(MathUtils.calculate_bearing(lat, lon, neighbor[0], neighbor[1]))
            distance = 1000 * MathUtils.calculate_haversine_distance(lat, lon, neighbor[0], neighbor[1])
            north, east = distance * math.cos(bearing), distance * math.sin(bearing)
            peer_track = math.radians(bs.traf.trk[peer])
            delta_n = bs.traf.gs[peer] * math.cos(peer_track) - own_n
            delta_e = bs.traf.gs[peer] * math.sin(peer_track) - own_e
            cpa_time, _ = MathUtils.calculate_cpa(north, east, delta_n, delta_e)
            window = float(np.clip(cpa_time, 0, self.cfg.reward_params["lookahead_time"]))
            if math.hypot(north + window * delta_n, east + window * delta_e) < 5000:
                return False
        return True

    def _resume_shielded_route(self, acid, original, executed, level, neighbors):
        bs = self.simulator
        if original[2] != 0 and not self.cfg.recover_policy_route:
            self.rejoin_after_shield.discard(acid)
            return
        idx = bs.traf.id2idx(acid)
        recover_heading = self.cfg.recover_kss_route if level else self.cfg.recover_policy_route
        if recover_heading and executed[2] != 0 and bs.traf.swlnav[idx]:
            self.rejoin_after_shield.add(acid)
        if level or original[2] != 0 or acid not in self.rejoin_after_shield:
            return
        if self._can_rejoin_route(acid, neighbors):
            command = f"LNAV {acid} ON"
            bs.stack.stack(command)
            self._write_scn_log(command)
            self.rejoin_after_shield.remove(acid)
            self.route_reacquisitions += 1

    def _measure_separation(self):
        bs = self.simulator
        if bs.traf.ntraf < 2:
            return
        i, j = np.triu_indices(bs.traf.ntraf, 1)
        lat = np.deg2rad(bs.traf.lat)
        dlat = lat[i] - lat[j]
        dlon = np.deg2rad(bs.traf.lon[i] - bs.traf.lon[j])
        hav = np.sin(dlat / 2) ** 2 + np.cos(lat[i]) * np.cos(lat[j]) * np.sin(dlon / 2) ** 2
        horizontal = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))
        vertical = (bs.traf.alt[i] - bs.traf.alt[j]) / 1000.0
        self.separation_samples += 1
        self.min_horizontal_sum += float(horizontal.min())
        self.min_3d_sum += float(np.hypot(horizontal, vertical).min())

    def _remove_aircraft(self, acid, reason):
        stats = self.flight_stats.get(acid)
        super()._remove_aircraft(acid, reason)
        if self.cfg.mode == "eval" and stats is not None:
            costs = stats.get("axis_costs", np.zeros((3, 3)))
            outcome = self.episode_outcomes[-1]
            for key in ("cost", "min_sep", "extra_dist_pct"):
                outcome[key] = float(outcome[key])
            outcome["warn_frames"] = int(outcome["warn_frames"])
            outcome["raw_normalized_cost_by_axis"] = costs[0].tolist()
            outcome["executed_normalized_cost_by_axis"] = costs[1].tolist()
            outcome["clipped_command_normalized_cost_by_axis"] = costs[2].tolist()
            if "spawn_heading_offset_degrees" in stats:
                outcome["spawn_heading_offset_degrees"] = stats["spawn_heading_offset_degrees"]
                outcome["initial_lnav"] = stats.get("initial_lnav")

    def _record_episode(self):
        outcomes = [flight["result"] for flight in self.episode_outcomes]
        metrics = {
            "episode": self.episode_count,
            "aircraft": self.num_ac_generated_total,
            "arrivals": outcomes.count("GOAL"),
            "collisions": outcomes.count("COLLISION"),
            "boundary": outcomes.count("BOUNDARY"),
            "timeouts": outcomes.count("TIMEOUT"),
            "separation_samples": self.separation_samples,
            "minimum_horizontal_km_sum": self.min_horizontal_sum,
            "minimum_3d_km_sum": self.min_3d_sum,
            "raw_normalized_cost_by_axis": self.raw_cost_by_axis.tolist(),
            "executed_normalized_cost_by_axis": self.executed_cost_by_axis.tolist(),
            "clipped_command_normalized_cost_by_axis": self.clipped_cost_by_axis.tolist(),
            "mode_counts_hold_speed_altitude_heading": self.modes.tolist(),
            "shield_count": self.shield_count,
            "route_reacquisitions": self.route_reacquisitions,
        }
        if self.cfg.clear_hold_bonus:
            metrics["clear_hold_rewards"] = self.clear_hold_rewards
        if self.cfg.heading_deadzone_deg:
            metrics["suppressed_small_headings"] = self.suppressed_small_headings
        if self.cfg.mode == "eval" and self.cfg.physics_neighbors:
            metrics["mode_counts_by_observed_conflict"] = {
                "clear": self.modes_by_conflict[0].tolist(),
                "conflict": self.modes_by_conflict[1].tolist(),
            }
            metrics["clipped_command_cost_by_context"] = {
                name: {"decisions": int(self.decisions_by_context[i]),
                       "axis_costs": self.clipped_cost_by_context[i].tolist(),
                       "heading_cost_at_most_one_degree": float(self.small_heading_cost_by_context[i])}
                for i, name in enumerate(COST_CONTEXTS)
            }
        with Path("episode_metrics.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(metrics) + "\n")
        if self.cfg.mode == "eval":
            with Path("aircraft_metrics.jsonl").open("a", encoding="utf-8") as output:
                for flight in self.episode_outcomes:
                    output.write(json.dumps({"episode": self.episode_count, **flight}) + "\n")

    def _update_agent(self, round=2):
        for _ in range(round):
            self.agent.update(self.replay_buffer.sample(self.cfg.batch_size))

    def _record_transition(self, transition):
        if self.collector is None:
            self.replay_buffer.buffer.append(transition)
        else:
            self.collector.record(transition)

    def step(self):
        self.step_count += 1
        expired = self.step_count >= self.curr_max_steps
        all_spawned = self.num_ac_generated_total >= self.curr_total
        if not (expired or all_spawned):
            self._spawn_traffic()

        neighbors = self._get_neighbors_info_with_id()
        states = self._collect_gat_states(neighbors)
        self._measure_separation()
        self._update_safety_stats(states)
        last = self.pending
        previous = {acid: i for i, acid in enumerate(last.ids)} if last is not None else {}
        hold_eligible = None
        if last is not None and self.cfg.clear_hold_bonus:
            observation = last.observation
            hold_eligible = (~observed_conflict(observation.neighbors, observation.mask)
                             & on_navigation_course(observation.ego))
        rewards = {}
        removed = {}
        for acid, state in states.items():
            if acid in previous:
                i = previous[acid]
                action = last.raw[i] if self.agent.per_agent else last.executed[i]
                shield, mode = last.shielded[i], last.modes[i]
            else:
                action, shield, mode = np.zeros(3), False, 0
            reward, done, outcome = self._compute_reward_phase2(acid, action, state, shield, mode)
            if self.cfg.expert_rewards and acid in previous:
                if mode == 0:
                    reward += self.cfg.reward_weights["noop_bonus"]
                if acid in self.previous_modes and self.previous_modes[acid] != mode:
                    reward += self.cfg.reward_weights["expert_switch"]
            if hold_eligible is not None and acid in previous and mode == 0 and not shield and hold_eligible[i]:
                reward += self.cfg.clear_hold_bonus
                self.clear_hold_rewards += 1
            if state["collision_flag"] and outcome != "COLLISION":
                if outcome == "GOAL":
                    self.win_count -= 1
                    reward -= self.cfg.reward_weights["goal_arrival"]
                elif outcome == "BOUNDARY":
                    reward -= self.cfg.reward_weights["boundary"]
                done, outcome = True, "COLLISION"
            rewards[acid] = float(np.clip(reward, -500, 200))
            if done:
                removed[acid] = outcome

        self._update_flight_metrics()
        for acid, outcome in removed.items():
            self._remove_aircraft(acid, outcome)
            self.assigned_levels.pop(acid, None)
            self.rejoin_after_shield.discard(acid)

        ids = tuple(acid for acid in states if acid not in removed)
        if removed:
            neighbors = {
                acid: [neighbor[:6] for neighbor in neighbors[acid] if neighbor[5] not in removed]
                for acid in states
            }
            states = self._collect_gat_states(neighbors)
        following = Observation.collect(ids, states, self.cfg.num_intruders)
        ended = (all_spawned and not ids) or expired
        if last is not None and self.cfg.mode == "train":
            values = [rewards[acid] for acid in last.ids]
            if self.agent.per_agent:
                slots = {} if ended else {acid: i for i, acid in enumerate(ids)}
                self._record_transition(
                    (last.observation, last.raw, values, following, [slots.get(acid, -1) for acid in last.ids])
                )
            else:
                self._record_transition(
                    (last.observation, last.executed, float(np.mean(values)), following, ended)
                )
        self.control_ticks += 1
        if (self.cfg.mode == "train" and self.collector is None and self.cfg.update_every_controls
                and self.control_ticks % self.cfg.update_every_controls == 0
                and self.replay_buffer.size() >= self.cfg.batch_size):
            self._update_agent(1)
        self.pending = None
        if ended:
            if expired:
                for acid in ids:
                    self._remove_aircraft(acid, "TIMEOUT")
            self._conclude_episode()
            self._record_episode()
            self.reset()
            return
        if not ids:
            return

        raw, modes = self.agent.take_actions(following)
        executed = np.empty_like(raw)
        shielded = np.zeros(len(ids), dtype=np.bool_)
        conflicts = None
        collect_context = self.cfg.mode == "eval" and self.cfg.physics_neighbors
        if collect_context or self.cfg.heading_deadzone_deg:
            conflicts = observed_conflict(following.neighbors, following.mask)
        commands = raw
        if self.cfg.heading_deadzone_deg:
            suppress = small_clear_heading(raw, modes, following.ego, conflicts,
                                           self.cfg.max_hdg_delta, self.cfg.heading_deadzone_deg)
            if suppress.any():
                commands = raw.copy()
                commands[suppress, 2] = 0
                self.suppressed_small_headings += int(suppress.sum())
        for i, acid in enumerate(ids):
            executed[i], level = self._apply_phase2_shield(acid, commands[i], neighbors[acid])
            shielded[i] = level > 0
            if self.cfg.recover_kss_route or self.cfg.recover_policy_route:
                self._resume_shielded_route(acid, commands[i], executed[i], level, neighbors[acid])
            applied = self._apply_incremental_action(acid, executed[i])
            clipped = np.abs(applied)
            self.clipped_cost_by_axis += clipped
            if collect_context:
                traffic = self.simulator.traf
                index = traffic.id2idx(acid)
                if conflicts[i]:
                    context = 0
                elif traffic.swlnav[index]:
                    context = 1
                else:
                    route = self.routes[self.route_assignments.get(acid, 0)]
                    turn = route_correction(traffic.lat[index], traffic.lon[index], traffic.hdg[index],
                                            route, self.cfg.max_hdg_delta)
                    context = 2 if turn else 3
                self.decisions_by_context[context] += 1
                self.clipped_cost_by_context[context] += clipped
                if clipped[2] * self.cfg.max_hdg_delta <= 1:
                    self.small_heading_cost_by_context[context] += clipped[2]
            flight = self.flight_stats[acid]
            flight["fuel_proxy"] += np.linalg.norm(raw[i])
            if self.cfg.mode == "eval":
                if "axis_costs" not in flight:
                    flight["axis_costs"] = np.zeros((3, 3))
                flight["axis_costs"] += (np.abs(raw[i]), np.abs(executed[i]), clipped)
        self.raw_cost_by_axis += np.abs(raw).sum(axis=0)
        self.executed_cost_by_axis += np.abs(executed).sum(axis=0)
        self.modes += np.bincount(modes, minlength=4)
        if collect_context:
            self.modes_by_conflict += np.bincount(modes + 4 * conflicts, minlength=8).reshape(2, 4)
        self.shield_count += int(shielded.sum())
        self.previous_modes = dict(zip(last.ids, last.modes, strict=True)) if last is not None else {}
        self.pending = PendingActions(ids, following, raw, executed, shielded, modes)
        if self.step_count % 100 == 0:
            self._print_status()
