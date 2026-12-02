"""Paper-aligned local policy components used with the public BlueSky simulator."""

import torch
from torch import nn
from torch.nn import functional as F

from plugins.Multi_Agent.GAT_DDPG import GAT_DDPG, GAT_Critic


class GraphAttention(nn.Module):
    def __init__(self, ego_dim, neighbor_dim, width, heads=4):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.ego = nn.Linear(ego_dim, width)
        self.neighbor = nn.Linear(neighbor_dim, width)
        self.ego_scores = nn.Parameter(torch.empty(heads, self.head_width))
        self.neighbor_scores = nn.Parameter(torch.empty(heads, self.head_width))
        nn.init.xavier_uniform_(self.ego_scores)
        nn.init.xavier_uniform_(self.neighbor_scores)

    def forward(self, ego, neighbors, mask):
        batch, count, _ = neighbors.shape
        query = self.ego(ego).reshape(batch, self.heads, self.head_width)
        values = self.neighbor(neighbors).reshape(batch, count, self.heads, self.head_width)
        logits = F.leaky_relu(
            (query * self.ego_scores).sum(-1).unsqueeze(1)
            + (values * self.neighbor_scores).sum(-1),
            negative_slope=0.2,
        )
        weights = self._masked_weights(logits, mask)
        context = (weights.unsqueeze(-1) * values).sum(dim=1).flatten(1)
        return context, weights

    @staticmethod
    def _masked_weights(logits, mask):
        valid = mask.bool().unsqueeze(-1)
        logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
        return logits.softmax(dim=-2).masked_fill(~valid, 0)

    def joint_context(self, nodes, adjacency):
        # All aircraft attend to the same projected peers within a joint state.
        batch, count, _ = nodes.shape
        queries = self.ego(nodes).reshape(batch, count, self.heads, self.head_width)
        values = self.neighbor(nodes).reshape(batch, count, self.heads, self.head_width)
        own_scores = (queries * self.ego_scores).sum(dim=-1)
        peer_scores = (values * self.neighbor_scores).sum(dim=-1)
        logits = F.leaky_relu(own_scores.unsqueeze(2) + peer_scores.unsqueeze(1), negative_slope=0.2)
        weights = self._masked_weights(logits, adjacency)
        context = weights.permute(0, 3, 1, 2) @ values.transpose(1, 2)
        return context.transpose(1, 2).flatten(2)


class SparseActor(nn.Module):
    def __init__(self, ego_dim, neighbor_dim, width):
        super().__init__()
        self.gat = GraphAttention(ego_dim, neighbor_dim, width)
        self.shared = nn.Sequential(nn.Linear(ego_dim + width, width), nn.ReLU())
        self.router = nn.Linear(width, 4)
        self.speed = nn.Linear(width, 1)
        self.altitude = nn.Linear(width, 3)
        self.heading = nn.Linear(width, 1)
        self.register_buffer("flight_levels", torch.tensor([-1.0, 0.0, 1.0]))
        self.temperature = 1.0
        self.sample_eval_modes = False

    def route(self, ego, neighbors, mask):
        return self.route_with_experts(ego, neighbors, mask)[:4]

    def route_with_experts(self, ego, neighbors, mask):
        context, attention = self.gat(ego, neighbors, mask)
        shared = self.shared(torch.cat((ego, context), dim=-1))
        logits = self.router(shared)
        if self.training or self.sample_eval_modes:
            gate = F.gumbel_softmax(logits, tau=self.temperature, hard=True, dim=-1)
        else:
            gate = F.one_hot(logits.argmax(-1), num_classes=4).to(logits.dtype)
        altitude = (self.altitude(shared).softmax(dim=-1) * self.flight_levels).sum(-1)
        experts = torch.stack(
            (self.speed(shared).tanh().squeeze(-1), altitude,
             self.heading(shared).tanh().squeeze(-1)), dim=-1
        )
        return gate[..., 1:] * experts, gate.argmax(-1), logits, attention, experts

    def forward(self, ego, neighbors, mask, hard=True):
        action, _, logits, attention = self.route(ego, neighbors, mask)
        return action, logits, attention


class AlignedLocalAgent(GAT_DDPG):
    """Retain the public local critic update until the joint replay is available."""

    def __init__(self, ego_dim, neighbor_dim, hidden_dim, action_dim, device):
        self.device = device
        self.gamma = 0.99
        self.tau = 0.005
        self.action_dim = action_dim
        self.actor = SparseActor(ego_dim, neighbor_dim, hidden_dim).to(device)
        self.target_actor = SparseActor(ego_dim, neighbor_dim, hidden_dim).to(device)
        self.critic = GAT_Critic(ego_dim, neighbor_dim, hidden_dim, action_dim)
        self.critic.gat = GraphAttention(ego_dim, neighbor_dim, hidden_dim)
        self.critic.to(device)
        self.target_critic = GAT_Critic(ego_dim, neighbor_dim, hidden_dim, action_dim)
        self.target_critic.gat = GraphAttention(ego_dim, neighbor_dim, hidden_dim)
        self.target_critic.to(device)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_actor.eval()
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)

    def take_action(self, ego, neighbors, mask, noise_sigma=0.0):
        # Gumbel exploration already samples the mode. Log that same mode and
        # preserve its sparse action rather than masking with clean logits.
        tensors = [
            torch.as_tensor(value, device=self.device, dtype=torch.float32).unsqueeze(0)
            for value in (ego, neighbors, mask)
        ]
        with torch.no_grad():
            action, mode, _, _ = self.actor.route(*tensors)
        return action[0].cpu().numpy(), int(mode.item())


def apply_sparse_commands(controller, traffic, command_stack, acid, action):
    """A zero action leaves the autopilot's selected modes and targets intact."""
    idx = traffic.id2idx(acid)
    cfg = controller.cfg
    targets = (
        ("SPD", action[0], traffic.cas[idx] * 1.9439, cfg.max_speed_delta, cfg.limits["speed"]),
        ("ALT", action[1], traffic.alt[idx] * 3.28084, cfg.max_alt_delta, cfg.limits["alt"]),
        ("HDG", action[2], traffic.hdg[idx], cfg.max_hdg_delta, None),
    )
    applied = [0.0, 0.0, 0.0]
    for index, (name, change, current, scale, bounds) in enumerate(targets):
        if change == 0:
            continue
        target = current + change * scale
        if bounds is None:
            target %= 360
            applied[index] = float(change)
        else:
            target = max(bounds[0], min(bounds[1], target))
            applied[index] = float((target - current) / scale)
        command = f"{name} {acid} {target:.6f}"
        command_stack.stack(command)
        controller._write_scn_log(command)
    return applied
