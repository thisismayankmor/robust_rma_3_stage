"""
Base Policy π: MLP(x_t, a_{t-1}, z_t) → a_t

Input  : [x_t (11) | a_{t-1} (3) | z_t (4)] = 18 dim
Output : a_t (3) — desired joint positions
"""

import torch
import torch.nn as nn
import numpy as np


class BasePolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int = 11,
        action_dim: int = 3,
        z_dim: int = 4,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.obs_dim    = obs_dim
        self.action_dim = action_dim
        self.z_dim      = z_dim

        input_dim = obs_dim + action_dim + z_dim  # 18

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, action_dim),
        )

        # Separate log_std for PPO (not input-dependent)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        # Smaller gain for output layer
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)

    def forward(self, obs, prev_action, z):
        """
        Args:
            obs         : (B, 11)
            prev_action : (B, 3)
            z           : (B, 4)
        Returns:
            mean        : (B, 3)
            std         : (B, 3)
        """
        x = torch.cat([obs, prev_action, z], dim=-1)
        mean = self.net(x)
        std  = self.log_std.exp().expand_as(mean)
        return mean, std

    def get_action(self, obs, prev_action, z, deterministic=False):
        """
        Sample action and return (action, log_prob).
        Inputs can be numpy arrays — will convert internally.
        """
        device = next(self.parameters()).device

        if isinstance(obs, np.ndarray):
            obs         = torch.FloatTensor(obs).unsqueeze(0).to(device)
            prev_action = torch.FloatTensor(prev_action).unsqueeze(0).to(device)
            z           = torch.FloatTensor(z).unsqueeze(0).to(device)

        mean, std = self.forward(obs, prev_action, z)
        dist      = torch.distributions.Normal(mean, std)

        action   = mean if deterministic else dist.rsample()
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)

        return action.squeeze(0), log_prob.squeeze(0)
