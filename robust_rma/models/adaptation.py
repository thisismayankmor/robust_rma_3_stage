"""
Adaptation Module ϕ: CNN(x_{t-k:t-1}, a_{t-k:t-1}) → ẑ_t

Estimates the latent extrinsics ẑ_t from the recent history of
observations and actions. This is what runs at deployment instead
of the privileged encoder µ.

Architecture (following RMA):
    1. Per-timestep MLP embedding: (obs, action) → 32-dim
    2. 1D-CNN across time dimension to capture temporal structure
    3. Linear projection → z_dim

Input  : history of (x_t, a_t) over k=20 steps
Output : ẑ_t (4) — estimated latent extrinsics
"""

import torch
import torch.nn as nn
import numpy as np
from collections import deque


class AdaptationModule(nn.Module):
    def __init__(
        self,
        obs_dim: int    = 11,
        action_dim: int = 3,
        z_dim: int      = 4,
        history_len: int = 20,
        embed_dim: int  = 32,
    ):
        super().__init__()
        self.obs_dim     = obs_dim
        self.action_dim  = action_dim
        self.z_dim       = z_dim
        self.history_len = history_len
        self.embed_dim   = embed_dim

        # 1. Per-timestep embedding MLP
        self.embedder = nn.Sequential(
            nn.Linear(obs_dim + action_dim, embed_dim),  # 14 → 32
            nn.ELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.ELU(),
        )

        # 2. 1D-CNN over time (input: embed_dim channels, length: history_len)
        # Following RMA: 3 conv layers
        self.cnn = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=6, stride=2),  # → 8
            nn.ELU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=4, stride=1),  # → 5
            nn.ELU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, stride=1),  # → 3
            nn.ELU(),
        )

        # Compute CNN output size dynamically
        cnn_out_dim = self._get_cnn_out_dim()

        # 3. Final projection to z_dim
        self.projector = nn.Linear(cnn_out_dim, z_dim)

        self._init_weights()

    def _get_cnn_out_dim(self):
        dummy = torch.zeros(1, self.embed_dim, self.history_len)
        out   = self.cnn(dummy)
        return int(out.numel())

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, obs_history, act_history):
        """
        Args:
            obs_history : (B, history_len, obs_dim)    — x_{t-k:t-1}
            act_history : (B, history_len, action_dim) — a_{t-k:t-1}
        Returns:
            z_hat       : (B, z_dim)
        """
        B = obs_history.shape[0]

        # Concatenate obs + action at each timestep
        x = torch.cat([obs_history, act_history], dim=-1)  # (B, k, 14)

        # Embed each timestep independently
        x = x.reshape(B * self.history_len, -1)            # (B*k, 14)
        x = self.embedder(x)                               # (B*k, 32)
        x = x.reshape(B, self.history_len, self.embed_dim) # (B, k, 32)

        # CNN expects (B, channels, length)
        x = x.permute(0, 2, 1)                            # (B, 32, k)
        x = self.cnn(x)                                    # (B, 32, *)
        x = x.reshape(B, -1)                              # (B, cnn_out)

        z_hat = self.projector(x)                          # (B, z_dim)
        return z_hat

    def estimate(self, obs_buf: np.ndarray, act_buf: np.ndarray) -> np.ndarray:
        """
        Convenience wrapper for single-sample inference at deployment.
        Args:
            obs_buf : (history_len, obs_dim)
            act_buf : (history_len, action_dim)
        Returns:
            z_hat   : (z_dim,) numpy array
        """
        device = next(self.parameters()).device
        with torch.no_grad():
            o = torch.FloatTensor(obs_buf).unsqueeze(0).to(device)
            a = torch.FloatTensor(act_buf).unsqueeze(0).to(device)
            z = self.forward(o, a)
        return z.squeeze(0).cpu().numpy()


class HistoryBuffer:
    """
    Maintains a rolling buffer of (obs, action) history for the
    adaptation module. Initialises with zeros.
    """
    def __init__(self, history_len: int, obs_dim: int, action_dim: int):
        self.history_len = history_len
        self.obs_dim     = obs_dim
        self.action_dim  = action_dim
        self.reset()

    def reset(self):
        self.obs_buf = np.zeros((self.history_len, self.obs_dim),    dtype=np.float32)
        self.act_buf = np.zeros((self.history_len, self.action_dim), dtype=np.float32)

    def push(self, obs: np.ndarray, action: np.ndarray):
        """Shift buffer left and append new (obs, action)."""
        self.obs_buf = np.roll(self.obs_buf, -1, axis=0)
        self.act_buf = np.roll(self.act_buf, -1, axis=0)
        self.obs_buf[-1] = obs
        self.act_buf[-1] = action

    def get(self):
        return self.obs_buf.copy(), self.act_buf.copy()
