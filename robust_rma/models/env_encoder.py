"""
Environment Factor Encoder µ: MLP(e_t) → z_t

Encodes the privileged environment factor vector into a low-dimensional
latent extrinsics vector. Only available during training (not deployment).

Input  : e_t (3) — normalised [friction, mass_scale, damping_scale]
Output : z_t (4) — latent environment representation
"""

import torch
import torch.nn as nn
import numpy as np


class EnvEncoder(nn.Module):
    def __init__(
        self,
        e_dim: int = 3,
        z_dim: int = 4,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.e_dim = e_dim
        self.z_dim = z_dim

        self.net = nn.Sequential(
            nn.Linear(e_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, z_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, e_t):
        """
        Args:
            e_t : (B, 3) normalised env factors
        Returns:
            z_t : (B, 4) latent extrinsics
        """
        return self.net(e_t)

    def encode(self, e_t_np: np.ndarray) -> np.ndarray:
        """Convenience wrapper: numpy in, numpy out."""
        device = next(self.parameters()).device
        with torch.no_grad():
            e = torch.FloatTensor(e_t_np).to(device)
            if e.dim() == 1:
                e = e.unsqueeze(0)
            z = self.forward(e)
        return z.squeeze(0).cpu().numpy()
