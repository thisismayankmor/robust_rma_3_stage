"""
Decoder ϕ_dec: ẑ_t → ê_t  (baseline: linear MLP)

Maps the latent extrinsics estimate back to physical parameter space.
Used to construct Ê_τ for robust PPO training.

Option 1 (implemented here): returns a specific vector — simplest baseline.
Option 3 (conformal):        returns a prediction interval — added later.

---

Adversary π_adv: MLP(o_t) → δ_t

Adds action-space noise to destabilise the base policy.
Trained to minimise the base policy's reward (minimax objective).

Reward for adversary:
    r_adv = -r_t - λ * ||δ_t||²
    (negative task reward, penalised for large perturbations)
"""

import torch
import torch.nn as nn
import numpy as np


# -----------------------------------------------------------------------
# Decoder
# -----------------------------------------------------------------------

class Decoder(nn.Module):
    """
    Baseline decoder: ẑ_t → ê_t (a single vector in e-space).

    Input  : ẑ_t (z_dim = 4)
    Output : ê_t (e_dim = 3) — predicted normalised env factors
    """
    def __init__(self, z_dim: int = 4, e_dim: int = 3, hidden_dim: int = 64):
        super().__init__()
        self.z_dim = z_dim
        self.e_dim = e_dim

        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, e_dim),
            nn.Tanh(),   # outputs in [-1, 1] matching normalised e_t range
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, z_hat):
        """
        Args:
            z_hat : (B, z_dim)
        Returns:
            e_hat : (B, e_dim) — predicted normalised env factors
        """
        return self.net(z_hat)

    def decode(self, z_hat_np: np.ndarray) -> np.ndarray:
        """Numpy convenience wrapper."""
        device = next(self.parameters()).device
        with torch.no_grad():
            z = torch.FloatTensor(z_hat_np).to(device)
            if z.dim() == 1:
                z = z.unsqueeze(0)
            e = self.forward(z)
        return e.squeeze(0).cpu().numpy()


# -----------------------------------------------------------------------
# Adversary
# -----------------------------------------------------------------------

class Adversary(nn.Module):
    """
    Adversary π_adv: MLP(o_t) → δ_t

    Outputs additive action noise δ_t constrained to [-ε, ε].
    Trained to minimise base policy return (maximise instability).

    Input  : o_t = x_t (11) — current observation only (simplest option)
    Output : δ_t (3)        — action perturbation
    """
    def __init__(
        self,
        obs_dim: int    = 11,
        action_dim: int = 3,
        hidden_dim: int = 64,
        epsilon: float  = 0.1,   # max perturbation magnitude
    ):
        super().__init__()
        self.obs_dim    = obs_dim
        self.action_dim = action_dim
        self.epsilon    = epsilon

        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),   # output in [-1, 1], scaled by epsilon below
        )

        # Separate log_std for stochastic adversary
        self.log_std = nn.Parameter(torch.full((action_dim,), -2.0))

        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.net[-2].weight, gain=0.01)

    def forward(self, obs):
        """
        Args:
            obs  : (B, obs_dim)
        Returns:
            mean : (B, action_dim) — perturbation mean, scaled to [-ε, ε]
            std  : (B, action_dim)
        """
        mean = self.net(obs) * self.epsilon
        std  = self.log_std.exp().expand_as(mean)
        return mean, std

    def get_perturbation(self, obs, deterministic=False):
        """
        Sample perturbation δ_t and return (delta, log_prob).
        """
        device = next(self.parameters()).device
        if isinstance(obs, np.ndarray):
            obs = torch.FloatTensor(obs).unsqueeze(0).to(device)

        mean, std = self.forward(obs)
        dist      = torch.distributions.Normal(mean, std)
        delta     = mean if deterministic else dist.rsample()

        # Hard clip to [-ε, ε]
        delta    = delta.clamp(-self.epsilon, self.epsilon)
        log_prob = dist.log_prob(delta).sum(-1, keepdim=True)

        return delta.squeeze(0), log_prob.squeeze(0)
