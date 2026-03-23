"""
Phase 1 PPO Training: jointly trains base policy π and env encoder µ.

At each step:
    z_t = µ(e_t)                        — privileged encoding
    a_t = π(x_t, a_{t-1}, z_t)         — policy action

Uses Generalised Advantage Estimation (GAE) and clipped PPO objective.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
import imageio
from typing import List

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import BasePolicy, EnvEncoder
from envs.hopper_env import make_train_env, RandomizedHopperEnv


# -----------------------------------------------------------------------
# Rollout Buffer
# -----------------------------------------------------------------------

class RolloutBuffer:
    """Stores one iteration of experience for PPO update."""

    def __init__(self, n_envs, n_steps, obs_dim, action_dim, z_dim, device):
        self.n_envs     = n_envs
        self.n_steps    = n_steps
        self.device     = device

        self.obs        = np.zeros((n_steps, n_envs, obs_dim),    dtype=np.float32)
        self.actions    = np.zeros((n_steps, n_envs, action_dim), dtype=np.float32)
        self.prev_acts  = np.zeros((n_steps, n_envs, action_dim), dtype=np.float32)
        self.z_vals     = np.zeros((n_steps, n_envs, z_dim),      dtype=np.float32)
        self.e_vals     = np.zeros((n_steps, n_envs, 3),          dtype=np.float32)
        self.rewards    = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.dones      = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.log_probs  = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.values     = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.advantages = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.returns    = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.ptr        = 0

    def store(self, step, obs, actions, prev_acts, z_vals, e_vals,
              rewards, dones, log_probs, values):
        self.obs[step]       = obs
        self.actions[step]   = actions
        self.prev_acts[step] = prev_acts
        self.z_vals[step]    = z_vals
        self.e_vals[step]    = e_vals
        self.rewards[step]   = rewards
        self.dones[step]     = dones
        self.log_probs[step] = log_probs
        self.values[step]    = values

    def compute_gae(self, last_values, last_dones, gamma=0.998, lam=0.95):
        """Compute GAE advantages and returns."""
        last_gae = 0.0
        for t in reversed(range(self.n_steps)):
            next_val  = last_values if t == self.n_steps - 1 else self.values[t + 1]
            next_done = last_dones  if t == self.n_steps - 1 else self.dones[t + 1]
            delta     = (self.rewards[t]
                         + gamma * next_val * (1 - next_done)
                         - self.values[t])
            last_gae  = delta + gamma * lam * (1 - next_done) * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values

    def get_tensors(self, device):
        """Flatten and return all data as tensors."""
        def t(x): return torch.FloatTensor(x.reshape(-1, *x.shape[2:])).to(device)
        def t1(x): return torch.FloatTensor(x.reshape(-1)).to(device)
        return {
            "obs":       t(self.obs),
            "actions":   t(self.actions),
            "prev_acts": t(self.prev_acts),
            "z_vals":    t(self.z_vals),
            "e_vals":    t(self.e_vals),
            "log_probs": t1(self.log_probs),
            "values":    t1(self.values),
            "advantages":t1(self.advantages),
            "returns":   t1(self.returns),
        }


# -----------------------------------------------------------------------
# Value Network (Critic)
# -----------------------------------------------------------------------

class ValueNet(nn.Module):
    def __init__(self, obs_dim=11, action_dim=3, z_dim=4, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim + z_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)

    def forward(self, obs, prev_action, z):
        x = torch.cat([obs, prev_action, z], dim=-1)
        return self.net(x).squeeze(-1)


# -----------------------------------------------------------------------
# Phase 1 Trainer
# -----------------------------------------------------------------------

class Phase1Trainer:
    def __init__(self, config: dict):
        self.cfg    = config
        self.device = torch.device(config["device"])

        # --- Models ---
        self.policy  = BasePolicy(
            obs_dim    = config["obs_dim"],
            action_dim = config["action_dim"],
            z_dim      = config["z_dim"],
            hidden_dim = config["hidden_dim"],
        ).to(self.device)

        self.encoder = EnvEncoder(
            e_dim      = config["e_dim"],
            z_dim      = config["z_dim"],
        ).to(self.device)

        self.critic  = ValueNet(
            obs_dim    = config["obs_dim"],
            action_dim = config["action_dim"],
            z_dim      = config["z_dim"],
            hidden_dim = config["hidden_dim"],
        ).to(self.device)

        # --- Optimiser (π + µ + critic jointly) ---
        all_params = (list(self.policy.parameters())
                    + list(self.encoder.parameters())
                    + list(self.critic.parameters()))
        self.optimiser = optim.Adam(all_params, lr=config["lr"])

        # --- Environments ---
        self.envs = [make_train_env(seed=i) for i in range(config["n_envs"])]

        # --- Logging ---
        os.makedirs(config["save_dir"], exist_ok=True)
        wandb.init(
            project=config["wandb_project"],
            name=config["wandb_run_name"],
            config=config,
            reinit=True,
        )

        # Penalty curriculum multiplier (starts small, grows)
        self.penalty_coef = config["penalty_coef_start"]

        print(f"Phase 1 trainer ready on {self.device}")
        print(f"  Policy params  : {sum(p.numel() for p in self.policy.parameters()):,}")
        print(f"  Encoder params : {sum(p.numel() for p in self.encoder.parameters()):,}")
        print(f"  Critic params  : {sum(p.numel() for p in self.critic.parameters()):,}")

    # ------------------------------------------------------------------
    # Rollout collection
    # ------------------------------------------------------------------

    def collect_rollouts(self):
        cfg     = self.cfg
        n_envs  = cfg["n_envs"]
        n_steps = cfg["n_steps"]

        buf = RolloutBuffer(n_envs, n_steps,
                            cfg["obs_dim"], cfg["action_dim"],
                            cfg["z_dim"], self.device)

        obs_np      = np.zeros((n_envs, cfg["obs_dim"]),    dtype=np.float32)
        prev_act_np = np.zeros((n_envs, cfg["action_dim"]), dtype=np.float32)
        e_np        = np.zeros((n_envs, cfg["e_dim"]),      dtype=np.float32)

        # Reset all envs
        for i, env in enumerate(self.envs):
            o, _ = env.reset()
            obs_np[i]  = o
            e_np[i]    = env.e_t

        episode_rewards = [0.0] * n_envs
        ep_reward_log   = []

        self.policy.eval()
        self.encoder.eval()
        self.critic.eval()

        with torch.no_grad():
            for step in range(n_steps):
                obs_t     = torch.FloatTensor(obs_np).to(self.device)
                prev_t    = torch.FloatTensor(prev_act_np).to(self.device)
                e_t       = torch.FloatTensor(e_np).to(self.device)

                z_t       = self.encoder(e_t)                        # (N, z_dim)
                mean, std = self.policy(obs_t, prev_t, z_t)
                dist      = torch.distributions.Normal(mean, std)
                actions   = dist.sample()                            # (N, act_dim)
                log_probs = dist.log_prob(actions).sum(-1)           # (N,)
                values    = self.critic(obs_t, prev_t, z_t)         # (N,)

                actions_np = actions.cpu().numpy()
                z_np       = z_t.cpu().numpy()

                # Step all envs
                new_obs_np  = np.zeros_like(obs_np)
                new_e_np    = np.zeros_like(e_np)
                rewards_np  = np.zeros(n_envs, dtype=np.float32)
                dones_np    = np.zeros(n_envs, dtype=np.float32)

                for i, env in enumerate(self.envs):
                    o, r, term, trunc, info = env.step(actions_np[i])
                    done = term or trunc
                    new_obs_np[i] = o
                    new_e_np[i]   = env.e_t
                    rewards_np[i] = r
                    dones_np[i]   = float(done)
                    episode_rewards[i] += r
                    if done:
                        ep_reward_log.append(episode_rewards[i])
                        episode_rewards[i] = 0.0
                        o, _ = env.reset()
                        new_obs_np[i] = o
                        new_e_np[i]   = env.e_t

                buf.store(step, obs_np, actions_np, prev_act_np,
                          z_np, e_np, rewards_np, dones_np,
                          log_probs.cpu().numpy(), values.cpu().numpy())

                obs_np      = new_obs_np
                prev_act_np = actions_np
                e_np        = new_e_np

            # Bootstrap last values
            obs_t  = torch.FloatTensor(obs_np).to(self.device)
            prev_t = torch.FloatTensor(prev_act_np).to(self.device)
            e_t    = torch.FloatTensor(e_np).to(self.device)
            z_t    = self.encoder(e_t)
            last_v = self.critic(obs_t, prev_t, z_t).cpu().numpy()
            last_d = dones_np

        buf.compute_gae(last_v, last_d,
                        gamma=cfg["gamma"], lam=cfg["lam"])

        return buf, ep_reward_log

    # ------------------------------------------------------------------
    # PPO Update
    # ------------------------------------------------------------------

    def ppo_update(self, buf):
        cfg  = self.cfg
        data = buf.get_tensors(self.device)

        obs       = data["obs"]
        prev_acts = data["prev_acts"]
        e_vals    = data["e_vals"]
        actions   = data["actions"]
        old_lp    = data["log_probs"]
        old_vals  = data["values"]
        advs      = data["advantages"]
        returns   = data["returns"]

        # Normalise advantages
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        total_size  = obs.shape[0]
        mini_batch  = cfg["mini_batch"]
        n_epochs    = cfg["n_epochs"]

        pg_losses, v_losses, ent_losses = [], [], []

        self.policy.train()
        self.encoder.train()
        self.critic.train()

        for _ in range(n_epochs):
            indices = torch.randperm(total_size)
            for start in range(0, total_size, mini_batch):
                idx = indices[start:start + mini_batch]

                o   = obs[idx];       pa  = prev_acts[idx]
                e   = e_vals[idx];    a   = actions[idx]
                olp = old_lp[idx];    ov  = old_vals[idx]
                adv = advs[idx];      ret = returns[idx]

                z         = self.encoder(e)
                mean, std = self.policy(o, pa, z)
                dist      = torch.distributions.Normal(mean, std)
                new_lp    = dist.log_prob(a).sum(-1)
                entropy   = dist.entropy().sum(-1).mean()

                # PPO clipped policy loss
                ratio     = (new_lp - olp).exp()
                pg1       = ratio * adv
                pg2       = ratio.clamp(1 - cfg["clip_eps"],
                                        1 + cfg["clip_eps"]) * adv
                pg_loss   = -torch.min(pg1, pg2).mean()

                # Value loss with clipping
                new_vals  = self.critic(o, pa, z)
                v_clipped = ov + (new_vals - ov).clamp(-cfg["clip_eps"],
                                                         cfg["clip_eps"])
                v_loss    = torch.max((new_vals - ret).pow(2),
                                      (v_clipped - ret).pow(2)).mean() * 0.5

                loss = pg_loss + cfg["vf_coef"] * v_loss - cfg["ent_coef"] * entropy

                self.optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.policy.parameters()) +
                    list(self.encoder.parameters()) +
                    list(self.critic.parameters()),
                    cfg["max_grad_norm"]
                )
                self.optimiser.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                ent_losses.append(entropy.item())

        return np.mean(pg_losses), np.mean(v_losses), np.mean(ent_losses)

    # ------------------------------------------------------------------
    # Video rendering
    # ------------------------------------------------------------------

    def render_episode(self, max_steps: int = 500) -> list:
        """
        Run one deterministic episode with rendering.
        Returns list of RGB frames.
        """
        import gymnasium as gym
        render_env = gym.make("Hopper-v5", render_mode="rgb_array")

        # Randomise params to match training distribution
        from envs.hopper_env import RandomizedHopperEnv, TRAIN_RANGES
        render_env = RandomizedHopperEnv.__new__(RandomizedHopperEnv)
        render_env.__init__(param_ranges=TRAIN_RANGES)
        # Swap to rgb_array render mode
        render_env = gym.make("Hopper-v5", render_mode="rgb_array")

        obs, _ = render_env.reset()
        prev_action = np.zeros(self.cfg["action_dim"], dtype=np.float32)

        # Use a fixed e_t for rendering (middle of training range)
        e_fixed = np.zeros(self.cfg["e_dim"], dtype=np.float32)
        e_t = torch.FloatTensor(e_fixed).unsqueeze(0).to(self.device)

        frames = []
        self.policy.eval()
        self.encoder.eval()

        with torch.no_grad():
            for _ in range(max_steps):
                frame = render_env.render()
                if frame is not None:
                    frames.append(frame)

                obs_t  = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                prev_t = torch.FloatTensor(prev_action).unsqueeze(0).to(self.device)
                z_t    = self.encoder(e_t)

                action, _ = self.policy.get_action(obs_t, prev_t, z_t,
                                                    deterministic=True)
                action_np  = action.detach().cpu().numpy()
                obs, _, term, trunc, _ = render_env.step(action_np)
                prev_action = action_np

                if term or trunc:
                    break

        render_env.close()
        return frames

    def log_video(self, itr: int):
        """Render one episode and upload to wandb."""
        frames = self.render_episode()
        if not frames:
            return
        # Save as temp mp4 then log
        os.makedirs("tmp_videos", exist_ok=True)
        path = f"tmp_videos/hopper_iter_{itr}.mp4"
        imageio.mimsave(path, frames, fps=50)
        wandb.log({"video/hopper": wandb.Video(path, fps=50, format="mp4"),
                   "iteration": itr})
        print(f"  video logged to wandb ({len(frames)} frames)")

    def train(self):
        cfg          = self.cfg
        best_reward  = -np.inf
        t_start      = time.time()

        print(f"\nStarting Phase 1 training for {cfg['n_iterations']} iterations")
        print(f"  {cfg['n_envs']} envs × {cfg['n_steps']} steps = "
              f"{cfg['n_envs'] * cfg['n_steps']:,} samples/iter\n")

        for itr in range(cfg["n_iterations"]):

            # Collect rollouts
            buf, ep_rewards = self.collect_rollouts()

            # PPO update
            pg_loss, v_loss, entropy = self.ppo_update(buf)

            # Curriculum: slowly increase penalty coefficient
            self.penalty_coef = min(
                self.penalty_coef * cfg["penalty_coef_grow"],
                cfg["penalty_coef_max"]
            )

            # Logging
            mean_reward = np.mean(ep_rewards) if ep_rewards else float("nan")
            elapsed     = time.time() - t_start

            wandb.log({
                "train/mean_episode_reward": mean_reward,
                "train/pg_loss":             pg_loss,
                "train/v_loss":              v_loss,
                "train/entropy":             entropy,
                "train/penalty_coef":        self.penalty_coef,
                "iteration":                 itr,
            })

            if (itr + 1) % cfg["log_every"] == 0:
                print(f"  [{itr+1:4d}/{cfg['n_iterations']}] "
                      f"reward={mean_reward:7.2f} | "
                      f"pg={pg_loss:.4f} | "
                      f"v={v_loss:.4f} | "
                      f"ent={entropy:.4f} | "
                      f"t={elapsed:.0f}s")

            if (itr + 1) % cfg["video_every"] == 0:
                self.log_video(itr + 1)

            # Save best checkpoint
            if mean_reward > best_reward and ep_rewards:
                best_reward = mean_reward
                self.save_checkpoint("best")

            # Save periodic checkpoint
            if (itr + 1) % cfg["save_every"] == 0:
                self.save_checkpoint(f"iter_{itr+1}")

        self.save_checkpoint("final")
        print(f"\nPhase 1 complete. Best reward: {best_reward:.2f}")
        return self.policy, self.encoder

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save_checkpoint(self, tag: str):
        path = os.path.join(self.cfg["save_dir"], f"phase1_{tag}.pt")
        torch.save({
            "policy":   self.policy.state_dict(),
            "encoder":  self.encoder.state_dict(),
            "critic":   self.critic.state_dict(),
            "config":   self.cfg,
        }, path)

    @classmethod
    def load_checkpoint(cls, path: str, device: str = "mps"):
        ckpt   = torch.load(path, map_location=device)
        cfg    = ckpt["config"]
        cfg["device"] = device
        trainer = cls(cfg)
        trainer.policy.load_state_dict(ckpt["policy"])
        trainer.encoder.load_state_dict(ckpt["encoder"])
        trainer.critic.load_state_dict(ckpt["critic"])
        print(f"Loaded Phase 1 checkpoint from {path}")
        return trainer


# -----------------------------------------------------------------------
# Default config
# -----------------------------------------------------------------------

DEFAULT_CONFIG = {
    # Architecture
    "obs_dim":    11,
    "action_dim": 3,
    "z_dim":      4,
    "e_dim":      3,
    "hidden_dim": 128,

    # Training
    "n_envs":       16,
    "n_steps":      512,
    "n_iterations": 500,
    "n_epochs":     4,
    "mini_batch":   256,
    "lr":           3e-4,
    "gamma":        0.998,
    "lam":          0.95,
    "clip_eps":     0.2,
    "vf_coef":      0.5,
    "ent_coef":     0.01,
    "max_grad_norm":0.5,

    # Penalty curriculum
    "penalty_coef_start": 0.03,
    "penalty_coef_grow":  1.003,
    "penalty_coef_max":   1.0,

    # Logging
    "log_every":       10,
    "video_every":     50,
    "save_every":      100,
    "save_dir":        "checkpoints",
    "wandb_project":   "robust-rma",
    "wandb_run_name":  "phase1-hopper-with-video",
    "device":          "mps" if torch.backends.mps.is_available() else "cpu",
}


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------

if __name__ == "__main__":
    trainer = Phase1Trainer(DEFAULT_CONFIG)
    policy, encoder = trainer.train()
