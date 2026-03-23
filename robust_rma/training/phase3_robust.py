"""
Phase 3: Adversarial Robust PPO Training.

Freeze ϕ from Phase 2. Train π (robustly) and π_adv (adversary) jointly.

At each step:
    ẑ_t   = ϕ(x_{t-k:t-1}, a_{t-k:t-1})   — frozen adaptation
    a_t   = π(x_t, a_{t-1}, ẑ_t)           — base policy action
    δ_t   ~ π_adv(x_t)                      — adversarial perturbation
    ã_t   = clip(a_t + δ_t)                 — perturbed action sent to env

Minimax objective:
    π     maximises J (task reward)
    π_adv minimises J (destabilise π), penalised for large ||δ||

Lazy adversary updates: π_adv only updates every N_adv iterations
to avoid instability from joint simultaneous training.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
import imageio

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import BasePolicy, EnvEncoder, AdaptationModule, HistoryBuffer, Adversary
from envs.hopper_env import make_train_env


# -----------------------------------------------------------------------
# Rollout Buffer (extended for adversarial training)
# -----------------------------------------------------------------------

class AdversarialRolloutBuffer:
    def __init__(self, n_envs, n_steps, obs_dim, action_dim, z_dim, device):
        self.n_envs    = n_envs
        self.n_steps   = n_steps
        self.device    = device

        # Policy (π) data
        self.obs        = np.zeros((n_steps, n_envs, obs_dim),    dtype=np.float32)
        self.actions    = np.zeros((n_steps, n_envs, action_dim), dtype=np.float32)
        self.prev_acts  = np.zeros((n_steps, n_envs, action_dim), dtype=np.float32)
        self.z_hats     = np.zeros((n_steps, n_envs, z_dim),      dtype=np.float32)
        self.log_probs  = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.values     = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.rewards    = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.dones      = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.advantages = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.returns    = np.zeros((n_steps, n_envs),             dtype=np.float32)

        # Adversary (π_adv) data
        self.deltas         = np.zeros((n_steps, n_envs, action_dim), dtype=np.float32)
        self.adv_log_probs  = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.adv_rewards    = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.adv_advantages = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.adv_returns    = np.zeros((n_steps, n_envs),             dtype=np.float32)
        self.adv_values     = np.zeros((n_steps, n_envs),             dtype=np.float32)

    def store(self, step, obs, actions, prev_acts, z_hats,
              log_probs, values, rewards, dones,
              deltas, adv_log_probs, adv_rewards, adv_values):
        self.obs[step]        = obs
        self.actions[step]    = actions
        self.prev_acts[step]  = prev_acts
        self.z_hats[step]     = z_hats
        self.log_probs[step]  = log_probs
        self.values[step]     = values
        self.rewards[step]    = rewards
        self.dones[step]      = dones
        self.deltas[step]         = deltas
        self.adv_log_probs[step]  = adv_log_probs
        self.adv_rewards[step]    = adv_rewards
        self.adv_values[step]     = adv_values

    def compute_gae(self, last_values, last_adv_values, last_dones,
                    gamma=0.998, lam=0.95):
        """Compute GAE for both π and π_adv separately."""
        last_gae = last_adv_gae = 0.0
        for t in reversed(range(self.n_steps)):
            nd = last_dones if t == self.n_steps - 1 else self.dones[t + 1]
            nv = last_values if t == self.n_steps - 1 else self.values[t + 1]
            nav = last_adv_values if t == self.n_steps - 1 else self.adv_values[t + 1]

            # Policy GAE
            delta = self.rewards[t] + gamma * nv * (1 - nd) - self.values[t]
            last_gae = delta + gamma * lam * (1 - nd) * last_gae
            self.advantages[t] = last_gae

            # Adversary GAE
            adv_delta = self.adv_rewards[t] + gamma * nav * (1 - nd) - self.adv_values[t]
            last_adv_gae = adv_delta + gamma * lam * (1 - nd) * last_adv_gae
            self.adv_advantages[t] = last_adv_gae

        self.returns     = self.advantages     + self.values
        self.adv_returns = self.adv_advantages + self.adv_values

    def get_tensors(self, device):
        def t(x):  return torch.FloatTensor(x.reshape(-1, *x.shape[2:])).to(device)
        def t1(x): return torch.FloatTensor(x.reshape(-1)).to(device)
        return {
            # Policy
            "obs":          t(self.obs),
            "actions":      t(self.actions),
            "prev_acts":    t(self.prev_acts),
            "z_hats":       t(self.z_hats),
            "log_probs":    t1(self.log_probs),
            "values":       t1(self.values),
            "advantages":   t1(self.advantages),
            "returns":      t1(self.returns),
            # Adversary
            "deltas":           t(self.deltas),
            "adv_log_probs":    t1(self.adv_log_probs),
            "adv_values":       t1(self.adv_values),
            "adv_advantages":   t1(self.adv_advantages),
            "adv_returns":      t1(self.adv_returns),
        }


# -----------------------------------------------------------------------
# Value Networks
# -----------------------------------------------------------------------

class PolicyValueNet(nn.Module):
    def __init__(self, obs_dim=11, action_dim=3, z_dim=4, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim + z_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )
        self._init()

    def _init(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, obs, prev_action, z):
        return self.net(torch.cat([obs, prev_action, z], -1)).squeeze(-1)


class AdversaryValueNet(nn.Module):
    def __init__(self, obs_dim=11, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )
        self._init()

    def _init(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, obs):
        return self.net(obs).squeeze(-1)


# -----------------------------------------------------------------------
# Phase 3 Trainer
# -----------------------------------------------------------------------

class Phase3Trainer:
    def __init__(self, config, policy, encoder, adapt):
        self.cfg    = config
        self.device = torch.device(config["device"])

        # --- Frozen adaptation module ---
        self.adapt   = adapt.to(self.device)
        self.encoder = encoder.to(self.device)
        self.adapt.eval()
        self.encoder.eval()
        for p in self.adapt.parameters():   p.requires_grad_(False)
        for p in self.encoder.parameters(): p.requires_grad_(False)

        # --- Robust policy π (start from Phase 1 weights) ---
        self.policy = policy.to(self.device)

        # --- Adversary π_adv ---
        self.adversary = Adversary(
            obs_dim    = config["obs_dim"],
            action_dim = config["action_dim"],
            epsilon    = config["adv_epsilon"],
        ).to(self.device)

        # --- Critics ---
        self.policy_critic = PolicyValueNet(
            obs_dim    = config["obs_dim"],
            action_dim = config["action_dim"],
            z_dim      = config["z_dim"],
        ).to(self.device)

        self.adv_critic = AdversaryValueNet(
            obs_dim = config["obs_dim"],
        ).to(self.device)

        # --- Optimisers ---
        self.policy_opt = optim.Adam(
            list(self.policy.parameters()) +
            list(self.policy_critic.parameters()),
            lr=config["lr_policy"]
        )
        self.adv_opt = optim.Adam(
            list(self.adversary.parameters()) +
            list(self.adv_critic.parameters()),
            lr=config["lr_adv"]
        )

        # --- Environments ---
        self.envs = [make_train_env(seed=200 + i) for i in range(config["n_envs"])]

        # --- Setup ---
        os.makedirs(config["save_dir"], exist_ok=True)
        wandb.init(
            project  = config["wandb_project"],
            name     = config["wandb_run_name"],
            config   = config,
            reinit   = True,
        )

        print(f"Phase 3 trainer ready on {self.device}")
        print(f"  Policy params   : {sum(p.numel() for p in self.policy.parameters()):,}")
        print(f"  Adversary params: {sum(p.numel() for p in self.adversary.parameters()):,}")
        print(f"  Adv epsilon     : {config['adv_epsilon']}")
        print(f"  Lazy update every {config['adv_update_every']} iters")

    # ------------------------------------------------------------------
    # Rollout collection
    # ------------------------------------------------------------------

    def collect_rollouts(self):
        cfg     = self.cfg
        n_envs  = cfg["n_envs"]
        n_steps = cfg["n_steps"]

        buf = AdversarialRolloutBuffer(
            n_envs, n_steps, cfg["obs_dim"], cfg["action_dim"], cfg["z_dim"], self.device
        )

        bufs = [HistoryBuffer(cfg["history_len"], cfg["obs_dim"], cfg["action_dim"])
                for _ in range(n_envs)]

        obs_np      = np.zeros((n_envs, cfg["obs_dim"]),    dtype=np.float32)
        prev_act_np = np.zeros((n_envs, cfg["action_dim"]), dtype=np.float32)

        for i, env in enumerate(self.envs):
            o, _ = env.reset()
            obs_np[i] = o
            bufs[i].reset()

        ep_rewards   = []
        ep_reward    = np.zeros(n_envs)

        self.policy.eval()
        self.adversary.eval()
        self.policy_critic.eval()
        self.adv_critic.eval()

        with torch.no_grad():
            for step in range(n_steps):
                # Get ẑ from frozen ϕ
                z_hat_np = np.zeros((n_envs, cfg["z_dim"]), dtype=np.float32)
                for i in range(n_envs):
                    oh, ah = bufs[i].get()
                    z_hat_np[i] = self.adapt.estimate(oh, ah)

                obs_t  = torch.FloatTensor(obs_np).to(self.device)
                prev_t = torch.FloatTensor(prev_act_np).to(self.device)
                z_t    = torch.FloatTensor(z_hat_np).to(self.device)

                # π action
                mean, std = self.policy(obs_t, prev_t, z_t)
                dist      = torch.distributions.Normal(mean, std)
                actions   = dist.sample()
                log_probs = dist.log_prob(actions).sum(-1)
                values    = self.policy_critic(obs_t, prev_t, z_t)

                # π_adv perturbation
                adv_mean, adv_std = self.adversary(obs_t)
                adv_dist          = torch.distributions.Normal(adv_mean, adv_std)
                deltas            = adv_dist.sample().clamp(-cfg["adv_epsilon"],
                                                             cfg["adv_epsilon"])
                adv_log_probs     = adv_dist.log_prob(deltas).sum(-1)
                adv_values        = self.adv_critic(obs_t)

                # Perturbed action
                perturbed = (actions + deltas).clamp(-1.0, 1.0)

                actions_np = actions.cpu().numpy()
                deltas_np  = deltas.cpu().numpy()
                perturbed_np = perturbed.cpu().numpy()

                # Step envs with perturbed action
                new_obs     = np.zeros_like(obs_np)
                rewards_np  = np.zeros(n_envs, dtype=np.float32)
                dones_np    = np.zeros(n_envs, dtype=np.float32)

                for i, env in enumerate(self.envs):
                    o, r, term, trunc, _ = env.step(perturbed_np[i])
                    done = term or trunc
                    new_obs[i]    = o
                    rewards_np[i] = r
                    dones_np[i]   = float(done)
                    ep_reward[i] += r
                    bufs[i].push(obs_np[i], perturbed_np[i])

                    if done:
                        ep_rewards.append(ep_reward[i])
                        ep_reward[i] = 0.0
                        o2, _ = env.reset()
                        new_obs[i] = o2
                        bufs[i].reset()

                # Adversary reward: negative task reward minus perturbation cost
                adv_rew = (-rewards_np
                           - cfg["adv_lambda"] * np.linalg.norm(deltas_np, axis=-1))

                buf.store(
                    step, obs_np, actions_np, prev_act_np, z_hat_np,
                    log_probs.cpu().numpy(), values.cpu().numpy(),
                    rewards_np, dones_np,
                    deltas_np, adv_log_probs.cpu().numpy(),
                    adv_rew, adv_values.cpu().numpy(),
                )

                obs_np      = new_obs
                prev_act_np = perturbed_np

            # Bootstrap
            obs_t  = torch.FloatTensor(obs_np).to(self.device)
            prev_t = torch.FloatTensor(prev_act_np).to(self.device)
            z_hat_np = np.zeros((n_envs, cfg["z_dim"]), dtype=np.float32)
            for i in range(n_envs):
                oh, ah = bufs[i].get()
                z_hat_np[i] = self.adapt.estimate(oh, ah)
            z_t     = torch.FloatTensor(z_hat_np).to(self.device)
            last_v  = self.policy_critic(obs_t, prev_t, z_t).cpu().numpy()
            last_av = self.adv_critic(obs_t).cpu().numpy()

        buf.compute_gae(last_v, last_av, dones_np)
        return buf, ep_rewards

    # ------------------------------------------------------------------
    # PPO update for π
    # ------------------------------------------------------------------

    def update_policy(self, buf):
        cfg  = self.cfg
        data = buf.get_tensors(self.device)
        obs, prev_acts, z_hats = data["obs"], data["prev_acts"], data["z_hats"]
        actions  = data["actions"]
        old_lp   = data["log_probs"]
        old_vals = data["values"]
        advs     = (data["advantages"] - data["advantages"].mean()) / \
                   (data["advantages"].std() + 1e-8)
        returns  = data["returns"]

        pg_losses, v_losses = [], []
        self.policy.train()
        self.policy_critic.train()

        for _ in range(cfg["n_epochs"]):
            idx = torch.randperm(obs.shape[0])
            for s in range(0, obs.shape[0], cfg["mini_batch"]):
                i = idx[s:s + cfg["mini_batch"]]
                mean, std = self.policy(obs[i], prev_acts[i], z_hats[i])
                dist      = torch.distributions.Normal(mean, std)
                new_lp    = dist.log_prob(actions[i]).sum(-1)
                entropy   = dist.entropy().sum(-1).mean()
                ratio     = (new_lp - old_lp[i]).exp()
                pg_loss   = -torch.min(
                    ratio * advs[i],
                    ratio.clamp(1 - cfg["clip_eps"], 1 + cfg["clip_eps"]) * advs[i]
                ).mean()
                new_vals  = self.policy_critic(obs[i], prev_acts[i], z_hats[i])
                v_clipped = old_vals[i] + (new_vals - old_vals[i]).clamp(
                    -cfg["clip_eps"], cfg["clip_eps"])
                v_loss    = torch.max(
                    (new_vals - returns[i]).pow(2),
                    (v_clipped - returns[i]).pow(2)
                ).mean() * 0.5
                loss = pg_loss + cfg["vf_coef"] * v_loss - cfg["ent_coef"] * entropy
                self.policy_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.policy.parameters()) +
                    list(self.policy_critic.parameters()),
                    cfg["max_grad_norm"]
                )
                self.policy_opt.step()
                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())

        return np.mean(pg_losses), np.mean(v_losses)

    # ------------------------------------------------------------------
    # PPO update for π_adv (lazy — only every N_adv iterations)
    # ------------------------------------------------------------------

    def update_adversary(self, buf):
        cfg  = self.cfg
        data = buf.get_tensors(self.device)
        obs       = data["obs"]
        deltas    = data["deltas"]
        old_lp    = data["adv_log_probs"]
        old_vals  = data["adv_values"]
        advs      = (data["adv_advantages"] - data["adv_advantages"].mean()) / \
                    (data["adv_advantages"].std() + 1e-8)
        returns   = data["adv_returns"]

        adv_losses = []
        self.adversary.train()
        self.adv_critic.train()

        for _ in range(cfg["n_epochs"]):
            idx = torch.randperm(obs.shape[0])
            for s in range(0, obs.shape[0], cfg["mini_batch"]):
                i = idx[s:s + cfg["mini_batch"]]
                mean, std = self.adversary(obs[i])
                dist      = torch.distributions.Normal(mean, std)
                new_lp    = dist.log_prob(deltas[i]).sum(-1)
                ratio     = (new_lp - old_lp[i]).exp()
                pg_loss   = -torch.min(
                    ratio * advs[i],
                    ratio.clamp(1 - cfg["clip_eps"], 1 + cfg["clip_eps"]) * advs[i]
                ).mean()
                new_vals  = self.adv_critic(obs[i])
                v_clipped = old_vals[i] + (new_vals - old_vals[i]).clamp(
                    -cfg["clip_eps"], cfg["clip_eps"])
                v_loss    = torch.max(
                    (new_vals - returns[i]).pow(2),
                    (v_clipped - returns[i]).pow(2)
                ).mean() * 0.5
                loss = pg_loss + cfg["vf_coef"] * v_loss
                self.adv_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.adversary.parameters()) +
                    list(self.adv_critic.parameters()),
                    cfg["max_grad_norm"]
                )
                self.adv_opt.step()
                adv_losses.append(pg_loss.item())

        return np.mean(adv_losses)

    # ------------------------------------------------------------------
    # Video logging
    # ------------------------------------------------------------------

    def log_video(self, itr, with_adversary=True):
        """Render one episode and upload to wandb."""
        import gymnasium as gym
        render_env = gym.make("Hopper-v5", render_mode="rgb_array")
        obs, _     = render_env.reset()
        prev_act   = np.zeros(self.cfg["action_dim"], dtype=np.float32)
        buf        = HistoryBuffer(self.cfg["history_len"],
                                   self.cfg["obs_dim"],
                                   self.cfg["action_dim"])
        frames = []
        self.policy.eval()
        self.adversary.eval()

        with torch.no_grad():
            for _ in range(500):
                frame = render_env.render()
                if frame is not None:
                    frames.append(frame)

                oh, ah = buf.get()
                z_hat  = self.adapt.estimate(oh, ah)
                obs_t  = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                prev_t = torch.FloatTensor(prev_act).unsqueeze(0).to(self.device)
                z_t    = torch.FloatTensor(z_hat).unsqueeze(0).to(self.device)

                action, _ = self.policy.get_action(obs_t, prev_t, z_t,
                                                    deterministic=True)
                action_np = action.detach().cpu().numpy()

                if with_adversary:
                    delta, _ = self.adversary.get_perturbation(obs_t,
                                                                deterministic=False)
                    action_np = np.clip(
                        action_np + delta.detach().cpu().numpy(),
                        -1.0, 1.0
                    )

                obs, _, term, trunc, _ = render_env.step(action_np)
                buf.push(obs, action_np)
                prev_act = action_np
                if term or trunc:
                    break

        render_env.close()
        if frames:
            os.makedirs("tmp_videos", exist_ok=True)
            path = f"tmp_videos/phase3_iter_{itr}.mp4"
            imageio.mimsave(path, frames, fps=50)
            label = "video/with_adversary" if with_adversary else "video/clean"
            wandb.log({label: wandb.Video(path, fps=50, format="mp4"),
                       "iteration": itr})
            print(f"  video logged ({len(frames)} frames)")

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self):
        cfg         = self.cfg
        best_reward = -np.inf
        t_start     = time.time()

        print(f"\nStarting Phase 3 robust training for {cfg['n_iterations']} iterations")
        print(f"  Adversary updates every {cfg['adv_update_every']} iterations\n")

        for itr in range(cfg["n_iterations"]):
            buf, ep_rewards = self.collect_rollouts()

            # Always update policy
            pg_loss, v_loss = self.update_policy(buf)

            # Lazy adversary update
            adv_loss = None
            if (itr + 1) % cfg["adv_update_every"] == 0:
                adv_loss = self.update_adversary(buf)

            mean_reward = np.mean(ep_rewards) if ep_rewards else float("nan")
            elapsed     = time.time() - t_start

            log_dict = {
                "phase3/mean_episode_reward": mean_reward,
                "phase3/pg_loss":             pg_loss,
                "phase3/v_loss":              v_loss,
                "phase3/delta_magnitude":     np.abs(buf.deltas).mean(),
                "iteration":                  itr,
            }
            if adv_loss is not None:
                log_dict["phase3/adv_loss"] = adv_loss
            wandb.log(log_dict)

            if (itr + 1) % cfg["log_every"] == 0:
                adv_str = f"| adv={adv_loss:.4f}" if adv_loss else ""
                print(f"  [{itr+1:3d}/{cfg['n_iterations']}] "
                      f"reward={mean_reward:7.2f} | "
                      f"pg={pg_loss:.4f} | v={v_loss:.4f} "
                      f"{adv_str} | t={elapsed:.0f}s")

            if (itr + 1) % cfg["video_every"] == 0:
                self.log_video(itr + 1, with_adversary=True)

            if mean_reward > best_reward and ep_rewards:
                best_reward = mean_reward
                self.save_checkpoint("best")

            if (itr + 1) % cfg["save_every"] == 0:
                self.save_checkpoint(f"iter_{itr+1}")

        self.save_checkpoint("final")
        print(f"\nPhase 3 complete. Best reward: {best_reward:.2f}")
        return self.policy, self.adversary

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save_checkpoint(self, tag):
        path = os.path.join(self.cfg["save_dir"], f"phase3_{tag}.pt")
        torch.save({
            "policy":    self.policy.state_dict(),
            "adversary": self.adversary.state_dict(),
            "config":    self.cfg,
        }, path)


# -----------------------------------------------------------------------
# Default config
# -----------------------------------------------------------------------

DEFAULT_CONFIG = {
    # Architecture (must match Phase 1 & 2)
    "obs_dim":     11,
    "action_dim":  3,
    "z_dim":       4,
    "e_dim":       3,
    "history_len": 20,
    "hidden_dim":  128,

    # Training
    "n_envs":        16,
    "n_steps":       512,
    "n_iterations":  300,
    "n_epochs":      4,
    "mini_batch":    256,
    "lr_policy":     2e-4,      # lower LR — fine-tuning from Phase 1
    "lr_adv":        2e-4,
    "gamma":         0.998,
    "lam":           0.95,
    "clip_eps":      0.2,
    "vf_coef":       0.5,
    "ent_coef":      0.005,
    "max_grad_norm": 0.5,

    # Adversary
    "adv_epsilon":      0.02,   # max perturbation magnitude
    "adv_lambda":       0.3,    # penalty for large perturbations
    "adv_update_every": 10,      # lazy update frequency

    # Logging
    "log_every":      10,
    "save_every":     100,
    "video_every":    50,
    "save_dir":       "checkpoints",
    "wandb_project":  "robust-rma",
    "wandb_run_name": "phase3-hopper",
    "device":         "mps" if torch.backends.mps.is_available() else "cpu",
}


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------

if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # Load Phase 1 checkpoint
    p1_path = "checkpoints/phase1_best.pt"
    if not os.path.exists(p1_path):
        p1_path = "checkpoints/phase1_final.pt"
    p1_ckpt = torch.load(p1_path, map_location=device)
    cfg1    = p1_ckpt["config"]

    policy  = BasePolicy(cfg1["obs_dim"], cfg1["action_dim"],
                         cfg1["z_dim"], cfg1["hidden_dim"])
    encoder = EnvEncoder(cfg1["e_dim"], cfg1["z_dim"])
    policy.load_state_dict(p1_ckpt["policy"])
    encoder.load_state_dict(p1_ckpt["encoder"])
    print("Phase 1 policy and encoder loaded.")

    # Load Phase 2 checkpoint
    p2_path = "checkpoints/phase2_best.pt"
    if not os.path.exists(p2_path):
        p2_path = "checkpoints/phase2_final.pt"
    p2_ckpt = torch.load(p2_path, map_location=device)

    adapt = AdaptationModule(
        obs_dim     = DEFAULT_CONFIG["obs_dim"],
        action_dim  = DEFAULT_CONFIG["action_dim"],
        z_dim       = DEFAULT_CONFIG["z_dim"],
        history_len = DEFAULT_CONFIG["history_len"],
    )
    adapt.load_state_dict(p2_ckpt["adapt"])
    print("Phase 2 adaptation module loaded.")

    trainer = Phase3Trainer(DEFAULT_CONFIG, policy, encoder, adapt)
    robust_policy, adversary = trainer.train()
