"""
Phase 2 Training: supervised learning for adaptation module ϕ.

Freeze π and µ from Phase 1. Train ϕ to estimate ẑ_t from
observation-action history, supervised against the privileged z_t = µ(e_t).

Key detail (from RMA): train on ON-POLICY data — roll out π using ϕ's
own (imperfect) estimates rather than ground truth z_t. This ensures ϕ
sees the kinds of trajectories it will encounter at deployment.

Loss: MSE(ẑ_t, z_t) = ||ϕ(x_{t-k:t-1}, a_{t-k:t-1}) - µ(e_t)||²
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wandb

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import BasePolicy, EnvEncoder, AdaptationModule, HistoryBuffer
from envs.hopper_env import make_train_env


# -----------------------------------------------------------------------
# Phase 2 Trainer
# -----------------------------------------------------------------------

class Phase2Trainer:
    def __init__(self, config: dict, policy: BasePolicy, encoder: EnvEncoder):
        self.cfg     = config
        self.device  = torch.device(config["device"])

        # --- Frozen models from Phase 1 ---
        self.policy  = policy.to(self.device)
        self.encoder = encoder.to(self.device)
        self.policy.eval()
        self.encoder.eval()
        for p in self.policy.parameters():  p.requires_grad_(False)
        for p in self.encoder.parameters(): p.requires_grad_(False)

        # --- Adaptation module (trainable) ---
        self.adapt = AdaptationModule(
            obs_dim     = config["obs_dim"],
            action_dim  = config["action_dim"],
            z_dim       = config["z_dim"],
            history_len = config["history_len"],
        ).to(self.device)

        self.optimiser = optim.Adam(self.adapt.parameters(), lr=config["lr"])
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimiser, step_size=config["lr_decay_every"], gamma=0.5
        )

        # --- Environments ---
        self.envs = [make_train_env(seed=100 + i) for i in range(config["n_envs"])]

        # --- Logging ---
        os.makedirs(config["save_dir"], exist_ok=True)

        wandb.init(
            project  = config["wandb_project"],
            name     = config["wandb_run_name"],
            config   = config,
            reinit   = True,
        )

        print(f"Phase 2 trainer ready on {self.device}")
        print(f"  Adaptation module params: {sum(p.numel() for p in self.adapt.parameters()):,}")
        print(f"  π and µ are frozen.")

    # ------------------------------------------------------------------
    # On-policy rollout collection
    # ------------------------------------------------------------------

    def collect_onpolicy_data(self):
        """
        Roll out π using ϕ's current estimates (not ground truth z).
        Collect (obs_history, act_history, z_target) tuples for training.
        """
        cfg     = self.cfg
        n_envs  = cfg["n_envs"]
        n_steps = cfg["n_steps"]

        # Per-env history buffers
        bufs = [HistoryBuffer(cfg["history_len"], cfg["obs_dim"], cfg["action_dim"])
                for _ in range(n_envs)]

        # Storage
        obs_histories = []   # (history_len, obs_dim)
        act_histories = []   # (history_len, act_dim)
        z_targets     = []   # (z_dim,)

        obs_np      = np.zeros((n_envs, cfg["obs_dim"]),    dtype=np.float32)
        prev_act_np = np.zeros((n_envs, cfg["action_dim"]), dtype=np.float32)
        e_np        = np.zeros((n_envs, cfg["e_dim"]),      dtype=np.float32)

        for i, env in enumerate(self.envs):
            o, _ = env.reset()
            obs_np[i] = o
            e_np[i]   = env.e_t
            bufs[i].reset()

        self.adapt.eval()

        with torch.no_grad():
            for _ in range(n_steps):
                # Get z_hat from adaptation module
                z_hat_batch = np.zeros((n_envs, cfg["z_dim"]), dtype=np.float32)
                for i in range(n_envs):
                    oh, ah = bufs[i].get()
                    z_hat_batch[i] = self.adapt.estimate(oh, ah)

                # Get ground truth z from encoder (target for supervision)
                e_t    = torch.FloatTensor(e_np).to(self.device)
                z_true = self.encoder(e_t).cpu().numpy()          # (N, z_dim)

                # Store training samples
                for i in range(n_envs):
                    oh, ah = bufs[i].get()
                    obs_histories.append(oh.copy())
                    act_histories.append(ah.copy())
                    z_targets.append(z_true[i].copy())

                # Act using z_hat (on-policy)
                obs_t  = torch.FloatTensor(obs_np).to(self.device)
                prev_t = torch.FloatTensor(prev_act_np).to(self.device)
                z_t    = torch.FloatTensor(z_hat_batch).to(self.device)

                mean, std = self.policy(obs_t, prev_t, z_t)
                dist      = torch.distributions.Normal(mean, std)
                actions   = dist.sample().cpu().numpy()

                # Step envs
                new_obs = np.zeros_like(obs_np)
                new_e   = np.zeros_like(e_np)

                for i, env in enumerate(self.envs):
                    o, _, term, trunc, _ = env.step(actions[i])
                    bufs[i].push(obs_np[i], actions[i])
                    done = term or trunc
                    if done:
                        o, _ = env.reset()
                        new_e[i] = env.e_t
                        bufs[i].reset()
                    else:
                        new_e[i] = env.e_t
                    new_obs[i] = o

                obs_np      = new_obs
                prev_act_np = actions
                e_np        = new_e

        return (np.array(obs_histories),   # (N, history_len, obs_dim)
                np.array(act_histories),   # (N, history_len, act_dim)
                np.array(z_targets))       # (N, z_dim)

    # ------------------------------------------------------------------
    # Supervised update
    # ------------------------------------------------------------------

    def supervised_update(self, obs_h, act_h, z_tgt):
        """One epoch of supervised MSE training on collected data."""
        cfg        = self.cfg
        n_samples  = obs_h.shape[0]
        mini_batch = cfg["mini_batch"]
        indices    = np.random.permutation(n_samples)
        losses     = []

        self.adapt.train()

        for start in range(0, n_samples, mini_batch):
            idx = indices[start:start + mini_batch]

            oh  = torch.FloatTensor(obs_h[idx]).to(self.device)
            ah  = torch.FloatTensor(act_h[idx]).to(self.device)
            zt  = torch.FloatTensor(z_tgt[idx]).to(self.device)

            z_hat = self.adapt(oh, ah)
            loss  = nn.functional.mse_loss(z_hat, zt)

            self.optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.adapt.parameters(), cfg["max_grad_norm"])
            self.optimiser.step()

            losses.append(loss.item())

        return np.mean(losses)

    # ------------------------------------------------------------------
    # Evaluate z estimation quality
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate_z_error(self, obs_h, act_h, z_tgt):
        """
        Measure how close ẑ is to z.
        Returns mean ||ẑ - z||² and per-dimension errors.
        """
        self.adapt.eval()
        oh    = torch.FloatTensor(obs_h[:500]).to(self.device)
        ah    = torch.FloatTensor(act_h[:500]).to(self.device)
        zt    = torch.FloatTensor(z_tgt[:500]).to(self.device)
        z_hat = self.adapt(oh, ah)
        diff  = (z_hat - zt)
        mse   = diff.pow(2).mean().item()
        per_dim = diff.pow(2).mean(0).cpu().numpy()
        return mse, per_dim

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self):
        cfg       = self.cfg
        best_loss = np.inf
        t_start   = time.time()

        print(f"\nStarting Phase 2 training for {cfg['n_iterations']} iterations")
        print(f"  Collecting {cfg['n_envs']} envs × {cfg['n_steps']} steps per iter\n")

        for itr in range(cfg["n_iterations"]):

            # Collect fresh on-policy data
            obs_h, act_h, z_tgt = self.collect_onpolicy_data()

            # Multiple supervised epochs per collection
            epoch_losses = []
            for _ in range(cfg["n_epochs"]):
                loss = self.supervised_update(obs_h, act_h, z_tgt)
                epoch_losses.append(loss)

            mean_loss = np.mean(epoch_losses)
            mse, per_dim = self.evaluate_z_error(obs_h, act_h, z_tgt)
            self.scheduler.step()

            elapsed = time.time() - t_start

            # Log to wandb
            wandb.log({
                "phase2/mse_loss":       mean_loss,
                "phase2/z_error_mse":    mse,
                "phase2/z_error_dim0":   float(per_dim[0]),
                "phase2/z_error_dim1":   float(per_dim[1]),
                "phase2/z_error_dim2":   float(per_dim[2]),
                "phase2/z_error_dim3":   float(per_dim[3]),
                "phase2/lr":             self.optimiser.param_groups[0]["lr"],
                "iteration":             itr,
            })

            if (itr + 1) % cfg["log_every"] == 0:
                print(f"  [{itr+1:3d}/{cfg['n_iterations']}] "
                      f"loss={mean_loss:.5f} | "
                      f"z_mse={mse:.5f} | "
                      f"t={elapsed:.0f}s")

            if mean_loss < best_loss:
                best_loss = mean_loss
                self.save_checkpoint("best")

            if (itr + 1) % cfg["save_every"] == 0:
                self.save_checkpoint(f"iter_{itr+1}")

        self.save_checkpoint("final")
        print(f"\nPhase 2 complete. Best MSE loss: {best_loss:.5f}")
        return self.adapt

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save_checkpoint(self, tag: str):
        path = os.path.join(self.cfg["save_dir"], f"phase2_{tag}.pt")
        torch.save({
            "adapt":  self.adapt.state_dict(),
            "config": self.cfg,
        }, path)

    @classmethod
    def load_checkpoint(cls, path, policy, encoder, device="mps"):
        ckpt   = torch.load(path, map_location=device)
        cfg    = ckpt["config"]
        cfg["device"] = device
        trainer = cls(cfg, policy, encoder)
        trainer.adapt.load_state_dict(ckpt["adapt"])
        print(f"Loaded Phase 2 checkpoint from {path}")
        return trainer


# -----------------------------------------------------------------------
# Default config
# -----------------------------------------------------------------------

DEFAULT_CONFIG = {
    # Architecture (must match Phase 1)
    "obs_dim":    11,
    "action_dim": 3,
    "z_dim":      4,
    "e_dim":      3,
    "history_len": 20,
    "hidden_dim": 128,

    # Training
    "n_envs":        16,
    "n_steps":       512,
    "n_iterations":  100,
    "n_epochs":      4,
    "mini_batch":    256,
    "lr":            3e-4,
    "lr_decay_every": 40,
    "max_grad_norm": 0.5,

    # Logging
    "log_every":      5,
    "save_every":     50,
    "save_dir":       "checkpoints",
    "wandb_project":  "robust-rma",
    "wandb_run_name": "phase2-hopper-adapt",
    "device":         "mps" if torch.backends.mps.is_available() else "cpu",
}


# -----------------------------------------------------------------------
# Entry point — loads Phase 1 checkpoint and runs Phase 2
# -----------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # Load Phase 1 checkpoint
    ckpt_path = "checkpoints/phase1_best.pt"
    if not os.path.exists(ckpt_path):
        ckpt_path = "checkpoints/phase1_final.pt"

    print(f"Loading Phase 1 checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg1 = ckpt["config"]

    policy  = BasePolicy(
        obs_dim    = cfg1["obs_dim"],
        action_dim = cfg1["action_dim"],
        z_dim      = cfg1["z_dim"],
        hidden_dim = cfg1["hidden_dim"],
    )
    encoder = EnvEncoder(
        e_dim = cfg1["e_dim"],
        z_dim = cfg1["z_dim"],
    )
    policy.load_state_dict(ckpt["policy"])
    encoder.load_state_dict(ckpt["encoder"])
    print("Phase 1 models loaded.")

    trainer = Phase2Trainer(DEFAULT_CONFIG, policy, encoder)
    adapt   = trainer.train()
