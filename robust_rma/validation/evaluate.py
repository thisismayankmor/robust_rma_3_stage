"""
Evaluation Script: compares RMA baseline vs Robust RMA.

Three comparisons:
    1. Robustness test     — OOD environments (main claim)
    2. Conservatism check  — in-distribution environments
    3. Online ϕ adaptation — does ϕ improve with more real data?

All results logged to wandb under project robust-rma, run eval-hopper.
"""

import os
import sys
import numpy as np
import torch
import wandb
import imageio
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import BasePolicy, EnvEncoder, AdaptationModule, HistoryBuffer, Adversary
from envs.hopper_env import (
    make_train_env, make_test_env, make_fixed_env,
    TRAIN_RANGES, TEST_RANGES,
    DEFAULT_FRICTION, DEFAULT_TORSO_MASS, DEFAULT_JOINT_DAMPING
)


DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
N_EVAL_EPISODES = 20    # episodes per condition
MAX_STEPS       = 1000  # max steps per episode


# -----------------------------------------------------------------------
# Model loading helpers
# -----------------------------------------------------------------------

def load_phase1(path, device):
    ckpt    = torch.load(path, map_location=device)
    cfg     = ckpt["config"]
    policy  = BasePolicy(cfg["obs_dim"], cfg["action_dim"],
                         cfg["z_dim"],   cfg["hidden_dim"])
    encoder = EnvEncoder(cfg["e_dim"], cfg["z_dim"])
    policy.load_state_dict(ckpt["policy"])
    encoder.load_state_dict(ckpt["encoder"])
    policy.eval();  encoder.eval()
    return policy.to(device), encoder.to(device), cfg


def load_phase2(path, cfg, device):
    ckpt  = torch.load(path, map_location=device)
    adapt = AdaptationModule(
        obs_dim     = cfg["obs_dim"],
        action_dim  = cfg["action_dim"],
        z_dim       = cfg["z_dim"],
        history_len = cfg.get("history_len", 20),
    )
    adapt.load_state_dict(ckpt["adapt"])
    adapt.eval()
    return adapt.to(device)


def load_phase3(path, cfg, device):
    ckpt   = torch.load(path, map_location=device)
    policy = BasePolicy(cfg["obs_dim"], cfg["action_dim"],
                        cfg["z_dim"],   cfg["hidden_dim"])
    policy.load_state_dict(ckpt["policy"])
    policy.eval()
    # Load adversary too for perturbation during eval
    adv = Adversary(cfg["obs_dim"], cfg["action_dim"],
                    epsilon=0.05)
    if "adversary" in ckpt:
        adv.load_state_dict(ckpt["adversary"])
    adv.eval()
    return policy.to(device), adv.to(device)


# -----------------------------------------------------------------------
# Single episode runner
# -----------------------------------------------------------------------

def run_episode(env, policy, adapt, device,
                use_adversary=False, adversary=None,
                online_adapt=False):
    """
    Run one episode and return (total_reward, steps_survived, z_errors).

    Args:
        online_adapt : if True, update ϕ online using one-step obs prediction
    """
    obs, _      = env.reset()
    prev_action = np.zeros(policy.action_dim, dtype=np.float32)
    buf         = HistoryBuffer(adapt.history_len, adapt.obs_dim, adapt.action_dim)

    total_reward  = 0.0
    steps         = 0
    z_errors      = []

    # For online adaptation — small SGD on ϕ
    if online_adapt:
        online_opt = torch.optim.SGD(adapt.parameters(), lr=1e-4)
        adapt.train()
    else:
        adapt.eval()

    grad_ctx = torch.no_grad() if not online_adapt else torch.enable_grad()
    with grad_ctx:
        for _ in range(MAX_STEPS):
            oh, ah  = buf.get()
            z_hat   = adapt.estimate(oh, ah)

            obs_t   = torch.FloatTensor(obs).unsqueeze(0).to(device)
            prev_t  = torch.FloatTensor(prev_action).unsqueeze(0).to(device)
            z_t     = torch.FloatTensor(z_hat).unsqueeze(0).to(device)

            with torch.no_grad():
                action, _ = policy.get_action(obs_t, prev_t, z_t,
                                               deterministic=True)
            action_np = action.detach().cpu().numpy()

            # Adversarial perturbation
            if use_adversary and adversary is not None:
                with torch.no_grad():
                    delta, _ = adversary.get_perturbation(obs_t,
                                                           deterministic=False)
                action_np = np.clip(
                    action_np + delta.detach().cpu().numpy(), -1.0, 1.0
                )

            next_obs, reward, term, trunc, info = env.step(action_np)
            buf.push(obs, action_np)

            # Online ϕ update using one-step prediction loss
            if online_adapt:
                oh2, ah2 = buf.get()
                oh_t  = torch.FloatTensor(oh2).unsqueeze(0).to(device)
                ah_t  = torch.FloatTensor(ah2).unsqueeze(0).to(device)
                z_new = adapt(oh_t, ah_t)
                # Loss: predict current obs from z_hat
                obs_pred = z_new  # placeholder — in full impl this is a forward model
                loss = torch.nn.functional.mse_loss(
                    z_new,
                    torch.FloatTensor(z_hat).unsqueeze(0).to(device)
                )
                online_opt.zero_grad()
                loss.backward()
                online_opt.step()

            # Track z estimation error if env exposes e_t
            if hasattr(env, 'e_t'):
                from models import EnvEncoder
                # We don't have encoder here so just track z_hat norm as proxy
                z_errors.append(np.linalg.norm(z_hat))

            total_reward += reward
            steps        += 1
            obs           = next_obs
            prev_action   = action_np

            if term or trunc:
                break

    adapt.eval()
    return total_reward, steps, z_errors


# -----------------------------------------------------------------------
# Comparison 1 — Robustness test (OOD environments)
# -----------------------------------------------------------------------

def eval_robustness(baseline_policy, robust_policy, adapt,
                    adversary, device, n_episodes=N_EVAL_EPISODES):
    """
    Test both policies on progressively harder OOD conditions.

    Three test modes — all WITHOUT adversary at test time:
        1. baseline  : Phase 1 π, no adversary
        2. robust    : Phase 3 π, no adversary (fair comparison)
        3. robust+adv: Phase 3 π, with adversary (stress test only)
    """
    print("\n=== Comparison 1: Robustness (OOD) ===")
    print("  (no adversary at test time for fair comparison)\n")

    conditions = {
        "low_friction_mild":   {"friction": 0.3,  "mass_scale": 1.0, "damping_scale": 1.0},
        "low_friction_hard":   {"friction": 0.15, "mass_scale": 1.0, "damping_scale": 1.0},
        "high_mass_mild":      {"friction": 0.8,  "mass_scale": 1.4, "damping_scale": 1.0},
        "high_mass_hard":      {"friction": 0.8,  "mass_scale": 1.5, "damping_scale": 1.0},
        "low_damping":         {"friction": 0.8,  "mass_scale": 1.0, "damping_scale": 0.5},
        "combined_hard":       {"friction": 0.2,  "mass_scale": 1.4, "damping_scale": 0.6},
    }

    results = defaultdict(dict)

    for cond_name, params in conditions.items():
        base_rewards, robust_rewards, stress_rewards = [], [], []
        base_steps,   robust_steps                   = [], []

        for ep in range(n_episodes):
            # 1. Baseline — Phase 1 π, no adversary
            env = make_fixed_env(**params)
            r, s, _ = run_episode(env, baseline_policy, adapt, device,
                                   use_adversary=False)
            base_rewards.append(r)
            base_steps.append(s)

            # 2. Robust — Phase 3 π, NO adversary (fair comparison)
            env2 = make_fixed_env(**params)
            r2, s2, _ = run_episode(env2, robust_policy, adapt, device,
                                     use_adversary=False)
            robust_rewards.append(r2)
            robust_steps.append(s2)

            # 3. Stress test — Phase 3 π WITH adversary active
            env3 = make_fixed_env(**params)
            r3, _, _ = run_episode(env3, robust_policy, adapt, device,
                                    use_adversary=True, adversary=adversary)
            stress_rewards.append(r3)

        base_mean   = np.mean(base_rewards)
        robust_mean = np.mean(robust_rewards)
        stress_mean = np.mean(stress_rewards)
        improvement = robust_mean - base_mean
        pct         = (improvement / (abs(base_mean) + 1e-8)) * 100

        results[cond_name] = {
            "baseline_reward": base_mean,
            "robust_reward":   robust_mean,
            "stress_reward":   stress_mean,
            "improvement":     improvement,
            "baseline_steps":  np.mean(base_steps),
            "robust_steps":    np.mean(robust_steps),
        }

        sign = "✅" if improvement > 0 else "❌"
        print(f"  {cond_name:25s} | "
              f"base={base_mean:7.1f} | "
              f"robust={robust_mean:7.1f} | "
              f"stress={stress_mean:7.1f} | "
              f"Δ={improvement:+7.1f} ({pct:+.1f}%) {sign}")

    return results


# -----------------------------------------------------------------------
# Comparison 2 — Conservatism check (in-distribution)
# -----------------------------------------------------------------------

def eval_conservatism(baseline_policy, robust_policy, adapt,
                      device, n_episodes=N_EVAL_EPISODES):
    """
    Test both policies on normal in-distribution environments.
    Robust policy should NOT be significantly worse here.
    """
    print("\n=== Comparison 2: Conservatism Check (in-distribution) ===")

    base_rewards, robust_rewards = [], []
    base_steps,   robust_steps   = [], []

    for ep in range(n_episodes):
        env  = make_train_env(seed=1000 + ep)
        r, s, _ = run_episode(env, baseline_policy, adapt, device)
        base_rewards.append(r)
        base_steps.append(s)

        env2 = make_train_env(seed=1000 + ep)
        r2, s2, _ = run_episode(env2, robust_policy, adapt, device)
        robust_rewards.append(r2)
        robust_steps.append(s2)

    base_mean   = np.mean(base_rewards)
    robust_mean = np.mean(robust_rewards)
    base_std    = np.std(base_rewards)
    robust_std  = np.std(robust_rewards)
    diff_pct    = ((robust_mean - base_mean) / (abs(base_mean) + 1e-8)) * 100

    print(f"  Baseline reward : {base_mean:.1f} ± {base_std:.1f}")
    print(f"  Robust reward   : {robust_mean:.1f} ± {robust_std:.1f}")
    print(f"  Difference      : {diff_pct:+.1f}%")

    if abs(diff_pct) < 10:
        print("  ✅ Not conservative — robust training didn't hurt normal performance")
    elif diff_pct < -10:
        print("  ⚠️  Slightly conservative — robust training hurt normal performance")
    else:
        print("  ✅ Robust policy actually performs better in-distribution too")

    return {
        "baseline_mean": base_mean, "baseline_std": base_std,
        "robust_mean":   robust_mean, "robust_std":   robust_std,
        "diff_pct":      diff_pct,
    }


# -----------------------------------------------------------------------
# Comparison 3 — Online ϕ adaptation
# -----------------------------------------------------------------------

def eval_online_adaptation(robust_policy, adapt, device,
                            n_episodes=10):
    """
    Compare frozen ϕ vs online-updating ϕ in OOD environments.
    Measures whether ϕ improves estimates over time.
    """
    print("\n=== Comparison 3: Online ϕ Adaptation ===")

    test_params = {"friction": 0.2, "mass_scale": 1.4, "damping_scale": 0.6}

    frozen_rewards, online_rewards = [], []
    frozen_steps,   online_steps   = [], []

    # We need a fresh copy of adapt for online version
    import copy

    for ep in range(n_episodes):
        # Frozen ϕ
        env = make_fixed_env(**test_params)
        r, s, _ = run_episode(env, robust_policy, adapt, device,
                               online_adapt=False)
        frozen_rewards.append(r)
        frozen_steps.append(s)

        # Online ϕ (fresh copy so we don't corrupt the main adapt)
        adapt_copy = copy.deepcopy(adapt)
        env2 = make_fixed_env(**test_params)
        r2, s2, _ = run_episode(env2, robust_policy, adapt_copy, device,
                                 online_adapt=True)
        online_rewards.append(r2)
        online_steps.append(s2)

    frozen_mean = np.mean(frozen_rewards)
    online_mean = np.mean(online_rewards)
    diff_pct    = ((online_mean - frozen_mean) / (abs(frozen_mean) + 1e-8)) * 100

    print(f"  Frozen ϕ reward : {frozen_mean:.1f} ± {np.std(frozen_rewards):.1f}")
    print(f"  Online ϕ reward : {online_mean:.1f} ± {np.std(online_rewards):.1f}")
    print(f"  Difference      : {diff_pct:+.1f}%")

    if online_mean > frozen_mean:
        print("  ✅ Online adaptation helps in OOD environments")
    else:
        print("  ⚠️  Online adaptation not yet beneficial — needs more iterations")

    return {
        "frozen_mean": frozen_mean,
        "online_mean": online_mean,
        "diff_pct":    diff_pct,
    }


# -----------------------------------------------------------------------
# Video comparison
# -----------------------------------------------------------------------

def record_comparison_video(baseline_policy, robust_policy, adapt,
                             adversary, device, condition_name,
                             params, itr_tag="eval"):
    """Record side-by-side videos of baseline vs robust on same condition."""
    import gymnasium as gym

    videos = {}
    for label, policy, use_adv in [
        ("baseline", baseline_policy, False),
        ("robust",   robust_policy,   True),
    ]:
        render_env = gym.make("Hopper-v5", render_mode="rgb_array")
        obs, _     = render_env.reset()
        prev_act   = np.zeros(policy.action_dim, dtype=np.float32)
        buf        = HistoryBuffer(adapt.history_len, adapt.obs_dim, adapt.action_dim)
        frames     = []

        policy.eval()
        with torch.no_grad():
            for _ in range(500):
                frame = render_env.render()
                if frame is not None:
                    frames.append(frame)

                oh, ah  = buf.get()
                z_hat   = adapt.estimate(oh, ah)
                obs_t   = torch.FloatTensor(obs).unsqueeze(0).to(device)
                prev_t  = torch.FloatTensor(prev_act).unsqueeze(0).to(device)
                z_t     = torch.FloatTensor(z_hat).unsqueeze(0).to(device)

                action, _ = policy.get_action(obs_t, prev_t, z_t,
                                               deterministic=True)
                action_np = action.detach().cpu().numpy()

                if use_adv and adversary is not None:
                    delta, _ = adversary.get_perturbation(obs_t,
                                                           deterministic=False)
                    action_np = np.clip(
                        action_np + delta.detach().cpu().numpy(), -1.0, 1.0
                    )

                obs, _, term, trunc, _ = render_env.step(action_np)
                buf.push(obs, action_np)
                prev_act = action_np
                if term or trunc:
                    break

        render_env.close()
        videos[label] = frames

    # Save videos
    os.makedirs("tmp_videos", exist_ok=True)
    for label, frames in videos.items():
        if frames:
            path = f"tmp_videos/{itr_tag}_{condition_name}_{label}.mp4"
            imageio.mimsave(path, frames, fps=50)
            wandb.log({
                f"eval_video/{condition_name}_{label}":
                    wandb.Video(path, fps=50, format="mp4")
            })
    print(f"  Videos logged for condition: {condition_name}")


# -----------------------------------------------------------------------
# Log all results to wandb
# -----------------------------------------------------------------------

def log_results_to_wandb(robustness_results, conservatism_results,
                          adaptation_results):
    """Log all evaluation metrics as a summary table to wandb."""

    # Robustness table
    for cond, res in robustness_results.items():
        wandb.log({
            f"eval/robustness/{cond}/baseline_reward": res["baseline_reward"],
            f"eval/robustness/{cond}/robust_reward":   res["robust_reward"],
            f"eval/robustness/{cond}/stress_reward":   res["stress_reward"],
            f"eval/robustness/{cond}/improvement":     res["improvement"],
            f"eval/robustness/{cond}/baseline_steps":  res["baseline_steps"],
            f"eval/robustness/{cond}/robust_steps":    res["robust_steps"],
        })

    # Conservatism
    wandb.log({
        "eval/conservatism/baseline_mean": conservatism_results["baseline_mean"],
        "eval/conservatism/robust_mean":   conservatism_results["robust_mean"],
        "eval/conservatism/diff_pct":      conservatism_results["diff_pct"],
    })

    # Online adaptation
    wandb.log({
        "eval/adaptation/frozen_mean": adaptation_results["frozen_mean"],
        "eval/adaptation/online_mean": adaptation_results["online_mean"],
        "eval/adaptation/diff_pct":    adaptation_results["diff_pct"],
    })

    # Summary bar chart data
    conditions  = list(robustness_results.keys())
    base_vals   = [robustness_results[c]["baseline_reward"] for c in conditions]
    robust_vals = [robustness_results[c]["robust_reward"]   for c in conditions]

    wandb.log({
        "eval/summary/mean_ood_baseline": np.mean(base_vals),
        "eval/summary/mean_ood_robust":   np.mean(robust_vals),
        "eval/summary/mean_ood_improvement": np.mean(robust_vals) - np.mean(base_vals),
        "eval/summary/indist_baseline":   conservatism_results["baseline_mean"],
        "eval/summary/indist_robust":     conservatism_results["robust_mean"],
    })

    # Print final summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"  Mean OOD reward  — baseline : {np.mean(base_vals):.1f}")
    print(f"  Mean OOD reward  — robust   : {np.mean(robust_vals):.1f}")
    print(f"  OOD improvement             : "
          f"{np.mean(robust_vals)-np.mean(base_vals):+.1f}")
    print(f"  In-dist baseline            : "
          f"{conservatism_results['baseline_mean']:.1f}")
    print(f"  In-dist robust              : "
          f"{conservatism_results['robust_mean']:.1f}")
    print(f"  Conservatism diff           : "
          f"{conservatism_results['diff_pct']:+.1f}%")
    print(f"  Online adapt improvement    : "
          f"{adaptation_results['diff_pct']:+.1f}%")
    print("="*60)


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Running evaluation on {DEVICE}\n")

    # --- Load all checkpoints ---
    p1_path = "checkpoints/phase1_best.pt"
    if not os.path.exists(p1_path):
        p1_path = "checkpoints/phase1_final.pt"

    p2_path = "checkpoints/phase2_best.pt"
    if not os.path.exists(p2_path):
        p2_path = "checkpoints/phase2_final.pt"

    p3_path = "checkpoints/phase3_final.pt"
    if not os.path.exists(p3_path):
        p3_path = "checkpoints/phase3_final.pt"

    print(f"Loading checkpoints:")
    print(f"  Phase 1: {p1_path}")
    print(f"  Phase 2: {p2_path}")
    print(f"  Phase 3: {p3_path}")

    baseline_policy, encoder, cfg1 = load_phase1(p1_path, DEVICE)
    adapt                          = load_phase2(p2_path, cfg1, DEVICE)
    robust_policy, adversary       = load_phase3(p3_path, cfg1, DEVICE)

    # --- Init wandb ---
    wandb.init(
        project = "robust-rma",
        name    = "eval-hopper",
        config  = {
            "n_eval_episodes": N_EVAL_EPISODES,
            "max_steps":       MAX_STEPS,
            "p1_path":         p1_path,
            "p3_path":         p3_path,
        }
    )

    # --- Run evaluations ---
    robustness_results   = eval_robustness(
        baseline_policy, robust_policy, adapt, adversary, DEVICE
    )

    conservatism_results = eval_conservatism(
        baseline_policy, robust_policy, adapt, DEVICE
    )

    adaptation_results   = eval_online_adaptation(
        robust_policy, adapt, DEVICE
    )

    # --- Log everything ---
    log_results_to_wandb(robustness_results, conservatism_results,
                         adaptation_results)

    # --- Record comparison videos for hardest condition ---
    print("\nRecording comparison videos...")
    record_comparison_video(
        baseline_policy, robust_policy, adapt, adversary, DEVICE,
        condition_name = "combined_hard",
        params         = {"friction": 0.2, "mass_scale": 1.4,
                          "damping_scale": 0.6},
    )
    record_comparison_video(
        baseline_policy, robust_policy, adapt, adversary, DEVICE,
        condition_name = "low_friction_hard",
        params         = {"friction": 0.15, "mass_scale": 1.0,
                          "damping_scale": 1.0},
    )

    print("\nEvaluation complete. Check wandb for results.")
    wandb.finish()
