"""
Quick sanity check — verifies all models instantiate and
forward pass without errors. Run this before starting training.

Usage:
    python test_models.py
"""

import torch
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import BasePolicy, EnvEncoder, AdaptationModule, HistoryBuffer, Decoder, Adversary

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {DEVICE}\n")

B            = 4      # batch size
OBS_DIM      = 11
ACTION_DIM   = 3
Z_DIM        = 4
E_DIM        = 3
HISTORY_LEN  = 20


def test_base_policy():
    print("--- BasePolicy ---")
    model = BasePolicy(OBS_DIM, ACTION_DIM, Z_DIM).to(DEVICE)
    obs   = torch.randn(B, OBS_DIM).to(DEVICE)
    a_prev= torch.randn(B, ACTION_DIM).to(DEVICE)
    z     = torch.randn(B, Z_DIM).to(DEVICE)

    mean, std = model(obs, a_prev, z)
    assert mean.shape == (B, ACTION_DIM), f"Expected ({B},{ACTION_DIM}), got {mean.shape}"
    assert std.shape  == (B, ACTION_DIM)
    print(f"  forward pass : mean {mean.shape}, std {std.shape} ✓")

    # Single step inference
    a, lp = model.get_action(
        obs[0].cpu().numpy(),
        a_prev[0].cpu().numpy(),
        z[0].cpu().numpy()
    )
    print(f"  get_action   : action {a.shape}, log_prob {lp.shape} ✓")
    params = sum(p.numel() for p in model.parameters())
    print(f"  parameters   : {params:,}")


def test_env_encoder():
    print("\n--- EnvEncoder ---")
    model = EnvEncoder(E_DIM, Z_DIM).to(DEVICE)
    e     = torch.randn(B, E_DIM).to(DEVICE)

    z = model(e)
    assert z.shape == (B, Z_DIM), f"Expected ({B},{Z_DIM}), got {z.shape}"
    print(f"  forward pass : z {z.shape} ✓")

    z_np = model.encode(np.random.randn(E_DIM).astype(np.float32))
    print(f"  encode (np)  : {z_np.shape} ✓")
    params = sum(p.numel() for p in model.parameters())
    print(f"  parameters   : {params:,}")


def test_adaptation_module():
    print("\n--- AdaptationModule ---")
    model = AdaptationModule(OBS_DIM, ACTION_DIM, Z_DIM, HISTORY_LEN).to(DEVICE)

    obs_h = torch.randn(B, HISTORY_LEN, OBS_DIM).to(DEVICE)
    act_h = torch.randn(B, HISTORY_LEN, ACTION_DIM).to(DEVICE)

    z_hat = model(obs_h, act_h)
    assert z_hat.shape == (B, Z_DIM), f"Expected ({B},{Z_DIM}), got {z_hat.shape}"
    print(f"  forward pass : z_hat {z_hat.shape} ✓")

    # Test history buffer
    buf = HistoryBuffer(HISTORY_LEN, OBS_DIM, ACTION_DIM)
    for _ in range(25):   # push more than buffer length
        buf.push(np.random.randn(OBS_DIM), np.random.randn(ACTION_DIM))
    obs_buf, act_buf = buf.get()
    assert obs_buf.shape == (HISTORY_LEN, OBS_DIM)
    print(f"  HistoryBuffer: obs {obs_buf.shape}, act {act_buf.shape} ✓")

    z_np = model.estimate(obs_buf, act_buf)
    assert z_np.shape == (Z_DIM,)
    print(f"  estimate (np): {z_np.shape} ✓")
    params = sum(p.numel() for p in model.parameters())
    print(f"  parameters   : {params:,}")


def test_decoder():
    print("\n--- Decoder ---")
    model  = Decoder(Z_DIM, E_DIM).to(DEVICE)
    z_hat  = torch.randn(B, Z_DIM).to(DEVICE)

    e_hat = model(z_hat)
    assert e_hat.shape == (B, E_DIM)
    assert e_hat.abs().max().item() <= 1.0 + 1e-5, "Tanh output should be in [-1,1]"
    print(f"  forward pass : e_hat {e_hat.shape}, range [{e_hat.min():.2f}, {e_hat.max():.2f}] ✓")

    e_np = model.decode(np.random.randn(Z_DIM).astype(np.float32))
    print(f"  decode (np)  : {e_np.shape} ✓")
    params = sum(p.numel() for p in model.parameters())
    print(f"  parameters   : {params:,}")


def test_adversary():
    print("\n--- Adversary ---")
    eps   = 0.1
    model = Adversary(OBS_DIM, ACTION_DIM, epsilon=eps).to(DEVICE)
    obs   = torch.randn(B, OBS_DIM).to(DEVICE)

    mean, std = model(obs)
    assert mean.shape == (B, ACTION_DIM)
    assert mean.abs().max().item() <= eps + 1e-5, "Perturbation should be clipped to epsilon"
    print(f"  forward pass : mean {mean.shape}, max |δ| = {mean.abs().max().item():.4f} ✓")

    delta, lp = model.get_perturbation(obs[0].cpu().numpy())
    print(f"  get_perturb  : delta {delta.shape}, log_prob {lp.shape} ✓")
    params = sum(p.numel() for p in model.parameters())
    print(f"  parameters   : {params:,}")


def test_full_rollout_step():
    """Simulate one step of the full pipeline: µ → π → ϕ → decoder → adversary"""
    print("\n--- Full Pipeline Step ---")

    policy  = BasePolicy(OBS_DIM, ACTION_DIM, Z_DIM).to(DEVICE)
    encoder = EnvEncoder(E_DIM, Z_DIM).to(DEVICE)
    adapt   = AdaptationModule(OBS_DIM, ACTION_DIM, Z_DIM, HISTORY_LEN).to(DEVICE)
    decoder = Decoder(Z_DIM, E_DIM).to(DEVICE)
    adv     = Adversary(OBS_DIM, ACTION_DIM).to(DEVICE)
    buf     = HistoryBuffer(HISTORY_LEN, OBS_DIM, ACTION_DIM)

    # Fake env state
    e_t     = np.array([0.5, -0.1, 0.3], dtype=np.float32)  # normalised env factors
    obs     = np.random.randn(OBS_DIM).astype(np.float32)
    a_prev  = np.zeros(ACTION_DIM, dtype=np.float32)

    # Phase 1 path: privileged z from encoder
    z_t     = encoder.encode(e_t)
    a_t, _  = policy.get_action(obs, a_prev, z_t)
    print(f"  Phase 1 path : z_t={z_t.round(3)}, a_t={a_t.detach().cpu().numpy().round(3)} ✓")

    # Phase 2 path: z estimated from history
    buf.push(obs, a_prev)
    obs_buf, act_buf = buf.get()
    z_hat   = adapt.estimate(obs_buf, act_buf)
    a_t2, _ = policy.get_action(obs, a_prev, z_hat)
    print(f"  Phase 2 path : z_hat={z_hat.round(3)}, a_t={a_t2.detach().cpu().numpy().round(3)} ✓")

    # Decoder: z_hat → e_hat
    e_hat = decoder.decode(z_hat)
    print(f"  Decoder      : e_hat={e_hat.round(3)} (true e_t={e_t.round(3)}) ✓")

    # Adversary perturbation
    delta, _ = adv.get_perturbation(obs)
    a_perturbed = a_t2.detach().cpu().numpy() + delta.detach().cpu().numpy()
    print(f"  Adversary    : delta={delta.detach().cpu().numpy().round(3)} ✓")
    print(f"  Perturbed a  : {a_perturbed.round(3)} ✓")


if __name__ == "__main__":
    test_base_policy()
    test_env_encoder()
    test_adaptation_module()
    test_decoder()
    test_adversary()
    test_full_rollout_step()
    print("\n✅  All model checks passed.")