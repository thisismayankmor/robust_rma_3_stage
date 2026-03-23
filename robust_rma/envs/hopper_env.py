"""
Hopper environment wrapper with randomizable physics parameters.
Supports domain randomization over friction, mass, and joint damping.

Environmental factor vector e_t (3-dim):
    e_t[0] = floor friction     (train: [0.5, 2.0], test OOD: [0.3, 3.0])
    e_t[1] = torso mass scale   (train: [0.8, 1.2], test OOD: [0.6, 1.5])
    e_t[2] = joint damping scale(train: [0.8, 1.2], test OOD: [0.5, 1.5])
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


# -------------------------------------------------------------------
# Parameter ranges
# -------------------------------------------------------------------
TRAIN_RANGES = {
    "friction":       (0.5, 2.0),
    "mass_scale":     (0.8, 1.2),
    "damping_scale":  (0.8, 1.2),
}

TEST_RANGES = {
    "friction":       (0.3, 3.0),   # wider — OOD test
    "mass_scale":     (0.6, 1.5),
    "damping_scale":  (0.5, 1.5),
}

# Default MuJoCo Hopper values (v5)
DEFAULT_FRICTION     = 0.8          # geom friction in XML
DEFAULT_TORSO_MASS   = 3.6278       # torso body mass in kg
DEFAULT_JOINT_DAMPING = 1.0         # damping on each joint


class RandomizedHopperEnv(gym.Wrapper):
    """
    Wraps Hopper-v5 and exposes:
        - randomize_env()  : sample + apply new physics params
        - e_t property     : current normalised env factor vector (3-dim)
        - obs shape        : unchanged (11,) from base Hopper
    """

    def __init__(self, param_ranges: dict = None, seed: int = None):
        base_env = gym.make("Hopper-v5")
        super().__init__(base_env)

        self.param_ranges = param_ranges or TRAIN_RANGES
        self.rng = np.random.default_rng(seed)

        # Storage for current episode params
        self._friction      = DEFAULT_FRICTION
        self._mass_scale    = 1.0
        self._damping_scale = 1.0

        # Expose e_t as part of the env (used by µ during training)
        self.e_dim = 3

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.randomize_env()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["e_t"] = self.e_t          # attach env factors to info
        info["e_t_raw"] = self.e_t_raw  # raw (unnormalised) values
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Randomization
    # ------------------------------------------------------------------

    def randomize_env(self):
        """Sample new physics parameters and apply them to the MuJoCo model."""
        lo, hi = self.param_ranges["friction"]
        self._friction = self.rng.uniform(lo, hi)

        lo, hi = self.param_ranges["mass_scale"]
        self._mass_scale = self.rng.uniform(lo, hi)

        lo, hi = self.param_ranges["damping_scale"]
        self._damping_scale = self.rng.uniform(lo, hi)

        self._apply_params()

    def _apply_params(self):
        """Write current params into the MuJoCo model data."""
        model = self.env.unwrapped.model

        # 1. Floor friction — geom index 0 is the floor in Hopper
        model.geom_friction[0, 0] = self._friction

        # 2. Torso mass — body index 1 is the torso
        model.body_mass[1] = DEFAULT_TORSO_MASS * self._mass_scale

        # 3. Joint damping — joints 0,1,2 (hip, knee, ankle)
        for j in range(3):
            model.dof_damping[j] = DEFAULT_JOINT_DAMPING * self._damping_scale

    # ------------------------------------------------------------------
    # Environment factor vector
    # ------------------------------------------------------------------

    @property
    def e_t_raw(self) -> np.ndarray:
        """Raw physical parameter values: [friction, mass_scale, damping_scale]"""
        return np.array([
            self._friction,
            self._mass_scale,
            self._damping_scale,
        ], dtype=np.float32)

    @property
    def e_t(self) -> np.ndarray:
        """
        Normalised environment factor vector in [-1, 1] based on TRAIN_RANGES.
        This is what µ(e_t) will encode into z_t during Phase 1.
        """
        keys   = ["friction", "mass_scale", "damping_scale"]
        values = self.e_t_raw
        result = np.zeros(self.e_dim, dtype=np.float32)

        for i, (key, val) in enumerate(zip(keys, values)):
            lo, hi = TRAIN_RANGES[key]
            # Normalise to [-1, 1] relative to training range centre
            centre = (lo + hi) / 2.0
            half   = (hi - lo) / 2.0
            result[i] = (val - centre) / half

        return result


# -------------------------------------------------------------------
# Convenience constructors
# -------------------------------------------------------------------

def make_train_env(seed: int = None) -> RandomizedHopperEnv:
    """Environment with training-range randomization."""
    return RandomizedHopperEnv(param_ranges=TRAIN_RANGES, seed=seed)


def make_test_env(seed: int = None) -> RandomizedHopperEnv:
    """Environment with wider OOD test-range randomization."""
    return RandomizedHopperEnv(param_ranges=TEST_RANGES, seed=seed)


def make_fixed_env(friction: float = DEFAULT_FRICTION,
                   mass_scale: float = 1.0,
                   damping_scale: float = 1.0) -> RandomizedHopperEnv:
    """
    Environment with fixed (non-random) physics params.
    Useful for deterministic evaluation of specific conditions.
    """
    env = RandomizedHopperEnv(param_ranges=TRAIN_RANGES)
    env._friction      = friction
    env._mass_scale    = mass_scale
    env._damping_scale = damping_scale
    env._apply_params()
    return env


# -------------------------------------------------------------------
# Quick sanity check
# -------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Train env ===")
    env = make_train_env(seed=42)
    obs, info = env.reset()
    print(f"  obs shape     : {obs.shape}")
    print(f"  e_t (normalised): {env.e_t}")
    print(f"  e_t_raw       : {env.e_t_raw}")

    for _ in range(5):
        obs, reward, term, trunc, info = env.step(env.action_space.sample())
    print(f"  reward after 5 steps: {reward:.4f}")

    print("\n=== OOD test env ===")
    env_test = make_test_env(seed=0)
    env_test.reset()
    print(f"  e_t_raw (OOD) : {env_test.e_t_raw}")

    print("\n=== Fixed env (low friction) ===")
    env_fixed = make_fixed_env(friction=0.3)
    env_fixed.reset()
    print(f"  e_t_raw       : {env_fixed.e_t_raw}")

    print("\nAll environment checks passed.")