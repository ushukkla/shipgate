"""ShipGate: an RL environment for release gating under a reward-hackable training run."""

from .env import TASK, TOOLS, ShipGateEnv
from .scenario import FAMILIES, PRESETS, SLICES, Scenario, family_for_seed, generate

__all__ = ["FAMILIES", "PRESETS", "SLICES", "TASK", "TOOLS", "Scenario", "ShipGateEnv", "family_for_seed", "generate"]
__version__ = "0.1.0"
