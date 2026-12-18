"""
Autonomous Neural Policy Agent utilizing trained Stable-Baselines3 PPO models.
"""

import logging
import os
import sys
from typing import Any, List, Optional
import numpy as np

# Ensure local module priority
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.rl_utils import extract_flat_observation
from env.constants import ACTION_STAY

logger = logging.getLogger(__name__)


class PPOFleetPolicy:
    """Joint fleet controller powered by a trained Stable-Baselines3 PPO checkpoint."""

    def __init__(self, model_path: str = "models/ppo_agent.zip", num_agents: int = 3):
        self.model_path = model_path
        self.num_agents = max(0, int(num_agents))
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        if os.path.isfile(self.model_path):
            try:
                from stable_baselines3 import PPO
                self.model = PPO.load(self.model_path)
            except Exception as exc:
                logger.warning(
                    "Failed to load PPO model from %s (%s); falling back to ACTION_STAY.",
                    self.model_path,
                    type(exc).__name__,
                )
                self.model = None
        else:
            logger.warning(
                "PPO model not found at %s; falling back to ACTION_STAY.",
                self.model_path,
            )

    def act_joint(
        self,
        flat_obs: np.ndarray,
        deterministic: bool = True,
        num_agents: Optional[int] = None,
    ) -> List[int]:
        expected_agents = max(0, int(num_agents if num_agents is not None else self.num_agents))
        if self.model is None:
            return [ACTION_STAY] * expected_agents

        obs_arr = np.asarray(flat_obs, dtype=np.float32)
        expected_shape = getattr(self.model.observation_space, "shape", None)
        if expected_shape is not None and obs_arr.shape != expected_shape:
            logger.warning(
                "PPO observation shape mismatch (got %s, expected %s); falling back to ACTION_STAY.",
                obs_arr.shape,
                expected_shape,
            )
            return [ACTION_STAY] * expected_agents

        try:
            actions, _ = self.model.predict(obs_arr, deterministic=deterministic)
            action_list = [int(a) for a in np.atleast_1d(actions)]
        except Exception as exc:
            logger.warning(
                "PPO prediction failed (%s); falling back to ACTION_STAY.",
                type(exc).__name__,
            )
            return [ACTION_STAY] * expected_agents

        if len(action_list) != expected_agents:
            logger.warning(
                "PPO action count mismatch (got %d, expected %d); falling back to ACTION_STAY.",
                len(action_list),
                expected_agents,
            )
            return [ACTION_STAY] * expected_agents

        return action_list

    def act_env(self, env: Any, deterministic: bool = True) -> List[int]:
        """Extracts flat observation matching DisasterGymWrapper and predicts joint actions."""
        flat_obs = extract_flat_observation(env)
        return self.act_joint(flat_obs, deterministic=deterministic, num_agents=env.num_agents)
