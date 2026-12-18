"""
PPO Policy Training Pipeline for Multi-Agent Disaster Relief using Stable-Baselines3.
Uses a training-only reward-shaping wrapper so env/disaster_env.py and agents/rl_utils.py
(obs_dim=52, raw step rewards, and unit tests) remain completely untouched.
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

# Ensure local module priority
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import gymnasium as gym
except ImportError:
    import gym

from agents.greedy_agent import manhattan_distance
from agents.rl_utils import DisasterGymWrapper
from env.constants import ACTION_DROPOFF, ACTION_PICKUP, ACTION_STAY


def _nearest_target_distance(env: Any, agent: Any) -> Optional[int]:
    """Returns Manhattan distance to nearest shelter (carrying) or uncarried active victim (idle)."""
    if len(agent.inventory) > 0:
        if not env.shelters:
            return None
        return min(manhattan_distance(agent.pos, s) for s in env.shelters)

    carried_ids = {
        v.id
        for a in env.agents
        for v in (a.inventory or ([a.carrying_victim] if a.carrying_victim is not None else []))
    }
    active_victims = [
        v for v in env.victims
        if not v.rescued and not v.died and v.id not in carried_ids
    ]
    if not active_victims:
        return None
    return min(manhattan_distance(agent.pos, v.pos) for v in active_victims)


class ShapedDisasterWrapper(gym.Wrapper):
    """
    Training-only wrapper adding potential-based signed distance deltas, no-op penalties,
    and rolling deterministic episode seeds for layout generalization.
    """

    def __init__(self, env: DisasterGymWrapper, base_seed: int = 7):
        super().__init__(env)
        self.base_seed = base_seed
        self._episode_idx = 0

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        if seed is None:
            ep_seed = self.base_seed + self._episode_idx
            self._episode_idx += 1
        else:
            ep_seed = seed
        return self.env.reset(seed=ep_seed, options=options)

    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        base_env = self.env.env
        if hasattr(action, "__len__"):
            joint_actions = [int(a) for a in action]
        else:
            joint_actions = [int(action)] * base_env.num_agents

        prev_carrying: List[bool] = []
        prev_inv_len: List[int] = []
        prev_dists: List[Optional[int]] = []
        for a in base_env.agents:
            inv_len = len(a.inventory)
            prev_inv_len.append(inv_len)
            prev_carrying.append(inv_len > 0)
            prev_dists.append(_nearest_target_distance(base_env, a))

        obs, reward, terminated, truncated, info = self.env.step(action)

        shaping = 0.0
        for i, a in enumerate(base_env.agents):
            curr_inv_len = len(a.inventory)
            curr_carrying = curr_inv_len > 0
            act = joint_actions[i] if i < len(joint_actions) else ACTION_STAY

            # Penalize no-ops so staying/spamming invalid pickup/dropoff isn't cheaper than moving
            if act == ACTION_STAY:
                shaping -= 0.03
            elif act == ACTION_PICKUP and curr_inv_len <= prev_inv_len[i]:
                shaping -= 0.02
            elif act == ACTION_DROPOFF and curr_inv_len >= prev_inv_len[i]:
                shaping -= 0.02

            # Signed distance delta only when carrying state is unchanged (prevents transition jumps)
            if curr_carrying == prev_carrying[i]:
                curr_dist = _nearest_target_distance(base_env, a)
                if prev_dists[i] is not None and curr_dist is not None:
                    alpha = 0.15 if curr_carrying else 0.10
                    shaping += alpha * float(prev_dists[i] - curr_dist)

        return obs, float(reward) + shaping, terminated, truncated, info


def train_ppo(
    timesteps: int = 100000,
    model_save_path: str = "models/ppo_agent.zip",
    seed: int = 7,
    max_steps: int = 60,
):
    print("=" * 65)
    print("AEGISCOORD // PPO REINFORCEMENT LEARNING BASELINE (SHAPED)")
    print(f"Target Timesteps: {timesteps} | Seed: {seed} | Max Steps: {max_steps} | Save Path: {model_save_path}")
    print("=" * 65)

    try:
        from stable_baselines3 import PPO
    except ImportError:
        print("[ERROR] stable_baselines3 is not installed. Run: pip install stable-baselines3")
        return

    # Match default API/CLI configuration (num_agents=3, max_victims=8 -> obs_dim=52)
    raw_env = DisasterGymWrapper(
        grid_size=10,
        num_agents=3,
        max_victims=8,
        seed=seed,
        max_steps=max_steps,
    )
    env = ShapedDisasterWrapper(raw_env, base_seed=seed)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=128,
        n_epochs=8,
        gamma=0.99,
        ent_coef=0.02,
        seed=seed,
        verbose=1,
    )

    print("\nStarting PPO optimization...")
    model.learn(total_timesteps=timesteps)

    os.makedirs(os.path.dirname(os.path.abspath(model_save_path)), exist_ok=True)
    model.save(model_save_path)
    print(f"\n[SUCCESS] Model successfully trained and saved to {model_save_path}")

    # Evaluate 1 held-out episode on unshaped raw_env
    obs, _ = raw_env.reset(seed=123)
    total_reward = 0.0
    for _ in range(40):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = raw_env.step(action)
        total_reward += float(reward)
        if terminated or truncated:
            break

    print(
        f"Evaluation Test Episode (seed=123, 40 steps) | Raw Reward: {total_reward:.2f} "
        f"| Rescued: {raw_env.env.total_rescued} | Casualties: {raw_env.env.total_died}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PPO Training Pipeline (Shaped)")
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--save-path", type=str, default="models/ppo_agent.zip")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=60)
    args = parser.parse_args()

    train_ppo(
        timesteps=args.timesteps,
        model_save_path=args.save_path,
        seed=args.seed,
        max_steps=args.max_steps,
    )
