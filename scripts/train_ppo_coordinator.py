"""
Training Pipeline for Hierarchical PPO Macro-Coordinator (models/ppo_coordinator.zip).
Trains a parameter-shared SB3 PPO policy that assigns unclaimed victims to idle agents
while TaskExecutor handles A* navigation, collision avoidance, and shelter dropoffs.
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

# Ensure local module priority
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces

from agents.simple_executor import TaskExecutor
from coordinator.ppo_coordinator import (
    DEFAULT_MODEL_PATH,
    MAX_CANDIDATES,
    OBS_DIM,
    encode_assignment_obs,
    extract_obstacles,
    get_candidate_victims,
    get_carried_ids,
)
from env.disaster_env import DisasterReliefEnv


class MacroAssignEnv(gym.Env):
    """
    Single-agent-per-decision Gymnasium wrapper for hierarchical task assignment.
    Each step picks one candidate victim slot [0..MAX_CANDIDATES-1] or wait (MAX_CANDIDATES)
    for the next idle agent without an active target; once all idle agents decide,
    TaskExecutor and DisasterReliefEnv advance by 1 tick.
    """

    def __init__(
        self,
        grid_size: int = 10,
        num_agents: int = 3,
        max_victims: int = 8,
        num_obstacles: int = 8,
        max_steps: int = 40,
        base_seed: int = 1000,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_agents = num_agents
        self.max_victims = max_victims
        self.num_obstacles = num_obstacles
        self.max_steps = max_steps
        self.base_seed = base_seed
        self._episode_idx = 0

        self.observation_space = spaces.Box(
            low=-1.0,
            high=2.0,
            shape=(OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(MAX_CANDIDATES + 1)

        self.env = DisasterReliefEnv(
            grid_size=grid_size,
            num_agents=num_agents,
            max_victims=max_victims,
            num_obstacles=num_obstacles,
            seed=base_seed,
        )
        self.executor = TaskExecutor(num_agents=num_agents)
        self._pending_agents: List[int] = []
        self._claimed_vids: Set[int] = set()
        self._current_obs: Dict[str, Any] = {}
        self._current_candidates: List[Tuple[Dict[str, Any], float]] = []

    def _prepare_tick(self) -> Tuple[bool, float]:
        """Advances environment through ticks with no idle agents needing decisions."""
        auto_reward = 0.0
        while True:
            self._current_obs = self.env.get_observation()
            agents_data = self._current_obs.get("agents", [])
            carried_vids = get_carried_ids(agents_data)
            active_vids = {
                int(v["id"])
                for v in self._current_obs.get("victims", [])
                if not v.get("rescued", False)
                and not v.get("died", False)
                and int(v["id"]) not in carried_vids
            }
            obstacles = extract_obstacles(self._current_obs)

            self._claimed_vids = set()
            self._pending_agents = []
            for aid, agent in enumerate(self.env.agents):
                target_vid = self.executor._targets[aid]
                self_carried = {v.id for v in agent.inventory}
                if target_vid is not None:
                    if target_vid not in active_vids and target_vid not in self_carried:
                        self.executor.set_assignment(aid, None)
                    else:
                        self._claimed_vids.add(target_vid)

                if self.executor._targets[aid] is None and len(agent.inventory) < agent.max_capacity:
                    cands = get_candidate_victims(
                        self._current_obs,
                        agent.pos,
                        self._claimed_vids,
                        obstacles,
                        self.grid_size,
                    )
                    if len(agent.inventory) > 0:
                        cands = [(v, d) for v, d in cands if d <= 1.0]
                    if cands:
                        self._pending_agents.append(aid)

            if self._pending_agents:
                return False, auto_reward

            actions = self.executor.act(self._current_obs)
            _, rewards, done, _ = self.env.step(actions)
            auto_reward += float(sum(rewards))
            if done or self.env.step_count >= self.max_steps:
                return True, auto_reward

    def _build_current_obs(self) -> np.ndarray:
        if not self._pending_agents:
            return np.zeros((OBS_DIM,), dtype=np.float32)
        aid = self._pending_agents[0]
        agent_dict = self._current_obs["agents"][aid]
        obstacles = extract_obstacles(self._current_obs)
        self._current_candidates = get_candidate_victims(
            self._current_obs,
            (int(agent_dict["pos"][0]), int(agent_dict["pos"][1])),
            self._claimed_vids,
            obstacles,
            self.grid_size,
        )
        if len(self.env.agents[aid].inventory) > 0:
            self._current_candidates = [(v, d) for v, d in self._current_candidates if d <= 1.0]
        return encode_assignment_obs(self._current_obs, agent_dict, self._current_candidates)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is None:
            ep_seed = self.base_seed + self._episode_idx
            self._episode_idx += 1
        else:
            ep_seed = seed

        self.env.reset(seed=ep_seed)
        self.executor = TaskExecutor(num_agents=self.num_agents)
        done, _ = self._prepare_tick()
        if done:
            return np.zeros((OBS_DIM,), dtype=np.float32), {}
        return self._build_current_obs(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        slot = int(action)
        step_reward = 0.0
        aid = self._pending_agents.pop(0)
        num_valid = len(self._current_candidates)

        if 0 <= slot < num_valid:
            victim_dict, dist = self._current_candidates[slot]
            vid = int(victim_dict["id"])
            urgency = float(victim_dict.get("urgency", 1.0))
            self.executor.set_assignment(aid, f"rescue V{vid}")
            self._claimed_vids.add(vid)
            # Immediate dense signal matching coordination objective: prefer urgent, nearby victims
            step_reward += (0.5 * urgency) - (0.15 * dist)
        elif slot == MAX_CANDIDATES:
            # Discourage leaving an idle agent unassigned while reachable victims exist
            step_reward -= 0.5
        else:
            # Empty/invalid slot penalty
            step_reward -= 0.75

        # Refresh pending list in case earlier decision claimed the last candidate for later agents
        while self._pending_agents:
            next_aid = self._pending_agents[0]
            next_agent = self.env.agents[next_aid]
            obstacles = extract_obstacles(self._current_obs)
            cands = get_candidate_victims(
                self._current_obs,
                next_agent.pos,
                self._claimed_vids,
                obstacles,
                self.grid_size,
            )
            if len(next_agent.inventory) > 0:
                cands = [(v, d) for v, d in cands if d <= 1.0]
            if cands:
                return self._build_current_obs(), step_reward, False, False, {}
            self._pending_agents.pop(0)

        # All idle agents decided -> advance real simulation until next decision point
        actions = self.executor.act(self._current_obs)
        _, rewards, env_done, info = self.env.step(actions)
        step_reward += float(sum(rewards))

        if env_done or self.env.step_count >= self.max_steps:
            return (
                np.zeros((OBS_DIM,), dtype=np.float32),
                step_reward,
                bool(env_done),
                bool(self.env.step_count >= self.max_steps and not env_done),
                info,
            )

        done_after, auto_reward = self._prepare_tick()
        step_reward += auto_reward
        if done_after:
            return (
                np.zeros((OBS_DIM,), dtype=np.float32),
                step_reward,
                bool(self.env.step_count < self.max_steps),
                bool(self.env.step_count >= self.max_steps),
                info,
            )
        return self._build_current_obs(), step_reward, False, False, info


def train_ppo_coordinator(
    timesteps: int = 50000,
    model_save_path: str = DEFAULT_MODEL_PATH,
    seed: int = 7,
    max_steps: int = 40,
) -> None:
    print("=" * 68)
    print("AEGISCOORD // HIERARCHICAL PPO TASK ASSIGNER TRAINING")
    print(f"Timesteps: {timesteps} | Seed: {seed} | Max Steps: {max_steps} | Save: {model_save_path}")
    print("=" * 68)

    from stable_baselines3 import PPO

    # Train on seeds >= 1000 so benchmark seeds [42, 101, 202, 303, 404] are held out
    env = MacroAssignEnv(
        grid_size=10,
        num_agents=3,
        max_victims=8,
        num_obstacles=8,
        max_steps=max_steps,
        base_seed=1000,
    )

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=128,
        n_epochs=8,
        gamma=0.99,
        ent_coef=0.01,
        seed=seed,
        verbose=1,
    )

    print("\nStarting Hierarchical PPO optimization...")
    model.learn(total_timesteps=timesteps)

    os.makedirs(os.path.dirname(os.path.abspath(model_save_path)), exist_ok=True)
    model.save(model_save_path)
    print(f"\n[SUCCESS] Hierarchical PPO coordinator saved to {model_save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hierarchical PPO Task Assigner Trainer")
    parser.add_argument("--timesteps", type=int, default=50000)
    parser.add_argument("--save-path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=40)
    args = parser.parse_args()

    train_ppo_coordinator(
        timesteps=args.timesteps,
        model_save_path=args.save_path,
        seed=args.seed,
        max_steps=args.max_steps,
    )
