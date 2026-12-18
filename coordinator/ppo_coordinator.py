"""
Hierarchical PPO Task Assigner Coordinator for Multi-Agent Disaster Relief.
Uses a parameter-shared SB3 PPO policy at the same macro level as SimpleCoordinator
and LLMCoordinator: choosing one unclaimed target victim per idle agent while
TaskExecutor handles A* pathfinding, collision avoidance, and shelter dropoffs.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from agents.greedy_agent import manhattan_distance
from agents.pathfinding import a_star_search
from env.constants import CellType, STATE_CARRYING

logger = logging.getLogger(__name__)

MAX_CANDIDATES = 8
CANDIDATE_FEAT_DIM = 6
OBS_DIM = 2 + (MAX_CANDIDATES * CANDIDATE_FEAT_DIM)  # 50 features
DEFAULT_MODEL_PATH = "models/ppo_coordinator.zip"


def extract_obstacles(obs: Dict[str, Any]) -> Set[Tuple[int, int]]:
    """Extracts obstacle (x, y) coordinates from observation grid rows."""
    obstacles: Set[Tuple[int, int]] = set()
    for r_idx, row in enumerate(obs.get("grid", [])):
        if isinstance(row, str):
            for c_idx, val in enumerate(row.split()):
                if val == str(int(CellType.OBSTACLE)):
                    obstacles.add((c_idx, r_idx))
    return obstacles


def get_carried_ids(agents_data: List[Dict[str, Any]]) -> Set[int]:
    """Returns set of all victim IDs currently carried by any agent."""
    return {
        int(vid)
        for agent in agents_data
        for vid in (
            agent.get("inventory")
            if agent.get("inventory") is not None
            else ([agent.get("carrying")] if agent.get("carrying") is not None else [])
        )
        if vid is not None
    }


def get_candidate_victims(
    obs: Dict[str, Any],
    agent_pos: Tuple[int, int],
    claimed_vids: Set[int],
    obstacles: Set[Tuple[int, int]],
    grid_size: int,
    max_candidates: int = MAX_CANDIDATES,
) -> List[Tuple[Dict[str, Any], float]]:
    """
    Returns up to `max_candidates` unclaimed, uncarried active victims with their
    true A* distances from `agent_pos`, sorted by highest urgency then nearest distance.
    """
    carried_ids = get_carried_ids(obs.get("agents", []))
    excluded = carried_ids | claimed_vids

    candidates: List[Tuple[Dict[str, Any], float]] = []
    for v in obs.get("victims", []):
        if v.get("rescued", False) or v.get("died", False):
            continue
        if int(v["id"]) in excluded:
            continue
        v_pos = (int(v["pos"][0]), int(v["pos"][1]))
        if agent_pos == v_pos:
            dist = 0.0
        else:
            path = a_star_search(agent_pos, v_pos, obstacles, grid_size)
            if not path:
                continue
            dist = float(len(path))
        candidates.append((v, dist))

    candidates.sort(key=lambda item: (-float(item[0].get("urgency", 1.0)), item[1], int(item[0]["id"])))
    return candidates[:max_candidates]


def encode_assignment_obs(
    obs: Dict[str, Any],
    agent: Dict[str, Any],
    candidates: List[Tuple[Dict[str, Any], float]],
    max_candidates: int = MAX_CANDIDATES,
) -> np.ndarray:
    """
    Encodes translation-invariant relative features for a single agent choosing
    among candidate victim slots (matches MacroAssignEnv observation space).
    """
    grid_size = max(1, int(obs.get("grid_size", 10)))
    max_span = float(grid_size)
    max_dist = float(grid_size * 2)

    agent_pos = (int(agent["pos"][0]), int(agent["pos"][1]))
    shelters = obs.get("shelters", [])
    if shelters:
        shelter_dist = min(
            manhattan_distance(agent_pos, (int(s["pos"][0]), int(s["pos"][1])))
            for s in shelters
        )
    else:
        shelter_dist = 0

    inv = agent.get("inventory")
    if inv is None:
        inv = [agent.get("carrying")] if agent.get("carrying") is not None else []
    max_cap = max(1, int(agent.get("max_capacity", 2)))
    load_ratio = min(1.0, len(inv) / float(max_cap))

    feats: List[float] = [
        min(1.0, shelter_dist / max_dist),
        load_ratio,
    ]

    for slot in range(max_candidates):
        if slot < len(candidates):
            v, dist = candidates[slot]
            v_pos = (int(v["pos"][0]), int(v["pos"][1]))
            dx = (v_pos[0] - agent_pos[0]) / max_span
            dy = (v_pos[1] - agent_pos[1]) / max_span
            dist_norm = min(1.0, dist / max_dist)
            urg_norm = min(1.0, float(v.get("urgency", 1.0)) / 10.0)
            max_wait = max(1, int(v.get("max_wait", 40)))
            wait_time = int(v.get("wait_time", 0))
            remaining_ratio = max(0.0, min(1.0, (max_wait - wait_time) / float(max_wait)))
            feats.extend([1.0, dx, dy, dist_norm, urg_norm, remaining_ratio])
        else:
            feats.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    return np.asarray(feats, dtype=np.float32)


class HierarchicalPPOCoordinator:
    """
    Parameter-shared PPO macro-coordinator compatible with TaskExecutor.
    Works across any fleet size (num_agents) because it scores one agent at a time
    over unclaimed victim slots using relative coordinates and A* distances.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        assign_interval: int = 1,
        max_candidates: int = MAX_CANDIDATES,
    ):
        self.model_path = model_path
        self.assign_interval = assign_interval
        self.max_candidates = max_candidates
        self.expected_obs_dim = 2 + (self.max_candidates * CANDIDATE_FEAT_DIM)
        self.model = None
        self.current_assignments: Dict[int, Optional[str]] = {}
        self.last_assigned_step = -1
        self._load_model()

    def _load_model(self) -> None:
        if os.path.isfile(self.model_path):
            try:
                from stable_baselines3 import PPO
                loaded = PPO.load(self.model_path)
                shape = getattr(loaded.observation_space, "shape", None)
                if shape is not None and shape != (self.expected_obs_dim,):
                    logger.warning(
                        "Hierarchical PPO obs shape mismatch (got %s, expected (%d,)); using fallback.",
                        shape,
                        self.expected_obs_dim,
                    )
                    self.model = None
                else:
                    self.model = loaded
            except Exception as exc:
                logger.warning(
                    "Failed to load hierarchical PPO model from %s (%s); using fallback.",
                    self.model_path,
                    type(exc).__name__,
                )
                self.model = None
        else:
            logger.warning(
                "Hierarchical PPO model not found at %s; using fallback.",
                self.model_path,
            )

    def _pick_slot(self, feat: np.ndarray, num_valid: int, deterministic: bool = True) -> int:
        """Selects a candidate victim slot [0..max_candidates-1] or wait (max_candidates)."""
        if num_valid <= 0:
            return self.max_candidates
        if self.model is not None:
            try:
                action, _ = self.model.predict(feat, deterministic=deterministic)
                slot = int(action)
                if 0 <= slot < num_valid:
                    return slot
                if slot == self.max_candidates:
                    return self.max_candidates
                # Out-of-range empty slot: wait cleanly rather than picking invalid target
                return self.max_candidates
            except Exception as exc:
                logger.warning("Hierarchical PPO prediction failed (%s); waiting.", type(exc).__name__)
                return self.max_candidates
        # Missing-model fallback: wait safely (no silent heuristic masquerading as PPO)
        return self.max_candidates

    def assign(
        self,
        env_or_obs: Any,
        step: int = 0,
        claimed_vids: Optional[Set[int]] = None,
        skip_agents: Optional[Set[int]] = None,
    ) -> Dict[int, Optional[str]]:
        """Computes non-overlapping victim assignments mapping agent_id -> 'rescue V{id}' or None."""
        if (
            self.last_assigned_step >= 0
            and step - self.last_assigned_step < self.assign_interval
            and self.current_assignments
        ):
            return dict(self.current_assignments)

        if isinstance(env_or_obs, dict):
            obs = env_or_obs
        elif hasattr(env_or_obs, "get_observation"):
            obs = env_or_obs.get_observation()
        else:
            raise ValueError("env_or_obs must be DisasterReliefEnv or observation dict")

        agents_data = obs.get("agents", [])
        grid_size = int(obs.get("grid_size", 10))
        obstacles = extract_obstacles(obs)
        assignments: Dict[int, Optional[str]] = {int(a["id"]): None for a in agents_data}
        taken: Set[int] = set(claimed_vids) if claimed_vids else set()

        for agent in sorted(agents_data, key=lambda a: int(a["id"])):
            aid = int(agent["id"])
            if skip_agents and aid in skip_agents:
                continue
            inv = agent.get("inventory")
            if inv is None:
                inv = [agent.get("carrying")] if agent.get("carrying") is not None else []
            carry_count = len(inv)
            max_cap = int(agent.get("max_capacity", 2))
            if carry_count >= max_cap:
                continue

            is_partial = (0 < carry_count < max_cap) or (
                carry_count == 0 and agent.get("state") == STATE_CARRYING
            )
            agent_pos = (int(agent["pos"][0]), int(agent["pos"][1]))
            candidates = get_candidate_victims(
                obs,
                agent_pos,
                taken,
                obstacles,
                grid_size,
                max_candidates=self.max_candidates,
            )
            if is_partial:
                candidates = [(v, d) for v, d in candidates if d <= 1.0]
            if not candidates:
                continue

            feat = encode_assignment_obs(obs, agent, candidates, max_candidates=self.max_candidates)
            slot = self._pick_slot(feat, len(candidates), deterministic=True)
            if 0 <= slot < len(candidates):
                vid = int(candidates[slot][0]["id"])
                assignments[aid] = f"rescue V{vid}"
                taken.add(vid)

        self.current_assignments = dict(assignments)
        self.last_assigned_step = step
        return assignments
