"""
FastAPI Backend Gateway for Disaster LLM Coordinator Platform.
Provides REST endpoints and WebSocket channels for simulation lifecycle management,
robust JSON serialization of NumPy arrays, delta event tracking, and metrics calculation.
"""

import os
import sys
import asyncio
import logging
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

# Ensure local module priority
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse, JSONResponse
from pydantic import BaseModel, Field

from env import DisasterReliefEnv, CellType, Severity
from agents import GreedyAgent, TaskExecutor, MultiAgentController
from agents.ppo_agent import PPOFleetPolicy
from backend.coordinator.simple_coordinator import SimpleCoordinator
from coordinator.llm_coordinator import LLMCoordinator

logger = logging.getLogger(__name__)


def _agent_carry_fields(agent: Any) -> Dict[str, Any]:
    """Serializes multi-victim inventory state while preserving legacy single-victim fields."""
    if isinstance(agent, dict):
        raw_inv = agent.get("inventory")
        if raw_inv is None:
            raw_inv = [agent.get("carrying")] if agent.get("carrying") is not None else []
        inv_ids = [int(vid) for vid in raw_inv if vid is not None]
        max_capacity = int(agent.get("max_capacity", 2))
    else:
        inv_objs = agent.inventory or ([agent.carrying_victim] if agent.carrying_victim is not None else [])
        inv_ids = [int(v.id) for v in inv_objs if v is not None]
        max_capacity = int(getattr(agent, "max_capacity", 2))
    return {
        "carrying": inv_ids[0] if inv_ids else None,
        "carrying_victim_ids": inv_ids,
        "carrying_count": len(inv_ids),
        "max_capacity": max_capacity,
    }


def _parse_victim_id(task: Optional[str]) -> Optional[int]:
    """Extracts integer victim ID from 'rescue V<id>' task string, or None."""
    if not task or not isinstance(task, str):
        return None
    clean = task.strip().lower()
    if not clean.startswith("rescue v"):
        return None
    try:
        return int(clean.replace("rescue v", "").strip())
    except ValueError:
        return None


app = FastAPI(
    title="Disaster LLM Coordinator Platform Gateway",
    description="High-performance asynchronous simulation gateway and multi-agent coordination broker.",
    version="2.0.0",
)

# Enable CORS for local web visualizer and headless test scripts
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ResetRequest(BaseModel):
    mode: str = "coordinated"  # "greedy", "coordinated", "llm", or "ppo"
    seed: int = 42
    grid_size: int = Field(default=10, ge=4, le=50)
    num_agents: int = Field(default=3, ge=1, le=20)
    num_victims: int = Field(default=8, ge=0, le=100)
    num_obstacles: int = Field(default=8, ge=0, le=200)


class SimulationManager:
    """Manages active simulation instance and agent coordination state machine."""

    def __init__(self):
        self.env: Optional[DisasterReliefEnv] = None
        self.mode: str = "coordinated"
        self.seed: int = 42
        self.controller: Optional[Any] = None
        self.executor: Optional[TaskExecutor] = None
        self.coordinator: Optional[Any] = None
        self.ppo_policy: Optional[PPOFleetPolicy] = None
        self._interim_coordinator = SimpleCoordinator(assign_interval=1, urgency_weight=4.0)
        self._llm_task: Optional[asyncio.Task] = None
        self._llm_task_meta: Optional[Tuple[int, int]] = None
        self._run_id: int = 0
        self._plan_seq: int = 0
        self._applied_plan_seq: int = -1
        self._cached_assignments: Dict[str, Optional[str]] = {}
        self.last_assignments: Dict[int, Optional[str]] = {}
        self.previous_rescued_ids: set = set()
        self.previous_died_ids: set = set()
        # Initialize default simulation on startup (EC-4.3)
        self.reset(ResetRequest())

    def reset(self, req: ResetRequest) -> Dict[str, Any]:
        self.mode = req.mode.lower()
        self.seed = req.seed

        self._run_id += 1
        self._plan_seq = 0
        self._applied_plan_seq = -1
        if self._llm_task is not None and not self._llm_task.done():
            self._llm_task.cancel()
        self._llm_task = None
        self._llm_task_meta = None
        self._cached_assignments = {}

        self.env = DisasterReliefEnv(
            grid_size=req.grid_size,
            num_agents=req.num_agents,
            max_victims=req.num_victims,
            num_obstacles=req.num_obstacles,
            num_shelters=2,
            num_depots=2,
            seed=self.seed,
        )
        obs = self.env.reset()
        self.previous_rescued_ids = set()
        self.previous_died_ids = set()
        self.last_assignments = {i: None for i in range(req.num_agents)}
        self.ppo_policy = None

        if self.mode == "greedy":
            self.controller = MultiAgentController([GreedyAgent(i) for i in range(req.num_agents)])
            self.executor = None
            self.coordinator = None
        elif self.mode == "coordinated":
            self.controller = None
            self.executor = TaskExecutor(num_agents=req.num_agents)
            self.coordinator = SimpleCoordinator(assign_interval=1, urgency_weight=4.0)
        elif self.mode == "llm":
            self.controller = None
            self.executor = TaskExecutor(num_agents=req.num_agents)
            self.coordinator = LLMCoordinator()
        elif self.mode == "ppo":
            self.controller = None
            self.executor = None
            self.coordinator = None
            self.ppo_policy = PPOFleetPolicy(num_agents=req.num_agents)
        else:
            # Default fallback to coordinated
            self.mode = "coordinated"
            self.controller = None
            self.executor = TaskExecutor(num_agents=req.num_agents)
            self.coordinator = SimpleCoordinator(assign_interval=1, urgency_weight=4.0)

        return self.get_serialized_state()

    def step(self) -> Dict[str, Any]:
        if self.env is None:
            self.reset(ResetRequest())

        obs = self.env.get_observation()
        current_step = self.env.step_count

        # 1. Determine agent actions based on active coordination architecture
        if self.mode == "greedy":
            actions = self.controller.act(obs)
            assignments = {i: "greedy_nearest" for i in range(len(self.env.agents))}
        elif self.mode == "ppo":
            if self.ppo_policy is None:
                self.ppo_policy = PPOFleetPolicy(num_agents=len(self.env.agents))
            actions = self.ppo_policy.act_env(self.env)
            label = "ppo_policy" if self.ppo_policy.model is not None else "ppo_fallback"
            assignments = {i: label for i in range(len(self.env.agents))}
        elif self.mode == "coordinated":
            # Active, uncarried victims plus victims currently carried by each agent
            carried_vids = {
                v.id
                for a in self.env.agents
                for v in (a.inventory or ([a.carrying_victim] if a.carrying_victim is not None else []))
            }
            active_vids = {
                v.id
                for v in self.env.victims
                if not v.rescued and not v.died and v.id not in carried_vids
            }
            claimed_vids = set()
            for aid, agent in enumerate(self.env.agents):
                target_vid = self.executor._targets[aid]
                if target_vid is None:
                    continue
                self_carried = {
                    v.id
                    for v in (agent.inventory or ([agent.carrying_victim] if agent.carrying_victim is not None else []))
                }
                if target_vid not in active_vids and target_vid not in self_carried:
                    self.executor.set_assignment(aid, None)
                else:
                    claimed_vids.add(target_vid)

            raw_assignments = self.coordinator.assign(obs, step=current_step)
            for aid_key, task in raw_assignments.items():
                aid = int(aid_key)
                if task is not None and self.executor._targets[aid] is None:
                    vid = _parse_victim_id(task)
                    if vid is None or vid not in claimed_vids:
                        self.executor.set_assignment(aid, task)
                        if vid is not None:
                            claimed_vids.add(vid)

            # Report the actual effective target held by TaskExecutor for each agent
            assignments = {
                aid: self.executor.get_assignment(aid)
                for aid in range(len(self.env.agents))
            }
            actions = self.executor.act(obs)
        elif self.mode == "llm":
            # 1. Harvest finished background LLM task if it belongs to the current run and is newer
            if self._llm_task is not None and self._llm_task.done():
                task_run_id, task_seq = self._llm_task_meta or (self._run_id, self._plan_seq)
                try:
                    res = self._llm_task.result()
                    if (
                        task_run_id == self._run_id
                        and task_seq >= self._applied_plan_seq
                        and isinstance(res, dict)
                    ):
                        for k, v in res.items():
                            self._cached_assignments[str(k)] = v
                        self._applied_plan_seq = task_seq
                    elif task_run_id != self._run_id:
                        logger.debug(
                            "Discarded stale LLM task result (task_run_id=%d, current_run_id=%d)",
                            task_run_id,
                            self._run_id,
                        )
                except asyncio.CancelledError:
                    logger.debug(
                        "Background LLM task cancelled (run_id=%d, seq=%d)",
                        task_run_id,
                        task_seq,
                    )
                except Exception as exc:
                    logger.warning(
                        "Background LLM planning task failed (run_id=%d, seq=%d): %s",
                        task_run_id,
                        task_seq,
                        type(exc).__name__,
                    )
                self._llm_task = None
                self._llm_task_meta = None

            # 2. Check if a new async LLM task should be dispatched in background
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if self._llm_task is None:
                self._plan_seq += 1
                dispatch_run_id = self._run_id
                dispatch_seq = self._plan_seq
                coordinator = self.coordinator
                if loop is not None:
                    self._llm_task_meta = (dispatch_run_id, dispatch_seq)
                    self._llm_task = loop.create_task(
                        asyncio.to_thread(coordinator.assign, obs, current_step)
                    )
                else:
                    # Synchronous fallback when running outside active asyncio event loop
                    res = coordinator.assign(obs, step=current_step)
                    if isinstance(res, dict):
                        for k, v in res.items():
                            self._cached_assignments[str(k)] = v
                        self._applied_plan_seq = dispatch_seq

            # 3. Apply cached assignments or bridge with interim coordinator
            assignments = {}
            interim_needed = False
            carried_vids = {
                v.id
                for a in self.env.agents
                for v in (a.inventory or ([a.carrying_victim] if a.carrying_victim is not None else []))
            }
            active_vids = {
                v.id
                for v in self.env.victims
                if not v.rescued and not v.died and v.id not in carried_vids
            }
            claimed_vids = set()
            for aid, agent in enumerate(self.env.agents):
                target_vid = self.executor._targets[aid]
                if target_vid is None:
                    continue
                self_carried = {
                    v.id
                    for v in (agent.inventory or ([agent.carrying_victim] if agent.carrying_victim is not None else []))
                }
                if target_vid not in active_vids and target_vid not in self_carried:
                    self.executor.set_assignment(aid, None)
                else:
                    claimed_vids.add(target_vid)

            for aid in range(len(self.env.agents)):
                task = self._cached_assignments.get(str(aid))
                if self.executor._targets[aid] is None:
                    valid_task = False
                    vid = _parse_victim_id(task)
                    if vid is not None and vid in active_vids and vid not in claimed_vids:
                        self.executor.set_assignment(aid, task)
                        claimed_vids.add(vid)
                        valid_task = True
                    if not valid_task:
                        interim_needed = True

            # 4. Instantaneous zero-latency interim bridge for idle agents
            if interim_needed:
                interim = self._interim_coordinator.assign(obs, step=current_step)
                for aid_key, interim_task in interim.items():
                    aid = int(aid_key)
                    if self.executor._targets[aid] is None and interim_task is not None:
                        vid = _parse_victim_id(interim_task)
                        if vid is None or vid not in claimed_vids:
                            self.executor.set_assignment(aid, interim_task)
                            if vid is not None:
                                claimed_vids.add(vid)
                            self._cached_assignments[str(aid)] = interim_task

            assignments = {
                aid: self.executor.get_assignment(aid)
                for aid in range(len(self.env.agents))
            }
            actions = self.executor.act(obs)

        self.last_assignments = assignments

        # 2. Advance environment physics
        next_obs, rewards, done, info = self.env.step(actions)

        # 3. Compute delta events (EC-4.1)
        active_and_historical_victims = self.env.victims
        current_rescued_ids = {v.id for v in active_and_historical_victims if v.rescued}
        current_died_ids = {v.id for v in active_and_historical_victims if v.died}

        newly_rescued = list(current_rescued_ids - self.previous_rescued_ids)
        newly_died = list(current_died_ids - self.previous_died_ids)

        self.previous_rescued_ids = current_rescued_ids
        self.previous_died_ids = current_died_ids

        events = {
            "newly_rescued": newly_rescued,
            "newly_died": newly_died,
            "assignments": {str(k): v for k, v in self.last_assignments.items()},
            "done": bool(done),
        }

        return {
            "state": self.get_serialized_state(),
            "events": events,
            "metrics": self.compute_metrics(),
        }

    def compute_metrics(self) -> Dict[str, Any]:
        if self.env is None:
            return {}

        total_rescued = int(self.env.total_rescued)
        total_died = int(self.env.total_died)

        # Rescued victims wait time
        rescued_victims = [v for v in self.env.victims if v.rescued]
        if rescued_victims:
            avg_wait = float(np.mean([v.wait_time for v in rescued_victims]))
        else:
            avg_wait = 0.0

        # Jain's Fairness Index across agent rescues
        agent_rescues = [float(a.total_rescues) for a in self.env.agents]
        fairness = self._compute_jains_fairness(agent_rescues)

        agent_stats = [
            {
                "id": int(a.id),
                "pos": [int(a.pos[0]), int(a.pos[1])],
                "state": str(a.state),
                **_agent_carry_fields(a),
                "total_rescues": int(a.total_rescues),
                "total_moves": int(a.total_moves),
                "current_task": self.last_assignments.get(a.id),
            }
            for a in self.env.agents
        ]

        active_victims_count = len(
            [v for v in self.env.victims if not v.rescued and not v.died]
        )

        return {
            "step": int(self.env.step_count),
            "mode": self.mode,
            "seed": int(self.seed),
            "total_rescued": total_rescued,
            "total_died": total_died,
            "active_victims": active_victims_count,
            "avg_wait_time": round(avg_wait, 2),
            "fairness_index": round(fairness, 4),
            "agent_stats": agent_stats,
        }

    @staticmethod
    def _compute_jains_fairness(workloads: List[float]) -> float:
        """
        Computes Jain's Fairness Index:
        J(x) = (sum(x_i))^2 / (n * sum(x_i^2))
        Convention: When sum(x_i) == 0, returns 1.0 (EC-4.2 / EC-05).
        """
        if not workloads:
            return 1.0
        total = sum(workloads)
        if total == 0:
            return 1.0
        n = len(workloads)
        sum_sq = sum(w * w for w in workloads)
        if sum_sq == 0:
            return 1.0
        return float((total * total) / (n * sum_sq))

    def get_serialized_state(self) -> Dict[str, Any]:
        """Serializes environment observation, converting all NumPy types to JSON primitives."""
        if self.env is None:
            return {}

        obs = self.env.get_observation()
        # Grid as formatted strings list (spec 1.4.2)
        grid_lines = list(obs["grid"])
        # Raw 2D matrix for direct coordinate lookups
        grid_matrix = [
            [int(self.env.grid[r, c]) for c in range(self.env.grid_size)]
            for r in range(self.env.grid_size)
        ]

        agents_serialized = [
            {
                "id": int(a["id"]),
                "pos": [int(a["pos"][0]), int(a["pos"][1])],
                "state": str(a["state"]),
                **_agent_carry_fields(a),
                "total_rescues": int(a.get("total_rescues", 0)),
                "total_moves": int(a.get("total_moves", 0)),
                "current_task": self.last_assignments.get(a["id"]),
            }
            for a in obs.get("agents", [])
        ]

        victims_serialized = [
            {
                "id": int(v["id"]),
                "pos": [int(v["pos"][0]), int(v["pos"][1])],
                "severity": int(v["severity"]),
                "severity_name": str(v["severity_name"]),
                "urgency": round(float(v["urgency"]), 2),
                "wait_time": int(v["wait_time"]),
                "max_wait": int(v["max_wait"]),
                "rescued": bool(v.get("rescued", False)),
                "died": bool(v.get("died", False)),
            }
            for v in obs.get("victims", [])
        ]

        return {
            "grid_size": int(obs["grid_size"]),
            "step": int(obs["step"]),
            "mode": self.mode,
            "grid": grid_lines,
            "grid_matrix": grid_matrix,
            "agents": agents_serialized,
            "victims": victims_serialized,
            "shelters": [
                {"id": int(s["id"]), "pos": [int(s["pos"][0]), int(s["pos"][1])]}
                for s in obs.get("shelters", [])
            ],
            "depots": [
                {"id": int(d["id"]), "pos": [int(d["pos"][0]), int(d["pos"][1])]}
                for d in obs.get("depots", [])
            ],
            "total_rescued": int(self.env.total_rescued),
            "total_died": int(self.env.total_died),
            "metrics": self.compute_metrics(),
        }


# Singleton manager
sim_manager = SimulationManager()


@app.post("/reset")
async def reset_simulation(req: Optional[ResetRequest] = None):
    """Resets environment and coordinator state machine."""
    if req is None:
        req = ResetRequest()
    state = sim_manager.reset(req)
    return state


@app.post("/step")
async def step_simulation():
    """Advances simulation by 1 step and returns state, events, and metrics without blocking on LLM."""
    result = sim_manager.step()
    return result


@app.get("/state")
def get_simulation_state():
    """Returns current serialized environment state."""
    return sim_manager.get_serialized_state()


@app.get("/metrics")
def get_simulation_metrics():
    """Returns current analytical metrics and agent workloads."""
    return sim_manager.compute_metrics()


# Mount frontend directory if present
frontend_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
if os.path.isdir(frontend_dir):
    app.mount("/frontend", StaticFiles(directory=frontend_dir, html=True), name="frontend")


@app.get("/")
def root_redirect():
    """Redirects root path to interactive dashboard if available, or returns API metadata."""
    if os.path.isdir(frontend_dir):
        return RedirectResponse(url="/frontend/index.html")
    return {
        "status": "online",
        "service": "Disaster LLM Coordinator Platform Gateway",
        "version": "2.0.0",
        "docs": "/docs",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.api:app", host="0.0.0.0", port=8000, reload=False)
