# AegisCoord — Disaster LLM Coordinator

A multi-agent disaster-relief simulation, coordination benchmark, and interactive web dashboard comparing heuristic, combinatorial, LLM-assisted, and reinforcement-learning fleet policies.

## Features

- **Multi-Agent Gridworld (`env/`)**: Configurable discrete grid with obstacles, shelters, depots, escalating victim severities (`STABLE`, `SERIOUS`, `CRITICAL`), multi-victim carrying (`max_capacity=2`), and joint-movement collision resolution.
- **Four Coordination Modes**:
  - **`greedy`**: Decentralized nearest-victim heuristic (ignores obstacles and deconfliction).
  - **`coordinated`**: Hungarian minimum-cost bipartite matching (`SimpleCoordinator`) paired with an A* `TaskExecutor`, duplicate-target prevention, and shelter-biased multi-victim pickup.
  - **`llm`**: Gemini strategic macro-planner (`LLMCoordinator`) with schema validation, target deduplication, async background execution in the API, and an offline heuristic circuit breaker fallback.
  - **`ppo`**: Hierarchical PPO macro-assigner (`HierarchicalPPOCoordinator`, `coordinator/ppo_coordinator.py`) using `models/ppo_coordinator.zip`—a parameter-shared 50-dim relative-feature PPO policy trained on `50k` decisions via `scripts/train_ppo_coordinator.py` and paired with `TaskExecutor` for A* navigation (works for any `num_agents`). Legacy low-level `agents/ppo_agent.py` (`PPOFleetPolicy`) / `models/ppo_agent.zip` / `scripts/train_ppo.py` remain in the repo as the low-level RL baseline.
- **Tactical Web Dashboard (`frontend/`)**: Vanilla HTML/CSS/JS dashboard served directly by FastAPI with live grid rendering, mode switching across all four strategies, fleet telemetry (including `carrying/max_capacity`), KPI ribbon, and escaped incident logs.
- **Metrics & Benchmarks**: Tracks rescues, casualties, survival rate, average rescued wait time, and Jain's Fairness Index.

## Prerequisites & Setup

- **Python 3.12+** recommended (dependencies and the saved `models/ppo_coordinator.zip` / `models/ppo_agent.zip` checkpoints target Python 3.12).

```bash
git clone https://github.com/aryan1chauhan/Hackathon2.2.git
cd Hackathon2.2
pip install -r requirements.txt
```

### Environment Variables (Optional)

Create a `.env` file in the project root (or export in your shell) if you want live Gemini calls in `llm` mode:

```bash
GEMINI_API_KEY=your_gemini_api_key_here
```

When `GEMINI_API_KEY` is unset (or an API call fails), `LLMCoordinator` automatically falls back to its built-in offline heuristic client.

## Quickstart & Usage

### 1. Interactive Web Dashboard & REST API

```bash
python backend/api.py
# or: uvicorn backend.api:app --host 0.0.0.0 --port 8000
```

Open **`http://localhost:8000/frontend/index.html`** (or `http://localhost:8000/`, which redirects there).

### 2. Headless Simulation CLI

```bash
python run_demo.py --mode coordinated --steps 40 --seed 42
python run_demo.py --mode ppo --steps 40 --seed 42 --obstacles 10 --export trace.json
```

Available modes: `greedy`, `coordinated`, `llm`, `ppo`.

You can also invoke the backend runner directly:

```bash
python backend/runner.py --mode coordinated --steps 40 --seed 42 --grid-size 10 --num-agents 3 --num-victims 8 --num-obstacles 8
```

Platform wrappers: `run_demo.bat` (Windows) and `./run_demo.sh` (Linux/macOS).

### 3. Multi-Seed Mode Benchmark

Runs 5 deterministic seeds (`[42, 101, 202, 303, 404]`, `steps=40`) across all four modes, using the deterministic offline fallback for `llm` by default:

```bash
python scripts/compare_modes.py
# Optional live Gemini benchmark:
python scripts/compare_modes.py --live-llm
```

Outputs `scripts/benchmark_results.csv` and `scripts/benchmark_report.md` (both gitignored) with dynamically generated takeaways.

Verified 5-seed summary (`seeds=[42, 101, 202, 303, 404]`, `steps=40`, `num_agents=3`, `num_victims=8`, offline LLM fallback):

| Mode | Mean Rescued | Mean Casualties | Survival Rate | Jain's Fairness | Avg Wait Time |
| --- | --- | --- | --- | --- | --- |
| Greedy | `1.40 ± 1.85` | `0.80` | `50.0%` | `0.6615` | `6.93s` |
| Coordinated (Hungarian) | `7.40 ± 1.85` | `0.00` | `100.0%` | `0.9201` | `10.24s` |
| LLM (offline fallback) | `5.80 ± 1.17` | `0.00` | `100.0%` | `0.8662` | `11.91s` |
| PPO (Hierarchical) | `8.00 ± 1.41` | `0.00` | `100.0%` | `0.8216` | `13.24s` |

### 4. PPO Policy Training

`mode="ppo"` uses the **hierarchical PPO task assigner** (`models/ppo_coordinator.zip`, parameter-shared 50-dim relative-feature policy trained on `50k` decisions, paired with `TaskExecutor` for any `num_agents`). To retrain it:

```bash
python scripts/train_ppo_coordinator.py --timesteps 50000
```

> **Legacy low-level RL baseline:** `agents/ppo_agent.py` (`PPOFleetPolicy`), `models/ppo_agent.zip` (quick-trained 5k-step checkpoint, `obs_dim=52` for `num_agents=3`, `max_victims=8`), and `scripts/train_ppo.py` remain available for low-level joint-action experiments:
>
> ```bash
> python scripts/train_ppo.py --timesteps 50000 --save-path models/ppo_agent.zip
> ```
>
> Changing `num_agents` or `num_victims` away from `models/ppo_agent.zip`'s shape causes `PPOFleetPolicy` to log a warning and fall back cleanly to `ACTION_STAY`.

### 5. Running the Test Suite

The full pytest suite (**55 tests**) runs **100% offline** (live Gemini calls are mocked):

```bash
pytest -v
```

Standalone phase runner:

```bash
python tests/run_tests.py
```

## REST API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/reset` | Reset simulation (`mode`, `seed`, `grid_size` 4–50, `num_agents` 1–20, `num_victims` 0–100, `num_obstacles` 0–200). Returns HTTP 422 on out-of-bounds inputs. |
| `POST` | `/step` | Advance simulation by 1 step; returns `state`, `events` (`newly_rescued`, `newly_died`, `assignments`, `done`), and `metrics`. |
| `GET` | `/state` | Return current serialized grid, agents (including `carrying_victim_ids`, `carrying_count`, `max_capacity`), active victims, and metrics. |
| `GET` | `/metrics` | Return KPIs (`total_rescued`, `total_died`, `active_victims`, `avg_wait_time`, `fairness_index`, `agent_stats`). |
| `GET` | `/` | Redirects to `/frontend/index.html` when `frontend/` is present. |
| `GET` | `/frontend/...` | Static mount serving the dashboard SPA. |

## Project Structure

```text
Hackathon2.2/
├── agents/                    # Agent interfaces, heuristics, pathfinding, executor, RL
│   ├── agent_interface.py     # Abstract AgentInterface
│   ├── greedy_agent.py        # Decentralized GreedyAgent + MultiAgentController
│   ├── pathfinding.py         # 4-connected A* search with dynamic obstacle avoidance
│   ├── ppo_agent.py           # Legacy low-level PPOFleetPolicy baseline loader
│   ├── rl_utils.py            # DisasterGymWrapper + shared extract_flat_observation()
│   └── simple_executor.py     # TaskExecutor (A* navigation, reservations, pickups/dropoffs)
├── backend/                   # FastAPI REST gateway, runner, Hungarian assigner
│   ├── api.py                 # FastAPI app, ResetRequest validation, SimulationManager
│   ├── runner.py              # Headless episode runner & JSON trace exporter
│   └── coordinator/
│       └── simple_coordinator.py  # Hungarian bipartite matching coordinator
├── coordinator/
│   ├── llm_coordinator.py     # Gemini LLMCoordinator, JSON validator, heuristic fallback
│   └── ppo_coordinator.py     # HierarchicalPPOCoordinator (50-dim shared PPO assigner)
├── env/
│   ├── constants.py           # Actions, CellType, Severity, DEFAULT_MAX_WAITS
│   ├── disaster_env.py        # DisasterReliefEnv, Agent (max_capacity=2), Victim
│   └── spawn_policies.py      # Victim spawn policies
├── frontend/                  # Vanilla HTML/CSS/JS Tactical Ops Center (no build step)
│   ├── index.html
│   ├── script.js
│   └── style.css
├── models/
│   ├── ppo_coordinator.zip    # Hierarchical PPO macro-assigner checkpoint (50k decisions)
│   └── ppo_agent.zip          # Legacy low-level 5k-step PPO baseline checkpoint (obs_dim=52)
├── scripts/
│   ├── compare_modes.py       # 5-seed benchmark across greedy/coordinated/llm/ppo
│   ├── train_ppo_coordinator.py  # Hierarchical PPO task-assigner training script
│   └── train_ppo.py           # Legacy low-level PPO baseline training script
├── tests/                     # Offline pytest suite + standalone run_tests.py
├── run_demo.py / .bat / .sh   # Headless CLI demo launcher
└── requirements.txt           # Python dependencies
```

## License

MIT License
