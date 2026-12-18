import os
import sys

# Ensure local module priority
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env import DisasterReliefEnv, Severity
from coordinator import SimpleCoordinator, LLMCoordinator, validate_llm_output, make_smart_llm_client


def test_simple_coordinator_assigns_highest_urgency():
    """Verify Hungarian coordinator prioritizes victims with higher urgency."""
    env = DisasterReliefEnv(grid_size=6, num_agents=1, num_shelters=1, num_depots=1, seed=42)
    env.reset()

    # Agent at (0, 0)
    env.agents[0].pos = (0, 0)
    env.victims = []

    # Spawn V1 (stable, low urgency) and V2 (critical, high urgency) at same distance
    v1 = env._spawn_victim(pos=(3, 0), severity=Severity.STABLE, max_wait=60)
    v2 = env._spawn_victim(pos=(0, 3), severity=Severity.CRITICAL, max_wait=10)
    v2.wait_time = 8  # Push urgency very high: 3 * (1 + 8/2) = 15.0

    coord = SimpleCoordinator(assign_interval=1, urgency_weight=4.0)
    assignments = coord.assign(env.get_observation(), step=0)

    # Should assign V2 because urgency weight outweighs equal distance
    assert assignments[0] == f"rescue V{v2.id}"


def test_simple_coordinator_zero_active_victims():
    """Verify coordinator cleanly handles zero active victims on grid (EC-3.4)."""
    env = DisasterReliefEnv(grid_size=6, num_agents=2, seed=42)
    env.reset()
    env.victims = []  # No victims

    coord = SimpleCoordinator()
    assignments = coord.assign(env.get_observation())

    assert len(assignments) == 2
    assert assignments[0] is None
    assert assignments[1] is None


def test_simple_coordinator_carrying_agent_not_reassigned():
    """Verify an agent already carrying a victim is not assigned another pickup."""
    env = DisasterReliefEnv(grid_size=6, num_agents=2, seed=42)
    env.reset()

    # Agent 0 is carrying victim
    v_carried = env.victims[0]
    env.agents[0].carrying_victim = v_carried
    env.agents[0].state = "carrying"

    coord = SimpleCoordinator()
    assignments = coord.assign(env.get_observation())

    # Agent 0 should NOT be assigned a new victim
    assert assignments[0] is None
    # Agent 1 (idle) can still receive an assignment if victims exist
    if len(env.victims) > 1:
        assert assignments[1] is not None


def test_llm_validator_clean_json():
    """Verify validate_llm_output parses standard JSON assignment schema."""
    raw = '{"0": "rescue V2", "1": "wait", "2": "rescue V1"}'
    res = validate_llm_output(raw, num_agents=3)
    assert res["0"] == "rescue V2"
    assert res["1"] == "wait"
    assert res["2"] == "rescue V1"


def test_llm_validator_extracts_from_markdown_fences():
    """Verify validator extracts JSON surrounded by conversational text and fences (EC-3.5)."""
    raw = (
        "Here is the strategic plan for this step:\n"
        "```json\n"
        '{\n  "0": "rescue V3",\n  "1": "wait",\n  "2": "rescue V2"\n}\n'
        "```\n"
        "Please execute with priority."
    )
    res = validate_llm_output(raw, num_agents=3)
    assert res["0"] == "rescue V3"
    assert res["1"] == "wait"
    assert res["2"] == "rescue V2"


def test_llm_validator_deduplicates_target_assignments():
    """Verify duplicate assignments to same victim are deduplicated (EC-4.2)."""
    raw = '{"0": "rescue V1", "1": "rescue V1", "2": "rescue V2"}'
    res = validate_llm_output(raw, num_agents=3)

    # First agent keeps V1; second agent is converted to 'wait'
    assert res["0"] == "rescue V1"
    assert res["1"] == "wait"
    assert res["2"] == "rescue V2"


def test_llm_validator_rejects_hallucinated_ids():
    """Verify validator discards hallucinated victim IDs not in active set (EC-4.1)."""
    raw = '{"0": "rescue V999", "1": "rescue V1"}'
    valid_ids = {1, 2, 3}  # V999 does not exist
    res = validate_llm_output(raw, num_agents=2, valid_victim_ids=valid_ids)

    assert res["0"] == "wait"  # Hallucinated ID rejected
    assert res["1"] == "rescue V1"  # Valid ID accepted


def test_llm_coordinator_circuit_breaker_on_exception():
    """Verify LLMCoordinator triggers circuit breaker on API/network failure (EC-4.3)."""
    def failing_client(prompt: str) -> str:
        raise ConnectionError("LLM API Quota Exceeded / Rate Limit")

    coord = LLMCoordinator(llm_client=failing_client)

    env = DisasterReliefEnv(grid_size=6, num_agents=2, seed=42)
    obs = env.reset()

    # Should not throw ConnectionError; circuit breaker handles gracefully
    assignments = coord.assign(obs)
    assert len(assignments) == 2
    assert "0" in assignments
    assert "1" in assignments


def test_smart_llm_client_dynamic_agents_carrying_and_distance():
    """Verify fallback heuristic supports != 3 agents, skips carrying agents, and uses distance/urgency."""
    import json

    prompt = (
        "Disaster Simulation State (Grid 10x10, Step 5):\n"
        "Agents:\n"
        "- Agent 0 at (1, 1): carrying V9, total_rescues=1\n"
        "- Agent 1 at (0, 0): idle, total_rescues=0\n"
        "- Agent 2 at (9, 9): idle, total_rescues=0\n"
        "- Agent 3 at (5, 5): idle, total_rescues=0\n"
        "- Agent 4 at (2, 2): idle, total_rescues=0\n"
        "Active Victims:\n"
        "- Victim 1 at (1, 0): severity=SERIOUS, urgency=2.0, wait=1/40\n"
        "- Victim 2 at (8, 9): severity=SERIOUS, urgency=2.0, wait=1/40\n"
        "- Victim 3 at (5, 6): severity=CRITICAL, urgency=3.0, wait=1/25\n"
    )
    fallback = make_smart_llm_client()
    parsed = json.loads(fallback(prompt))

    assert set(parsed.keys()) == {"0", "1", "2", "3", "4"}
    assert parsed["0"] == "wait"  # Already carrying V9
    assert parsed["1"] == "rescue V1"  # Closest to V1
    assert parsed["2"] == "rescue V2"  # Closest to V2
    assert parsed["3"] == "rescue V3"  # Closest & highest urgency V3
    assert parsed["4"] == "wait"  # No unclaimed victims left


def test_llm_coordinator_rejects_out_of_order_cache_overwrite():
    """Verify an older step returning late does not overwrite a newer LLMCoordinator plan."""
    import json
    import threading

    started = threading.Event()
    gate = threading.Event()

    env = DisasterReliefEnv(grid_size=6, num_agents=1, max_victims=2, seed=42)
    env.reset()
    env.victims = []
    v0 = env._spawn_victim(pos=(1, 0), severity=Severity.STABLE, max_wait=60)
    v1 = env._spawn_victim(pos=(2, 0), severity=Severity.SERIOUS, max_wait=40)

    def gated_client(prompt: str) -> str:
        if "Step 1):" in prompt:
            started.set()
            gate.wait(timeout=2.0)
            return json.dumps({"0": f"rescue V{v0.id}"})
        return json.dumps({"0": f"rescue V{v1.id}"})

    obs_step1 = env.get_observation()
    obs_step1["step"] = 1
    obs_step5 = env.get_observation()
    obs_step5["step"] = 5

    coord = LLMCoordinator(llm_client=gated_client, assign_interval=1)

    t_old = threading.Thread(target=coord.assign, args=(obs_step1, 1))
    t_old.start()
    assert started.wait(timeout=2.0)

    # Step 5 finishes first while step 1 is still in flight
    res_new = coord.assign(obs_step5, step=5)
    assert res_new["0"] == f"rescue V{v1.id}"
    assert coord.last_assigned_step == 5

    # Release delayed step 1; cache must stay at step 5
    gate.set()
    t_old.join(timeout=2.0)
    assert coord.last_assigned_step == 5
    assert coord.current_assignments["0"] == f"rescue V{v1.id}"


def test_hierarchical_ppo_missing_model_fallback():
    """Verify HierarchicalPPOCoordinator falls back cleanly when model file is missing."""
    from coordinator.ppo_coordinator import HierarchicalPPOCoordinator

    coord = HierarchicalPPOCoordinator(model_path="non_existent_ppo_coordinator.zip")
    assert coord.model is None

    env = DisasterReliefEnv(grid_size=8, num_agents=3, max_victims=4, seed=42)
    obs = env.reset()
    assignments = coord.assign(obs, step=0)

    assert set(assignments.keys()) == {0, 1, 2}
    assert all(task is None for task in assignments.values())


def test_hierarchical_ppo_dynamic_agents_capacity_and_no_duplicates():
    """Verify HierarchicalPPOCoordinator supports != 3 agents, skips full agents, and avoids duplicates."""
    from coordinator.ppo_coordinator import HierarchicalPPOCoordinator, OBS_DIM

    seen_shapes = []

    class SlotZeroModel:
        def predict(self, feat, deterministic=True):
            seen_shapes.append(feat.shape)
            return 0, None

    env = DisasterReliefEnv(grid_size=8, num_agents=5, max_victims=0, seed=42)
    env.reset()
    env.obstacles = set()
    env.grid[:, :] = 0
    env.victims = []

    for i, pos in enumerate([(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]):
        env.agents[i].pos = pos

    # Agent 0 is at full max_capacity=2 and must not be assigned a new target
    vc1 = env._spawn_victim(pos=(0, 0), severity=Severity.STABLE)
    vc2 = env._spawn_victim(pos=(0, 0), severity=Severity.CRITICAL)
    env.agents[0].max_capacity = 2
    env.agents[0].inventory = [vc1, vc2]
    env.agents[0].state = "carrying"

    v_claimed = env._spawn_victim(pos=(7, 7), severity=Severity.CRITICAL)
    v_free = [
        env._spawn_victim(pos=(1, 2), severity=Severity.SERIOUS),
        env._spawn_victim(pos=(2, 2), severity=Severity.SERIOUS),
        env._spawn_victim(pos=(3, 2), severity=Severity.STABLE),
    ]
    free_tasks = {f"rescue V{v.id}" for v in v_free}

    coord = HierarchicalPPOCoordinator(model_path="non_existent_ppo_coordinator.zip")
    coord.model = SlotZeroModel()

    assignments = coord.assign(env.get_observation(), step=0, claimed_vids={v_claimed.id})

    assert set(assignments.keys()) == {0, 1, 2, 3, 4}
    assert assignments[0] is None  # At full capacity
    assigned = [task for task in assignments.values() if task is not None]
    assert len(assigned) == len(set(assigned)) == 3  # No duplicate victim IDs
    assert set(assigned) == free_tasks
    assert f"rescue V{v_claimed.id}" not in assigned
    assert f"rescue V{vc1.id}" not in assigned
    assert f"rescue V{vc2.id}" not in assigned
    assert seen_shapes and all(shape == (OBS_DIM,) for shape in seen_shapes)
