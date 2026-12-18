import os
import sys
import numpy as np

# Ensure local module priority
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.rl_utils import DisasterGymWrapper
from agents.ppo_agent import PPOFleetPolicy
from env.constants import ACTION_STAY


def test_gym_wrapper_shapes_and_reset():
    """Verify Gymnasium wrapper observation and action space dimensions."""
    env = DisasterGymWrapper(grid_size=10, num_agents=3, max_victims=6, seed=42)
    obs, info = env.reset(seed=42)

    assert isinstance(obs, np.ndarray)
    assert obs.dtype == np.float32
    assert obs.shape == env.observation_space.shape
    assert len(env.action_space.nvec) == 3
    assert all(n == 7 for n in env.action_space.nvec)


def test_gym_wrapper_step_transition():
    """Verify Gymnasium environment stepping and reward computation."""
    env = DisasterGymWrapper(grid_size=10, num_agents=3, max_victims=6, seed=42)
    obs, info = env.reset(seed=42)

    # Step with valid actions
    next_obs, reward, terminated, truncated, step_info = env.step([0, 1, 2])
    assert next_obs.shape == obs.shape
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "step" in step_info


def test_ppo_fleet_policy_fallback_and_prediction():
    """Verify PPO fleet policy loader gracefully returns valid actions."""
    policy = PPOFleetPolicy("non_existent_model.zip")
    dummy_obs = np.zeros(52, dtype=np.float32)
    actions = policy.act_joint(dummy_obs)
    assert len(actions) == 3
    assert all(a == ACTION_STAY for a in actions)


def test_gym_wrapper_reset_seed_determinism():
    """Verify reset(seed=...) actually reseeds DisasterReliefEnv deterministically."""
    env = DisasterGymWrapper(grid_size=10, num_agents=3, max_victims=6, seed=1)
    obs_a1, _ = env.reset(seed=77)
    obs_b, _ = env.reset(seed=99)
    obs_a2, _ = env.reset(seed=77)

    assert np.array_equal(obs_a1, obs_a2)
    assert env.env.seed_val == 77
    # Different seeds should produce different initial layouts in general
    assert not np.array_equal(obs_a1, obs_b)


def test_gym_wrapper_no_reward_double_counting_and_max_steps():
    """Verify wrapper returns exact sum(env_rewards) without double-counting and respects max_steps."""
    from env import DisasterReliefEnv
    from env.constants import ACTION_PICKUP, ACTION_DROPOFF

    gym_env = DisasterGymWrapper(grid_size=10, num_agents=2, max_victims=4, seed=42, max_steps=2)
    raw_env = DisasterReliefEnv(grid_size=10, num_agents=2, max_victims=4, seed=42)

    gym_env.reset(seed=42)
    raw_env.reset(seed=42)

    # Co-locate agent 0 with victim 0 so PICKUP triggers +2.0 shaping reward
    gym_env.env.agents[0].pos = gym_env.env.victims[0].pos
    raw_env.agents[0].pos = raw_env.victims[0].pos

    _, gym_reward, _, truncated_1, _ = gym_env.step([ACTION_PICKUP, ACTION_STAY])
    _, raw_rewards, _, _ = raw_env.step([ACTION_PICKUP, ACTION_STAY])
    assert gym_reward == float(sum(raw_rewards))
    assert not truncated_1

    # Drop off at shelter on step 2 to trigger +10.0 rescue reward and max_steps truncation
    shelter_pos = gym_env.env.shelters[0]
    gym_env.env.agents[0].pos = shelter_pos
    raw_env.agents[0].pos = shelter_pos
    _, gym_reward_2, _, truncated_2, info_2 = gym_env.step([ACTION_DROPOFF, ACTION_STAY])
    _, raw_rewards_2, _, _ = raw_env.step([ACTION_DROPOFF, ACTION_STAY])

    assert info_2["new_rescues"] == 1
    assert gym_reward_2 == float(sum(raw_rewards_2))
    assert truncated_2


def test_gym_wrapper_excludes_carried_victims_from_observation():
    """Verify carried victims are omitted from active victim slots in flattened obs."""
    env = DisasterGymWrapper(grid_size=10, num_agents=2, max_victims=4, seed=42)
    obs_before, _ = env.reset(seed=42)

    victim_start = (env.num_agents * 4) + 8
    active_before = sum(
        int(obs_before[victim_start + i * 4 + 3]) for i in range(env.max_victims)
    )
    assert active_before >= 1

    # Place victim 0 into agent 0's inventory
    v0 = env.env.victims[0]
    env.env.agents[0].inventory = [v0]
    env.env.agents[0].state = "carrying"

    obs_after = env._extract_observation(env.env.get_observation())
    active_after = sum(
        int(obs_after[victim_start + i * 4 + 3]) for i in range(env.max_victims)
    )
    assert active_after == active_before - 1


def test_ppo_fleet_policy_dynamic_num_agents_and_shape_mismatch():
    """Verify fallback returns num_agents actions and handles shape mismatch cleanly."""
    policy_5 = PPOFleetPolicy("non_existent_model.zip", num_agents=5)
    actions_5 = policy_5.act_joint(np.zeros(52, dtype=np.float32))
    assert actions_5 == [ACTION_STAY] * 5

    # Loaded default model (obs_dim=52, num_agents=3) must fall back on mismatched shape
    policy_loaded = PPOFleetPolicy("models/ppo_agent.zip", num_agents=2)
    if policy_loaded.model is not None:
        mismatch_actions = policy_loaded.act_joint(np.zeros(12, dtype=np.float32), num_agents=2)
        assert mismatch_actions == [ACTION_STAY, ACTION_STAY]
