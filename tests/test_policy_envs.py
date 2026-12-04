import json
from math import inf, nan

import gymnasium as gym
import numpy as np
import pytest
import torch

from puppeteer.envs import SPECS, rollout
from puppeteer.policy import Policy


def edit(tensor, indices, values):
    return {"tensor": tensor, "indices": indices, "values": values}


def test_seeded_cpu_policy_and_snapshot():
    rng = torch.get_rng_state()
    policy = Policy(4, 3, seed=7)
    assert torch.equal(torch.get_rng_state(), rng)
    snapshot = policy.snapshot()
    assert json.loads(json.dumps(snapshot, allow_nan=False)) == snapshot
    assert snapshot == Policy(4, 3, seed=7).snapshot()
    assert snapshot != Policy(4, 3, seed=8).snapshot()
    assert len(snapshot["hidden_weight"]) == 8
    assert len(snapshot["hidden_weight"][0]) == 4
    assert len(snapshot["output_weight"]) == 3
    assert len(snapshot["output_weight"][0]) == 8
    assert all(p.device.type == "cpu" and p.dtype == torch.float32 for p in policy.parameters())
    assert 0 <= policy.act(np.zeros(4, dtype=np.float32)) < 3
    snapshot["output_bias"][0] = 100
    assert policy.snapshot()["output_bias"][0] != 100


def test_full_replacements_indexed_edits_and_tanh_actions():
    policy = Policy(2, 2, seed=7)
    assert (
        policy.apply(
            {
                "edits": [
                    edit("hidden_weight", [], [1] + [0] * 15),
                    edit("hidden_bias", [], [0] * 8),
                    edit("output_weight", [], [0] * 8 + [1] + [0] * 7),
                    edit("output_bias", [], [0.8, 0]),
                ]
            }
        )
        is None
    )
    assert policy.act([1, 0]) == 0  # tanh(1) < 0.8 < 1
    assert policy.act([2, 0]) == 1

    policy.apply({"edits": [edit("hidden_weight", [3], [0.25])]})
    assert policy.snapshot()["hidden_weight"][1] == [0, 0.25]
    before = policy.snapshot()
    assert policy.apply({"edits": []}) is None
    assert policy.snapshot() == before


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        {},
        {"edits": [], "extra": None},
        {"edits": {}},
        {"edits": [None]},
        {"edits": [{"tensor": "hidden_bias", "indices": [0]}]},
        {"edits": [dict(edit("hidden_bias", [0], [1]), extra=0)]},
        {"edits": [edit("unknown", [0], [1])]},
        {"edits": [edit([], [0], [1])]},
        {"edits": [edit("hidden_bias", (0,), [1])]},
        {"edits": [edit("hidden_bias", [0], (1,))]},
        {"edits": [edit("hidden_bias", [-1], [1])]},
        {"edits": [edit("hidden_bias", [8], [1])]},
        {"edits": [edit("hidden_bias", [False], [1])]},
        {"edits": [edit("hidden_bias", [0.0], [1])]},
        {"edits": [edit("hidden_bias", [0], [True])]},
        {"edits": [edit("hidden_bias", [0], ["1"])]},
        {"edits": [edit("hidden_bias", [0], [nan])]},
        {"edits": [edit("hidden_bias", [0], [inf])]},
        {"edits": [edit("hidden_bias", [0], [-inf])]},
        {"edits": [edit("hidden_bias", [0], [-1e40])]},
        {"edits": [edit("hidden_bias", [0], [10**400])]},
        {"edits": [edit("hidden_bias", [0, 1], [1])]},
        {"edits": [edit("hidden_bias", [], [1])]},
        {"edits": [edit("hidden_bias", [0, 0], [1, 1])]},
        {"edits": [edit("hidden_bias", [0], [1]), edit("hidden_bias", [0], [1])]},
        {"edits": [edit("hidden_bias", [], [1] * 8), edit("hidden_bias", [0], [1])]},
    ],
)
def test_invalid_patches_are_atomic(invalid):
    policy = Policy(2, 2, seed=7)
    before = policy.snapshot()
    if isinstance(invalid, dict) and isinstance(invalid.get("edits"), list):
        invalid = {**invalid, "edits": [edit("output_bias", [0], [10]), *invalid["edits"]]}
    with pytest.raises(ValueError):
        policy.apply(invalid)
    assert policy.snapshot() == before


@pytest.mark.parametrize(
    "env_id, observations, actions",
    [
        ("CartPole-v1", 4, 2),
        ("MountainCar-v0", 2, 3),
        ("LunarLander-v3", 8, 4),
    ],
)
def test_registry_and_deterministic_full_rollouts(env_id, observations, actions):
    if env_id == "LunarLander-v3":
        pytest.importorskip("Box2D")
    specs = json.loads(json.dumps(SPECS))
    assert set(specs) == {"CartPole-v1", "MountainCar-v0", "LunarLander-v3"}
    assert len(specs[env_id]["observation_labels"]) == observations
    assert len(specs[env_id]["action_labels"]) == actions
    env = gym.wrappers.RecordEpisodeStatistics(gym.make(env_id))
    policy = Policy(observations, actions, seed=17)
    try:
        result = rollout(env, policy, seed=21)
        assert rollout(env, policy, seed=21) == result
    finally:
        env.close()

    assert json.loads(json.dumps(result, allow_nan=False)) == result
    observation = result["initial_observation"]
    assert len(observation) == observations
    assert result["length"] == len(result["steps"]) > 0
    assert result["return"] == pytest.approx(sum(row[1] for row in result["steps"]))
    for i, (action, reward, next_obs, terminated, truncated) in enumerate(result["steps"]):
        assert type(action) is int and action == policy.act(observation)
        assert type(reward) is float
        assert len(next_obs) == observations
        assert type(terminated) is bool and type(truncated) is bool
        assert (terminated or truncated) == (i == result["length"] - 1)
        observation = next_obs


def test_rollout_stops_on_wrapper_truncation():
    env = gym.make("CartPole-v1", max_episode_steps=1)
    try:
        result = rollout(env, Policy(4, 2, seed=7), seed=21)
    finally:
        env.close()
    assert result["length"] == 1
    assert result["steps"][0][3:] == [False, True]


def test_rollout_through_record_video(tmp_path):
    pytest.importorskip("moviepy")

    class RenderableEnv(gym.Env):
        metadata = {"render_modes": ["rgb_array"], "render_fps": 10}
        render_mode = "rgb_array"
        observation_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(2, dtype=np.float32), {}

        def step(self, action):
            return np.ones(2, dtype=np.float32), 1.0, True, False, {}

        def render(self):
            return np.zeros((16, 16, 3), dtype=np.uint8)

    env = gym.wrappers.RecordVideo(RenderableEnv(), video_folder=str(tmp_path / "videos"))
    try:
        result = rollout(env, Policy(2, 2, seed=7), seed=21)
    finally:
        env.close()
    assert result["length"] == 1
    assert result["steps"][0][3:] == [True, False]
    assert any(video.stat().st_size > 0 for video in (tmp_path / "videos").glob("*.mp4"))
