"""Environment metadata and full-episode trajectory collection."""

from typing import Any

from gymnasium import Env

from .policy import Policy

SPECS = {
    "CartPole-v1": {
        "observation_labels": [
            "Cart position",
            "Cart velocity",
            "Pole angle",
            "Pole angular velocity",
        ],
        "action_labels": ["Push left", "Push right"],
    },
    "MountainCar-v0": {
        "observation_labels": ["Position", "Velocity"],
        "action_labels": ["Accelerate left", "Coast", "Accelerate right"],
    },
    "LunarLander-v3": {
        "observation_labels": [
            "Horizontal position",
            "Vertical position",
            "Horizontal velocity",
            "Vertical velocity",
            "Angle",
            "Angular velocity",
            "Left leg contact",
            "Right leg contact",
        ],
        "action_labels": [
            "Do nothing",
            "Fire left engine",
            "Fire main engine",
            "Fire right engine",
        ],
    },
}


def rollout(env: Env, policy: Policy, seed: int) -> dict[str, Any]:
    """Run one seeded episode through the supplied environment or wrapper."""
    observation, _ = env.reset(seed=seed)
    initial = [float(value) for value in observation]
    steps = []
    total_reward = 0.0

    while True:
        action = int(policy.act(observation))
        observation, reward, terminated, truncated, _ = env.step(action)
        reward = float(reward)
        steps.append(
            [
                action,
                reward,
                [float(value) for value in observation],
                bool(terminated),
                bool(truncated),
            ]
        )
        total_reward += reward
        if terminated or truncated:
            return {
                "initial_observation": initial,
                "steps": steps,
                "return": total_reward,
                "length": len(steps),
            }
