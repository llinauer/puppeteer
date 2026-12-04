"""Run seeded training episodes, direct edits, and separate held-out evaluations."""

import os
import random
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium.wrappers import RecordVideo

from .editor import INSTRUCTIONS, ChatEditor, compact, parse_patch
from .envs import SPECS, rollout
from .policy import Policy


@dataclass(frozen=True)
class RunConfig:
    env: str
    editor: str
    seed: int
    episodes: int
    eval_every: int
    eval_seeds: tuple[int, ...]
    video_at: tuple[int, ...]
    base_url: str | None = None
    model: str | None = None
    response_format: str = "json-schema"
    max_output_tokens: int = 2048
    timeout: float = 120


def append_json(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(compact(value) + "\n")


def write_json(path: Path, value: Any) -> None:
    path.write_text(compact(value) + "\n", encoding="utf-8")


def save_trajectory(path: Path, seed: int, trajectory: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        head = {key: value for key, value in trajectory.items() if key != "steps"}
        file.write(compact({"seed": seed, **head}) + "\n")
        file.writelines(compact(row) + "\n" for row in trajectory["steps"])


def random_patch(policy: Policy, rng: random.Random) -> dict:
    name, tensor = rng.choice(list(policy.named_parameters()))
    index = rng.randrange(tensor.numel())
    value = tensor.detach().reshape(-1)[index].item() + rng.gauss(0, 0.1)
    return {"edits": [{"tensor": name, "indices": [index], "values": [value]}]}


def user_message(episode: int, trajectory: dict, previous: dict | None, policy: Policy) -> dict:
    return {
        "role": "user",
        "content": compact(
            {
                "episode": episode,
                "previous_edit_result": previous,
                "current_weights": policy.snapshot(),
                "trajectory": trajectory,
            }
        ),
    }


def _video(root: Path, config: RunConfig, policy: Policy, episode: int) -> str:
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    prefix = f"checkpoint-{episode:04d}"
    video_dir = root / "videos" / prefix
    with ExitStack() as stack:
        env = stack.enter_context(closing(gym.make(config.env, render_mode="rgb_array")))
        recorder = RecordVideo(
            env,
            str(video_dir),
            episode_trigger=lambda index: index == 0,
            name_prefix=prefix,
            gc_trigger=None,
        )
        stack.pop_all()  # From here, RecordVideo owns the underlying environment.
        with closing(recorder):
            rollout(recorder, policy, config.eval_seeds[0])
    video = video_dir / f"{prefix}-episode-0.mp4"
    if not video.is_file():
        raise OSError(f"Video recorder produced no file: {video}")
    return video.relative_to(root).as_posix()


def run_experiment(root: Path, config: RunConfig, *, api_key: str | None = None) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    for subdir in ("trajectories", "checkpoints"):
        (root / subdir).mkdir()
    spec = SPECS[config.env]
    write_json(
        root / "config.json",
        {**asdict(config), "format_version": 1, "architecture": "linear-tanh8-linear-argmax"},
    )
    status = "completed"
    completed = calls = 0
    checkpoints: set[int] = set()
    previous = None
    training_rng = random.Random(config.seed)
    random_editor_rng = random.Random(config.seed ^ 0x5EED)
    policy = Policy(len(spec["observation_labels"]), len(spec["action_labels"]), config.seed)
    messages = [
        {
            "role": "system",
            "content": INSTRUCTIONS
            + "\nEnvironment: "
            + compact(
                {
                    "id": config.env,
                    **spec,
                    "step_columns": [
                        "action_index",
                        "reward",
                        "next_observation",
                        "terminated",
                        "truncated",
                    ],
                }
            ),
        }
    ]
    chat_log = root / "conversation.jsonl"
    if config.editor == "llm":
        append_json(chat_log, messages[0])

    def evaluate(env: gym.Env, episode: int) -> None:
        if episode in checkpoints:
            return
        returns = [rollout(env, policy, seed)["return"] for seed in config.eval_seeds]
        write_json(root / "checkpoints" / f"checkpoint-{episode:04d}.json", policy.snapshot())
        video = _video(root, config, policy, episode) if episode in config.video_at else None
        append_json(
            root / "evaluations.jsonl",
            {
                "episode": episode,
                "returns": returns,
                "mean_return": sum(returns) / len(returns),
                "video": video,
                "provider_calls": calls,
            },
        )
        checkpoints.add(episode)

    try:
        with ExitStack() as stack:
            train = stack.enter_context(closing(gym.make(config.env)))
            held_out = stack.enter_context(closing(gym.make(config.env)))
            chat = None
            if config.editor == "llm":
                assert config.base_url is not None and config.model is not None
                chat = stack.enter_context(
                    ChatEditor(
                        config.base_url,
                        config.model,
                        api_key,
                        config.response_format,
                        config.max_output_tokens,
                        config.timeout,
                    )
                )
            evaluate(held_out, 0)
            for episode in range(1, config.episodes + 1):
                episode_seed = training_rng.randrange(2**31)
                trajectory = rollout(train, policy, episode_seed)
                relative = Path("trajectories") / f"episode-{episode:04d}.jsonl"
                save_trajectory(root / relative, episode_seed, trajectory)
                record = {
                    "episode": episode,
                    "seed": episode_seed,
                    "return": trajectory["return"],
                    "length": trajectory["length"],
                    "trajectory": relative.as_posix(),
                }
                if config.env == "MountainCar-v0":
                    record["max_position"] = max(
                        trajectory["initial_observation"][0],
                        *(row[2][0] for row in trajectory["steps"]),
                    )
                    trajectory["max_position"] = record["max_position"]
                append_json(root / "episodes.jsonl", record)
                completed = episode
                if episode < config.episodes and chat is not None:
                    message = user_message(episode, trajectory, previous, policy)
                    append_json(chat_log, message)
                    messages.append(message)
                    calls += 1
                    reply = chat.request(messages)
                    if reply.content:
                        assistant = {"role": "assistant", "content": reply.content}
                        append_json(chat_log, assistant)
                        messages.append(assistant)
                    event: dict = {
                        "episode": episode,
                        "provider_call": calls,
                        "status": reply.status,
                        "usage": reply.usage,
                    }
                    if reply.http_status is not None:
                        event["http_status"] = reply.http_status
                    if reply.error:
                        event["error"] = reply.error
                    if reply.status == "received":
                        try:
                            patch = parse_patch(reply.content or "")
                            policy.apply(patch)
                        except (ValueError, RecursionError) as exc:
                            event.update(status="rejected", error=str(exc))
                        else:
                            event.update(
                                status="applied" if patch["edits"] else "no_change", patch=patch
                            )
                    append_json(root / "edits.jsonl", event)
                    previous = {
                        key: event[key] for key in ("episode", "status", "error") if key in event
                    }
                    if reply.status in {"context_limit", "provider_error"}:
                        status = reply.status
                elif episode < config.episodes and config.editor == "random":
                    patch = random_patch(policy, random_editor_rng)
                    policy.apply(patch)
                    append_json(
                        root / "edits.jsonl",
                        {"episode": episode, "status": "applied", "patch": patch},
                    )
                if (
                    episode % config.eval_every == 0
                    or episode == config.episodes
                    or episode in config.video_at
                    or status != "completed"
                ):
                    evaluate(held_out, episode)
                if status != "completed":
                    break
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except Exception:
        status = "failed"
        raise
    finally:
        summary = {
            "status": status,
            "episodes_completed": completed,
            "provider_calls": calls,
            "evaluated_checkpoints": sorted(checkpoints),
        }
        write_json(root / "summary.json", summary)
    return summary
