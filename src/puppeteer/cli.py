"""Command-line entry point for experiments and static reports."""

import argparse
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import gymnasium as gym

from .editor import endpoint_url
from .envs import SPECS
from .report import render_report
from .runner import RunConfig, run_experiment

DEFAULT_EVAL_SEEDS = tuple(2**31 + i for i in range(5))


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number


def positions(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated nonnegative integers") from exc
    if min(result) < 0 or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("values must be nonnegative and unique")
    return result


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="puppeteer", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run an RL weight-edit experiment")
    run.add_argument("--env", choices=SPECS, required=True)
    run.add_argument("--editor", choices=("llm", "frozen", "random"), default="llm")
    run.add_argument(
        "--base-url", help="Chat Completions API root, e.g. https://api.together.ai/v1"
    )
    run.add_argument("--model", help="model ID served by the supplied endpoint")
    run.add_argument("--episodes", type=positive_int, default=50)
    run.add_argument("--seed", type=int, default=42, help="initial policy and training RNG seed")
    run.add_argument(
        "--eval-every",
        type=positive_int,
        default=10,
        help="also evaluate before training and after the last episode",
    )
    run.add_argument(
        "--eval-seeds",
        type=positions,
        default=DEFAULT_EVAL_SEEDS,
        help="comma-separated held-out seeds (all >= 2147483648)",
    )
    run.add_argument(
        "--video-at",
        type=positions,
        default=(),
        help="comma-separated evaluation checkpoints to record (default: none)",
    )
    run.add_argument(
        "--response-format",
        choices=("json-schema", "json-object", "prompt"),
        default="json-schema",
        help="choose the structured output level the API supports",
    )
    run.add_argument("--max-output-tokens", type=positive_int, default=2048)
    run.add_argument("--timeout", type=positive_float, default=120, help="HTTP timeout in seconds")
    run.add_argument(
        "--out", type=Path, help="new run directory (default: dated directory under runs/)"
    )
    report = commands.add_parser("report", help="regenerate a run's static HTML report")
    report.add_argument("run", type=Path)
    report.add_argument("--output", type=Path)
    compare = commands.add_parser("compare", help="compare runs of the same environment")
    compare.add_argument("runs", type=Path, nargs="+")
    compare.add_argument("--output", type=Path, default=Path("comparison.html"))
    return root


def _run(args: argparse.Namespace, cli: argparse.ArgumentParser) -> int:
    if not 0 <= args.seed < 2**63:
        cli.error("--seed must be between 0 and 2^63-1")
    if max(args.video_at, default=0) > args.episodes:
        cli.error("--video-at checkpoints must be between 0 and --episodes")
    if not all(2**31 <= seed < 2**63 for seed in args.eval_seeds):
        cli.error("held-out seeds must be between 2^31 and 2^63-1, outside the training seed range")
    if args.editor == "llm":
        if not args.base_url or not args.model or not args.model.strip():
            cli.error("--base-url and --model are required for --editor llm")
        endpoint_url(args.base_url)
    elif args.base_url or args.model:
        cli.error("--base-url and --model are only valid for --editor llm")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = args.out or Path("runs") / f"{stamp}-{args.env}-{uuid4().hex[:8]}"
    config = RunConfig(
        env=args.env,
        editor=args.editor,
        seed=args.seed,
        episodes=args.episodes,
        eval_every=args.eval_every,
        eval_seeds=args.eval_seeds,
        video_at=args.video_at,
        base_url=args.base_url,
        model=args.model,
        response_format=args.response_format,
        max_output_tokens=args.max_output_tokens,
        timeout=args.timeout,
    )
    print(f"Run directory: {root}", flush=True)
    summary = run_experiment(root, config, api_key=os.environ.get("PUPPETEER_API_KEY"))
    report = render_report([root], root / "report.html")
    print(
        f"{summary['status']}: {summary['episodes_completed']} episode(s), "
        f"{summary['provider_calls']} provider call(s)\nReport: {report}"
    )
    if summary["status"] == "context_limit":
        print("Endpoint context limit reached; history was not truncated.", file=sys.stderr)
    elif summary["status"] == "provider_error":
        print(
            "Endpoint request failed. See edits.jsonl for the status. "
            "For schema incompatibility, try --response-format json-object or prompt.",
            file=sys.stderr,
        )
    return 0 if summary["status"] == "completed" else 1


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command == "run":
            return _run(args, cli)
        if args.command == "report":
            print(render_report([args.run], args.output or args.run / "report.html"))
        elif args.command == "compare":
            if len(args.runs) < 2:
                cli.error("compare requires at least two run directories")
            print(render_report(args.runs, args.output))
        return 0
    except gym.error.DependencyNotInstalled as exc:
        print(f"puppeteer: {exc} (for LunarLander, run uv sync --extra box2d)", file=sys.stderr)
    except (OSError, ValueError) as exc:
        print(f"puppeteer: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
