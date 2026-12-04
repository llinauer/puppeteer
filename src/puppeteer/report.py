"""Render standalone HTML reports from experiment artifacts."""

import html
import json
import math
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

_TOKEN_TYPES = {
    "input_tokens": "Input",
    "cached_input_tokens": "Cached input",
    "output_tokens": "Output",
    "reasoning_tokens": "Reasoning",
}
_BASELINE_EDITORS = {"baseline", "none", "off", "disabled", "no-edit", "noop", "no-op"}
_COLORS = ("#2563eb", "#b45309", "#047857", "#7e22ce", "#be123c", "#0e7490")


@dataclass
class _Run:
    path: Path
    number: int
    config: dict[str, Any]
    episodes: list[dict[str, Any]]
    edits: list[dict[str, Any]]
    evaluations: list[dict[str, Any]]
    summary: dict[str, Any]

    @property
    def label(self) -> str:
        editor = str(self.config.get("editor"))
        model = self.config.get("model")
        editor_key = editor.strip().lower().replace("_", "-")
        if editor_key == "random":
            name = "Random-edit baseline"
        elif editor_key == "frozen":
            name = "Frozen baseline (no edits)"
        elif editor_key in _BASELINE_EDITORS or (not self.config.get("editor") and not model):
            name = f"Baseline ({model})" if model else "Baseline (no editor)"
        else:
            name = str(model) if model else editor
        return f"Run {self.number}: {name}"


def _read_object(path: Path, *, optional: bool = False) -> dict[str, Any]:
    if optional and not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON in {path}:{number}: {exc}") from exc
            if not isinstance(record, dict) or type(record.get("episode")) is not int:
                raise ValueError(f"Expected an object with an integer episode in {path}:{number}")
            records.append(record)
    return records


def _load_run(path: Path, number: int) -> _Run:
    return _Run(
        path,
        number,
        _read_object(path / "config.json"),
        sorted(_read_records(path / "episodes.jsonl"), key=lambda row: row["episode"]),
        _read_records(path / "edits.jsonl"),
        sorted(_read_records(path / "evaluations.jsonl"), key=lambda row: row["episode"]),
        _read_object(path / "summary.json", optional=True),
    )


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _display(value: Any) -> str:
    return "Not reported" if value is None else _escape(value)


def _reward(value: Any) -> int | float | None:
    # Keep untrusted strings out of Plotly's category and hover labels.
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return value
    return None


def _usage(edit: dict[str, Any]) -> dict[str, int | None]:
    usage = edit.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    return {
        key: value if type(value := usage.get(key)) is int and value >= 0 else None
        for key in _TOKEN_TYPES
    }


def _edit_totals(usage: dict[str, int | None]) -> int | None:
    incoming, outgoing = usage["input_tokens"], usage["output_tokens"]
    # Cached input and reasoning are already included in input and output respectively.
    return incoming + outgoing if incoming is not None and outgoing is not None else None


def _evaluation_tokens(run: _Run, usage: list[dict[str, int | None]]) -> list[int | None]:
    """For each evaluation, sum all attempts through that episode, or mark unknown."""
    attempts = sorted(zip(run.edits, usage), key=lambda item: item[0]["episode"])
    pending = iter(attempts)
    next_attempt = next(pending, None)
    total = 0
    complete = True
    points = []
    for evaluation in run.evaluations:
        while next_attempt is not None and next_attempt[0]["episode"] <= evaluation["episode"]:
            call_total = _edit_totals(next_attempt[1])
            if call_total is None:
                complete = False
            else:
                total += call_total
            next_attempt = next(pending, None)
        points.append(total if complete else None)
    return points


def _subtotals(values: Iterable[int | None]) -> list[int | None]:
    """Known cumulative subtotal, leaving a gap until the first reported value."""
    total = None
    result = []
    for value in values:
        if value is not None:
            total = (total if total is not None else 0) + value
        result.append(total)
    return result


def _trace_name(run: _Run) -> str:
    # Plotly trace names support a subset of HTML. Use only a restricted set of
    # plain characters; all labels are also shown as escaped text in the run cards.
    label = run.label
    return label if re.fullmatch(r"[a-zA-Z0-9 ._:()/+-]{1,100}", label) else f"Run {run.number}"


def _chart_script(figures: list[tuple[str, go.Figure]]) -> str:
    # Plotly's bundle is trusted. Figure JSON is not: escape HTML delimiters even
    # within quoted JS strings so a data value cannot close the inline script.
    translation = str.maketrans(
        {
            "<": r"\u003c",
            ">": r"\u003e",
            "&": r"\u0026",
            "\u2028": r"\u2028",
            "\u2029": r"\u2029",
        }
    )
    scripts = []
    for element_id, figure in figures:
        figure.update_layout(template=None, margin=dict(l=60, r=20, t=25, b=55))
        spec = figure.to_json().translate(translation)
        scripts.append(
            f'{{const fig={spec}; Plotly.newPlot("{element_id}", fig.data, fig.layout, '
            "{responsive:true, displaylogo:false});}"
        )
    return f"<script>{get_plotlyjs()}</script>\n<script>\n" + "\n".join(scripts) + "\n</script>"


def _chart(
    figures: list[tuple[str, go.Figure]],
    figure: go.Figure,
    element_id: str,
    x_title: str,
    y_title: str,
    empty: str,
) -> str:
    if not figure.data:
        return f'<p class="muted">{empty}</p>'
    figure.update_layout(xaxis_title=x_title, yaxis_title=y_title)
    figures.append((element_id, figure))
    return f'<div id="{element_id}" class="chart"></div>'


def _line(figure: go.Figure, run: _Run, x: list, y: list, mode: str = "lines+markers") -> None:
    color = _COLORS[(run.number - 1) % len(_COLORS)]
    figure.add_scatter(
        x=x,
        y=y,
        name=_trace_name(run),
        mode=mode,
        line_color=color,
        marker_color=color,
        connectgaps=False,
    )


def _video_url(run: _Run, value: Any, output: Path) -> str | None:
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        return None
    path = Path(value)
    # A URI, absolute path, or traversal is not a recording owned by this run.
    if path.is_absolute() or ".." in path.parts or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", value):
        return None
    try:
        root = run.path.resolve()
        full = (root / path).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    if full == root or not full.is_relative_to(root):
        return None
    relative = Path(os.path.relpath(full, start=output.parent.resolve())).as_posix()
    return quote(relative, safe="/")


def _table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    header = "".join(f'<th scope="col">{_escape(value)}</th>' for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{_display(value)}</td>" for value in row) + "</tr>" for row in rows
    )
    return f'<div class="table-scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def _metadata(run: _Run) -> str:
    config = run.config
    fields = {
        "Run directory": run.path,
        "Environment": config.get("env"),
        "Model": config.get("model"),
        "Editor": config.get("editor"),
        "Training seed": config.get("seed"),
        "Evaluation seeds": config.get("eval_seeds"),
        "Status": run.summary.get("status"),
    }
    details = "".join(f"<dt>{key}</dt><dd>{_display(value)}</dd>" for key, value in fields.items())
    color = _COLORS[(run.number - 1) % len(_COLORS)]
    return f'<article style="--run-color:{color}"><h3>{_escape(run.label)}</h3><dl>{details}</dl></article>'


def _edit_section(
    run: _Run, figures: list[tuple[str, go.Figure]], usage: list[dict[str, int | None]]
) -> str:
    heading = f"<h3>{_escape(run.label)}</h3>"
    if not usage:
        return heading + '<p class="muted">No edit calls recorded.</p>'
    per_call, cumulative = go.Figure(), go.Figure()
    calls = list(range(1, len(usage) + 1))
    for key, name in _TOKEN_TYPES.items():
        values = [item[key] for item in usage]
        if any(value is not None for value in values):
            per_call.add_scatter(
                x=calls, y=values, name=name, mode="lines+markers", connectgaps=False
            )
            cumulative.add_scatter(x=calls, y=_subtotals(values), name=name, mode="lines+markers")
    totals = [_edit_totals(item) for item in usage]
    if any(total is not None for total in totals):
        per_call.add_scatter(
            x=calls, y=totals, name="Total", mode="lines+markers", connectgaps=False
        )
    # Sum known input and output independently: a call may report only one.
    input_sums = _subtotals(item["input_tokens"] for item in usage)
    output_sums = _subtotals(item["output_tokens"] for item in usage)
    if any(value is not None for value in input_sums + output_sums):
        known_totals = [
            None if inc is None and out is None else (inc or 0) + (out or 0)
            for inc, out in zip(input_sums, output_sums)
        ]
        cumulative.add_scatter(x=calls, y=known_totals, name="Total", mode="lines+markers")
    missing = "No token counts reported for these calls."
    per_call_chart = _chart(
        figures, per_call, f"call-tokens-{run.number}", "Edit call", "Tokens", missing
    )
    cumulative_chart = _chart(
        figures, cumulative, f"cumulative-tokens-{run.number}", "Edit call", "Known tokens", missing
    )
    rows = (
        (index, edit["episode"], edit.get("status"), *item.values(), total)
        for index, (edit, item, total) in enumerate(zip(run.edits, usage, totals), 1)
    )
    breakdown = _table(("Call", "Episode", "Status", *_TOKEN_TYPES.values(), "Total"), rows)
    return (
        heading
        + "<h4>Per-call tokens</h4>"
        + per_call_chart
        + "<h4>Cumulative tokens (known subtotals)</h4>"
        + cumulative_chart
        + "<details><summary>Token breakdown by call</summary>"
        + breakdown
        + "</details>"
    )


def _evaluation_section(run: _Run, totals: list[int | None], output: Path) -> str:
    heading = f"<h3>{_escape(run.label)}</h3>"
    if not run.evaluations:
        return heading + '<p class="muted">No held-out evaluations recorded.</p>'
    table_rows = []
    videos = []
    for evaluation, total in zip(run.evaluations, totals):
        episode = evaluation["episode"]
        table_rows.append(
            (
                episode,
                evaluation.get("mean_return"),
                evaluation.get("returns"),
                evaluation.get("provider_calls"),
                total,
            )
        )
        if evaluation.get("video") is not None:
            url = _video_url(run, evaluation["video"], output)
            if url is not None:
                videos.append(
                    f'<figure><video controls preload="none" src="{_escape(url)}"></video>'
                    f"<figcaption>Episode {episode}</figcaption></figure>"
                )
            else:
                videos.append(
                    f'<p class="muted">Episode {episode}: invalid relative video path.</p>'
                )
    scores = _table(
        ("Episode", "Mean return", "Returns", "Provider calls", "Cumulative total tokens"),
        table_rows,
    )
    return heading + scores + (f'<div class="videos">{"".join(videos)}</div>' if videos else "")


_STYLE = """
:root { color-scheme: light; font-family: system-ui, sans-serif; color: #172033; background: #f8fafc; }
body { margin: 0 auto; max-width: 76rem; padding: 1.5rem; }
section { margin: 2rem 0; }
.runs, .videos { display: flex; flex-wrap: wrap; gap: 1rem; }
article { border: 1px solid #d5dbe4; border-left: .35rem solid var(--run-color); border-radius: .4rem;
          background: white; padding: 1rem; flex: 1 1 18rem; min-width: 0; overflow-wrap: anywhere; }
article h3 { margin-top: 0; }
dl { display: grid; grid-template-columns: auto 1fr; gap: .35rem 1rem; margin-bottom: 0; }
dt { font-weight: 600; }
dd { margin: 0; }
.chart { min-height: 360px; background: white; }
.muted { color: #4b5563; }
.warning { padding: .8rem 1rem; border-left: .35rem solid #b45309; background: #fff3da; }
.table-scroll { overflow-x: auto; }
table { border-collapse: collapse; background: white; }
th, td { padding: .45rem .7rem; border: 1px solid #d5dbe4; text-align: left; }
summary { cursor: pointer; margin: .75rem 0; }
figure { margin: 1rem 0; }
video { width: min(28rem, 100%); background: #172033; }
"""


def render_report(runs: list[Path], output: Path) -> Path:
    """Write a single-run or comparison report, with offline charts and relative videos."""
    if not runs:
        raise ValueError("At least one run is required")
    loaded = [_load_run(Path(path), index) for index, path in enumerate(runs, 1)]
    output = Path(output)
    env = loaded[0].config.get("env")
    if any(run.config.get("env") != env for run in loaded[1:]):
        raise ValueError(
            "Cannot compare runs from different environments; runs must use the same environment"
        )
    different_seeds = any(
        run.config.get("eval_seeds") != loaded[0].config.get("eval_seeds") for run in loaded[1:]
    )
    warnings = (
        '<p class="warning" role="note">Warning: evaluation seed lists differ between runs. '
        "Held-out scores are not directly comparable.</p>"
        if different_seeds
        else ""
    )
    figures: list[tuple[str, go.Figure]] = []
    episode_return, held_out, token_reward = go.Figure(), go.Figure(), go.Figure()
    progress = go.Figure()
    usage_by_run = []
    totals_by_run = []
    for run in loaded:
        # Random patches run locally, not through a model. A missing usage object
        # on a provider attempt, in contrast, is unknown rather than free.
        if run.config.get("editor") == "random":
            run.edits = [edit for edit in run.edits if "provider_call" in edit or "usage" in edit]
        usage = [_usage(edit) for edit in run.edits]
        tokens = _evaluation_tokens(run, usage)
        usage_by_run.append(usage)
        totals_by_run.append(tokens)
        if run.episodes:
            _line(
                episode_return,
                run,
                [row["episode"] for row in run.episodes],
                [_reward(row.get("return")) for row in run.episodes],
            )
        position_rows = [
            row for row in run.episodes if _reward(row.get("max_position")) is not None
        ]
        if position_rows:
            _line(
                progress,
                run,
                [row["episode"] for row in position_rows],
                [row["max_position"] for row in position_rows],
            )
        if run.evaluations:
            _line(
                held_out,
                run,
                [row["episode"] for row in run.evaluations],
                [_reward(row.get("mean_return")) for row in run.evaluations],
            )
        points = [
            (total, reward)
            for total, row in zip(tokens, run.evaluations)
            if total is not None and (reward := _reward(row.get("mean_return"))) is not None
        ]
        if points:
            _line(
                token_reward,
                run,
                [point[0] for point in points],
                [point[1] for point in points],
                mode="markers",
            )

    episodes = _chart(
        figures,
        episode_return,
        "episode-return",
        "Episode",
        "Return",
        "No training episodes recorded.",
    )
    position_chart = (
        _chart(figures, progress, "furthest-position", "Episode", "Max position", "")
        if progress.data
        else ""
    )
    if position_chart:
        position_chart = (
            "<section><h2>Furthest position (MountainCar)</h2>" + position_chart + "</section>"
        )
    scores = _chart(
        figures,
        held_out,
        "held-out-return",
        "Episode",
        "Mean held-out return",
        "No held-out evaluations recorded.",
    )
    tradeoff = _chart(
        figures,
        token_reward,
        "reward-vs-tokens",
        "Cumulative total tokens",
        "Mean held-out return",
        "No held-out scores with a known cumulative token total.",
    )
    edits = "".join(_edit_section(run, figures, usage) for run, usage in zip(loaded, usage_by_run))
    evaluations = "".join(
        _evaluation_section(run, totals, output) for run, totals in zip(loaded, totals_by_run)
    )
    metadata = "".join(_metadata(run) for run in loaded)
    title = "Puppeteer run comparison" if len(loaded) > 1 else "Puppeteer run report"
    scripts = _chart_script(figures) if figures else ""
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{_STYLE}</style></head>
<body><main><h1>{title}</h1>{warnings}<section aria-label="Runs"><div class="runs">{metadata}</div></section>
<noscript><p>JavaScript is required for the charts. Evaluation and token tables are available below.</p></noscript>
<section><h2>Episode return</h2>{episodes}</section>{position_chart}
<section><h2>Held-out scores</h2>{scores}</section>
<section><h2>Held-out reward vs. cumulative total tokens</h2>
<p class="muted">Includes every edit attempt through the evaluation episode. Evaluations are omitted from this chart if any prior attempt is missing input or output tokens. With no edit calls, the total is zero.</p>{tradeoff}</section>
<section><h2>Token usage</h2><p class="muted">Total = input + output. Cached input and reasoning are included in those counts, not added again. Per-call gaps mean not reported, not zero. Cumulative lines sum reported values only and can undercount actual usage.</p>{edits}</section>
<section><h2>Evaluation details and videos</h2>{evaluations}</section>
</main>{scripts}</body></html>
"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")
    return output
