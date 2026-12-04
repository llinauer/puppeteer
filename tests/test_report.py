import html
import json
from html.parser import HTMLParser

import pytest

from puppeteer.report import render_report


def _run(path, *, config=None, episodes=(), edits=(), evaluations=(), summary=None):
    path.mkdir()
    defaults = dict(
        env="MountainCar-v0", model="test-model", editor="llm", seed=1, eval_seeds=[4, 5]
    )
    (path / "config.json").write_text(json.dumps(defaults | (config or {})), encoding="utf-8")
    for name, records in (("episodes", episodes), ("edits", edits), ("evaluations", evaluations)):
        if records:
            (path / f"{name}.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
            )
    if summary is not None:
        (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return path


def _evaluation(episode, reward, video=None):
    return dict(episode=episode, mean_return=reward, returns=[reward - 1, reward + 1], video=video)


class _Tags(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.tags = []
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def _figure(source, name):
    script = source.rsplit("<script>\n", 1)[1]
    for line in script.splitlines():
        if f'Plotly.newPlot("{name}",' in line:
            data, _ = json.JSONDecoder().raw_decode(line.removeprefix("{const fig="))
            return data
    raise AssertionError(f"Missing chart: {name}")


def test_render_report_with_usage_and_video(tmp_path):
    run = _run(
        tmp_path / "sample run",
        episodes=[
            {"episode": 2, "length": 5, "return": -10},
            {"episode": 1, "length": 4, "return": -20},
        ],
        edits=[
            dict(
                episode=1,
                status="rejected",
                usage=dict(
                    input_tokens=10, cached_input_tokens=4, output_tokens=8, reasoning_tokens=7
                ),
            ),
            dict(
                episode=1,
                status="applied",
                usage=dict(input_tokens=5, cached_input_tokens=0, output_tokens=2),
            ),
            dict(episode=2, status="applied", usage=dict(input_tokens=4, output_tokens=None)),
        ],
        evaluations=[
            _evaluation(0, -20),
            _evaluation(1, -12, 'videos/a "b" #.mp4'),
            _evaluation(2, -10),
        ],
        summary={"status": "completed"},
    )
    recording = run / 'videos/a "b" #.mp4'
    recording.parent.mkdir()
    recording.touch()
    output = tmp_path / "reports" / "report.html"
    assert render_report([run], output) == output
    source = output.read_text(encoding="utf-8")
    tags = _Tags(source).tags
    assert [attrs for tag, attrs in tags if tag == "script"] == [{}, {}]
    assert [attrs["src"] for tag, attrs in tags if tag == "video"] == [
        "../sample%20run/videos/a%20%22b%22%20%23.mp4"
    ]
    returns = _figure(source, "episode-return")["data"][0]
    assert (returns["x"], returns["y"]) == ([1, 2], [-20, -10])
    scores = _figure(source, "held-out-return")["data"][0]
    assert scores["y"] == [-20, -12, -10]
    per_call = {trace["name"]: trace["y"] for trace in _figure(source, "call-tokens-1")["data"]}
    assert per_call == {
        "Input": [10, 5, 4],
        "Cached input": [4, 0, None],
        "Output": [8, 2, None],
        "Reasoning": [7, None, None],
        "Total": [18, 7, None],
    }
    cumulative = {
        trace["name"]: trace["y"] for trace in _figure(source, "cumulative-tokens-1")["data"]
    }
    assert cumulative["Total"] == [18, 25, 29]
    assert cumulative["Reasoning"] == [7, 7, 7]
    tradeoff = _figure(source, "reward-vs-tokens")["data"][0]
    assert (tradeoff["x"], tradeoff["y"]) == ([0, 25], [-20, -12])
    assert "<td>0</td>" in source and "<td>Not reported</td>" in source
    assert "completed" in source and "rejected" in source


def test_comparison_labels_baselines_and_warns_on_seed_mismatch(tmp_path):
    model = _run(tmp_path / "model", evaluations=[_evaluation(0, -20)])
    baseline = _run(
        tmp_path / "baseline",
        config={"editor": "frozen", "model": None, "eval_seeds": [5, 4]},
        evaluations=[_evaluation(1, -19)],
    )
    random = _run(
        tmp_path / "random",
        config={"editor": "random", "model": None},
        edits=[dict(episode=1, status="applied", patch={})],
        evaluations=[_evaluation(1, -18)],
    )
    output = render_report([model, baseline, random], tmp_path / "compare.html")
    source = output.read_text(encoding="utf-8")
    assert "Puppeteer run comparison" in source
    assert "Run 1: test-model" in source
    assert "Run 2: Frozen baseline (no edits)" in source
    assert "Run 3: Random-edit baseline" in source
    assert "evaluation seed lists differ" in source
    tradeoff = _figure(source, "reward-vs-tokens")["data"]
    assert [trace["name"] for trace in tradeoff] == [
        "Run 1: test-model",
        "Run 2: Frozen baseline (no edits)",
        "Run 3: Random-edit baseline",
    ]
    assert [(trace["x"], trace["y"]) for trace in tradeoff] == [
        ([0], [-20]),
        ([0], [-19]),
        ([0], [-18]),
    ]


def test_rejects_mixed_environments_and_requires_a_run(tmp_path):
    first = _run(tmp_path / "first")
    second = _run(tmp_path / "second", config={"env": "LunarLander-v3"})
    output = tmp_path / "result.html"
    with pytest.raises(ValueError, match="different environments"):
        render_report([first, second], output)
    with pytest.raises(ValueError, match="At least one run"):
        render_report([], output)
    assert not output.exists()


def test_handles_run_without_edits_evals_or_summary(tmp_path):
    run = _run(tmp_path / "run")
    source = render_report([run], tmp_path / "report.html").read_text(encoding="utf-8")
    assert "No edit calls recorded" in source
    assert "No held-out evaluations recorded" in source
    assert "No training episodes recorded" in source
    assert "<video" not in source


def test_escapes_untrusted_metadata_and_rejects_unsafe_video_paths(tmp_path):
    payload = '</script><img src=x onerror="danger">'
    videos = (
        "./videos/clip.mp4",
        "https://example.test/a.mp4",
        "//example.test/a.mp4",
        "/etc/passwd",
        "../private.mp4",
        "javascript:example()",
        "videos/symlink.mp4",
    )
    run = _run(
        tmp_path / 'run "<name>"',
        config={"env": payload, "model": payload},
        episodes=[{"episode": 1, "return": payload}],
        edits=[dict(episode=1, status=payload, usage=None)],
        evaluations=[_evaluation(i, 0, video) for i, video in enumerate(videos)],
        summary={"status": payload},
    )
    outside = tmp_path / "outside.mp4"
    outside.touch()
    video_dir = run / "videos"
    video_dir.mkdir()
    (video_dir / "clip.mp4").touch()
    (video_dir / "symlink.mp4").symlink_to(outside)
    source = render_report([run], run / "report.html").read_text(encoding="utf-8")
    assert payload not in source
    assert html.escape(payload) in source
    assert html.escape(str(run)) in source
    tags = _Tags(source).tags
    assert not any(
        tag == "img" or any(attr.startswith("on") for attr in attrs) for tag, attrs in tags
    )
    assert [attrs["src"] for tag, attrs in tags if tag == "video"] == ["videos/clip.mp4"]
    assert source.count("invalid relative video path") == 6
    assert _figure(source, "episode-return")["data"][0]["y"] == [None]
