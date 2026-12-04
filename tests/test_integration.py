import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from puppeteer.cli import main
from puppeteer.editor import endpoint_url, parse_patch


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@contextmanager
def endpoint(replies):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), body))
            status, response = replies[len(requests) - 1]
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


def completion(patch, *, usage=None):
    return (
        200,
        {
            "choices": [{"message": {"content": json.dumps(patch)}, "finish_reason": "stop"}],
            "usage": usage,
        },
    )


def test_two_edits_share_context_and_save_only_selected_video(tmp_path, monkeypatch):
    monkeypatch.setenv("PUPPETEER_API_KEY", "integration-dummy-key")
    first_patch = {"edits": [{"tensor": "output_bias", "indices": [0], "values": [2.5]}]}
    bad_patch = {"edits": [{"tensor": "output_bias", "indices": [999], "values": [0]}]}
    root = tmp_path / "experiment"
    with endpoint(
        [
            completion(
                first_patch,
                usage={
                    "prompt_tokens": 100,
                    "completion_tokens": 12,
                    "completion_tokens_details": {"reasoning_tokens": 4},
                    "prompt_tokens_details": {"cached_tokens": 10},
                },
            ),
            completion(bad_patch, usage={"prompt_tokens": 200, "completion_tokens": 13}),
        ]
    ) as (url, requests):
        assert (
            main(
                [
                    "run",
                    "--env",
                    "CartPole-v1",
                    "--base-url",
                    url,
                    "--model",
                    "mock",
                    "--episodes",
                    "3",
                    "--eval-every",
                    "1",
                    "--video-at",
                    "2",
                    "--eval-seeds",
                    "2147483648",
                    "--out",
                    str(root),
                ]
            )
            == 0
        )
    assert len(requests) == 2
    assert requests[0][:2] == ("/v1/chat/completions", "Bearer integration-dummy-key")
    first_request = requests[0][2]
    second_request = requests[1][2]
    assert first_request["response_format"]["type"] == "json_schema"
    assert second_request["messages"][:2] == first_request["messages"]
    assert [turn["role"] for turn in second_request["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert json.loads(second_request["messages"][2]["content"]) == first_patch
    for n, turn in enumerate((first_request["messages"][-1], second_request["messages"][-1]), 1):
        sent = json.loads(turn["content"])
        local = records(root / "trajectories" / f"episode-{n:04d}.jsonl")
        assert sent["trajectory"]["steps"] == local[1:]
        assert sent["trajectory"]["initial_observation"] == local[0]["initial_observation"]
        assert 0 <= local[0]["seed"] < 2**31
    second_user = json.loads(second_request["messages"][-1]["content"])
    assert second_user["current_weights"]["output_bias"][0] == 2.5
    assert second_user["previous_edit_result"]["status"] == "applied"
    edits = records(root / "edits.jsonl")
    assert [edit["status"] for edit in edits] == ["applied", "rejected"]
    assert edits[0]["usage"] == {
        "input_tokens": 100,
        "cached_input_tokens": 10,
        "output_tokens": 12,
        "reasoning_tokens": 4,
    }
    assert edits[1]["usage"]["reasoning_tokens"] is None
    assert (root / "checkpoints/checkpoint-0001.json").read_bytes() == (
        root / "checkpoints/checkpoint-0003.json"
    ).read_bytes()
    evals = records(root / "evaluations.jsonl")
    assert [item["episode"] for item in evals if item["video"]] == [2]
    assert len(list((root / "videos").rglob("*.mp4"))) == 1
    assert (root / evals[2]["video"]).stat().st_size > 1000
    assert (root / "report.html").exists()
    assert "integration-dummy-key" not in (root / "config.json").read_text()


def test_context_error_stops_without_reset_or_extra_call(tmp_path):
    root = tmp_path / "limited"
    with endpoint([(400, {"error": {"code": "context_length_exceeded"}})]) as (url, requests):
        assert (
            main(
                [
                    "run",
                    "--env",
                    "CartPole-v1",
                    "--base-url",
                    url,
                    "--model",
                    "mock",
                    "--episodes",
                    "5",
                    "--out",
                    str(root),
                ]
            )
            == 1
        )
    assert len(requests) == 1
    summary = json.loads((root / "summary.json").read_text())
    assert summary["status"] == "context_limit"
    assert summary["episodes_completed"] == 1
    assert summary["evaluated_checkpoints"] == [0, 1]
    assert (root / "report.html").exists()


def test_baselines_compare_without_an_endpoint(tmp_path):
    runs = [tmp_path / name for name in ("frozen", "random")]
    for run in runs:
        assert (
            main(
                [
                    "run",
                    "--env",
                    "MountainCar-v0",
                    "--editor",
                    run.name,
                    "--episodes",
                    "2",
                    "--out",
                    str(run),
                ]
            )
            == 0
        )
        assert all("max_position" in episode for episode in records(run / "episodes.jsonl"))
        assert not (run / "videos").exists()
    assert not (runs[0] / "edits.jsonl").exists()
    assert len(records(runs[1] / "edits.jsonl")) == 1
    out = tmp_path / "compare.html"
    assert main(["compare", *map(str, runs), "--output", str(out)]) == 0
    assert "MountainCar-v0" in out.read_text()
    assert "Furthest position (MountainCar)" in out.read_text()


def test_patch_json_and_url_are_strict():
    for malformed in ('{"edits":[],"edits":[]}', '{"edits":NaN}', "[1,2]"):
        with pytest.raises(ValueError):
            parse_patch(malformed)
    for bad in (
        "https://name:secret@example.com/v1",
        "https://example.com/v1?api_key=bad",
        "http://example.com/v1",
    ):
        with pytest.raises(ValueError):
            endpoint_url(bad)
