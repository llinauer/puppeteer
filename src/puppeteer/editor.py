"""An endpoint-neutral Chat Completions client and weight-edit protocol."""

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

USAGE_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")
PATCH_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["edits"],
    "properties": {
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["tensor", "indices", "values"],
                "properties": {
                    "tensor": {"type": "string"},
                    "indices": {"type": "array", "items": {"type": "integer"}},
                    "values": {"type": "array", "items": {"type": "number"}},
                },
            },
        },
    },
}
INSTRUCTIONS = """You directly program a tiny deterministic RL policy with numeric tensor edits.
Maximize episode return. The network is Linear -> Tanh -> Linear -> argmax, with PyTorch
weight layout [output, input] and no observation normalization. Episodes and the outcome
of earlier edits arrive in order. Use the actual current weights, not your prior proposal.
Return only a JSON object {"edits":[{"tensor":"name","indices":[0,3],"values":[0.5,-1]}]}.
Indices are zero-based, row-major flattened offsets; values REPLACE entries, not add deltas.
Empty indices replace the entire named tensor with flattened values. No duplicate writes.
Use {"edits":[]} for no change. Never return code or prose."""


def compact(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _count(*values: Any) -> int | None:
    return next((v for v in values if type(v) is int and v >= 0), None)


def usage_counts(payload: dict) -> dict[str, int | None]:
    usage = _mapping(payload.get("usage"))
    input_details = _mapping(usage.get("prompt_tokens_details"))
    output_details = _mapping(usage.get("completion_tokens_details"))
    return {
        "input_tokens": _count(usage.get("prompt_tokens")),
        "cached_input_tokens": _count(
            input_details.get("cached_tokens"), usage.get("cached_tokens")
        ),
        "output_tokens": _count(usage.get("completion_tokens")),
        "reasoning_tokens": _count(
            output_details.get("reasoning_tokens"), usage.get("reasoning_tokens")
        ),
    }


def endpoint_url(base_url: str) -> str:
    url = urlsplit(base_url)
    if (
        url.scheme not in {"https", "http"}
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or any(ch.isspace() for ch in base_url)
    ):
        raise ValueError(
            "base URL must be an HTTP(S) API root without credentials, query, or fragment"
        )
    if url.scheme == "http" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("use HTTPS for a remote endpoint; HTTP is allowed for localhost only")
    # Accessing port also rejects malformed port numbers before the run starts.
    _ = url.port
    return base_url.rstrip("/") + "/chat/completions"


@dataclass
class Reply:
    status: str
    usage: dict[str, int | None]
    content: str | None = None
    error: str | None = None
    http_status: int | None = None


class ChatEditor:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None,
        response_format: str,
        max_output_tokens: int,
        timeout: float,
    ) -> None:
        self.endpoint = endpoint_url(base_url)
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
        )
        self.response_format = {
            "json-schema": {
                "type": "json_schema",
                "json_schema": {"name": "weight_patch", "strict": True, "schema": PATCH_SCHEMA},
            },
            "json-object": {"type": "json_object"},
            "prompt": None,
        }[response_format]

    def __enter__(self) -> "ChatEditor":
        return self

    def __exit__(self, *_: Any) -> None:
        self.client.close()

    def request(self, messages: list[dict[str, str]]) -> Reply:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_output_tokens,
        }
        if self.response_format is not None:
            body["response_format"] = self.response_format
        try:
            response = self.client.post(self.endpoint, json=body)
        except httpx.RequestError as exc:
            return Reply("provider_error", usage_counts({}), error=type(exc).__name__)
        try:
            payload = _mapping(response.json())
        except ValueError:
            payload = {}
        usage = usage_counts(payload)
        if not response.is_success or payload.get("error"):
            diagnostic = str(payload.get("error", "")).lower()
            context_phrases = (
                "context_length_exceeded",
                "context_window_exceeded",
                "maximum context length",
                "exceeds the context",
                "context window",
                "too many input tokens",
                "prompt is too long",
            )
            context_limit = response.status_code == 413 or any(
                phrase in diagnostic for phrase in context_phrases
            )
            status = "context_limit" if context_limit else "provider_error"
            return Reply(
                status,
                usage,
                error=f"endpoint returned HTTP {response.status_code}",
                http_status=response.status_code,
            )
        choices = payload.get("choices")
        choice = _mapping(choices[0]) if isinstance(choices, list) and choices else {}
        content = _mapping(choice.get("message")).get("content")
        content = content if isinstance(content, str) else None
        finish = choice.get("finish_reason")
        if finish not in (None, "stop") or not content:
            return Reply("rejected", usage, content, "missing or incomplete model response")
        return Reply("received", usage, content)


def parse_patch(content: str) -> dict:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict:
        result: dict = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key in patch JSON")
            result[key] = value
        return result

    def reject_constant(_: str) -> None:
        raise ValueError("non-finite number in patch JSON")

    value = json.loads(content, object_pairs_hook=no_duplicates, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("patch must be a JSON object")
    return value
