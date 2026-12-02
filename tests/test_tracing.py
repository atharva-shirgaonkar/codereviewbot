"""Tests for optional and privacy-limited tracing."""

import json
import sys
from contextlib import contextmanager

import pytest
from pydantic import SecretStr

from codereviewbot import tracing
from codereviewbot.agent import loop
from codereviewbot.agent.fake_client import FakeLLMClient
from codereviewbot.agent.types import ModelResponse, Usage
from codereviewbot.config import Settings


def test_empty_langfuse_environment_values_become_none(monkeypatch: pytest.MonkeyPatch) -> None:
    from codereviewbot import config

    monkeypatch.setattr(config, "load_dotenv", lambda: False)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "  ")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    monkeypatch.setenv("LANGFUSE_HOST", " ")

    settings = config.get_settings()

    assert settings.langfuse_public_key is None
    assert settings.langfuse_secret_key is None
    assert settings.langfuse_host is None


def test_tracing_is_noop_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracing, "get_settings", lambda: Settings())
    monkeypatch.setattr(tracing, "_client", None)

    with tracing.trace_review("review", {"repo": "owner/repo"}):
        pass
    with tracing.trace_generation("model", {"prompt_tokens": 1}):
        pass


def test_tracing_is_noop_when_langfuse_is_not_importable(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        langfuse_public_key="fake-public",
        langfuse_secret_key=SecretStr("fake-secret"),
    )
    monkeypatch.setattr(tracing, "get_settings", lambda: settings)
    monkeypatch.setattr(tracing, "_client", None)
    monkeypatch.setitem(sys.modules, "langfuse", None)

    with tracing.trace_review("review", {}):
        pass


def test_fake_tracer_receives_only_allowed_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeObservation:
        def __init__(self) -> None:
            self.updates: list[dict[str, object]] = []

        def update(self, **kwargs: object) -> None:
            self.updates.append(kwargs)

    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []
            self.observation = FakeObservation()

        @contextmanager
        def start_as_current_observation(self, **kwargs: object):
            self.calls.append(kwargs)
            yield self.observation

    client = FakeClient()
    monkeypatch.setattr(tracing, "_get_client", lambda: client)
    metadata = {
        "repo": "owner/repo",
        "pr_number": 7,
        "model_name": "fake-model",
        "step_number": 2,
        "tool_names": ["read_file"],
        "diff": "PRIVATE DIFF",
        "github_token": "PRIVATE TOKEN",
    }
    with tracing.trace_review("review", metadata):
        pass
    usage = {"prompt_tokens": 10, "completion_tokens": 4, "diff": "PRIVATE DIFF"}
    with tracing.trace_generation("fake-model", usage):
        pass

    serialized = json.dumps([client.calls, client.observation.updates])
    assert "PRIVATE DIFF" not in serialized
    assert "PRIVATE TOKEN" not in serialized
    assert client.calls[0]["metadata"] == {
        "repo": "owner/repo",
        "pr_number": 7,
        "model_name": "fake-model",
        "step_number": 2,
        "tool_names": ["read_file"],
    }
    assert client.observation.updates[-1] == {
        "usage_details": {"prompt_tokens": 10, "completion_tokens": 4}
    }


def test_tracing_failure_does_not_break_review(monkeypatch: pytest.MonkeyPatch) -> None:
    class BrokenClient:
        def start_as_current_observation(self, **kwargs: object):
            raise RuntimeError("private-tracer-detail")

    monkeypatch.setattr(tracing, "_get_client", lambda: BrokenClient())
    monkeypatch.setattr(loop, "get_settings", lambda: Settings(llm_model="fake-model"))
    monkeypatch.setattr(loop.tools, "get_diff", lambda repo, pr_number: "fake diff")
    client = FakeLLMClient(
        [
            ModelResponse(
                content='{"summary":"ok","comments":[]}',
                tool_calls=[],
                usage=Usage(prompt_tokens=1, completion_tokens=1),
            )
        ]
    )

    result = loop.run_review("owner/repo", 1, client)

    assert result.summary == "ok"
