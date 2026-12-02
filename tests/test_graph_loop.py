"""Graph engine coverage using only scripted clients and fake tools."""

import json
import builtins
from contextlib import nullcontext

import pytest

pytest.importorskip("langgraph")

from codereviewbot.agent import graph_loop, loop
from codereviewbot.agent.fake_client import FakeLLMClient
from codereviewbot.agent.loop import PrefetchError, StepLimitError, run_review
from codereviewbot.agent.types import ModelResponse, ToolCall, Usage
from codereviewbot.config import Settings
from codereviewbot.models import ReviewResult
from codereviewbot.usage import UsageTracker


def response(content: str | None = None, calls: list[ToolCall] | None = None) -> ModelResponse:
    """Create a response with predictable token counts."""
    return ModelResponse(
        content=content,
        tool_calls=calls or [],
        usage=Usage(prompt_tokens=3, completion_tokens=2),
    )


def final(summary: str = "Reviewed.") -> str:
    """Return a minimal valid review object."""
    return json.dumps({"summary": summary, "comments": []})


@pytest.fixture(autouse=True)
def offline_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tools and tracing local for every graph test."""
    monkeypatch.setattr(loop.tools, "get_diff", lambda repo, pr_number: "fake diff")
    monkeypatch.setattr(graph_loop, "get_settings", lambda: Settings(llm_model="fake"))
    monkeypatch.setattr(graph_loop, "trace_review", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(graph_loop, "trace_generation", lambda *args, **kwargs: nullcontext())


def test_graph_tool_call_then_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loop.tools, "read_file", lambda repo, path, ref: "file text")
    client = FakeLLMClient(
        [
            response(calls=[ToolCall(
                id="file-1",
                name="read_file",
                arguments={"repo": "owner/repo", "path": "src/a.py", "ref": "main"},
            )]),
            response(final("Read file then reviewed.")),
        ]
    )

    result = graph_loop.run_review_graph("owner/repo", 3, client)

    assert result.summary == "Read file then reviewed."
    assert client.messages_received[1][-1] == {
        "type": "function_call_output",
        "call_id": "file-1",
        "output": '"file text"',
    }


def test_graph_plain_answer() -> None:
    result = graph_loop.run_review_graph(
        "owner/repo", 3, FakeLLMClient([response(final("Plain."))])
    )
    assert result == ReviewResult(summary="Plain.", comments=[])


def test_graph_rejects_wrong_repo() -> None:
    client = FakeLLMClient(
        [
            response(calls=[ToolCall(
                id="diff-1", name="get_diff", arguments={"repo": "other/repo", "pr_number": 3}
            )]),
            response(final()),
        ]
    )

    graph_loop.run_review_graph("owner/repo", 3, client)

    assert json.loads(client.messages_received[1][-1]["output"]) == {
        "error": "Tool repository must match the pull request repository."
    }


def test_graph_passes_tool_error_to_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_read(repo: str, path: str, ref: str) -> str:
        raise RuntimeError("file unavailable")

    monkeypatch.setattr(loop.tools, "read_file", fail_read)
    client = FakeLLMClient(
        [
            response(calls=[ToolCall(
                id="file-1",
                name="read_file",
                arguments={"repo": "owner/repo", "path": "a.py", "ref": "main"},
            )]),
            response(final()),
        ]
    )

    graph_loop.run_review_graph("owner/repo", 3, client)

    assert json.loads(client.messages_received[1][-1]["output"]) == {
        "error": "file unavailable"
    }


def test_graph_bad_json_then_fixed() -> None:
    client = FakeLLMClient([response("not json"), response(final("Fixed."))])

    result = graph_loop.run_review_graph("owner/repo", 3, client)

    assert result.summary == "Fixed."
    assert "invalid_json" in client.messages_received[1][-1]["content"]


def test_graph_bad_json_twice_raises() -> None:
    with pytest.raises(ValueError, match="not valid JSON"):
        graph_loop.run_review_graph(
            "owner/repo", 3, FakeLLMClient([response("bad one"), response("bad two")])
        )


def test_graph_step_cap_raises() -> None:
    call = ToolCall(id="unknown-1", name="missing", arguments={"repo": "owner/repo"})
    with pytest.raises(StepLimitError, match="limit of 1"):
        graph_loop.run_review_graph(
            "owner/repo", 3, FakeLLMClient([response(calls=[call])]), max_steps=1
        )


def test_graph_prefetch_failure_stops_before_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_diff(repo: str, pr_number: int) -> str:
        raise RuntimeError("private token")

    monkeypatch.setattr(loop.tools, "get_diff", fail_diff)
    client = FakeLLMClient([])
    with pytest.raises(PrefetchError, match="Could not fetch the pull request diff") as error:
        graph_loop.run_review_graph("owner/repo", 3, client)
    assert "private token" not in str(error.value)
    assert client.messages_received == []


def test_graph_records_usage() -> None:
    tracker = UsageTracker()
    graph_loop.run_review_graph(
        "owner/repo", 3, FakeLLMClient([response(final())]), tracker=tracker
    )
    assert tracker.summary()["prompt_tokens"] == 3
    assert tracker.summary()["completion_tokens"] == 2


def test_missing_graph_dependency_has_install_message(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = builtins.__import__

    def import_without_langgraph(name: str, *args: object, **kwargs: object) -> object:
        if name == "langgraph.graph":
            raise ImportError("LangGraph is absent.")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_langgraph)
    with pytest.raises(RuntimeError, match="LangGraph is not installed"):
        graph_loop.run_review_graph("owner/repo", 3, FakeLLMClient([]))


def test_graph_and_loop_return_equal_results() -> None:
    script = [
        response(calls=[ToolCall(
            id="file-1",
            name="read_file",
            arguments={"repo": "owner/repo", "path": "a.py", "ref": "main"},
        )]),
        response(final("Same result.")),
    ]
    loop_result = run_review("owner/repo", 3, FakeLLMClient(script))
    graph_result = graph_loop.run_review_graph("owner/repo", 3, FakeLLMClient(script))

    assert graph_result == loop_result
