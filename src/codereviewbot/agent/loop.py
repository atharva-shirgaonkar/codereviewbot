"""Bounded tool-calling loop for reviewing one pull request."""

import json
import logging
import re
from typing import Any

import httpx

from ..config import get_settings
from ..models import ReviewParseError, ReviewResult, parse_review_json_ex
from ..tracing import trace_generation, trace_review
from ..usage import UsageTracker
from . import tools
from .prompts import SYSTEM_PROMPT
from .schemas import TOOL_SCHEMAS
from .types import LLMClient, ToolCall


logger = logging.getLogger(__name__)


class StepLimitError(RuntimeError):
    """Raised when a review needs more model turns than allowed."""


class PrefetchError(RuntimeError):
    """Raised when the pull request diff cannot be loaded before review."""


def _safe_prefetch_reason(error: Exception) -> str:
    """Summarize common GitHub fetch failures without exposing request details."""
    if isinstance(error, tools.GitHubApiError):
        status = re.search(r"HTTP (\d+)", str(error))
        return f"GitHub API returned HTTP {status.group(1)}." if status else "GitHub API request failed."
    if isinstance(error, httpx.TimeoutException):
        return "GitHub request timed out."
    if isinstance(error, ValueError):
        return "Invalid repository or pull request details."
    return f"{type(error).__name__} while requesting the diff."


def _initial_messages(
    repo: str,
    pr_number: int,
    diff: str,
) -> list[dict[str, Any]]:
    """Create the initial history with a clearly delimited prefetched diff."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Review pull request #{pr_number} in {repo}. Use the diff below.\n\n"
                "--- BEGIN PULL REQUEST DIFF ---\n"
                f"{diff}\n"
                "--- END PULL REQUEST DIFF ---"
            ),
        },
    ]


def initial_messages(repo: str, pr_number: int, diff: str) -> list[dict[str, Any]]:
    """Build the initial prompt shared by the loop and graph engines."""
    return _initial_messages(repo, pr_number, diff)


def prefetch_diff(repo: str, pr_number: int) -> tuple[str, dict[tuple[str, str], str]]:
    """Fetch and cache a PR diff, raising the same safe error as run_review."""
    diff_call = ToolCall(
        id="prefetch-diff",
        name="get_diff",
        arguments={"repo": repo, "pr_number": pr_number},
    )
    try:
        diff = tools.truncate_diff(tools.get_diff(repo, pr_number))
    except Exception as error:
        reason = _safe_prefetch_reason(error)
        raise PrefetchError(f"Could not fetch the pull request diff: {reason}") from None
    cache = {_cache_key(diff_call): json.dumps(diff, ensure_ascii=False)}
    return diff, cache


def _run_tool(call: ToolCall, repo: str, dry_run: bool) -> Any:
    """Validate a requested tool and run it with the loop's safety settings."""
    arguments = dict(call.arguments)
    if arguments.get("repo") != repo:
        return {"error": "Tool repository must match the pull request repository."}

    if call.name == "get_diff":
        return tools.truncate_diff(tools.get_diff(**arguments))
    if call.name == "read_file":
        return tools.read_file(**arguments)
    if call.name == "post_comment":
        arguments["dry_run"] = dry_run
        return tools.post_comment(**arguments)
    return {"error": f"Unknown tool: {call.name}"}


def _cache_key(call: ToolCall) -> tuple[str, str]:
    """Return a stable cache key for a tool and its argument object."""
    arguments = json.dumps(call.arguments, sort_keys=True, separators=(",", ":"), default=str)
    return call.name, arguments


def tool_cache_key(call: ToolCall) -> tuple[str, str]:
    """Return the stable cache key shared by both review engines."""
    return _cache_key(call)


def _tool_output(
    call: ToolCall,
    repo: str,
    dry_run: bool,
    cache: dict[tuple[str, str], str],
) -> str:
    """Run one call and encode either its value or a short error for the model."""
    key = _cache_key(call)
    if key in cache:
        return json.dumps(
            {"result": json.loads(cache[key]), "note": "Already provided above."},
            ensure_ascii=False,
        )
    try:
        result = _run_tool(call, repo, dry_run)
    except Exception as error:
        message = " ".join(str(error).split())[:300]
        result = {"error": message or "Tool failed."}
    output = json.dumps(result, ensure_ascii=False, default=str)
    cache[key] = output
    return output


def _append_tool_turn(
    messages: list[dict[str, Any]],
    calls: list[ToolCall],
    repo: str,
    dry_run: bool,
    cache: dict[tuple[str, str], str],
) -> None:
    """Append function-call and corresponding output items to full history."""
    for call in calls:
        messages.append(
            {
                "type": "function_call",
                "call_id": call.id,
                "name": call.name,
                "arguments": json.dumps(call.arguments),
            }
        )
    for call in calls:
        messages.append(
            {
                "type": "function_call_output",
                "call_id": call.id,
                "output": _tool_output(call, repo, dry_run, cache),
            }
        )


def append_tool_turn(
    messages: list[dict[str, Any]],
    calls: list[ToolCall],
    repo: str,
    dry_run: bool,
    cache: dict[tuple[str, str], str],
) -> None:
    """Append tool calls and cached, repo-checked outputs to shared history."""
    _append_tool_turn(messages, calls, repo, dry_run, cache)


def _run_review_impl(
    repo: str,
    pr_number: int,
    client: LLMClient,
    max_steps: int = 8,
    tracker: UsageTracker | None = None,
    dry_run: bool = True,
    parse_metadata: dict[str, bool] | None = None,
    trace_metadata: dict[str, Any] | None = None,
) -> ReviewResult:
    """Run a bounded review and return the validated findings."""
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1.")

    if parse_metadata is not None:
        parse_metadata["summary_was_missing"] = False
    diff_for_prompt, tool_cache = prefetch_diff(repo, pr_number)
    messages = initial_messages(repo, pr_number, diff_for_prompt)
    usage_tracker = tracker or UsageTracker()
    parse_failures = 0

    for step in range(1, max_steps + 1):
        if trace_metadata is not None:
            trace_metadata["step_number"] = step
        logger.info("Review step %d", step)
        usage_counts: dict[str, Any] = {}
        model_name = trace_metadata.get("model_name") if trace_metadata else None
        with trace_generation(model_name, usage_counts):
            response = client.chat(messages, TOOL_SCHEMAS)
            usage_counts["prompt_tokens"] = response.usage.prompt_tokens
            usage_counts["completion_tokens"] = response.usage.completion_tokens
        usage_tracker.record(response.usage)

        if response.tool_calls:
            for call in response.tool_calls:
                logger.info("Review step %d requested tool %s", step, call.name)
                if trace_metadata is not None:
                    trace_metadata.setdefault("tool_names", []).append(call.name)
            _append_tool_turn(messages, response.tool_calls, repo, dry_run, tool_cache)
            continue

        try:
            review, summary_was_missing = parse_review_json_ex(response.content or "")
            if parse_metadata is not None:
                parse_metadata["summary_was_missing"] = summary_was_missing
            return review
        except ReviewParseError as error:
            parse_failures += 1
            logger.debug("Invalid model reply (first 500 characters): %s", (response.content or "")[:500])
            if parse_failures >= 2:
                raise
            messages.extend(
                [
                    {"role": "assistant", "content": response.content or ""},
                    {
                        "role": "user",
                        "content": "Your response failed review parsing: "
                        f"{error.reason}. Return a corrected JSON object matching "
                        "ReviewResult only.",
                    },
                ]
            )

    raise StepLimitError(f"Review reached the limit of {max_steps} model steps.")


def run_review(
    repo: str,
    pr_number: int,
    client: LLMClient,
    max_steps: int = 8,
    tracker: UsageTracker | None = None,
    dry_run: bool = True,
    parse_metadata: dict[str, bool] | None = None,
) -> ReviewResult:
    """Trace a review safely, then run the existing review loop."""
    model_name = getattr(client, "_model", None)
    if not isinstance(model_name, str):
        try:
            model_name = get_settings().llm_model
        except Exception:
            model_name = None
    metadata: dict[str, Any] = {"repo": repo, "pr_number": pr_number}
    if model_name:
        metadata["model_name"] = model_name
    with trace_review("pull-request-review", metadata):
        return _run_review_impl(
            repo,
            pr_number,
            client,
            max_steps=max_steps,
            tracker=tracker,
            dry_run=dry_run,
            parse_metadata=parse_metadata,
            trace_metadata=metadata,
        )
