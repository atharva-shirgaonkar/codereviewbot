"""Optional LangGraph implementation of the pull request review loop."""

import logging
from typing import Any, TypedDict

from ..config import get_settings
from ..models import ReviewParseError, ReviewResult, parse_review_json_ex
from ..tracing import trace_generation, trace_review
from ..usage import UsageTracker
from .loop import (
    StepLimitError,
    append_tool_turn,
    initial_messages,
    prefetch_diff,
)
from .schemas import TOOL_SCHEMAS
from .types import LLMClient, ModelResponse


logger = logging.getLogger(__name__)


class ReviewState(TypedDict):
    """Data passed between the review graph's nodes."""

    repo: str
    pr_number: int
    client: LLMClient
    max_steps: int
    dry_run: bool
    tracker: UsageTracker
    messages: list[dict[str, Any]]
    tool_cache: dict[tuple[str, str], str]
    response: ModelResponse | None
    review: ReviewResult | None
    steps: int
    parse_failures: int


def _langgraph_api() -> tuple[Any, Any, Any]:
    """Load LangGraph only when this optional engine is requested."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as error:
        raise RuntimeError(
            "LangGraph is not installed. Install it with `pip install -e \".[graph]\"`."
        ) from error
    return StateGraph, START, END


def require_langgraph() -> None:
    """Raise the optional-dependency message early for eval runs."""
    _langgraph_api()


def _model_name(client: LLMClient) -> str | None:
    """Get the configured model name without making the client depend on it."""
    name = getattr(client, "_model", None)
    if isinstance(name, str):
        return name
    try:
        return get_settings().llm_model
    except Exception:
        return None


def run_review_graph(
    repo: str,
    pr_number: int,
    client: LLMClient,
    max_steps: int = 8,
    tracker: UsageTracker | None = None,
    dry_run: bool = True,
) -> ReviewResult:
    """Review one pull request with the optional LangGraph StateGraph engine."""
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1.")
    StateGraph, START, END = _langgraph_api()
    model_name = _model_name(client)
    metadata: dict[str, Any] = {"repo": repo, "pr_number": pr_number}
    if model_name:
        metadata["model_name"] = model_name
    state_tracker = tracker or UsageTracker()

    def prefetch(state: ReviewState) -> dict[str, Any]:
        diff, cache = prefetch_diff(state["repo"], state["pr_number"])
        return {
            "messages": initial_messages(state["repo"], state["pr_number"], diff),
            "tool_cache": cache,
        }

    def call_model(state: ReviewState) -> dict[str, Any]:
        if state["steps"] >= state["max_steps"]:
            raise StepLimitError(
                f"Review reached the limit of {state['max_steps']} model steps."
            )
        step = state["steps"] + 1
        metadata["step_number"] = step
        logger.info("Review step %d", step)
        usage: dict[str, Any] = {}
        with trace_generation(model_name, usage):
            response = state["client"].chat(state["messages"], TOOL_SCHEMAS)
            usage["prompt_tokens"] = response.usage.prompt_tokens
            usage["completion_tokens"] = response.usage.completion_tokens
        state["tracker"].record(response.usage)
        for call in response.tool_calls:
            logger.info("Review step %d requested tool %s", step, call.name)
            metadata.setdefault("tool_names", []).append(call.name)
        return {"response": response, "steps": step}

    def run_tools(state: ReviewState) -> dict[str, Any]:
        response = state["response"]
        if response is None:
            raise RuntimeError("Review graph has no model response for tools.")
        messages = list(state["messages"])
        append_tool_turn(
            messages,
            response.tool_calls,
            state["repo"],
            state["dry_run"],
            state["tool_cache"],
        )
        return {"messages": messages}

    def parse_final(state: ReviewState) -> dict[str, Any]:
        response = state["response"]
        if response is None:
            raise RuntimeError("Review graph has no model response to parse.")
        try:
            review, _summary_was_missing = parse_review_json_ex(response.content or "")
            return {"review": review}
        except ReviewParseError as error:
            failures = state["parse_failures"] + 1
            logger.debug(
                "Invalid model reply (first 500 characters): %s",
                (response.content or "")[:500],
            )
            if failures >= 2:
                raise
            messages = list(state["messages"])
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
            return {"messages": messages, "parse_failures": failures}

    def after_model(state: ReviewState) -> str:
        response = state["response"]
        return "run_tools" if response is not None and response.tool_calls else "parse_final"

    def after_parse(state: ReviewState) -> str:
        return END if state["review"] is not None else "call_model"

    graph = (
        StateGraph(ReviewState)
        .add_node("prefetch", prefetch)
        .add_node("call_model", call_model)
        .add_node("run_tools", run_tools)
        .add_node("parse_final", parse_final)
        .add_edge(START, "prefetch")
        .add_edge("prefetch", "call_model")
        .add_conditional_edges("call_model", after_model)
        .add_edge("run_tools", "call_model")
        .add_conditional_edges("parse_final", after_parse)
        .compile()
    )
    initial_state: ReviewState = {
        "repo": repo,
        "pr_number": pr_number,
        "client": client,
        "max_steps": max_steps,
        "dry_run": dry_run,
        "tracker": state_tracker,
        "messages": [],
        "tool_cache": {},
        "response": None,
        "review": None,
        "steps": 0,
        "parse_failures": 0,
    }
    with trace_review("pull-request-review-graph", metadata):
        result = graph.invoke(initial_state, {"recursion_limit": max_steps * 3 + 10})
    review = result["review"]
    if review is None:
        raise RuntimeError("Review graph ended without a validated review result.")
    return review
