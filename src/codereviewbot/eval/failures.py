"""Create a hand-fillable report of missed issues and false positive comments."""

import json
from pathlib import Path
from typing import Any


def _load_case(path: Path) -> dict[str, Any]:
    """Read one saved case result with a short, useful error on invalid files."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read case result file: {path.name}.") from error
    if not isinstance(data, dict):
        raise ValueError(f"Case result must contain a JSON object: {path.name}.")
    return data


def _missed_issues(data: dict[str, Any]) -> list[str]:
    """Return saved ground-truth issues not paired with a positive judge result."""
    issues = data.get("issues")
    if not isinstance(issues, list):
        score = data.get("score")
        missing = score.get("false_negatives", "unknown") if isinstance(score, dict) else "unknown"
        return [f"Details unavailable; ground-truth issues were not saved (false negatives: {missing})."]
    decisions = data.get("judge_decisions", [])
    matched = {
        decision.get("issue_index")
        for decision in decisions
        if isinstance(decision, dict) and decision.get("match") is True
    } if isinstance(decisions, list) else set()
    missed: list[str] = []
    for index, issue in enumerate(issues):
        if index in matched or not isinstance(issue, dict):
            continue
        path = issue.get("path", "unknown path")
        line = issue.get("line", "unknown line")
        description = issue.get("description", "unknown description")
        missed.append(f"{path}:{line} — {description}")
    return missed


def _false_positive_comments(data: dict[str, Any]) -> list[str]:
    """Return review comments without a positive one-to-one judge match."""
    review = data.get("review")
    comments = review.get("comments", []) if isinstance(review, dict) else []
    decisions = data.get("judge_decisions", [])
    matched = {
        decision.get("comment_index")
        for decision in decisions
        if isinstance(decision, dict) and decision.get("match") is True
    } if isinstance(decisions, list) else set()
    false_positives: list[str] = []
    if not isinstance(comments, list):
        return false_positives
    for index, comment in enumerate(comments):
        if index in matched or not isinstance(comment, dict):
            continue
        path = comment.get("path", "unknown path")
        line = comment.get("line", "unknown line")
        message = comment.get("message", "unknown message")
        false_positives.append(f"{path}:{line} — {message}")
    return false_positives


def failure_template(run_dir: Path) -> Path:
    """Write failures.md with saved misses and comments, leaving causes blank."""
    directory = Path(run_dir)
    if not directory.is_dir():
        raise ValueError(f"Run directory does not exist: {directory}.")
    case_files = sorted(directory.glob("case-*.json"))
    sections = ["# Failure review", ""]
    if not case_files:
        sections.extend(["No per-case result files were found.", ""])
    for path in case_files:
        case = _load_case(path)
        case_id = case.get("case_id") or path.stem
        sections.extend([f"## {case_id}", "", "### Missed issues (false negatives)"])
        misses = _missed_issues(case)
        sections.extend([f"- {item}" for item in misses] if misses else ["- None recorded."])
        sections.extend(["", "### False-positive comments"])
        false_positives = _false_positive_comments(case)
        sections.extend(
            [f"- {item}" for item in false_positives]
            if false_positives
            else ["- None recorded."]
        )
        sections.extend(["", "Why it failed (fill in by hand):", "", ""])

    output_path = directory / "failures.md"
    try:
        output_path.write_text("\n".join(sections), encoding="utf-8")
    except OSError as error:
        raise ValueError(f"Could not write failure report in {directory}.") from error
    return output_path
