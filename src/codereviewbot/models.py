"""Pydantic models and parsing for review results."""

import json
from typing import Literal

from pydantic import BaseModel, ValidationError


class ReviewParseError(ValueError):
    """Raised when model output is not a valid review result."""

    def __init__(self, reason: str, details: tuple[str, ...] = ()) -> None:
        self.reason = reason
        self.details = details
        detail_text = f": {', '.join(details)}" if details else ""
        if reason == "invalid_json":
            message = "Review output is not valid JSON (invalid_json)."
        else:
            message = f"Review JSON does not match the expected schema (bad_schema{detail_text})."
        super().__init__(message)


class ReviewComment(BaseModel):
    """One finding tied to a file and line."""

    path: str
    line: int
    severity: Literal["critical", "major", "minor", "nit"]
    message: str


class ReviewResult(BaseModel):
    """The summary and findings from a pull request review."""

    summary: str
    comments: list[ReviewComment]


def parse_review_json(text: str) -> ReviewResult:
    """Parse and normalize model review JSON without exposing invalid values."""
    source = text.strip()
    if source.startswith("```"):
        lines = source.splitlines()
        if len(lines) < 2 or lines[-1].strip() != "```":
            raise ReviewParseError("invalid_json")
        source = "\n".join(lines[1:-1]).strip()

    try:
        data = json.loads(source)
    except json.JSONDecodeError:
        raise ReviewParseError("invalid_json") from None

    if isinstance(data, list):
        data = {"summary": "", "comments": data}
    elif isinstance(data, dict):
        data = dict(data)
        if "comments" not in data:
            for alias in ("findings", "issues"):
                if alias in data:
                    data["comments"] = data[alias]
                    break
        data.setdefault("summary", "")
        data["comments"] = _normalize_severity_values(data.get("comments"))

    try:
        return ReviewResult.model_validate(data)
    except ValidationError:
        raise ReviewParseError("Review JSON does not match the expected schema.") from None
