"""Tests for parsing validated review results."""

import json

import pytest

from codereviewbot.models import ReviewParseError, parse_review_json, parse_review_json_ex


VALID_REVIEW = (
    '{"summary":"Looks good.","comments":['
    '{"path":"src/app.py","line":8,"severity":"minor","message":"Check this."}'
    ']}'
)


def test_parse_valid_review_json() -> None:
    """Valid JSON becomes typed review models."""
    result = parse_review_json(VALID_REVIEW)

    assert result.summary == "Looks good."
    assert result.comments[0].severity == "minor"


def test_parse_fenced_review_json() -> None:
    """JSON in a Markdown code fence is accepted."""
    result = parse_review_json(f"```json\n{VALID_REVIEW}\n```")

    assert result.summary == "Looks good."


def test_parse_invalid_json_raises_short_error() -> None:
    """Bad JSON fails without copying model output into the error."""
    with pytest.raises(ReviewParseError, match="not valid JSON") as error:
        parse_review_json('{"private":"do not repeat this text"')

    assert "do not repeat this text" not in str(error.value)


def test_parse_wrong_severity_raises_schema_error() -> None:
    """Severity values outside the allowed set are rejected."""
    invalid_review = VALID_REVIEW.replace('"minor"', '"urgent"')

    with pytest.raises(ReviewParseError, match="does not match the expected schema") as error:
        parse_review_json(invalid_review)

    assert "urgent" not in str(error.value)


def test_parse_missing_fields_raises_schema_error() -> None:
    """Required review fields cannot be omitted."""
    with pytest.raises(ReviewParseError, match="does not match the expected schema"):
        parse_review_json('{"summary":"Missing comments."}')


@pytest.mark.parametrize(
    ("field", "severity", "expected"),
    [
        ("findings", "HIGH", "major"),
        ("issues", "Medium", "minor"),
        ("comments", "LOW", "nit"),
        ("comments", "Warning", "minor"),
        ("comments", "Error", "major"),
        ("comments", "CRITICAL", "critical"),
    ],
)
def test_parse_aliases_and_severity_synonyms(
    field: str,
    severity: str,
    expected: str,
) -> None:
    """Normalize comment-list aliases and supported severity forms."""
    value = {
        field: [
            {
                "path": "src/app.py",
                "line": 8,
                "severity": severity,
                "message": "Check this.",
            }
        ]
    }

    result = parse_review_json(json.dumps(value))

    assert result.summary == ""
    assert result.comments[0].severity == expected


def test_parse_bare_comment_list_and_missing_summary() -> None:
    """Treat a top-level list as comments and fill its missing summary."""
    comment_list = (
        '[{"path":"src/app.py","line":8,"severity":"minor",'
        '"message":"Check this."}]'
    )

    result = parse_review_json(comment_list)

    assert result.summary == ""
    assert len(result.comments) == 1


def test_parse_extended_reports_missing_summary() -> None:
    """The extended parser reports the omitted summary without changing the model."""
    review, summary_was_missing = parse_review_json_ex('{"comments": []}')

    assert review.summary == ""
    assert summary_was_missing is True


def test_parse_extended_reports_present_summary() -> None:
    """An explicitly supplied summary is reported as present."""
    review, summary_was_missing = parse_review_json_ex(
        '{"summary":"Checked.","comments":[]}'
    )

    assert review.summary == "Checked."
    assert summary_was_missing is False


def test_parse_unknown_severity_has_safe_machine_reason_and_details() -> None:
    """Unknown severities remain invalid and errors contain no input values."""
    invalid_review = VALID_REVIEW.replace('"minor"', '"urgent"')

    with pytest.raises(ReviewParseError) as error:
        parse_review_json(invalid_review)

    assert error.value.reason == "bad_schema"
    assert any("comments.0.severity" in item and "literal_error" in item for item in error.value.details)
    assert "urgent" not in str(error.value)
