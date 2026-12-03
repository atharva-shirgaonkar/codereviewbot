"""Tests for hand-fillable failure reports from saved case results."""

import json
from pathlib import Path

from codereviewbot.eval.failures import failure_template


def test_failure_report_lists_misses_and_false_positive_comments(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    case = {
        "case_id": "case-a",
        "issues": [
            {"path": "src/a.py", "line": 4, "description": "Expected issue found."},
            {"path": "src/b.py", "line": 8, "description": "Missed unsafe branch."},
        ],
        "review": {
            "comments": [
                {"path": "src/a.py", "line": 4, "message": "Expected issue found."},
                {"path": "src/c.py", "line": 9, "message": "Unsupported claim."},
            ]
        },
        "judge_decisions": [
            {"comment_index": 0, "issue_index": 0, "match": True},
            {"comment_index": 1, "issue_index": 0, "match": False},
        ],
        "score": {"false_negatives": 1},
    }
    (run_dir / "case-0001-case-a.json").write_text(json.dumps(case), encoding="utf-8")

    output_path = failure_template(run_dir)

    report = output_path.read_text(encoding="utf-8")
    assert "src/b.py:8 — Missed unsafe branch." in report
    assert "src/c.py:9 — Unsupported claim." in report
    assert "Why it failed (fill in by hand):\n\n" in report
