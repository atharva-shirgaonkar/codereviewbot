"""Tests for README tables generated from saved evaluation runs."""

import json
from pathlib import Path

import pytest

from codereviewbot.eval.readme_table import update_readme_results


def _write_run(run_dir: Path, summary: dict[str, object], scores: dict[str, object]) -> None:
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / "scores.json").write_text(json.dumps(scores), encoding="utf-8")


def test_table_rewrites_only_text_between_markers(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "Before block\n<!-- RESULTS:START -->\nOld results\n<!-- RESULTS:END -->\nAfter block\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    _write_run(
        run_dir,
        {
            "engine": "graph",
            "reviewer_model": "local-model",
            "cases_run": 3,
            "cases_errored": 0,
            "run_timestamp": "2026-12-03T10:00:00+00:00",
            "command": ["python", "-m", "codereviewbot.eval.cli"],
            "aggregate": {
                "micro_precision": 0.5,
                "micro_recall": 0.25,
                "micro_f1": 0.333,
                "mean_cost_usd": 0.0,
                "mean_latency_seconds": 1.25,
            },
            "noise": {"noise_rate": 0.75},
        },
        {"aggregate": {}, "noise": {}},
    )

    update_readme_results(readme, [run_dir])

    result = readme.read_text(encoding="utf-8")
    assert result.startswith("Before block\n<!-- RESULTS:START -->")
    assert result.endswith("<!-- RESULTS:END -->\nAfter block\n")
    assert "| graph | local-model | 3 | 0 | 0.5 | 0.25 | 0.333 | 0.75 | 0.0 | 1.25 | 2026-12-03 |" in result
    assert "Old results" not in result


def test_missing_results_marker_raises_clear_error(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("No report markers here.", encoding="utf-8")

    with pytest.raises(ValueError, match="RESULTS:START.*RESULTS:END"):
        update_readme_results(readme, [])


def test_missing_values_are_shown_as_unknown(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("<!-- RESULTS:START --><!-- RESULTS:END -->", encoding="utf-8")
    run_dir = tmp_path / "incomplete"
    _write_run(run_dir, {}, {})

    update_readme_results(readme, [run_dir])

    content = readme.read_text(encoding="utf-8")
    assert "| unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown |" in content
