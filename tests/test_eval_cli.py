"""CLI integration tests with local datasets and fake model tools."""

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from codereviewbot.agent.fake_client import FakeLLMClient
from codereviewbot.config import Settings
from codereviewbot.eval import cli as eval_cli
from codereviewbot.eval import runner
from codereviewbot.eval.dataset import EvalCase
from codereviewbot.eval.judge import FakeJudge
from codereviewbot.eval.noise import FakeUsefulnessJudge
from codereviewbot.models import ReviewComment, ReviewResult


@pytest.fixture
def tmp_path() -> Iterator[Path]:
    """Use repository-local temporary paths for restricted Windows temp ACLs."""
    with TemporaryDirectory(dir=Path.cwd()) as temp_dir:
        yield Path(temp_dir)


def test_run_all_cli_writes_scores_and_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Run the CLI end to end with fake clients, judges, and review output."""
    settings = Settings(llm_model="reviewer-model", llm_judge_model="judge-model")
    monkeypatch.setattr(eval_cli, "get_settings", lambda: settings)
    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    models: list[str | None] = []

    def fake_client(model: str | None = None) -> FakeLLMClient:
        models.append(model)
        return FakeLLMClient([])

    monkeypatch.setattr(eval_cli, "HttpLLMClient", fake_client)
    monkeypatch.setattr(eval_cli, "LLMJudge", lambda client: FakeJudge(True))
    monkeypatch.setattr(
        eval_cli,
        "LLMUsefulnessJudge",
        lambda client: FakeUsefulnessJudge(False),
    )

    def fake_review(*args: object, **kwargs: object) -> ReviewResult:
        return ReviewResult(
            summary="Found one issue.",
            comments=[
                ReviewComment(
                    path="src/a.py", line=4, severity="major", message="expected issue"
                )
            ],
        )

    monkeypatch.setattr(runner, "run_review", fake_review)
    monkeypatch.setattr(runner, "run_review_graph", fake_review)
    monkeypatch.setattr(runner, "require_langgraph", lambda: None)
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        EvalCase(
            case_id="cli-example",
            repo="owner/project",
            pr_number=7,
            language="python",
            issues=[
                {"path": "src/a.py", "line": 4, "description": "expected issue"}
            ],
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "codereviewbot.eval.cli",
            "--cases",
            str(cases_path),
            "--out",
            str(out_dir),
            "--run-all",
            "--engine",
            "graph",
        ],
    )

    eval_cli.main()

    assert models == ["reviewer-model", "judge-model"]
    assert (out_dir / "scores.json").exists()
    assert (out_dir / "report.md").exists()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["reviewer_model"] == "reviewer-model"
    assert summary["judge_model"] == "judge-model"
    assert summary["engine"] == "graph"
    assert "| Engine | graph |" in (out_dir / "report.md").read_text(encoding="utf-8")
    assert "judge-model" not in cases_path.read_text(encoding="utf-8")


def test_empty_dataset_exits_with_clear_message(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The eval CLI exits non-zero before creating output for an empty dataset."""
    cases_path = tmp_path / "empty.jsonl"
    cases_path.write_text("", encoding="utf-8")
    out_dir = tmp_path / "empty-results"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "codereviewbot.eval.cli",
            "--cases",
            str(cases_path),
            "--out",
            str(out_dir),
            "--run-all",
        ],
    )

    with pytest.raises(SystemExit) as error:
        eval_cli.main()

    assert error.value.code != 0
    assert "No evaluation cases were loaded" in capsys.readouterr().err
    assert not out_dir.exists()


def test_update_readme_cli_uses_supplied_run_directories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forward CLI run paths to the README updater without starting an eval."""
    calls: list[tuple[Path, list[Path]]] = []
    monkeypatch.setattr(
        eval_cli,
        "update_readme_results",
        lambda readme, run_dirs: calls.append((readme, run_dirs)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["codereviewbot.eval.cli", "--update-readme", "results/run-a", "results/run-b"],
    )

    eval_cli.main()

    assert calls == [(Path("README.md"), [Path("results/run-a"), Path("results/run-b")])]
