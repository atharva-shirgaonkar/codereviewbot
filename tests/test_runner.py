"""Tests for case execution, result files, and the pluggable judge."""

import json
from pathlib import Path
from collections.abc import Iterator
from typing import Any
from tempfile import TemporaryDirectory

import pytest

from codereviewbot.agent.fake_client import FakeLLMClient
from codereviewbot.agent.loop import PrefetchError
from codereviewbot.agent.types import ModelResponse, Usage
from codereviewbot.config import Settings
from codereviewbot.eval import runner
from codereviewbot.eval.dataset import EvalCase, GroundTruthIssue
from codereviewbot.eval.judge import FakeJudge, LLMJudge
from codereviewbot.eval.noise import FakeUsefulnessJudge
from codereviewbot.models import ReviewComment, ReviewResult


@pytest.fixture
def tmp_path() -> Iterator[Path]:
    """Use project-local temporary output when Windows temp ACLs are restricted."""
    with TemporaryDirectory(dir=Path.cwd()) as temp_dir:
        yield Path(temp_dir)


def _case(case_id: str, repo: str = "owner/project") -> EvalCase:
    """Build a case with one known finding."""
    return EvalCase(
        case_id=case_id,
        repo=repo,
        pr_number=1,
        language="python",
        issues=[GroundTruthIssue(path="src/a.py", line=4, description="expected issue")],
    )


def test_runner_records_case_error_and_writes_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Keep going after one failed case and save safe result files."""
    settings = Settings(llm_model="fake-model", llm_api_key="test-secret")
    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    monkeypatch.setattr(runner.sys, "argv", ["python", "-m", "codereviewbot.eval.cli"])

    def fake_review(
        repo: str,
        pr_number: int,
        client: FakeLLMClient,
        **kwargs: Any,
    ) -> ReviewResult:
        if repo == "owner/failure":
            raise PrefetchError("Could not fetch diff: failure included test-secret")
        return ReviewResult(
            summary="one match test-secret",
            comments=[
                ReviewComment(
                    path="src/a.py", line=4, severity="minor", message="test-secret expected issue"
                )
            ],
        )

    monkeypatch.setattr(runner, "run_review", fake_review)
    client = FakeLLMClient([])

    output_dir = tmp_path
    summary = runner.run_eval(
        [_case("success"), _case("failure", "owner/failure")],
        client,
        FakeJudge(),
        output_dir,
        usefulness_judge=FakeUsefulnessJudge(False),
    )

    assert summary["model"] == "fake-model"
    assert summary["engine"] == "loop"
    assert summary["case_count"] == 2
    assert summary["error_count"] == 1
    assert summary["cases_run"] == 2
    assert summary["cases_errored"] == 1
    assert summary["cases_with_zero_comments"] == 0
    assert summary["cases_with_missing_summary"] == 0
    assert summary["command"] == ["python", "-m", "codereviewbot.eval.cli"]
    assert summary["noise"]["matched"] == 1
    assert (output_dir / "summary.json").exists()
    case_files = sorted(output_dir.glob("case-*.json"))
    assert len(case_files) == 2
    failed = json.loads(case_files[1].read_text(encoding="utf-8"))
    assert failed["error"].startswith("PrefetchError:")
    successful = json.loads(case_files[0].read_text(encoding="utf-8"))
    assert successful["judge_decisions"][0]["case_id"] == "success"
    assert successful["judge_decisions"][0]["comment_index"] == 0
    assert successful["judge_decisions"][0]["match"] is True
    assert "test-secret" not in json.dumps(summary) + "".join(
        path.read_text(encoding="utf-8") for path in case_files
    )
    assert json.loads((output_dir / "summary.json").read_text(encoding="utf-8")) == summary


def test_runner_run_all_writes_scores_and_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Save judge scores, noise totals, report, and both configured model names."""
    settings = Settings(llm_model="reviewer-model", llm_judge_model="judge-model")
    monkeypatch.setattr(runner, "get_settings", lambda: settings)

    def fake_review(*args: Any, **kwargs: Any) -> ReviewResult:
        return ReviewResult(
            summary="Found one issue.",
            comments=[
                ReviewComment(
                    path="src/a.py", line=4, severity="major", message="expected issue"
                )
            ],
        )

    monkeypatch.setattr(runner, "run_review", fake_review)
    output_dir = tmp_path / "run-all"
    summary = runner.run_eval(
        [_case("complete")],
        FakeLLMClient([]),
        FakeJudge(True),
        output_dir,
        usefulness_judge=FakeUsefulnessJudge(False),
        score=True,
    )

    scores = json.loads((output_dir / "scores.json").read_text(encoding="utf-8"))
    report = (output_dir / "report.md").read_text(encoding="utf-8")
    assert summary["reviewer_model"] == "reviewer-model"
    assert summary["judge_model"] == "judge-model"
    assert scores["case_scores"][0]["score"]["true_positives"] == 1
    assert scores["noise"]["noise_rate"] == 0.0
    assert "| Precision |" in report


def test_runner_resume_skips_cases_with_saved_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Resume from an existing case file without calling the reviewer again."""
    monkeypatch.setattr(runner, "get_settings", lambda: Settings(llm_model="fake-model"))
    review_calls: list[str] = []

    def fake_review(repo: str, pr_number: int, client: FakeLLMClient, **kwargs: Any) -> ReviewResult:
        review_calls.append(repo)
        return ReviewResult(summary="Complete.", comments=[])

    monkeypatch.setattr(runner, "run_review", fake_review)
    cases = [_case("saved")]
    output_dir = tmp_path / "resume"
    client = FakeLLMClient([])
    judge = FakeJudge()
    usefulness_judge = FakeUsefulnessJudge()
    runner.run_eval(cases, client, judge, output_dir, usefulness_judge=usefulness_judge)
    resumed = runner.run_eval(
        cases,
        client,
        judge,
        output_dir,
        usefulness_judge=usefulness_judge,
        resume=True,
        score=True,
    )

    assert review_calls == ["owner/project"]
    assert resumed["case_count"] == 1
    assert (output_dir / "scores.json").exists()
    assert (output_dir / "report.md").exists()


def test_runner_records_empty_comments_and_missing_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Save comment and parse metadata and expose warning counts in the summary."""
    settings = Settings(llm_model="fake-model")
    monkeypatch.setattr(runner, "get_settings", lambda: settings)

    def fake_review(*args: Any, **kwargs: Any) -> ReviewResult:
        kwargs["parse_metadata"]["summary_was_missing"] = True
        return ReviewResult(summary="", comments=[])

    monkeypatch.setattr(runner, "run_review", fake_review)
    output_dir = tmp_path / "empty-review"
    summary = runner.run_eval(
        [_case("empty")],
        FakeLLMClient([]),
        FakeJudge(),
        output_dir,
        usefulness_judge=FakeUsefulnessJudge(),
        score=True,
    )

    case_file = next(output_dir.glob("case-*.json"))
    saved_case = json.loads(case_file.read_text(encoding="utf-8"))
    assert saved_case["comment_count"] == 0
    assert saved_case["summary_was_missing"] is True
    assert summary["cases_with_zero_comments"] == 1
    assert summary["cases_with_missing_summary"] == 1
    assert "Warning: scores may not reflect model quality." in (
        output_dir / "report.md"
    ).read_text(encoding="utf-8")


def test_runner_rejects_zero_cases_without_writing_report(tmp_path: Path) -> None:
    """Do not create output artifacts for an empty case list."""
    output_dir = tmp_path / "empty"

    with pytest.raises(ValueError, match="No evaluation cases were loaded"):
        runner.run_eval([], FakeLLMClient([]), FakeJudge(), output_dir, score=True)

    assert not output_dir.exists()


def test_runner_records_graph_engine_in_summary_and_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Persist the selected graph engine in summary data and its report table."""
    monkeypatch.setattr(runner, "get_settings", lambda: Settings(llm_model="fake-model"))
    monkeypatch.setattr(runner, "require_langgraph", lambda: None)

    def fake_graph_review(*args: Any, **kwargs: Any) -> ReviewResult:
        return ReviewResult(summary="No issue.", comments=[])

    monkeypatch.setattr(runner, "run_review_graph", fake_graph_review)
    output_dir = tmp_path / "graph-engine"
    summary = runner.run_eval(
        [_case("graph-case")],
        FakeLLMClient([]),
        FakeJudge(),
        output_dir,
        usefulness_judge=FakeUsefulnessJudge(),
        score=True,
        engine="graph",
    )

    report = (output_dir / "report.md").read_text(encoding="utf-8")
    assert summary["engine"] == "graph"
    assert "| Engine | graph |" in report


def test_llm_judge_uses_fake_client_without_tools() -> None:
    """The judge accepts strict JSON and makes a tool-free fake request."""
    response = ModelResponse(
        content='{"match": true, "reason": "same issue"}',
        usage=Usage(prompt_tokens=1, completion_tokens=1),
    )
    client = FakeLLMClient([response])
    judge = LLMJudge(client)

    assert judge.matches("comment", "issue") is True
    assert client.messages_received[0][1]["role"] == "user"


def test_invalid_llm_judge_json_is_no_match(caplog: pytest.LogCaptureFixture) -> None:
    """Invalid judge JSON logs a generic warning and returns false."""
    response = ModelResponse(
        content="not json with private text",
        usage=Usage(prompt_tokens=1, completion_tokens=1),
    )
    judge = LLMJudge(FakeLLMClient([response]))

    assert judge.matches("comment", "issue") is False
    assert "private text" not in caplog.text
    assert "invalid JSON" in caplog.text
