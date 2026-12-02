"""Offline end-to-end smoke test for the evaluation harness."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from codereviewbot.agent import loop
from codereviewbot.agent.fake_client import FakeLLMClient
from codereviewbot.agent.types import ModelResponse, Usage
from codereviewbot.config import Settings
from codereviewbot.eval.dataset import load_cases
from codereviewbot.eval.judge import FakeJudge
from codereviewbot.eval.noise import FakeUsefulnessJudge
from codereviewbot.eval import runner


def test_ci_eval_smoke_writes_scores_and_report(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run sample fake cases without network calls or configured credentials."""
    sample_path = Path(__file__).parents[1] / "data" / "sample_cases.example.jsonl"
    cases = load_cases(sample_path)
    monkeypatch.setattr(runner, "get_settings", lambda: Settings(llm_model="fake-model"))
    monkeypatch.setattr(loop, "get_settings", lambda: Settings(llm_model="fake-model"))
    monkeypatch.setattr(loop.tools, "get_diff", lambda repo, pr_number: "fake diff")
    client = FakeLLMClient(
        [
            ModelResponse(
                content=(
                    '{"summary":"Found one issue","comments":[{"path":"src/example.py",'
                    '"line":12,"severity":"minor","message":"Input is not validated."}]}'
                ),
                tool_calls=[],
                usage=Usage(prompt_tokens=5, completion_tokens=8),
            ),
            ModelResponse(
                content='{"summary":"No issues","comments":[]}',
                tool_calls=[],
                usage=Usage(prompt_tokens=4, completion_tokens=3),
            ),
        ]
    )

    with TemporaryDirectory(dir=Path.cwd()) as output:
        out_dir = Path(output) / "smoke"
        summary = runner.run_eval(
            cases,
            client,
            FakeJudge(True),
            out_dir,
            usefulness_judge=FakeUsefulnessJudge(),
            score=True,
        )

        assert (out_dir / "scores.json").is_file()
        assert (out_dir / "report.md").is_file()
        assert summary["aggregate"]["micro_f1"] == 1.0
