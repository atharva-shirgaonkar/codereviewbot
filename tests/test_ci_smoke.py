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
