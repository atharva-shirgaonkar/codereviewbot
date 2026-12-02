"""Tests for optional and privacy-limited tracing."""

import json
import sys
from contextlib import contextmanager

import pytest
from pydantic import SecretStr

from codereviewbot import tracing
from codereviewbot.agent import loop
from codereviewbot.agent.fake_client import FakeLLMClient
from codereviewbot.agent.types import ModelResponse, Usage
from codereviewbot.config import Settings


def test_empty_langfuse_environment_values_become_none(monkeypatch: pytest.MonkeyPatch) -> None:
