"""Tests for the signed GitHub pull request webhook endpoint."""

import hashlib
import hmac
import json
from collections.abc import Iterator

import pytest
from pydantic import SecretStr

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from codereviewbot import config
from codereviewbot.config import Settings
from codereviewbot.server import app as webhook_app
from codereviewbot.server.dedupe import InMemoryDeliveryStore


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Use an isolated delivery store and a fake webhook secret."""
    settings = Settings(github_webhook_secret=SecretStr("test-webhook-secret"))
    monkeypatch.setattr(webhook_app, "get_settings", lambda: settings)
    monkeypatch.setattr(webhook_app, "delivery_store", InMemoryDeliveryStore())
    with TestClient(webhook_app.app) as test_client:
        yield test_client
