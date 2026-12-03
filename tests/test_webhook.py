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


def _payload(action: str = "opened") -> bytes:
    return json.dumps(
        {
            "action": action,
            "number": 42,
            "repository": {"full_name": "owner/project"},
        }
    ).encode("utf-8")


def _headers(
    body: bytes,
    *,
    event: str = "pull_request",
    delivery: str = "delivery-1",
    signature: str | None = None,
) -> dict[str, str]:
    digest = hmac.new(b"test-webhook-secret", body, hashlib.sha256).hexdigest()
    return {
        "X-Hub-Signature-256": signature or f"sha256={digest}",
        "X-GitHub-Event": event,
        "X-GitHub-Delivery": delivery,
    }


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_invalid_signature_is_unauthorized(client: TestClient) -> None:
    body = _payload()
    response = client.post(
        "/webhook",
        content=body,
        headers=_headers(body, signature="sha256=" + "0" * 64),
    )
    assert response.status_code == 401


def test_missing_signature_header_is_unauthorized(client: TestClient) -> None:
    body = _payload()
    headers = _headers(body)
    del headers["X-Hub-Signature-256"]
    response = client.post("/webhook", content=body, headers=headers)
    assert response.status_code == 401


def test_tampered_body_is_unauthorized(client: TestClient) -> None:
    original = _payload()
    changed = original.replace(b"owner/project", b"other/project")
    response = client.post("/webhook", content=changed, headers=_headers(original))
    assert response.status_code == 401


def test_other_event_is_ignored(client: TestClient) -> None:
    body = _payload()
    response = client.post("/webhook", content=body, headers=_headers(body, event="push"))
    assert response.status_code == 200
    assert response.json() == {"status": "ignored"}


def test_unsupported_pull_request_action_is_ignored(client: TestClient) -> None:
    body = _payload("closed")
    response = client.post("/webhook", content=body, headers=_headers(body))
    assert response.status_code == 200
    assert response.json() == {"status": "ignored"}


def test_duplicate_delivery_does_not_queue_review(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, int, bool]] = []
    monkeypatch.setattr(webhook_app, "HttpLLMClient", lambda: object())
    monkeypatch.setattr(
        webhook_app,
        "run_review",
        lambda repo, pr_number, client, dry_run: calls.append((repo, pr_number, dry_run)),
    )
    body = _payload()
    headers = _headers(body)

    first = client.post("/webhook", content=body, headers=headers)
    second = client.post("/webhook", content=body, headers=headers)

    assert first.status_code == 200
    assert first.json() == {"status": "accepted"}
    assert second.status_code == 200
    assert second.json() == {"status": "duplicate"}
    assert calls == [("owner/project", 42, True)]


def test_accepted_event_uses_verified_payload_and_dry_run(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, int, bool]] = []
    monkeypatch.setattr(webhook_app, "HttpLLMClient", lambda: object())
    monkeypatch.setattr(
        webhook_app,
        "run_review",
        lambda repo, pr_number, client, dry_run: calls.append((repo, pr_number, dry_run)),
    )
    body = _payload("synchronize")

    response = client.post("/webhook", content=body, headers=_headers(body))

    assert response.status_code == 200
    assert response.json() == {"status": "accepted"}
    assert calls == [("owner/project", 42, True)]


def test_missing_webhook_secret_returns_server_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(webhook_app, "get_settings", lambda: Settings())
    monkeypatch.setattr(webhook_app, "delivery_store", InMemoryDeliveryStore())
    with TestClient(webhook_app.app) as test_client:
        response = test_client.post("/webhook", content=_payload(), headers={})
    assert response.status_code == 500
    assert "not configured" in response.json()["detail"]


def test_config_reads_webhook_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "load_dotenv", lambda: False)
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", " test-secret ")
    monkeypatch.setenv("WEBHOOK_POST_COMMENTS", "true")

    settings = config.get_settings()

    assert settings.github_webhook_secret == SecretStr("test-secret")
    assert settings.webhook_post_comments is True


def test_webhook_post_comments_defaults_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "load_dotenv", lambda: False)
    monkeypatch.delenv("GITHUB_WEBHOOK_SECRET", raising=False)
    monkeypatch.delenv("WEBHOOK_POST_COMMENTS", raising=False)

    settings = config.get_settings()

    assert settings.github_webhook_secret is None
    assert settings.webhook_post_comments is False
