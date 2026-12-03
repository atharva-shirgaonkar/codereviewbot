"""Tests for raw-body GitHub webhook signature verification."""

import hashlib
import hmac

import pytest

from codereviewbot.server.signature import verify_signature


def test_github_documented_signature_vector() -> None:
    body = b"Hello, World!"
    signature = "sha256=" + hmac.new(
        b"It's a Secret to Everybody", body, hashlib.sha256
    ).hexdigest()
    assert signature == (
        "sha256=757107ea0eb2509fc211221cce984b8a37570b6d7586c22c46f4379c8b043e17"
    )
    assert verify_signature("It's a Secret to Everybody", body, signature)


@pytest.mark.parametrize("header", [None, "", "sha1=abcd", "sha256=xyz", "sha256=" + "a" * 63])
def test_missing_or_malformed_signature_is_rejected(header: str | None) -> None:
    assert not verify_signature("test-secret", b"body", header)


def test_tampered_body_is_rejected() -> None:
    signature = "sha256=" + hmac.new(b"test-secret", b"original", hashlib.sha256).hexdigest()
    assert not verify_signature("test-secret", b"changed", signature)
