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
