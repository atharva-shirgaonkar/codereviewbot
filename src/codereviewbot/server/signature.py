"""GitHub webhook signature verification helpers."""

import hashlib
import hmac
import re


_SIGNATURE_PATTERN = re.compile(r"sha256=[0-9a-fA-F]{64}")


def verify_signature(secret: str, body: bytes, header: str | None) -> bool:
    """Check GitHub's HMAC-SHA256 signature against the original request bytes."""
    if not secret or not header or _SIGNATURE_PATTERN.fullmatch(header) is None:
        return False
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(f"sha256={digest}", header)
