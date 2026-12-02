"""Optional, privacy-limited Langfuse tracing helpers."""

import logging
from contextlib import contextmanager
from time import perf_counter
from typing import Any, Iterator

from .config import Settings, get_settings


logger = logging.getLogger(__name__)
_client: Any = None
_client_config: tuple[str, str, str | None] | None = None


def _warn(error: Exception) -> None:
    """Log only the exception type so tracing failures cannot leak data."""
