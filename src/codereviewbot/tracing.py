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
    logger.warning("Langfuse tracing failed (%s); continuing without tracing.", type(error).__name__)


def _get_client() -> Any | None:
    """Return a cached client only when both credentials are configured."""
    global _client, _client_config
    settings = get_settings()
    public_key = settings.langfuse_public_key
    secret_key = (
        settings.langfuse_secret_key.get_secret_value()
        if settings.langfuse_secret_key is not None
        else ""
    )
    if not public_key or not secret_key:
        return None

    client_config = (public_key, secret_key, settings.langfuse_host)
    if _client is not None and _client_config == client_config:
        return _client
    try:
        from langfuse import Langfuse
    except ImportError:
        return None
    try:
        _client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=settings.langfuse_host,
        )
    except Exception as error:
        _warn(error)
        return None
    _client_config = client_config
    return _client


def _allowed_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep only explicitly approved, non-content trace metadata."""
    allowed: dict[str, Any] = {}
    for name in ("repo", "model_name"):
        value = metadata.get(name)
        if isinstance(value, str):
            allowed[name] = value
    for name in ("pr_number", "step_number"):
        value = metadata.get(name)
        if isinstance(value, int):
            allowed[name] = value
    latency = metadata.get("latency_seconds")
    if isinstance(latency, (int, float)):
        allowed["latency_seconds"] = float(latency)
    tool_names = metadata.get("tool_names")
    if isinstance(tool_names, list) and all(isinstance(name, str) for name in tool_names):
        allowed["tool_names"] = list(tool_names)
    return allowed


@contextmanager
def _observation(client: Any, **arguments: Any) -> Iterator[Any | None]:
    """Open an SDK observation while isolating every tracing failure."""
    try:
        manager = client.start_as_current_observation(**arguments)
        observation = manager.__enter__()
    except Exception as error:
        _warn(error)
        yield None
        return

    try:
        yield observation
    except BaseException as error:
        try:
            manager.__exit__(type(error), error, error.__traceback__)
        except Exception as trace_error:
            _warn(trace_error)
        raise
    else:
        try:
            manager.__exit__(None, None, None)
        except Exception as error:
            _warn(error)


@contextmanager
def trace_review(name: str, metadata: dict[str, Any]) -> Iterator[None]:
    """Trace one review using only repository, PR, model, and progress metadata."""
    try:
        client = _get_client()
    except Exception as error:
        _warn(error)
        client = None
    if client is None:
        yield
        return

    started = perf_counter()
    with _observation(
        client,
        as_type="span",
        name=name,
        metadata=_allowed_metadata(metadata),
    ) as observation:
        try:
            yield
        finally:
            metadata["latency_seconds"] = perf_counter() - started
            if observation is not None:
                try:
                    observation.update(metadata=_allowed_metadata(metadata))
                except Exception as error:
                    _warn(error)


@contextmanager
def trace_generation(model: str | None, usage: dict[str, Any]) -> Iterator[None]:
    """Trace a model call with only its model name and token counts."""
    try:
        client = _get_client()
    except Exception as error:
        _warn(error)
        client = None
    if client is None or not model:
        yield
        return

    with _observation(
        client,
        as_type="generation",
        name="model-call",
        model=model,
    ) as observation:
        try:
            yield
        finally:
            counts = {
                key: usage[key]
                for key in ("prompt_tokens", "completion_tokens")
                if isinstance(usage.get(key), int)
            }
            if observation is not None and counts:
                try:
                    observation.update(usage_details=counts)
                except Exception as error:
                    _warn(error)
