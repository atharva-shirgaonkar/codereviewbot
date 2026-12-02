"""Optional, privacy-limited Langfuse tracing helpers."""

import logging
from contextlib import contextmanager
from time import perf_counter
from typing import Any, Iterator

