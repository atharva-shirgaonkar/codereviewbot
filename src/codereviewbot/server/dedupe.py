"""Delivery ID stores used to avoid processing GitHub redeliveries twice."""

from collections import OrderedDict
from typing import Protocol


class DeliveryStore(Protocol):
    """Track delivery identifiers already accepted by the webhook."""

    def seen_or_add(self, delivery_id: str) -> bool:
        """Return true when an ID is already present; otherwise store it."""
        ...

