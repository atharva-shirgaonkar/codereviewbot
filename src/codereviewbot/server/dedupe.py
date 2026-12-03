"""Delivery ID stores used to avoid processing GitHub redeliveries twice."""

from collections import OrderedDict
from typing import Protocol


class DeliveryStore(Protocol):
    """Track delivery identifiers already accepted by the webhook."""

    def seen_or_add(self, delivery_id: str) -> bool:
        """Return true when an ID is already present; otherwise store it."""
        ...


class InMemoryDeliveryStore:
    """Small bounded store for development; Redis should replace it in production."""

    def __init__(self, max_size: int = 1000) -> None:
        if max_size < 1:
            raise ValueError("max_size must be at least 1.")
        self._delivery_ids: OrderedDict[str, None] = OrderedDict()
        self._max_size = max_size

    def seen_or_add(self, delivery_id: str) -> bool:
        """Remember new IDs and evict the oldest entry when the store is full."""
        if delivery_id in self._delivery_ids:
            return True
        self._delivery_ids[delivery_id] = None
        if len(self._delivery_ids) > self._max_size:
            self._delivery_ids.popitem(last=False)
        return False
