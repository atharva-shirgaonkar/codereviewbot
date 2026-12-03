"""Tests for bounded webhook delivery de-duplication."""

import pytest

from codereviewbot.server.dedupe import InMemoryDeliveryStore


def test_delivery_store_detects_duplicates_and_evicts_oldest() -> None:
    store = InMemoryDeliveryStore(max_size=2)

    assert store.seen_or_add("delivery-1") is False
    assert store.seen_or_add("delivery-2") is False
    assert store.seen_or_add("delivery-1") is True
    assert store.seen_or_add("delivery-3") is False
    assert store.seen_or_add("delivery-1") is False
    assert store.seen_or_add("delivery-2") is False
    assert store.seen_or_add("delivery-2") is True


def test_delivery_store_requires_positive_capacity() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        InMemoryDeliveryStore(max_size=0)
