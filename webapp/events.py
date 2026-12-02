"""Minimal server-sent-events broker for build progress."""

from __future__ import annotations

import asyncio
import contextlib
import json
from typing import Any


class Broker:
    """Fan out events to any number of SSE subscribers."""

    def __init__(self, max_queue: int = 64) -> None:
        self._max_queue = max_queue
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._max_queue)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def publish(self, event: dict[str, Any]) -> None:
        """Non-blocking publish; slow subscribers silently drop the oldest event."""
        for queue in list(self._subscribers):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(event)

    @staticmethod
    def format(event: dict[str, Any]) -> str:
        return f"data: {json.dumps(event)}\n\n"
