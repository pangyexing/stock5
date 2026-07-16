"""Execution adapters. v1 ships EmailManualAdapter (the daily email IS the order
channel); the Protocol is the seam for future broker automation (QMT/miniQMT)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Fill:
    ts_code: str
    side: str
    qty: int
    price: float


class ExecutionAdapter(Protocol):
    def submit(self, suggestions: list[dict]) -> None:
        """Deliver order suggestions for execution."""

    def poll_fills(self) -> list[Fill]:
        """Return fills reported since the last poll."""


class EmailManualAdapter:
    """Orders go out in the daily email; fills come back via `stock5 confirm-fills`."""

    def submit(self, suggestions: list[dict]) -> None:  # noqa: ARG002
        pass  # delivery handled by daily_job's email; suggestions persisted in q5_order_suggestion

    def poll_fills(self) -> list[Fill]:
        return []  # fills entered interactively by the user
