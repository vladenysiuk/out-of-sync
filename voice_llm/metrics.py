"""Per-turn latency JSONL."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * p
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[int(rank)]
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


@dataclass
class TurnStats:
    provider: str
    model: str
    t_request_sent: float | None = None
    sent_perf: float | None = None
    ttft_ms: float | None = None
    first_segment_ms: float | None = None
    gaps: list[float] = field(default_factory=list)
    completion_tokens: int | None = None
    token_count: int = 0
    total_ms: float | None = None
    segments: int = 0
    cancelled: bool = False
    reasoning_before_content: bool = False
    saw_think: bool = False

    def tokens_per_sec(self) -> float | None:
        if self.sent_perf is None or self.total_ms is None or self.token_count <= 0:
            return None
        elapsed_s = self.total_ms / 1000
        if self.ttft_ms is not None:
            elapsed_s = max(elapsed_s - (self.ttft_ms / 1000), 0.0)
        if elapsed_s <= 0:
            elapsed_s = self.total_ms / 1000
        if elapsed_s <= 0:
            return None
        count = self.completion_tokens if self.completion_tokens is not None else self.token_count
        return count / elapsed_s

    def as_dict(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "t_request_sent": self.t_request_sent,
            "ttft_ms": self.ttft_ms,
            "first_segment_ms": self.first_segment_ms,
            "tokens_per_sec": self.tokens_per_sec(),
            "max_inter_token_gap_ms": max(self.gaps) if self.gaps else None,
            "p50_inter_token_gap_ms": percentile(self.gaps, 0.50),
            "p90_inter_token_gap_ms": percentile(self.gaps, 0.90),
            "total_ms": self.total_ms,
            "segments": self.segments,
            "cancelled": self.cancelled,
        }


def log_turn(path: Path, stats: TurnStats) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(stats.as_dict()) + "\n")
