"""Proximity detection state machine with hysteresis (pure).

All distances are in metres and timestamps in seconds (time.monotonic()).
Zero camera, network, or file I/O.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence, Tuple

from vision.types import Measurement

STATE_SAFE = "SAFE"
STATE_TOO_CLOSE = "TOO_CLOSE"
STATE_OUT_OF_RANGE = "OUT_OF_RANGE"
STATE_UNKNOWN = "UNKNOWN"

DEFAULT_THRESHOLDS_M: dict[str, float] = {
    "person": 3.0,
    "two_wheeler": 3.0,
    "car": 8.0,
}


class ProximityMonitor:
    """Per-track proximity state machine with hysteresis and track expiration."""

    def __init__(
        self,
        threshold_m: Mapping[str, float] | None = None,
        hysteresis_m: float = 0.3,
        track_forget_s: float = 2.0,
        default_threshold_m: float = 3.0,
    ) -> None:
        if hysteresis_m < 0.0:
            raise ValueError(f"hysteresis_m must be non-negative, got {hysteresis_m}")
        if track_forget_s < 0.0:
            raise ValueError(f"track_forget_s must be non-negative, got {track_forget_s}")

        self.threshold_m: dict[str, float] = (
            dict(threshold_m) if threshold_m is not None else dict(DEFAULT_THRESHOLDS_M)
        )
        self.hysteresis_m = float(hysteresis_m)
        self.track_forget_s = float(track_forget_s)
        self.default_threshold_m = float(default_threshold_m)
        self._state: dict[int, Tuple[str, float]] = {}  # track_id -> (state, last_t)

    def reset(self) -> None:
        """Clear all per-track proximity states."""
        self._state.clear()

    def get_state(self, track_id: int) -> str | None:
        """Return the currently stored state for track_id, or None if not tracked."""
        entry = self._state.get(track_id)
        return entry[0] if entry is not None else None

    def prune(self, now_t: float) -> None:
        """Forget tracks unseen for longer than track_forget_s seconds."""
        expired = [
            tid for tid, (_, last_t) in self._state.items()
            if (now_t - last_t) > self.track_forget_s
        ]
        for tid in expired:
            del self._state[tid]

    def update(
        self,
        track_id: int,
        cls: str,
        distance_m: float | None,
        in_range: bool,
        t: float,
    ) -> str:
        """Update and return proximity state for a tracked object.

        Transitions:
          - distance_m is None or non-finite -> UNKNOWN
          - in_range is False -> OUT_OF_RANGE (regardless of distance)
          - SAFE / initial -> TOO_CLOSE when distance_m <= threshold[cls]
          - TOO_CLOSE -> SAFE when distance_m > threshold[cls] + hysteresis_m
        """
        now_t = float(t)
        if track_id in self._state:
            _, last_t = self._state[track_id]
            if (now_t - last_t) > self.track_forget_s:
                del self._state[track_id]

        if distance_m is None or not math.isfinite(distance_m):
            self._state[track_id] = (STATE_UNKNOWN, now_t)
            return STATE_UNKNOWN

        if not in_range:
            self._state[track_id] = (STATE_OUT_OF_RANGE, now_t)
            return STATE_OUT_OF_RANGE

        thresh = float(self.threshold_m.get(cls, self.default_threshold_m))
        prev_state = self._state[track_id][0] if track_id in self._state else None

        if prev_state == STATE_TOO_CLOSE:
            new_state = STATE_SAFE if distance_m > (thresh + self.hysteresis_m) else STATE_TOO_CLOSE
        else:
            new_state = STATE_TOO_CLOSE if distance_m <= thresh else STATE_SAFE

        self._state[track_id] = (new_state, now_t)
        return new_state


def count_proximity(measurements: Sequence[Measurement]) -> Tuple[int, int]:
    """Return (objects_total, objects_too_close) for a frame's measurements."""
    total = len(measurements)
    too_close = sum(1 for m in measurements if m.proximity == STATE_TOO_CLOSE)
    return total, too_close
