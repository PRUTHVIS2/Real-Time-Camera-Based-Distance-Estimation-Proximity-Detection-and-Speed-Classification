"""Windowed speed estimation, guards, classification, and voting (pure).

All internal speeds are in metres/second (m/s), coordinates in metres, and
timestamps in seconds (time.monotonic() at frame capture). Zero camera, network,
or file I/O.

NOTE on Frame Rate Consistency:
    The parameter `min_points` in SpeedConfig must stay consistent with real camera FPS.
    For example, with default `window_s = 0.7` and real FPS ~10 FPS:
      - 5 points spans 0.5 s of trajectory (within the 0.7 s window).
    If the effective frame rate drops lower, `min_points` must be lowered or `window_s`
    must be extended so that at least `min_points` can accumulate within `window_s`.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from typing import Deque, Mapping, Sequence, Tuple

import numpy as np

from vision.config import SpeedConfig

SPEED_CLASSES: tuple[str, ...] = (
    "STATIONARY",
    "SLOW",
    "MODERATE",
    "FAST",
    "VERY_FAST",
)
SPEED_ESTIMATING = "ESTIMATING"


def classify_speed(speed_mps: float, cls: str, cfg: SpeedConfig | None = None) -> str:
    """Classify speed (m/s) into one of the 5 speed levels.

    Persons use `cfg.person_upper_mps` (m/s).
    `two_wheeler` and `car` use `cfg.vehicle_upper_kmh` after converting m/s -> km/h.
    Boundary rule: a value exactly equal to an upper bound belongs to the lower class.
    """
    conf = cfg or SpeedConfig()
    if cls == "person":
        value = float(speed_mps)
        bounds = conf.person_upper_mps
    else:
        value = float(speed_mps) * 3.6
        bounds = conf.vehicle_upper_kmh

    for bound, label in zip(bounds, SPEED_CLASSES[:-1]):
        if value <= float(bound) + 1e-9:
            return label
    return SPEED_CLASSES[-1]


class ClassVoter:
    """Per-track majority voter over the last `vote_len` speed class labels."""

    def __init__(self, vote_len: int = 5, track_forget_s: float = 2.0) -> None:
        if vote_len < 1:
            raise ValueError(f"class_vote_len must be >= 1, got {vote_len}")
        self.vote_len = int(vote_len)
        self.track_forget_s = float(track_forget_s)
        self._history: dict[int, Deque[str]] = {}
        self._last_t: dict[int, float] = {}

    def reset(self) -> None:
        """Clear all per-track voting history."""
        self._history.clear()
        self._last_t.clear()

    def prune(self, now_t: float) -> None:
        """Forget tracks unseen for longer than track_forget_s seconds."""
        expired = [
            tid for tid, last_t in self._last_t.items()
            if (now_t - last_t) > self.track_forget_s
        ]
        for tid in expired:
            del self._last_t[tid]
            self._history.pop(tid, None)

    def update(self, track_id: int, label: str, t: float) -> str:
        """Record a new speed class label for track_id and return the majority vote.

        If `label == SPEED_ESTIMATING`, returns `SPEED_ESTIMATING` without polluting
        the class vote window. Ties are broken in favor of the most recent class.
        """
        now_t = float(t)
        if track_id in self._last_t and (now_t - self._last_t[track_id]) > self.track_forget_s:
            self._history.pop(track_id, None)
            del self._last_t[track_id]

        self._last_t[track_id] = now_t
        if label == SPEED_ESTIMATING:
            return SPEED_ESTIMATING

        dq = self._history.get(track_id)
        if dq is None:
            dq = deque(maxlen=self.vote_len)
            self._history[track_id] = dq
        dq.append(label)

        counts = Counter(dq)
        max_count = max(counts.values())
        # Iterate from most recent to oldest so ties favor the latest observation
        for candidate in reversed(dq):
            if counts[candidate] == max_count:
                return candidate
        return label


class SpeedEstimator:
    """Per-track windowed linear-fit ground speed estimator with spike & dead-zone guards."""

    def __init__(self, cfg: SpeedConfig | None = None) -> None:
        self.cfg = cfg or SpeedConfig()
        self._tracks: dict[int, Deque[Tuple[float, float, float]]] = {}
        self._last_seen_t: dict[int, float] = {}
        self._last_speed_mps: dict[int, float] = {}
        self._voter = ClassVoter(
            vote_len=self.cfg.class_vote_len,
            track_forget_s=self.cfg.track_forget_s,
        )

    def reset(self) -> None:
        """Clear all track histories and voter state."""
        self._tracks.clear()
        self._last_seen_t.clear()
        self._last_speed_mps.clear()
        self._voter.reset()

    def has_track(self, track_id: int) -> bool:
        """Return True if track_id currently has stored position history."""
        return track_id in self._tracks

    def prune(self, now_t: float) -> None:
        """Remove tracks unseen for longer than track_forget_s seconds."""
        expired = [
            tid for tid, last_t in self._last_seen_t.items()
            if (now_t - last_t) > self.cfg.track_forget_s
        ]
        for tid in expired:
            self._forget_track(tid)
        self._voter.prune(now_t)

    def _forget_track(self, track_id: int) -> None:
        self._tracks.pop(track_id, None)
        self._last_seen_t.pop(track_id, None)
        self._last_speed_mps.pop(track_id, None)

    def _fit_speed_mps(self, pts: Sequence[Tuple[float, float, float]]) -> float:
        """Fit X(t) and Y(t) with degree-1 polynomial and return hypot(vx, vy) in m/s."""
        t0 = pts[0][0]
        ts = np.array([p[0] - t0 for p in pts], dtype=np.float64)
        xs = np.array([p[1] for p in pts], dtype=np.float64)
        ys = np.array([p[2] for p in pts], dtype=np.float64)

        vx = float(np.polyfit(ts, xs, 1)[0])
        vy = float(np.polyfit(ts, ys, 1)[0])
        return float(math.hypot(vx, vy))

    def update(
        self,
        track_id: int,
        cls: str,
        world_xy: Tuple[float, float] | None,
        in_range: bool,
        t: float,
    ) -> Tuple[float | None, float | None, str]:
        """Update track with a ground observation and return (speed_mps, speed_kmh, speed_class).

        Observations with `world_xy is None` or `in_range is False` are not added to the
        trajectory window. If a track is unseen for > `track_forget_s`, its history is cleared.
        """
        now_t = float(t)
        if track_id in self._last_seen_t and (now_t - self._last_seen_t[track_id]) > self.cfg.track_forget_s:
            self._forget_track(track_id)

        self._last_seen_t[track_id] = now_t

        if world_xy is None or not in_range:
            prev = self._last_speed_mps.get(track_id)
            if prev is None:
                return None, None, SPEED_ESTIMATING
            raw_cls = classify_speed(prev, cls, self.cfg)
            voted_cls = self._voter.update(track_id, raw_cls, now_t)
            return prev, prev * 3.6, voted_cls

        wx, wy = float(world_xy[0]), float(world_xy[1])
        if not (math.isfinite(wx) and math.isfinite(wy)):
            return None, None, SPEED_ESTIMATING

        dq = self._tracks.get(track_id)
        if dq is None:
            dq = deque()
            self._tracks[track_id] = dq

        # Drop points older than window_s relative to now_t
        cutoff = now_t - self.cfg.window_s
        while dq and dq[0][0] < cutoff:
            dq.popleft()

        max_plausible = float(self.cfg.max_plausible_mps.get(cls, 45.0))

        # Check instantaneous jump against last stored point to catch single-frame ID switches
        if dq:
            prev_t, prev_x, prev_y = dq[-1]
            dt = now_t - prev_t
            if dt > 1e-6:
                step_dist = math.hypot(wx - prev_x, wy - prev_y)
                if step_dist > 1.0 and (step_dist / dt) > max_plausible:
                    prev = self._last_speed_mps.get(track_id)
                    if prev is None:
                        return None, None, SPEED_ESTIMATING
                    raw_cls = classify_speed(prev, cls, self.cfg)
                    voted_cls = self._voter.update(track_id, raw_cls, now_t)
                    return prev, prev * 3.6, voted_cls

        candidate = list(dq) + [(now_t, wx, wy)]
        min_span = 0.6 * self.cfg.window_s
        span = candidate[-1][0] - candidate[0][0] if len(candidate) >= 2 else 0.0

        if len(candidate) < self.cfg.min_points or span < min_span:
            dq.append((now_t, wx, wy))
            return None, None, SPEED_ESTIMATING

        raw_speed = self._fit_speed_mps(candidate)
        if not math.isfinite(raw_speed) or raw_speed > max_plausible:
            # Reject spike: do not store the glitch point; keep previous speed
            prev = self._last_speed_mps.get(track_id)
            if prev is None:
                return None, None, SPEED_ESTIMATING
            raw_cls = classify_speed(prev, cls, self.cfg)
            voted_cls = self._voter.update(track_id, raw_cls, now_t)
            return prev, prev * 3.6, voted_cls

        dq.append((now_t, wx, wy))

        dead_zone = float(self.cfg.dead_zone_mps.get(cls, 0.3))
        speed_mps = 0.0 if raw_speed < dead_zone else raw_speed
        self._last_speed_mps[track_id] = speed_mps

        raw_cls = classify_speed(speed_mps, cls, self.cfg)
        voted_cls = self._voter.update(track_id, raw_cls, now_t)
        return speed_mps, speed_mps * 3.6, voted_cls
