"""Tests for proximity detection and hysteresis state machine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vision.calibration import CalibrationData, world_to_pixel
from vision.config import AppConfig
from vision.pipeline import MeasurementCsvLogger, VisionPipeline
from vision.proximity import (
    STATE_OUT_OF_RANGE,
    STATE_SAFE,
    STATE_TOO_CLOSE,
    STATE_UNKNOWN,
    ProximityMonitor,
    count_proximity,
)
from vision.types import Detection, Measurement, TrackedObject


def test_p5_a1_hysteresis_sequence():
    """P5-A1: Sequence 5.0, 4.0, 3.1, 2.9, 3.1, 3.2, 3.4 with T=3.0, hyst=0.3."""
    mon = ProximityMonitor(threshold_m={"person": 3.0}, hysteresis_m=0.3, track_forget_s=2.0)
    distances = [5.0, 4.0, 3.1, 2.9, 3.1, 3.2, 3.4]
    expected = [
        STATE_SAFE,
        STATE_SAFE,
        STATE_SAFE,
        STATE_TOO_CLOSE,
        STATE_TOO_CLOSE,
        STATE_TOO_CLOSE,
        STATE_SAFE,
    ]
    actual = [
        mon.update(track_id=1, cls="person", distance_m=d, in_range=True, t=i * 0.1)
        for i, d in enumerate(distances)
    ]
    assert actual == expected


def test_p5_a2_jitter_no_flicker():
    """P5-A2: Distance jittering 2.95 <-> 3.05 for 60 frames causes at most 1 state change."""
    mon = ProximityMonitor(threshold_m={"person": 3.0}, hysteresis_m=0.3, track_forget_s=2.0)
    states = []
    for i in range(60):
        d = 2.95 if i % 2 == 0 else 3.05
        states.append(mon.update(track_id=7, cls="person", distance_m=d, in_range=True, t=i * 0.05))

    transitions = sum(1 for prev, curr in zip(states, states[1:]) if prev != curr)
    assert transitions <= 1
    assert all(s == STATE_TOO_CLOSE for s in states)


def test_p5_a3_per_class_thresholds():
    """P5-A3: Different thresholds per class (person 3m, two_wheeler 4m, car 8m)."""
    cfg = AppConfig()
    mon = ProximityMonitor(
        threshold_m=cfg.proximity.threshold_m,
        hysteresis_m=cfg.proximity.hysteresis_m,
        track_forget_s=cfg.speed.track_forget_s,
    )
    assert mon.update(track_id=1, cls="person", distance_m=4.0, in_range=True, t=0.1) == STATE_SAFE
    assert mon.update(track_id=2, cls="car", distance_m=4.0, in_range=True, t=0.1) == STATE_TOO_CLOSE
    assert mon.update(track_id=3, cls="two_wheeler", distance_m=3.5, in_range=True, t=0.1) == STATE_TOO_CLOSE
    assert mon.update(track_id=4, cls="two_wheeler", distance_m=4.5, in_range=True, t=0.1) == STATE_SAFE


def test_p5_a4_out_of_range_and_unknown():
    """P5-A4: in_range=False -> OUT_OF_RANGE regardless of distance; None -> UNKNOWN."""
    mon = ProximityMonitor(threshold_m={"person": 3.0}, hysteresis_m=0.3, track_forget_s=2.0)
    assert mon.update(track_id=1, cls="person", distance_m=1.0, in_range=False, t=0.1) == STATE_OUT_OF_RANGE
    assert mon.update(track_id=2, cls="person", distance_m=None, in_range=True, t=0.1) == STATE_UNKNOWN
    assert mon.update(track_id=3, cls="person", distance_m=None, in_range=False, t=0.1) == STATE_UNKNOWN


def test_p5_a5_track_forget_clears_state():
    """P5-A5: Track unseen longer than track_forget_s has its state cleared."""
    mon = ProximityMonitor(threshold_m={"person": 3.0}, hysteresis_m=0.3, track_forget_s=1.0)
    # Enter TOO_CLOSE at t=0.0
    assert mon.update(track_id=10, cls="person", distance_m=2.5, in_range=True, t=0.0) == STATE_TOO_CLOSE
    assert mon.get_state(10) == STATE_TOO_CLOSE

    # Prune at t=1.5 (> 1.0s) clears track 10
    mon.prune(now_t=1.5)
    assert mon.get_state(10) is None

    # Reappearing at 3.2m (inside hysteresis band if not forgotten) should now be SAFE
    assert mon.update(track_id=10, cls="person", distance_m=3.2, in_range=True, t=1.6) == STATE_SAFE

    # Also verify implicit expiration inside update() without calling prune()
    assert mon.update(track_id=11, cls="person", distance_m=2.5, in_range=True, t=0.0) == STATE_TOO_CLOSE
    assert mon.update(track_id=11, cls="person", distance_m=3.2, in_range=True, t=1.5) == STATE_SAFE


def test_pipeline_proximity_and_counters(tmp_path: Path):
    """VisionPipeline computes proximity states, count_proximity, and logs proximity to CSV."""
    K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    theta = np.radians(35.0)
    R = np.array([
        [1.0, 0.0, 0.0],
        [0.0, -np.sin(theta), -np.cos(theta)],
        [0.0, np.cos(theta), -np.sin(theta)],
    ], dtype=np.float64)
    t = -R @ np.array([1.0, 0.0, 1.8], dtype=np.float64)
    H_world_to_pix = K @ np.column_stack((R[:, 0], R[:, 1], t))
    H_pix_to_world = np.linalg.inv(H_world_to_pix)
    H_pix_to_world /= H_pix_to_world[2, 2]
    world_pts = [[x, y] for y in [1.0, 2.0, 3.0, 4.0, 5.0] for x in [0.0, 1.0, 2.0]]
    pixel_pts = [list(world_to_pixel(H_pix_to_world, pt)) for pt in world_pts]

    calib = CalibrationData(
        camera_id="synthetic_cam",
        image_width=1280,
        image_height=720,
        H=H_pix_to_world.tolist(),
        pixel_pts=pixel_pts,
        world_pts=world_pts,
        camera_xy=[1.0, 0.0],
        camera_height_m=1.8,
        focal_px=900.0,
    )
    cfg = AppConfig()

    class _FakeDetector:
        def track(self, frame):
            u1, v1 = world_to_pixel(calib.homography, (1.0, 2.0))  # 2.0m -> TOO_CLOSE for person (3m)
            u2, v2 = world_to_pixel(calib.homography, (1.0, 4.5))  # 4.5m -> SAFE for person (3m)
            return [
                Detection(xyxy=(u1 - 25.0, v1 - 150.0, u1 + 25.0, v1), conf=0.9, cls="person", track_id=1),
                Detection(xyxy=(u2 - 25.0, v2 - 120.0, u2 + 25.0, v2), conf=0.9, cls="person", track_id=2),
            ]

    pipe = VisionPipeline(cfg=cfg, calibration=calib, detector=_FakeDetector())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    meas = pipe.process_frame(frame, t_capture=0.1)

    assert [m.proximity for m in meas] == [STATE_TOO_CLOSE, STATE_SAFE]
    total, too_close = count_proximity(meas)
    assert (total, too_close) == (2, 1)

    csv_path = tmp_path / "prox_log.csv"
    with MeasurementCsvLogger(csv_path) as log:
        log.log(meas)
    df = pd.read_csv(csv_path)
    assert "proximity" in df.columns
    assert df["proximity"].tolist() == [STATE_TOO_CLOSE, STATE_SAFE]
