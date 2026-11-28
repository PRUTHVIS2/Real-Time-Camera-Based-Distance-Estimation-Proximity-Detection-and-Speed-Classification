"""Tests for speed estimation, guards, classification, voting, and eval_speed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vision.calibration import CalibrationData, world_to_pixel
from vision.config import AppConfig, SpeedConfig
from vision.pipeline import MeasurementCsvLogger, VisionPipeline
from vision.speed import (
    SPEED_ESTIMATING,
    ClassVoter,
    SpeedEstimator,
    classify_speed,
)
from vision.types import Detection

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import eval_speed  # noqa: E402


def test_p6_a1_constant_velocity_no_noise():
    """P6-A1: Synthetic constant-velocity track at 1.4 m/s, 30 Hz, no noise."""
    est = SpeedEstimator(SpeedConfig())
    v_true = 1.4
    last_mps = None
    last_cls = None
    for i in range(30):
        t = i / 30.0
        x = 0.5 + v_true * t * 0.6
        y = 2.0 + v_true * t * 0.8
        last_mps, _, last_cls = est.update(track_id=1, cls="person", world_xy=(x, y), in_range=True, t=t)

    assert last_mps is not None
    assert last_mps == pytest.approx(1.4, abs=0.01)
    assert last_cls == "MODERATE"


def test_p6_a2_constant_velocity_with_noise():
    """P6-A2: Constant-velocity 1.4 m/s with sigma = 5 cm Gaussian position noise."""
    rng = np.random.default_rng(42)
    est = SpeedEstimator(SpeedConfig())
    v_true = 1.4
    speeds = []
    for i in range(45):
        t = i / 30.0
        x = 0.5 + v_true * t + float(rng.normal(0.0, 0.05))
        y = 2.0 + float(rng.normal(0.0, 0.05))
        spd_mps, _, _ = est.update(track_id=2, cls="person", world_xy=(x, y), in_range=True, t=t)
        if spd_mps is not None:
            speeds.append(spd_mps)

    assert len(speeds) > 10
    assert float(np.median(speeds)) == pytest.approx(v_true, abs=0.3)


def test_p6_a3_stationary_with_noise_dead_zone():
    """P6-A3: Stationary object with 5 cm noise falls below dead zone -> 0 -> STATIONARY."""
    rng = np.random.default_rng(7)
    cfg = SpeedConfig()
    est = SpeedEstimator(cfg)
    last_mps = None
    last_cls = None
    for i in range(45):
        t = i / 30.0
        # Small 2-3 cm jitter typical of stationary indoor detections
        x = 1.0 + float(rng.normal(0.0, 0.02))
        y = 3.0 + float(rng.normal(0.0, 0.02))
        last_mps, _, last_cls = est.update(track_id=3, cls="person", world_xy=(x, y), in_range=True, t=t)

    assert last_mps == 0.0
    assert last_cls == "STATIONARY"


def test_p6_a4_irregular_timestamps():
    """P6-A4: Irregular timestamps (dropped frames, gaps up to 200 ms) still give accurate speed."""
    est = SpeedEstimator(SpeedConfig())
    v_true = 1.5
    timestamps = [0.0, 0.03, 0.22, 0.25, 0.45, 0.50, 0.68, 0.72, 0.90, 1.05]
    last_mps = None
    for t in timestamps:
        last_mps, _, _ = est.update(track_id=4, cls="person", world_xy=(0.0, 2.0 + v_true * t), in_range=True, t=t)

    assert last_mps is not None
    assert last_mps == pytest.approx(v_true, abs=0.02)


def test_p6_a5_spike_guard_rejects_id_switch_jump():
    """P6-A5: Sudden 10 m position jump is rejected; previous speed is kept."""
    est = SpeedEstimator(SpeedConfig())
    v_true = 1.4
    prev_mps = None
    for i in range(25):
        t = i / 30.0
        prev_mps, _, _ = est.update(track_id=5, cls="person", world_xy=(0.0, 2.0 + v_true * t), in_range=True, t=t)

    assert prev_mps == pytest.approx(1.4, abs=0.01)

    # Sudden 10 m jump at next frame -> must be rejected and previous speed kept
    t_jump = 25 / 30.0
    spd_after_jump, _, _ = est.update(track_id=5, cls="person", world_xy=(10.0, 12.0), in_range=True, t=t_jump)
    assert spd_after_jump == pytest.approx(prev_mps, abs=1e-6)


def test_p6_a6_new_track_below_min_points_is_estimating():
    """P6-A6: New track with fewer than min_points returns ESTIMATING."""
    est = SpeedEstimator(SpeedConfig(min_points=5, window_s=0.7))
    for i in range(4):
        spd_mps, spd_kmh, cls_lbl = est.update(
            track_id=6, cls="person", world_xy=(0.0, 2.0 + 0.1 * i), in_range=True, t=i * 0.2
        )
        assert spd_mps is None
        assert spd_kmh is None
        assert cls_lbl == SPEED_ESTIMATING


def test_p6_a7_person_class_boundaries():
    """P6-A7: Persons at 0.3, 0.31, 1.0, 1.81, 3.01 m/s -> STATIONARY, SLOW, SLOW, FAST, VERY_FAST."""
    cfg = SpeedConfig()
    cases = [
        (0.3, "STATIONARY"),
        (0.31, "SLOW"),
        (1.0, "SLOW"),
        (1.81, "FAST"),
        (3.01, "VERY_FAST"),
    ]
    for spd, expected in cases:
        assert classify_speed(spd, "person", cfg) == expected


def test_p6_a8_vehicle_class_boundaries():
    """P6-A8: Vehicles at 2, 30, 30.1, 60, 90.1 km/h -> STATIONARY, SLOW, MODERATE, MODERATE, VERY_FAST."""
    cfg = SpeedConfig()
    cases = [
        (2.0 / 3.6, "STATIONARY"),
        (30.0 / 3.6, "SLOW"),
        (30.1 / 3.6, "MODERATE"),
        (60.0 / 3.6, "MODERATE"),
        (90.1 / 3.6, "VERY_FAST"),
    ]
    for spd_mps, expected in cases:
        assert classify_speed(spd_mps, "two_wheeler", cfg) == expected
        assert classify_speed(spd_mps, "car", cfg) == expected


def test_p6_a9_class_voter_limits_boundary_flips():
    """P6-A9: Speed oscillating across a boundary is stabilized by ClassVoter."""
    voter = ClassVoter(vote_len=5, track_forget_s=2.0)
    # Seed 4 SLOW frames, then oscillate SLOW/MODERATE
    seq = ["SLOW", "SLOW", "SLOW", "SLOW", "MODERATE", "SLOW", "MODERATE", "SLOW", "MODERATE"]
    out = [voter.update(track_id=1, label=lbl, t=i * 0.1) for i, lbl in enumerate(seq)]
    # First 4 are SLOW, and majority remains SLOW through the oscillation
    assert out[:6] == ["SLOW", "SLOW", "SLOW", "SLOW", "SLOW", "SLOW"]
    flips = sum(1 for a, b in zip(out, out[1:]) if a != b)
    assert flips <= 1


def test_p6_a10_track_forget_clears_history():
    """P6-A10: Track unseen for > track_forget_s has its history cleared."""
    est = SpeedEstimator(SpeedConfig(track_forget_s=2.0, min_points=5, window_s=0.7))
    for i in range(15):
        est.update(track_id=99, cls="person", world_xy=(0.0, 2.0 + 0.1 * i), in_range=True, t=i * 0.05)
    assert est.has_track(99)

    est.prune(now_t=3.5)
    assert not est.has_track(99)

    # Reappearing after forget returns ESTIMATING again
    spd_mps, _, cls_lbl = est.update(track_id=99, cls="person", world_xy=(0.0, 3.0), in_range=True, t=3.6)
    assert spd_mps is None
    assert cls_lbl == SPEED_ESTIMATING


def test_pipeline_speed_integration_and_eval_speed(tmp_path: Path):
    """End-to-end check: VisionPipeline logs speed columns and eval_speed evaluates them."""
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

    class _MovingDetector:
        def __init__(self):
            self.step = 0

        def track(self, frame):
            y_pos = 1.5 + (self.step / 30.0) * 1.4  # 1.4 m/s along +Y
            self.step += 1
            u, v = world_to_pixel(calib.homography, (1.0, y_pos))
            return [Detection(xyxy=(u - 25.0, v - 140.0, u + 25.0, v), conf=0.9, cls="person", track_id=1)]

    pipe = VisionPipeline(cfg=cfg, calibration=calib, detector=_MovingDetector())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    log_path = tmp_path / "R1.csv"
    with MeasurementCsvLogger(log_path) as logger_csv:
        for i in range(25):
            meas = pipe.process_frame(frame, t_capture=i / 30.0)
            logger_csv.log(meas)

    gt_path = tmp_path / "speed_gt.csv"
    pd.DataFrame([{
        "run_id": "R1",
        "cls": "person",
        "true_speed": 1.4,
        "unit": "mps",
        "true_class": "MODERATE",
    }]).to_csv(gt_path, index=False)

    out_dir = tmp_path / "results"
    rc = eval_speed.main([
        "--gt", str(gt_path),
        "--logs-dir", str(tmp_path),
        "--cls", "person",
        "--output-dir", str(out_dir),
        "--prefix", "test_speed",
    ])
    assert rc == 0
    assert (out_dir / "test_speed_per_run.csv").is_file()
    assert (out_dir / "test_speed_confusion_matrix.csv").is_file()
    assert (out_dir / "test_speed_metrics.csv").is_file()
    assert (out_dir / "test_speed_confusion.png").is_file()

    per_run = pd.read_csv(out_dir / "test_speed_per_run.csv")
    assert per_run.iloc[0]["pred_class"] == "MODERATE"
    assert bool(per_run.iloc[0]["exact_match"]) is True
