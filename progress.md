# Project Implementation Progress

**Project:** Real-Time Camera-Based Distance Estimation, Proximity Detection and Speed Classification of Pedestrians and Vehicles (MCA461P)  
**Current Active Branch:** `phase-7-web-dashboard`  
**Latest Tag:** `phase-7-done`  
**Status Date:** 2026-11-28  

> **Note:** **Phase 6** and **Phase 7** automated unit tests pass, but their **human/live verification tests (`P6-H1`–`P6-H5` and `P7-H1`–`P7-H7`) have not been tested yet.**

---

## 1. Executive Summary

| Phase | Phase Name | Status | Acceptance Criteria / Tests |
|---|---|---|---|
| **Phase 0** | Environment and skeleton | **COMPLETE** | CPU PyTorch, pinned Python 3.12, strict typed config, `check_env.py` benchmark passed, RTSP `ffplay` & `check_env.py` passed. Tag: `phase-0-done`. |
| **Phase 1** | Capture and detection | **COMPLETE** | `FrameSource` (Webcam/RTSP/File), YOLO11 detector wrapper, COCO class filter, monotonic timestamps, `record.py`, `run_live.py`, RTSP reconnect & 2-min lag tests passed. Tag: `phase-1-done`. |
| **Phase 2** | Tracking & rider+bike merge | **COMPLETE** | ByteTrack tracking, pure geometric containment rider merger, pillion support, time-based flicker memory suppression, edge truncation tags. Tag: `phase-2-done`. |
| **Phase 3** | Calibration & homography | **COMPLETE** | Pure planar homography $H$ mathematics, reprojection errors (metres/px), leave-one-out CV, `tools/calibrate.py` with freeze-frame & 4x magnifying loupe, resolution guard. Synthetic tests (P3-A1–P3-A6) and human RTSP phone calibration tests (P3-H1–P3-H4) all passed (`0.53 cm` mean reprojection error, `0.75 cm` mean held-out validation error). Tag: `phase-3-done`. |
| **Phase 4** | Distance estimation | **COMPLETE (Person Indoor)** | Pure ground geometry (`geometry.py`), `VisionPipeline`, EMA smoothing, pinhole baseline, live overlay + mini-map, `eval_distance.py`. Synthetic tests (P4-A1–P4-A6) passing; person evaluation (`T1`–`T7`) achieved `98.40%` accuracy (`0.0388 m` MAE) vs Pinhole `95.18%` (`0.1269 m` MAE). Vehicle tests (`P4-H5`, `P4-H6`) pending outdoor testing. Tag: `phase-4-done`. |
| **Phase 5** | Proximity detection | **COMPLETE (Automated)** | Pure per-track hysteresis state machine (`src/vision/proximity.py`), wired into `VisionPipeline` & `run_live.py` (`TOO CLOSE` red / `out of range` yellow + `TooClose` counter). Synthetic tests (P5-A1–P5-A5 + pipeline integration) passing (6/6). Human tests (P5-H1–P5-H4) pending live verification. Tag: `phase-5-done`. |
| **Phase 6** | Speed estimation & 5-level classification | **COMPLETE (Automated — Not Human Tested)** | Windowed linear-fit `SpeedEstimator`, dead-zone & spike guards, `classify_speed`, `ClassVoter` (`src/vision/speed.py`), wired into `VisionPipeline`, `run_live.py`, and `tools/eval_speed.py`. Synthetic tests (`P6-A1`–`P6-A10` + pipeline/eval) passing (11/11). **Human tests (`P6-H1`–`P6-H5`) not tested yet.** Tag: `phase-6-not-human-tested`. |
| **Phase 7** | Flask + WebSocket dashboard | **COMPLETE (Automated — Not Human Tested)** | Flask + Flask-SocketIO (threading mode) with `LatestFrameSlot` single-slot buffer, `DashboardRunner`, `FakePipeline`, rate-limited `frame_data` + `top_down_data` emission, sidebar with Top-Down View & Ground Grid toggles, Web Calibration Tool (`/api/calibration/*`), `/health` & `/` routes, plain HTML/JS UI, and `tools/run_dashboard.py`. Automated tests (`P7-A1`–`P7-A6` + sidebar/calibration APIs) passing (7/7). **Human tests (`P7-H1`–`P7-H7`) not tested yet.** Tag: `phase-7-done`. |
| **Phase 8** | Full evaluation, benchmarks & paper figures | *Upcoming* | Skeleton in place (`tools/bench_fps.py`, `tools/eval_detection.py`). |

---

## 2. Detailed Phase-by-Phase Progress vs. `plan.md` Specification

### Phase 0: Environment and Skeleton
- **Goal:** Working Python environment, repo skeleton, config loader, and proof of detector capability.
- **Specification vs Actual:**
  - [x] Repository layout: sections, modules, tools, and test suites established.
  - [x] Pinned Python 3.12 environment via `uv` with CPU-only PyTorch and pinned `requirements.lock`.
  - [x] `config/default.yaml` and `src/vision/config.py`: typed dataclass configuration (`AppConfig`), deep-merging for `local.yaml`, strict unknown-key validation.
  - [x] `tools/check_env.py`: checks environment, CPU threads (8 cores), verifies YOLO11n inference on `bus.jpg` (4 persons detected), benchmarks latency (19.8 ms at 640px = ~50.6 FPS; 12.7 ms at 480px = ~78.7 FPS).
  - [x] Automated tests (`tests/test_config.py`): 5/5 passing (P0-A1, P0-A2).

### Phase 1: Capture and Detection
- **Goal:** Video capture from webcam or RTSP, run YOLO11, draw boxes for 3 target classes, show rolling FPS.
- **Specification vs Actual:**
  - [x] `src/vision/capture.py`: `FrameSource` interface with `WebcamSource`, threaded `RtspSource` (auto-reconnect + freshest frame drop queue), and `FileSource` with deterministic timestamps.
  - [x] Capture timestamping: `time.monotonic()` recorded at the moment of frame read, never after inference.
  - [x] `src/vision/detector.py`: Ultralytics YOLO11 wrapper mapping COCO classes 0, 1, 2, 3 (`person`, `bicycle`, `car`, `motorcycle`) and discarding all non-target classes (bus, truck, dog, etc.).
  - [x] `tools/run_live.py`: Real-time OpenCV viewer with class colors, confidence tags, and rolling FPS.
  - [x] `tools/record.py`: Records clean raw video and CSV file with monotonic capture timestamps (`frame_idx, t_capture`).
  - [x] Automated tests (`tests/test_capture.py`, `tests/test_detector.py`): 5/5 passing (P1-A1, P1-A2, P1-A3).

### Phase 2: Tracking and Rider+Bike Merge
- **Goal:** Persistent IDs with ByteTrack and one unified object per rider+bike.
- **Specification vs Actual:**
  - [x] ByteTrack integration: `model.track(persist=True, tracker="config/bytetrack.yaml")` with persistent IDs.
  - [x] `src/vision/merge.py`: Pure geometric containment `area(person ∩ bike) / area(person) >= 0.5`, horizontal center check, bottom edge alignment check.
  - [x] Merged representation: Output as single `two_wheeler` carrying the bike's track ID, bike bounding box (for ground wheel contact point), and accurate `rider_count` (supports single and pillion riders).
  - [x] Rider memory suppression: Suppresses flicker where a bike detection temporarily drops, preventing the rider from flashing as a pedestrian. Converted from frame count to time-based `rider_memory_s: 1.0` to be independent of camera FPS.
  - [x] Edge truncation: Marks `truncated = True` if the bounding box touches any frame margin within `truncation_margin_px`.
  - [x] Added `--save-video` feature to `tools/run_live.py` to record annotated video with burned-in boxes and `#ID` tags for live demonstration.
  - [x] Automated tests (`tests/test_merge.py`): 8/8 passing (P2-A1 through P2-A8).

### Phase 3: Calibration and Homography
- **Goal:** Tool to compute, validate, and save planar homography $H$ mapping pixels $(u, v)$ to ground world coordinates $(X, Y)$ in metres.
- **Specification vs Actual:**
  - [x] Webcam hardware & format follow-ups (Part A): Negotiated `MJPG` fourcc so the Linux UVC driver delivers native 1280x720 @ 30 FPS without downscaling to 640x480 YUYV. Identified `exposure_dynamic_framerate` as the cause of low-light frame-rate drops.
  - [x] Tracker tuning (Part A): Localized `config/bytetrack.yaml`, set `track_buffer: 60` for better occlusion recovery, and documented tracker motion-model limitations in `README.md`.
  - [x] `src/vision/calibration.py`: Pure mathematics for `compute_homography`, `pixel_to_world`, `world_to_pixel`, `reprojection_errors` (in metres and pixels), `leave_one_out_errors`, and resolution-validated `CalibrationData` JSON serialization.
  - [x] Collinearity & safety guards: SVD singularity checks enforce at least 4 non-collinear correspondence points.
  - [x] `tools/calibrate.py`: Interactive calibration GUI featuring live freeze-frame (`Space`/`f`), 4x magnifying loupe for sub-pixel clicking accuracy, undo (`u`), reset (`r`), compute $H$ (`Enter`), projected 1 m metric grid overlay, held-out validation (`v`), and JSON save (`s`).
  - [x] Grid specification: 15-point laptop grid (`data/calibration/laptop_webcam_points.csv`) and 9-point indoor RTSP phone grid (`data/calibration/phone_main_points.csv`, 1 m × 1 m at 0.5 m spacing) + 4 validation points (`data/calibration/phone_main_val_points.csv`).
  - [x] Automated tests (`tests/test_calibration.py`): 7/7 passing (P3-A1 through P3-A6 + LOO test).
  - [x] **Human Verification (Phone RTSP `phone_main`, 1920×1080):**
    - `P3-H1`: Saved `data/calibration/phone_main.json` (`camera_xy=[1.0, 0.0]`, `camera_height_m=1.47`). Mean reprojection error `0.53 cm` (max `1.10 cm`, mean LOO `1.01 cm`).
    - `P3-H2`: Held-out validation on `V0`–`V3`: mean error `0.75 cm`, max `1.03 cm`.
    - `P3-H3`: Visual metric grid aligned with physical floor tape lines.
    - `P3-H4`: Camera bump sensitivity confirmed (grid misaligns on camera movement; recalibrated afterward).

### Phase 4: Distance Estimation
- **Goal:** Compute ground position `(X, Y)` and distance `d` from camera via planar homography $H$, validate against tape measurements, and implement pinhole baseline for comparison.
- **Specification vs Actual:**
  - [x] `src/vision/geometry.py`: Pure functions `foot_point`, `box_height_px`, `is_foot_truncated`, `distance_from_camera`, `distance_to_convex_hull`, `is_in_range`, `pinhole_distance`, `estimate_focal_length_px`, and `DistanceSmoother` (EMA).
  - [x] `src/vision/pipeline.py`: `VisionPipeline.process_frame()`, `measure_objects()`, and `MeasurementCsvLogger`.
  - [x] `tools/run_live.py`: Displays `d=X.XXm`, foot-point dots, `[OOR]` / `[EDGE]` flags, top-down mini-map, and `--log-csv`.
  - [x] `tools/calibrate.py`: Added `--calibrate-focal` (`focal_px = 1247.1` stored in `phone_main.json`) and `--verify` live grid overlay mode.
  - [x] `tools/eval_distance.py`: Evaluates per-position median errors, MAE, MRE, accuracy (`1 - MRE`), range buckets, and Homography vs Pinhole comparison plots in `results/`.
  - [x] Automated tests (`tests/test_geometry.py`): 8/8 passing (`P4-A1` through `P4-A6`, `eval_distance`, and `VisionPipeline` resolution/CSV schema).
  - [x] **Human Evaluation (Person indoor `T1`–`T7`, `phone_main.json`):**
    - `P4-H1` & `P4-H2`: Homography `MAE = 0.0388 m` (`3.9 cm`), `MRE = 1.60%`, `Accuracy = 98.40%` vs Pinhole `MAE = 0.1269 m` (`12.7 cm`), `MRE = 4.82%`, `Accuracy = 95.18%`.
    - `P4-H3` & `P4-H4`: Smooth live distance updates verified; bottom-edge truncation (`truncation_margin_px: 20`) hides distance cleanly on `1080p`.
  - [ ] **Pending Outdoor Human Verification:** `P4-H5` (two-wheeler) and `P4-H6` (car).

### Phase 5: Proximity Detection
- **Goal:** Flag objects within per-class threshold distance of the camera without flicker.
- **Specification vs Actual:**
  - [x] `src/vision/proximity.py`: Pure `ProximityMonitor` state machine (`SAFE`, `TOO_CLOSE`, `OUT_OF_RANGE`, `UNKNOWN`) with per-class `threshold_m`, `hysteresis_m`, and `track_forget_s` expiration, plus `count_proximity()`.
  - [x] `src/vision/pipeline.py`: Wired `ProximityMonitor` into `measure_objects()` and `VisionPipeline.process_frame()`, and added `proximity` column to `MeasurementCsvLogger`.
  - [x] `tools/run_live.py`: Red box + `TOO CLOSE` label, yellow box + `out of range` label, red mini-map marker for `TOO_CLOSE`, and `Objs` / `TooClose` counters in HUD.
  - [x] Automated tests (`tests/test_proximity.py`): 6/6 passing (`P5-A1` through `P5-A5` + pipeline/CSV integration).
  - [x] **Pending Human Verification:** `P5-H1` (walk toward camera), `P5-H2` (stand at threshold line 10 s), `P5-H3` (two people at different distances), `P5-H4` (two-wheeler/car thresholds).

### Phase 6: Speed Estimation and 5-Level Classification
- **Goal:** Per-track ground speed from real capture timestamps, smoothed, guarded, and classified into 5 levels.
- **Specification vs Actual:**
  - [x] `src/vision/speed.py`: Pure `SpeedEstimator` (windowed linear fit over `t_capture`, `min_points`, 60% window span check, `max_plausible_mps` spike guard, `dead_zone_mps` dead zone, `track_forget_s` pruning), `classify_speed()` (person in m/s, vehicles in km/h, lower-class boundary rule), and `ClassVoter`.
  - [x] `src/vision/pipeline.py`: Wired `SpeedEstimator` into `measure_objects()` and `VisionPipeline.process_frame()`; added `speed_mps`, `speed_kmh`, `speed_class` columns to `MeasurementCsvLogger`.
  - [x] `tools/run_live.py`: Overlays `speed_kmh` and `speed_class` (or `ESTIMATING`) on bounding box labels.
  - [x] `tools/eval_speed.py`: Computes 5×5 confusion matrix, exact accuracy, within-one-class accuracy, per-class precision/recall/F1, speed MAE, and confusion matrix heatmap PNG in `results/`.
  - [x] Automated tests (`tests/test_speed.py`): 11/11 passing (`P6-A1` through `P6-A10` + pipeline/eval integration).
  - [ ] **Pending Human Verification:** `P6-H1` (person 5-level runs), `P6-H2` (`eval_speed.py` on person runs), `P6-H3` (boundary checks), `P6-H4` (radial motion), `P6-H5` (two-wheeler & car runs).

### Phase 7: Flask + WebSocket Dashboard
- **Goal:** Browser dashboard showing live annotated video, distance, proximity alerts, and speed class per object.
- **Specification vs Actual:**
  - [x] `src/vision/dashboard/app.py`: Flask + `Flask-SocketIO(async_mode="threading")`, `LatestFrameSlot` thread-safe single-slot buffer, `DashboardRunner` background pipeline + rate-limited (`max_send_fps`) JPEG/JSON emitter, `FakePipeline`, `/` and `/health` routes, plus `top_down_data`, `/api/grid`, and `/api/calibration/*` endpoints.
  - [x] `src/vision/dashboard/templates/index.html`: Plain HTML/JS dashboard with sidebar navigation, Top-Down View `<canvas>` toggle, Ground Grid toggle, Web Calibration Tool (snapshot + 4x loupe + homography compute/save), live JPEG feed, object table, proximity color badges, red `TOO_CLOSE` alert banner, FPS/connection status, and 3 s `stream_lost` detection.
  - [x] `tools/run_dashboard.py`: CLI launcher supporting `--source`, `--calibration`, `--show-grid`, `--fake`, `--host`, `--port`.
  - [x] Automated tests (`tests/test_dashboard.py`): 7/7 passing (`P7-A1` through `P7-A6` + sidebar/top-down/web-calibration API test).
  - [ ] **Not Yet Human Tested (`P7-H1`–`P7-H7`):** `P7-H1` (laptop browser), `P7-H2` (phone browser on LAN), `P7-H3` (numbers match OpenCV overlay), `P7-H4` (glass-to-glass stopwatch latency), `P7-H5` (tab close/reopen), `P7-H6` (stream lost + recovery), `P7-H7` (10-min stability).

---

## 3. Test Suite Summary

Total automated unit tests currently passing: **57 / 57**

```
tests/test_calibration.py .......
tests/test_capture.py ...
tests/test_config.py .....
tests/test_dashboard.py .......
tests/test_detector.py ..
tests/test_geometry.py ........
tests/test_merge.py ........
tests/test_proximity.py ......
tests/test_speed.py ...........
```

---

## 4. Git Origin and Remote Status

- **Configured Remote (`origin`):** `git@github.com:PRUTHVIS2/Real-Time-Camera-Based-Distance-Estimation-Proximity-Detection-and-Speed-Classification.git`
- **Current Branch:** `phase-7-web-dashboard`
- **Latest Tag:** `phase-7-done`

