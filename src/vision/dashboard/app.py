"""Flask and Flask-SocketIO dashboard application (threading mode).

Runs the vision pipeline in a dedicated background thread, publishes results to a
thread-safe single-slot buffer, and emits throttled `frame_data` Socket.IO events
at <= max_send_fps so slow browser clients never backpressure the pipeline.
"""

from __future__ import annotations

import base64
import collections
import csv
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO

from vision.calibration import (
    CalibrationData,
    compute_homography,
    existing_focal_px,
    leave_one_out_errors,
    reprojection_errors,
    world_to_pixel,
)
from vision.capture import FrameSource
from vision.config import AppConfig
from vision.pipeline import VisionPipeline
from vision.proximity import STATE_OUT_OF_RANGE, STATE_TOO_CLOSE, count_proximity
from vision.types import Measurement, TrackedObject

logger = logging.getLogger(__name__)

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "person": (0, 255, 0),
    "two_wheeler": (255, 255, 0),
    "car": (0, 200, 255),
}
DEFAULT_COLOR: tuple[int, int, int] = (200, 200, 200)

# camera_id becomes a file name, so path separators and dots are not allowed
CAMERA_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+")


class LatestFrameSlot:
    """Thread-safe single-slot buffer holding only the most recent pipeline result."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq: int = 0
        self._data: tuple[int, np.ndarray, list[Measurement], float, float, bool] | None = None

    def publish(
        self,
        frame: np.ndarray,
        measurements: Sequence[Measurement],
        t: float,
        fps: float,
        stream_ok: bool,
    ) -> int:
        with self._lock:
            self._seq += 1
            self._data = (
                self._seq,
                frame.copy(),
                list(measurements),
                float(t),
                float(fps),
                bool(stream_ok),
            )
            return self._seq

    def snapshot(self) -> tuple[int, np.ndarray, list[Measurement], float, float, bool] | None:
        with self._lock:
            if self._data is None:
                return None
            seq, frame, meas, t, fps, stream_ok = self._data
            return seq, frame.copy(), list(meas), t, fps, stream_ok


def serialize_measurements(measurements: Sequence[Measurement]) -> list[dict[str, Any]]:
    """Serialize Measurement objects into JSON-safe dicts for Socket.IO emission."""
    out: list[dict[str, Any]] = []
    for m in measurements:
        out.append({
            "id": m.obj.track_id,
            "cls": m.obj.cls,
            "distance_m": round(m.distance_m, 3) if m.distance_m is not None else None,
            "proximity": m.proximity,
            "speed_kmh": round(m.speed_kmh, 2) if m.speed_kmh is not None else None,
            "speed_class": m.speed_class,
        })
    return out


def annotate_dashboard_frame(
    frame: np.ndarray,
    measurements: Sequence[Measurement],
    fps: float,
    calib: CalibrationData | None = None,
    show_grid: bool = False,
) -> np.ndarray:
    """Render bounding boxes, foot points, distance, proximity, and speed onto a copy of frame."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    if calib is not None and show_grid:
        H = calib.homography
        x_lines = sorted({pt[0] for pt in calib.world_pts})
        y_lines = sorted({pt[1] for pt in calib.world_pts})
        for x in x_lines:
            pts = []
            for y in np.linspace(min(y_lines), max(y_lines), 25):
                try:
                    u, v = world_to_pixel(H, (x, y))
                    if 0 <= u < w and 0 <= v < h:
                        pts.append((int(round(u)), int(round(v))))
                except ValueError:
                    pass
            for a, b in zip(pts, pts[1:]):
                cv2.line(vis, a, b, (0, 220, 220), 1, cv2.LINE_AA)
        for y in y_lines:
            pts = []
            for x in np.linspace(min(x_lines), max(x_lines), 25):
                try:
                    u, v = world_to_pixel(H, (x, y))
                    if 0 <= u < w and 0 <= v < h:
                        pts.append((int(round(u)), int(round(v))))
                except ValueError:
                    pass
            for a, b in zip(pts, pts[1:]):
                cv2.line(vis, a, b, (0, 220, 220), 1, cv2.LINE_AA)

    for m in measurements:
        obj = m.obj
        x1, y1, x2, y2 = (int(v) for v in obj.box_xyxy)
        color = CLASS_COLORS.get(obj.cls, DEFAULT_COLOR)
        text_color = (0, 0, 0)
        if m.proximity == STATE_TOO_CLOSE:
            color = (0, 0, 255)
            text_color = (255, 255, 255)
        elif m.proximity == STATE_OUT_OF_RANGE or (m.distance_m is not None and not m.in_range):
            color = (0, 200, 200)

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        if m.distance_m is not None:
            fx, fy = int(round(m.foot_px[0])), int(round(m.foot_px[1]))
            cv2.circle(vis, (fx, fy), 5, (0, 0, 255), -1)
            cv2.circle(vis, (fx, fy), 7, (255, 255, 255), 1)

        label_parts = [f"#{obj.track_id} {obj.cls}"]
        if m.distance_m is not None:
            label_parts.append(f"d={m.distance_m:.2f}m")
            if m.speed_kmh is not None and m.speed_class is not None:
                label_parts.append(f"{m.speed_kmh:.1f}km/h {m.speed_class}")
            elif m.speed_class == "ESTIMATING":
                label_parts.append("ESTIMATING")
            if m.proximity == STATE_TOO_CLOSE:
                label_parts.append("TOO CLOSE")
            elif m.proximity == STATE_OUT_OF_RANGE or not m.in_range:
                label_parts.append("out of range")
        else:
            label_parts.append("[EDGE]")
        label = " ".join(label_parts)

        (txt_w, txt_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (x1, max(0, y1 - txt_h - 6)), (x1 + txt_w + 4, y1), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 2, max(txt_h + 2, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            text_color,
            1,
            cv2.LINE_AA,
        )

    total, too_close = count_proximity(measurements)
    hud = f"FPS: {fps:.1f} | Objs: {total} | TooClose: {too_close}"
    cv2.putText(vis, hud, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
    return vis


class FakePipeline:
    """Synthetic pipeline emitting animated objects for camera-free dashboard testing."""

    def __init__(
        self,
        width: int = 640,
        height: int = 360,
        fps: float = 20.0,
        include_too_close: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.include_too_close = include_too_close
        self._step = 0
        self._t0 = time.monotonic()

    def next_step(self) -> tuple[np.ndarray, list[Measurement], float]:
        """Generate one synthetic BGR frame, list of Measurements, and monotonic timestamp."""
        time.sleep(1.0 / max(1.0, self.fps))
        self._step += 1
        t = self._t0 + self._step / max(1.0, self.fps)

        frame = np.full((self.height, self.width, 3), 35, dtype=np.uint8)
        cv2.line(frame, (0, self.height // 2), (self.width, self.height // 2), (70, 70, 70), 1)

        # Animated horizontal offset for visual motion
        offset = int((self._step * 6) % max(1, self.width - 140))

        person_dist = 2.2 if self.include_too_close else 4.2
        person_prox = STATE_TOO_CLOSE if self.include_too_close else "SAFE"
        p_box = (float(40 + offset), 120.0, float(100 + offset), 300.0)
        p_obj = TrackedObject(
            track_id=1,
            cls="person",
            box_xyxy=p_box,
            conf=0.92,
            rider_count=0,
            truncated=False,
            t=t,
        )
        m_person = Measurement(
            obj=p_obj,
            foot_px=((p_box[0] + p_box[2]) * 0.5, p_box[3]),
            world_xy=(0.5, person_dist),
            distance_m=person_dist,
            in_range=True,
            proximity=person_prox,
            speed_mps=1.4,
            speed_kmh=5.04,
            speed_class="MODERATE",
        )

        c_box = (float(self.width - 180), 90.0, float(self.width - 50), 210.0)
        c_obj = TrackedObject(
            track_id=2,
            cls="car",
            box_xyxy=c_box,
            conf=0.88,
            rider_count=0,
            truncated=False,
            t=t,
        )
        m_car = Measurement(
            obj=c_obj,
            foot_px=((c_box[0] + c_box[2]) * 0.5, c_box[3]),
            world_xy=(1.5, 10.5),
            distance_m=10.5,
            in_range=True,
            proximity="SAFE",
            speed_mps=10.0,
            speed_kmh=36.0,
            speed_class="MODERATE",
        )

        return frame, [m_person, m_car], t


class DashboardRunner:
    """Coordinates background pipeline execution and rate-limited Socket.IO emission."""

    def __init__(
        self,
        cfg: AppConfig,
        socketio: SocketIO,
        source: FrameSource | None = None,
        pipeline: VisionPipeline | None = None,
        fake_pipeline: FakePipeline | None = None,
        show_grid: bool = False,
    ) -> None:
        self.cfg = cfg
        self.socketio = socketio
        self.source = source
        self.pipeline = pipeline
        self.fake_pipeline = fake_pipeline
        self.show_grid = show_grid

        self.slot = LatestFrameSlot()
        self._raw_lock = threading.Lock()
        self._latest_raw_frame: np.ndarray | None = None
        self._stop_event = threading.Event()
        self._pipeline_thread: threading.Thread | None = None
        self._emitter_thread: threading.Thread | None = None

        self._is_running = False
        self._camera_connected = fake_pipeline is not None
        self._stream_ok = False
        self._latest_fps = 0.0
        self._pipeline_error: str | None = None
        self._frames_processed = 0
        self._last_emitted_seq = 0
        self._emitted_stream_lost = False

    def get_raw_frame(self) -> np.ndarray | None:
        """Return a copy of the latest unannotated BGR frame, if available."""
        with self._raw_lock:
            return self._latest_raw_frame.copy() if self._latest_raw_frame is not None else None

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def camera_connected(self) -> bool:
        return self._camera_connected

    @property
    def stream_ok(self) -> bool:
        return self._stream_ok

    @property
    def latest_fps(self) -> float:
        return self._latest_fps

    @property
    def pipeline_error(self) -> str | None:
        """Message of the current frame-processing failure, or None when healthy."""
        return self._pipeline_error

    @property
    def frames_processed(self) -> int:
        return self._frames_processed

    def start(self) -> None:
        """Start background pipeline and Socket.IO emitter threads."""
        if self._is_running:
            return
        self._stop_event.clear()
        self._is_running = True
        self._emitted_stream_lost = False

        self._pipeline_thread = threading.Thread(
            target=self._pipeline_loop, name="DashboardPipeline", daemon=True
        )
        self._emitter_thread = threading.Thread(
            target=self._emitter_loop, name="DashboardEmitter", daemon=True
        )
        self._pipeline_thread.start()
        self._emitter_thread.start()
        logger.info("DashboardRunner started.")

    def stop(self) -> None:
        """Stop pipeline and emitter threads, emitting a final stream_ok=False notification."""
        if not self._is_running and self._stop_event.is_set():
            return
        self._stop_event.set()
        self._is_running = False
        self._stream_ok = False
        self._camera_connected = False

        if self._pipeline_thread is not None and self._pipeline_thread.is_alive():
            self._pipeline_thread.join(timeout=3.0)
        if self._emitter_thread is not None and self._emitter_thread.is_alive():
            self._emitter_thread.join(timeout=3.0)

        if not self._emitted_stream_lost:
            self._emit_stream_lost()

        if self.source is not None:
            self.source.close()
        logger.info("DashboardRunner stopped.")

    def _emit_stream_lost(self) -> None:
        self._emitted_stream_lost = True
        self.socketio.emit(
            "frame_data",
            {
                "jpeg": "",
                "t": time.monotonic(),
                "fps": round(self._latest_fps, 2),
                "objects": [],
                "stream_ok": False,
            },
        )

    def _process_frame(
        self, frame: np.ndarray, t_capture: float
    ) -> tuple[list[Measurement], CalibrationData | None]:
        """Run the vision pipeline; on failure record the error and return no measurements.

        The loop must survive failures (e.g. a calibration for another resolution) so the
        video and the web calibration tool stay usable to fix them.
        """
        if self.pipeline is None:
            return [], None
        try:
            measurements = self.pipeline.process_frame(frame, t_capture)
        except Exception as exc:
            message = str(exc) or type(exc).__name__
            if message != self._pipeline_error:
                logger.exception("Frame processing failed; showing video without measurements.")
            self._pipeline_error = message
            return [], None
        self._pipeline_error = None
        return measurements, self.pipeline.calibration

    def _pipeline_loop(self) -> None:
        try:
            self._run_pipeline_loop()
        finally:
            self._is_running = False
            self._stream_ok = False

    def _run_pipeline_loop(self) -> None:
        fps_hist: collections.deque[float] = collections.deque(maxlen=30)
        last_t = time.perf_counter()

        while not self._stop_event.is_set():
            if self.fake_pipeline is not None:
                frame, measurements, t_capture = self.fake_pipeline.next_step()
                self._camera_connected = True
                self._stream_ok = True
                calib = None
            elif self.source is not None:
                frame, t_capture = self.source.read()
                if frame is None:
                    self._camera_connected = getattr(self.source, "is_connected", False)
                    self._stream_ok = False
                    self._latest_fps = 0.0
                    fps_hist.clear()
                    # Publish stream_ok=False so clients see stream lost
                    blank = np.zeros((360, 640, 3), dtype=np.uint8)
                    self.slot.publish(blank, [], t_capture, 0.0, False)
                    time.sleep(0.05)
                    continue

                self._camera_connected = getattr(self.source, "is_connected", True)
                self._stream_ok = True
                measurements, calib = self._process_frame(frame, t_capture)
            else:
                break

            now = time.perf_counter()
            dt = now - last_t
            last_t = now
            if dt > 0:
                fps_hist.append(1.0 / dt)
            self._latest_fps = sum(fps_hist) / len(fps_hist) if fps_hist else 0.0
            self._frames_processed += 1

            with self._raw_lock:
                self._latest_raw_frame = frame.copy()

            annotated = annotate_dashboard_frame(
                frame=frame,
                measurements=measurements,
                fps=self._latest_fps,
                calib=calib,
                show_grid=self.show_grid,
            )
            if self._pipeline_error is not None:
                cv2.putText(
                    annotated,
                    f"ERROR: {self._pipeline_error}",
                    (12, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            self.slot.publish(annotated, measurements, t_capture, self._latest_fps, True)

    def _emitter_loop(self) -> None:
        min_interval = 1.0 / max(1, self.cfg.dashboard.max_send_fps)
        jpeg_quality = int(self.cfg.dashboard.jpeg_quality)

        while not self._stop_event.is_set():
            t_start = time.monotonic()
            snap = self.slot.snapshot()
            if snap is not None:
                seq, frame, measurements, t, fps, stream_ok = snap
                if seq != self._last_emitted_seq:
                    self._last_emitted_seq = seq
                    ok, buf = cv2.imencode(
                        ".jpg",
                        frame,
                        [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
                    )
                    b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""
                    payload = {
                        "jpeg": b64,
                        "t": t,
                        "fps": round(fps, 2),
                        "objects": serialize_measurements(measurements),
                        "stream_ok": bool(stream_ok),
                    }
                    self.socketio.emit("frame_data", payload)
                    calib = self.pipeline.calibration if self.pipeline is not None else None
                    self.socketio.emit(
                        "top_down_data",
                        {
                            "camera_xy": calib.camera_xy if calib is not None else [1.0, 0.0],
                            "world_pts": calib.world_pts if calib is not None else [],
                            "max_range_m": self.cfg.geometry.max_range_m,
                            "objects": [
                                {
                                    "id": m.obj.track_id,
                                    "cls": m.obj.cls,
                                    "world_xy": (
                                        [round(m.world_xy[0], 3), round(m.world_xy[1], 3)]
                                        if m.world_xy is not None
                                        else None
                                    ),
                                    "distance_m": round(m.distance_m, 3) if m.distance_m is not None else None,
                                    "in_range": bool(m.in_range),
                                    "proximity": m.proximity,
                                }
                                for m in measurements
                            ],
                        },
                    )
                    if not stream_ok:
                        self._emitted_stream_lost = True
                    else:
                        self._emitted_stream_lost = False

            elapsed = time.monotonic() - t_start
            sleep_for = min_interval - elapsed
            if sleep_for > 0:
                self._stop_event.wait(sleep_for)


def create_dashboard_app(
    cfg: AppConfig | None = None,
    source: FrameSource | None = None,
    pipeline: VisionPipeline | None = None,
    fake_pipeline: FakePipeline | None = None,
    show_grid: bool = False,
    calibration_dir: str | Path = "data/calibration",
) -> tuple[Flask, SocketIO, DashboardRunner]:
    """Create the Flask app, SocketIO instance, and DashboardRunner."""
    app_cfg = cfg or AppConfig()
    template_dir = Path(__file__).resolve().parent / "templates"
    app = Flask(__name__, template_folder=str(template_dir))
    app.config["SECRET_KEY"] = "minor-project-dashboard"

    socketio = SocketIO(app, async_mode="threading")
    runner = DashboardRunner(
        cfg=app_cfg,
        socketio=socketio,
        source=source,
        pipeline=pipeline,
        fake_pipeline=fake_pipeline,
        show_grid=show_grid,
    )

    @app.route("/")
    def index():
        return render_template(
            "index.html",
            max_send_fps=app_cfg.dashboard.max_send_fps,
            thresholds=app_cfg.proximity.threshold_m,
        )

    @app.route("/health")
    def health():
        return jsonify({
            "status": "ok" if runner.pipeline_error is None else "error",
            "pipeline_error": runner.pipeline_error,
            "pipeline_running": runner.is_running,
            "fps": round(runner.latest_fps, 2),
            "camera_connected": runner.camera_connected,
            "stream_ok": runner.stream_ok,
        })

    @app.route("/api/grid", methods=["POST"])
    def toggle_grid():
        body = request.get_json(silent=True) or {}
        if "show_grid" in body:
            runner.show_grid = bool(body["show_grid"])
        else:
            runner.show_grid = not runner.show_grid
        return jsonify({"show_grid": runner.show_grid})

    @app.route("/api/calibration/status")
    def calibration_status():
        calib = runner.pipeline.calibration if runner.pipeline is not None else None
        cam_id = calib.camera_id if calib is not None else app_cfg.camera.camera_id
        points_csv = Path(calibration_dir) / f"{cam_id}_points.csv"
        default_points: list[dict[str, Any]] = []
        if points_csv.is_file():
            with open(points_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    default_points.append({
                        "label": row["label"].strip(),
                        "X": float(row["X"]),
                        "Y": float(row["Y"]),
                    })
        return jsonify({
            "has_calibration": calib is not None,
            "camera_id": cam_id,
            "image_width": calib.image_width if calib is not None else app_cfg.camera.width,
            "image_height": calib.image_height if calib is not None else app_cfg.camera.height,
            "camera_xy": calib.camera_xy if calib is not None else [1.0, 0.0],
            "camera_height_m": calib.camera_height_m if calib is not None else 1.5,
            "world_pts": calib.world_pts if calib is not None else [],
            "max_range_m": app_cfg.geometry.max_range_m,
            "default_points": default_points,
        })

    @app.route("/api/calibration/snapshot", methods=["POST"])
    def calibration_snapshot():
        frame = runner.get_raw_frame()
        if frame is None and runner.fake_pipeline is not None:
            frame, _, _ = runner.fake_pipeline.next_step()
        if frame is None:
            return jsonify({"ok": False, "error": "No frame available from camera yet."}), 503

        h, w = frame.shape[:2]
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return jsonify({"ok": False, "error": "Failed to encode snapshot JPEG."}), 500
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return jsonify({"ok": True, "jpeg": b64, "width": w, "height": h})

    @app.route("/api/calibration/compute", methods=["POST"])
    def calibration_compute():
        body = request.get_json(silent=True) or {}
        pixel_pts = body.get("pixel_pts", [])
        world_pts = body.get("world_pts", [])
        width = int(body.get("image_width", app_cfg.camera.width))
        height = int(body.get("image_height", app_cfg.camera.height))

        try:
            H = compute_homography(pixel_pts, world_pts)
            stats = reprojection_errors(H, pixel_pts, world_pts)
            loo = leave_one_out_errors(pixel_pts, world_pts) if len(pixel_pts) >= 5 else None
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

        # Project metric grid lines matching the calibrated world_pts coordinates
        x_lines = sorted({float(p[0]) for p in world_pts})
        y_lines = sorted({float(p[1]) for p in world_pts})
        x_lo, x_hi = min(x_lines), max(x_lines)
        y_lo, y_hi = min(y_lines), max(y_lines)
        grid_lines: list[list[list[float]]] = []

        for x in x_lines:
            line = []
            for y in np.linspace(y_lo, y_hi, 25):
                try:
                    u, v = world_to_pixel(H, (x, float(y)))
                    if 0 <= u < width and 0 <= v < height:
                        line.append([round(u, 1), round(v, 1)])
                except ValueError:
                    pass
            if len(line) >= 2:
                grid_lines.append(line)

        for y in y_lines:
            line = []
            for x in np.linspace(x_lo, x_hi, 25):
                try:
                    u, v = world_to_pixel(H, (float(x), y))
                    if 0 <= u < width and 0 <= v < height:
                        line.append([round(u, 1), round(v, 1)])
                except ValueError:
                    pass
            if len(line) >= 2:
                grid_lines.append(line)

        return jsonify({
            "ok": True,
            "H": H.tolist(),
            "mean_error_m": stats["mean_error_m"],
            "max_error_m": stats["max_error_m"],
            "mean_error_px": stats["mean_error_px"],
            "errors_m": stats["errors_m"],
            "mean_loo_error_m": loo["mean_loo_error_m"] if loo is not None else None,
            "grid_lines": grid_lines,
        })

    @app.route("/api/calibration/save", methods=["POST"])
    def calibration_save():
        body = request.get_json(silent=True) or {}
        camera_id = str(body.get("camera_id", app_cfg.camera.camera_id)).strip()
        if not CAMERA_ID_PATTERN.fullmatch(camera_id):
            return jsonify({
                "ok": False,
                "error": "camera_id may only contain letters, digits, '-' and '_'",
            }), 400
        out_path = Path(calibration_dir) / f"{camera_id}.json"

        try:
            H = np.asarray(body["H"], dtype=np.float64)
            if H.shape != (3, 3) or not np.all(np.isfinite(H)):
                raise ValueError("H must be a finite 3x3 matrix")
            width, height = int(body["image_width"]), int(body["image_height"])
            calib_data = CalibrationData(
                camera_id=camera_id,
                image_width=width,
                image_height=height,
                H=H.tolist(),
                pixel_pts=body["pixel_pts"],
                world_pts=body["world_pts"],
                camera_xy=[float(body["camera_xy"][0]), float(body["camera_xy"][1])],
                camera_height_m=float(body["camera_height_m"]),
                focal_px=existing_focal_px(out_path, width, height),
                notes=str(body.get("notes", "Calibrated via Web Dashboard")),
            )
        except Exception as exc:
            return jsonify({"ok": False, "error": f"Invalid calibration payload: {exc}"}), 400

        calib_data.save_json(out_path)

        # Hot-reload into active pipeline if present
        if runner.pipeline is not None:
            runner.pipeline._calibration = calib_data
            runner.pipeline._resolution_verified = False

        return jsonify({
            "ok": True,
            "path": str(out_path),
            "camera_id": camera_id,
            "active": runner.pipeline is not None,
        })

    return app, socketio, runner
