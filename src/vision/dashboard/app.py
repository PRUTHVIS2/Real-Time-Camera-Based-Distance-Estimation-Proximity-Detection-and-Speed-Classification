"""Flask and Flask-SocketIO dashboard application (threading mode).

Runs the vision pipeline in a dedicated background thread, publishes results to a
thread-safe single-slot buffer, and emits throttled `frame_data` Socket.IO events
at <= max_send_fps so slow browser clients never backpressure the pipeline.
"""

from __future__ import annotations

import base64
import collections
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from flask import Flask, jsonify, render_template
from flask_socketio import SocketIO

from vision.calibration import CalibrationData, world_to_pixel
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
        self._stop_event = threading.Event()
        self._pipeline_thread: threading.Thread | None = None
        self._emitter_thread: threading.Thread | None = None

        self._is_running = False
        self._camera_connected = fake_pipeline is not None
        self._stream_ok = False
        self._latest_fps = 0.0
        self._frames_processed = 0
        self._last_emitted_seq = 0
        self._emitted_stream_lost = False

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

    def _pipeline_loop(self) -> None:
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
                    # Publish stream_ok=False so clients see stream lost
                    blank = np.zeros((360, 640, 3), dtype=np.uint8)
                    self.slot.publish(blank, [], t_capture, 0.0, False)
                    time.sleep(0.05)
                    continue

                self._camera_connected = getattr(self.source, "is_connected", True)
                self._stream_ok = True
                if self.pipeline is not None:
                    measurements = self.pipeline.process_frame(frame, t_capture)
                    calib = self.pipeline.calibration
                else:
                    measurements = []
                    calib = None
            else:
                break

            now = time.perf_counter()
            dt = now - last_t
            last_t = now
            if dt > 0:
                fps_hist.append(1.0 / dt)
            self._latest_fps = sum(fps_hist) / len(fps_hist) if fps_hist else 0.0
            self._frames_processed += 1

            annotated = annotate_dashboard_frame(
                frame=frame,
                measurements=measurements,
                fps=self._latest_fps,
                calib=calib,
                show_grid=self.show_grid,
            )
            self.slot.publish(annotated, measurements, t_capture, self._latest_fps, True)

        self._is_running = False
        self._stream_ok = False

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
) -> tuple[Flask, SocketIO, DashboardRunner]:
    """Create the Flask app, SocketIO instance, and DashboardRunner."""
    app_cfg = cfg or AppConfig()
    template_dir = Path(__file__).resolve().parent / "templates"
    app = Flask(__name__, template_folder=str(template_dir))
    app.config["SECRET_KEY"] = "minor-project-dashboard"

    socketio = SocketIO(app, async_mode="threading", cors_allowed_origins="*")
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
            "status": "ok",
            "pipeline_running": runner.is_running,
            "fps": round(runner.latest_fps, 2),
            "camera_connected": runner.camera_connected,
            "stream_ok": runner.stream_ok,
        })

    return app, socketio, runner
