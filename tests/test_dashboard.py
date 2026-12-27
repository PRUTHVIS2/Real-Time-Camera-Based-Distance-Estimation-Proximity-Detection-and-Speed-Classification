"""Tests for web dashboard endpoints and Socket.IO frame streaming."""

from __future__ import annotations

import base64
import time

import numpy as np
import pytest

from vision.calibration import CalibrationData
from vision.capture import FrameSource
from vision.config import AppConfig, DashboardConfig
from vision.dashboard.app import FakePipeline, create_dashboard_app
from vision.pipeline import VisionPipeline


def _make_test_cfg(max_send_fps: int = 10) -> AppConfig:
    return AppConfig(
        dashboard=DashboardConfig(
            host="127.0.0.1",
            port=5000,
            max_send_fps=max_send_fps,
            jpeg_quality=60,
        )
    )


def test_p7_a1_health_and_index_routes():
    """P7-A1: GET /health returns 200 with expected JSON schema; GET / returns 200 HTML."""
    cfg = _make_test_cfg()
    app, _, runner = create_dashboard_app(cfg=cfg, fake_pipeline=FakePipeline(fps=20.0))
    client = app.test_client()

    resp_index = client.get("/")
    assert resp_index.status_code == 200
    assert b"Real-Time Distance" in resp_index.data

    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert "pipeline_running" in data
    assert "fps" in data
    assert "camera_connected" in data
    assert "stream_ok" in data

    runner.start()
    try:
        time.sleep(0.15)
        data_running = client.get("/health").get_json()
        assert data_running["pipeline_running"] is True
        assert data_running["camera_connected"] is True
    finally:
        runner.stop()


def test_p7_a2_socket_client_receives_rate_limited_frame_data():
    """P7-A2: Socket client receives frame_data at <= max_send_fps with valid schema."""
    max_fps = 10
    cfg = _make_test_cfg(max_send_fps=max_fps)
    app, socketio, runner = create_dashboard_app(cfg=cfg, fake_pipeline=FakePipeline(fps=30.0))
    client = socketio.test_client(app)
    assert client.is_connected()

    runner.start()
    try:
        time.sleep(1.0)
        received = [pkt for pkt in client.get_received() if pkt["name"] == "frame_data"]
    finally:
        runner.stop()
        client.disconnect()

    assert len(received) >= 3
    # Allow +2 margin for thread startup/timer jitter
    assert len(received) <= max_fps + 2

    payload = received[-1]["args"][0]
    assert set(payload.keys()) == {"jpeg", "t", "fps", "objects", "stream_ok"}
    assert isinstance(payload["jpeg"], str) and len(payload["jpeg"]) > 100
    raw_bytes = base64.b64decode(payload["jpeg"])
    assert raw_bytes[:2] == b"\xff\xd8"  # valid JPEG SOI marker
    assert isinstance(payload["t"], float)
    assert isinstance(payload["fps"], (int, float))
    assert isinstance(payload["objects"], list)
    assert payload["stream_ok"] is True

    obj = payload["objects"][0]
    assert set(obj.keys()) == {"id", "cls", "distance_m", "proximity", "speed_kmh", "speed_class"}


def test_p7_a3_fake_pipeline_too_close_object_carried_in_payload():
    """P7-A3: FakePipeline TOO_CLOSE object is present in emitted frame_data payload."""
    cfg = _make_test_cfg(max_send_fps=15)
    app, socketio, runner = create_dashboard_app(
        cfg=cfg,
        fake_pipeline=FakePipeline(fps=25.0, include_too_close=True),
    )
    client = socketio.test_client(app)

    runner.start()
    try:
        time.sleep(0.35)
        received = [pkt for pkt in client.get_received() if pkt["name"] == "frame_data"]
    finally:
        runner.stop()
        client.disconnect()

    assert len(received) >= 1
    objects = received[-1]["args"][0]["objects"]
    assert any(o["proximity"] == "TOO_CLOSE" for o in objects)


def test_p7_a4_no_client_connected_pipeline_keeps_running_single_slot():
    """P7-A4: With zero clients connected, pipeline keeps running and slot stays single-entry."""
    cfg = _make_test_cfg(max_send_fps=15)
    _, _, runner = create_dashboard_app(cfg=cfg, fake_pipeline=FakePipeline(fps=30.0))

    runner.start()
    try:
        time.sleep(0.35)
        count1 = runner.frames_processed
        snap1 = runner.slot.snapshot()
        time.sleep(0.25)
        count2 = runner.frames_processed
        snap2 = runner.slot.snapshot()
    finally:
        runner.stop()

    assert count1 >= 3
    assert count2 > count1
    assert snap1 is not None and snap2 is not None
    assert snap2[0] > snap1[0]  # sequence number advances while single-slot overwrites


def test_p7_a5_two_clients_both_receive_data():
    """P7-A5: Two connected SocketIO clients both receive frame_data events."""
    cfg = _make_test_cfg(max_send_fps=15)
    app, socketio, runner = create_dashboard_app(cfg=cfg, fake_pipeline=FakePipeline(fps=25.0))
    c1 = socketio.test_client(app)
    c2 = socketio.test_client(app)
    assert c1.is_connected() and c2.is_connected()

    runner.start()
    try:
        time.sleep(0.35)
        r1 = [pkt for pkt in c1.get_received() if pkt["name"] == "frame_data"]
        r2 = [pkt for pkt in c2.get_received() if pkt["name"] == "frame_data"]
    finally:
        runner.stop()
        c1.disconnect()
        c2.disconnect()

    assert len(r1) >= 1
    assert len(r2) >= 1


def test_p7_a6_pipeline_stop_emits_stream_ok_false():
    """P7-A6: Stopping the pipeline emits frame_data with stream_ok = False."""
    cfg = _make_test_cfg(max_send_fps=15)
    app, socketio, runner = create_dashboard_app(cfg=cfg, fake_pipeline=FakePipeline(fps=25.0))
    client = socketio.test_client(app)

    runner.start()
    time.sleep(0.25)
    client.get_received()  # clear initial stream_ok=True frames

    runner.stop()
    time.sleep(0.1)
    after_stop = [pkt for pkt in client.get_received() if pkt["name"] == "frame_data"]
    client.disconnect()

    assert len(after_stop) >= 1
    assert after_stop[-1]["args"][0]["stream_ok"] is False


def test_sidebar_top_down_and_web_calibration_apis(tmp_path):
    """Sidebar UI, top_down_data event, grid toggle, and web calibration endpoints work."""
    cfg = _make_test_cfg(max_send_fps=15)
    app, socketio, runner = create_dashboard_app(
        cfg=cfg, fake_pipeline=FakePipeline(fps=25.0), calibration_dir=tmp_path
    )
    http = app.test_client()
    sock = socketio.test_client(app)

    # Sidebar controls present in HTML
    html = http.get("/").data.decode("utf-8")
    assert "Top-Down View" in html
    assert "Web Calibration" in html

    # Grid toggle API
    r_grid = http.post("/api/grid", json={"show_grid": True})
    assert r_grid.status_code == 200
    assert r_grid.get_json()["show_grid"] is True
    assert runner.show_grid is True

    # Calibration status & snapshot
    r_status = http.get("/api/calibration/status")
    assert r_status.status_code == 200
    assert "camera_id" in r_status.get_json()

    r_snap = http.post("/api/calibration/snapshot")
    assert r_snap.status_code == 200
    snap = r_snap.get_json()
    assert snap["ok"] is True
    assert snap["width"] == 640 and snap["height"] == 360

    # Compute homography from 4 non-collinear points
    pix_pts = [[100.0, 300.0], [500.0, 300.0], [180.0, 180.0], [420.0, 180.0]]
    w_pts = [[0.0, 2.0], [1.0, 2.0], [0.0, 3.0], [1.0, 3.0]]
    r_comp = http.post(
        "/api/calibration/compute",
        json={"pixel_pts": pix_pts, "world_pts": w_pts, "image_width": 640, "image_height": 360},
    )
    assert r_comp.status_code == 200
    comp = r_comp.get_json()
    assert comp["ok"] is True
    assert len(comp["H"]) == 3
    assert comp["mean_error_m"] < 1e-4

    # Save calibration JSON to tmp_path
    out_json = tmp_path / "test_cam.json"
    r_save = http.post(
        "/api/calibration/save",
        json={
            "camera_id": "test_cam",
            "image_width": 640,
            "image_height": 360,
            "H": comp["H"],
            "pixel_pts": pix_pts,
            "world_pts": w_pts,
            "camera_xy": [0.5, 0.0],
            "camera_height_m": 1.5,
        },
    )
    assert r_save.status_code == 200
    assert out_json.is_file()

    # Verify top_down_data Socket.IO event is emitted
    runner.start()
    try:
        time.sleep(0.25)
        pkts = sock.get_received()
    finally:
        runner.stop()
        sock.disconnect()

    td_pkts = [p for p in pkts if p["name"] == "top_down_data"]
    assert len(td_pkts) >= 1
    assert "objects" in td_pkts[-1]["args"][0]



class _StubSource(FrameSource):
    """Delivers blank 640x360 frames until `lost` is set."""

    def __init__(self):
        self.lost = False

    def read(self):
        time.sleep(0.01)
        frame = None if self.lost else np.zeros((360, 640, 3), dtype=np.uint8)
        return frame, time.monotonic()

    def close(self):
        pass


class _NoDetections:
    def track(self, frame):
        return []


def _calib_payload(width=640, height=360, camera_id="cam"):
    return {
        "camera_id": camera_id,
        "image_width": width,
        "image_height": height,
        "H": np.eye(3).tolist(),
        "pixel_pts": [[0, 0], [1, 0], [0, 1], [1, 1]],
        "world_pts": [[0, 0], [1, 0], [0, 1], [1, 1]],
        "camera_xy": [0.5, 0.0],
        "camera_height_m": 1.5,
    }


def test_wrong_resolution_calibration_is_reported_and_fixable_from_web(tmp_path):
    """A mismatched calibration keeps video alive, shows in /health, and can be replaced."""
    pipe = VisionPipeline(
        AppConfig(), CalibrationData(**_calib_payload(1920, 1080)), detector=_NoDetections()
    )
    app, _, runner = create_dashboard_app(
        source=_StubSource(), pipeline=pipe, calibration_dir=tmp_path
    )
    http = app.test_client()
    runner.start()
    try:
        time.sleep(0.2)
        health = http.get("/health").get_json()
        assert health["pipeline_running"] is True
        assert health["status"] == "error"
        assert "size mismatch" in health["pipeline_error"]
        assert http.post("/api/calibration/snapshot").status_code == 200

        saved = http.post("/api/calibration/save", json=_calib_payload()).get_json()
        assert saved["ok"] is True and saved["active"] is True
        time.sleep(0.2)
        assert http.get("/health").get_json()["status"] == "ok"
    finally:
        runner.stop()


def test_source_without_frames_reports_stream_lost_then_recovers():
    source = _StubSource()
    _, _, runner = create_dashboard_app(source=source)
    runner.start()
    try:
        time.sleep(0.2)
        assert runner.stream_ok is True
        source.lost = True
        time.sleep(0.2)
        assert runner.stream_ok is False
        assert runner.latest_fps == 0.0
        source.lost = False
        time.sleep(0.2)
        assert runner.stream_ok is True
    finally:
        runner.stop()


@pytest.mark.parametrize("camera_id", ["../evil", "/abs/evil", "a.b", ""])
def test_calibration_save_rejects_unsafe_camera_id(tmp_path, camera_id):
    app, _, _ = create_dashboard_app(calibration_dir=tmp_path / "cal")
    resp = app.test_client().post("/api/calibration/save", json=_calib_payload(camera_id=camera_id))
    assert resp.status_code == 400
    assert list(tmp_path.rglob("*.json")) == []


def test_calibration_save_ignores_output_path_and_rejects_bad_h(tmp_path):
    app, _, _ = create_dashboard_app(calibration_dir=tmp_path / "cal")
    http = app.test_client()
    outside = tmp_path / "outside.json"
    resp = http.post("/api/calibration/save", json={**_calib_payload(), "output_path": str(outside)})
    assert resp.status_code == 200
    assert not outside.exists()
    assert (tmp_path / "cal" / "cam.json").is_file()
    assert http.post("/api/calibration/save", json={**_calib_payload(), "H": []}).status_code == 400


def test_calibration_save_keeps_focal_px_at_same_resolution_only(tmp_path):
    path = tmp_path / "cam.json"
    CalibrationData(**_calib_payload(), focal_px=1247.1).save_json(path)
    app, _, _ = create_dashboard_app(calibration_dir=tmp_path)
    http = app.test_client()
    http.post("/api/calibration/save", json=_calib_payload())
    assert CalibrationData.load_json(path).focal_px == 1247.1
    http.post("/api/calibration/save", json=_calib_payload(1280, 720))
    assert CalibrationData.load_json(path).focal_px is None
