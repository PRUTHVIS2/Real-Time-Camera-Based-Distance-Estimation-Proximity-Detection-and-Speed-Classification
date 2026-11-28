"""Tests for web dashboard endpoints and Socket.IO frame streaming."""

from __future__ import annotations

import base64
import time

from vision.config import AppConfig, DashboardConfig
from vision.dashboard.app import FakePipeline, create_dashboard_app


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
    app, socketio, runner = create_dashboard_app(cfg=cfg, fake_pipeline=FakePipeline(fps=25.0))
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
    out_json = tmp_path / "web_calib.json"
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
            "output_path": str(out_json),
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

