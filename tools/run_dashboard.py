"""Launcher for the Flask + Flask-SocketIO live vision dashboard."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from vision.calibration import CalibrationData
from vision.capture import create_source
from vision.config import load_config
from vision.dashboard.app import FakePipeline, create_dashboard_app
from vision.detector import YoloDetector
from vision.pipeline import VisionPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("run_dashboard")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run live Flask + Socket.IO vision dashboard.")
    parser.add_argument("--source", type=str, default=None, help="Camera index, RTSP URL, or video path.")
    parser.add_argument("--calibration", type=str, default=None, help="Path to calibration JSON.")
    parser.add_argument("--show-grid", action="store_true", help="Overlay calibrated metric ground grid.")
    parser.add_argument("--fake", action="store_true", help="Run with FakePipeline (no camera needed).")
    parser.add_argument("--host", type=str, default=None, help="Bind host (defaults to config dashboard.host).")
    parser.add_argument("--port", type=int, default=None, help="Bind port (defaults to config dashboard.port).")
    parser.add_argument("--config", type=str, default="config/default.yaml", help="Path to default config.")
    parser.add_argument("--local-config", type=str, default="config/local.yaml", help="Path to local config.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(default_path=args.config, local_path=args.local_config)
    host = args.host if args.host is not None else cfg.dashboard.host
    port = args.port if args.port is not None else cfg.dashboard.port

    if args.fake:
        logger.info("Starting dashboard in FakePipeline mode.")
        app, socketio, runner = create_dashboard_app(
            cfg=cfg,
            fake_pipeline=FakePipeline(),
            show_grid=args.show_grid,
        )
    else:
        source_val = args.source if args.source is not None else cfg.camera.source
        cal_path = (
            Path(args.calibration)
            if args.calibration is not None
            else Path(f"data/calibration/{cfg.camera.camera_id}.json")
        )
        calib = CalibrationData.load_json(cal_path) if cal_path.is_file() else None
        if calib is None:
            logger.warning(f"Calibration not found at {cal_path}; running without ground distance.")

        source = create_source(
            source_val,
            width=cfg.camera.width,
            height=cfg.camera.height,
            fps=cfg.camera.fps,
            fourcc=cfg.camera.fourcc,
            rtsp_transport=cfg.camera.rtsp_transport,
        )
        pipeline = (
            VisionPipeline(cfg=cfg, calibration=calib, detector=YoloDetector(cfg.detector))
            if calib is not None
            else None
        )
        app, socketio, runner = create_dashboard_app(
            cfg=cfg,
            source=source,
            pipeline=pipeline,
            show_grid=args.show_grid,
        )

    runner.start()
    logger.info(f"Dashboard listening on http://{host}:{port}")
    try:
        socketio.run(app, host=host, port=port, allow_unsafe_werkzeug=True)
    except KeyboardInterrupt:
        logger.info("Dashboard interrupted.")
    finally:
        runner.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
