"""Edge OCR runtime entrypoint: single-threaded RTSP grabber, MQTT publisher, and HTTP commissioning server."""
from __future__ import annotations

import argparse
import collections
import json
import logging
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import cv2
import numpy as np
import paho.mqtt.client as mqtt

from backends import create_backend
from contracts.validator import validate_ocr_payload
from core.pipeline import EdgeOcrPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
LOG = logging.getLogger("edge-ocr")


class SingleThreadFrameGrabber:
    """Owns cv2.VideoCapture exclusively on one thread (FFmpeg read() is not thread-safe)."""

    def __init__(self, uri: str) -> None:
        self.uri = uri
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_ts: float = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)

    def latest(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def _loop(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.uri)
            if not cap.isOpened():
                LOG.warning("Failed to open video source; retrying in %.1fs", backoff)
                self._stop.wait(backoff)
                backoff = min(backoff * 2.0, 15.0)
                continue
            backoff = 1.0
            try:
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        LOG.warning("Video stream ended/stalled; reconnecting")
                        break
                    with self._lock:
                        self._frame = frame
                        self._frame_ts = time.monotonic()
            finally:
                cap.release()


class RuntimeState:
    def __init__(self, backend_name: str, language: str, enhance: str, topic: str) -> None:
        self.lock = threading.Lock()
        self.backend_name = backend_name
        self.language = language
        self.enhance = enhance
        self.topic = topic
        self.frames_processed = 0
        self.mqtt_published = 0
        self.mqtt_rejected = 0
        self.last_timings: Dict[str, float] = {"detection": 0.0, "recognition": 0.0, "total": 0.0}
        self.events: Deque[Dict[str, Any]] = collections.deque(maxlen=50)
        self.latest_jpeg: Optional[bytes] = None
        self.started_at = time.time()


def _annotate_jpeg(bgr: np.ndarray, payload: Dict[str, Any]) -> bytes:
    vis = bgr.copy()
    h, w = vis.shape[:2]
    for item in payload.get("texts", []):
        pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in item["box"]], dtype=np.int32)
        cv2.polylines(vis, [pts], True, (0, 220, 0), 2)
        label = item.get("text") or ""
        if label:
            cv2.putText(
                vis,
                f"{label} ({item['confidence']:.2f})",
                (pts[0][0], max(18, pts[0][1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
    ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return enc.tobytes() if ok else b""


def _start_http_server(state: RuntimeState, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/healthz":
                with state.lock:
                    body = json.dumps(
                        {
                            "status": "ok",
                            "backend": state.backend_name,
                            "language": state.language,
                            "enhance": state.enhance,
                            "topic": state.topic,
                            "frames_processed": state.frames_processed,
                            "inference_time_ms": state.last_timings,
                            "mqtt": {
                                "published": state.mqtt_published,
                                "rejected": state.mqtt_rejected,
                            },
                            "uptime_s": round(time.time() - state.started_at, 1),
                        }
                    ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/events":
                with state.lock:
                    body = json.dumps(list(state.events), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/snapshot.jpg":
                with state.lock:
                    jpg = state.latest_jpeg
                if not jpg:
                    self.send_response(503)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.end_headers()
                self.wfile.write(jpg)
                return

            if self.path == "/preview.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with state.lock:
                            jpg = state.latest_jpeg
                        if jpg:
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode("ascii")
                                + b"\r\n\r\n"
                                + jpg
                                + b"\r\n"
                            )
                        time.sleep(0.2)
                except (BrokenPipeError, ConnectionResetError):
                    return

            html = (
                "<!doctype html><html><head><meta charset='utf-8'><title>Edge OCR Commissioning</title></head>"
                "<body style='font-family:sans-serif;background:#111;color:#eee;padding:16px'>"
                "<h2>Edge PP-OCRv3 Commissioning</h2>"
                "<p><a style='color:#6cf' href='/healthz'>/healthz</a> | "
                "<a style='color:#6cf' href='/events'>/events</a> | "
                "<a style='color:#6cf' href='/snapshot.jpg'>/snapshot.jpg</a></p>"
                "<img src='/preview.mjpg' style='max-width:100%;border:1px solid #333'/>"
                "</body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html)

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="Edge PP-OCRv3 shared runtime")
    parser.add_argument("--config", required=True, help="Path to config.json")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model_cfg = cfg["model"]
    source_cfg = cfg["source"]
    mqtt_cfg = cfg["mqtt"]
    http_port = int(cfg.get("http", {}).get("port", 8080))
    device_name = str(cfg.get("device_name", "edge-ocr"))
    stream_id = str(source_cfg.get("stream_id", "cam1"))
    language = str(model_cfg.get("language", "chinese"))
    enhance = str(model_cfg.get("enhance", "none"))
    fps = max(0.5, float(source_cfg.get("fps", 2.0)))

    det_size_cfg = model_cfg.get("det_input_size")
    rec_size_cfg = model_cfg.get("rec_input_size")
    det_input_size = (int(det_size_cfg[0]), int(det_size_cfg[1])) if det_size_cfg else None
    rec_input_size = (int(rec_size_cfg[0]), int(rec_size_cfg[1])) if rec_size_cfg else None

    backend = create_backend(
        model_cfg["accelerator"],
        det_input_size=det_input_size,
        rec_input_size=rec_input_size,
    )
    backend.load(model_cfg["det_path"], model_cfg["rec_path"])
    pipeline = EdgeOcrPipeline(
        backend,
        model_cfg["dict_path"],
        device=device_name,
        stream_id=stream_id,
        enhance=enhance,
        det_threshold=float(model_cfg.get("det_threshold", 0.3)),
        box_threshold=float(model_cfg.get("box_threshold", 0.5)),
        min_box_size=int(model_cfg.get("min_box_size", 3)),
        min_rec_confidence=float(model_cfg.get("min_rec_confidence", 0.25)),
        max_boxes=int(model_cfg.get("max_boxes", 10)),
    )

    topic = str(mqtt_cfg.get("topic") or f"{device_name}/ocr/{stream_id}/results")
    state = RuntimeState(backend.name, language, enhance, topic)
    http_server = _start_http_server(state, http_port)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{device_name}-{stream_id}")
    if mqtt_cfg.get("username"):
        client.username_pw_set(mqtt_cfg["username"], mqtt_cfg.get("password") or None)
    client.connect_async(mqtt_cfg.get("host", "mosquitto"), int(mqtt_cfg.get("port", 1883)), keepalive=60)
    client.loop_start()

    grabber = SingleThreadFrameGrabber(source_cfg["uri"])
    grabber.start()

    stop_ev = threading.Event()

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_ev.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    LOG.info("Edge OCR ready: backend=%s lang=%s enhance=%s topic=%s http=%d", backend.name, language, enhance, topic, http_port)
    period = 1.0 / fps
    try:
        while not stop_ev.is_set():
            loop_t0 = time.monotonic()
            frame = grabber.latest()
            if frame is not None:
                payload = pipeline.process_frame(frame)
                errs = validate_ocr_payload(payload)
                jpg = _annotate_jpeg(frame, payload)
                with state.lock:
                    state.frames_processed += 1
                    state.last_timings = payload["inference_time_ms"]
                    state.latest_jpeg = jpg
                    state.events.appendleft(payload)
                    if errs:
                        state.mqtt_rejected += 1
                    else:
                        client.publish(topic, json.dumps(payload, ensure_ascii=False), qos=0, retain=False)
                        state.mqtt_published += 1
            elapsed = time.monotonic() - loop_t0
            if elapsed < period:
                stop_ev.wait(period - elapsed)
    finally:
        grabber.stop()
        client.loop_stop()
        client.disconnect()
        http_server.shutdown()
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
