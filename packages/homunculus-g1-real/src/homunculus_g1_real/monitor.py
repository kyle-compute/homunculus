"""Read-only G1 EDU web monitor with live RGB-D depth map and 3D click-to-measure.

Bind to `--host 0.0.0.0` (default) to view from any device on the local network, or `--host 127.0.0.1`
for loopback-only access. All motion commands still go through the `homunculus` CLI.
"""

import argparse
import io
import json
import math
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from homunculus.client import ClientError, RobotClient, TargetStore
from homunculus.kinematics import unproject
from homunculus.models import CameraImage, FrameTransform, RobotError

from .head_camera import MISSING_USB, head_usb_connected


def colorize_depth_png(depth_m: np.ndarray, *, min_m: float = 0.2, max_m: float = 4.0) -> bytes:
    """Render a float32 metric depth array into a false-color RGB PNG (invalid pixels dark slate)."""
    arr = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(arr) & (arr > 0.0)
    norm = np.zeros_like(arr, dtype=np.float32)
    span = max(max_m - min_m, 1e-3)
    norm[valid] = np.clip((arr[valid] - min_m) / span, 0.0, 1.0)
    # Near = warm amber/red, mid = cyan/green, far = deep indigo (inverted Jet-like perceptual ramp).
    t = 1.0 - norm
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    rgb = np.empty((*arr.shape, 3), dtype=np.uint8)
    rgb[..., 0] = np.where(valid, (r * 255).astype(np.uint8), 24)
    rgb[..., 1] = np.where(valid, (g * 255).astype(np.uint8), 30)
    rgb[..., 2] = np.where(valid, (b * 255).astype(np.uint8), 36)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def sample_depth_pixel(depth_m: np.ndarray, u: float, v: float) -> float | None:
    """Sample metric depth at (u, v) with a 3x3 valid-pixel median fallback for stereo holes."""
    height, width = depth_m.shape
    iu = round(u)
    iv = round(v)
    if not (0 <= iu < width and 0 <= iv < height):
        return None
    val = float(depth_m[iv, iu])
    if math.isfinite(val) and val > 0.0:
        return val
    patch = depth_m[max(0, iv - 1) : min(height, iv + 2), max(0, iu - 1) : min(width, iu + 2)]
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    return float(np.median(valid)) if valid.size else None


class CaptureCache:
    """Thread-safe cache of the latest synchronized RGB + aligned metric depth observation."""

    def __init__(self, record_dir: Path | None = None) -> None:
        self.lock = threading.Lock()
        self.capture_lock = threading.Lock()
        self.rgb_bytes: bytes | None = None
        self.rgb_mime: str = "image/jpeg"
        self.rgb_meta: CameraImage | None = None
        self.depth_m: np.ndarray | None = None
        self.depth_png: bytes | None = None
        self.transforms: list[FrameTransform] = []
        self.last_info: dict | None = None
        self.record_dir = record_dir
        self.frames_recorded = 0
        self.telemetry_recorded = 0
        if record_dir is not None:
            (record_dir / "frames").mkdir(parents=True, exist_ok=True)

    def record_telemetry(self, sample_payload: dict) -> None:
        if self.record_dir is None:
            return
        line = json.dumps({"wall_time_s": time.time(), **sample_payload}) + "\n"
        with self.lock:
            with (self.record_dir / "telemetry.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(line)
            self.telemetry_recorded += 1

    def capture_from(self, robot: RobotClient) -> dict:
        with self.capture_lock:
            obs = robot.observe(["head"])
            rgb_handle = next((f for f in obs.images if f.sensor == "head" and f.kind == "rgb"), None)
            if rgb_handle is None:
                raise RobotError("backend_error", "head camera returned no RGB frame")
            rgb_bytes = robot.image(rgb_handle.handle)
            depth_handle = next((f for f in obs.images if f.sensor == "head" and f.kind == "depth"), None)
            raw_depth = None
            depth_arr = None
            depth_png = None
            min_m = max_m = None
            if depth_handle is not None:
                raw_depth = robot.image(depth_handle.handle)
                depth_arr = np.load(io.BytesIO(raw_depth), allow_pickle=False)
                valid = depth_arr[np.isfinite(depth_arr) & (depth_arr > 0.0)]
                if valid.size:
                    min_m = round(float(valid.min()), 3)
                    max_m = round(float(valid.max()), 3)
                depth_png = colorize_depth_png(depth_arr)
            info = {
                "width": rgb_handle.width,
                "height": rgb_handle.height,
                "has_depth": depth_arr is not None,
                "calibration": rgb_handle.calibration,
                "focal_px": rgb_handle.focal_px,
                "principal_px": rgb_handle.principal_px,
                "min_m": min_m,
                "max_m": max_m,
                "capture_time_ns": rgb_handle.capture_time_ns,
            }
            with self.lock:
                self.rgb_bytes = rgb_bytes
                self.rgb_mime = rgb_handle.media_type
                self.rgb_meta = rgb_handle
                self.depth_m = depth_arr
                self.depth_png = depth_png
                self.transforms = list(obs.transforms)
                self.last_info = info
                if self.record_dir is not None:
                    idx = self.frames_recorded
                    self.frames_recorded += 1
                    frames_dir = self.record_dir / "frames"
                    rgb_name = f"frame_{idx:06d}.jpg"
                    (frames_dir / rgb_name).write_bytes(rgb_bytes)
                    depth_name = None
                    depth_vis_name = None
                    if raw_depth is not None and depth_png is not None:
                        depth_name = f"frame_{idx:06d}_depth.npy"
                        depth_vis_name = f"frame_{idx:06d}_depth.png"
                        (frames_dir / depth_name).write_bytes(raw_depth)
                        (frames_dir / depth_vis_name).write_bytes(depth_png)
                    entry = {
                        "index": idx,
                        "wall_time_s": time.time(),
                        "rgb": rgb_name,
                        "depth_npy": depth_name,
                        "depth_png": depth_vis_name,
                        "camera_image": rgb_handle.model_dump(mode="json"),
                        "transforms": [t.model_dump(mode="json") for t in obs.transforms],
                        "min_m": min_m,
                        "max_m": max_m,
                    }
                    with (frames_dir / "index.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(entry) + "\n")
            return info

    def query_point(self, u: float, v: float) -> dict:
        with self.lock:
            meta = self.rgb_meta
            depth_arr = self.depth_m
            transforms = list(self.transforms)
        if meta is None or depth_arr is None:
            raise RobotError("invalid_request", "no depth frame captured yet")
        z = sample_depth_pixel(depth_arr, u, v)
        if z is None:
            raise RobotError("invalid_request", f"no valid depth at pixel ({u:.0f}, {v:.0f})")
        result: dict = {"u": round(u, 1), "v": round(v, 1), "depth_m": round(z, 4)}
        if meta.calibration != "uncalibrated" and meta.camera_pose is not None:
            base_pt = unproject([u, v], meta, depth_m=z, transforms=transforms, out_frame=meta.camera_pose.frame_id)
            result["base_heading_m"] = [round(c, 4) for c in base_pt]
            try:
                world_pt = unproject([u, v], meta, depth_m=z, transforms=transforms, out_frame="world")
                result["world_m"] = [round(c, 4) for c in world_pt]
            except RobotError:
                pass
        return result


def _lan_ip() -> str:
    for probe in ("10.10.10.170", "8.8.8.8"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((probe, 80))
                ip = s.getsockname()[0]
                if ip and not ip.startswith("127."):
                    return ip
        except OSError:
            continue
    return "127.0.0.1"


def create_handler(robot: RobotClient, page: bytes, cache: CaptureCache, state_robot: RobotClient | None = None):
    state_robot = state_robot or robot

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path == "/":
                    self.reply(200, "text/html; charset=utf-8", page)
                elif path == "/state":
                    obs = state_robot.observe()
                    sample = obs.samples["base"]
                    self.reply(
                        200,
                        "application/json",
                        json.dumps(
                            {
                                "valid": sample.valid,
                                "time_ns": sample.capture_time_ns,
                                "head_usb_connected": head_usb_connected(),
                                "recording": cache.record_dir is not None,
                                "frames_recorded": cache.frames_recorded,
                                "telemetry_recorded": cache.telemetry_recorded,
                                **sample.values,
                            }
                        ).encode(),
                    )
                elif path == "/capture":
                    if head_usb_connected() is False:
                        self.reply(503, "text/plain; charset=utf-8", MISSING_USB.encode())
                        return
                    qs = parse_qs(parsed.query)
                    want_fresh = qs.get("fresh", ["0"])[0] == "1"
                    with cache.lock:
                        cached_info = cache.last_info
                    if cached_info is not None and cache.record_dir is not None and not want_fresh:
                        info = cached_info
                    else:
                        info = cache.capture_from(robot)
                    self.reply(200, "application/json", json.dumps(info).encode())
                elif path == "/head.jpg":
                    if head_usb_connected() is False:
                        self.reply(503, "text/plain; charset=utf-8", MISSING_USB.encode())
                        return
                    with cache.lock:
                        rgb_bytes, rgb_mime = cache.rgb_bytes, cache.rgb_mime
                    if rgb_bytes is None:
                        cache.capture_from(robot)
                        with cache.lock:
                            rgb_bytes, rgb_mime = cache.rgb_bytes, cache.rgb_mime
                    self.reply(200, rgb_mime, rgb_bytes or b"")
                elif path == "/depth.png":
                    with cache.lock:
                        depth_png = cache.depth_png
                    if depth_png is None:
                        self.reply(404, "text/plain; charset=utf-8", b"No depth map captured yet")
                        return
                    self.reply(200, "image/png", depth_png)
                elif path == "/point":
                    qs = parse_qs(parsed.query)
                    u = float(qs["u"][0])
                    v = float(qs["v"][0])
                    self.reply(200, "application/json", json.dumps(cache.query_point(u, v)).encode())
                else:
                    self.send_error(404)
            except (ClientError, RobotError, KeyError, ValueError) as error:
                self.reply(503, "text/plain; charset=utf-8", str(error).encode())

        def reply(self, code, mime, data):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args):
            pass  # The browser polls several times per second.

    return Handler


def _start_recorder_threads(target, cache: CaptureCache, stop: threading.Event) -> list[threading.Thread]:
    def telemetry_loop():
        with RobotClient(target, retries=0) as client:
            while not stop.is_set():
                try:
                    obs = client.observe()
                    sample = obs.samples["base"]
                    cache.record_telemetry(
                        {
                            "valid": sample.valid,
                            "time_ns": sample.capture_time_ns,
                            "transforms": [t.model_dump(mode="json") for t in obs.transforms],
                            **sample.values,
                        }
                    )
                except Exception:
                    pass
                stop.wait(0.1)

    def video_loop():
        with RobotClient(target, retries=0, timeout_s=20.0) as client:
            while not stop.is_set():
                try:
                    if head_usb_connected() is not False:
                        cache.capture_from(client)
                except Exception:
                    pass
                stop.wait(0.2)

    threads = [
        threading.Thread(target=telemetry_loop, name="g1-rec-telemetry", daemon=True),
        threading.Thread(target=video_loop, name="g1-rec-rgbd", daemon=True),
    ]
    for t in threads:
        t.start()
    return threads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default 0.0.0.0 for LAN access)")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--target", default=os.environ.get("HOMUNCULUS_TARGET") or "g1-edu")
    parser.add_argument("--record-dir", type=Path, default=None, help="Directory to record RGB-D frames and telemetry")
    args = parser.parse_args()
    target = TargetStore().targets[args.target]
    page = Path(__file__).with_name("monitor.html").read_bytes()
    cache = CaptureCache(record_dir=args.record_dir)
    stop = threading.Event()
    # Telemetry polls use a short timeout so an unreachable robot answers 503 quickly instead of hanging.
    with (
        RobotClient(target, retries=0, timeout_s=20.0) as robot,
        RobotClient(target, retries=0, timeout_s=3.0) as state_robot,
    ):
        try:
            description = robot.describe()
        except ClientError as error:
            # Serve the page anyway: it shows the robot as disconnected and reconnects when it comes back.
            print(f"Robot not reachable yet ({error}); serving the monitor and retrying from the page.", flush=True)
        else:
            if description.backend.physics != "real" or description.backend.kind != "g1_real":
                raise SystemExit(f"{args.target} must point to the physical g1_real backend")
        if args.record_dir is not None:
            _start_recorder_threads(target, cache, stop)
            print(f"Recording RGB-D + telemetry to {args.record_dir}", flush=True)
        handler = create_handler(robot, page, cache, state_robot)
        try:
            with ThreadingHTTPServer((args.host, args.port), handler) as server:
                print(f"G1 EDU monitor listening on http://127.0.0.1:{args.port}/", flush=True)
                if args.host == "0.0.0.0":
                    print(f"LAN URL: http://{_lan_ip()}:{args.port}/", flush=True)
                server.serve_forever()
        finally:
            stop.set()


if __name__ == "__main__":
    main()
