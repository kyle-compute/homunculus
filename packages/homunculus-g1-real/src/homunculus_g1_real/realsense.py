"""Synchronized D435i RGB-D capture and persistent warm RGB-D server using librealsense."""

import argparse
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_DEPTH_M = 8.0
MIN_DEPTH_M = 0.15


def _extract_color_intrinsics(profile):
    """Read factory pinhole intrinsics from the active RealSense color stream when available."""
    get_stream = getattr(profile, "get_stream", None)
    if get_stream is None:
        return None
    try:
        import pyrealsense2 as rs

        stream = get_stream(rs.stream.color)
        intr = stream.as_video_stream_profile().get_intrinsics()
        return {
            "width": int(intr.width),
            "height": int(intr.height),
            "focal_px": [float(intr.fx), float(intr.fy)],
            "principal_px": [float(intr.ppx), float(intr.ppy)],
        }
    except Exception:
        return None


def _configure_depth_sensor(profile):
    """Enable the active IR dot projector and high-density preset when supported by the D435i."""
    try:
        import pyrealsense2 as rs

        sensor = profile.get_device().first_depth_sensor()
        if sensor.supports(rs.option.emitter_enabled):
            sensor.set_option(rs.option.emitter_enabled, 1.0)
        if sensor.supports(rs.option.laser_power):
            rng = sensor.get_option_range(rs.option.laser_power)
            sensor.set_option(rs.option.laser_power, min(rng.max, max(rng.default, 240.0)))
        if sensor.supports(rs.option.visual_preset):
            # 3 = High Accuracy, 4 = High Density on D400 series (4 fills smooth surfaces cleanly).
            sensor.set_option(rs.option.visual_preset, 4.0)
    except Exception:
        pass


def _make_filters():
    """Create RealSense post-processing filters to denoise and fill stereo dropouts."""
    try:
        import pyrealsense2 as rs

        spatial = rs.spatial_filter()
        spatial.set_option(rs.option.filter_magnitude, 2.0)
        spatial.set_option(rs.option.filter_smooth_alpha, 0.5)
        spatial.set_option(rs.option.filter_smooth_delta, 20.0)
        spatial.set_option(rs.option.holes_fill, 2.0)
        temporal = rs.temporal_filter()
        temporal.set_option(rs.option.filter_smooth_alpha, 0.4)
        temporal.set_option(rs.option.filter_smooth_delta, 20.0)
        hole_fill = rs.hole_filling_filter(1)  # 1 = farthest from around
        return (spatial, temporal, hole_fill)
    except Exception:
        return ()


def _clean_depth(depth_raw, depth_scale):
    import numpy as np

    metres = np.asanyarray(depth_raw).astype("<f4") * float(depth_scale)
    bad = ~np.isfinite(metres) | (metres < MIN_DEPTH_M) | (metres > MAX_DEPTH_M)
    metres[bad] = 0.0
    return metres


def _start_pipeline(rs, serial, color_size=(640, 480)):
    pipeline = rs.pipeline(rs.context())
    profile = None
    last_error = None
    for fps in (15, 30, 6):
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, *color_size, rs.format.rgb8, fps)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)
        try:
            profile = pipeline.start(config)
            break
        except Exception as err:
            last_error = err
    if profile is None:
        raise RuntimeError(f"failed to start D435i RGB+depth stream: {last_error}")
    _configure_depth_sensor(profile)
    return pipeline, profile


def snapshot(folder):
    import numpy as np
    import pyrealsense2 as rs

    context = rs.context()
    serials = [
        dev.get_info(rs.camera_info.serial_number)
        for dev in context.query_devices()
        if dev.get_info(rs.camera_info.name).split()[-1].lower() == "d435i"
    ]
    if len(serials) != 1:
        raise RuntimeError(f"expected one accessible D435i head camera, found {len(serials)}")
    pipeline = rs.pipeline(context)
    profile = None
    last_error = None
    for fps in (30, 15, 6):
        config = rs.config()
        config.enable_device(serials[0])
        config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, fps)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)
        try:
            profile = pipeline.start(config)
            break
        except Exception as err:
            last_error = err
    if profile is None:
        raise RuntimeError(f"failed to start D435i RGB+depth stream: {last_error}")
    _configure_depth_sensor(profile)
    try:
        align = rs.align(rs.stream.color)
        frames = align.process(pipeline.wait_for_frames(5000))
        received = time.monotonic_ns()
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color or not depth:
            raise RuntimeError("D435i did not deliver a synchronized color and depth pair")
        rgb = np.asanyarray(color.get_data())
        metres = (
            np.asanyarray(depth.get_data()).astype("<f4") * profile.get_device().first_depth_sensor().get_depth_scale()
        )
        height, width, _ = rgb.shape
        if metres.shape != (height, width):
            raise RuntimeError("RealSense depth did not align to the color resolution")
        with (folder / "color.ppm").open("wb") as output:
            output.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
            output.write(rgb.tobytes())
        np.save(folder / "depth.npy", metres, allow_pickle=False)
        (folder / "timestamp").write_text(str(received))
        intrinsics = _extract_color_intrinsics(profile)
        if intrinsics is not None:
            (folder / "intrinsics.json").write_text(json.dumps(intrinsics))
    finally:
        pipeline.stop()


def serve(port: int = 8080, *, wide: bool = False):
    """Run a warm persistent D435i RGB-D HTTP server on loopback (settled exposure + filtered depth)."""
    import numpy as np
    import pyrealsense2 as rs
    from PIL import Image

    context = rs.context()
    serials = [
        dev.get_info(rs.camera_info.serial_number)
        for dev in context.query_devices()
        if dev.get_info(rs.camera_info.name).split()[-1].lower() == "d435i"
    ]
    if len(serials) != 1:
        raise RuntimeError(f"expected one accessible D435i head camera, found {len(serials)}")

    color_size = (1280, 720) if wide else (640, 480)
    pipeline, profile = _start_pipeline(rs, serials[0], color_size)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    intrinsics = _extract_color_intrinsics(profile)
    align = rs.align(rs.stream.color)
    filters = _make_filters()

    lock = threading.Lock()
    state = {
        "ready": False,
        "depth_ready": False,
        "has_depth": True,
        "active_profile": "rgbd_{}x{}".format(*color_size),
        "frame_count": 0,
        "last_s": 0.0,
        "error": None,
        "jpeg": b"",
        "depth_npy": b"",
    }
    stop = threading.Event()

    def grab_loop():
        # Discard first ~20 frames so RGB auto-exposure, white balance, and IR stereo settle cleanly.
        warmup = 20
        try:
            while not stop.is_set():
                frames = align.process(pipeline.wait_for_frames(5000))
                color = frames.get_color_frame()
                depth = frames.get_depth_frame()
                if not color or not depth:
                    continue
                for flt in filters:
                    depth = flt.process(depth)
                if warmup > 0:
                    warmup -= 1
                    continue
                rgb = np.asanyarray(color.get_data())
                metres = _clean_depth(depth.get_data(), depth_scale)
                jpg_buf = io.BytesIO()
                Image.fromarray(rgb, mode="RGB").save(jpg_buf, format="JPEG", quality=88)
                npy_buf = io.BytesIO()
                np.save(npy_buf, metres, allow_pickle=False)
                now = time.monotonic()
                with lock:
                    state["jpeg"] = jpg_buf.getvalue()
                    state["depth_npy"] = npy_buf.getvalue()
                    state["frame_count"] += 1
                    state["last_s"] = now
                    state["ready"] = True
                    state["depth_ready"] = True
                    state["error"] = None
        except Exception as exc:
            with lock:
                state["ready"] = False
                state["error"] = str(exc)
        finally:
            pipeline.stop()

    thread = threading.Thread(target=grab_loop, daemon=True)
    thread.start()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.partition("?")[0]
            with lock:
                age_ms = round((time.monotonic() - state["last_s"]) * 1000, 1) if state["last_s"] else None
                if path == "/status":
                    body = json.dumps(
                        {
                            "ready": state["ready"],
                            "depth_ready": state["depth_ready"],
                            "has_depth": True,
                            "active_profile": state["active_profile"],
                            "frame_count": state["frame_count"],
                            "frame_age_ms": age_ms,
                            "error": state["error"],
                        }
                    ).encode()
                    self._reply(200, "application/json", body)
                    return
                if path == "/snapshot.jpg" and state["jpeg"]:
                    self._reply(200, "image/jpeg", state["jpeg"])
                    return
                if path == "/depth.npy" and state["depth_npy"]:
                    self._reply(200, "application/x-npy", state["depth_npy"])
                    return
                if path == "/intrinsics.json" and intrinsics is not None:
                    self._reply(200, "application/json", json.dumps(intrinsics).encode())
                    return
            self.send_error(404)

        def _reply(self, code, mime, data):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args):
            pass

    print(f"Warm D435i RGB-D server listening on http://127.0.0.1:{port}", flush=True)
    try:
        with ThreadingHTTPServer(("127.0.0.1", port), Handler) as srv:
            srv.serve_forever()
    finally:
        stop.set()


if __name__ == "__main__":
    try:
        if len(sys.argv) >= 2 and sys.argv[1] == "--serve":
            parser = argparse.ArgumentParser(description=serve.__doc__)
            parser.add_argument("port", type=int, nargs="?", default=8080)
            parser.add_argument("--wide", action="store_true", help="Use the wider 1280x720 color field of view.")
            args = parser.parse_args(sys.argv[2:])
            serve(args.port, wide=args.wide)
        else:
            snapshot(Path(sys.argv[1]))
    except Exception as error:
        sys.exit(f"{error}. Check D435i USB access and pyrealsense2 in the configured sdk_python.")
