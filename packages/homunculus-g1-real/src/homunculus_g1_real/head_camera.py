"""Built-in G1 EDU D435i head camera through the onboard shared feed or direct RealSense USB capture."""

import io
import json
import subprocess
import tempfile
import threading
import time
import tomllib
from pathlib import Path
from typing import Self

import httpx
from PIL import Image

from homunculus.cameras import CameraSpec, load_camera_rig, resolve_camera, resolve_intrinsics
from homunculus.models import CameraImage, Pose, RobotError, SensorInfo
from homunculus.runtime import Frame

from . import realsense

MISSING_USB = "The Jetson does not detect the built-in D435i on USB."
BODY_TOML = Path(__file__).with_name("body.toml")


def load_head_camera_spec(cameras_path: str | Path | None = None) -> CameraSpec:
    """Load the nominal G1 EDU D435i head CameraSpec from body.toml, with optional --cameras override."""
    raw = tomllib.loads(BODY_TOML.read_text(encoding="utf-8"))
    spec = CameraSpec.model_validate(raw["cameras"]["head"])
    if cameras_path is not None:
        rig, _ = load_camera_rig(Path(cameras_path))
        if "head" in rig.cameras:
            spec = rig.cameras["head"]
    return spec


def head_usb_connected(bus: Path = Path("/sys/bus/usb/devices")) -> bool | None:
    """None means Linux USB inventory is unavailable, so capture should still try the driver."""
    try:
        devices = list(bus.glob("*/idVendor"))
        if not devices:
            return None
        return any(
            vendor.read_text().strip() == "8086" and (vendor.parent / "idProduct").read_text().strip() == "0b3a"
            for vendor in devices
        )
    except OSError:
        return None


class HeadCamera:
    def __init__(
        self,
        sdk_python: str,
        *,
        camera_spec: CameraSpec | None = None,
        cameras_path: str | Path | None = None,
        prefer_direct_depth: bool = False,
    ):
        self.sdk_python = sdk_python
        self.camera_spec = camera_spec if camera_spec is not None else load_head_camera_spec(cameras_path)
        self.resolved = resolve_camera("head", self.camera_spec)
        self.prefer_direct_depth = prefer_direct_depth
        self.lock = threading.Lock()
        self.http = httpx.Client(base_url="http://127.0.0.1:8080", trust_env=False, timeout=3.0)
        self.shared = False if prefer_direct_depth else self._has_shared_feed()

    def _has_shared_feed(self) -> bool:
        try:
            status = self.http.get("/status", timeout=0.5).raise_for_status().json()
            return isinstance(status, dict) and {"frame_count", "frame_age_ms", "active_profile"} <= status.keys()
        except httpx.HTTPError, ValueError:
            return False

    def _nominal_pose(self) -> Pose:
        return Pose(
            frame_id=self.resolved.parent_frame,
            position_m=list(self.resolved.position_m),
            orientation_xyzw=list(self.resolved.orientation_xyzw),
        )

    def _intrinsics_for_size(
        self, width: int, height: int, measured: dict | None = None
    ) -> tuple[list[float], list[float]]:
        if (
            isinstance(measured, dict)
            and measured.get("width") == width
            and measured.get("height") == height
            and isinstance(measured.get("focal_px"), list)
            and len(measured["focal_px"]) == 2
            and isinstance(measured.get("principal_px"), list)
            and len(measured["principal_px"]) == 2
        ):
            return [float(v) for v in measured["focal_px"]], [float(v) for v in measured["principal_px"]]
        spec = self.camera_spec.model_copy(update={"resolution": [width, height]})
        intr = resolve_intrinsics(spec)
        return [intr.fx, intr.fy], [intr.cx, intr.cy]

    def _try_shared_depth(self) -> tuple[bytes | None, dict | None]:
        depth = None
        measured_intr = None
        try:
            resp = self.http.get("/depth.npy", timeout=1.5)
            if resp.status_code == 200 and resp.content.startswith(b"\x93NUMPY"):
                depth = resp.content
        except httpx.HTTPError:
            pass
        try:
            resp = self.http.get("/intrinsics.json", timeout=0.5)
            if resp.status_code == 200:
                measured_intr = resp.json()
        except (httpx.HTTPError, ValueError):
            pass
        return depth, measured_intr

    def info(self) -> SensorInfo:
        return SensorInfo(
            id="head",
            kind="camera",
            provenance="sensed",
            description=(
                "Unitree G1 EDU head camera (D435i), RGB + optional aligned depth from onboard feed"
                if self.shared
                else "Unitree G1 EDU head camera (D435i), RGB and aligned metric depth over RealSense USB"
            ),
            video_fps=10.0 if self.shared else None,
        )

    def capture(self, epoch: str) -> list[Frame]:
        if head_usb_connected() is False:
            raise RobotError("backend_error", MISSING_USB)
        depth = None
        measured_intr = None
        try:
            if not self.prefer_direct_depth and not self.shared:
                self.shared = self._has_shared_feed()
            if self.shared and not self.prefer_direct_depth:
                status = self.http.get("/status").raise_for_status().json()
                age = status.get("frame_age_ms")
                if not status["ready"] or not isinstance(age, (float, int)) or not 0 <= age < 2000:
                    raise ValueError(f"onboard camera has no fresh frame: {status.get('error')}")
                response = self.http.get("/snapshot.jpg").raise_for_status()
                received = time.monotonic_ns()
                jpeg = response.content
                with Image.open(io.BytesIO(jpeg)) as image:
                    if image.format != "JPEG":
                        raise ValueError("onboard camera snapshot is not a JPEG")
                    image.load()
                    width, height = image.size
                if status.get("depth_ready") or status.get("has_depth"):
                    depth, measured_intr = self._try_shared_depth()
            else:
                # Independent of the SDK motion pipe. Waiting for USB must never delay a stop.
                with self.lock, tempfile.TemporaryDirectory() as directory:
                    result = subprocess.run(
                        [self.sdk_python, realsense.__file__, directory], capture_output=True, text=True, timeout=15
                    )
                    if result.returncode:
                        raise ValueError(result.stderr.strip() or f"RealSense capture exited {result.returncode}")
                    folder = Path(directory)
                    received = int((folder / "timestamp").read_text())
                    with Image.open(folder / "color.ppm") as image, io.BytesIO() as encoded:
                        width, height = image.size
                        image.save(encoded, "JPEG", quality=85)
                        jpeg = encoded.getvalue()
                    depth = (folder / "depth.npy").read_bytes()
                    intr_file = folder / "intrinsics.json"
                    if intr_file.is_file():
                        measured_intr = json.loads(intr_file.read_text(encoding="utf-8"))
            focal_px, principal_px = self._intrinsics_for_size(width, height, measured_intr)
            rgb = CameraImage(
                kind="rgb",
                media_type="image/jpeg",
                width=width,
                height=height,
                clock_id="g1_odom",
                clock_epoch=epoch,
                capture_time_ns=str(received),
                calibration="nominal",
                focal_px=focal_px,
                principal_px=principal_px,
                camera_pose=self._nominal_pose(),
            )
            frames = [Frame(rgb, jpeg)]
            if depth is not None:
                frames.append(Frame(rgb.model_copy(update={"kind": "depth", "media_type": "application/x-npy"}), depth))
            return frames
        except (httpx.HTTPError, OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
            raise RobotError("backend_error", f"G1 head camera: {error}") from error

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self):
        self.http.close()
