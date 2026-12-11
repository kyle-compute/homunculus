import io
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from homunculus_g1_real import head_camera, realsense
from PIL import Image

from homunculus.models import RobotError


def test_onboard_shared_camera(monkeypatch):
    with io.BytesIO() as buf:
        Image.new("RGB", (64, 48)).save(buf, format="JPEG")
        jpeg = buf.getvalue()
    status = {"ready": True, "frame_age_ms": 10, "frame_count": 2, "active_profile": "standard"}
    requests = []

    def response(request):
        requests.append(request.url.path)
        if request.url.path == "/status":
            return httpx.Response(200, json=status)
        return httpx.Response(200, content=jpeg)

    client = httpx.Client(base_url="http://127.0.0.1:8080", transport=httpx.MockTransport(response))
    monkeypatch.setattr(head_camera.httpx, "Client", lambda **_: client)
    monkeypatch.setattr(head_camera, "head_usb_connected", lambda: True)
    camera = head_camera.HeadCamera("unused")
    try:
        assert camera.info().video_fps == 10
        (frame,) = camera.capture("boot")
        assert frame.data == jpeg and frame.image.width == 64 and frame.image.height == 48
        assert frame.image.calibration == "nominal"
        assert frame.image.focal_px is not None and frame.image.principal_px is not None
        assert frame.image.camera_pose is not None and frame.image.camera_pose.frame_id == "base_heading"
        status["ready"] = False
        with pytest.raises(RobotError, match="no fresh frame"):
            camera.capture("boot")
        assert requests == ["/status", "/status", "/snapshot.jpg", "/status"]
    finally:
        camera.close()


def test_direct_usb_alignment_and_metric_depth(monkeypatch):
    color = np.zeros((2, 3, 3), dtype=np.uint8)
    depth = np.array([[0, 250, 500], [1000, 2000, 3000]], dtype=np.uint16)
    dev = SimpleNamespace(get_info=lambda field: {"name": "Intel RealSense D435I", "serial": "123"}[field])
    selected, align_to, stopped = [], [], []
    frames = SimpleNamespace(
        get_color_frame=lambda: SimpleNamespace(get_data=lambda: color),
        get_depth_frame=lambda: SimpleNamespace(get_data=lambda: depth),
    )
    device = SimpleNamespace(first_depth_sensor=lambda: SimpleNamespace(get_depth_scale=lambda: 0.001))
    intr = SimpleNamespace(width=3, height=2, fx=610.0, fy=612.0, ppx=1.5, ppy=1.0)
    color_stream = SimpleNamespace(as_video_stream_profile=lambda: SimpleNamespace(get_intrinsics=lambda: intr))
    pipeline = SimpleNamespace(
        start=lambda config: SimpleNamespace(get_device=lambda: device, get_stream=lambda _: color_stream),
        wait_for_frames=lambda timeout: frames,
        stop=lambda: stopped.append(True),
    )

    def align(target):
        align_to.append(target)
        return SimpleNamespace(process=lambda frame_set: frame_set)

    fake_rs = SimpleNamespace(
        context=lambda: SimpleNamespace(query_devices=lambda: [dev]),
        camera_info=SimpleNamespace(name="name", serial_number="serial"),
        pipeline=lambda _: pipeline,
        config=lambda: SimpleNamespace(enable_device=selected.append, enable_stream=lambda *args: None),
        stream=SimpleNamespace(color="color", depth="depth"),
        format=SimpleNamespace(rgb8="rgb8", z16="z16"),
        align=align,
    )
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_rs)

    def snapshot(command, **options):
        assert command[0] == "robot-sdk-python"
        realsense.snapshot(Path(command[2]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(head_camera.subprocess, "run", snapshot)
    client = httpx.Client(
        base_url="http://127.0.0.1:8080", transport=httpx.MockTransport(lambda request: httpx.Response(404))
    )
    monkeypatch.setattr(head_camera.httpx, "Client", lambda **_: client)
    monkeypatch.setattr(head_camera, "head_usb_connected", lambda: True)
    camera = head_camera.HeadCamera("robot-sdk-python")
    try:
        rgb, depth_frame = camera.capture("boot")
        assert selected == ["123"] and align_to == ["color"] and stopped == [True]
        with Image.open(io.BytesIO(rgb.data)) as photo:
            assert photo.size == (3, 2) and photo.mode == "RGB" and photo.format == "JPEG"
        assert rgb.image.calibration == "nominal"
        assert rgb.image.focal_px == [610.0, 612.0] and rgb.image.principal_px == [1.5, 1.0]
        assert depth_frame.image.kind == "depth" and rgb.image.capture_time_ns == depth_frame.image.capture_time_ns
        assert depth_frame.image.focal_px == [610.0, 612.0]
        measured = np.load(io.BytesIO(depth_frame.data), allow_pickle=False)
        assert measured.dtype == np.float32
        np.testing.assert_allclose(measured, [[0, 0.25, 0.50], [1, 2, 3]])
    finally:
        camera.close()


def test_monitor_depth_colorize_and_point_unproject():
    from homunculus_g1_real import monitor

    from homunculus.models import CameraImage, FrameTransform, Pose

    depth = np.full((10, 10), 2.0, dtype=np.float32)
    depth[5, 5] = 0.0  # hole should fall back to 3x3 median = 2.0 m
    png = monitor.colorize_depth_png(depth)
    with Image.open(io.BytesIO(png)) as img:
        assert img.format == "PNG" and img.size == (10, 10)
    assert monitor.sample_depth_pixel(depth, 5, 5) == pytest.approx(2.0)

    cache = monitor.CaptureCache()
    cache.rgb_meta = CameraImage(
        kind="rgb",
        media_type="image/jpeg",
        width=10,
        height=10,
        clock_id="g1_odom",
        clock_epoch="boot",
        capture_time_ns="100",
        calibration="nominal",
        focal_px=[10.0, 10.0],
        principal_px=[5.0, 5.0],
        camera_pose=Pose(
            frame_id="base_heading",
            position_m=[0.0, 0.0, 0.5],
            orientation_xyzw=[0.5, -0.5, 0.5, -0.5],  # +Z optical -> +X forward
        ),
    )
    cache.depth_m = depth
    cache.transforms = [
        FrameTransform(
            parent="world",
            child="base_heading",
            position_m=[1.0, 2.0, 0.0],
            orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
            calibration="nominal",
        )
    ]
    pt = cache.query_point(5.0, 5.0)
    assert pt["depth_m"] == pytest.approx(2.0)
    assert pt["base_heading_m"] == pytest.approx([2.0, 0.0, 0.5], abs=1e-3)
    assert pt["world_m"] == pytest.approx([3.0, 2.0, 0.5], abs=1e-3)


def test_head_usb_inventory(tmp_path):
    assert head_camera.head_usb_connected(tmp_path) is None
    device = tmp_path / "2-3"
    device.mkdir()
    (device / "idVendor").write_text("1d6b")
    (device / "idProduct").write_text("0003")
    assert head_camera.head_usb_connected(tmp_path) is False
    (device / "idVendor").write_text("8086")
    (device / "idProduct").write_text("0b3a")
    assert head_camera.head_usb_connected(tmp_path) is True
