# Walk and observe a physical Unitree G1 EDU with Homunculus

Run Codex, the Homunculus service and its CLI on the robot's Linux development computer. The `g1_real` backend sends timed forward, lateral and turning velocities to Unitree's factory walking controller. The controller runs the gait and balance policy on the robot. Codex can request a head-camera image through the same CLI.

## Install on the robot

In a shell on the robot, use Git and uv to install the branch. The robot account needs read access to the Homunculus repository.

```bash
git clone --branch g1-real --single-branch https://github.com/kyle-compute/homunculus.git homunculus-g1-real
cd homunculus-g1-real
uv sync --locked --no-dev
source .venv/bin/activate
homunculus absorb g1-edu
```

On the G1 configuration used by this project, the following commands connect to the real controller, read odometry and save a head-camera snapshot. `absorb` installs the plugin. The alias `homunculus absorb unitree` installs this same G1 EDU plugin. The service starts when you request it.

```bash
homunculus service start --backend g1_real
homunculus describe
homunculus --json observe --camera head --save ./g1-head
```

The service defaults to `enP8p1s0`, the robot's internal Ethernet interface, and `/home/unitree/miniconda3/envs/tv/bin/python`, the interpreter used by this project's G1 control and camera services. If your onboard installation differs, choose the interface connected to Unitree's controller and the Python where the Unitree SDK is installed. Check both, then pass them at startup.

```bash
ip -br address
"$SDK_PYTHON" -c 'from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient as L; assert callable(L.SetVelocity)'
homunculus service start --backend g1_real \
  --backend-arg "interface=$G1_INTERFACE" --backend-arg "sdk_python=$SDK_PYTHON"
```

Homunculus runs in Python 3.15. If the SDK import check fails, install Unitree’s Python SDK in a separate environment and point `SDK_PYTHON` at its interpreter. On ARM Linux a fresh installation needs the Cyclone DDS native library and development headers to build its Python binding. The adapter was tested with SDK revision `814556d`. [Unitree installation instructions](https://github.com/unitreerobotics/unitree_sdk2_python#installation) · [G1 walking API](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/g1/loco/g1_loco_client.py)

Startup reads the controller mode and its `rt/odommodestate` odometry, the robot's estimate of its position and motion. Startup and observation send no motion commands. The service listens on loopback and selects its new CLI target automatically. In another shell, activate the same checkout's `.venv` before running `codex` so its shell can find `homunculus`. Use the same Unix account and Homunculus home.

## Head camera & depth mapping

`body.toml` defines the nominal D435i mount on `base_heading` using the `realsense_d435i_color` preset (overridable via `--cameras`). Every `observe --camera head` frame carries nominal `camera_pose` + pinhole intrinsics (preferring factory `pyrealsense2` intrinsics when available), and `g1_real` publishes live `world -> base_heading` transforms from `rt/odommodestate`.

At startup the plugin checks the onboard G1 camera service on `127.0.0.1:8080`. If that service is stopped (or `--backend-arg prefer_direct_depth=true` is passed), `observe --camera head` opens the built-in D435i directly for one synchronized snapshot — saving a JPEG color image and an aligned float32 metric `depth.npy` (in metres). You can then unproject any pixel straight into 3D coordinates using the depth sensor:

```bash
homunculus -t g1-edu observe --camera head --save ./g1-head
homunculus -t g1-edu ground unproject --camera head --in base_heading 320 240
homunculus -t g1-edu ground unproject --camera head --in world 320 240
```

## Walk

Use the handset to place the robot upright in its manufacturer-supported walking mode before issuing a goal. Keep the handset available and the floor clear. Check that `describe` identifies `g1_real` and `physics=real`, and that the `base` observation is valid and shows `settled=true`. The handset owns mode changes and stand-up. Homunculus reads the selected mode before it requests walking.

```bash
homunculus session open
homunculus goal base --forward 0.20 --duration 1.5 --wait
homunculus --json observe
```

A positive forward speed walks ahead. Use `--forward -0.20` to back up, `--left 0.15` to step left, or `--yaw 0.30` to turn left. Linear speeds are metres per second and yaw rate is radians per second. Each goal needs a duration. An example instruction for Codex is “Check that the selected Homunculus target is the physical G1 EDU and its base has settled, then walk forward at 0.20 m/s for 1.5 seconds and report the measured displacement.”

To interrupt an active goal from another shell on the robot, run `homunculus stop`. To release the session when finished, run `homunculus session close`. To shut down the local service, run `homunculus service stop`.

The branch limits each goal to 5 seconds, 0.35 m/s forward or backward, 0.25 m/s sideways and 0.5 rad/s turning. It requests velocity in pulses of at most 0.25 seconds, sends zero at completion or cancellation, and checks fresh measured motion before renewing. A successful goal requires odometry to track the requested velocity and then show standstill for 0.35 seconds. A missing odometry stream, an unsupported walking mode, a rejected command, or an unconfirmed stop is reported as a failure. Unitree firmware can acknowledge a request without moving. See [the G1 EDU+ firmware report](https://github.com/unitreerobotics/unitree_sdk2_python/issues/170).

## LAN web monitor & CLI from your laptop

On the robot, start the Homunculus service with `--port 8791` (stop `g1-camera.service` or pass `--backend-arg prefer_direct_depth=true` if you want direct USB depth alongside RGB):

```bash
homunculus service start --backend g1_real --port 8791 --backend-arg prefer_direct_depth=true
```

On your laptop (connected over Ethernet to the G1), forward the authenticated Homunculus API (`8791`) over SSH and run the read-only RGB-D web monitor on `0.0.0.0:8790` (accessible to any device on your local Wi-Fi/LAN):

```bash
# Terminal 1: SSH tunnel to the G1's Homunculus API
ssh -N -L 127.0.0.1:8791:127.0.0.1:8791 unitree@192.168.123.164

# Terminal 2: LAN-accessible RGB-D web monitor (live telemetry + colorized depth + click-to-measure 3D)
uv run python -m homunculus_g1_real.monitor --host 0.0.0.0 --port 8790 --target g1-edu
```

Open `http://127.0.0.1:8790/` on the laptop or `http://<your-laptop-LAN-ip>:8790/` from any device on the same network, and drive the robot from any shell with `homunculus -t g1-edu ...`.
