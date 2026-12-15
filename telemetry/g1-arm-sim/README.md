# G1 arm practice

See the [setup instructions](../../README.md#g1-agent-workflow) and [real-time benchmark](realtime.md).

## Try an action

From the robotics workspace, run one of these in a fresh local simulation.

```sh
./telemetry/arm right ready lift 5cm reach 7cm close retract 7cm open lower 5cm
./telemetry/arm both ready lift 5cm
./telemetry/arm left bend 20deg roll -15deg open
./telemetry/arm left ready inward 2cm outward 2cm shape open_50
```

[Watch the original single-step recording](primitive-demo/arms.mp4) or inspect its [measured results](primitive-demo/arm.json). Each invocation starts from rest. The command queues up to three motions in the same world, adding successors as each finishes. Motion depends on predecessor success. Saved results include acceptance, activation and completion times in simulation nanoseconds. The original comparison trials still run separately with settling pauses. Use `./telemetry/arm --help` for syntax. To keep the raw joint trajectory and results, put `--save NEW_DIRECTORY` before the side. Add `--video` alongside it to render a replay on a Mac with graphics access and ffmpeg.

| Action | Meaning |
|---|---|
| `ready` | First action in simulation only. Moves 7 cm forward and 5 cm up from the initial pose. This sets up a more reliable vertical lift. |
| `reach`, `retract`, `lift`, `lower` | Translate by a positive distance with the current hand orientation. |
| `inward`, `outward` | Move toward or away from the midline of the body. The signs mirror automatically. |
| `move X Y Z` | One signed displacement, for example `move 7cm 0 5cm`. Positive axes are forward, left and up at spawn. |
| `bend`, `straighten`, `roll` | Relative elbow flexion, elbow extension or signed wrist roll. |
| `open`, `close`, `shape NAME` | Set a finger pose. Closing in free space proves only that the fingers moved. |

Use explicit units (`mm`, `cm`, `m`, `deg`, `rad`). A zero vector component can be written as `0`. Use `both` for a shared translation preserving the hand offset. Output is measured tool displacement in world millimetres. Peak path error reports the largest deviation during the move, which can exceed the final error.

## Original trials

[Watch the 25-second replay](arms.mp4) or [compare the four lift paths](lifts.html). The test runs in a fresh MuJoCo world with two Dex3 hands and a balancing, free-standing G1. It uses the local Homunculus runtime directly. No saved target, network connection or physical robot is involved.

## What to watch

| Video time | Control | What moved |
|---|---|---|
| 0:00 | Shoulder pitch | The right tool moved 33.7 cm forward and 21.8 cm up in an arc. |
| 0:02 | Elbow | The tool rose another 16.6 cm and moved 4.9 cm left. |
| 0:04 | Wrist roll | The palm rotated and the tool shifted 3.5 cm. The following moves reverse the gesture. |
| 0:12 | Right and left hand poses | In a fresh world, the controller coordinated several joints to move each tool 7 cm forward and 5 cm up while keeping its orientation. |
| 0:17 | Paired hand pose | Both tools rose about 4.9 cm. Their separation changed by less than 1 mm. |
| 0:18 | Finger postures | Both hands close and reopen in empty space. The middle finger base angles reach about +1.10 radians on the right and −1.10 on the left. |

The tool is a reference point attached to the wrist. The close-up follows that point. Read the wide view for displacement. Video axes are world X, Y and Z, aligned with forward, left and up at spawn. Each displacement starts at zero for that command.

For placement, calculate the difference between target and current tool position in the same coordinate frame. For example, the right tool started around (0.033, −0.268, 0.577) m. Adding (0.070, 0, 0.050) m targeted (0.103, −0.268, 0.627) m. It reached about (0.104, −0.268, 0.626) m. The simulated controller changes the arm joints to place the tool. Finger closure is a separate action.

The four extra trials request identical vertical displacements with fixed orientation from different poses. Two crossed the 6 cm path error limit in empty space. This result alone cannot identify an obstruction. Two completed, with different amounts of backward swing. A successful endpoint does not establish clearance along the path. There was no shelf or object in these tests, so they do not establish a successful grasp.

## Reproduce locally

From the robotics workspace root on this Mac, run the following commands. They regenerate the outputs in this folder. Rendering needs graphics access, ffmpeg and the macOS fonts used in the overlay.

```sh
.venv/bin/python telemetry/g1-arm-sim/run.py
.venv/bin/python telemetry/g1-arm-sim/lift_test.py
.venv/bin/python telemetry/g1-arm-sim/paths.py
.venv/bin/python telemetry/g1-arm-sim/render.py
```

Each JSON file contains requests, controller outcomes, and before and after measurements following a short settling interval. The matching NPZ stores the simulated body and joint positions at 50 Hz. The video shows every second sample at 25 frames per second. The chart shows all samples of each vertical lift, including settling. See [joint results](joints.json) and [placement results](placement.json).
