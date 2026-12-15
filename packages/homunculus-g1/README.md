# homunculus-g1

Absorbable Unitree G1 EDU embodiment plugin for `homunculus`:

- **43 active torque-controlled DOFs**: 12 leg + 3 waist + 14 dual-arm + 14 dual **Dex3-1** 7-DOF fingers (`left_hand` and `right_hand`).
- **Real 50 Hz bipedal locomotion**: `GR00T-WholeBodyControl` Balance and Walk ONNX policies executed via a zero-dependency pure-NumPy ONNX graph evaluator (compatible with Python 3.12 through 3.15, no `onnxruntime` wheel required) driving real leg/waist motor torques with no skyhooks or root welds.
- **Singular built-in head camera**: Intel RealSense D435i RGB-D (`head`) mounted on `torso_link` at the official `unitree_ros` (`g1_29dof.urdf`) `d435_joint` extrinsic (`[0.0576235, 0.01753, 0.42987]` m, pitched `47.6°` downward), plus an optional `overview` spectator camera and `--cameras cameras.toml` overrides for aftermarket mounts.
- **Any standalone MuJoCo scene**: Pass `--backend-arg scene=/path/to/scene.xml` (or `homunculus studio --backend g1 --scene /path/to/scene.xml`) to drop the G1 EDU into any standalone `mujoco-env-factory` scene, automatically honoring sibling `scene_plan.json` `robot_drop_zones[0]` when `spawn` is omitted.

## Quick start

Follow the [simulation setup](../../README.md#g1-agent-workflow) to install this checkout's workspace packages. The simulator is registered as the `g1` backend.

```sh
homunculus serve --backend g1
```

The [GR00T policy weights](src/homunculus_g1/assets/gr00t_wbc/PROVENANCE.json) are licensed by NVIDIA Corporation under the [NVIDIA Open Model License](src/homunculus_g1/assets/gr00t_wbc/LICENSE).
