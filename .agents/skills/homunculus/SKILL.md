---
name: homunculus
description: >-
  Control, observe and record a robot or simulator with Homunculus.
---

# Homunculus

Work toward the requested outcome. Batch cleared actions up to the next decision that depends on new evidence. Inspect images and plan ahead while the robot moves. Append work within scope without asking again. Report milestones and blockers.

Use the assigned target and its session wrapper. Reuse current readings and automatic logs. At startup use the wrapper’s identity, capabilities and observation results. Without a wrapper use `doctor`, `describe` and `observe`. Choose the guide for the assigned body.

<!-- homunculus:guides -->
[Unitree G1 EDU movement guide](references/g1.md)
<!-- /homunculus:guides -->

Use finite goals within live limits and operator clearance. Account for the body and load throughout the path. The G1 tracker validates each batch automatically. For raw CLI calls preview with `--dry-run`, queue dependencies with `--after GOAL_ID`, and use `--wait` when the next decision needs completion. Measure outcomes from the result and sensors.

Use only the task, permitted instructions and this attempt’s allowed sensors. Open the returned image. Keep desktop, Studio, hidden scene data, replays and other attempts outside the control loop. Reacquire lost targets before contact.

Respect required supervision and emergency stop arrangements. Reuse operator clearance while it covers the route, motion and conditions. Ask for any missing clearance together. On timeout inspect the original ID. Stop on lost tracking, faults, falls or uncertain stops. Leave startup, mode changes, resets and recovery to the operator. Never take over a session. A changed boot or context invalidates old plans.

[Command and measurement reference](references/commands.md)
