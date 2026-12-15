---
name: homunculus
description: >-
  Control, observe and record a robot or simulator with Homunculus.
---

# Homunculus

Work toward the requested outcome. Batch the actions you can already decide. End the batch where a new observation could change what you do next. While it runs, inspect the latest image and plan ahead. Append covered work without asking again. Report milestones, changed conditions and blockers.

Use the assigned target and its session wrapper. Reuse current readings and automatic logs. At startup use `doctor`, `describe` and `observe` for identity, capabilities and state. Choose the guide for the assigned body.

<!-- homunculus:guides -->
[Unitree G1 EDU movement guide](references/g1.md)
<!-- /homunculus:guides -->

Use finite goals within live limits and operator clearance. Account for the body and load throughout the path. Reuse the wrapper’s validation when provided. For raw CLI calls preview with `--dry-run`, queue dependencies with `--after GOAL_ID`, and use `--wait` when the next decision needs completion. Measure outcomes from the result and sensors.

Use only the task, permitted instructions and this attempt’s allowed sensors. Open the returned image. Keep desktop, Studio, hidden scene data, replays and other attempts outside the control loop. Reacquire lost targets before contact.

Respect required supervision and emergency stop arrangements. Ask for new clearance when scope or conditions change. On timeout inspect the original ID. Stop on lost tracking, faults, falls or uncertain stops. Leave startup, mode changes, resets and recovery to the operator. Never take over a session. A changed boot or context invalidates old plans.

[Command and measurement reference](references/commands.md)
