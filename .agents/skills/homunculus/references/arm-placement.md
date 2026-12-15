# Arm placement reference

Choose by what needs to change. Substitute left for right. The tool is a reference point fixed to the wrist. Fingertips move relative to it.

| Intent | Goal arguments | Measure afterward |
|---|---|---|
| Move the hand to a place | `goal pose --on right_hand --frame FRAME --delta X Y Z` | `right_arm.values.tool` position and orientation |
| Change the arm shape or palm angle | `goal joints --on right_arm JOINT=ANGLE` | Joint angles and the resulting path of the hand |
| Open or curl the fingers | `goal hand --on right_hand POSTURE` | `right_hand.values.positions` and object motion |
| Lift two already aligned hands together | `goal pose --on both_hands --frame FRAME --delta X Y Z` | Both tool heights and separation |

## Reach to a shelf

1. Start settled with both hands located. Use stationary arm placement unless the profile and session explicitly allow travel. Pick the side with a clear elbow path and room to withdraw.
2. Read the pose profile’s `limits.frames` and `control_point`. Measure the tool and target in one frame. The local simulation offers `world` and `base_heading`. The recorded physical G1 offered `torso_link` only. Use the live list. For chest coordinates use `ground pose right_tool --in torso_link`. Recompute after base motion.
3. Choose a point in free space outside the shelf edge where the fingers will clear the lip, allowing for their offset from the tool. Move to that height outside the rack, then approach over the lip, then lower to the object. The planned tool segment is straight. The measured path can bow, and the controller does not route around furniture. Account for the forearm and fingers along the whole segment. If height or depth is missing, obtain the measurement before reaching in.
4. For each segment subtract the current tool position from the desired position in that frame, in metres. `--delta` preserves orientation by default. Absolute XYZ needs `--orientation QX QY QZ QW`, a unit quaternion in that frame. Reobserve the result and calculate the next delta from it. If the tool strays from its path, stop, inspect the result and remeasure clearance and posture before replanning.

## Choosing a starting pose

Starting posture matters. In the local simulation a 5 cm vertical lift with fixed palm orientation exceeded the path tolerance from rest and after moving straight forward. Two forward-and-up setups left the elbow more bent and the same lift rose 4.9–5.0 cm. One successful lift still swept 3.27 cm backward. Allow clearance along the entire path. Several joint angles changed, so elbow bend alone cannot predict success. Measure new waypoints on hardware.

Use joint targets for gestures or deliberate repositioning. A change in shoulder pitch swept the simulated tool 33.7 cm forward while raising it 21.8 cm. Even wrist roll shifted the tool about 3.5 cm. For precise translation use a pose goal. Angles are radians. `=` sets an absolute angle, `+=` and `-=` change the measured angle. Omit duration for automatic timing where offered. Explicit duration requires `joints.trajectory/1`.

| Joint | Effect near zero with forearm forward |
|---|---|
| Shoulder pitch | Decreasing swings forward and lifts. |
| Shoulder roll | Increasing moves left, so outward signs differ by side. |
| Shoulder yaw | Rotates the upper arm, sweeping a bent forearm sideways. |
| Elbow | Decreasing raises the forearm. |
| Wrist roll | Twists the palm. |
| Wrist pitch | Increasing tips down. |
| Wrist yaw | Increasing turns left. |

Axes change with the shoulder. Use measured hand displacement to confirm the effect. Never command a zero pose to reproduce the table.

## Grasp and carry

Choose a posture from this hand’s `limits.postures`. Names vary by backend. Open for the approach and shape the fingers only when aligned. Compare measured angles with that hand’s targets. Thumb joints are 0–2, index and middle 0–1. Mirrored signs can differ. Individual finger commands need a matching hand profile. `goal grasp` is for parallel jaws.

Locate opposing fingers and thumb relative to the object and nearby surfaces before closing. A completed posture establishes finger angles. Verify the object clears its support and follows the hand. Treat support as unknown if evidence disappears.

For paired poses read the controller's assistance and confirm alignment. A controller referencing `left_tool` preserves the initial offset of the right tool. It cannot squeeze or close the fingers. Stop on loss of alignment. Carry only with supported arm holding during travel and verified load support. Monitor both hands, slip and clearance. Stop travel on loss of support or feedback.
