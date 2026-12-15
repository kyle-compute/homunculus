"""Try arm actions in a fresh, isolated G1 simulation."""
import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from homunculus.models import RobotError
from homunculus_g1.controller import HAND_POSTURES

from g1_arm import SIDES, plan

HELP = """Examples
  ./telemetry/arm right ready lift 5cm reach 7cm close retract 7cm open
  ./telemetry/arm both ready lift 5cm
  ./telemetry/arm left bend 20deg roll -15deg open

Actions
  ready                     Start from rest with a 7 cm forward, 5 cm up move
  reach / retract DIST      Forward / backward
  lift / lower DIST         Up / down
  inward / outward DIST     Toward / away from the body's midline
  move X Y Z                Signed forward, left and up distances in one segment
  bend / straighten ANGLE   Relative elbow rotation
  roll ANGLE                Signed wrist rotation
  open / close              Move the fingers
  shape NAME                Use a simulator posture such as open_50

Use mm, cm, m, deg or rad. Paired hands translate together. Each invocation
starts a new world. The simulation stops on the first failed goal.
"""


def main():
    parser = argparse.ArgumentParser(prog="./telemetry/arm", description=__doc__, epilog=HELP,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save", type=Path, help="Save measured states and trajectory in a new directory")
    parser.add_argument("--video", action="store_true", help="Also render arms.mp4 in the --save directory")
    parser.add_argument("side", choices=SIDES)
    parser.add_argument("actions", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.video and not args.save:
        parser.error("--video needs --save DIRECTORY")
    try:
        actions = plan(args.side, args.actions, simulation=True)
        for _, action in actions:
            if hasattr(action, "posture") and action.posture not in HAND_POSTURES[args.side]:
                parser.error("Available simulated postures are " + ", ".join(HAND_POSTURES[args.side]))
    except ValueError as exc:
        parser.error(str(exc))

    sys.path.insert(0, str(Path(__file__).resolve().parent / "g1-arm-sim"))
    from run import trial

    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if args.save:
            try:
                args.save.mkdir(parents=True, exist_ok=False)
            except OSError as exc:
                parser.error(str(exc))
        print(f"G1 simulation · {args.side} · tool travel in mm (forward, left, up)", flush=True)
        try:
            ok = trial("arm", actions, directory, output=args.save or directory, pipeline=True)
        except RobotError as exc:
            parser.exit(1, f"Simulation stopped. {exc}\n")
        if args.save:
            print(f"Saved {args.save.resolve()}")
        if args.video:
            from render import make_video
            make_video(args.save, ("arm",))
        if not ok and args.actions[0] == "lift":
            print("For a vertical lift from rest, try 'ready lift …' in a new simulation.")
        return int(not ok)


if __name__ == "__main__":
    sys.exit(main())
