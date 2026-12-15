"""Compare one vertical displacement from different starting poses in separate worlds."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from run import OUT, reach, trial

if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        for name, setup in [("rest", []), ("forward", [(.07, 0, 0)]),
                            ("bent", [(.07, 0, .05)]), ("short", [(.04, 0, .02)])]:
            moves = [("Position hand", reach("right", *xyz)) for xyz in setup]
            moves.append(("Lift straight up", reach("right", 0, 0, .05)))
            key = "lift_" + name
            trial(key, moves, Path(tmp))
            rows = json.loads((OUT / f"{key}.json").read_text())
            assert len(rows) == len(moves), "Setup failed"
            lift = rows[-1]
            print(name, lift["before"]["right_arm"]["positions"]["right_elbow_joint"],
                  lift["state"], lift["world_delta_mm"]["right"])
