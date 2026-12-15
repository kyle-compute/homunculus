"""Extract world X and Z from the simulated right tool for the four lift comparisons."""
import json
from pathlib import Path

import mujoco
import numpy as np
from homunculus_g1.backend import G1Backend
from homunculus.studio_host import ManualClock

folder = Path(__file__).resolve().parent
trials = {}
with G1Backend(ManualClock(), clock_mode="stepped") as backend:
    for label in ["rest", "forward", "short", "bent"]:
        base = folder / ("lift_" + label)
        row = json.loads(base.with_suffix(".json").read_text())[-1]
        start = row["before"]["right_arm"]["tool"]["position_m"]
        data = np.load(base.with_suffix(".npz"))
        points = [[0, 0]]
        for q in data["qpos"][row["start"]:row["end"]]:
            backend._data.qpos[:] = q
            mujoco.mj_forward(backend._model, backend._data)
            p = backend._data.site_xpos[backend._tool_site_ids["right"]]
            points.append(((p - start)[[0, 2]] * 100).round(3).tolist())
        assert np.allclose(points[-1], np.array(row["world_delta_mm"]["right"])[[0, 2]]/10, atol=.05)
        print(label, points[-1], np.min(points, axis=0), np.max(points, axis=0))
        trials[label] = dict(points=points, result=row["state"], dt=float(data["dt"]),
                             terminal=row["terminal"]-row["start"])
template = (folder / "compare.template.html").read_text()
(folder / "lifts.html").write_text(template.replace("/*TRIALS*/", json.dumps(trials)))
