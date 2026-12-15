"""Render saved simulation joint positions. Requires MuJoCo, Pillow and ffmpeg."""
import json
import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from homunculus_g1.backend import G1Backend
from homunculus.studio_host import ManualClock

OUT = Path(__file__).resolve().parent
DARK, WHITE, GRAY, GREEN = "#101922", "#f4f7fa", "#a7b9c8", "#64e8bf"
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
MONO = "/System/Library/Fonts/Menlo.ttc"


def camera(center, distance, angle, elevation):
    cam = mj.MjvCamera()
    cam.lookat[:] = center
    cam.distance, cam.azimuth, cam.elevation = distance, angle, elevation
    return cam


def render(backend, wide, detail, name, step, total, row, pos, index):
    m, d = backend._model, backend._data
    d.qpos[:] = pos
    mj.mj_forward(m, d)
    action = row["action"]
    side = "left" if action["target"].startswith("left") else "right"
    hand = d.site_xpos[backend._tool_site_ids[side]]
    finger = "posture" in action
    start = row["before"][side + "_arm"]["tool"]["position_m"]
    delta = (hand - start) * 100
    wide.update_scene(d, camera([.10, 0, .91], 1.35, 125 if name == "joints" else 160, -16))
    sign = 1 if side == "right" else -1
    if name != "joints":
        close = camera(hand, .305 if finger else .405, 180 + 20*sign, 20)
    else:
        close = camera(hand, .43, 125, -18)
    detail.update_scene(d, close)
    canvas = Image.new("RGB", (1280, 720), DARK)
    canvas.paste(Image.fromarray(wide.render()), (24, 86))
    canvas.paste(Image.fromarray(detail.render()), (746, 86))
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size=23, color=WHITE, mono=False):
        font = ImageFont.truetype(MONO if mono else FONT, size)
        draw.text((x, y), text, font=font, fill=color, anchor="lt")

    label(25, 28, "G1  /  MUJOCO", 22, GREEN, True)
    label(270, 21, row["title"], 34)
    label(1095, 30, f"STEP  {step:02} / {total:02}", 19, GRAY, True)
    label(746, 415, side.upper() + " HAND    /    " + action["profile"].split("/")[0], 18, GREEN, True)
    if finger:
        key = side + "_hand_middle_0_joint"
        q = float(d.joint(key).qpos[0])
        target = "Fingers   /   " + action["posture"]
        caption = f"Middle finger base   {q:+.2f} rad"
    elif "positions" in action:
        key, q = next(iter((action["positions"] or action["delta_positions"]).items()))
        if action["delta_positions"]:
            q += row["before"][side + "_arm"]["positions"][key]
        target = key.removeprefix(side + "_").replace("_joint", "").replace("_", " ").capitalize() + f"   /   {q:+.2f} rad"
        caption = f"Measured angle   {float(d.joint(key).qpos[0]):+.2f} rad"
    else:
        x, y, z = action["delta_pose"]["position_m"]
        target = "  /  ".join(f"{axis} {value*100:g} cm" for axis, value in
                              zip(("X", "Y", "Z"), (x, y, z)) if value)
        caption = "Both arms, fixed offset" if action["target"] == "both_hands" else "Preserve hand orientation"
    if row["state"] != "succeeded" and index >= row["terminal"]:
        caption = "Stopped · " + ((row["result"] or {}).get("reason") or row["state"]).replace("_", " ")
    label(745, 457, target, 27 if len(target) > 28 else 31)
    label(746, 510, caption, 23, GRAY)
    label(746, 576, "TOOL DISPLACEMENT   /   WORLD   /   CM", 17, GREEN, True)
    for j, axis in enumerate(("Forward", "Left", "Up")):
        x = 746 + j * 169
        label(x, 617, axis, 19, GRAY)
        label(x, 650, f"{delta[j]:+.1f}" if abs(delta[j]) >= .05 else "0.0", 30, WHITE, True)
    draw.rectangle((24, 700, 1255, 703), fill="#30404c")
    frac = np.clip((index-row["start"])/(row["terminal"]-row["start"]), 0, 1)
    draw.rectangle((24, 700, 24+int(1231*frac), 703), fill=GREEN)
    return canvas


def make_video(folder, names, *, preview=False):
    trials = {name: json.loads((folder / f"{name}.json").read_text()) for name in names}
    total = sum(map(len, trials.values()))
    with G1Backend(ManualClock(), clock_mode="stepped") as b:
        m = b._model
        m.vis.quality.offsamples = 4
        m.light_diffuse[:] *= .63
        m.light_specular[:] *= .4
        m.vis.headlight.ambient[:] = [.27, .27, .29]
        m.vis.headlight.diffuse[:] = [.34, .34, .35]
        with mj.Renderer(m, 600, 700) as wide, mj.Renderer(m, 300, 510) as detail:
            if not preview:
                proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                         "-s", "1280x720", "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "17",
                                         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(folder / "arms.mp4")],
                                        stdin=subprocess.PIPE)
            step = 0
            for name, trial in trials.items():
                data = np.load(folder / f"{name}.npz")
                assert np.isclose(data["dt"], .02)
                for row in trial:
                    step += 1
                    print(step, row["title"], flush=True)
                    for i in ([row["end"]-1] if preview else range(row["start"], row["end"], 2)):
                        frame = render(b, wide, detail, name, step, total, row, data["qpos"][i], i)
                        if preview:
                            frame.save(folder / f"step-{step:02}.png")
                        else:
                            proc.stdin.write(frame.tobytes())
            if not preview:
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    make_video(OUT, ("joints", "placement"), preview="--stills" in sys.argv)
