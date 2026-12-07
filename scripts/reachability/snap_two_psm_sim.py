#!/usr/bin/env python3
"""Screenshots of a two-PSM placement in the AMBF simulator.

Builds the same scene as validate_two_psm_sim.py (both PSMs at the
placement's poses, the bracket on its table) plus, for needle-eye runs, the
eye hook standing in the chosen case's hole. It then opens the simulator with
its own cameras (a close-up of the bracket and an overview), drives both arms
to the case's joint values from holes.csv and saves each camera's window as a
PNG.

The case defaults to the typical one (median arm-to-arm gap, as in the
report's layout.png); --hole picks another (an id from holes.csv).

Needs a display (the window is grabbed with xwd) and the AMBF workspace:
    source scripts/env.sh
    python3 scripts/reachability/snap_two_psm_sim.py --name eye_table_clear
Writes results/reachability/two_psm/<name>/sim_<view>.png.
"""
import argparse
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_two_psm_sim as v  # noqa: E402

# camera offsets from the look-at point (m), per view; azimuth is added
# (horizontal distance, height); "top" looks straight down, +y up in the image
VIEWS = {"closeup": (0.32, 0.34), "overview": (1.5, 0.9), "top": (0.0, 2.2)}


def hook_adf(hole, path):
    """ADF for the eye hook standing in this case's hole (world frame)."""
    from extract_eye_targets import HOOK_STL, hook_geometry
    g = hook_geometry(HOOK_STL)
    c = np.asarray(hole["position"], float)
    d = np.asarray(hole["eye_direction"], float)
    u = np.asarray(hole["hole_position"], float) - c
    u /= np.linalg.norm(u)
    su = g["shank_end"] - g["centre"]
    su /= np.linalg.norm(su)
    A = np.stack([su, g["axis"], np.cross(su, g["axis"])], 1)
    B = np.stack([u, d, np.cross(u, d)], 1)
    M = B @ A.T                                   # STL axes -> bracket axes (as needle_tri)
    T = np.eye(4)
    T[:3, :3] = M
    T[:3, 3] = c - M @ g["centre"] * 0.001 + v.WORLD_BRACKET
    doc = {"bodies": ["BODY needle"], "joints": [], "namespace": "/ambf/env/validation/",
           "high resolution path": str((v.REPO_ROOT / "meshes" / "task1").resolve()) + "/",
           "low resolution path": str((v.REPO_ROOT / "meshes" / "task1").resolve()) + "/",
           "BODY needle": {"name": "needle", "mesh": "eye hook.STL", "mass": 0.0, "scale": 0.001,
                           "location": v.ambf_loc(T), "collision groups": [0],
                           "color components": {"ambient": {"level": 1.0},
                                                "diffuse": {"r": 0.55, "g": 0.2, "b": 0.75},
                                                "specular": {"r": 1.0, "g": 1.0, "b": 1.0},
                                                "transparency": 1.0}}}
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def launch_file(tmp, look, azimuth_deg):
    """A launch file whose world has one camera (window) per view."""
    import generate_adfs as ga
    desc = ga.ambf_models_dir(ga.get_ambf_ws()) / "descriptions"
    stock = yaml.safe_load((desc / "launch.yaml").read_text())
    wfile = (desc / stock["world config"]).resolve()
    world = yaml.safe_load(wfile.read_text())
    # keep the stock world as it is (AMBF crashes on a world without its
    # usual entries); only make the paths absolute and replace the cameras
    world["environment"] = str((wfile.parent / world["environment"]).resolve())
    template = world["camera1"]
    world["cameras"] = []
    az = np.deg2rad(azimuth_deg)
    for i, (name, (dist, h)) in enumerate(VIEWS.items()):
        key = f"camera{i + 1}"
        loc = look + np.array([dist * np.cos(az), dist * np.sin(az), h])
        world["cameras"].append(key)
        world[key] = dict(template, name=name,
                          location=dict(zip("xyz", map(float, loc))),
                          up={"x": 0.0, "y": 1.0, "z": 0.0} if dist == 0 else
                          {"x": 0.0, "y": 0.0, "z": 1.0},
                          **{"look at": dict(zip("xyz", map(float, look))),
                             "clipping plane": {"near": 0.01, "far": 10.0}})
    wpath = tmp / "world.yaml"
    wpath.write_text(yaml.safe_dump(world, sort_keys=False))
    launch = dict(stock, **{"world config": str(wpath),
                            "color config": str((desc / stock["color config"]).resolve()),
                            "input devices config": str((desc / stock["input devices config"])
                                                        .resolve()),
                            "multibody configs": []})
    lpath = tmp / "launch.yaml"
    lpath.write_text(yaml.safe_dump(launch, sort_keys=False))
    return lpath


def read_xwd(path):
    """Minimal XWD (ZPixmap, 32 bpp TrueColor) reader -> RGB array."""
    d = Path(path).read_bytes()
    h = struct.unpack(">25I", d[:100])
    header_size, w, ht, byte_order, bpp, bpl, ncolors = h[0], h[4], h[5], h[7], h[11], h[12], h[19]
    masks = h[14], h[15], h[16]
    raw = np.frombuffer(d[header_size + ncolors * 12:][:bpl * ht], np.uint8).reshape(ht, bpl)
    px = raw[:, :w * bpp // 8].copy().view("<u4" if byte_order == 0 else ">u4")

    def ch(m):
        return ((px & m) >> ((m & -m).bit_length() - 1)).astype(np.uint8)
    return np.dstack([ch(m) for m in masks])


def windows():
    out = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True, text=True).stdout
    found = {}
    for line in out.splitlines():
        if "AMBF Simulator Window" in line:
            wid = line.split()[0]
            name = line.split('"')[1]
            found[name] = wid
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="default", help="two_psm.py results folder name")
    ap.add_argument("--hole", help="Case id from holes.csv (default: the typical case)")
    ap.add_argument("--azimuth", type=float,
                    help="Camera direction from the bracket, deg (0 = +x, 90 = +y); default: "
                         "the direction furthest from both arms on the"
                         " open side of the L")
    args = ap.parse_args()

    run_dir = v.RESULTS / args.name
    cfg = yaml.safe_load((v.REPO_ROOT / "config" / "reachability.yaml").read_text())
    placement = yaml.safe_load((run_dir / "placement.yaml").read_text())
    for k, val in placement.get("settings", {}).items():
        (cfg if k in cfg else cfg["two_psm"])[k] = val
    from two_psm import load_targets
    targets_doc = load_targets(cfg["two_psm"])
    v.BRACKET_SCALE = float(targets_doc["bracket"]["scale"])
    v.EYE = any("eye_direction" in t for t in targets_doc["targets"])
    targets = {t["id"]: t for t in targets_doc["targets"]}
    poses = {a: [placement["arms"][a]["bracket_frame"][k] for k in v.PARAM_NAMES] for a in v.ARMS}

    plan = v.load_plan(run_dir, 1)
    if args.hole:
        step = next(p for p in plan if p["hole"] == args.hole)
    else:
        gaps = np.array([p["capsule_gap_mm"] for p in plan])
        step = plan[int(np.argsort(gaps)[len(gaps) // 2])]
    hole = targets[step["hole"]]
    print(f"Case {step['hole']} ({step['role']}), capsule gap {step['capsule_gap_mm']:.1f} mm")

    # the AMBF tool is shorter than the dVRK one; use the offset the sim
    # validation measured if there is one
    samples = run_dir / "sim_validation" / "samples.json"
    offset = json.loads(samples.read_text())["insertion_offset_m"] if samples.exists() else 0.0075

    tmp = Path(tempfile.mkdtemp(prefix="two_psm_snap_"))
    scene_dir = v.REPO_ROOT / "adf" / "generated" / f"two_psm_{args.name}"
    paths = v.build_scene(poses, scene_dir, cfg["two_psm"]["table_half_size_m"])
    if v.EYE:
        paths.append(hook_adf(hole, scene_dir / "needle.yaml"))
    look = np.asarray(hole["position"], float) + v.WORLD_BRACKET
    look[2] = v.WORLD_BRACKET[2] + 0.06
    az = args.azimuth
    if az is None:
        # look from where neither arm is: the direction furthest (in angle)
        # from both RCMs, as seen from above the bracket
        # (each arm is its RCM plus a body reaching ~0.35 m back from it)
        arm_az = []
        for a in v.ARMS:
            rcm = np.asarray(poses[a][:2]) - (look[:2] - v.WORLD_BRACKET[:2])
            h = np.deg2rad(placement["arms"][a]["plain"]["arm_body_heading_deg"])
            for p in (rcm, rcm + 0.35 * np.array([np.cos(h), np.sin(h)])):
                arm_az.append(np.arctan2(p[1], p[0]))
        # only from the open side of the L (+x, -y in the bracket frame), or
        # the plates hide the needle
        cand = np.deg2rad(np.arange(-100, 15, 5))
        sep = np.min([np.abs(np.angle(np.exp(1j * (cand - b)))) for b in arm_az], axis=0)
        az = float(np.rad2deg(cand[np.argmax(sep)]))
        print(f"Camera azimuth {az:.0f} deg")
    lpath = launch_file(tmp, look, az)

    before = set(windows().values())
    cmd = ["ambf_simulator", "--launch_file", str(lpath), "-a", ",".join(map(str, paths))]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    try:
        from ambf_client import Client
        client = Client("two_psm_snap")
        client.connect()
        t0 = time.time()
        base = {}
        while time.time() - t0 < 60:
            base = {a: client.get_obj_handle(f"{a}/baselink") for a in v.ARMS}
            if all(base.values()) and all(set(v.JOINTS) <= set(b.get_joint_names() or [])
                                          for b in base.values()):
                break
            time.sleep(1.0)
        else:
            raise RuntimeError("simulator objects did not appear within 60 s")
        qs = {}
        for a in v.ARMS:
            q = v.sim_joint_cmd(np.asarray(step["q"][a], float))
            q[2] = min(q[2] + offset, 0.24)
            qs[a] = q
        # ease in from zero so the arms don't swing through the bracket
        for k in range(1, 101):
            f = 0.5 - 0.5 * np.cos(np.pi * k / 100)
            for a in v.ARMS:
                for n, val in zip(v.JOINTS, f * qs[a]):
                    base[a].set_joint_pos(n, float(val))
                base[a].set_joint_pos(v.JAW2, float(-f * qs[a][5]))
            time.sleep(0.04)
        for _ in range(100):
            for a in v.ARMS:
                for n, val in zip(v.JOINTS, qs[a]):
                    base[a].set_joint_pos(n, float(val))
                base[a].set_joint_pos(v.JAW2, float(-qs[a][5]))
            time.sleep(0.04)
        wins = {n: w for n, w in windows().items() if w not in before}
        if not wins:
            raise RuntimeError("no AMBF window found (is there a display?)")
        for i, (name, wid) in enumerate(sorted(wins.items())):
            view = list(VIEWS)[i] if i < len(VIEWS) else f"view{i}"
            xwd = tmp / f"{view}.xwd"
            subprocess.run(["xwd", "-silent", "-id", wid, "-out", str(xwd)], check=True)
            out = run_dir / f"sim_{view}.png"
            Image.fromarray(read_xwd(xwd)).save(out)
            print(f"Wrote {out.relative_to(v.REPO_ROOT)} ({name})")
        client.clean_up()
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
