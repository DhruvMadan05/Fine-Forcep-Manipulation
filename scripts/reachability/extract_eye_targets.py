#!/usr/bin/env python3
"""Needle-eye targets for the real Task 1: thread through needle eyes.

In the FFM Task 1, needles stand in randomly chosen bracket holes, their eyes
turned one of two ways 90 deg apart, and a thread must go through each eye in
a given direction. In this project's sim the needles are the "eye hooks"
(adf/task1/eye_hook*.yaml, meshes/task1/eye hook.STL): a ring on a shank. The
shank goes through a bracket hole and the ring stands inside the L.

This script takes
  - the bracket holes from config/task1_targets.yaml (written for the STL at
    true size), rescaled to the bracket's scale in adf/task1/needle_bracket.yaml;
  - the ring (centre, opening, thickness) and shank from the eye hook STL;
  - how far the eye stands off the plate, from where the eye hook ADFs put the
    hooks relative to the bracket,
and writes config/task1_eye_targets.yaml: for every hole, 4 cases -
eye horizontal or vertical, threaded in either direction. Each case gives the
eye centre, the threading direction (along the eye's axis) and the ring
thickness; two_psm.py turns that into the inserting arm's target (jaw tip
just before the ring, pointing along the threading direction) and the
receiving arm's (just past the ring, pointing back at the eye).

Positions are in the bracket frame in metres, at the sim's scale.

Usage:
    python3 scripts/reachability/extract_eye_targets.py
"""
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stl_mesh import TriMesh  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HOLES = ROOT / "config" / "task1_targets.yaml"
BRACKET_ADF = ROOT / "adf" / "task1" / "needle_bracket.yaml"
HOOK_ADFS = sorted((ROOT / "adf" / "task1").glob("eye_hook*.yaml"))
HOOK_STL = ROOT / "meshes" / "task1" / "eye hook.STL"
OUT = ROOT / "config" / "task1_eye_targets.yaml"


def adf_pose(path):
    """(position, rotation matrix, mesh scale, mesh name) of an ADF's body.
    AMBF orientation r/p/y = rotations about fixed x, y, z."""
    doc = yaml.safe_load(Path(path).read_text())
    body = next(v for k, v in doc.items() if k.startswith("BODY"))
    loc = body["location"]
    p = np.array([loc["position"][k] for k in "xyz"], float)
    o = loc["orientation"]
    R = Rotation.from_euler("xyz", [o["r"], o["p"], o["y"]]).as_matrix()
    return p, R, float(body["scale"]), body["mesh"]


def hook_geometry(stl):
    """Ring centre, ring axis, opening diameter, thickness and shank end, in
    the hook's STL frame (mm). The shank runs along the STL's longest axis;
    the ring's opening is found as the enclosed gap in its silhouette."""
    m = TriMesh.from_stl(stl)
    v = m.tri.reshape(-1, 3)
    lo, hi = v.min(0), v.max(0)
    ext = hi - lo
    long_ax = int(np.argmax(ext))
    thin_ax = int(np.argmin(ext))                       # ring axis = thinnest direction
    other = 3 - long_ax - thin_ax
    step = 0.25
    a = np.arange(lo[long_ax] + step / 2, hi[long_ax], step)
    b = np.arange(lo[other] + step / 2, hi[other], step)
    A, B = np.meshgrid(a, b)
    o = np.zeros((A.size, 3))
    o[:, long_ax], o[:, other] = A.ravel(), B.ravel()
    o[:, thin_ax] = lo[thin_ax] - 1.0
    d = np.zeros_like(o)
    d[:, thin_ax] = 1.0
    solid = np.isfinite(m.ray_hits(o, d)).reshape(A.shape)
    lab, n = label(~solid)
    edge = set(lab[0]) | set(lab[-1]) | set(lab[:, 0]) | set(lab[:, -1])
    inner = np.isin(lab, [k for k in range(1, n + 1) if k not in edge])
    centre = np.zeros(3)
    centre[long_ax], centre[other] = A[inner].mean(), B[inner].mean()
    centre[thin_ax] = (lo[thin_ax] + hi[thin_ax]) / 2
    opening = 2 * np.sqrt(inner.sum() * step ** 2 / np.pi)
    # the shank end is the end of the long axis away from the ring
    far = hi[long_ax] if abs(hi[long_ax] - centre[long_ax]) > abs(lo[long_ax] - centre[long_ax]) \
        else lo[long_ax]
    shank_end = centre.copy()
    shank_end[long_ax] = far
    axis = np.zeros(3)
    axis[thin_ax] = 1.0
    return {"centre": centre, "axis": axis, "opening": opening, "thickness": ext[thin_ax],
            "shank_end": shank_end}


def main():
    holes_doc = yaml.safe_load(HOLES.read_text())
    stl_scale = holes_doc["bracket"]["scale"]           # scale the hole file was made for
    pB, RB, sB, _ = adf_pose(BRACKET_ADF)
    k = sB / stl_scale                                  # sim bracket vs hole file
    g = hook_geometry(HOOK_STL)

    holes = [t for t in holes_doc["targets"] if t["type"] == "hole"]
    H = np.array([t["position"] for t in holes]) * k
    Hax = np.array([t["approach"] for t in holes])

    # where the eye hook ADFs put each eye relative to its hole
    offsets = []
    placed = []
    for path in HOOK_ADFS:
        p, R, s, _ = adf_pose(path)
        to_bracket = lambda x: RB.T @ (p + R @ (np.asarray(x) * s) - pB)   # noqa: E731  (m)
        c, end = to_bracket(g["centre"]), to_bracket(g["shank_end"])
        i = int(np.argmin(np.linalg.norm(H - end, axis=1) + np.linalg.norm(H - c, axis=1)))
        inward = -Hax[i]
        offsets.append(float((c - H[i]) @ inward))
        eye_ax = RB.T @ R @ g["axis"]
        placed.append({"adf": path.name, "hole": holes[i]["id"],
                       "orientation": "vertical" if abs(eye_ax[2]) > 0.9 else "horizontal",
                       "eye_centre_off_axis_mm": round(float(np.linalg.norm(
                           np.cross(c - H[i], inward))) * 1000, 1)})
    eye_off = float(np.median(offsets))
    hook_s = adf_pose(HOOK_ADFS[0])[2]
    half_t = g["thickness"] * hook_s / 2

    cases = []
    for h, pos, ax in zip(holes, H, Hax):
        inward = -ax
        c = pos + eye_off * inward
        horiz = np.cross([0.0, 0.0, 1.0], ax)
        horiz /= np.linalg.norm(horiz)
        for orient, e in (("h", horiz), ("v", np.array([0.0, 0.0, 1.0]))):
            for sign, sname in ((1, "+"), (-1, "-")):
                d = sign * e
                cases.append({"id": f"{h['id']}_{orient}{sname}", "type": "hole",
                              "plate": h["plate"], "hole": h["id"],
                              "orientation": "horizontal" if orient == "h" else "vertical",
                              "direction": ("up" if sign > 0 else "down") if orient == "v"
                              else _compass(d),
                              "hole_position": pos.round(6).tolist(),
                              "position": c.round(6).tolist(),       # eye centre
                              "eye_direction": d.round(6).tolist(),  # thread travel
                              "eye_half_thickness": round(float(half_t), 6)})

    boxes = [{"name": b["name"], "min": (np.array(b["min"]) * k).round(6).tolist(),
              "max": (np.array(b["max"]) * k).round(6).tolist()}
             for b in holes_doc["collision_boxes"]]
    doc = {
        "_comment": "Generated by scripts/reachability/extract_eye_targets.py. Needle-eye "
                    "threading cases for Task 1: every bracket hole with an eye hook in it, eye "
                    "horizontal or vertical, threaded either way. Bracket frame, metres, at the "
                    "sim's bracket scale. 'position' is the eye centre, 'eye_direction' the "
                    "direction the thread travels through it.",
        "bracket": {"stl": holes_doc["bracket"]["stl"], "adf": "adf/task1/needle_bracket.yaml",
                    "scale": sB, "base_z": float(holes_doc["bracket"]["base_z"] * k)},
        "eye_hook": {"stl": "meshes/task1/eye hook.STL", "scale": hook_s,
                     "opening_diameter_m": round(float(g["opening"]) * hook_s, 5),
                     "ring_thickness_m": round(float(g["thickness"]) * hook_s, 5),
                     "eye_centre_from_inner_face_m": round(eye_off, 5),
                     "measured_from": placed},
        "targets": cases,
        "collision_boxes": boxes,
    }
    OUT.write_text(yaml.safe_dump(doc, sort_keys=False, width=100))
    print(f"Bracket scale {sB} ({k:g}x the hole file); eye opening "
          f"{g['opening'] * hook_s * 1000:.1f} mm, ring {g['thickness'] * hook_s * 1000:.1f} mm "
          f"thick, eye centre {eye_off * 1000:.1f} mm in front of the inner face "
          f"(from {len(placed)} hooks: {', '.join(f'{o * 1000:.1f}' for o in offsets)} mm)")
    for p in placed:
        print(f"  {p['adf']}: {p['hole']}, eye {p['orientation']}, "
              f"{p['eye_centre_off_axis_mm']} mm off the hole axis")
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(holes)} holes x 4 = {len(cases)} cases")


def _compass(d):
    names = {(1, 0): "+x", (-1, 0): "-x", (0, 1): "+y", (0, -1): "-y"}
    return names.get((int(round(d[0])), int(round(d[1]))), "horizontal")


if __name__ == "__main__":
    main()
