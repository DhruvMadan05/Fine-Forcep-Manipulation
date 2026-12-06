#!/usr/bin/env python3
"""Generate per-arm AMBF Description Files (ADFs) from the stock PSM/MTM
models shipped with AMBF, per config/arms.yaml.

Each generated ADF is a copy of the stock blender-<source_model>.yaml with:
  - a unique "namespace" (so the 4 arms don't collide on ROS topics)
  - every body's world position shifted by "world_offset" (so they don't
    spawn on top of each other)
  - "high/low resolution path" rewritten to go through the
    adf/generated/ambf_models symlink (-> $AMBF_WS/.../ambf_models), since
    the generated file lives outside the AMBF models tree

AMBF resolves mesh paths relative to the ADF file and does not expand
environment variables, so the symlink is what keeps the generated ADFs free
of machine-specific paths: the only place the AMBF location lives is
AMBF_WS in .env, and the symlink is recreated from it on every run.

Run directly to (re)generate everything; prints the comma-separated list of
generated file paths on the last line of stdout, for use by launch_sim.sh.
"""

import argparse
import os
import sys
import math
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
GENERATED_DIR = REPO_ROOT / "adf" / "generated"
MODELS_LINK_NAME = "ambf_models"


def get_ambf_ws() -> Path:
    ambf_ws = os.environ.get("AMBF_WS")
    if not ambf_ws:
        sys.exit("ERROR: AMBF_WS is not set. source scripts/env.sh first.")
    ambf_ws = Path(ambf_ws).expanduser().resolve()
    if not (ambf_ws / "install" / "setup.bash").exists():
        sys.exit(f"ERROR: {ambf_ws} doesn't look like a built AMBF workspace "
                  f"(missing install/setup.bash).")
    return ambf_ws


def ambf_models_dir(ambf_ws: Path) -> Path:
    return ambf_ws / "src" / "ambf" / "core" / "ambf_models"


def link_ambf_models(ambf_ws: Path, out_dir: Path) -> Path:
    """(Re)create out_dir/ambf_models -> $AMBF_WS/.../ambf_models."""
    target = ambf_models_dir(ambf_ws)
    if not target.is_dir():
        sys.exit(f"ERROR: AMBF models dir not found: {target}")
    out_dir.mkdir(parents=True, exist_ok=True)
    link = out_dir / MODELS_LINK_NAME
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        sys.exit(f"ERROR: {link} exists and is not a symlink; remove it and re-run.")
    link.symlink_to(target, target_is_directory=True)
    return link


def stock_model_path(ambf_ws: Path, source_model: str) -> Path:
    path = (ambf_models_dir(ambf_ws) / "descriptions"
            / "multi-bodies" / "robots" / f"blender-{source_model}.yaml")
    if not path.exists():
        sys.exit(f"ERROR: stock ADF not found: {path}")
    return path


def overwrite_namespaces(node, new_namespace):
    """Stock ADFs can carry a per-body 'namespace' override in addition to
    the top-level one (e.g. target_fk in blender-psm.yaml); walk the whole
    doc so no leftover instance gets stamped with the stock namespace."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "namespace":
                node[key] = new_namespace
            else:
                overwrite_namespaces(value, new_namespace)
    elif isinstance(node, list):
        for item in node:
            overwrite_namespaces(item, new_namespace)


def generate_one(ambf_ws: Path, arm: dict, out_dir: Path) -> Path:
    src_path = stock_model_path(ambf_ws, arm["source_model"])
    with open(src_path) as f:
        doc = yaml.safe_load(f)

    src_dir = src_path.parent
    models_root = ambf_models_dir(ambf_ws).resolve()

    for key in ("high resolution path", "low resolution path"):
        rel = doc.get(key)
        if rel:
            mesh_dir = (src_dir / rel).resolve()
            try:
                inside = mesh_dir.relative_to(models_root)
            except ValueError:
                sys.exit(f"ERROR: {src_path} '{key}' points outside {models_root}: {mesh_dir}")

            # Relative to the generated ADF (AMBF resolves it that way),
            # routed through the ambf_models symlink next to it.
            doc[key] = f"{MODELS_LINK_NAME}/{inside.as_posix()}/"

    overwrite_namespaces(doc, arm["namespace"])

    # ---------------------------------------------------------
    # ORIGINAL POSITION OFFSET CODE
    # ---------------------------------------------------------

    offset = arm.get("world_offset", {})
    dx, dy, dz = offset.get("x", 0.0), offset.get("y", 0.0), offset.get("z", 0.0)

    for body_key in doc.get("bodies", []):
        body = doc.get(body_key)

        if not isinstance(body, dict):
            continue

        pos = body.get("location", {}).get("position")

        if pos:
            pos["x"] = pos.get("x", 0.0) + dx
            pos["y"] = pos.get("y", 0.0) + dy
            pos["z"] = pos.get("z", 0.0) + dz

    # ---------------------------------------------------------
    # NEW CODE: ROTATE MANIPULATOR AROUND ITS BASE
    # ---------------------------------------------------------

    yaw_deg = arm.get("yaw_offset_deg", 0.0)
    yaw = math.radians(yaw_deg)

    if yaw != 0.0:

        # Identify the manipulator's root body
        root_key = f"BODY {arm['root_body']}"
        root = doc[root_key]

        # Use root position as the rotation pivot
        pivot = root["location"]["position"]

        px = pivot["x"]
        py = pivot["y"]

        # Rotation matrix components
        c = math.cos(yaw)
        s = math.sin(yaw)

        # Rotate every body around the base
        for body_key in doc.get("bodies", []):
            body = doc.get(body_key)

            if not isinstance(body, dict):
                continue

            location = body.get("location", {})
            pos = location.get("position")

            if pos is not None:

                # Position relative to the base
                x = pos["x"] - px
                y = pos["y"] - py

                # Apply rotation around Z-axis
                pos["x"] = px + c*x - s*y
                pos["y"] = py + s*x + c*y

            # Update the body's initial yaw orientation
            orientation = location.get("orientation")

            if orientation is not None:
                orientation["y"] = orientation.get("y", 0.0) + yaw

    # ---------------------------------------------------------
    # ORIGINAL ADF GENERATION CODE
    # ---------------------------------------------------------

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{arm['name']}.yaml"

    with open(out_path, "w") as f:
        yaml.dump(doc, f, sort_keys=False)

    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms-config", default=str(REPO_ROOT / "config" / "arms.yaml"))
    parser.add_argument("--out-dir", default=str(GENERATED_DIR))
    args = parser.parse_args()

    ambf_ws = get_ambf_ws()

    with open(args.arms_config) as f:
        arms = yaml.safe_load(f)["arms"]

    out_dir = Path(args.out_dir)
    link_ambf_models(ambf_ws, out_dir)

    generated = []

    for arm in arms:
        out_path = generate_one(ambf_ws, arm, out_dir)
        print(f"Generated {out_path}", file=sys.stderr)
        generated.append(str(out_path))

    print(",".join(generated))


if __name__ == "__main__":
    main()
