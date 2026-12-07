"""Plate maps for needle-eye results: one panel per eye case (turn and thread
direction) and plate, each dot a bracket hole, coloured by a value or a
category. Shared by the eye analyses (feasibility, dexterity, trials, camera)."""
import numpy as np

from two_psm_report import EYE_CASES, _case_title, _eye_case


def case_maps(path, cases, title, values=None, categories=None, styles=None, cmap="viridis",
              vmin=None, vmax=None, cbar_label="", counts=None):
    """cases: eye-case dicts (from config/task1_eye_targets.yaml).
    Either `values` (float per case, NaN = not applicable, drawn as grey x) with
    a colour map, or `categories` (str per case) with `styles` =
    {category: (label, colour, marker)}. `counts(sel)` -> panel subtitle."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plates = sorted({c["plate"] for c in cases})
    kind = [_eye_case(c) for c in cases]
    pos = np.array([c["hole_position"] for c in cases]) * 1000
    fig, axes = plt.subplots(len(EYE_CASES), len(plates), figsize=(13, 4.3 * len(EYE_CASES)),
                             squeeze=False)
    sc = None
    for i, (orient, sign) in enumerate(EYE_CASES):
        for j, plate in enumerate(plates):
            ax = axes[i, j]
            sel = np.array([c["plate"] == plate and k == (orient, sign)
                            for c, k in zip(cases, kind)])
            along = 1 if plate == "plate_x" else 0
            if values is not None:
                v = np.asarray(values, float)
                m = sel & np.isfinite(v)
                sc = ax.scatter(pos[m, along], pos[m, 2], c=v[m], cmap=cmap, vmin=vmin, vmax=vmax,
                                s=22, edgecolors="white", lw=0.3)
                m = sel & ~np.isfinite(v)
                ax.scatter(pos[m, along], pos[m, 2], c="#bbbbbb", marker="x", s=16, lw=1)
            else:
                cat = np.asarray(categories)
                for key, (label, col, mk) in styles.items():
                    m = sel & (cat == key)
                    ax.scatter(pos[m, along], pos[m, 2], c=col, marker=mk,
                               s=22 if mk in "os" else 20, lw=1.2 if mk == "x" else 0.3,
                               edgecolors="white" if mk in "os" else None)
            sub = f" - {counts(sel)}" if counts else ""
            ax.set_title(f"{plate}: {_case_title(plate, orient, sign)}{sub}", fontsize=10)
            ax.set_xlabel(f"position along the plate, {'y' if along == 1 else 'x'} (mm)")
            ax.set_ylabel("hole height (mm)")
            ax.set_aspect("equal")
            ax.grid(alpha=0.25)
    if values is not None and sc is not None:
        fig.colorbar(sc, ax=axes, shrink=0.5, label=cbar_label)
    else:
        handles = [Line2D([], [], ls="", marker=mk, color=col, ms=8,
                          mec="white" if mk in "os" else col, label=label)
                   for label, col, mk in styles.values()]
        fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), fontsize=9,
                   frameon=False)
    fig.suptitle(title + "\n(each dot is a bracket hole with a needle in it; each plate seen from "
                 "inside the L; one row per eye turn and thread direction)", fontsize=12)
    if values is None:
        fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


CASE_NAMES = {("horizontal", 1): "eye horizontal, one way along the plate",
              ("horizontal", -1): "eye horizontal, the other way",
              ("vertical", 1): "eye vertical (lying flat), thread going up",
              ("vertical", -1): "eye vertical (lying flat), thread going down"}


def case_kind(c):
    return _eye_case(c)
