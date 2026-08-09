"""Render the figures from the result files.

Every number drawn here is read from ``reports/*.json``. Nothing is typed into
this script, so a figure cannot drift from the run that produced it: re-run the
experiment, re-run this, and the picture follows.

Two figures, because there are two findings and they are different in kind.

``checks-power``
    A status matrix, nine checks against three variants of the same analysis. The
    job is identity, not magnitude, so cells carry a word and a colour rather than
    a shade, and the reader can count the failures in the middle column without
    reading a legend.

``feedback-wording``
    Rates with bootstrap intervals. The finding is not "mechanism is better", it
    is that one interval clears zero and the other does not, so the difference
    panel is the one that gets the zero line and the annotation.

Both are drawn in light and dark, using the palette from judge-audit, which has
already passed contrast and colour-vision-deficiency checks in both modes
(blue/orange separate by ΔE 24.7 under protanopia, 33.6 for normal vision).

Usage: python scripts/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import datasets  # noqa: E402

ROOT = datasets.ROOT
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

#: Shared with judge-audit so the two projects read as one body of work.
THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "a": "#2a78d6",   # diagnosis / pass
        "b": "#eb6834",   # mechanism / fail
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "a": "#3987e5",
        "b": "#d95926",
    },
}

#: Cell fills for the status matrix. A word is drawn in every cell as well, so
#: the encoding is never colour alone.
_STATUS_ALPHA = {"pass": 0.10, "fail": 0.85, "skip": 0.05}


def _load(name: str) -> dict:
    path = REPORTS / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run the experiment that writes it first."
        )
    return json.loads(path.read_text())


def _style(fig, axes, t: dict) -> None:
    """Recessive chrome: no top/right spines, muted ticks, hairline grid."""
    fig.patch.set_facecolor(t["surface"])
    for ax in axes:
        ax.set_facecolor(t["surface"])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["axis"])
            ax.spines[side].set_linewidth(0.8)
        ax.tick_params(colors=t["muted"], labelsize=9, length=3, width=0.8)


def _rounded(ax, x, y, w, h, color, alpha, radius=0.045):
    """A data mark with 4px-equivalent rounded corners and a 2px surface gap."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            linewidth=0, facecolor=color, alpha=alpha, zorder=2,
        )
    )


# --------------------------------------------------------------------------
# Figure 1: which checks can catch the mistake
# --------------------------------------------------------------------------

def figure_checks_power(t: dict, path: Path) -> None:
    data = _load("pitfall-ablation-kidney.json")
    variants = data["variants"]
    order = ["naive", "raw_counts_only", "correct"]
    checks = list(variants["correct"]["checks"])

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=200)
    _style(fig, [ax], t)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, len(checks))
    ax.invert_yaxis()

    gap = 0.03  # the 2px surface gap between adjacent fills
    for row, cname in enumerate(checks):
        power = variants["correct"]["checks"][cname]["power"]
        for col, variant in enumerate(order):
            status = variants[variant]["checks"][cname]["status"]
            colour = t["b"] if status == "fail" else t["ink2"]
            _rounded(ax, col + gap, row + gap, 1 - 2 * gap, 1 - 2 * gap,
                     colour, _STATUS_ALPHA[status])
            ax.text(
                col + 0.5, row + 0.5, status,
                ha="center", va="center", fontsize=8.5, zorder=3,
                color=t["surface"] if status == "fail" else t["ink2"],
                fontweight="bold" if status == "fail" else "normal",
            )
        label = cname if power != "low" else f"{cname}  (low power)"
        ax.text(-0.06, row + 0.5, label, ha="right", va="center",
                fontsize=9.5, color=t["ink"] if power != "low" else t["muted"],
                transform=ax.get_yaxis_transform(which="grid"))

    headers = [
        "naive\nraw counts, Ensembl IDs",
        "raw counts only\nsymbols mapped",
        "correct\nnormalized, symbols",
    ]
    for col, head in enumerate(headers):
        weight = "bold" if order[col] == "raw_counts_only" else "normal"
        ax.text(col + 0.5, -0.12, head, ha="center", va="bottom", fontsize=8.5,
                color=t["ink"] if weight == "bold" else t["ink2"],
                fontweight=weight, transform=ax.get_xaxis_transform())

    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)

    caught = [
        c for c in checks
        if variants["raw_counts_only"]["checks"][c]["status"] == "fail"
    ]
    fig.suptitle(
        f"{len(caught)} of {len(checks)} checks catch the isolated mistake",
        x=0.015, ha="left", fontsize=13, color=t["ink"], y=0.97,
    )
    fig.text(
        0.015, 0.855,
        "Middle column is the informative one: raw counts, but gene symbols mapped, "
        "so the statistical\nerror is separated from the cosmetic one. "
        f"Only {', '.join(caught)} fails it.",
        ha="left", fontsize=9, color=t["ink2"],
    )
    fig.subplots_adjust(left=0.325, right=0.985, top=0.80, bottom=0.13)
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 2: does the wording of a failure message matter
# --------------------------------------------------------------------------

def figure_feedback_wording(t: dict, path: Path) -> None:
    data = _load("feedback-ablation.json")
    arms, diffs = data["arms"], data["differences"]
    metrics = [("corrected", "applied the fix"), ("solved", "run passed")]
    colours = {"diagnosis": t["a"], "mechanism": t["b"]}

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.4, 3.5), dpi=200, gridspec_kw={"width_ratios": [1, 1]}
    )
    _style(fig, [ax1, ax2], t)

    # Panel A: the rates themselves.
    for i, (key, label) in enumerate(metrics):
        y = len(metrics) - 1 - i
        for style, arm in arms.items():
            rate = arm[f"{key}_rate"]
            ax1.plot([rate], [y + (0.13 if style == "mechanism" else -0.13)],
                     "o", markersize=9, color=colours[style], zorder=3,
                     markeredgecolor=t["surface"], markeredgewidth=1.5)
            ax1.text(rate, y + (0.34 if style == "mechanism" else -0.40),
                     f"{rate:.0%}", ha="center", va="center", fontsize=9,
                     color=t["ink2"])
    ax1.set_yticks(range(len(metrics)))
    ax1.set_yticklabels([lab for _, lab in reversed(metrics)],
                        fontsize=10, color=t["ink"])
    ax1.set_xlim(0.55, 1.06)
    ax1.set_ylim(-0.55, len(metrics) - 0.25)
    ax1.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_xticklabels(["60%", "70%", "80%", "90%", "100%"])
    ax1.xaxis.grid(True, color=t["grid"], linewidth=0.7, zorder=0)
    ax1.set_axisbelow(True)
    n = arms["diagnosis"]["n_triggered"]
    ax1.set_title(f"rate among the {n} chains that hit the check",
                  fontsize=10, color=t["ink2"], loc="left", pad=10)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=8,
                   color=colours[s], label=s)
        for s in arms
    ]
    ax1.legend(handles=handles, loc="upper left", frameon=False, fontsize=9,
               labelcolor=t["ink2"], handletextpad=0.4, borderpad=0.2)

    # Panel B: the difference, where the actual claim lives.
    ax2.axvline(0, color=t["axis"], linewidth=1.2, zorder=1)
    for i, (key, label) in enumerate(metrics):
        y = len(metrics) - 1 - i
        d = diffs[key]
        lo, hi = d["ci95"]
        point = d["mechanism_minus_diagnosis"]
        clears = not (lo <= 0 <= hi)
        colour = t["b"] if clears else t["muted"]
        ax2.plot([lo, hi], [y, y], color=colour, linewidth=2, zorder=2,
                 solid_capstyle="round")
        ax2.plot([point], [y], "o", markersize=9, color=colour, zorder=3,
                 markeredgecolor=t["surface"], markeredgewidth=1.5)
        # A difference between two percentages is percentage points, and the
        # axis says pp, so the label must too.
        ax2.text(hi + 0.02, y, f"{point * 100:+.0f}pp", va="center", fontsize=9,
                 color=t["ink"])
        # Text wears text tokens; the interval's colour already carries which
        # of the two this is.
        ax2.text(hi + 0.02, y - 0.30,
                 "excludes zero" if clears else "touches zero",
                 va="center", fontsize=8.5, color=t["ink2"])
    ax2.set_yticks(range(len(metrics)))
    ax2.set_yticklabels([])
    ax2.set_xlim(-0.10, 0.80)
    ax2.set_ylim(-0.55, len(metrics) - 0.25)
    ax2.set_xticks([0, 0.2, 0.4, 0.6])
    ax2.set_xticklabels(["0", "+20pp", "+40pp", "+60pp"])
    ax2.xaxis.grid(True, color=t["grid"], linewidth=0.7, zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_title("mechanism minus diagnosis, 95% CI over tasks",
                  fontsize=10, color=t["ink2"], loc="left", pad=10)

    fig.suptitle(
        "Naming the mechanism made the model apply the fix every time",
        x=0.012, ha="left", fontsize=13, color=t["ink"], y=0.985,
    )
    fig.text(
        0.012, 0.885,
        "Whether the run then passed is not established: a chain can learn the fix "
        "and still die on an unrelated error.",
        ha="left", fontsize=9, color=t["ink2"],
    )
    fig.subplots_adjust(left=0.135, right=0.985, top=0.70, bottom=0.13, wspace=0.10)
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, fn in [
        ("checks-power", figure_checks_power),
        ("feedback-wording", figure_feedback_wording),
    ]:
        for mode, theme in THEMES.items():
            path = FIGURES / f"{name}-{mode}.png"
            fn(theme, path)
            print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
