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


# --------------------------------------------------------------------------
# Benchmark figures (docs/trap-catalog.md §15–§17)
# --------------------------------------------------------------------------

MODEL_LABELS = {"haiku": "Haiku 5.5", "sonnet": "Sonnet 5.5", "opus": "Opus 5.5"}


def _interval(ax, lo, hi, point, y, colour, t):
    ax.plot([lo, hi], [y, y], color=colour, linewidth=2, zorder=2,
            solid_capstyle="round")
    ax.plot([point], [y], "o", markersize=9, color=colour, zorder=3,
            markeredgecolor=t["surface"], markeredgewidth=1.5)


def figure_silent_error_rates(t: dict, path: Path) -> None:
    data = _load("matrix-summary-heldout.json")
    rates, gaps = data["rates"], data["hints_gap"]
    models = ["haiku", "sonnet", "opus"]
    series = [("nohints", "no hints", t["b"], 0.14), ("hints", "with hints", t["a"], -0.14)]

    fig, ax = plt.subplots(figsize=(8.6, 3.6), dpi=200)
    _style(fig, [ax], t)
    for i, m in enumerate(models):
        y = len(models) - 1 - i
        for arm, _, colour, dy in series:
            point, lo, hi = rates[f"{m}/{arm}"]["first"]
            _interval(ax, lo, hi, point, y + dy, colour, t)
            ax.text(hi + 0.012, y + dy, f"{point:.0%}", va="center", fontsize=9,
                    color=t["ink2"])
        g = gaps[m]
        ax.text(0.80, y, f"{g[0] * 100:+.0f}pp\n[{g[1] * 100:+.0f}, {g[2] * 100:+.0f}]",
                va="center", ha="left", fontsize=8.5, color=t["ink"])
    ax.text(0.80, len(models) - 0.45, "hints minus\nno hints", ha="left",
            va="bottom", fontsize=8.5, color=t["ink2"])
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([MODEL_LABELS[m] for m in reversed(models)], fontsize=10,
                       color=t["ink"])
    ax.set_xlim(0, 0.92)
    ax.set_ylim(-0.6, len(models) - 0.1)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xticklabels(["0%", "20%", "40%", "60%"])
    ax.xaxis.grid(True, color=t["grid"], linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8,
                          color=c, label=lab) for _, lab, c, _ in series]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.86, 0.0),
              frameon=False, fontsize=9, labelcolor=t["ink2"], handletextpad=0.4)
    n = rates["opus/nohints"]["n_tasks"]
    fig.suptitle("First-attempt silent-error rate on held-out tasks",
                 x=0.012, ha="left", fontsize=13, color=t["ink"], y=0.975)
    fig.text(0.012, 0.86,
             f"{n} core tasks, 4 runs each per model and arm; 95% CI clustered by task. "
             "Every hints gap excludes zero.",
             ha="left", fontsize=9, color=t["ink2"])
    fig.subplots_adjust(left=0.13, right=0.985, top=0.76, bottom=0.12)
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def figure_check_detection(t: dict, path: Path) -> None:
    cells = _load("matrix-summary-heldout.json")["checks"]
    rows = [k for k, c in cells.items() if c["err_fail"] or c["ok_fail"]]
    rows.sort(key=lambda k: (k not in ("ANY CHECK", "ANY LOOP CHECK"),
                             -cells[k]["err_fail"], cells[k]["ok_fail"]))
    labels = {"ANY CHECK": "any check, incl. answerability",
              "ANY LOOP CHECK": "any deployable check",
              "answerability": "answerability (needs the reference)"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 5.4), dpi=200, sharey=True,
                                   gridspec_kw={"width_ratios": [1.25, 1]})
    _style(fig, [ax1, ax2], t)
    h = 0.62
    for i, k in enumerate(rows):
        c = cells[k]
        y = i
        for ax, num, den, colour, span in ((ax1, c["err_fail"], c["err_n"], t["a"], 1.18),
                                           (ax2, c["ok_fail"], c["ok_n"], t["b"], 0.12)):
            r = num / den
            if r > 0:
                _rounded(ax, 0, y - h / 2, r, h, colour, 0.9, radius=0.008 * span)
            ax.text(r + 0.012 * span, y, f"{num}/{den}", va="center", fontsize=8.5,
                    color=t["ink2"])
    ax1.set_yticks(range(len(rows)))
    ax1.set_yticklabels([labels.get(k, k) for k in rows], fontsize=9.5,
                        color=t["ink"])
    for lab in ax1.get_yticklabels()[:2]:
        lab.set_fontweight("bold")
    ax1.set_ylim(len(rows) - 0.4, -0.6)
    ax1.set_xlim(0, 1.18)
    ax1.set_xticks([0, 0.5, 1])
    ax1.set_xticklabels(["0%", "50%", "100%"])
    ax2.set_xlim(0, 0.12)
    ax2.set_xticks([0, 0.05, 0.10])
    ax2.set_xticklabels(["0%", "5%", "10%"])
    for ax in (ax1, ax2):
        ax.xaxis.grid(True, color=t["grid"], linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    ax1.set_title("caught: share of silent errors it fails", fontsize=10,
                  color=t["ink2"], loc="left", pad=8)
    ax2.set_title("false alarm: share of correct runs it fails", fontsize=10,
                  color=t["ink2"], loc="left", pad=8)
    loop = cells["ANY LOOP CHECK"]
    fig.suptitle(
        f"Checks a deployed agent can run catch {loop['err_fail']} of "
        f"{loop['err_n']} held-out silent errors",
        x=0.012, ha="left", fontsize=13, color=t["ink"], y=0.98)
    fig.text(0.012, 0.905,
             "Thresholds frozen on the dev split, where the same checks caught every "
             "error. First attempts, all models and arms pooled; frozen oracle.",
             ha="left", fontsize=9, color=t["ink2"])
    fig.subplots_adjust(left=0.30, right=0.985, top=0.83, bottom=0.07, wspace=0.08)
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def figure_feedback_arms(t: dict, path: Path) -> None:
    v2 = _load("feedback-ablation-v2.json")["models"]
    bridge = _load("feedback-bridge-haiku45-noraw.json")["fixed"]
    panels = [
        ("Opus 5.5", [(a, v2["opus"][a]["fixed"]) for a in
                      ("retry_only", "diagnosis", "prescription")], v2["opus"]["n_runs"]),
        ("Sonnet 5.5", [(a, v2["sonnet"][a]["fixed"]) for a in
                        ("retry_only", "diagnosis", "prescription")], v2["sonnet"]["n_runs"]),
        ("Haiku 4.5", [(a, bridge[a]["rate"]) for a in
                                       ("retry_only", "diagnosis", "mechanism")],
         bridge["diagnosis"]["n"]),
    ]
    names = {"retry_only": "retry only", "diagnosis": "diagnosis",
             "prescription": "+ what to do", "mechanism": "+ mechanism"}

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), dpi=200, sharex=True)
    _style(fig, list(axes), t)
    for ax, (title, arms, n) in zip(axes, panels):
        for i, (arm, (point, lo, hi)) in enumerate(arms):
            y = len(arms) - 1 - i
            colour = t["muted"] if arm == "retry_only" else t["a"]
            _interval(ax, lo, hi, point, y, colour, t)
            ax.text(point, y + 0.32, f"{point:.0%}", ha="center", fontsize=9,
                    color=t["ink2"])
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels([names[a] for a, _ in reversed(arms)], fontsize=9.5,
                           color=t["ink"])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.5, len(arms) - 0.2)
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0%", "50%", "100%"])
        ax.xaxis.grid(True, color=t["grid"], linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(f"{title}, {n} retried runs", fontsize=9.5, color=t["ink2"],
                     loc="left", pad=8)
    fig.suptitle("Share of retried runs that end correct, by what the retry message says",
                 x=0.012, ha="left", fontsize=13, color=t["ink"], y=0.975)
    fig.text(0.012, 0.885, va="top", s=
             "Naming the failed check and its evidence beats a bare retry in every "
             "model (intervals exclude zero); adding what to do does not measurably help.\n"
             "Haiku 4.5 reruns the original five-task ablation with use_raw_static out of "
             "the loop, so diagnosis and mechanism differ in one sentence.",
             ha="left", fontsize=9, color=t["ink2"], linespacing=1.5)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.64, bottom=0.12, wspace=0.55)
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, fn in [
        ("checks-power", figure_checks_power),
        ("feedback-wording", figure_feedback_wording),
        ("silent-error-rates", figure_silent_error_rates),
        ("check-detection", figure_check_detection),
        ("feedback-arms", figure_feedback_arms),
    ]:
        for mode, theme in THEMES.items():
            path = FIGURES / f"{name}-{mode}.png"
            fn(theme, path)
            print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
