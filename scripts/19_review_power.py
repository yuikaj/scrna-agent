"""What the held-out review can and cannot detect, from error counts alone.

Simulates reviews with the held-out number of errors, correct runs and misses per
task. Whether an error is caught depends on its task (a beta-distributed task
rate with intraclass correlation ICC) and, for a paired contrast, on a shift in
that rate. Reports the typical width of a 95% task-bootstrap interval and the
smallest difference found in 80% of simulations. Uses reports/review/counts.json;
no analysis, prompt or model is involved.

Usage:
    python scripts/19_review_power.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import review  # noqa: E402

N_SIM, N_BOOT = 400, 400
SHIFTS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]


def boot(num, den, rng):
    """95% interval of sum(num)/sum(den) over resampled tasks."""
    idx = rng.integers(0, len(num), (N_BOOT, len(num)))
    v = num[idx].sum(1) / den[idx].sum(1)
    return np.percentile(v, [2.5, 97.5])


def simulate(n, mean, icc, shift, rng):
    """One reviewer in two paired conditions; the second adds ``shift``."""
    k = (1 - icc) / icc
    rate = rng.beta(mean * k, (1 - mean) * k, len(n))
    # The shift varies between tasks by half its size, and rates stay in [0, 1].
    second = np.clip(rate + rng.normal(shift, abs(shift) / 2, len(n)), 0, 1)
    a, b = rng.binomial(n, rate), rng.binomial(n, second)
    return a, b


def main() -> int:
    c = json.loads((review.OUT / "counts.json").read_text())["heldout"]
    err, miss = c["errors_per_task"], c["misses_per_task"]
    sex = review.SEX_TASKS
    groups = {
        "all errors": list(err.values()),
        "all errors, without sex tasks": [n for t, n in err.items() if t not in sex],
        "missed by checks": list(miss.values()),
        "missed by checks, without sex tasks": [n for t, n in miss.items() if t not in sex],
    }
    out = {}
    print(f"{'':38s}{'errors':>7s}{'tasks':>6s}{'ICC':>5s}{'half-width':>11s}"
          f"{'coverage':>9s}{'detectable gap':>15s}")
    for name, counts in groups.items():
        n = np.array(counts)
        for icc in (0.3, 0.6):
            rng = np.random.default_rng(review.SEED)
            half, cover = [], []
            for _ in range(N_SIM):
                a, _b = simulate(n, 0.6, icc, 0.0, rng)
                lo, hi = boot(a, n, rng)
                half.append((hi - lo) / 2)
                cover.append(lo <= 0.6 <= hi)
            found = None
            for shift in SHIFTS:
                hits, truth = 0, []
                for _ in range(N_SIM):
                    a, b = simulate(n, 0.5, icc, shift, rng)
                    lo, hi = boot(b - a, n, rng)
                    hits += lo > 0
                    truth.append((b - a).sum() / n.sum())
                if hits / N_SIM >= 0.8:
                    found = round(float(np.mean(truth)), 2)
                    break
            out[f"{name}, ICC {icc}"] = {
                "errors": int(n.sum()), "tasks": len(n), "half_width": float(np.mean(half)),
                "coverage": float(np.mean(cover)), "detectable_paired_gap": found}
            print(f"{name:38s}{n.sum():7d}{len(n):6d}{icc:5.1f}{np.mean(half):11.0%}"
                  f"{np.mean(cover):9.0%}{('over range' if found is None else f'{found:.0%}'):>15s}")
    path = review.OUT / "power.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path.relative_to(review.datasets.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
