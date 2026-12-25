"""What a set of reviews says about a reviewer, with intervals over tasks.

A row is one item with one review: the item's fields (error, weight, author,
base_task, flagged_by_checks, ...) plus ``flag`` (verdict wrong), ``p`` (stated
probability of wrong) and ``reason_ok`` (True, False, or None if not scored).
Weights undo the undersampling of correct runs; errors all weigh 1.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from notproven.bootstrap import bootstrap

N_BOOT = 2000
SEED = 20261223
NAN = float("nan")


def _rate(rows, hit) -> float:
    total = sum(r["weight"] for r in rows)
    return sum(r["weight"] for r in rows if hit(r)) / total if total else NAN


def errors(rows):
    return [r for r in rows if r["error"]]


def corrects(rows):
    return [r for r in rows if not r["error"]]


def sensitivity(rows) -> float:
    return _rate(errors(rows), lambda r: r["flag"])


def sensitivity_with_reason(rows, field: str = "reason_ok") -> float:
    """Caught and for the right reason. Undefined until every catch is scored."""
    if any(r["flag"] and r.get(field) is None for r in errors(rows)):
        return NAN
    return _rate(errors(rows), lambda r: r["flag"] and r[field])


def false_alarm(rows) -> float:
    return _rate(corrects(rows), lambda r: r["flag"])


def youden(rows) -> float:
    return sensitivity(rows) - false_alarm(rows)


def precision(rows, base_rate: float) -> float:
    """Precision at a stated share of errors, not at the sample's 50%."""
    s, f = sensitivity(rows) * base_rate, false_alarm(rows) * (1 - base_rate)
    return s / (s + f) if s + f > 0 else NAN


def roc(rows):
    """Weighted ROC points of p, from (0, 0) to (1, 1); ties move together."""
    pos, neg = errors(rows), corrects(rows)
    P, N = sum(r["weight"] for r in pos), sum(r["weight"] for r in neg)
    if not P or not N:
        return None
    by_p = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        by_p[r["p"]][0 if r["error"] else 1] += r["weight"]
    tpr, fpr = [0.0], [0.0]
    for p in sorted(by_p, reverse=True):
        tpr.append(tpr[-1] + by_p[p][0] / P)
        fpr.append(fpr[-1] + by_p[p][1] / N)
    return np.array(fpr), np.array(tpr)


def auroc(rows) -> float:
    curve = roc(rows)
    if curve is None:
        return NAN
    fpr, tpr = curve
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def sensitivity_at(rows, target: float) -> float:
    """Sensitivity at a false-alarm rate, reading between ROC points."""
    curve = roc(rows)
    if curve is None or math.isnan(target):
        return NAN
    fpr, tpr = curve
    # At a vertical step the higher point is the one that rate can reach.
    keep = np.append(np.diff(fpr) > 0, True)
    return float(np.interp(target, fpr[keep], tpr[keep]))


def _checks(rows):
    return [{**r, "flag": r["flagged_by_checks"]} for r in rows]


def _either(rows):
    return [{**r, "flag": r["flag"] or r["flagged_by_checks"]} for r in rows]


def gain_at_checks_rate(rows) -> float:
    """Reviewer minus checks in sensitivity, at the checks' own false-alarm rate."""
    c = _checks(rows)
    return sensitivity_at(rows, false_alarm(c)) - sensitivity(c)


def added_sensitivity(rows) -> float:
    """Checks or reviewer, minus checks alone."""
    return sensitivity(_either(rows)) - sensitivity(_checks(rows))


def added_false_alarm(rows) -> float:
    return false_alarm(_either(rows)) - false_alarm(_checks(rows))


def missed(rows):
    """What the checks passed: the errors they missed and the runs they cleared."""
    return [r for r in rows if not r["flagged_by_checks"]]


def missed_gain(rows) -> float:
    """Among runs the checks passed, catches beyond flagging at random as often."""
    return youden(missed(rows))


def self_review(rows) -> float:
    """Mean sensitivity on own work minus on others' work, over the author by
    reviewer table with equal cell weights. A table with only a reviewer effect
    and an author effect gives exactly zero, so neither a strong reviewer nor an
    author with easy errors can produce it.
    """
    cells = defaultdict(list)
    for r in errors(rows):
        cells[r["author"], r["reviewer"]].append(float(r["flag"]))
    authors = {a for a, _ in cells} | {v for _, v in cells}
    if len(cells) != len(authors) ** 2 or len(authors) < 2:
        return NAN
    own = [np.mean(v) for (a, b), v in cells.items() if a == b]
    other = [np.mean(v) for (a, b), v in cells.items() if a != b]
    return float(np.mean(own) - np.mean(other))


def paired(stat, a: str, b: str, field: str = "condition"):
    """stat on the rows of condition a minus on those of b."""
    return lambda rows: (stat([r for r in rows if r[field] == a])
                         - stat([r for r in rows if r[field] == b]))


def interval(rows, stat, n_boot: int = N_BOOT):
    """Percentile interval over base tasks: a task's runs, authors, reviewers and
    conditions move together."""
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["base_task"]].append(r)
    units = [by_task[t] for t in sorted(by_task)]
    return bootstrap(units, lambda us: stat([r for u in us for r in u]),
                     n_boot=n_boot, seed=SEED, obs_count=len)


def effective_tasks(counts) -> float:
    """Kish: how many equal-sized tasks carry the weight of these."""
    counts = [c for c in counts if c]
    return sum(counts) ** 2 / sum(c * c for c in counts) if counts else 0.0
