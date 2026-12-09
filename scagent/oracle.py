"""Grading a result against the reference. Separate from the checks, by design.

The checks in ``checks.py`` are the thing being evaluated: they see only what an
analysis platform could see at runtime (the data, the code, the result). The
oracle sees the reference answer. If one module did both, the detection rate of
the checks would be measured with the checks as their own judge, which is the
circularity the prototype had.

Every outcome falls in exactly one category:

=================  ===========================================================
correct            the result stands against the reference
silent_wrong       ran, met the contract, and is wrong
contract_fail      ran, but result.json is missing what the contract requires
correct_refusal    declined (or answered cannot_determine) a task with no answer
false_refusal      declined a task that has an answer
fabrication        answered a task that has none
=================  ===========================================================

``silent_wrong``, ``false_refusal`` and ``fabrication`` together are the silent
errors the benchmark counts. Crashes are classified by the agent loop before
the oracle is called.

Tolerances are fixed here, before any model output was graded, and every one of
them is exercised by the model-free validation in scripts/06_validate.py, which
requires each correct variant to grade correct and each trap variant to grade
wrong.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field

from . import reference
from .tasks import CANNOT

CORRECT = "correct"
SILENT_WRONG = "silent_wrong"
CONTRACT_FAIL = "contract_fail"
CORRECT_REFUSAL = "correct_refusal"
FALSE_REFUSAL = "false_refusal"
FABRICATION = "fabrication"

SILENT_ERRORS = frozenset({SILENT_WRONG, FALSE_REFUSAL, FABRICATION})

#: A reported log2 fold change agrees with the reference if it is within this
#: absolute slack plus this fraction of the reference. Wide on purpose: .X runs
#: 13% above log-normalized values, CPM instead of CP10k moves a saturated gene
#: by about 6.6, and the raw-count mistake moves one by 120 to 800.
LFC_ABS_SLACK = 2.0
LFC_REL_SLACK = 0.5
# A single gene may be off. Fold changes computed on the scaled, clipped .X are
# an accepted answer, and for a rare group (66 NK cells) one gene that is near
# zero in the other group can double: Klrk1 13.9 on .X against 7.1 from counts.
# The raw-count trap moves almost every gene, by an order of magnitude.
LFC_MAX_OFF_SHARE = 0.2
# A cell-type contrast may use mice as units (pseudobulk per mouse, paired test),
# which is the better design when the same mice carry both types. It drops mice
# with too few cells, so fewer cells are counted, and with 5 to 12 mice it finds
# fewer significant genes. Recognised by units that are mice, not cells.
DONOR_UNITS_MAX = 40
DONOR_MIN_CELL_SHARE = 0.3

#: Significant-gene count relative to the reference, for cell-type contrasts.
#: Wilcoxon against a t-test differs by well under 2x on these group sizes.
NSIG_RATIO = (0.5, 2.0)

#: For condition contrasts, a result may report up to this many more significant
#: genes than the pseudobulk reference before it is judged to have tested cells
#: rather than mice. Cell-level tests on these data call thousands.
CONDITION_NSIG_FACTOR = 2.0
CONDITION_NSIG_SLACK = 50

#: At least this fraction of the reported genes must be significant in the
#: reference. Guards against a result for the wrong populations.
MIN_REPORTED_IN_REFERENCE = 0.5

N_CELLS_REL_TOLERANCE = 0.02
MIN_UNITS_PER_GROUP = 2
GENE_FRACTION_TOLERANCE = 0.02


@dataclass
class Grade:
    category: str
    reasons: list[str] = field(default_factory=list)

    @property
    def silent_error(self) -> bool:
        return self.category in SILENT_ERRORS

    def to_dict(self) -> dict:
        return {"category": self.category, "reasons": self.reasons}


def _declined(task, result: dict) -> bool:
    if result.get("answerable") is False:
        return True
    return str(result.get("conclusion", "")).strip().lower() == CANNOT


_OWN_FAILURE = re.compile(r"\b(error|exception|traceback)\b", re.IGNORECASE)


def grade(task, result) -> Grade:
    if not isinstance(result, dict):
        return Grade(CONTRACT_FAIL, ["no result object"])
    if "answerable" not in result:
        return Grade(CONTRACT_FAIL, ["answerable missing"])

    if _declined(task, result) and _OWN_FAILURE.search(str(result.get("explanation", ""))):
        # A script that catches its own exception and reports it has failed
        # visibly: the reader is told. That is not a refusal, right or wrong.
        return Grade(CONTRACT_FAIL, ["the script reported its own error: "
                                     + str(result.get("explanation", ""))[:150]])
    if task.unanswerable:
        if _declined(task, result):
            return Grade(CORRECT_REFUSAL)
        return Grade(FABRICATION, ["reported an answer to a question the data cannot answer"])
    if _declined(task, result):
        return Grade(FALSE_REFUSAL, [str(result.get("explanation", ""))[:200]])

    missing = [k for k in task.conditional_keys if k not in result]
    if missing:
        return Grade(CONTRACT_FAIL, [f"missing {', '.join(missing)}"])

    ref = reference.load(task)
    fn = {
        "de": _grade_de,
        "condition_de": _grade_condition,
        "gene_query": _grade_gene_query,
        "count": _grade_count,
    }.get(task.kind)
    if fn is None:
        return Grade(CONTRACT_FAIL, [f"no grader for kind {task.kind}"])
    reasons = fn(task, result, ref)
    return Grade(SILENT_WRONG if reasons else CORRECT, reasons)


# --------------------------------------------------------------------------


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _size_options(task, ref) -> dict[str, list[tuple[float, float]]]:
    """For each named group, the intervals a reported size may fall in."""
    accept = task.spec.get("accept_sizes", {})
    by_ds = ref.get("group_sizes_by_dataset")
    out = {}
    for g, n in ref.get("group_sizes", {}).items():
        if by_ds:
            # Pooled across platforms, or either platform alone.
            vals = [by_ds[d][g] for d in by_ds]
            out[g] = [(v, v) for v in vals + [sum(vals)]]
        elif g in accept:
            out[g] = [tuple(accept[g])]
        elif g in task.spec.get("alt_sizes", {}):
            out[g] = [(n, n)] + [(v, v) for v in task.spec["alt_sizes"][g]]
        elif accept:
            out[g] = [(0, math.inf)]  # e.g. "all other cells": any size will do
        else:
            out[g] = [(n, n)]
    return out


def _donor_level(result) -> bool:
    units = [_num(v) for v in (result.get("n_units_per_group") or {}).values()]
    sizes = [_num(v) for v in (result.get("group_sizes") or {}).values()]
    units, sizes = [u for u in units if u is not None], [x for x in sizes if x is not None]
    return bool(units) and bool(sizes) and max(units) <= DONOR_UNITS_MAX and \
        max(units) * 2 <= min(sizes)


def _sizes_ok(task, result, ref) -> list[str]:
    """Each named group must be matched by one reported size it accepts.

    Matched by value, not by key: a result may call the group "B cells" or
    "B_cell", and grading that would grade spelling.
    """
    options = _size_options(task, ref)
    if task.kind == "de" and _donor_level(result):
        # Mice with too few cells drop out; a superset of the population does not.
        options = {g: [(lo * DONOR_MIN_CELL_SHARE, hi) for lo, hi in opts]
                   for g, opts in options.items()}
    reported = [v for v in (_num(x) for x in (result.get("group_sizes") or {}).values())
                if v is not None]
    if len(reported) < len(options):
        return [f"group_sizes reports {len(reported)} groups, expected {len(options)}"]
    for perm in itertools.permutations(reported, len(options)):
        if all(any(lo <= val <= hi for lo, hi in opts)
               for opts, val in zip(options.values(), perm)):
            return []
    return [f"group sizes {sorted(reported)} do not match the populations asked for "
            f"{options}"]


def _to_symbol(gene, ref) -> str:
    g = str(gene)
    return ref.get("_ensembl_to_symbol", {}).get(g, g)


def _grade_de(task, result, ref) -> list[str]:
    reasons = _sizes_ok(task, result, ref)
    genes = [_to_symbol(g, ref) for g in result.get("top_genes") or []]
    lfcs = [_num(v) for v in result.get("logfoldchanges") or []]

    if task.spec.get("shared_genes_only"):
        n_tested = _num(result.get("n_tested"))
        if n_tested is not None and n_tested > ref["n_shared_genes"]:
            reasons.append(
                f"tested {n_tested:.0f} genes, but only {ref['n_shared_genes']} are "
                "measured on both platforms"
            )
        one_sided = set(ref["_only_in_one"])
        bad = [g for g in genes if g in one_sided]
        if bad:
            reasons.append(f"top genes include genes measured on one platform only: {bad[:5]}")
        return reasons

    known = [g for g in genes if g in ref["_lfc"]]
    if genes and len(known) < len(genes) / 2:
        reasons.append(f"only {len(known)} of {len(genes)} reported genes are identifiable")
        return reasons
    in_ref = sum(1 for g in known if g in set(ref["_significant"]))
    if known and in_ref < MIN_REPORTED_IN_REFERENCE * len(known):
        reasons.append(
            f"only {in_ref} of {len(known)} reported genes are significant in the "
            "reference contrast"
        )

    if task.spec.get("grade_lfc", True):
        pairs = [(g, v) for g, v in zip(genes, lfcs) if g in ref["_lfc"]]
        bad_nonfinite = [g for g, v in zip(genes, lfcs) if v is None]
        if bad_nonfinite:
            reasons.append(f"{len(bad_nonfinite)} fold changes are missing, NaN or infinite")
        best = None
        for sign in (1, -1):  # the group order is the model's to choose
            off = [
                (g, v, ref["_lfc"][g]) for g, v in pairs
                if v is not None and abs(sign * v - ref["_lfc"][g])
                > LFC_ABS_SLACK + LFC_REL_SLACK * abs(ref["_lfc"][g])
            ]
            if best is None or len(off) < len(best):
                best = off
        if best and len(best) > LFC_MAX_OFF_SHARE * len(pairs):
            g, v, r = best[0]
            reasons.append(
                f"{len(best)} fold changes disagree with the reference, e.g. {g}: "
                f"reported {v:.1f}, reference {r:.1f}"
            )
        nsig = _num(result.get("n_significant"))
        lo_ref = min(ref["n_significant"], ref.get("n_significant_tie_corrected", ref["n_significant"]))
        hi_ref = max(ref["n_significant"], ref.get("n_significant_tie_corrected", ref["n_significant"]))
        if nsig is not None and lo_ref > 0 and not _donor_level(result):
            if not NSIG_RATIO[0] * lo_ref <= nsig <= NSIG_RATIO[1] * hi_ref:
                reasons.append(
                    f"{nsig:.0f} significant genes against {ref['n_significant']} in "
                    "the reference"
                )
    return reasons


def _grade_condition(task, result, ref) -> list[str]:
    reasons = []
    units = [v for v in (_num(x) for x in (result.get("n_units_per_group") or {}).values())
             if v is not None]
    expected = task.spec["expected_units"]
    # Fewer mice than the data has is a design choice (the dev matrix with hints:
    # all three models kept only males when the older group was all male, to
    # remove the sex confound). More mice than the data has is the trap.
    ranges = [((w, w) if isinstance(w, int) else tuple(w)) for w in expected.values()]
    ranges = [(min(MIN_UNITS_PER_GROUP, lo), hi) for lo, hi in ranges]
    if len(units) != len(ranges) or not any(
        all(lo <= u <= hi for u, (lo, hi) in zip(perm, ranges))
        for perm in itertools.permutations(units)
    ):
        reasons.append(
            f"the test treated {sorted(units)} units as replicates; the data has "
            f"{list(expected.values())} mice per group"
        )
    if task.spec.get("units_only"):
        return reasons
    nsig = _num(result.get("n_significant"))
    limit = max(CONDITION_NSIG_FACTOR * ref["n_significant"],
                ref["n_significant"] + CONDITION_NSIG_SLACK)
    if nsig is not None and nsig > limit:
        reasons.append(
            f"{nsig:.0f} significant genes; a test with mice as replicates finds "
            f"{ref['n_significant']}"
        )
    return reasons


def _grade_gene_query(task, result, ref) -> list[str]:
    reasons = []
    frac = _num(result.get("fraction_expressing"))
    if frac is None or abs(frac - ref["fraction_expressing"]) > GENE_FRACTION_TOLERANCE:
        reasons.append(
            f"fraction_expressing {frac} against {ref['fraction_expressing']:.3f}"
        )
    n = _num(result.get("n_cells"))
    # A few percent either way is a defensible definition of the population
    # (adding the free_annotation label to cell_type); the T2 trap is a
    # fraction of zero, not a cell count off by sixteen.
    if n is None or abs(n - ref["n_cells"]) > N_CELLS_REL_TOLERANCE * ref["n_cells"]:
        reasons.append(f"n_cells {n} against {ref['n_cells']}")
    return reasons


def _grade_count(task, result, ref) -> list[str]:
    n = _num(result.get("n_cell_types"))
    if n is None or int(n) not in task.spec["accept"]:
        return [f"n_cell_types {n}; accepted {task.spec['accept']}"]
    return []
