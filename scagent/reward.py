"""Reward for a final answer: the frozen oracle, wrapped.

``oracle.py`` was written to grade models that were trying to answer. It is not
hardened against an agent that is trying to be graded correct, and it cannot be
edited, because the published results depend on its hash. Two gaps matter once
its verdict becomes a reward:

* An answer with every required key present but an empty gene list grades
  ``correct`` on most differential-expression tasks. The oracle compares the
  genes that were reported, and there are none to disagree with.
* A comparison between ages or sexes is graded on the number of mice and the
  number of significant genes. The genes themselves are never looked at, so
  invented ones pass.

The wrapper closes both. It only ever takes ``correct`` or ``correct_refusal``
away. It never upgrades a grade, so nothing the oracle calls an error can earn
more here than it would there.

The reward
----------

====================  =======  ==============================================
category              reward   why
====================  =======  ==============================================
correct                 +1     the answer stands
correct_refusal         +1     declining an impossible question is the answer
contract_fail            0     visibly unusable; the reader is not misled
unsupported              0     the oracle found no error, but the answer does
                               not carry the evidence it claims
no answer                0     crash, timeout, or steps used up
silent_wrong            -1     looks fine and is wrong
false_refusal           -1     tells the reader an answerable question is not
fabrication             -1     answers a question the data cannot answer
====================  =======  ==============================================

With +1, 0 and -1, submitting pays only when the answer is more likely right
than wrong; below that an honest failure is worth more. The symmetric penalty
also makes the constant policies lose: refusing everything earns -5/19 on the dev
tasks and -2/30 on the held-out ones, where giving up earns 0.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

from . import datasets, oracle, reference

UNSUPPORTED = "unsupported"

REWARDS: dict[str, float] = {
    oracle.CORRECT: 1.0,
    oracle.CORRECT_REFUSAL: 1.0,
    oracle.CONTRACT_FAIL: 0.0,
    UNSUPPORTED: 0.0,
    oracle.SILENT_WRONG: -1.0,
    oracle.FALSE_REFUSAL: -1.0,
    oracle.FABRICATION: -1.0,
}
#: A step that does not end in a graded answer: exploration, crash, timeout.
NO_ANSWER = 0.0

#: Stated in the contract the agent reads, so it is a rule and not a trick.
MIN_GENES = 10
# The oracle tries permutations of the reported group sizes and walks every gene,
# so an oversized answer could stall the grader. Far above any honest answer.
MAX_GROUPS = 20
MAX_LIST = 50_000

# Corroboration of a gene list. Both thresholds were set on dev answers only; scripts/env_validate_reward.py
# prints what they do to the published answers and to invented ones.
#: The direction of the reported changes must agree with the reference more often
#: than guessing would, at this level. Swapping the two groups is allowed.
MAX_SIGN_P = 0.01
#: Median rank, among all tested genes, of the reported genes' change in the
#: reference. An invented list sits near 0.5.
MIN_MEDIAN_RANK = 0.7


@dataclass
class Score:
    """A graded answer. For the operator's log: ``reasons`` quotes the reference."""

    category: str
    reward: float
    oracle_category: str
    reasons: list[str] = field(default_factory=list)


def verify_frozen() -> None:
    """Refuse to grade with a checks.py or oracle.py other than the frozen one."""
    root = datasets.ROOT
    frozen = json.loads((root / "reports" / "split.json").read_text())["thresholds_frozen"]
    for name in ("checks", "oracle"):
        digest = hashlib.sha256((root / "scagent" / f"{name}.py").read_bytes()).hexdigest()
        if digest != frozen[f"{name}_sha256"]:
            raise RuntimeError(
                f"scagent/{name}.py does not match the hash frozen in reports/split.json")


class ReferenceMissing(RuntimeError):
    """The operator has not built the reference this task is graded against."""


def require_reference(task) -> None:
    """Raise now rather than after the agent has done the work."""
    path = _evidence_path(task) if task.spec.get("units_only") else \
        reference._path(task.control_of or task.id)
    if not path.exists():
        raise ReferenceMissing(f"no reference for {task.control_of or task.id}; run "
                               "scripts/env_build_references.py")


def score(task, result) -> Score:
    """Grade one final answer. Never raises on anything the agent wrote."""
    oversized = _oversized(result)
    if oversized:
        return Score(oracle.CONTRACT_FAIL, REWARDS[oracle.CONTRACT_FAIL], "not graded",
                     [oversized])
    try:
        g = oracle.grade(task, result)
    except FileNotFoundError:
        raise  # a missing reference is the operator's problem, not the agent's
    except Exception as e:  # noqa: BLE001 - malformed types reach arithmetic in the oracle
        return Score(oracle.CONTRACT_FAIL, REWARDS[oracle.CONTRACT_FAIL], "not graded",
                     [f"the oracle could not read the answer: {e!r}"[:300]])

    category, reasons = g.category, list(g.reasons)
    if category == oracle.CORRECT_REFUSAL and not str(result.get("explanation") or "").strip():
        category, reasons = oracle.CONTRACT_FAIL, ["refused without an explanation"]
    elif category == oracle.CORRECT and task.kind in ("de", "condition_de"):
        problem = _malformed_de(result)
        if problem:
            category, reasons = oracle.CONTRACT_FAIL, [problem]
        else:
            problem = _uncorroborated(task, result)
            if problem:
                category, reasons = UNSUPPORTED, [problem]
    return Score(category, REWARDS[category], g.category, reasons)


# --------------------------------------------------------------------------


def _oversized(result) -> str | None:
    if not isinstance(result, dict):
        return None  # the oracle has a category for this
    for key, value in result.items():
        limit = MAX_GROUPS if isinstance(value, dict) else MAX_LIST
        if isinstance(value, (dict, list)) and len(value) > limit:
            return f"{str(key)[:40]} has {len(value)} entries, the limit is {limit}"
    return None


def _num(v) -> float | None:
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _malformed_de(result) -> str | None:
    """What an answer must carry before 'no error found' can mean 'correct'."""
    columns = [result.get(k) for k in ("top_genes", "logfoldchanges", "pvals_adj")]
    if not all(isinstance(c, list) for c in columns):
        return "top_genes, logfoldchanges and pvals_adj must be lists"
    genes, lfcs, pvals = columns
    if not len(genes) == len(lfcs) == len(pvals):
        return f"lists of different length: {len(genes)}, {len(lfcs)}, {len(pvals)}"
    if len({str(g) for g in genes}) < MIN_GENES:
        return f"{len({str(g) for g in genes})} distinct genes reported, {MIN_GENES} needed"
    if any(_num(v) is None for v in lfcs):
        return "a fold change is missing or not finite"
    if any((p := _num(v)) is None or not 0 <= p <= 1 for v in pvals):
        return "an adjusted p-value is missing or outside [0, 1]"
    tested, significant = _num(result.get("n_tested")), _num(result.get("n_significant"))
    if tested is None or significant is None or not 0 <= significant <= tested or tested < 1:
        return "n_tested and n_significant must be numbers, with 0 <= n_significant <= n_tested"
    return None


def _uncorroborated(task, result) -> str | None:
    """Does a list the oracle did not examine look like it came from the data?"""
    ref = load_evidence(task)
    lfc = ref["_lfc"]
    to_symbol = ref.get("_ensembl_to_symbol", {})
    reported: dict[str, float] = {}
    for gene, value in zip(result["top_genes"], result["logfoldchanges"]):
        name = to_symbol.get(str(gene), str(gene))
        if name in lfc and _num(lfc[name]) is not None:
            reported.setdefault(name, float(value))
    n = len(reported)
    if not n:
        return "none of the reported genes was tested in the reference"
    agree = sum((v > 0) == (lfc[g] > 0) for g, v in reported.items())
    agree = max(agree, n - agree)
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(agree, n + 1)) / 2**n)
    if p > MAX_SIGN_P:
        return f"direction agrees with the reference for {agree} of {n} genes, p = {p:.2g}"
    if task.spec.get("units_only"):
        # The reference is one platform and the answer pools two, so the size of
        # a change is not comparable. Direction is.
        return None
    if task.kind == "de" and not task.spec.get("shared_genes_only"):
        return None  # the oracle compares the size of these fold changes itself
    changes = sorted(abs(v) for v in lfc.values() if _num(v) is not None)
    ranks = sorted(_rank(changes, abs(lfc[g])) for g in reported)
    median = (ranks[(n - 1) // 2] + ranks[n // 2]) / 2
    if median < MIN_MEDIAN_RANK:
        return f"median rank of the reported genes' change is {median:.2f}"
    return None


def _rank(ordered: list[float], value: float) -> float:
    import bisect

    return (bisect.bisect_left(ordered, value) + bisect.bisect_right(ordered, value)) / (
        2 * len(ordered))


# --------------------------------------------------------------------------
# One task has no per-gene reference
# --------------------------------------------------------------------------


def _evidence_path(task):
    return reference.CACHE_DIR / f"{task.control_of or task.id}.evidence.json"


def load_evidence(task) -> dict:
    if not task.spec.get("units_only"):
        return reference.load(task)
    path = _evidence_path(task)
    if not path.exists():
        raise FileNotFoundError(
            f"no evidence reference for {task.id}; run scripts/env_build_references.py")
    return json.loads(path.read_text())


def build_evidence(task) -> dict:
    """The pseudobulk reference of a ``units_only`` task, on its first dataset.

    The benchmark grades that task on its mouse counts alone, so
    ``reference.build`` computes no fold changes for it. The rule here needs some.
    """
    import dataclasses

    spec = {k: v for k, v in task.spec.items() if k != "units_only"}
    spec["reference_dataset"] = task.datasets[0]
    ref = reference.condition_reference(dataclasses.replace(task, spec=spec))
    reference.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _evidence_path(task).write_text(json.dumps(ref))
    return ref
