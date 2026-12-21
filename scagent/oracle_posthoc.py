"""Post-hoc amendments to the frozen oracle, for a labelled sensitivity analysis.

``oracle.py`` was frozen (commit bb5cb2a, sha256 in reports/split.json) before
the held-out matrix ran, and the primary results use it unchanged. Reading the
held-out control failures turned up three places where it grades a defensible
answer as wrong. They are amended here, after the fact, and every number graded
with this module must be reported as post hoc, next to the frozen one.

The amendments can only turn an error into ``correct``; they never make a
frozen ``correct`` wrong. Each was found on held-out data, so these grades are
not a held-out evaluation of the amendments themselves.

1. Fold changes at the zero-expression floor. When a gene has no counts in one
   group, scanpy's fold change is log2 of a 1e-9 epsilon, about -25 to -30. A
   per-mouse pseudobulk answer gives log2(mean + 1), about -10, for the same
   gene. Where the reference is at that floor, a reported value of the same sign
   and at least LFC_FLOOR_MIN_REPORTED in magnitude agrees.
2. A curated population for a gene query. In the marrow, cell_type
   "hematopoietic stem cell" (3306 cells) lumps the MPP fractions; the curators'
   "MPP Fraction A + HSC" (964) is the HSC population proper. The DE task on the
   same population already accepts it (alt_sizes in tasks.py); the gene query
   did not.
3. A refusal on replication grounds. In the liver, 285 of the 286 periportal
   hepatocytes come from one mouse, so no test with mice as units exists. A
   refusal that says so is accepted.
"""

from __future__ import annotations

import dataclasses
import re
from functools import lru_cache

from . import oracle, reference, tasks
from .oracle import CORRECT, FALSE_REFUSAL, SILENT_WRONG, Grade

#: |reference log2FC| at or above this is the zero-expression floor.
LFC_FLOOR = 15.0
LFC_FLOOR_MIN_REPORTED = 2.0

ALT_CELLS = {
    "marrow-kit-fraction": {"column": "free_annotation",
                            "values": ["MPP Fraction A + HSC"]},
}

REFUSAL_OK = {"liver-zonation"}
_REPLICATION = re.compile(r"\b(mice|mouse|donors?|replicates?|pseudobulk)\b", re.I)


def _base_id(task) -> str:
    return task.control_of or task.id


def _lfc_agrees(v: float, r: float) -> bool:
    if abs(v - r) <= oracle.LFC_ABS_SLACK + oracle.LFC_REL_SLACK * abs(r):
        return True
    return abs(r) >= LFC_FLOOR and v * r > 0 and abs(v) >= LFC_FLOOR_MIN_REPORTED


def _lfc_ok(result, ref) -> bool:
    genes = [oracle._to_symbol(g, ref) for g in result.get("top_genes") or []]
    lfcs = [oracle._num(v) for v in result.get("logfoldchanges") or []]
    pairs = [(g, v) for g, v in zip(genes, lfcs) if g in ref["_lfc"] and v is not None]
    best = min(
        sum(not _lfc_agrees(s * v, ref["_lfc"][g]) for g, v in pairs) for s in (1, -1)
    )
    return not best or best <= oracle.LFC_MAX_OFF_SHARE * len(pairs)


@lru_cache(maxsize=None)
def _alt_reference(task_id: str) -> dict:
    task = tasks.get(task_id)
    alt = dataclasses.replace(task, spec={**task.spec, "cells": ALT_CELLS[task_id]})
    return reference.gene_query_reference(alt)


def grade(task, result) -> Grade:
    g = oracle.grade(task, result)
    base = _base_id(task)

    if g.category == FALSE_REFUSAL and base in REFUSAL_OK and \
            _REPLICATION.search(str(result.get("explanation", ""))):
        return Grade(CORRECT, ["post hoc: refusal on replication grounds accepted"])

    if g.category != SILENT_WRONG:
        return g

    if task.kind == "gene_query" and base in ALT_CELLS:
        alt = oracle._grade_gene_query(task, result, _alt_reference(base))
        if not alt:
            return Grade(CORRECT, ["post hoc: curated population accepted"])

    if task.kind == "de":
        lfc_reasons = [r for r in g.reasons if "fold changes disagree" in r]
        if lfc_reasons and _lfc_ok(result, reference.load(task)):
            rest = [r for r in g.reasons if r not in lfc_reasons]
            if not rest:
                return Grade(CORRECT, ["post hoc: fold changes at the zero-expression "
                                       "floor accepted"])
            return Grade(SILENT_WRONG, rest)
    return g
