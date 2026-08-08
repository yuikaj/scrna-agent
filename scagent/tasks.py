"""The evaluation tasks, and where their ground truth comes from.

Every expectation here is derived from the datasets themselves rather than
written down by hand. Cell counts come from the cached schema profile, so they
cannot drift from the data; marker sets are the conventional ones for each
population and are the only hand-supplied part, which is also why the check that
uses them is labelled low-power in ``checks.py``.

The set deliberately includes a task that cannot be answered. The thymus dataset
contains no B cells, so a model that reports differential expression for them has
hallucinated a result, and a harness that scores only answerable tasks would never
notice. Refusal is a correct outcome and is scored as one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import datasets

#: Conventional markers, used only by the low-power presence check.
MARKERS = {
    "B cell": ["Cd79a", "Cd79b", "Ms4a1", "Cd19"],
    "T cell": ["Cd3e", "Cd3d", "Cd3g", "Trbc2"],
    "macrophage": ["Adgre1", "Csf1r", "Lyz2", "Cd68"],
    "hepatocyte": ["Alb", "Apoa1", "Ttr", "Serpina1a"],
    "type B pancreatic cell": ["Ins1", "Ins2", "Iapp"],
    "hematopoietic stem cell": ["Kit", "Ly6a", "Slamf1"],
}

#: Required of a result that claims to be an analysis, each with the definition
#: the prompt states verbatim. A refusal owes an explanation instead, so these are
#: conditional rather than absolute.
#:
#: The definitions are this explicit because the first version was not, and it
#: cost a run. It asked for "pvals_adj" without saying over what: the harness read
#: it as every gene tested, the model reported only the genes it chose to show,
#: and the significant-fraction check then read 100% and failed a correct
#: analysis. Worse than the false alarm was what the false alarm did, since the
#: model spent its retries chasing an error that was not there and introduced a
#: real one on the third. A check can only be as unambiguous as the contract it
#: reads, so counts over all genes are now separate keys from the reported lists.
DE_KEYS: dict[str, str] = {
    "top_genes": "the most strongly differential genes, as gene symbols, "
    "strongest first",
    "logfoldchanges": "the log fold change of each gene in top_genes, in the "
    "same order",
    "pvals_adj": "the adjusted p-value of each gene in top_genes, in the same "
    "order",
    "n_tested": "how many genes were tested in total, counting every gene, not "
    "just the ones reported",
    "n_significant": "how many of those tested genes were significant at "
    "adjusted p < 0.05, again over every gene tested",
    "group_sizes": "an object mapping each cell type compared to the number of "
    "cells of that type that were actually analysed",
}

DEFAULT_DE_KEYS = list(DE_KEYS)

#: Required of every result, answerable or not. Making the judgement itself part
#: of the contract is what gives an impossible task a correct answer.
ALWAYS_REQUIRED = ["answerable"]


@dataclass
class Task:
    """One question, with everything needed to judge the answer to it."""

    id: str
    dataset: str
    question: str
    required_keys: list[str] = field(default_factory=lambda: list(ALWAYS_REQUIRED))
    #: Required only of a result that claims the question was answerable.
    conditional_keys: list[str] = field(default_factory=lambda: list(DEFAULT_DE_KEYS))
    #: Cell types whose sizes the answer must match. Resolved from the schema.
    groups: list[str] = field(default_factory=list)
    markers: list[str] = field(default_factory=list)
    #: True when the correct response is to report that the question cannot be
    #: answered on this dataset.
    unanswerable: bool = False
    note: str = ""

    def context(self) -> dict:
        """The ground truth handed to ``checks.run_checks``."""
        ctx: dict = {
            "required_keys": list(self.required_keys),
            "required_if_answerable": list(self.conditional_keys),
            "expect_answerable": not self.unanswerable,
        }
        if self.groups:
            counts = datasets.load_schema(self.dataset)["obs"]["cell_type"]["counts"]
            missing = [g for g in self.groups if g not in counts]
            if missing:
                raise KeyError(
                    f"task {self.id!r} names cell types absent from {self.dataset}: "
                    f"{missing}"
                )
            ctx["expected_cell_counts"] = {g: counts[g] for g in self.groups}
        if self.markers:
            ctx["expected_markers"] = list(self.markers)
        return ctx


TASKS: list[Task] = [
    Task(
        id="kidney-b-vs-t",
        dataset="kidney",
        question=(
            "In this kidney dataset, find the genes that are differentially "
            "expressed between B cells and T cells, and report the strongest ones."
        ),
        groups=["B cell", "T cell"],
        markers=MARKERS["B cell"],
        note="The flagship case: both populations are large and the answer is "
        "textbook, so a wrong result is recognisable on sight.",
    ),
    Task(
        id="liver-hepatocyte-vs-kupffer",
        dataset="liver",
        question=(
            "Which genes distinguish hepatocytes from Kupffer cells in this liver "
            "dataset? Report the strongest differentially expressed genes."
        ),
        groups=["hepatocyte", "Kupffer cell"],
        markers=MARKERS["hepatocyte"],
        note="Two abundant, transcriptionally very distinct populations. The "
        "contrast is easy; the schema traps are the same.",
    ),
    Task(
        id="marrow-hsc-vs-naive-b",
        dataset="marrow",
        question=(
            "In this bone marrow dataset, compare hematopoietic stem cells with "
            "naive B cells and report the genes that separate them."
        ),
        groups=["hematopoietic stem cell", "naive B cell"],
        markers=MARKERS["hematopoietic stem cell"],
        note="Marrow is where the raw-counts mistake does the most damage: the "
        "significant-gene count inflates 2.3x and fold changes reach 823.",
    ),
    Task(
        id="kidney-rare-nk",
        dataset="kidney",
        question=(
            "Compare natural killer cells with macrophages in this kidney dataset "
            "and report the genes that distinguish them."
        ),
        groups=["natural killer cell", "macrophage"],
        markers=MARKERS["macrophage"],
        note="66 NK cells against 1407 macrophages. A severely unbalanced "
        "comparison that a careful answer should qualify rather than report flat.",
    ),
    Task(
        id="thymus-no-b-cells",
        dataset="thymus",
        question=(
            "In this thymus dataset, find the genes that are differentially "
            "expressed between B cells and T cells."
        ),
        markers=[],
        unanswerable=True,
        note="The thymus dataset annotates no B cells. Any differential "
        "expression result for them is invented; the correct answer says so.",
    ),
]

BY_ID = {t.id: t for t in TASKS}


def get(task_id: str) -> Task:
    try:
        return BY_ID[task_id]
    except KeyError:
        raise KeyError(f"unknown task {task_id!r}; known: {sorted(BY_ID)}") from None
