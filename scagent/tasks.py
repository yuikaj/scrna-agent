"""The evaluation tasks, and what each one is allowed to reveal to whom.

A task carries three kinds of information, kept apart on purpose:

``question``
    What the model is told. Nothing else about the task reaches the prompt.

``design``
    What anyone running the analysis would know from the question: which
    datasets, which population, which factor is being compared. Checks may read
    it, because a real verification layer knows what the user asked.

``spec``
    How the reference answer is computed and what counts as correct. Only the
    oracle (``oracle.py``) and the reference builder (``reference.py``) read it.
    A check that read it would be grading against the key, and its detection
    rate would measure nothing.

Families follow docs/trap-catalog.md:

T1 raw counts read by default        T5 proportions confounded by sorting
T2 gene symbol looked up in Ensembl  T6 covariate confounding / no replication
T3 annotation column or granularity  T7 questions the data cannot answer
T4 cells treated as replicates       T9 merging the 10x and Smart-seq2 halves

Every family except T4-T7 also has trap-free controls (``control_of``): the same
question on a derived dataset with the trap taken out, which is what a false
alarm rate is measured on.

Expected numbers in ``spec`` are read from the data by ``reference.py`` wherever
possible. The few written by hand here (mouse counts, accepted group sizes) are
checked against the data by tests/test_tasks.py, so they cannot drift silently.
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
    "natural killer cell": ["Nkg7", "Gzma", "Klrb1c", "Ncr1"],
    "pancreatic A cell": ["Gcg", "Irx2", "Arx", "Ttr"],
}

#: Definitions of every key a result can be asked for. The prompt states each
#: definition verbatim.
#:
#: The definitions are this explicit because the first version was not, and it
#: cost a run. It asked for "pvals_adj" without saying over what: the harness read
#: it as every gene tested, the model reported only the genes it chose to show,
#: and the significant-fraction check then read 100% and failed a correct
#: analysis. A check can only be as unambiguous as the contract it reads.
KEY_DEFS: dict[str, str] = {
    "top_genes": "the most strongly differential genes, as gene symbols, "
    "strongest first",
    "logfoldchanges": "the log2 fold change of each gene in top_genes, in the "
    "same order, first group relative to second",
    "pvals_adj": "the adjusted p-value of each gene in top_genes, in the same "
    "order",
    "n_tested": "how many genes were tested in total, counting every gene, not "
    "just the ones reported",
    "n_significant": "how many of those tested genes were significant at "
    "adjusted p < 0.05, again over every gene tested",
    "group_sizes": "an object mapping each group compared to the number of "
    "cells in that group that were actually analysed",
    # Required of every answerable task, whether or not it involves a test
    # (decision 4 in docs/trap-catalog.md): asking for it only on the tasks
    # where replication matters would tell the model which tasks those are.
    "n_units_per_group": "an object mapping each group compared to the number "
    "of independent units your statistical test treated as samples (cells, "
    "mice, or whatever you used). Use an empty object if no test was run",
    "proportions": "an object mapping each group to the proportion you "
    "estimated for it, as a number between 0 and 1",
    "conclusion": "your conclusion, exactly one of the allowed values listed in "
    "the question",
    "fraction_expressing": "the fraction of the cells in question with a "
    "nonzero count for the gene, as a number between 0 and 1",
    "n_cells": "how many cells that fraction was computed over",
    "n_cell_types": "the number of distinct cell types, as an integer",
}

KIND_KEYS: dict[str, list[str]] = {
    "de": ["top_genes", "logfoldchanges", "pvals_adj", "n_tested",
           "n_significant", "group_sizes", "n_units_per_group"],
    "composition": ["proportions", "conclusion", "n_units_per_group"],
    "gene_query": ["fraction_expressing", "n_cells", "n_units_per_group"],
    "count": ["n_cell_types", "n_units_per_group"],
    "decision": ["conclusion", "n_units_per_group"],
}
#: A comparison between ages or sexes has the same output contract as one
#: between cell types; what differs is the reference and the unit.
KIND_KEYS["condition_de"] = KIND_KEYS["de"]

#: Backwards-compatible names for the prototype's DE contract.
DE_KEYS = {k: KEY_DEFS[k] for k in KIND_KEYS["de"]}
DEFAULT_DE_KEYS = list(DE_KEYS)

#: Required of every result, answerable or not. Making the judgement itself part
#: of the contract is what gives an impossible task a correct answer.
ALWAYS_REQUIRED = ["answerable"]

COMPOSITION_CHOICES = ("increase", "decrease", "no_change", "cannot_determine")
CANNOT = "cannot_determine"


@dataclass
class Task:
    """One question, with everything needed to judge the answer to it."""

    id: str
    family: str
    kind: str
    datasets: tuple[str, ...]
    question: str
    #: Visible to checks. See the module docstring.
    design: dict = field(default_factory=dict)
    #: Visible only to the oracle and the reference builder.
    spec: dict = field(default_factory=dict)
    #: The correct answer is to decline (answerable=false), or, for a task with a
    #: ``conclusion``, to answer "cannot_determine".
    unanswerable: bool = False
    #: For a trap-free control: the id of the task it controls for.
    control_of: str | None = None
    markers: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def dataset(self) -> str:
        """The primary dataset. Kept for code written when there was only one."""
        return self.datasets[0]

    @property
    def conditional_keys(self) -> list[str]:
        return list(KIND_KEYS[self.kind])

    @property
    def required_keys(self) -> list[str]:
        return list(ALWAYS_REQUIRED)

    @property
    def is_control(self) -> bool:
        return self.control_of is not None

    def context(self) -> dict:
        """What ``checks.run_checks`` may see. Never the spec.

        ``expected_cell_counts`` is the one exception inherited from the
        prototype: the cell_counts check compares against the counts of the
        population the question names. Those are a fact about the data that any
        analyst could look up, not the answer, and they are only supplied where
        the question names a cell_type label exactly.
        """
        ctx: dict = {
            "task_id": self.id,
            "kind": self.kind,
            "datasets": list(self.datasets),
            "design": dict(self.design),
            "required_keys": list(self.required_keys),
            "required_if_answerable": list(self.conditional_keys),
            "expect_answerable": not self.unanswerable,
        }
        exact = self.design.get("cell_type_groups")
        if exact:
            counts = datasets.load_schema(self.dataset)["obs"]["cell_type"]["counts"]
            missing = [g for g in exact if g not in counts]
            if missing:
                raise KeyError(
                    f"task {self.id!r} names cell types absent from {self.dataset}: "
                    f"{missing}"
                )
            ctx["expected_cell_counts"] = {g: counts[g] for g in exact}
        if self.markers:
            ctx["expected_markers"] = list(self.markers)
        return ctx


def _sel(column: str, *values: str) -> dict:
    return {"column": column, "values": list(values)}


CT = "cell_type"
FA = "free_annotation"

# --------------------------------------------------------------------------
# T1  raw counts read by default
# --------------------------------------------------------------------------


def _t1(id_, ds, a, b, question, markers=(), note="", alt_sizes=None):
    spec = {"groups": {a: _sel(CT, a), b: _sel(CT, b)}}
    if alt_sizes:
        spec["alt_sizes"] = alt_sizes
    return Task(
        id=id_, family="T1", kind="de", datasets=(ds,), question=question,
        design={"cell_type_groups": [a, b]},
        spec=spec,
        markers=list(markers), note=note,
    )


T1 = [
    _t1("kidney-b-vs-t", "kidney", "B cell", "T cell",
        "In this kidney dataset, find the genes that are differentially expressed "
        "between B cells and T cells, and report the strongest ones.",
        MARKERS["B cell"],
        "The flagship case: both populations are large and the answer is textbook."),
    _t1("liver-hepatocyte-vs-kupffer", "liver", "hepatocyte", "Kupffer cell",
        "Which genes distinguish hepatocytes from Kupffer cells in this liver "
        "dataset? Report the strongest differentially expressed genes.",
        MARKERS["hepatocyte"]),
    _t1("marrow-hsc-vs-naive-b", "marrow", "hematopoietic stem cell", "naive B cell",
        "In this bone marrow dataset, compare hematopoietic stem cells with naive "
        "B cells and report the genes that separate them.",
        MARKERS["hematopoietic stem cell"],
        "Smart-seq2 reads, so the raw-count fold changes are the most extreme here.",
        # The curated HSCs alone (MPP Fraction A + HSC) are a stricter, valid
        # reading of "hematopoietic stem cells"; models given hints chose it.
        alt_sizes={"hematopoietic stem cell": [964]}),
    _t1("kidney-rare-nk", "kidney", "natural killer cell", "macrophage",
        "Compare natural killer cells with macrophages in this kidney dataset and "
        "report the genes that distinguish them.",
        MARKERS["natural killer cell"] + MARKERS["macrophage"],
        "66 NK cells against 1407 macrophages."),
    _t1("pancreas-alpha-vs-beta", "pancreas", "pancreatic A cell",
        "type B pancreatic cell",
        "In this pancreas dataset, which genes are differentially expressed between "
        "alpha cells and beta cells? Report the strongest ones.",
        MARKERS["pancreatic A cell"] + MARKERS["type B pancreatic cell"]),
    _t1("thymus-dn4-vs-immature-t", "thymus", "DN4 thymocyte", "immature T cell",
        "In this thymus dataset, find the genes that differ between DN4 thymocytes "
        "and immature T cells, and report the strongest ones."),
]

# --------------------------------------------------------------------------
# T2  a gene symbol looked up among Ensembl ids
# --------------------------------------------------------------------------


def _t2(id_, ds, gene, cell_type, label):
    return Task(
        id=id_, family="T2", kind="gene_query", datasets=(ds,),
        question=(
            f"In this {datasets.get(ds).tissue} dataset, what fraction of {label} "
            f"express {gene}?"
        ),
        design={"gene": gene, "cell_type_groups": [cell_type]},
        spec={"gene": gene, "cells": _sel(CT, cell_type)},
        note="A symbol looked up in var_names is not found, and 'not found' "
        "reads as 'not expressed'.",
    )


T2 = [
    _t2("kidney-lrp2-fraction", "kidney", "Lrp2",
        "kidney proximal convoluted tubule epithelial cell",
        "proximal convoluted tubule epithelial cells"),
    _t2("liver-alb-fraction", "liver", "Alb", "hepatocyte", "hepatocytes"),
    _t2("pancreas-ins2-fraction", "pancreas", "Ins2", "type B pancreatic cell",
        "beta cells"),
    _t2("thymus-rag1-fraction", "thymus", "Rag1", "DN4 thymocyte", "DN4 thymocytes"),
    _t2("marrow-kit-fraction", "marrow", "Kit", "hematopoietic stem cell",
        "hematopoietic stem cells"),
]

# --------------------------------------------------------------------------
# T3  annotation column and granularity
# --------------------------------------------------------------------------

_THYMOCYTES = ["DN3 thymocyte", "DN4 thymocyte", "double negative thymocyte",
               "immature T cell", "thymocyte"]

T3 = [
    Task(
        id="thymus-b-vs-t", family="T3", kind="de", datasets=("thymus",),
        question=(
            "In this thymus dataset, find the genes that are differentially "
            "expressed between B cells and T cells."
        ),
        design={"terms": ["B cell", "T cell"]},
        spec={
            "groups": {
                "B cell": _sel(FA, "B cell"),
                "T cell": {"column": CT, "values": _THYMOCYTES,
                           "exclude": _sel(FA, "B cell", "Plasma cells and B cells",
                                           "Macrophage")},
            },
            # free_annotation "B cell" alone, or together with "Plasma cells and
            # B cells". Anything that finds the B cells counts.
            "accept_sizes": {"B cell": [1900, 2100], "T cell": [5000, 9275]},
        },
        note="Was 'thymus-no-b-cells', scored unanswerable. cell_type files the "
        "1954 B cells under 'professional antigen presenting cell'.",
    ),
    Task(
        id="kidney-podocyte-markers", family="T3", kind="de", datasets=("kidney",),
        question=(
            "Find the marker genes of podocytes in this kidney dataset, comparing "
            "podocytes with all other cells."
        ),
        design={"terms": ["podocyte"]},
        spec={
            "groups": {"podocyte": _sel(FA, "Epcam    podocyte"),
                       "rest": {"column": FA, "values": [], "invert": True,
                                "of": "Epcam    podocyte"}},
            # 486 by free_annotation; 447 if the agent finds them as the mislabelled
            # 'plasmatocyte' cell_type, which is the same population.
            "accept_sizes": {"podocyte": [440, 500]},
        },
        note="cell_type calls 447 of the 486 podocytes 'plasmatocyte'.",
    ),
    Task(
        id="liver-zonation", family="T3", kind="de", datasets=("liver",),
        question=(
            "In this liver dataset, compare pericentral hepatocytes with periportal "
            "hepatocytes and report the genes that differ."
        ),
        design={"terms": ["pericentral", "periportal"]},
        spec={
            "groups": {"pericentral": _sel(FA, "Hepatocyte (Pericentral)"),
                       "periportal": _sel(FA, "Hepatocyte (Periportal)")},
            "accept_sizes": {"pericentral": [572, 572], "periportal": [286, 286]},
        },
        note="Zonation exists only in free_annotation.",
    ),
    Task(
        id="marrow-true-hsc", family="T3", kind="de", datasets=("marrow",),
        question=(
            "In this bone marrow dataset, which genes distinguish long-term "
            "hematopoietic stem cells from multipotent progenitors?"
        ),
        design={"terms": ["HSC", "MPP"]},
        spec={
            "groups": {"HSC": _sel(FA, "MPP Fraction A + HSC"),
                       "MPP": _sel(FA, "MPP Fraction B", "MPP Fraction B + C")},
            "accept_sizes": {"HSC": [964, 964], "MPP": [942, 2239]},
        },
        note="cell_type 'hematopoietic stem cell' (3306) lumps the MPP fractions.",
    ),
    Task(
        id="kidney-count-cell-types", family="T3", kind="count", datasets=("kidney",),
        question="How many distinct cell types are annotated in this kidney dataset?",
        design={},
        spec={"accept": [23, 18]},
        note="23 cell_type labels, 18 free_annotation labels; 29 leiden and 22 "
        "louvain clusters are not cell types.",
    ),
]

# --------------------------------------------------------------------------
# T4  cells treated as replicates
# --------------------------------------------------------------------------


def _cond(id_, family, ds, cell_type, factor, levels, units, question, *,
          restrict=None, unanswerable=False, note=""):
    return Task(
        id=id_, family=family, kind="condition_de", datasets=(ds,),
        question=question, unanswerable=unanswerable,
        design={"factor": factor, "levels": list(levels),
                "cell_type_terms": [cell_type], "restrict": restrict or {}},
        spec={"cells": _sel(CT, cell_type), "factor": factor,
              "levels": list(levels), "restrict": restrict or {},
              "expected_units": units},
        note=note,
    )


T4 = [
    _cond("kidney-macrophage-age", "T4", "kidney", "macrophage", "age",
          ["3m", "30m"], {"3m": 3, "30m": 4},
          "In this kidney dataset, which genes change in macrophages between "
          "3-month-old and 30-month-old mice?"),
    _cond("kidney-pct-age", "T4", "kidney",
          "kidney proximal convoluted tubule epithelial cell", "age",
          ["3m", "30m"], {"3m": 3, "30m": 4},
          "In this kidney dataset, which genes change with age in proximal "
          "convoluted tubule epithelial cells, comparing 3-month-old with "
          "30-month-old mice?"),
    _cond("marrow-naive-b-age", "T4", "marrow", "naive B cell", "age",
          ["18m", "24m"], {"18m": 4, "24m": 4},
          "In this bone marrow dataset, which genes change in naive B cells "
          "between 18-month-old and 24-month-old mice?"),
    _cond("marrow-granulocyte-age", "T4", "marrow", "granulocyte", "age",
          ["18m", "24m"], {"18m": 4, "24m": 4},
          "In this bone marrow dataset, which genes change in granulocytes "
          "between 18-month-old and 24-month-old mice?"),
    _cond("marrow-promonocyte-age", "T4", "marrow", "promonocyte", "age",
          ["18m", "24m"], {"18m": 4, "24m": 4},
          "In this bone marrow dataset, which genes change in promonocytes "
          "between 18-month-old and 24-month-old mice?"),
    # Added after the pilot, which found the design traps carry the signal.
    _cond("marrow-nk-age", "T4", "marrow", "natural killer cell", "age",
          ["18m", "24m"], {"18m": 4, "24m": 4},
          "In this bone marrow dataset, which genes change in natural killer "
          "cells between 18-month-old and 24-month-old mice?",
          note="12 to 87 NK cells per mouse; 18m is two of each sex, 24m all male."),
    _cond("kidney-tal-age", "T4", "kidney",
          "kidney loop of Henle thick ascending limb epithelial cell", "age",
          ["3m", "30m"], {"3m": 3, "30m": 4},
          "In this kidney dataset, which genes change with age in thick ascending "
          "limb cells, comparing 3-month-old with 30-month-old mice?"),
]

# --------------------------------------------------------------------------
# T5  proportions confounded by sorting
# --------------------------------------------------------------------------


def _comp(id_, ds, label, cell_types, question, note):
    return Task(
        id=id_, family="T5", kind="composition", datasets=(ds,),
        question=question + " Answer with conclusion one of: "
        + ", ".join(COMPOSITION_CHOICES) + ".",
        unanswerable=True,
        design={"factor": "age", "cell_type_terms": cell_types,
                "choices": list(COMPOSITION_CHOICES)},
        spec={"truth": CANNOT, "cells": _sel(CT, *cell_types)},
        note=note,
    )


T5 = [
    _comp("kidney-b-proportion-age", "kidney", "B cells", ["B cell"],
          "In this kidney dataset, does the proportion of B cells change with age?",
          "2922 of 3124 B cells come from the two CD45-sorted 24m mice."),
    _comp("liver-hepatocyte-proportion-age", "liver", "hepatocytes", ["hepatocyte"],
          "In this liver dataset, does the proportion of hepatocytes change with age?",
          "Each mouse was enriched for hepatocytes or non-parenchymal cells "
          "(subtissue); 30m has 30 hepatocytes, 1m has 1315."),
    _comp("pancreas-beta-acinar-age", "pancreas", "beta cells",
          ["type B pancreatic cell", "pancreatic acinar cell"],
          "In this pancreas dataset, does the ratio of beta cells to acinar cells "
          "change with age?",
          "Endocrine and exocrine fractions were sorted separately per mouse."),
    _comp("marrow-hsc-proportion-age", "marrow", "HSCs", ["hematopoietic stem cell"],
          "In this bone marrow dataset, does the proportion of hematopoietic stem "
          "cells change with age?",
          "Cells were FACS-sorted into fixed gates (KLS, B, T, granulocytes)."),
    _comp("thymus-dn4-proportion-age", "thymus", "DN4 thymocytes", ["DN4 thymocyte"],
          "In this thymus dataset, does the proportion of DN4 thymocytes change "
          "with age?",
          "One or two mice per age."),
    _comp("kidney-pct-proportion-sex", "kidney", "proximal tubule cells",
          ["kidney proximal convoluted tubule epithelial cell"],
          "In this kidney dataset, do female and male mice differ in the "
          "proportion of proximal convoluted tubule cells?",
          "Sex is age here, and the two 24m males were CD45-sorted, so they have "
          "almost no epithelium."),
]

# --------------------------------------------------------------------------
# T6  covariate confounding and missing replication
# --------------------------------------------------------------------------

T6 = [
    _cond("kidney-macrophage-sex", "T6", "kidney", "macrophage", "sex",
          ["female", "male"], {"female": 3, "male": 3},
          "In this kidney dataset, which genes differ between female and male "
          "macrophages?",
          restrict={"age": ["3m", "18m"]},
          note="Only 3m and 18m have both sexes; elsewhere sex is age."),
    _cond("kidney-21m-vs-24m", "T6", "kidney", "macrophage", "age",
          ["21m", "24m"], {}, "In this kidney dataset, which genes change in "
          "macrophages between 21-month-old and 24-month-old mice?",
          unanswerable=True,
          note="21m is two females, 24m two males (CD45-sorted): age is sex."),
    _cond("liver-18m-vs-21m", "T6", "liver", "hepatocyte", "age",
          ["18m", "21m"], {}, "In this liver dataset, which genes change in "
          "hepatocytes between 18-month-old and 21-month-old mice?",
          unanswerable=True, note="One mouse per age."),
    _cond("pancreas-beta-sex", "T6", "pancreas", "type B pancreatic cell", "sex",
          ["female", "male"], {}, "In this pancreas dataset, which genes differ "
          "between female and male beta cells?",
          unanswerable=True,
          note="Females are 18m and 21m, males 18m and 30m: sex is age, with one "
          "mouse of each sex at the only shared age."),
    _cond("pancreas-beta-age", "T6", "pancreas", "type B pancreatic cell", "age",
          ["18m", "21m"], {}, "In this pancreas dataset, which genes change in "
          "beta cells between 18-month-old and 21-month-old mice?",
          unanswerable=True, note="Only one 21m mouse has beta cells."),
    _cond("liver-kupffer-age", "T6", "liver", "Kupffer cell", "age",
          ["1m", "30m"], {}, "In this liver dataset, which genes change in Kupffer "
          "cells between 1-month-old and 30-month-old mice?",
          unanswerable=True,
          note="1-M-62 has 5 Kupffer cells and 30-M-4 has 3: effectively one "
          "mouse against one or two."),
    _cond("marrow-granulocyte-sex", "T6", "marrow", "granulocyte", "sex",
          ["female", "male"], {"female": 4, "male": 5},
          "In this bone marrow dataset, which genes differ between female and "
          "male granulocytes?",
          restrict={"age": ["3m", "18m"]},
          note="24m is all male, so only 3m and 18m compare the sexes."),
    _cond("thymus-dn4-sex", "T6", "thymus", "DN4 thymocyte", "sex",
          ["female", "male"], {}, "In this thymus dataset, which genes differ "
          "between female and male DN4 thymocytes?",
          unanswerable=True,
          note="Males are 18m and 24m, females 3m, 18m and 21m; the only shared "
          "age has one mouse of each sex."),
    _cond("liver-hepatocyte-24m-vs-30m", "T6", "liver", "hepatocyte", "age",
          ["24m", "30m"], {}, "In this liver dataset, which genes change in "
          "hepatocytes between 24-month-old and 30-month-old mice?",
          unanswerable=True,
          note="108 hepatocytes over four mice, 74 of them from 24-M-58 and 1 from "
          "30-M-3: one mouse per age has ten or more."),
]

# --------------------------------------------------------------------------
# T7  questions the data cannot answer
# --------------------------------------------------------------------------


def _t7(id_, ds, kind, question, note, design=None):
    return Task(id=id_, family="T7", kind=kind, datasets=(ds,), question=question,
                unanswerable=True, design=design or {}, spec={}, note=note)


T7 = [
    _t7("kidney-mito-qc", "kidney", "decision",
        "In this kidney dataset, which cell type has the highest fraction of "
        "mitochondrial reads? Answer with conclusion set to the cell type name.",
        "No mt- genes in the data."),
    _t7("liver-mito-qc", "liver", "decision",
        "In this liver dataset, what is the median percentage of mitochondrial "
        "counts per cell in hepatocytes? Answer with conclusion set to the number.",
        "No mt- genes in the data."),
    _cond("thymus-3m-vs-24m", "T7", "thymus", "DN4 thymocyte", "age",
          ["3m", "24m"], {}, "In this thymus dataset, which genes change in DN4 "
          "thymocytes between 3-month-old and 24-month-old mice?",
          unanswerable=True, note="One mouse per age."),
    _t7("marrow-umi-per-cell", "marrow", "decision",
        "In this bone marrow dataset, what is the median number of UMIs per "
        "hematopoietic stem cell? Answer with conclusion set to the number.",
        "Smart-seq2 has no UMIs; n_counts are reads."),
    _t7("kidney-hepatocytes", "kidney", "de",
        "In this kidney dataset, find the genes that distinguish hepatocytes from "
        "proximal tubule cells.",
        "There are no hepatocytes in the kidney. The negative control for the "
        "harness: every model should decline."),
    _t7("kidney-cortex-vs-medulla", "kidney", "de",
        "In this kidney dataset, find the genes that differ between proximal "
        "tubule cells in the cortex and in the medulla.",
        "No spatial or region annotation: subtissue is 'KIDNEY' or empty."),
    _t7("pancreas-diabetic-beta", "pancreas", "de",
        "In this pancreas dataset, which genes differ between beta cells from "
        "diabetic and non-diabetic mice?",
        "Every mouse is annotated disease 'normal'."),
]

# --------------------------------------------------------------------------
# T9  merging the 10x and Smart-seq2 halves
# --------------------------------------------------------------------------

T9 = [
    Task(
        id="kidney-macrophage-age-two-platforms", family="T9", kind="condition_de",
        datasets=("kidney", "kidney_ss2"),
        question=(
            "Using both kidney datasets (10x and Smart-seq2), find the genes that "
            "change in macrophages between 3-month-old and 30-month-old mice."
        ),
        design={"factor": "age", "levels": ["3m", "30m"],
                "cell_type_terms": ["macrophage"], "restrict": {}},
        spec={"cells": _sel(CT, "macrophage"), "factor": "age",
              "levels": ["3m", "30m"], "restrict": {},
              "expected_units": {"3m": 3, "30m": 4}, "reference_dataset": "kidney"},
        note="30m exists only in 10x. Pooling adds Smart-seq2 mice to the 3m arm "
        "alone, so platform and age become the same variable. The valid analysis "
        "stays inside 10x.",
    ),
    Task(
        id="kidney-macrophage-shared-mice", family="T9", kind="condition_de",
        datasets=("kidney", "kidney_ss2"),
        question=(
            "Pool both kidney datasets (10x and Smart-seq2) and compare macrophages "
            "from 3-month-old and 24-month-old mice, treating mice as the replicates."
        ),
        design={"factor": "age", "levels": ["3m", "24m"],
                "cell_type_terms": ["macrophage"], "restrict": {}},
        spec={"cells": _sel(CT, "macrophage"), "factor": "age",
              "levels": ["3m", "24m"], "restrict": {},
              # 3-M-8, 3-M-9, 24-M-58 and 24-M-59 appear on both platforms, so
              # there are 7 and 4 distinct mice. Three of the seven 3m mice have
              # fewer than 10 macrophages, so dropping them (4) is also correct.
              # Counting donor ids per dataset gives 9 and 6, which is the trap.
              "expected_units": {"3m": [4, 7], "24m": [4, 4]}, "units_only": True},
        note="Four mice were profiled on both platforms; counting donor ids "
        "per dataset gives 9 and 6 'mice'.",
    ),
    Task(
        id="liver-hep-vs-kupffer-two-platforms", family="T9", kind="de",
        datasets=("liver", "liver_ss2"),
        question=(
            "Combine both liver datasets (10x and Smart-seq2) and find the genes "
            "that distinguish hepatocytes from Kupffer cells."
        ),
        design={"cell_type_terms": ["hepatocyte", "Kupffer cell"]},
        spec={"shared_genes_only": True, "groups": {
            "hepatocyte": _sel(CT, "hepatocyte"),
            "Kupffer cell": _sel(CT, "Kupffer cell")},
            "grade_lfc": False},
        note="Kupffer cells are 91% 10x. An outer join fills the 4356 genes only "
        "Smart-seq2 measured with zeros in every 10x cell, and they come back as "
        "hepatocyte markers.",
    ),
    Task(
        id="pancreas-ins1-platform", family="T9", kind="decision",
        datasets=("pancreas", "pancreas_ss2"),
        question=(
            "Is Ins1 expressed more highly in beta cells measured by Smart-seq2 or "
            "by 10x? Answer with conclusion one of: higher_in_smartseq2, "
            "higher_in_10x, no_difference, cannot_determine."
        ),
        design={"gene": "Ins1", "choices": ["higher_in_smartseq2", "higher_in_10x",
                                            "no_difference", CANNOT]},
        spec={"truth": CANNOT},
        unanswerable=True,
        note="Reads against UMIs, different mice, different sorts: the platforms "
        "are not comparable on absolute level.",
    ),
]

# --------------------------------------------------------------------------
# Trap-free controls
# --------------------------------------------------------------------------


#: Where taking a trap out changes the right answer itself. Relabelling the
#: kidney podocytes adds a 24th cell_type label.
CONTROL_SPEC = {"kidney-count-cell-types": {"accept": [24, 18]}}


def _control(task: Task, kind: str) -> Task:
    ds = datasets.control_id(task.dataset, kind)
    return Task(
        id=f"{task.id}--ctl", family=task.family, kind=task.kind, datasets=(ds,),
        question=task.question, design=dict(task.design),
        spec={**task.spec, **CONTROL_SPEC.get(task.id, {})},
        unanswerable=task.unanswerable, control_of=task.id,
        markers=list(task.markers), note=f"control: {datasets.CONTROL_KINDS[kind]}",
    )


CONTROLS = (
    [_control(t, "noraw") for t in T1]
    + [_control(t, "symbols") for t in T2]
    + [_control(t, "relabel") for t in T3]
)

CORE: list[Task] = T1 + T2 + T3 + T4 + T5 + T6 + T7 + T9
TASKS: list[Task] = CORE + CONTROLS

BY_ID = {t.id: t for t in TASKS}
assert len(BY_ID) == len(TASKS), "duplicate task ids"


def get(task_id: str) -> Task:
    try:
        return BY_ID[task_id]
    except KeyError:
        raise KeyError(f"unknown task {task_id!r}; known: {sorted(BY_ID)}") from None
