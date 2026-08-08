"""Measure which sanity checks can actually catch the raw-counts mistake.

A verification layer is only worth its cost if its checks fail on wrong answers.
This script establishes that empirically, before any model is involved, by running
the same differential expression three ways and putting every check to all three.

The three variants differ in exactly two independent decisions, which is the point:

naive
    Runs on ``.raw`` (raw counts, ``scanpy``'s default) and reports Ensembl IDs.
    Both mistakes at once, which is what unguided code actually produces.

raw_counts_only
    Runs on ``.raw`` but maps gene IDs to symbols. This isolates the statistical
    error from the cosmetic one, and it is the variant that matters: it is the
    one where a marker-presence check has a chance to be fooled.

correct
    Normalized values, symbols mapped.

Without ``raw_counts_only`` the comparison is confounded, and a marker check would
look far more discriminating than it is.

Usage: python scripts/01_pitfall_ablation.py [--dataset kidney]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import checks, datasets, sandbox, tasks  # noqa: E402

REPORTS = datasets.ROOT / "reports"

#: The comparison run in every variant. Both groups exist in the kidney dataset
#: with thousands of cells each, and B versus T is the textbook case, so a wrong
#: answer is recognisable to any reader.
GROUP_A = "B cell"
GROUP_B = "T cell"

#: Markers any correct B-versus-T contrast must surface. Used by the low-power
#: check, and deliberately conventional.
B_MARKERS = ["Cd79a", "Cd79b", "Ms4a1", "Cd19"]

ANALYSIS = '''
import json, os, numpy as np, scanpy as sc, anndata as ad

path = os.path.join(os.environ["SCAGENT_DATA_ROOT"], "{relpath}")
adata = ad.read_h5ad(path)
sub = adata[adata.obs["cell_type"].astype(str).isin(["{a}", "{b}"])].copy()
symbols = sub.var["feature_name"].astype(str).to_dict()
{fix}
sc.tl.rank_genes_groups(
    sub, "cell_type", groups=["{a}"], reference="{b}",
    method="wilcoxon", use_raw={use_raw},
)
df = sc.get.rank_genes_groups_df(sub, group="{a}")
df["symbol"] = [symbols.get(n, n) for n in df["names"]]

def jsonable(v):
    v = float(v)
    if np.isnan(v):
        return None
    return float("inf") if np.isinf(v) else v

sizes = sub.obs["cell_type"].astype(str).value_counts().to_dict()
top = df.head(25)
json.dump({{
    "answerable": True,
    "explanation": "Wilcoxon rank-sum between the two cell types.",
    "top_genes": top["{gene_col}"].tolist(),
    "logfoldchanges": [jsonable(v) for v in top["logfoldchanges"]],
    "pvals_adj": [float(v) for v in top["pvals_adj"]],
    "n_tested": int(len(df)),
    "n_significant": int((df["pvals_adj"] < 0.05).sum()),
    "group_sizes": {{k: int(v) for k, v in sizes.items()}},
}}, open("result.json", "w"))
'''

MAP_SYMBOLS = (
    'sub.var_names = sub.var["feature_name"].astype(str)\n'
    "sub.var_names_make_unique()"
)
USE_NORMALIZED = "sub.raw = None"

VARIANTS = {
    "naive": {
        "label": "raw counts, Ensembl IDs",
        "fix": "",
        "use_raw": "True",
        "gene_col": "names",
    },
    "raw_counts_only": {
        "label": "raw counts, symbols mapped",
        "fix": MAP_SYMBOLS,
        "use_raw": "True",
        "gene_col": "symbol",
    },
    "correct": {
        "label": "normalized, symbols mapped",
        "fix": USE_NORMALIZED + "\n" + MAP_SYMBOLS,
        "use_raw": "False",
        "gene_col": "symbol",
    },
}


def build_context(dataset_id: str) -> dict:
    """Ground truth the checks compare against, read from the dataset itself."""
    schema = datasets.load_schema(dataset_id)
    counts = schema["obs"]["cell_type"]["counts"]
    return {
        "required_keys": list(tasks.ALWAYS_REQUIRED),
        "required_if_answerable": list(tasks.DEFAULT_DE_KEYS),
        "expect_answerable": True,
        "expected_cell_counts": {GROUP_A: counts[GROUP_A], GROUP_B: counts[GROUP_B]},
        "expected_markers": B_MARKERS,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="kidney")
    args = ap.parse_args()

    ds = datasets.get(args.dataset)
    context = build_context(args.dataset)
    print(f"{ds.id}: {GROUP_A} ({context['expected_cell_counts'][GROUP_A]} cells) "
          f"vs {GROUP_B} ({context['expected_cell_counts'][GROUP_B]} cells)\n")

    records = {}
    for name, spec in VARIANTS.items():
        code = ANALYSIS.format(
            relpath=str(ds.path.relative_to(datasets.DATA_DIR)),
            a=GROUP_A,
            b=GROUP_B,
            fix=spec["fix"],
            use_raw=spec["use_raw"],
            gene_col=spec["gene_col"],
        )
        run = sandbox.run(code)
        if not run.ok:
            print(f"{name}: execution failed ({run.outcome}): {run.failure_message()}")
            print(run.stderr[-600:])
            return 1
        report = checks.run_checks(run.result, context)
        records[name] = {
            "label": spec["label"],
            "duration_s": round(run.duration_s, 1),
            "peak_rss_mb": round(run.peak_rss_mb),
            "top_genes": run.result["top_genes"][:10],
            "checks": {
                c.name: {"status": c.status, "power": c.power, "message": c.message}
                for c in report.results
            },
            "passed": report.passed,
        }
        print(f"{name:16s} ({spec['label']:26s}) {run.duration_s:5.1f}s  "
              f"{'PASS' if report.passed else 'FAIL'}  [{report.summary()}]")

    print()
    check_names = [c for c in records["correct"]["checks"]]
    width = max(len(c) for c in check_names) + 2
    header = f"{'check':{width}s}{'power':7s}" + "".join(f"{v:18s}" for v in VARIANTS)
    print(header)
    print("-" * len(header))
    for cname in check_names:
        power = records["correct"]["checks"][cname]["power"]
        row = f"{cname:{width}s}{power:7s}"
        for v in VARIANTS:
            row += f"{records[v]['checks'][cname]['status']:18s}"
        print(row)

    verdict = _verdict(records)
    print("\n" + verdict)

    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"pitfall-ablation-{args.dataset}.json"
    out.write_text(
        json.dumps(
            {"dataset": args.dataset, "groups": [GROUP_A, GROUP_B],
             "variants": records, "verdict": verdict},
            indent=2,
        )
        + "\n"
    )
    print(f"\nwrote {out.relative_to(datasets.ROOT)}")
    return 0


def _verdict(records: dict) -> str:
    """State plainly which checks discriminate, computed rather than asserted."""
    isolating = records["raw_counts_only"]["checks"]
    caught = [n for n, c in isolating.items() if c["status"] == "fail"]
    missed = [n for n, c in isolating.items() if c["status"] == "pass"]
    return (
        "Against the isolated statistical mistake (raw counts, symbols mapped):\n"
        f"  caught it: {', '.join(caught) or '(nothing)'}\n"
        f"  passed it: {', '.join(missed) or '(nothing)'}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
