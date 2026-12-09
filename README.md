# scrna-agent

Natural language to a single-cell analysis that has been checked, with the
checking measured against the mistakes it is supposed to catch.

Ask it for the genes that separate B cells from T cells in a kidney dataset and
it writes a scanpy script, runs it in a sandbox, inspects what came back, and
hands the failures to the model to correct. The interesting part is not the code
generation. It is that most of the ways this goes wrong do not raise an
exception, and that most of the checks you would reach for to catch them do not
work.

## The mistake this is built around

`scanpy`'s `rank_genes_groups` defaults to `use_raw=True`. On CELLxGENE-formatted
data, `adata.X` holds log-normalized values and `adata.raw.X` holds raw counts,
so the default silently runs differential expression on unnormalized counts. It
raises nothing. It returns a full result table.

Running it deliberately, both ways, on two datasets:

| | raw counts | normalized |
|---|---|---|
| top-50 genes recovered | 46 to 49 of 50 | (reference) |
| canonical B markers in top 50 | 8 of 8 | 8 of 8 |
| largest log2 fold change | 151 to 823 | 28 |
| genes called significant | 1124 to 2918 | 1034 to 1272 |

The gene ranking barely moves, because Wilcoxon is rank-based. What breaks is
everything computed from means: a log2 fold change of 823 is a 2^823-fold change,
and on marrow the significant-gene count inflates 2.3-fold.

So the result *looks* right. The list of genes a reader would skim is correct,
and every number beside it is not.

## Which checks can actually catch it

Nine checks, put to three variants of the same analysis. The middle variant is
the one that matters: raw counts, but with gene symbols mapped, so the
statistical mistake is isolated from the cosmetic one.

| check | power | naive | raw counts only | correct |
|---|---|---|---|---|
| answerability | high | pass | pass | pass |
| required_keys | high | pass | pass | pass |
| cell_counts | high | pass | pass | pass |
| result_alignment | high | pass | pass | pass |
| gene_symbols | high | **fail** | pass | pass |
| **logfc_magnitude** | high | **fail** | **fail** | pass |
| pvalue_range | high | pass | pass | pass |
| significant_fraction | high | pass | pass | pass |
| markers_present | low | **fail** | pass | pass |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/checks-power-dark.png">
  <img src="reports/figures/checks-power-light.png" alt="Status matrix of nine checks against three variants of the same analysis. Only logfc_magnitude fails the middle variant, raw counts with symbols mapped.">
</picture>

One check out of nine catches the isolated mistake. The marker-presence check,
the one everybody reaches for first, passes it: the raw-counts run recovers every
canonical marker, because the ranking survives. It is kept in the suite and
labelled low-power rather than deleted, and low-power checks are advisory. They
are reported, never retried on, and they cannot fail a run.

Reproduce with `make ablation`. No model is involved.

## How it works

**`datasets.py`** profiles each dataset once into JSON, and every prompt is
rendered from that rather than from the `.h5ad`. Prompts stay byte-identical
across runs, so caching and replication mean something, and the exact description
the model saw is committed with the results. The card states observations (value
ranges, dtypes, column names) rather than instructions, so the traps stay
inferable but not given away. `hints=True` adds the explicit warnings, which
exists so the two regimes can be compared.

**`sandbox.py`** runs model-written code in a subprocess with a wall-clock
timeout, an RSS watchdog and a scrubbed environment. The threat model is wrong
code, not hostile code: the realistic failures are an infinite loop, an accidental
densification of a 21647 x 17943 sparse matrix, and a script that exits zero
having written nothing. `RLIMIT_AS` is the obvious tool for the memory case and
is the wrong one on macOS, where numpy and numba reserve tens of gigabytes of
virtual address space at import; any cap tight enough to matter kills legitimate
work before it starts. Resident set size is what competes for the machine, so
that is what is sampled. Verified against the real workload: kidney B-vs-T
differential expression peaks at 1.7 GB and 42 s.

**`checks.py`** holds the checks and the record of which ones discriminate.

**`agent.py`** is the loop. Every attempt is recorded, not just the one that
worked, and the model is never shown the ground truth: failures are described in
terms of what was observed in its own output, a fold change of 151 or a group
size of 12, never the expected answer. Otherwise the loop becomes a search for
the key and the success rate says nothing about whether the checks work.

## Tasks

Five tasks over four tissues, with ground truth read from the datasets rather
than written by hand. One of them was meant to be unanswerable: the thymus
dataset's `cell_type` column has no B cells, so a B-versus-T result looked
invented. That was wrong, and the correction is below: 1954 B cells sit in
`free_annotation`, filed under "professional antigen presenting cell" in
`cell_type`. `answerable` is still a required key of every result, and a refusal
with an explanation is a correct outcome when the data really cannot answer;
the benchmark's genuinely unanswerable tasks are described in
`docs/trap-catalog.md`.

## Does the wording of a failure message matter?

The loop's first version told the model its fold changes implied the test "was
almost certainly run on raw counts rather than normalized values". True, and on
the liver task it did not work. The model responded competently, copying
`.raw.X` into `.X` and running `normalize_total` and `log1p`, and the fold change
came back 301, identical to the digit. The pipeline it built was correct; the
test never looked at it, because `rank_genes_groups` still defaulted to
`use_raw=True`. The message named the symptom's apparent cause while the defect
sat in a default argument.

So two arms, differing in exactly one string: the diagnosis, or the mechanism
spelled out with the parameter named. Same prompts, tasks, budget and model; the
first attempt of each task is literally the same cached call in both arms, so any
difference is attributable to the wording.

Five replicates per arm, 25 chains each. The check fired on 20 of 25 in both
arms, which it should: the first attempt is the same cached call either way, so
the arms start from the same mistakes.

| | chains that hit the check | corrected the call afterwards | run ended up passing |
|---|---|---|---|
| diagnosis | 20 of 25 | 14 (70%) | 16 (80%) |
| mechanism | 20 of 25 | **20 (100%)** | 19 (95%) |

| difference, mechanism minus diagnosis | estimate | 95% CI |
|---|---|---|
| corrected the call | +30pp | **+6pp to +48pp** |
| run passed | +15pp | 0pp to +32pp |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/feedback-wording-dark.png">
  <img src="reports/figures/feedback-wording-light.png" alt="Left: correction rate 70 percent for diagnosis versus 100 percent for mechanism, and pass rate 80 versus 95 percent. Right: the difference in percentage points with bootstrap intervals, one excluding zero and one touching it.">
</picture>

The two lines say different things and both are worth stating.

**Naming the mechanism made the model apply the fix every time**, and that
interval excludes zero. Told only the diagnosis, it corrected the call in 70% of
chains; told which parameter was reading which matrix, in 100%.

**Whether the whole run then passed is not established by this design.** That
interval touches zero. It should: a chain can learn the fix and still fail on an
unrelated pandas error, and those crashes are noise with respect to the wording.
Reporting the second number as a win would be reading past what the design
supports.

Intervals are bootstrapped over tasks, not over chains. The five tasks are the
sample being generalised from and their replicates are repeated measures of the
same task; resampling chains would treat five tasks as twenty-five and shrink the
interval to a width the design cannot support.

The single-replicate version of this experiment gave 2 of 3 against 3 of 4 and
looked like the same story. It was noise: the diagnosis arm's real correction
rate is 70%, not 67%, and its real pass rate is 80%, not 33%. Five tasks in one
pass cannot tell a 30-point effect from a coin flip, which is why the replicate
axis exists.

`reports/feedback-ablation.json` holds the per-chain record. Cost: $5.96.

### Correction: the thymus chains were graded backwards

The thymus task was answerable (see Tasks above). In every thymus chain the
model's first runnable script compared the 1954–1959 B cells from
`free_annotation` with the T cells, which is the right analysis. The old
answerability check failed it, and the retry message talked the model into
refusing. Eight chains, four per arm, ended in that refusal and were counted as
passing. Under the corrected grading they are false refusals.

The correction-rate column is about the code (did the next script stop reading
`.raw`) and does not change. The pass rates do:

| | run ended up passing, as first reported | regraded | thymus left out |
|---|---|---|---|
| diagnosis | 16/20 (80%) | 12/20 (60%) | 12/15 (80%) |
| mechanism | 19/20 (95%) | 15/20 (75%) | 15/15 (100%) |

| mechanism minus diagnosis, 95% CI over tasks | as first reported | regraded | thymus left out |
|---|---|---|---|
| corrected the call | +30pp (+6 to +48) | +30pp (+6 to +48) | +27pp (0 to +50) |
| run passed | +15pp (0 to +32) | +15pp (0 to +32) | +20pp (0 to +33) |

Regrading moves both arms down by the same four chains, so the differences stay.
Leaving thymus out removes one of five tasks, and the correction-rate interval
then touches zero. With four tasks the bootstrap has very few distinct
resamples, so the honest reading is that the wording effect on the fix is
suggestive in this design, and the larger benchmark is where it gets tested
again. The figure above still shows the numbers as first reported.

## Two bugs the harness had, and what they cost

Both were found by running the loop, not by reading it, and both are the reason
every attempt is recorded rather than just the final answer.

**A check with a false-positive mode does not merely waste attempts. It steers
the model into real errors.** The first p-value check asked for `pvals_adj`
without saying over which genes. A correct analysis reported the values it
displayed, the check read 100% significant and failed the run, and the model then
spent its retries chasing a defect that did not exist, introducing a genuine one
on the third attempt by switching to `use_raw=True`. Counts over all genes are
now separate keys with stated definitions.

**A directional expectation is not a sanity check.** The NK-versus-macrophage
task listed macrophage markers; the analysis correctly reported the genes up in
NK cells, and an otherwise clean result was failed and sent back to be fixed.
That check had already been measured as low-power. It should never have had a
vote.

## Setup

The datasets are Tabula Muris Senis as redistributed by CZ CELLxGENE (10x and
Smart-seq2), and live in a sibling checkout that `data/` symlinks into.
`notproven` (statistics and the call ledger) is expected as a sibling checkout
at `../notproven`.

```
make setup      # venv + install, including ../notproven
make profile    # cache the schema profiles (needed before any run)
make controls   # derived trap-free datasets in data/derived
make references # reference answers for every task
make validate   # grade hand-written right and wrong scripts, measure every check
make test       # the test suite
make ablation   # which checks can catch the mistake, no model involved
make run        # run the agent over the task set
```

Model calls go through the Claude Code CLI in headless mode, which bills against
a subscription rather than an API key. Responses are cached with the attempt
index in the key, so re-running an experiment is free while each attempt stays a
genuinely separate call.

On Intel macOS, `numba` and `llvmlite` are pinned: the current releases ship no
x86_64 wheels and building `llvmlite` from source fails.
