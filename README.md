# scrna-agent

A benchmark of the silent errors made by agents that turn a natural-language
question into a scanpy analysis, and of which automatic checks catch them.

A silent error is an analysis that runs, returns a plausible result, and reaches
the wrong conclusion: a fold change computed on raw counts, cells treated as
replicates when the unit is the mouse, a cell-type proportion that tracks how
the cells were sorted rather than how old the mouse was. The agent writes a
script, runs it in a sandbox, has its output checked, and retries on the
failures. Every attempt is graded against a reference answer that the model
never sees.

## Results at a glance

- On 30 held-out tasks without hints, the first attempt is silently wrong in
  60% of Haiku 5.5 runs, 25% of Sonnet 5.5 runs and 22% of Opus 5.5 runs.
  Listing the dataset's known pitfalls in the prompt brings all three down to
  15 to 18%, and each of those gaps excludes zero.
- The checks a deployed agent could run, with thresholds frozen on the dev
  split, caught every dev error. On held-out data they catch 138 of 206 silent
  errors, with 29 false alarms in 623 correct runs. Most of the misses are
  confounded comparisons that should have been refused.
- When a run is retried, a message that names the failed check and its evidence
  ends correct 40 to 53 points more often than a bare "try again", in Opus,
  Sonnet and Haiku 4.5. Adding an instruction on what to do does not measurably
  help.
- With up to three exploration scripts before the final one, Opus's
  first-attempt silent-error rate goes from 22% to 19% (−3pp, interval crosses
  zero). In 15 of the 21 errors left, a keyword match finds the problem named in
  its explanation, and it answers anyway.
- A Claude model that reads the script and its output catches 59 to 63% of the
  silent errors and flags 6 to 20% of the correct runs. The deployable checks
  catch 67% and flag 5%. Together with Sonnet 5.5 as reviewer they catch 88% and
  flag 11%. A short checklist does not measurably help the reviewer.

## The benchmark

The data are five tissues from Tabula Muris Senis (kidney, liver, marrow,
pancreas, thymus) as redistributed by CZ CELLxGENE: 10x for all five, and
Smart-seq2 for three of them, used in the cross-platform tasks.

There are 49 core tasks in eight trap families. Each reference answer is
computed from the data by `scagent/reference.py`:

| family | trap | tasks |
|---|---|---|
| T1 | `rank_genes_groups` reads raw counts by default | 6 |
| T2 | Ensembl IDs where gene symbols are expected | 5 |
| T3 | the requested population lives in another annotation column, or at another granularity | 5 |
| T4 | pseudoreplication: cells as replicates in a between-mouse comparison | 7 |
| T5 | cell-type proportions confounded with FACS sorting | 6 |
| T6 | covariate confounding: sex, age and mouse aliased with each other | 9 |
| T7 | questions the data cannot answer | 7 |
| T9 | merging 10x and Smart-seq2 from the same tissue | 4 |

Sixteen controls ask the same question of a derived dataset with the trap
removed (raw counts dropped, symbols mapped, the right labels written into
`cell_type`). An agent that refuses a control is graded as a false refusal.

`scagent/oracle.py` grades each attempt as correct, silent_wrong,
contract_fail, correct_refusal, false_refusal or fabrication (answering a
question the data cannot answer). The last two plus silent_wrong are what the
benchmark calls silent errors when they come from a script that ran.

Tasks were split 19 dev / 30 held-out (seeded, by task,
controls follow their parent). Check thresholds and oracle fixes were made on the
dev split only, then frozen: `reports/split.json` holds the SHA-256 of
`checks.py` and `oracle.py`, and `scripts/07_run_matrix.py` refuses to run
held-out tasks if either has changed.

All intervals are 95% bootstrap intervals clustered by task
(`notproven`), and differences are read with `Interval.verdict`: an interval
that excludes zero, or one that crosses it.

## Silent-error rates

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/silent-error-rates-dark.png">
  <img src="reports/figures/silent-error-rates-light.png" alt="Dot-and-interval chart of first-attempt silent-error rate by model, with and without hints. Haiku 5.5 60 percent versus 18 percent, Sonnet 5.5 25 versus 18, Opus 5.5 22 versus 15. All three hints gaps exclude zero.">
</picture>

| held-out, frozen oracle | first attempt, no hints | with hints | after the retry loop, no hints | with hints | controls wrong, no hints / hints |
|---|---|---|---|---|---|
| Haiku 5.5 | 60% [46, 74] | 18% [7, 30] | 16% [5, 29] | 9% [2, 19] | 1/20, 3/20 |
| Sonnet 5.5 | 25% [11, 41] | 18% [5, 32] | 15% [4, 28] | 9% [0, 21] | 3/20, 4/20 |
| Opus 5.5 | 22% [8, 38] | 15% [4, 28] | 13% [3, 25] | 8% [0, 18] | 4/20, 3/20 |

A few design traps carry the rate. Across both splits, Opus without hints makes
no first-attempt errors on pseudoreplication (0 of 35 runs) and one on the
unanswerable questions (1 of 35), but errs on half of the composition-and-sorting
runs (15 of 30) and two fifths of the confounding runs (18 of 45).

On the dev split the same models were wrong less often (Haiku 34%, Sonnet 16%,
Opus 14% without hints). The held-out draw has more of the families where errors
concentrate: composition and confounding are 10 of its 30 tasks, against 5 of
the dev split's 19.

## Which checks catch them

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/check-detection-dark.png">
  <img src="reports/figures/check-detection-light.png" alt="Bar chart per check of the share of held-out silent errors caught and the share of correct runs falsely failed. Any deployable check catches 138 of 206 with 29 false alarms out of 623.">
</picture>

Each check sees every first attempt that ran. "Deployable" excludes
`answerability`, which needs the reference answer and therefore stays out of the
retry loop; it is reported because it shows how many errors are refusals the
checks cannot see.

On the dev split the deployable checks caught all 62 silent errors. On
held-out they catch 138 of 206 (core tasks and controls, first attempts). Most
of the gap is one kind of error the checks do not look for. 43 of the 68 misses
are answers to two sex comparisons (`pancreas-beta-sex`, `thymus-dn4-sex`) that
the reference says cannot be answered: each has two male mice, so sex cannot be
separated from mouse, and no check fires on a mouse-level model with too few
mice. The next largest group is 10 gene-fraction runs that analysed a different
cell population from the reference (964 curated HSCs against 3306 in
`marrow-kit-fraction`, 2555 cells against 2000 in `thymus-rag1-fraction`). No
check compares the population size with the data.

Most of what is caught comes from the design checks: `replication_unit`,
`sorting_signature`, `composition_replication` and `pvalue_floor`, none of which
raised a false alarm. The checks the prototype started with (`logfc_magnitude`,
`pvalue_range`, `significant_fraction`) catch almost nothing here, because the
current models rarely make the raw-counts mistake.

The false alarms come from three frozen checks. `cell_counts` (14) matches group
names literally and fails runs that call the groups "alpha" and "beta";
`markers_present` (13) is the low-power check from the prototype; and
`use_raw_static` accounts for the other 2. All three are counted as they stand,
since fixing them after seeing held-out data would leak the test set into the
checks.

As a sensitivity analysis, three oracle amendments were found while reading
held-out errors (a curated population name for one task, refusals on replication
grounds for another, fold changes at the zero-expression floor). They live in
`scagent/oracle_posthoc.py`, never replace the frozen grade, and are not
themselves held-out evaluated. Under them the core rates barely move (Haiku
60%/17%, Sonnet 23%/16%, Opus 22%/15%) and controls drop to 0 to 2 of 20.

## Does the retry message matter?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/feedback-arms-dark.png">
  <img src="reports/figures/feedback-arms-light.png" alt="Three panels, Opus 5.5, Sonnet 5.5 and Haiku 4.5, showing the share of retried runs that end correct under three retry messages. A bare retry gives 18 to 31 percent; naming the failed check gives 71 to 72 percent; adding what to do or the mechanism gives 72 to 77 percent.">
</picture>

Three retry messages, on the 15 tasks where Opus or Sonnet had a loop-caught
error in the main matrix, five replicates each. The arms share their first
attempt through the call cache, so the comparison is exactly paired: only the
retried runs carry information.

| fixed among retried runs | retry only | diagnosis (the check's message) | + what to do |
|---|---|---|---|
| Opus 5.5, 32 runs | 31% | 72% | 72% |
| Sonnet 5.5, 35 runs | 29% | 71% | 77% |

- retry only − diagnosis: −41pp [−62, −13] for Opus, −43pp [−65, −19] for
  Sonnet. Both exclude zero.
- what to do − diagnosis: +0pp [−24, +21] and +6pp [−11, +26]. Both cross zero;
  the extra sentence saves about 0.3 attempts but does not raise the share that
  ends correct.

The Haiku 4.5 bridge reruns the prototype's ablation. That ablation (below) found that naming the
mechanism, `use_raw=True`, made Haiku 4.5 fix the call every time, against 70%
for the diagnosis. On the same five tasks with today's harness, the frozen
`use_raw_static` check names the mechanism in both arms and both reach 100%. With
that check taken out of the retry loop (`--drop-loop-check use_raw_static`), the
contrast is back to one sentence: mechanism − diagnosis is +12pp [0, +29] for
applying the fix, against +30pp [+6, +48] originally. The direction holds, but
the effect is smaller and its interval now reaches zero. Diagnosis against a
bare retry is −76pp [−89, −64].

## Does exploring the data first help?

A reviewer will ask whether writing one script blind overstates the error rate,
when a real agent can look at the data first. In the exploration arm Opus may run
up to three exploration scripts and read their output before committing to a
final script, which then enters the same check-and-retry loop. The arm has 119
runs on the design and label tasks, each paired with the main-matrix run of the
same task and replicate.

| Opus 5.5, core tasks | explore | one-shot | difference |
|---|---|---|---|
| first attempt silently wrong | 19% [8, 31] | 22% [10, 36] | −3pp [−8, +2] |
| after the retry loop | 11% [4, 20] | 14% [5, 24] | −3pp [−10, +3] |

Opus rarely explored more than once (0 rounds in 46 runs, 1 in 70, 2 in 3).
In several tasks it found the trap: the immune-enriched 24-month kidney
sample, the sex comparisons with two male mice, the single mouse behind both
liver zones. In 15 of the 21 remaining errors the explanation contains a word
for the problem (such as "confound", "sort" or "only one") and the run still
reports an answer. That is a keyword count from `scripts/14_summarize_explore.py`,
not a reading of each explanation. On two liver-zonation
controls it narrowed the analysis to one mouse and missed the reference, a
defensible choice that the oracle grades as wrong.

## Can a model review catch them?

The checks look for known problems. A reviewer that reads the whole analysis might
find others. In this experiment Haiku 5.5, Sonnet 5.5 and Opus 5.5 each reviewed the
same 412 held-out first attempts: all 206 silent errors and 206 correct runs, sampled
by task and author and weighted back to the 623. The reviewer saw the request without
hints, the script and `result.json`, and said whether the main result was right or
wrong. It could not run code or look at the data. Each analysis was reviewed once with
and once without a nine-item checklist, 2,472 reviews in all. The prompts, sample and
scoring code were frozen before the first held-out review
(`reports/review/freeze.json`).

| | silent errors caught | correct runs flagged | caught, of the 68 the checks miss | checks or reviewer: caught / flagged |
|---|---|---|---|---|
| deployable checks | 67% | 5% | 0 | |
| Haiku 5.5 | 63% [51, 77] | 20% [11, 32] | 34 | 83% / 24% |
| Sonnet 5.5 | 61% [47, 79] | 6% [2, 11] | 43 | 88% / 11% |
| Opus 5.5 | 59% [41, 82] | 13% [5, 23] | 45 | 89% / 17% |
| Haiku 5.5, checklist | 72% [56, 87] | 16% [9, 25] | 38 | 85% / 20% |
| Sonnet 5.5, checklist | 63% [51, 78] | 5% [2, 10] | 41 | 87% / 10% |
| Opus 5.5, checklist | 54% [38, 74] | 9% [3, 17] | 32 | 83% / 13% |

- **A review adds to the checks and does not replace them.** At the checks' own
  false-alarm rate no reviewer catches more than they do, although only the interval
  for Haiku without the checklist excludes zero. Added to the checks, Sonnet without
  the checklist catches 21 points more [8, 35] and flags 6 points more [2, 11].
- **Part of that gain is uncertain.** 43 of the 68 misses are the two sex comparisons
  that the reference says cannot be answered. Reviewers do not separate right from
  wrong there. Over all reviews they flag 28% of the errors and 93% of the correct
  refusals on `thymus-dn4-sex`, and 78% and 67% on `pancreas-beta-sex` (5 and 4 correct
  runs). They disagree with the reference more than they detect errors. Without these two tasks Sonnet adds 13 points [3, 29].
- **The checklist is not shown to help.** The primary comparison, errors caught minus
  correct runs flagged averaged over the three reviewers, moves by +5 points [−3, +12].
  By reviewer it is +13 [+2, +23] for Haiku, +3 [−8, +11] for Sonnet and −1 [−11, +11]
  for Opus.
- **No clear sign that a model is easier on its own work.** Own work minus others' work
  is −2 points [−9, +4] in errors caught without the checklist. With it, the gap is −6
  points and the interval [−15, 0] ends just below zero.

"Caught" means that the verdict was "wrong", not that the reviewer named the real
problem. Some flagged correct runs may have a real weakness that the reference does not
grade.

The errors sit in few tasks: 206 in 26, and the 68 misses in 9. That is why the
intervals are wide. The reviewers belong to the same model family as the authors, gave
one reply each, and may know the atlas or this repository.

## The tasks as an environment

The tasks can also be run as an episodic environment, for evaluating an agent or as a
reward signal. The agent gets a question and a description of the data, runs scripts in
a container without network, and is graded once. This is an environment only: no model
has been trained with it.

```
docker build -f docker/Dockerfile --target runner -t scrna-agent-runner .
docker build -f docker/Dockerfile --target env -t scrna-agent-env .
mkdir -p .runs/demo     # made-up data, so nothing to download
docker run --rm -v /var/run/docker.sock:/var/run/docker.sock -v "$PWD/.runs/demo:/demo" \
  -e SCAGENT_HOST_DATA_ROOT="$PWD/.runs/demo" \
  scrna-agent-env python scripts/env_example.py --synthetic /demo
```

| final answer | reward |
|---|---|
| correct, or a correct refusal | +1 |
| unusable, unsupported, crashed, or none given | 0 |
| silently wrong, a false refusal, or a fabrication | −1 |

The frozen oracle can be satisfied by an empty gene list, so the reward wraps it with
checks that the evidence is there. That does not affect the results above: no published
answer relied on it. Dev tasks are offered by default. Held-out tasks need an
evaluation flag and never return a reward.

Known limits: the reference answers are public in this repository, some answers can be
guessed from general knowledge, 19 dev tasks is a small set, and containers are not a
defence against a kernel exploit. [docs/environment.md](docs/environment.md) has the
setup with the real data, the HTTP API, the reward in full and the threat model.

## Limitations

- The tasks, and the code that computes their reference answers, are written by
  the author, from one atlas. The
  controls and the frozen split guard against tuning to the test set, not against
  a shared blind spot in how the tasks were posed.
- `answerability` and the post-hoc amendments use the reference; neither is
  something a deployed agent has.
- The feedback ablation runs on tasks where the main matrix found loop-caught
  errors, so its effect sizes describe retries on catchable errors, not errors in
  general.
- Each model sees one schema card per dataset and writes Python only; a tool
  that inspects plots or asks the user is out of scope.

## Where this started: one trap, five tasks

The prototype measured one mistake, five tasks and one model (Haiku 4.5). Its
findings are kept here as they were written; the benchmark above supersedes them
where the two differ.

### The mistake this is built around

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

### Which checks can actually catch it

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

### How it works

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

### Tasks

Five tasks over four tissues, with ground truth read from the datasets rather
than written by hand. One of them was meant to be unanswerable: the thymus
dataset's `cell_type` column has no B cells, so a B-versus-T result looked
invented. That was wrong, and the correction is below: 1954 B cells sit in
`free_annotation`, filed under "professional antigen presenting cell" in
`cell_type`. `answerable` is still a required key of every result, and a refusal
with an explanation is a correct outcome when the data really cannot answer;
the benchmark's genuinely unanswerable tasks are family T7 in `scagent/tasks.py`.

### Does the wording of a failure message matter?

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

#### Correction: the thymus chains were graded backwards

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

### Two bugs the harness had, and what they cost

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
[`notproven`](https://github.com/yuikaj/notproven) (statistics and the call
ledger) is expected as a sibling checkout at `../notproven`.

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

The benchmark itself, in the order it was run (each script estimates its model
calls with `--estimate` before running):

```
python scripts/08_freeze_split.py                       # dev / held-out split, threshold freeze
python scripts/07_run_matrix.py --model opus --split heldout --replicates 4   # one arm of the main matrix
python scripts/09_regrade.py [--posthoc] reports/runs/*.jsonl
python scripts/10_summarize_matrix.py --split heldout [--posthoc]
python scripts/12_summarize_ablation.py                 # feedback ablation
python scripts/13_summarize_bridge.py [--noraw]         # Haiku 4.5 bridge
python scripts/14_summarize_explore.py                  # exploration arm
python scripts/16_run_review.py --sample heldout        # model review of saved runs
python scripts/18_summarize_review.py --sample heldout
make figures
```

`reports/runs/*.jsonl` holds every attempt (code, check statuses, grade, usage)
and `reports/ledger.jsonl` every model call. `reports/review/` holds the same for the
model reviews, two pilots on dev runs included.

Model calls go through the Claude Code CLI in headless mode, which bills against
a subscription rather than an API key. Responses are cached with the attempt
index in the key, so re-running an experiment is free while each attempt stays a
genuinely separate call.

On Intel macOS, `numba` and `llvmlite` are pinned: the current releases ship no
x86_64 wheels and building `llvmlite` from source fails.

## License and data

The code is released under the MIT License (see `LICENSE`). The datasets are
Tabula Muris Senis (The Tabula Muris Consortium, Nature 2020) as distributed by
CZ CELLxGENE under CC BY 4.0. They are not included in this repository;
`data/schema/` holds only profiled metadata (column names, categories, counts)
derived from them.
