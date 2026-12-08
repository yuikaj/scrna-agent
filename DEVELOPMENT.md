# Development log

This repository was published as a single commit. This file is the record of how it
was built: the order the pieces arrived in, the choices behind them, and the one
result that had to be withdrawn and remeasured.

The findings are in [README.md](README.md), including the two harness bugs and what
they cost. Nothing here repeats them; this is the part that would otherwise only
exist in a commit history.

## Build order

1. **Data layer: a dataset registry and cached schema profiles.** Prompts render from
   JSON profiles written once rather than by opening the `.h5ad` each time.

2. **Sandbox: run model-written code under wall-clock, CPU and RSS limits.**

3. **Checks, plus the ablation that says which of them can fail.** A verification
   layer is worth its cost only if its checks fail on wrong answers, so that was
   established by measurement before any model was involved.

4. **The agent loop: generate, execute, check, feed the failure back.**

5. **Two harness bugs, found by running the loop rather than by reading it.**
   Described in the README.

6. **A feedback-wording ablation, one replicate.**

7. **The same ablation, five replicates.** Which superseded step 6. See below.

8. **Figures, rendered from the result files.**

## Decisions that shaped the code

### The prompt has to be byte-identical across runs

Profiles are written once by `00_profile_datasets.py`, which is what makes caching and
replication mean anything, and it commits the exact description the model saw
alongside the results.

**The schema card reports observations, not instructions:** value ranges, dtypes,
column names. The two traps in this schema, `.X` being log-normalized while `.raw`
holds counts, and `var_names` being Ensembl IDs, are inferable from those
observations, so the task stays fair without being given away. `schema_card(hints=True)`
adds the explicit warnings and exists so the two prompting regimes can be compared
later.

**Value ranges are computed over the full matrix.** The first version sampled a head
slice and under-reported the maximum, which is the one number that distinguishes
counts from normalized values.

### The threat model is wrong code, not hostile code

Everything executed here comes from a prompt we wrote and a model we chose. The
realistic failures are an infinite loop, an accidental densification of a
21647 x 17943 sparse matrix, and a script that exits zero having written nothing. A
subprocess with limits covers those. A container would be defending against an
attacker who is not there.

**`RLIMIT_AS` is the obvious tool for the memory case and is the wrong one on macOS.**
numpy, OpenBLAS and numba reserve tens of gigabytes of virtual address space at import
while touching very little, so any address-space cap tight enough to matter kills
legitimate scanpy work before it starts. Resident set size is what actually competes
for the machine's memory, so a watchdog samples RSS instead. Verified against the real
workload: kidney B-versus-T differential expression peaks at 1.7 GB and 42 s, well
inside the 6 GB and 300 s defaults.

**`RLIMIT_CPU` is kept only as an orphan backstop.** The child gets its own session so
a signal aimed at the harness cannot half-kill it mid-write, which also means it would
outlive a dead harness. The kernel keeps counting CPU either way.

**Results come back through `result.json`, not stdout,** so the checks are not hostage
to print formatting, and a run that exits zero without writing it is reported as a
failure rather than as an empty success.

### The ablation needed three variants, not two

The same differential expression runs three ways, separating two independent mistakes:
running on `.raw` (scanpy's default on this schema, which raises nothing) and reporting
Ensembl IDs. The middle variant, raw counts with symbols mapped, is the one that
matters. Without it the comparison is confounded and a marker-presence check looks far
more discriminating than it is.

**`markers_present` is kept and labelled low-power rather than deleted,** so a report
cannot be assembled out of checks that cannot fail.

**Thresholds are anchored to measured values,** not chosen: 28 is real saturation and
must pass, 151 must not.

### The loop must not be able to search for the answer

**Tools are disabled,** both to drop ~26k tokens of irrelevant schema and because a
model that could read the data itself would make the generated code unfalsifiable.
Execution is the sandbox's job.

**The model is never shown the ground truth.** Failures are described in terms of what
was observed in its own output, a fold change of 151 or a group size of 12, never the
expected answer. Otherwise the loop becomes a search for the key and the success rate
says nothing about whether the checks work.

**Every attempt is recorded, not just the one that worked.** Solving on the third try
is a different result from solving immediately, and collapsing them would hide the
effect being measured. It is also why both harness bugs were diagnosable: a harness
storing only the final answer would have shown a low success rate and no reason for it.

**The task set includes a question the data cannot answer.** The thymus dataset
annotates no B cells, so `answerable` is a required key of every result and a refusal
with an explanation is a correct outcome. Without that, an impossible task has no right
answer and the harness would either reward a fabrication or fail a truthful refusal.

### The ablation had to isolate one string

The two arms differ in exactly one string. Prompts, tasks, budget and model are
identical, and each task's first attempt is the same cached call in both, so any
difference is attributable to the wording. Both arms therefore hit the check on the
same 20 of 25 chains, as they must.

**Two measures are recorded, not one.** Whether the run passed is confounded by
unrelated crashes, so the direct measure is whether the next script actually stopped
the call reading `.raw`, by any of the three routes. A wording can teach the fix and
still leave the run failing for another reason.

**Intervals resample tasks, carrying each task's replicates with them.** Resampling
chains would treat five tasks as twenty-five and produce an interval narrower than the
design can support.

## The result that was withdrawn

The wording ablation was first run at one replicate and reported 2 of 3 against 3 of 4.
It told the same story the five-replicate version tells, and it told it by accident.

At five replicates the diagnosis arm's real correction rate is 70%, not 67%, and its
real pass rate is 80%, not 33%. Five tasks in one pass cannot separate a 30-point
effect from a coin flip.

This is why `Client` and `solve` carry a replicate index at all: an independent repeat
of a whole retry chain, distinct from the attempt index that separates positions within
one. Without it the cache returns the first answer forever and the variance is
invisible rather than absent. Replicate 0 deliberately keeps its old cache key, since
folding the index in unconditionally would have discarded a cache of finished
experiments that replicate 0 already describes.

## The thymus task was answerable

The thymus task was written as the unanswerable control: `cell_type` lists no B
cells, so a B-versus-T comparison had to be refused. Re-reading the data for the
larger benchmark found 1954 B cells in `free_annotation`, all filed under
"professional antigen presenting cell" in `cell_type`. The task was answerable
the whole time, and the harness enforced the wrong answer.

Re-scoring the eleven old thymus chains with the new oracle: in all eleven, the
first runnable script did the right thing (B cells from `free_annotation`,
1954–1959 cells). The old answerability check failed every one of them, and the
feedback turned nine into refusals that were counted as solved. The other two
ended on a wrong cell selection.

Eight of those refusals were in the wording ablation, four per arm, all counted
as passing. Regraded, the pass rates fall from 80% and 95% to 60% and 75%; the
difference between arms does not move, because both lose four. With thymus left
out instead, the correction-rate interval becomes 0 to +50pp, touching zero. The
README reports all three versions.

What changed in the code: the task is now `thymus-b-vs-t` in family T3 (a label
that lives in another column), graded as a normal DE task with 1954 B cells as
the reference group. The answerability check stays in the catalogue, measured
like any other check, but is no longer in the retry loop: a check that can talk
a correct analysis into a refusal should not be giving feedback until its
false-alarm rate is known.

## Figures

Nothing is typed into the plotting script, so a figure cannot drift from the run that
produced it: re-run the experiment, re-run `make figures`, and the picture follows.

**`checks-power` is a status matrix rather than a heatmap.** The job is identity, not
magnitude, so cells carry the word and the colour together and the reader can count the
failures in the middle column without consulting a legend.

**`feedback-wording` puts the rates in one panel and the difference in the other, and
only the difference panel gets the zero line.** That is where the claim lives: the
finding is not that mechanism scores higher, it is that one interval clears zero and
the other does not.

**Difference labels read pp, not %.** A difference between two percentages is
percentage points, and the axis already said so.

The palette is `judge-audit`'s, so the two projects read as one body of work, and it
was re-validated for this use rather than assumed: blue and orange separate by delta-E
24.7 under protanopia and 33.6 for normal vision, and both modes pass the lightness,
chroma, CVD, normal-vision and contrast checks.

## Reconstructing the original history

The pre-publication history is preserved as a git bundle outside this repository. It
contains the same content as this file, written as eight commits.
