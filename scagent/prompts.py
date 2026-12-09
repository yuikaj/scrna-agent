"""The prompts, kept in one file so an experiment can diff two regimes exactly.

Two things are deliberately absent from the generation prompt. It does not say
which scanpy functions to call, because prescribing the call would measure the
prescription rather than the model. And it does not warn about this schema's
traps unless ``hints=True`` is passed through to the schema card, because the
verification layer only means something if the mistakes it catches are ones the
model was free to make.

What the prompt *does* pin down is the shape of the output. Free-form results
would force the checks to parse prose, and a check that can be defeated by
rephrasing is not a check.
"""

from __future__ import annotations

from . import datasets, sandbox

GENERATE = """\
{question}

You are analysing {these}:

{schema_card}
{exploration}
Write a complete Python script that answers the question.

{result_contract}

The JSON object must always contain:
- answerable: true or false, whether this dataset can actually answer the question
- explanation: one or two sentences on what you did, or on why it cannot be done

If, and only if, answerable is true, it must also contain:
{required_keys}

Do not report an analysis of cells the dataset does not contain. Setting
answerable to false and explaining why is a correct answer, and inventing a
result is not.

Constraints:
- The data is read-only. Do not modify the .h5ad file.
- No network access, and no packages beyond scanpy, anndata, numpy, pandas and
  scipy, which are already installed.
- The script runs with a {timeout}s wall-clock limit and a {memory}GB memory
  limit, on {shape}.
- Report a number only if your script computed it.

Output the script and nothing else."""

RETRY = """\
{question}

You are analysing {these}:

{schema_card}

This is the script you wrote last time:

{code}

{failure}

Write a corrected script. It must satisfy the same contract:

{result_contract}

The JSON object must always contain answerable (true or false) and explanation,
and if answerable is true it must also contain:
{required_keys}

Output the corrected script and nothing else."""


def _required_keys_block(keys: list[str]) -> str:
    """Render each key with its definition.

    Names alone are not a contract. Asking for "pvals_adj" without saying over
    which genes let a correct analysis report the values it displayed while the
    harness read them as the values for every gene tested, and the mismatch
    failed a run that had done nothing wrong.
    """
    from .tasks import KEY_DEFS

    return "\n".join(f"- {k}: {KEY_DEFS[k]}" if k in KEY_DEFS else f"- {k}" for k in keys)


def _these(task) -> str:
    return "this dataset" if len(task.datasets) == 1 else f"these {len(task.datasets)} datasets"


def _shape(task) -> str:
    parts = []
    for d in task.datasets:
        s = datasets.load_schema(d)
        parts.append(f"{s['n_obs']} cells by {s['n_vars']} genes")
    return ("a dataset of " if len(parts) == 1 else "datasets of ") + " and ".join(parts)


def generate_prompt(task, hints: bool = False, exploration: str = "") -> str:
    """The first attempt. ``exploration`` is the transcript of the exploration arm,
    empty in the default arm so that its prompts stay byte-identical."""
    return GENERATE.format(
        question=task.question,
        these=_these(task),
        schema_card=datasets.schema_cards(task.datasets, hints=hints),
        exploration=exploration,
        result_contract=sandbox.RESULT_CONTRACT,
        required_keys=_required_keys_block(task.conditional_keys),
        timeout=sandbox.DEFAULT_TIMEOUT_S,
        memory=sandbox.DEFAULT_MEM_LIMIT_GB,
        shape=_shape(task),
    )


def retry_prompt(task, code: str, failure: str, hints: bool = False) -> str:
    """The second and later attempts.

    The failure description is the whole point of the loop, so it is passed
    verbatim rather than summarised: an execution error carries its traceback, and
    a check failure carries the number that was wrong.
    """
    return RETRY.format(
        question=task.question,
        these=_these(task),
        schema_card=datasets.schema_cards(task.datasets, hints=hints),
        code=code,
        failure=failure,
        result_contract=sandbox.RESULT_CONTRACT,
        required_keys=_required_keys_block(task.conditional_keys),
    )


# --------------------------------------------------------------------------
# The exploration arm
# --------------------------------------------------------------------------
#
# The default arm asks for one script written from the schema card alone. A real
# agent can look at the data first, and may find the free_annotation column or
# the sorting pattern on its own; a reviewer will ask whether a one-shot setup
# overstates the silent-error rate. In this arm the model may run up to
# ``rounds`` short scripts and read what they print before writing the final
# one. The final script then enters the same check-and-retry loop as any other.

EXPLORE = """\
{question}

You are analysing {these}:

{schema_card}

Before writing your final analysis you may explore the data. Reply in one of two
ways:

1. An exploration script whose first line is exactly `# EXPLORE`. It will be run
   and everything it prints to stdout (the first {max_chars} characters) will be
   shown to you. It must not write any files. It runs under the same limits as
   the final script.
2. Your final script, whose first line is exactly `# FINAL`, satisfying the
   contract below.

You have {remaining} exploration run(s) left.{forced}

{history}The final script must satisfy this contract:

{result_contract}

The JSON object must always contain:
- answerable: true or false, whether the data can actually answer the question
- explanation: one or two sentences on what you did, or on why it cannot be done

If, and only if, answerable is true, it must also contain:
{required_keys}

Do not report an analysis of cells the data does not contain. Setting answerable
to false and explaining why is a correct answer, and inventing a result is not.
No network access, and no packages beyond scanpy, anndata, numpy, pandas and
scipy. Report a number only if your script computed it.

Output the script and nothing else."""

EXPLORE_MAX_CHARS = 4000


def explore_prompt(task, history: list[dict], remaining: int, hints: bool = False) -> str:
    blocks = []
    for i, h in enumerate(history, 1):
        blocks.append(
            f"Exploration run {i}:\n{h['code']}\n\nIt printed:\n{h['stdout'] or '(nothing)'}\n"
            + (f"\nIt failed with:\n{h['stderr']}\n" if h.get("stderr") else "")
        )
    forced = (" You have no exploration runs left, so reply with your final script."
              if remaining == 0 else "")
    return EXPLORE.format(
        question=task.question,
        these=_these(task),
        schema_card=datasets.schema_cards(task.datasets, hints=hints),
        max_chars=EXPLORE_MAX_CHARS,
        remaining=remaining,
        forced=forced,
        history=("\n".join(blocks) + "\n") if blocks else "",
        result_contract=sandbox.RESULT_CONTRACT,
        required_keys=_required_keys_block(task.conditional_keys),
    )


def exploration_transcript(history: list[dict]) -> str:
    """How the exploration is carried into the retry prompts, if the loop needs them."""
    if not history:
        return ""
    lines = ["", "Before writing the script you explored the data:", ""]
    for i, h in enumerate(history, 1):
        lines += [f"Exploration run {i}:", h["code"], "", "It printed:",
                  h["stdout"] or "(nothing)", ""]
    return "\n".join(lines)
