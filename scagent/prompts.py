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

You are analysing this dataset:

{schema_card}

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
  limit, on a dataset of {n_obs} cells by {n_vars} genes.
- Report a number only if your script computed it.

Output the script and nothing else."""

RETRY = """\
{question}

You are analysing this dataset:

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
    from .tasks import DE_KEYS

    return "\n".join(f"- {k}: {DE_KEYS[k]}" if k in DE_KEYS else f"- {k}" for k in keys)


def generate_prompt(task, hints: bool = False) -> str:
    schema = datasets.load_schema(task.dataset)
    return GENERATE.format(
        question=task.question,
        schema_card=datasets.schema_card(task.dataset, hints=hints),
        result_contract=sandbox.RESULT_CONTRACT,
        required_keys=_required_keys_block(task.conditional_keys),
        timeout=sandbox.DEFAULT_TIMEOUT_S,
        memory=sandbox.DEFAULT_MEM_LIMIT_GB,
        n_obs=schema["n_obs"],
        n_vars=schema["n_vars"],
    )


def retry_prompt(task, code: str, failure: str, hints: bool = False) -> str:
    """The second and later attempts.

    The failure description is the whole point of the loop, so it is passed
    verbatim rather than summarised: an execution error carries its traceback, and
    a check failure carries the number that was wrong.
    """
    return RETRY.format(
        question=task.question,
        schema_card=datasets.schema_card(task.dataset, hints=hints),
        code=code,
        failure=failure,
        result_contract=sandbox.RESULT_CONTRACT,
        required_keys=_required_keys_block(task.conditional_keys),
    )
