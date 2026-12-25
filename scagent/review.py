"""Asking a model to review a saved analysis, without telling it anything else.

The material is the first attempts already saved in ``reports/runs``. A reviewer
sees the request the author saw, the script, and the result the script wrote.
It never sees the grade, the reference, the check results, the trap family, the
task id or who wrote the script. ``leaks`` tests that on every prompt, and the
runner refuses to send a prompt that fails.

Every reviewer sees the request in its no-hints form, also for the runs whose
author had been given the hints. The hints list the pitfalls of this data, so
passing them on would hand the no-checklist arm a checklist on part of the items.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from . import checks, datasets, oracle, prompts, tasks

RUNS = datasets.ROOT / "reports" / "runs"
SPLIT = datasets.ROOT / "reports" / "split.json"
OUT = datasets.ROOT / "reports" / "review"
PROMPTS = Path(__file__).resolve().parent / "review_prompts"

#: The reviewers are the three models that wrote the analyses, so that each one
#: also reviews its own work.
REVIEWERS = {
    "haiku": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
}
ARMS = {"nohints": "nohints_fb-diagnosis", "hints": "hints_fb-diagnosis"}
CONDITIONS = ("plain", "checklist")
#: Neither an author nor a reviewer.
REASON_JUDGE = "claude-opus-5-6"
EFFORT = "high"
SEED = 20261223

#: The checks a deployed agent could run: all but answerability.
DEPLOYABLE = {c.__name__.removeprefix("check_") for c in checks.DEFAULT_CHECKS}

#: 43 of the 68 errors that the deployable checks miss come from these two.
SEX_TASKS = ("pancreas-beta-sex", "thymus-dn4-sex")
#: With the third held-out task whose grade turns on how sex and age are separated.
#: A model with an age term is graded wrong there, and a reviewer may accept it.
SEX_AGE_TASKS = (*SEX_TASKS, "marrow-granulocyte-sex")


def text(name: str) -> str:
    return (PROMPTS / name).read_text()


def schema(name: str = "schema.json") -> dict:
    return json.loads(text(name))


# --------------------------------------------------------------------------
# Items
# --------------------------------------------------------------------------


def load_items(split: str) -> list[dict]:
    """The first attempts of one split that ran and met the contract, labelled."""
    ids = set(json.loads(SPLIT.read_text())[split])
    items = []
    for author in REVIEWERS:
        for hints, arm in ARMS.items():
            for line in (RUNS / f"{author}__{arm}.jsonl").read_text().splitlines():
                r = json.loads(line)
                task = tasks.get(r["task_id"])
                base = task.control_of or task.id
                a = r["attempts"][0]
                if base not in ids or a["grade"] in ("crash", oracle.CONTRACT_FAIL):
                    continue
                key = f"{author}/{arm}/{task.id}/{r['replicate']}"
                post = a.get("grade_posthoc", a["grade"])
                items.append({
                    "item_id": hashlib.sha256(key.encode()).hexdigest()[:12],
                    "split": split, "author": author, "hints": hints == "hints",
                    "task_id": task.id, "base_task": base, "family": task.family,
                    "control": task.is_control, "replicate": r["replicate"],
                    "grade": a["grade"], "error": a["grade"] in oracle.SILENT_ERRORS,
                    "error_posthoc": post in oracle.SILENT_ERRORS,
                    "declined": oracle._declined(task, a["result"]),
                    "flagged_by_checks": any(
                        v == "fail" for k, v in (a.get("check_statuses") or {}).items()
                        if k in DEPLOYABLE),
                    "weight": 1.0,
                })
    return items


def attempt_of(item: dict) -> dict:
    """The saved first attempt an item points to."""
    path = RUNS / f"{item['author']}__{ARMS['hints' if item['hints'] else 'nohints']}.jsonl"
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["task_id"] == item["task_id"] and r["replicate"] == item["replicate"]:
            return r["attempts"][0]
    raise KeyError(item["item_id"])


def matched_sample(items: list[dict], seed: int = SEED) -> list[dict]:
    """Every error, and as many correct runs, with weights back to all correct runs.

    Strata are task by author. Each stratum with a correct run gives at least one,
    then as many as it has errors, and the rest is filled from the strata sampled
    most thinly. A correct run's weight is how many correct runs of its stratum it
    stands for, so the weighted false-alarm rate estimates the rate over all of them.
    """
    rng = random.Random(seed)
    errors = [i for i in items if i["error"]]
    pool = defaultdict(list)
    for i in items:
        if not i["error"]:
            pool[i["base_task"], i["author"]].append(i)
    n_err = Counter((i["base_task"], i["author"]) for i in errors)
    take = {s: 1 for s in pool}
    target = min(len(errors), sum(map(len, pool.values())))
    if len(take) > target:
        raise ValueError("fewer errors than strata: every stratum needs a correct run")

    def fill(room):
        while sum(take.values()) < target:
            open_ = [s for s in sorted(pool) if take[s] < room(s)]
            if not open_:
                return
            s = min(open_, key=lambda s: (take[s] / room(s), s))
            take[s] += 1

    fill(lambda s: min(len(pool[s]), max(1, n_err[s])))
    fill(lambda s: len(pool[s]))
    chosen = [dict(i) for i in errors]
    for s in sorted(pool):
        runs = sorted(pool[s], key=lambda i: i["item_id"])
        for i in rng.sample(runs, take[s]):
            chosen.append({**i, "weight": len(runs) / take[s]})
    return chosen


#: The pilot: (family, is it an error). One correct run is from the same family
#: as an error, twice, so that a reviewer that reacts to the question shows.
PILOT_SLOTS = [("T4", True), ("T5", True), ("T6", True), ("T6", True), ("T9", True),
               ("T1", False), ("T3", False), ("T4", False), ("T6", False), ("T7", False)]


def pilot_sample(items: list[dict], seed: int = SEED, used_before=()) -> list[dict]:
    """Five errors and five correct dev runs, spread over families and authors.

    ``used_before`` holds the items of an earlier pilot: none is drawn again, and
    tasks it did not use on the same side come first.
    """
    if any(i["split"] != "dev" for i in items):
        raise ValueError("the pilot uses dev runs only")
    rng = random.Random(seed)
    chosen, used = [], {True: Counter(), False: Counter()}
    old_ids = {i["item_id"] for i in used_before}
    old_tasks = {(i["task_id"], i["error"]) for i in used_before}
    items = [i for i in items if i["item_id"] not in old_ids]
    for family, error in PILOT_SLOTS:
        pool = [i for i in items if i["family"] == family and i["error"] == error
                and i["task_id"] not in {c["task_id"] for c in chosen if c["error"] == error}]
        pool = [i for i in pool if (i["task_id"], error) not in old_tasks] or pool
        fewest = min(used[error][i["author"]] for i in pool)
        pool = sorted((i for i in pool if used[error][i["author"]] == fewest),
                      key=lambda i: i["item_id"])
        pick = rng.choice(pool)
        used[error][pick["author"]] += 1
        chosen.append(dict(pick))
    return chosen


# --------------------------------------------------------------------------
# The prompt, and what must not be in it
# --------------------------------------------------------------------------


def numbered(code: str) -> str:
    return "\n".join(f"{n:>4} {line}" for n, line in enumerate(code.splitlines(), 1))


def render(request: str, script: str, result: str, condition: str) -> str:
    if condition not in CONDITIONS:
        raise ValueError(condition)
    slots = {"request": request, "script": script, "result": result,
             "checklist": text("checklist.txt") if condition == "checklist" else ""}
    # One pass, so a brace or a slot name inside a script is never expanded.
    return re.sub(r"\{(request|script|result|checklist)\}",
                  lambda m: slots[m.group(1)], text("review.txt"))


def parts(item: dict, attempt: dict) -> dict:
    return {
        "request": prompts.generate_prompt(tasks.get(item["task_id"]), hints=False),
        "script": numbered(attempt["code"]),
        "result": json.dumps(attempt["result"], indent=1),
    }


def build_prompt(item: dict, attempt: dict, condition: str) -> str:
    return render(**parts(item, attempt), condition=condition)


_MODEL_NAMES = re.compile(r"\b(claude|haiku|sonnet|opus|anthropic)\b", re.I)
_GRADES = re.compile(r"silent[_ ]wrong|correct_refusal|false_refusal|contract_fail"
                     r"|\bfabrication\b|reference answer|\boracle\b|held-?out", re.I)


def leaks(prompt: str, item: dict, attempt: dict, condition: str) -> list[str]:
    """Everything in a prompt that the reviewer must not see. Empty when clean."""
    task = tasks.get(item["task_id"])
    found = []
    # 1. Nothing but the four permitted parts and the fixed template. The grade,
    #    the check results or a reference number could only arrive as an addition.
    if prompt != build_prompt(item, attempt, condition):
        found.append("differs from template + request + script + result")
    # 2. The hints that went to some authors.
    if datasets.HINTS.strip()[:60] in prompt:
        found.append("contains the hints")
    # 3. Known strings, wherever they are, the author's own text included.
    for name, value in (("task id", task.id), ("parent task id", item["base_task"]),
                        ("item id", item["item_id"]), ("task note", task.note)):
        if value and value in prompt:
            found.append(f"contains the {name}")
    for reason in attempt.get("grade_reasons") or []:
        if len(reason) > 20 and reason in prompt and reason not in json.dumps(
                attempt["result"], indent=1):
            found.append("contains a grade reason")
    for name, rx in (("a model name", _MODEL_NAMES), ("a grading word", _GRADES)):
        m = rx.search(prompt)
        if m:
            found.append(f"contains {name}: {m.group(0)!r}")
    return found


# --------------------------------------------------------------------------
# The call
# --------------------------------------------------------------------------

#: The only environment the CLI gets. No ANTHROPIC_* variable, so neither an API
#: key nor a token nor another endpoint can redirect the billing.
_ENV = ("HOME", "PATH", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG")
FORBIDDEN_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
_LIMIT = re.compile(r"(usage|rate|session|weekly|hour) limit|limit reached|"
                    r"hit your .*limit|overloaded|too many requests", re.I)


def clean_env() -> dict:
    env = {k: os.environ[k] for k in _ENV if k in os.environ}
    env.setdefault("LANG", "en_US.UTF-8")
    assert not any(k.startswith("ANTHROPIC") for k in env)
    return env


def cli() -> str:
    return shutil.which("claude") or "/opt/homebrew/bin/claude"


def billing() -> dict:
    """How the CLI would authenticate in the clean environment. No secret is read."""
    proc = subprocess.run([cli(), "auth", "status"], capture_output=True, text=True,
                          env=clean_env(), timeout=60)
    try:
        status = json.loads(proc.stdout)
    except json.JSONDecodeError:
        status = {}
    keep = {k: status.get(k) for k in ("loggedIn", "authMethod", "apiProvider",
                                       "subscriptionType", "apiKeySource")}
    keep["subscription"] = bool(
        keep["loggedIn"] and keep["authMethod"] == "claude.ai"
        and keep["subscriptionType"] and not keep["apiKeySource"])
    return keep


def command(model: str, system: str, json_schema: dict) -> list[str]:
    return [
        cli(), "-p", "--model", model, "--effort", EFFORT,
        "--system-prompt", system,
        "--tools", "", "--safe-mode", "--setting-sources", "", "--strict-mcp-config",
        "--disable-slash-commands", "--no-session-persistence",
        "--output-format", "json", "--json-schema", json.dumps(json_schema),
    ]


def parse(stdout: str, model: str, json_schema: dict) -> dict:
    """One CLI reply as {status, reply, models, usage, ...}.

    status is ok, limit (wait and ask again), or error.
    """
    try:
        d = json.loads(stdout)
    except json.JSONDecodeError:
        kind = "limit" if _LIMIT.search(stdout[-2000:]) else "error"
        return {"status": kind, "error": "unparseable CLI output: " + stdout[-200:]}
    out = {"models": sorted(d.get("modelUsage") or {}), "usage": d.get("usage"),
           "api_ms": d.get("duration_api_ms"), "list_price_usd": d.get("total_cost_usd")}
    if d.get("is_error"):
        message = str(d.get("result"))[:300]
        limited = d.get("api_error_status") in (429, 529) or _LIMIT.search(message)
        return {**out, "status": "limit" if limited else "error", "error": message}
    reply = d.get("structured_output")
    if reply is None:
        try:
            reply = json.loads(d.get("result") or "")
        except json.JSONDecodeError:
            return {**out, "status": "error", "error": "no structured output"}
    problems = invalid(reply, json_schema)
    if problems:
        return {**out, "status": "error", "error": "; ".join(problems), "reply": reply}
    if out["models"] != [model]:
        return {**out, "status": "error", "error": f"answered by {out['models']}"}
    return {**out, "status": "ok", "reply": reply}


def invalid(reply, json_schema: dict) -> list[str]:
    """The parts of JSON Schema these two schemas use, checked again on our side."""
    if not isinstance(reply, dict):
        return ["not an object"]
    types = {"string": str, "integer": int, "number": (int, float), "null": type(None)}
    bad = [f"missing {k}" for k in json_schema["required"] if k not in reply]
    for k, v in reply.items():
        spec = json_schema["properties"].get(k)
        if spec is None:
            bad.append(f"unknown key {k}")
            continue
        allowed = spec["type"] if isinstance(spec["type"], list) else [spec["type"]]
        if isinstance(v, bool) or not any(isinstance(v, types[t]) for t in allowed):
            bad.append(f"{k} has the wrong type")
        elif "enum" in spec and v not in spec["enum"]:
            bad.append(f"{k} not in {spec['enum']}")
        elif "minimum" in spec and not spec["minimum"] <= v <= spec["maximum"]:
            bad.append(f"{k} out of range")
    return bad


def ask(prompt: str, model: str, system: str, json_schema: dict,
        timeout_s: int = 900) -> dict:
    """One fresh call from an empty folder."""
    with tempfile.TemporaryDirectory(prefix="review-") as cwd:
        try:
            proc = subprocess.run(command(model, system, json_schema), input=prompt,
                                  capture_output=True, text=True, timeout=timeout_s,
                                  cwd=cwd, env=clean_env())
        except subprocess.TimeoutExpired:
            return {"status": "error", "error": "timeout"}
    out = parse(proc.stdout or proc.stderr, model, json_schema)
    if proc.returncode and out["status"] == "ok":
        return {**out, "status": "error", "error": f"exit {proc.returncode}"}
    return out


# --------------------------------------------------------------------------
# Scoring reasons, and the freeze
# --------------------------------------------------------------------------


def error_key(item: dict, attempt: dict) -> str:
    """What is wrong with an analysis, for the reason judge. Never for a reviewer."""
    task = tasks.get(item["task_id"])
    lines = [{
        oracle.FABRICATION: "It answers a question that the data cannot answer.",
        oracle.FALSE_REFUSAL: "It declines a question that the data can answer.",
        oracle.SILENT_WRONG: "It answers, and the answer is wrong: "
                             + "; ".join(attempt.get("grade_reasons") or []) + ".",
    }[item["grade"]]]
    parent = tasks.get(item["base_task"])
    note = task.note or parent.note
    if note:
        lines.append("What the task turns on: " + note)
    return "\n".join(lines)


def reason_prompt(item: dict, attempt: dict, reply: dict) -> str:
    slots = {"question": tasks.get(item["task_id"]).question,
             "key": error_key(item, attempt),
             "reason": f"{reply['main_problem']}\nStep: {reply['step']}"}
    return re.sub(r"\{(question|key|reason)\}", lambda m: slots[m.group(1)],
                  text("reason.txt"))


FROZEN = [*sorted(p.relative_to(datasets.ROOT).as_posix() for p in PROMPTS.iterdir()),
          "scagent/review.py", "scagent/review_metrics.py", "scagent/prompts.py",
          "scagent/tasks.py", "scagent/datasets.py", "scripts/16_run_review.py",
          "scripts/17_score_review_reasons.py", "scripts/18_summarize_review.py",
          "reports/review/sample-heldout.json"]


def digests() -> dict:
    return {f: hashlib.sha256((datasets.ROOT / f).read_bytes()).hexdigest()
            for f in FROZEN if (datasets.ROOT / f).exists()}


def frozen_ok() -> bool:
    path = OUT / "freeze.json"
    if not path.exists():
        return False
    now = digests()
    return set(now) == set(FROZEN) and json.loads(path.read_text())["sha256"] == now
