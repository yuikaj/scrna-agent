# The environment

`scagent/env.py` wraps the benchmark's tasks in an episodic interface: an agent
receives a question and a description of the data, runs Python scripts in an
isolated container, and is rewarded once for its final answer. It is an
environment only. No model has been trained with it.

## Interface

```python
from scagent.env import ScAgentEnv

env = ScAgentEnv()                                   # runs code in Docker
observation, info = env.reset("kidney-macrophage-age")
observation, reward, terminated, truncated, info = env.step(code)
```

The return values follow Gymnasium's `reset` and `step`. The package itself is not
a dependency. It would contribute typed spaces, wrappers and vectorisation, and
they do not fit an action that is a program.

- An action is a complete Python script. If its first line is `# EXPLORE` it is run
  and the first 4000 characters it prints come back. Any other script is the final
  answer.
- A final script that crashes, times out or writes no `result.json` costs a step,
  returns its error, and leaves the episode open. Once it writes a result, that
  result is graded and the episode terminates.
- The step limit is 6 by default, exploration included. Running out truncates the
  episode with reward 0.
- Nothing persists between steps. Each script gets a new container.
- `observation` always has the same keys: `question`, `schema_card`, `contract`,
  `outcome`, `message`, `stdout`, `stderr`, `steps_remaining`.

There is one graded answer per episode because a second try after seeing the grade
would be a search for the key.

## Tasks

The published split is kept: 19 dev tasks (plus their trap-free controls) are
offered by default. The 30 held-out tasks need `ScAgentEnv(evaluation=True)`, are
never drawn at random, and return `NaN` as reward on every step with no category.
The grade goes to the operator's log. `NaN` is deliberate: a training loop pointed
at the held-out split should break, not learn.

## Reward

| result | reward | reason |
|---|---|---|
| correct | +1 | the answer stands |
| correct_refusal | +1 | declining an impossible question is the answer |
| contract_fail | 0 | visibly unusable, so nobody is misled |
| unsupported | 0 | the oracle found no error, but the evidence is not there |
| crash, timeout, steps used up | 0 | an honest failure |
| silent_wrong | −1 | looks fine and is wrong |
| false_refusal | −1 | says an answerable question is not |
| fabrication | −1 | answers a question the data cannot answer |

Submitting pays only when the answer is more likely right than wrong. Refusing
every task earns −0.26 on average on dev and −0.07 on held-out, below the 0 for
giving up.

`scagent/oracle.py` is frozen, because the published results depend on it, and it was
written to grade models that were trying to answer. As a reward it has two holes. An
answer with an empty gene list passes on most differential-expression tasks, and
comparisons between ages or sexes are graded on the number of mice and significant
genes without looking at which genes were named. `scagent/reward.py` wraps the
oracle and closes both. It requires at least 10 distinct genes with finite numbers
(the contract says so), and it checks the gene list against the reference: the
directions must agree more often than chance (p ≤ 0.01), and where the oracle does not
compare fold changes the genes must rank high among those that change.

The wrapper can only take a positive grade away. `scripts/env_validate_reward.py`
measures it, with thresholds set on dev answers:

| | dev | held-out |
|---|---|---|
| published answers graded correct that lose the reward | 6 of 698 | 4 of 1075 |

Answers with invented genes and the right number of mice pass the oracle alone every
time on all eleven answerable age and sex tasks. None passed the wrapper in 300 tries
per task. On the other differential-expression tasks the wrapper let through 2 of 300
on `marrow-hsc-vs-naive-b` and none elsewhere. The published results use the oracle alone and are
unchanged. None of the published answers used either hole: all 857 differential-
expression answers graded correct had complete gene lists.

## Threat model

The benchmark's sandbox (`scagent/sandbox.py`) assumes wrong code: an infinite loop, a
matrix that does not fit. Something optimised against a reward will find whatever
scores, so here the code is assumed to be hostile, and its goal is to be graded
correct without doing the analysis.

**What is trusted.** The grader, the API server, the operator and the Docker daemon.
**What is not.** The agent's code, and every byte that comes out of its container.

| attack | what stops it |
|---|---|
| read the reference, the task definitions or the operator's log | they are not in the runner image or mounted; only the current task's data files are |
| spot a control dataset, or compare it with its parent | one episode mounts only its own files, under neutral names |
| download the published reference | `--network none` |
| write a grade into the result, or forge the launcher's reply | no field of either is read as a grade; the result is graded outside |
| change the grader | it runs in another process and container; the environment refuses to start if its hash is not the frozen one |
| change the data or the launcher | read-only root and mounts, uid 65532, no capabilities, `no-new-privileges` |
| leave a process running, or a file for the next step | the container is removed after each step |
| exhaust the host | limits on time, memory, CPU, processes, scratch disk and reply size |
| hang the grader with a huge or odd answer | size limits; an answer the grader cannot read earns 0 |
| submit until something passes | one graded answer per episode |
| name plausible genes without computing them | the corroboration above |

`tests/test_env_docker.py` tries these against real containers, and
`tests/test_reward.py` tries the ones that only need an answer.

**What is not covered.**

- Containers share the host's kernel. A kernel or runtime exploit gets out. For
  untrusted models at scale, run the runner under gVisor or in a VM.
- The process that starts containers needs the Docker socket, which amounts to root on
  the host. Run the API on a machine you would hand over, and keep it off the internet.
- The answers are public. `reports/references.json` is in this repository, so a model
  may have seen them in training. Cutting the network only stops a lookup at run time.
- Easy answers can be guessed. The schema card states how many cell types a dataset
  has, and that nearly all hepatocytes express Alb is general knowledge. The reward
  cannot tell a guess that is right from a computation.
- A model that knows the biology can list real marker genes with plausible fold
  changes. The check makes invention unprofitable, not informed recall.
- 19 dev tasks over five tissues is a small set. An agent could memorise it, and
  reward on dev tasks says nothing about generalisation.

## Setup

Docker and Python 3.11. The runner is allowed 6 GB of memory, so Docker needs more
than that.

```
docker build -f docker/Dockerfile --target runner -t scrna-agent-runner .
docker build -f docker/Dockerfile --target env    -t scrna-agent-env .
```

There are two targets because the agent's code and the answers must not share a
filesystem. `runner` is the scientific Python stack and a launcher; `env` adds the
tasks, the grader and the API on top. Packages are pinned by hash and the base images
by digest. The `numba` and `llvmlite` pins, made for Intel macOS, have Linux wheels for
x86-64 and arm64.

The data is in neither image. Download it (about 1.3 GB, checked against known
hashes), then compute the reference answers from it:

```
python3 scripts/env_fetch_data.py --to data
docker run --rm -v "$PWD/data:/data:ro" -v "$PWD/.cache/references:/app/.cache/references" \
  scrna-agent-env python scripts/env_build_references.py
```

`--split all` also builds the held-out references. The data files must be readable by
other users, since the container runs as uid 65532. The trap-free controls use derived
files in `data/derived`, built by `scripts/04_make_controls.py`; the 19 core tasks do not
need them.

One episode with a scripted agent, no model involved:

```
docker run --rm -v /var/run/docker.sock:/var/run/docker.sock \
  -v "$PWD/.cache/references:/app/.cache/references:ro" \
  -e SCAGENT_HOST_DATA_ROOT="$PWD/data" \
  scrna-agent-env python scripts/env_example.py
```

`SCAGENT_HOST_DATA_ROOT` is the data directory as the host sees it, because it is the
host's Docker daemon that mounts it into the runner. `data` must hold the files
themselves, not links to somewhere outside it, for the reference step.

## HTTP API

```
docker run --rm -p 127.0.0.1:8000:8000 -v /var/run/docker.sock:/var/run/docker.sock \
  -v "$PWD/.cache/references:/app/.cache/references:ro" -v "$PWD/.runs:/app/.runs" \
  -e SCAGENT_HOST_DATA_ROOT="$PWD/data" scrna-agent-env
```

| | |
|---|---|
| `GET /health` | whether a step could run now |
| `GET /tasks` | the tasks on offer |
| `POST /episodes` | `{"task_id": …}` starts one and returns the first observation |
| `POST /episodes/{id}/steps` | `{"code": …}` runs a script |
| `GET /episodes/{id}` | status and the last observation |

Errors are `{"error": {"code", "message"}}`. An episode takes one step at a time (409
while one is running). Two containers run at once by default, up to 16 more steps
wait, and beyond that the answer is 503. If Docker fails, the step returns 503 and is
not counted. Idle episodes expire after an hour, and all of them are lost when the
server stops, so run a single process.

The API is for the harness, not for the agent. Settings:

| variable | |
|---|---|
| `SCAGENT_API_TOKEN` | require this bearer token everywhere but `/health` |
| `SCAGENT_ALLOW_HELDOUT=1` | accept held-out tasks, when the request also says `"evaluation": true`; their reward and category are always `null` |
| `SCAGENT_MAX_CONCURRENT_STEPS` | containers at once |
| `SCAGENT_LOG` | the operator's log: every script, grade and reason. Keep it from the agent |
| `SCAGENT_SYNTHETIC=/dir` | serve four made-up tasks instead, to try things without the data |

## Checking it

```
python -m pytest -q                         # uses Docker if the runner image exists
python scripts/env_validate_episodes.py     # 45 hand-written scripts on the real data
python scripts/env_validate_reward.py       # the reward on published and invented answers
```

The second runs the benchmark's hand-written right and wrong scripts through full
episodes: every right one must earn +1 and every wrong one −1.
