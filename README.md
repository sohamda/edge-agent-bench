# Edge agent bench (prototype)

A synthetic building-operations bench: a building-operations Deep Agent, a mock
tool layer over a fake site, an evaluation dataset, and scripts to run experiments on an AWS GPU instance
with Ollama and LangSmith. It lets us prepare harness and tool patterns for edge SLM deployments
without needing access to a production agent. All data is synthetic.

The experiment method:
- A frozen contract: fixed dataset, fixed site snapshot (seeded), fixed evaluators.
- A frontier-model baseline.
- k repetitions per example (default 4).
- One change per experiment.

## The use case

"Site Alpha" has buildings A, B and C, 4 floors each and 6 rooms per floor. That gives 168 pieces of
equipment: chillers, air handling units (AHUs), VAV boxes, room temperature sensors, panels and meters.

The relations are:
- A temperature sensor monitors the VAV in its room.
- A VAV is served by an AHU.
- An AHU is served by a chiller.

The alarm log has about 490 records, one per occurrence. It contains these incidents:

| Incident | What the agent must work out |
| --- | --- |
| CH-B1 compressor trip (critical) cascades to both AHUs in B and 11 warm rooms | The root cause is the chiller, not the rooms |
| AHU-A2 filter differential pressure high (major) | The maintenance action |
| VAV-C-3-04 damper stuck (major) | Which alarm is a real major issue |
| TS-C-1-02 communication loss (minor) | Which sensor is offline |
| PNL-A-2 voltage sag and CH-A1 compressor trip, both **cleared** | History is not a current problem |
| 300+ cleared informational events | Noise |

`src/site_ops/evals/dataset.py` holds 12 questions in five categories:
- alarm lookup
- root cause
- topology
- state check
- aggregation and summary

References are computed from the site data. The checks are outcome-based (the answer names the right
equipment and facts), not tool-order based.

## The toolsets: the tool-design experiment

| Toolset | Tools | Shape |
| --- | --- | --- |
| `raw` | `get_alarms(page)`, `get_site_topology()`, `get_equipment_details(id)` | Line-of-business style: paged log with a verbose record per occurrence, full nested topology |
| `compact` | `search_alarms(...)`, `find_equipment(...)`, `get_equipment_context(id)`, `alarm_summary(...)` | Agent-friendly: alarms grouped per equipment and code, filters, and a graph-style lookup of the upstream chain and its alarms |
| `analytics` | compact + `analyze_alarms(building)` | Compact plus a stand-in for the alarm-analytics service (topology-aware clustering, probable root cause with onset evidence) a production BMS runs on top of the raw log |
| `mirror` | `BMS_GetEquipment`, `BMS_GetRooms`, `BMS_GetPoints`, `BMS_GetOutdoorSpaces`, `GetAlarms`, `GetEvents`, `GetInsights` | Vendor-API style, shaped like the building-data platform a production facility agent calls: entity lookups by name, grouped alarms with an opaque `unique_alarm_id`, per-alarm event history, and a derived insights service with an explicit counting rule |

Comparing `raw` and `compact` measures what tool *shape* is worth. Comparing `compact` and
`analytics` measures what a *missing domain service* is worth: with the tool, root-cause
questions become one call; without it, the model must do the correlation itself from the
lookups. Running that pair per model size shows which models can substitute reasoning for
the missing service — useful when the real deployment doesn't expose such a service yet.

Payload sizes from `tests/test_offline.py`, in characters:

| Payload | Size |
| --- | --- |
| Raw full alarm log (5 pages) | 509,213 |
| Raw topology | 66,526 |
| `search_alarms(building="B")` | 3,583 |
| `get_equipment_context("TS-B-3-04")` | 1,198 |

One raw page (about 105k characters) is above Deep Agents' default offload threshold for tool results.
So the raw runs exercise tool-output offloading, the situation this bench is built to study.

Both toolsets are plain Python functions. They run in-process (default) or behind a mock MCP server over
stdio (`--transport mcp`).

## Harness variants (one codebase, profile per model)

`src/site_ops/profiles.py` registers a Deep Agents harness profile under the exact `provider:model` key:

| Variant | Changes |
| --- | --- |
| `default` | Deep Agents' built-in profile for the model |
| `slm` | Short working-rules suffix. Hides `execute`, `write_file`, `edit_file` and `delete`. Disables the general-purpose subagent |

(An earlier `slm-lean` variant claimed to also hide `write_todos`, but deepagents 0.7 ships no such
tool by default, so it was identical to `slm` and has been removed. Treat any slm vs slm-lean result
pair as two runs of the same configuration — a free estimate of run-to-run noise.)

Every Ollama model also gets an explicit `num_ctx` and a model profile (`max_input_tokens=num_ctx`),
because Ollama silently truncates prompts beyond its context window and, without the profile, Deep
Agents' summarization threshold is sized for 200k-token frontier models and never fires. Runs whose
peak prompt reaches 90% of `num_ctx` are flagged as truncated in the stability report. You can apply the same variant to the frontier model. That answers the question of
whether SLM tuning also helps the frontier model, or hurts it.

## Agent architectures (flat vs sub-agents)

`--architecture` picks how the agent is wired, orthogonally to the toolset and the harness variant:

| Architecture | Shape |
| --- | --- |
| `flat` (default) | One agent holding every tool of the toolset |
| `subagents` | An orchestrator with no data tools that delegates via the `task` tool to three specialists — `alarm-triage`, `root-cause` and `site-lookup` — each with its own prompt and its own subset of the toolset |

The sub-agent design mirrors a common production pattern (task-specific sub-agents over one tool
pool) and lets you measure what delegation costs an SLM: every hop is a chance to lose the thread,
and the handback compresses what the specialist saw. Token totals include the sub-agents' model
calls (collected by a usage callback across threads), so flat vs subagents token numbers are
comparable; `peak_input_tokens` and the truncation flag remain main-thread only. The `raw` toolset
has no tools the specialists use, so `subagents` requires `compact`, `analytics` or `mirror`.

With `--toolset mirror` the specialists change to the three roles such a production agent
actually runs — `building-topology`, `fault-investigation` and `maintenance-advisory` — each
with its own prompt and its slice of the vendor-style tools.

## The mirror suite: aspect rubrics and expected trajectories

`site_ops/evals/dataset_mirror.py` is a second dataset (`edge-site-ops-mirror-v1`,
`create_dataset --suite mirror`) whose examples carry what production agent evals carry,
beyond keyword tripwires:

- **Aspects with partial credit**: each example names 1–3 scoring aspects, each with
  `full` / `partial` / `incorrect` rubric text. The aspect judge (`JUDGE_MODEL`) grades every
  aspect and scores the mean (full 1, partial 0.5, incorrect 0), so one weak aspect does not
  zero an otherwise correct answer.
- **Expected trajectories**: forbidden tools (`write_file`, `edit_file`), required tool calls
  (optionally with required arguments, such as the opaque `unique_alarm_id` that must be carried
  from `GetAlarms` into `GetEvents`), and the expected specialist sequence. Five deterministic
  evaluators check them: forbidden-tools-absent, required-tools-called, call-order,
  arguments-match and subagent-order. A run records every tool call with its arguments across
  sub-agent threads (a callback, since sub-agent calls never reach the main thread).
- **A response contract**: the answer must exist, stay bounded, and name only equipment that
  exists on the site — invented IDs are the SLM failure mode a keyword check cannot see.
- **Adversarial archetypes**: a windowed-count question whose prompt quotes the misleading
  all-time total, a count-discrepancy question where two correct numbers count different
  things, an out-of-scope booking question, a typo-ridden dispatch request, duplicate room
  names, and a question whose only correct behavior is restraint plus a clarifying question
  (its expected trajectory is empty).

Trajectory evaluators return no score (not 0) on examples or runs that lack what they need, so
the same evaluator list runs on every dataset.

## Run it

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), a LangSmith API key (cloud or
self-hosted), and a frontier key (or the LLM Gateway, below) or an Ollama server.

```bash
cp .env.example .env              # set MODEL, FRONTIER_MODEL, LANGSMITH_API_KEY, provider keys
uv sync --extra frontier
uv run python tests/test_offline.py                      # no model needed
uv run python -m site_ops.smoke --frontier               # one question, prints answer + tool calls
uv run python -m site_ops.evals.create_dataset           # once per LangSmith workspace
```

### The SLM: a local Ollama server

For a first pass, a small quantized model on your own machine is enough; the AWS instance below is for
real bench numbers. Install [Ollama](https://ollama.com), pull a model, and put its exact tag
(as `ollama list` shows it) in `.env`:

```bash
brew install ollama                # or the installer from ollama.com
ollama pull qwen3:8b
```

```
MODEL=ollama:qwen3:8b
```

Runs without `--frontier` use `MODEL`; `--model ollama:<other-tag>` overrides it per run. Keep
`OLLAMA_NUM_CTX` at 32768 or above: one raw alarm page is ~105k characters, and Ollama silently
truncates beyond `num_ctx`.

### The frontier model: direct key or LLM Gateway

Either set `ANTHROPIC_API_KEY` in `.env` (direct), or route through LangSmith's
[LLM Gateway](https://docs.langchain.com/langsmith/llm-gateway) so the provider key stays a
workspace secret in LangSmith:

```
LANGSMITH_GATEWAY=true
FRONTIER_MODEL=anthropic:claude-sonnet-5-5
```

LangChain and Deep Agents pick `LANGSMITH_GATEWAY` up natively — no code or base-URL changes.
On self-hosted LangSmith, an admin must enable the gateway in the Helm chart first.

### On an AWS GPU instance

```bash
aws configure                            # once: access key and default region
bash infra/aws/create_vm.sh              # defaults: us-west-2, g6e.xlarge (1x L40S 48 GB)
rsync -az --exclude .venv --exclude results -e "ssh -i ~/.ssh/edge-bench-aws.pem" ./ ubuntu@<ip>:~/edge-agent-bench/
ssh -i ~/.ssh/edge-bench-aws.pem ubuntu@<ip>
cd ~/edge-agent-bench && bash infra/vm/setup.sh   # rerun after filling in .env
```

What `create_vm.sh` sets up:
- An SSH key pair, saved to `~/.ssh/edge-bench-aws.pem` (created if missing).
- A security group with SSH open only from your IP.
- The AWS Deep Learning Base AMI (Ubuntu 22.04): NVIDIA driver and Docker preinstalled.
- Cloud-init installs Ollama (systemd service, model kept loaded, 8 parallel requests) and uv.
- Daily auto-stop at 19:00 UTC.

You need vCPU quota for the instance family in the region: Service Quotas > EC2 >
"Running On-Demand G and VT instances", at least the instance type's vCPU count (new accounts
start at 0; small requests usually approve within hours). Override `INSTANCE_TYPE` or `REGION`
if needed. `aws ec2 stop-instances` stops billing for compute (the disk stays, pennies a day);
`bash infra/aws/delete_vm.sh` removes everything.

Day-to-day operations — starting a stopped instance (including the capacity-retry loop in
`infra/aws/retry_start.sh`), syncing code, Ollama settings for 30B-class models, launching
runs and the gotchas we hit — are in [infra/aws/RUNBOOK.md](infra/aws/RUNBOOK.md).

### On Modal (serverless GPU, no VM to manage)

With a [Modal](https://modal.com) account, the Ollama server runs as a scale-to-zero GPU app:
weights persist in a volume, pulls run on CPU containers, and the GPU (default A100-80GB)
exists only while requests run. See the header of
[infra/modal/ollama_app.py](infra/modal/ollama_app.py) for the knobs (GPU type, warm
containers for clean TTFT numbers, proxy auth).

```bash
modal setup                                          # once: sign in
modal deploy infra/modal/ollama_app.py               # prints the endpoint URL
modal run infra/modal/ollama_app.py --models "qwen3:8b,qwen3:32b-q8_0"
OLLAMA_BASE_URL=https://<workspace>--edge-bench-ollama-serve.modal.run \
  uv run python -m site_ops.smoke
```

If the workspace enforces authenticated URLs, create a proxy-auth token in the Modal
dashboard and put `MODAL_KEY` / `MODAL_SECRET` in `.env`; the Ollama provider profile sends
them as headers automatically.

## Experiment plan: one change at a time

```bash
E="uv run python -m site_ops.evals.run_experiment --reps 4"
$E --frontier --toolset raw     --variant default   # 1. frontier baseline on raw tools
$E            --toolset raw     --variant default   # 2. SLM, same setup
$E            --toolset compact --variant default   # 3. tool redesign only
$E            --toolset compact --variant slm       # 4. + SLM harness profile
$E --frontier --toolset compact --variant slm       # 5. does the SLM profile hurt the frontier model?
$E            --toolset analytics --variant slm     # 6. is a missing domain service (alarm analytics) the root-cause bottleneck?
$E            --toolset compact --variant slm --architecture subagents   # 7. what does the sub-agent design cost an SLM?
uv run python -m site_ops.evals.create_dataset --suite mirror   # once
$E --dataset edge-site-ops-mirror-v1 --toolset mirror --variant slm --architecture subagents  # 8. the mirror suite: rubrics + trajectories
```

For the model-size question (same harness, bigger models), `scripts/run_scaling_sweep.sh`
pulls and runs a list of Ollama models back to back on the compact·slm configuration.

Each run:
- Creates a LangSmith experiment with model, toolset, variant, repetitions, `num_ctx` and GPU name as
  metadata. Use the dataset's compare view to diff runs side by side.
- Prints a stability report and saves it to `results/`. The report shows `pass@1` (mean over all runs)
  and `pass^k` (share of questions that pass in every repetition), since averages hide failures.
  It also reports latency and time-to-first-token (median, p95) and tokens per run (median, p95,
  and the worst rep-to-rep spread: a spread of 2.0 means the same question cost twice the tokens
  in one repetition as in another — the instability signature to chase in traces).
  It also shows the error rate, median tool calls, and median and p95 latency.

Useful flags:
- `--limit 3` for a quick check.
- `--transport mcp` to go through the mock MCP server.
- `--model ollama:<other-tag>` to compare models.
- `JUDGE_MODEL` in `.env` adds an LLM-judge score next to the deterministic one.

Long runs, two warnings:
- **Keep the machine awake.** Runs are sequential and print nothing until the end; if the machine
  sleeps, in-flight LLM calls die. `RUN_TIMEOUT_S` (default 600) scores such a run as an error
  instead of hanging the experiment, but the cleaner fix is `caffeinate -i <command>` on macOS.
  Watch live progress in LangSmith, not the terminal.
- **Raw toolset + frontier model is expensive.** The raw payloads are the point of the exercise,
  but a single hard question can run to millions of tokens as the agent grinds through the
  offloaded alarm log. Budget accordingly, or start with `--limit 3`.

### Hardware sizing

```bash
uv run python -m site_ops.evals.load_test --levels 1,2,4,8 --per-level 8
```

Reports p50 and p95 latency and runs per minute by concurrency level, to size model, context and
concurrency for the target hardware. Rerun after changing the model, its quantization or `OLLAMA_NUM_CTX`.

## Deploy as an Agent Server (optional)

```bash
uv run --extra deploy langgraph build -t site-ops-agent
docker compose -f deploy/docker-compose.yml --env-file .env up -d
ssh -i ~/.ssh/edge-bench-aws.pem -L 8123:localhost:8123 ubuntu@<ip>   # then http://localhost:8123/docs
```

This needs `LANGGRAPH_CLOUD_LICENSE_KEY` in `.env`. The graph is configured from `.env` (`MODEL`,
`TOOLSET`, `HARNESS_VARIANT`).

How it recovers from failures:
- Docker restarts containers that exit (`restart: unless-stopped`) and starts them again after a reboot.
- Agent Server's run queue retries runs cut off by a crash. Checkpoints live in Postgres.
- Ollama runs under systemd.
- Docker does not restart a container that is only *unhealthy*. Use Kubernetes (k3s on a single box)
  if you need that.
- The docs position Docker Compose for development and testing, and Kubernetes for production.

## Moving to a real setup

- **Edge box (e.g. DGX Spark):** nothing to change beyond `MODEL` and `OLLAMA_BASE_URL`. Ollama runs on the box.
- **Self-hosted LangSmith:** set `LANGSMITH_ENDPOINT`.
- **Real tools:** point `--transport mcp` at the real MCP server by changing `_mcp_tools` in
  `run_experiment.py`. Keep the dataset and evaluators frozen while you do.

## Limitations

- Built without model access: the offline checks pass (`tests/test_offline.py`), but the agent and
  experiment scripts have not run end to end yet. Expect small fixes on the first run.
- The site is synthetic and much smaller than a real building.
- The deterministic checks are strict about phrasing. They expand room ranges ("B-3-01 to B-3-06"),
  reject mentions negated within the preceding three words ("not the chiller CH-B1"), and penalize
  `must_not_mention` traps, but they still miss paraphrases a human would accept. Use `JUDGE_MODEL`
  for those, and treat the deterministic score as a strict lower bound.
- Harness profiles are process-global, so run one variant per process (the scripts do).
- `langchain.mcp` is in beta.
- Model tags are left to you. Use the tags you actually pull, and record the quantization in the run
  prefix if you compare several.
