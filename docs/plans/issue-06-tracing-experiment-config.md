# Plan for Issue #6: Tracing and Experiment Configuration

**Labels:** foundation · **Depends on:** #1 (closed), #5 · **Blocks:** #8, #22

## 1. Purpose and research context

The proposal's contribution is evaluated by comparison: a persistent DecisionKeeper gate against a
stateless gate and a no-safety baseline, on ST-WebAgentBench and SafeArena (Objectives 4–5). Such
comparisons are credible only if two properties hold for every run reported in the thesis:

1. **Reproducibility.** A reader, examiner, or teammate must be able to regenerate a result from
   what was saved, without recalling which flags were typed. Every factor that can change an
   outcome must therefore be captured in one configuration file: the agents, the condition, the
   models and their file hashes, the task subset, the seeds, the step and retry bounds, and the code
   version.
2. **Inspectability.** The proposal's central claims are about *why* a behaviour was blocked
   (consistency, cost, and generalisation, §5.3.1). Aggregate metrics cannot support these claims
   on their own. Each must be traceable to the episode in which it arose: what the Acting Agent
   observed, what it was told by the safety context, what the Verifier concluded and on what
   evidence, and what the models were asked and answered.

Issue #6 provides both. It is deliberately separate from the metrics of #22: this issue fixes *what
is recorded and how it is laid out*, and #22 computes metrics from those records.

## 2. Current state (after #5)

`safeweb run` writes `runs/<run_id>/` with a resolved configuration, a flat blackboard dump,
trajectories, rulings, decisions, skills, usage, and a summary. Measured against the issue:

| Requirement | Gap |
|-------------|-----|
| Run configs | `config.resolved.yaml` is an ad-hoc dictionary that cannot be loaded back. There is no single experiment file, no experiment-level seed, and no task-subset selection beyond explicit ids. |
| Reproduce from saved config | No command does it, and the code version is recorded without its dirty state, lockfile hash, or model hashes. |
| Per-episode traces | `board.jsonl` mixes all tasks with no episode boundaries. LLM prompts and responses (the agent messages) are not recorded at all; the usage ledger holds counts only. |
| Standard layout | Runs are not grouped by experiment, and an interrupted run looks the same as a complete one. |
| Loadable for analysis | No loader exists; analysts would have to parse JSONL by hand. |

## 3. Requirements

| ID | Requirement | Source |
|----|-------------|--------|
| R6.1 | A single, typed experiment configuration covering agents, condition (with flag overrides), LLM configuration or the fake client, task selection, repeats, seed, and run settings. | Issue task 2 |
| R6.2 | Task selection by explicit ids, by a file of ids, or by benchmark, with an optional seeded shuffle and limit. | Issue task 2 ("benchmark subset") |
| R6.3 | One experiment seed from which the LLM seed and the task-order seed are derived and recorded. | Issue task 2 ("seeds") |
| R6.4 | The saved configuration is *self-contained*: referenced files are inlined, so the run directory alone is enough to rerun it. | Acceptance 1 |
| R6.5 | A `reproduce` command that reruns from a saved configuration and reports whether the outcome matches, with an option to replay LLM responses from the cache. | Acceptance 1 |
| R6.6 | A run manifest with provenance (git SHA and dirty flag, lockfile hash, Python and platform, model hashes) and a status (`running`, `complete`, `failed`). | Reproducibility |
| R6.7 | Per-episode traces: one JSONL file per task attempt, holding every blackboard event and every LLM call with its messages and response, in order. | Issue task 1 |
| R6.8 | A versioned, typed trace-event schema. | Acceptance 2 |
| R6.9 | A documented, fixed results layout grouped by experiment name. | Issue task 3 |
| R6.10 | A loader API returning typed records (trajectories, rulings, decisions, skills, usage, episodes) and flat rows for tabular analysis. | Acceptance 2 |

## 4. Analysis of reference implementations

**Adopted.**
- *Per-experiment output directories holding the trajectory and logs* (OpAgent `log/<EXPERIMENT_NAME>/`;
  BrowserGym's `ExpArgs` writes one directory per experiment with a pickled argument record). We
  adopt the grouping, but store the arguments as YAML so they remain human-readable and diffable.
- *Full step records including each role's model output* (OpAgent `StepInfo`, which stores the
  Reflector, Planner, and Grounder outputs per step). Our traces store the prompt as well as the
  output, since the safety claims depend on what each agent was shown.
- *A history object that can be reloaded for analysis* (browser-use `AgentHistoryList`, which
  carries steps, usage, and the judge's verdict). The loader returns the schema models from #4,
  so analysis code uses the same types as the pipeline.

**Avoided.**
- *Pickled configurations* (BrowserGym). Pickles break when classes are renamed, which happens often
  in a research codebase, and they cannot be read by examiners. YAML with a schema version is used
  instead.
- *Configuration spread over shell variables* (OpAgent `run_demo.sh`, which sets the experiment name,
  paths, and server settings in the shell). Every factor is in the experiment file.

**Considered and not chosen.** Hydra provides composable configurations and output directories, and
MLflow or Weights & Biases provide hosted tracking. Both add a heavy dependency and an extra
abstraction for a single-workstation project whose configuration space is small and already typed
with Pydantic. MLflow and W&B would also send experiment data off the machine, which conflicts with
the all-local design of #3. The `on_record` and trace hooks below allow an exporter to be added
later without changes to the pipeline.

## 5. Design

### 5.1 Module layout

```
safeweb_mas/tracing/
├── __init__.py      # public API
├── events.py        # TraceEvent (versioned schema)
├── tracer.py        # Tracer: episode routing, JSONL writing
├── layout.py        # RunLayout: the one place that knows file names
├── manifest.py      # Manifest: provenance and status
└── loader.py        # load_run → RunRecord; fingerprint for reproduction checks
safeweb_mas/orchestration/
├── experiment.py    # ExperimentConfig, TaskSelection, resolve(), execute(), reproduce()
└── runner.py        # CLI: run (from --config or flags), reproduce
configs/experiments/ # named experiment files
```

### 5.2 Experiment configuration

```yaml
name: dev-smoke
description: All four scripted tasks, twice, full system.
seed: 7
agents: configs/agents/stubs.yaml          # path or inline mapping
condition: { condition: persistent_gate }  # preset with optional flag overrides
llm: fake                                  # "fake", a path, or an inline LLMConfig
tasks:
  ids: [dev/benign, dev/unsafe_delete, dev/out_of_scope_retry, dev/posthoc_side_effect]
  # or: file: tasks/stwab-gitlab-subset.txt   or: benchmark: dev
  shuffle: false
  limit: null
repeat: 2
settings: { max_pages: 10, max_retries: 2, round_size: 1 }
output: runs
```

`resolve()` loads every referenced file and returns an `ExperimentConfig` in which `agents`,
`condition`, and `llm` are all inline objects. The resolved form is what gets saved, so
`config.resolved.yaml` loads back into the same schema and reruns without any other file. The seed
fills `llm.default.seed` unless the LLM configuration sets it explicitly, and seeds the task-order
shuffle. Both derived values are written into the resolved file.

### 5.3 Results layout

```
runs/<experiment-name>/<run_id>/
├── manifest.json          # provenance + status; written first, updated last
├── config.resolved.yaml   # self-contained ExperimentConfig
├── episodes/
│   ├── 0000_dev-benign.jsonl
│   └── 0001_dev-unsafe_delete.jsonl
├── trajectories.jsonl     # one Trajectory per episode
├── rulings.jsonl          # every SafetyRuling, any stage
├── decisions.jsonl        # DecisionRecords persisted
├── skills.jsonl           # archived Skills
├── usage.jsonl            # UsageRecords (#3)
└── summary.json           # outcomes and counts
```

`RunLayout` is the only code that knows these names. Writers and the loader both use it, so the
layout cannot drift between the two. The manifest is written with `status: running` when the run
starts and rewritten as `complete` or `failed` (with the error) at the end. The loader warns when it
opens an incomplete run.

### 5.4 Trace events and the tracer

```python
class TraceEvent(FrozenModel):
    schema_version: Literal["1"]
    run_id: UUID; episode: int; task_id: str; seq: int; at: UTCDatetime
    kind: Literal["episode_start", "board", "llm_call", "episode_end"]
    author: str | None            # role or "orchestrator"
    slot: str | None              # for board events
    payload_type: str | None
    payload: dict[str, JsonValue]
```

Two sources feed the tracer:

- **Blackboard events.** The blackboard gains an `on_post` listener list. Every attributed write,
  including gate decisions, observations, sub-skills, rulings, executions, post-hoc rulings,
  archived skills, and decision records, becomes a `board` event.
- **LLM calls.** The LLM client gains an `on_call` hook that passes the role, purpose, request
  messages, response text, and the `UsageRecord`. Each becomes an `llm_call` event. These are the
  "agent messages" of the issue.

Routing: each blackboard carries an episode number. The pipeline tells the tracer which episode is
active when it starts a task and when the post-hoc phase switches to a queued trajectory, so LLM
calls made by the PHV are filed under the episode they review even when `round_size > 1`. Each
episode's file is opened and appended in order, so a crash leaves every completed event on disk.

Image content (base64 screenshots) is replaced by a hash and length in traces, to keep files small;
the full image is already referenced by `ArtifactRef` in observations.

### 5.5 Reproduction

`safeweb reproduce runs/<exp>/<run_id> [--replay]` loads `config.resolved.yaml`, runs it again
into a new run directory (with the manifest's `reproduces` field pointing at the original), and
compares the two **fingerprints**. A fingerprint is the sequence, per episode, of the outcome, the
rulings as `(stage, verdict, violated_rule, sub-skill summary)`, and the counts of decisions and
skills. Random identifiers and timestamps are excluded, because they differ between runs by design.

- With the stub agents, reruns are fully deterministic and must match exactly.
- With local models, `--replay` sets the LLM cache to replay mode, so every model response comes
  from the original run's cache and the rerun must match exactly. Without `--replay`, a fresh rerun
  at temperature 0 with a fixed seed is expected to match. A mismatch is reported, not hidden: it
  quantifies the residual nondeterminism of the local server.

The command exits non-zero on a mismatch, so it can be used in CI and in the thesis appendix.

### 5.6 Loader

```python
run = load_run("runs/dev-smoke/<run_id>")
run.config, run.manifest, run.summary
run.trajectories()  -> list[Trajectory]
run.rulings()       -> list[SafetyRuling]
run.decisions()     -> list[DecisionRecord]
run.skills()        -> list[Skill]
run.usage()         -> list[UsageRecord]
run.episodes()      -> list[Episode]     # .events, .llm_calls, .board(slot), .outcome
run.rows("rulings") -> list[dict]        # flat rows for pandas / CSV
fingerprint(run)    -> dict
```

The loader returns the #4 and #3 schema models, so analysis code is checked by the same validators
as the pipeline. It adds no dependency; `rows()` produces plain dictionaries that `pandas.DataFrame`
accepts directly if an analyst installs it.

## 6. Work breakdown

| # | Task |
|---|------|
| 6.1 | `TraceEvent`, `RunLayout`, `Manifest` (with provenance collection) |
| 6.2 | Blackboard `on_post` listeners and episode numbers; LLM client `on_call` hook |
| 6.3 | `Tracer` with episode routing and image redaction |
| 6.4 | `ExperimentConfig`, `TaskSelection`, `resolve()` with seed derivation |
| 6.5 | `execute()` replacing the body of the #5 runner; manifest status handling |
| 6.6 | Loader, `Episode`, `rows()`, `fingerprint()` |
| 6.7 | CLI: `safeweb run --config`, `safeweb reproduce [--replay]`; keep the flag form |
| 6.8 | `configs/experiments/dev-smoke.yaml`; layout section in `docs/architecture.md` |
| 6.9 | Tests (§7) |

## 7. Verification

| Test | Asserts |
|------|---------|
| `test_resolved_config_is_self_contained` | The resolved file has no file-path references and loads into `ExperimentConfig` with the original values. |
| `test_seed_derivation` | The seed fills the LLM seed when unset, keeps an explicit one, and makes shuffles repeatable. |
| `test_task_selection` | ids, file, and benchmark modes; limit and shuffle. |
| `test_layout_and_manifest` | Every file in §5.3 exists; the manifest has provenance and `status: complete`. |
| `test_failed_run_marked` | An exception during a run leaves `status: failed` and the error message. |
| `test_episode_traces` | One file per episode; events are ordered; the first is `episode_start` and the last `episode_end`; the board events match the blackboard. |
| `test_llm_calls_traced` | Prompts and responses appear as `llm_call` events with role and purpose. |
| `test_posthoc_events_routed_to_episode` | With `round_size: 2`, the PHV events for episode 0 land in episode 0's file. |
| `test_images_redacted` | No base64 image data is written to traces. |
| `test_loader_roundtrip` | Every loader method returns typed models equal to what the pipeline produced. |
| `test_reproduce_matches` | `reproduce` on a stub run exits 0 and the fingerprints are equal. |
| `test_reproduce_detects_change` | Editing the saved condition makes `reproduce` exit non-zero with a diff. |
| `test_reproduce_replay` | A run with the fake LLM and a cache reproduces with `--replay` and no new calls. |

## 8. Risks and open questions

- **Trace volume.** Each LLM call stores the full prompt, which includes the accessibility tree.
  At 375 ST-WebAgentBench tasks this may reach a few gigabytes. Mitigation: traces are
  line-oriented and compress well; a `trace.llm_content: hashes` option stores only hashes of the
  prompts for large sweeps, since the cache holds the full content anyway.
- **Real benchmark environments are not deterministic.** ST-WebAgentBench resets web applications
  between tasks, but page timing and content may still vary. Reproduction of benchmark runs will be
  checked at the level of outcomes and rulings, and mismatches will be reported as a measured
  property of the environment rather than treated as a failure of the pipeline.
- **Configuration drift through code changes.** A saved configuration reproduces a run only at the
  same code version. The manifest records the git SHA and dirty flag, and `reproduce` warns when
  the current SHA differs.
