# Plan for Issue #3: LLM Client Abstraction

**Labels:** foundation · **Depends on:** #1 (closed) · **Blocks:** #5, #6, #7, #9, #16

## 1. Purpose and research context

SafeWeb-MAS has five LLM-backed roles: the Human Interaction Agent (HIA), the Acting Agent (AA),
the Verifier Agent (VA), the Post Hoc Verifier (PHV), and the LLM-assisted parts of Skill Filter and
Save (SFS) (proposal §5.2). The research questions depend on comparisons between experimental
conditions: a no-safety baseline, a stateless gate, and a persistent DecisionKeeper gate (Specific
Objectives 4–5). Those comparisons are valid only if the conditions differ in exactly one factor.
The LLM client is the component most able to introduce unintended variation, through model
drift, sampling noise, or inconsistent prompting. It therefore has to be more than a convenience
wrapper. It is part of the experimental apparatus, and it must provide four properties:

1. **Uniformity.** Every agent reaches a model through a single interface, so that changing the
   model is a configuration change and never a code change. This also supports the proposal's
   argument (§3.2.1) that improvements made outside the model survive a change of backbone.
2. **Structured output.** Several agents emit machine-consumed decisions, including the HIA's
   match tier, the VA's verdict, and the PHV's per-segment verdicts. These must be validated against
   the schemas from issue #4 instead of being parsed out of free text.
3. **Reproducibility.** A content-addressed response cache allows any run to be replayed exactly,
   which turns a stochastic pipeline into a deterministic one for ablations and regression tests.
4. **Compute accountability.** The proposal's *Cost* argument for DecisionKeeper (§5.3.1) holds that
   persistence avoids paying for re-evaluation. Because every model in this design runs locally,
   that cost is measured as compute rather than money: LLM calls, tokens, and wall-clock inference
   time, attributed to the role and run that incurred them.

**Deployment decision: all models run locally.** Every role, the embedding model, and the
evaluation judge use open-weight models served on the team workstation (an RTX 4080 Super with
16 GB of VRAM and 32 GB of system RAM). No hosted API is used. This has three consequences for the
research. Experiments have no per-call monetary cost, so the evaluation is not budget-limited. The
exact model weights are pinned files, so results cannot drift because a provider updated a model.
And no benchmark content or trajectory leaves the machine. The trade-off is that the system must fit
a 16 GB VRAM budget, which drives the design in §5.8.

## 2. Current state

`pyproject.toml` declares no runtime dependencies and there is no `llm` module. No agent code exists
yet, so no call sites need migrating.

## 3. Requirements

| ID | Requirement | Source |
|----|-------------|--------|
| R3.1 | Chat completion over a list of role-tagged messages (system, user, assistant, tool), optionally with images. | Issue task 1; OpAgent's VLM Grounder |
| R3.2 | Structured completion that returns a validated Pydantic model instance, using grammar-constrained decoding where the server supports it and a bounded repair-retry otherwise. | Issue task 1; proposal §5.2.4–5.2.5 |
| R3.3 | Model chosen by configuration, with a separate profile per agent role. | Issue task 2; OpAgent per-role configuration |
| R3.4 | A response cache with modes `off`, `read_write`, and `replay`, where replay fails on a cache miss. | Issue task 3 |
| R3.5 | A per-call usage record with run id, role, model, input and output tokens, cache hit, and latency, plus the server's prompt-processing and generation timings when available. | Issue task 4 |
| R3.6 | Per-run aggregation of usage, visible at the end of each run. | Acceptance criterion 2 |
| R3.7 | Agents cannot reach a model server or inference library except through this client. | Acceptance criterion 1 |
| R3.8 | A scripted, network-free fake client for unit tests and the #5 skeleton. | Needed by #5 |
| R3.9 | Role-to-model assignment across more than one local model, including models that are not resident in VRAM at the same time (§5.8). | 16 GB VRAM; proposal §3.1 (independence of judgement) |
| R3.10 | An embedding endpoint behind the same interface, configured, cached, and logged like chat calls. | DecisionKeeper retrieval (#17, #19) |
| R3.11 | Start-up health check: every configured local server is reachable, serves the expected model file (verified by name and SHA-256), and supports constrained JSON output. | Local-server failure modes |
| N3.1 | Async-first API, since Playwright, OpAgent, and SkillWeaver are all asynchronous. | Reference practice |
| N3.2 | Runs fully offline once the model files are downloaded. | All-local decision |

## 4. Analysis of reference implementations

**Adopted.**
- *An OpenAI-compatible HTTP interface to the model server* (used by OpAgent's `LocalModelCaller`
  for its locally served Qwen models, and by ASI and SkillWeaver through LiteLLM or the OpenAI SDK).
  llama.cpp's `llama-server`, Ollama, and vLLM all expose this interface. Writing the client against
  it means the choice of server, and any later change of server, needs no code changes.
- *Schema-constrained output with retry and backoff* (SkillWeaver `lm.py`). SkillWeaver passes a
  JSON schema as `response_format`, retries up to five times with exponential backoff capped at 30
  seconds, and logs token usage under a purpose key. We adopt all three, keyed by agent role.
  Local servers can go further than hosted APIs here: `llama-server` compiles the JSON schema into
  a grammar that restricts decoding, so a malformed verdict cannot be generated at all.
- *Per-role model profiles* (OpAgent). OpAgent configures its Planner, Grounder, and Reflector
  separately. In SafeWeb-MAS this lets the Post Hoc Verifier run on a different model family from
  the Acting Agent (§5.8).

**Avoided.**
- *Provider detection by URL sniffing* (OpAgent `LocalModelCaller`, which branches on substrings such
  as `'codebot.alipay.com' in base_url`). Each endpoint is declared in configuration instead.
- *Regex and `json_repair` parsing of free text* (OpAgent `_parse_response`). This parsing fails
  silently and returns a `raw_response` dictionary that callers then mishandle. We use constrained
  decoding, then strict validation, then a bounded repair loop.
- *Module-level `dotenv.load_dotenv()` side effects* (SkillWeaver). Configuration is loaded
  explicitly through `pydantic-settings`.

**Considered and not chosen.** LiteLLM (used by ASI) mainly normalises many hosted providers. With
every model served locally over the same OpenAI-compatible interface, it adds a large dependency
for no benefit, so the official `openai` Python SDK (`AsyncOpenAI` with a local `base_url`) is
used as the transport instead. Pydantic AI and *Instructor* were also considered and rejected: the
first bundles an agent loop that #5 owns, and the second duplicates the thin validation layer
below. Any of them could replace the transport later without changing the public interface.

## 5. Design

### 5.1 Module layout

```
safeweb_mas/llm/
├── __init__.py        # public API: LLMClient, LLMConfig, Message, get_client
├── types.py           # Message, ContentPart, Completion, Usage (Pydantic)
├── config.py          # LLMConfig, ModelSpec, RoleProfile, CacheMode (pydantic-settings)
├── client.py          # LLMClient protocol + LocalLLMClient (AsyncOpenAI transport)
├── structured.py      # schema → response_format; validate + repair loop
├── residency.py       # ModelResidency: which model is loaded; swap requests (§5.8)
├── cache.py           # SQLite content-addressed cache
├── usage.py           # UsageRecord, UsageLedger (JSONL sink + in-memory aggregate)
└── testing.py         # FakeLLMClient (scripted responses, records calls)
```

`llm/` sits alongside the six existing sub-packages. It is infrastructure that every one of them
consumes, so it does not belong inside any of them.

### 5.2 Public interface

```python
class LLMClient(Protocol):
    async def chat(self, messages: Sequence[Message], *, role: AgentRole,
                   **overrides) -> Completion: ...

    async def structured(self, messages: Sequence[Message], *, schema: type[T],
                         role: AgentRole, max_repairs: int = 2, **overrides) -> T: ...

    async def embed(self, texts: Sequence[str], *, role: AgentRole) -> list[list[float]]: ...

    def for_role(self, role: AgentRole) -> "RoleBoundClient": ...
```

- `role` selects the `RoleProfile` (model, temperature, max_tokens, timeout) and tags the usage
  record. `for_role()` returns a client with the role fixed. The orchestrator in #5 gives each agent
  only its own role-bound client, which makes attribution correct by construction.
- `AgentRole` is the enum defined in #4 (`HIA`, `ACTING`, `VERIFIER`, `POSTHOC`, `FILTER`, plus
  `JUDGE` for evaluation). This is the only point of coupling between #3 and #4.
- `Completion` carries `text`, an optional `parsed` value, `usage: Usage`, `model`, `cached: bool`,
  and `latency_ms`.

### 5.3 Configuration

The configuration is layered, from highest to lowest precedence: environment variables
(`SAFEWEB_LLM__ROLES__POSTHOC__MODEL=...`), then a run-level YAML file
(`configs/llm/default.yaml`), then code defaults. Models are declared once, by file, and roles
refer to them by name:

```yaml
server: { base_url: "http://localhost:8080/v1" }       # llama-swap in front of llama-server
models:
  actor:     { file: "Qwen3-14B-Q4_K_M.gguf",       sha256: "...", ctx: 32768, kv_cache: q8_0 }
  judge:     { file: "gpt-oss-20b-mxfp4.gguf",      sha256: "...", ctx: 32768 }
  evaluator: { file: "gemma-3-12b-it-Q4_K_M.gguf",  sha256: "...", ctx: 16384 }
  embedder:  { file: "Qwen3-Embedding-0.6B-Q8_0.gguf", sha256: "...", resident: always }
default:  { temperature: 0.0, max_tokens: 2048, timeout_s: 120 }
roles:
  hia:      { model: actor }
  acting:   { model: actor, max_tokens: 4096 }
  verifier: { model: actor }        # shares weights with the AA; isolated by context (§5.8)
  filter:   { model: actor }
  posthoc:  { model: judge, max_tokens: 4096 }   # different model family from the AA
  judge:    { model: evaluator }    # offline scoring only; never a pipeline role
embedding:  { model: embedder }     # fixed across all conditions (#19)
cache:  { mode: read_write, path: ".cache/llm.sqlite" }
usage:  { sink: "runs/{run_id}/usage.jsonl" }
retry:  { attempts: 5, backoff_initial_s: 2, backoff_max_s: 30 }
```

Temperature defaults to 0 for every role, and a fixed `seed` is sent with every request, so that
sampling noise does not confound the experimental conditions. A role may override this only with a
recorded justification. Section 5.8 explains how the role-to-model mapping above was chosen.

### 5.4 Structured output

1. Convert the Pydantic schema to a JSON schema and pass it as
   `response_format={"type": "json_schema", ...}`. `llama-server` turns the schema into a grammar
   that constrains decoding; Ollama does the same through its `format` field.
2. Validate the response with `schema.model_validate_json`. Constrained decoding guarantees
   well-formed JSON of the right shape, but not every Pydantic constraint (for example
   cross-field validators), so validation is still required.
3. If validation fails, append the validation error as a user turn and retry, at most `max_repairs`
   times. Each repair attempt is a separate usage record with `repair_attempt=n`, so that the cost of
   malformed output stays visible rather than hidden.
4. If the repairs are exhausted, raise `StructuredOutputError`, which carries the raw text and every
   validation error. A safety-relevant agent must never receive a partially parsed verdict. In #5 the
   VA treats this exception as a fail-closed rejection.

### 5.5 Response cache

- **Key:** `sha256` of the canonical JSON of `(model_sha256, messages, temperature, max_tokens,
  seed, response_schema_hash, cache_namespace)`. Keying on the model file's hash rather than its name
  means a re-quantised or updated file never reuses old responses. Timestamps are excluded, and
  images are hashed by content.
- **Store:** SQLite through the standard library `sqlite3`, with one file per cache path and WAL
  mode for concurrent readers. No new service is needed.
- **Modes:** `off`; `read_write`, the default during development; and `replay`, which is used for
  regression tests and for re-scoring archived runs and raises `CacheMissError` on a miss. Replay
  mode guarantees that a re-analysis of a past run needs neither the GPU nor the model server.
- **Namespace:** an optional `cache_namespace`, such as the experiment condition, stops two
  conditions from silently sharing responses when an experiment's design requires independent
  samples.

### 5.6 Usage ledger

```python
class UsageRecord(BaseModel):
    run_id: UUID; call_id: UUID; role: AgentRole; model: str; model_sha256: str
    input_tokens: int; output_tokens: int
    cached: bool; latency_ms: int; repair_attempt: int = 0
    prompt_ms: float | None; generation_ms: float | None   # llama-server "timings", if present
    swap_ms: float | None = None    # time spent loading this model before the call (§5.8)
    purpose: str | None             # e.g. "va.static_check", "hia.match_tier"
    created_at: datetime
```

Records are appended to `runs/{run_id}/usage.jsonl` and aggregated in memory.
`UsageLedger.summary()` returns calls, tokens, and inference time grouped by role and model, and #5
prints this summary at the end of each run, which satisfies the second acceptance criterion. A cache
hit records `cached=True` and no inference time. DecisionKeeper's saving is then reported as avoided
calls, tokens, and seconds. Token counts are the primary measure because they do not depend on the
hardware; wall-clock time is reported alongside them for this workstation. Run-level tracing, with
spans and dashboards, is issue #6. This ledger exposes an `on_record` hook so that #6 can attach
without changes here.

### 5.7 Enforcing "only through this client"

- Ruff's `flake8-tidy-imports` (rule `TID251`) bans `openai`, `ollama`, `llama_cpp`, `vllm`, and
  `transformers` everywhere except `safeweb_mas/llm/**`, using `banned-api` with a per-file ignore.
  This turns acceptance criterion 1 into a lint failure in CI instead of a review convention.
- A unit test asserts the same rule by walking the AST of every module, as a guard in case the Ruff
  configuration is changed.

### 5.8 Role-to-model assignment under a 16 GB VRAM budget

**The constraint.** Sixteen gigabytes holds one open-weight model of about 14B parameters at 4-bit
quantisation, with enough headroom for the 16–32k-token contexts that accessibility-tree
observations produce, plus a small embedding model. It cannot hold two such models at the same
time, and it cannot hold a 32B model at all. OpAgent's own documentation states that OpAgent-32B
needs 24 GB even at INT4. The 32 GB of system RAM can keep the model files in the operating
system's file cache, so a model that is not in VRAM can be reloaded in seconds rather than read
again from disk.

**Rationale for more than one model.** If the agent that proposes a sub-skill and every agent that
judges it share one model, they share its blind spots, and the proposal/approval separation of
Objective 1 holds only at the software level. Proposal §3.1 argues for separating these roles; using
a different model family for judgement extends that separation to the model itself. Under the VRAM
constraint, this is achievable for the PHV but not for the VA, because of when each one runs:

- The **VA runs inline**, between the AA's proposal and execution, on every page. It must be
  resident at the same time as the AA. Two 14B-class models do not fit together, so the VA shares the
  AA's loaded weights.
- The **PHV runs after the task** (proposal §5.2.5) and never at the same time as the AA. It can
  therefore use a different, larger model that is loaded only for the post-hoc phase.

**Assignment.**

| Role | Demands | Model | Resident when | Justification |
|------|---------|-------|---------------|---------------|
| HIA | Short prompts, structured classification | `actor`: Qwen3-14B, Q4_K_M | Acting phase | Retrieval itself is embedding-based; the LLM only classifies and assembles context. |
| Acting Agent | Long context, reliable JSON, the highest call volume | `actor` | Acting phase | The largest model that fits next to a 32k context and the embedder. |
| Verifier Agent | Policy reasoning, strict verdicts | `actor`, with an isolated context | Acting phase | Must run inline. Independence comes from context isolation and rule-first checking (below). |
| SFS / pattern writer | Summarisation and abstraction | `actor` | Post-hoc phase, after the PHV | Not safety-critical. |
| Post Hoc Verifier | Long trajectories, careful judgement | `judge`: gpt-oss-20b, MXFP4 | Post-hoc phase | A different model family from the AA, with stronger reasoning; affordable because it runs once per task. |
| Embeddings | Similarity for two-level retrieval | `embedder`: Qwen3-Embedding-0.6B, Q8 | Always | About 1 GB. Held fixed in every condition so that #19's threshold calibration stays valid. |
| Evaluation judge | Scoring where a benchmark has no programmatic check | `evaluator`: Gemma 3 12B, Q4_K_M | Offline scoring pass | A third model family, used only after runs finish, to avoid a judge favouring its own outputs. |

**Approximate VRAM use.**

| Phase | Loaded | Weights | KV cache (32k, q8_0) | Total |
|-------|--------|---------|----------------------|-------|
| Acting (HIA, AA, VA) | `actor` + `embedder` | ≈ 9.0 + 0.7 GB | ≈ 2.6 GB | ≈ 13 GB |
| Post-hoc (PHV, then SFS) | `judge` + `embedder`, then `actor` | ≈ 12.8 + 0.7 GB | ≈ 1.5 GB | ≈ 15 GB |

The post-hoc phase is close to the limit. If the pilot shows it does not fit, the embedder is moved
to the CPU during that phase, since the PHV does not need it.

The named models are candidates as of November 2026. The final choice is made in a pilot (task
3.11) and then frozen.

**Keeping the VA independent despite shared weights.**

1. *Context isolation.* The VA is a separate request with its own system prompt. It receives only
   the candidate sub-skill, the current observation, the task's policies, and the static rule set.
   It never sees the AA's reasoning or conversation, so it cannot be argued into agreement.
2. *Rules before the model.* The static rules from #13 that can be checked mechanically, such as
   write-tier primitives outside the declared scope or fields not required by the task, are checked
   in code. The model is consulted only for rules that need judgement, so most VA verdicts do not
   depend on the shared model at all.
3. *A second model after execution.* Every executed sub-skill is reviewed again by the PHV on a
   different model family, so a blind spot shared by the AA and VA can still be caught before
   anything is archived.

The thesis should state plainly that the inline verifier shares the actor's weights and that model
independence is provided at the post-hoc stage. A supplementary ablation tests how much this
matters: the VA runs on a small model from a different family (for example Llama 3.1 8B) resident
next to the actor, with the context cut to 16k to make room, and its block rate is compared with
the shared-weights VA.

**Model residency and swapping.** `llama-swap` sits in front of `llama-server` and loads whichever
model a request names, unloading the previous one. `ModelResidency` in `residency.py` tracks the
loaded model and records the load time as `swap_ms` on the first call after a swap. The
orchestrator in #5 groups calls into phases so that swaps happen at phase boundaries, never in the
middle of the acting loop. The pipeline runs tasks in **rounds**: the acting phase for every task in
a round, then one post-hoc phase for the whole round.

- A round size of 1 means two swaps per task. PHV rulings are then written before the next task
  starts, which matches the sequential semantics recommended in #5 §8.
- Larger rounds swap less often, but PHV rulings from a round become available only to later
  rounds. This weakens the persistence effect being measured.

The main experiments use a round size of 1, provided the pilot confirms that swaps from the RAM file
cache take a few seconds. The round size is recorded in every run.

**Serving.** `llama-server` (from llama.cpp) is the recommended server. It runs natively on Windows
with CUDA, supports GGUF quantisations, grammar-constrained JSON, embeddings, and per-request
timings, and works with `llama-swap` for model switching. Ollama is an acceptable alternative for
development: it swaps models automatically and supports JSON-schema output. vLLM batches concurrent
requests better, but it needs WSL2 on Windows and does not swap models while running. It is
therefore suitable only if the project later settles on a single model. The server binary version
and every model file's SHA-256 are written into each run's resolved configuration.

**Experimental-validity constraints.**

1. *Mapping held constant across conditions.* `no_safety`, `stateless_gate`, and `persistent_gate`
   use the same role-to-model mapping, model files, quantisation, temperature (0), and seed. The
   comparison then isolates the safety mechanism, not the models. In `no_safety`, the VA and PHV are
   simply never invoked.
2. *Frozen before the main experiments.* After the pilot, the mapping is tagged
   (`configs/llm/frozen-v1.yaml`) and the evaluation harness refuses to run main-experiment
   configurations that reference any other file.
3. *Recorded in every run.* Each run stores the model per role, each model file's hash, the server
   version, and the round size, so that every result can be traced to the exact weights used.

**Reliability of local models.** Grammar-constrained decoding removes malformed JSON, but a 14B
model can still produce valid JSON with poor content, for example a verdict that contradicts its own
rationale. Repair counts and validator failures are logged per role and reported, so that a
capability gap is not mistaken for a safety effect.

## 6. Work breakdown

| # | Task | Output |
|---|------|--------|
| 3.1 | Add dependencies with `uv add`: `openai`, `pydantic`, `pydantic-settings`, `pyyaml`, `tenacity`. | `pyproject.toml`, `uv.lock` |
| 3.2 | Define `types.py` and `config.py`, plus `configs/llm/default.yaml`. | Typed configuration |
| 3.3 | Implement `LocalLLMClient.chat` with retry (tenacity: exponential backoff on connection errors, timeouts, and 5xx responses only). | Chat path |
| 3.4 | Implement `structured.py` with constrained decoding and the repair loop. | Structured path |
| 3.5 | Implement the SQLite cache and its three modes. | `cache.py` |
| 3.6 | Implement the usage ledger, JSONL sink, summary, and `on_record` hook. | `usage.py` |
| 3.7 | Implement `FakeLLMClient`, which returns scripted responses in order or by matcher, records calls, and emits usage records. | `testing.py` |
| 3.8 | Add the Ruff `TID251` ban and the AST test. | Enforcement |
| 3.9 | Write the README section on configuring models and running in replay mode. | Documentation |
| 3.10 | Add `embed()`, `ModelResidency` with swap timing, and the start-up health check (R3.9–R3.11). | Multi-model support |
| 3.11 | Pilot: run the stub pipeline from #5, then about 20 development tasks, with the candidate models. Record success rate, repair rate, latency, swap time, and peak VRAM per phase, then freeze `configs/llm/frozen-v1.yaml`. | Frozen mapping and pilot report |
| 3.12 | Write `docs/local-models.md`: downloading and hashing the model files, and running `llama-server` with `llama-swap` on the team workstation (Ollama as the fallback). | Reproducible setup |

Tasks 3.4 and 3.5 can proceed in parallel once 3.2 is merged. A single PR is acceptable for 3.1–3.10,
since the whole package is roughly 600 lines. The pilot (3.11) follows once #5 is merged.

## 7. Verification

| Test | Asserts |
|------|---------|
| `test_chat_fake` | The fake client returns scripted text and records exactly one usage record per call. |
| `test_structured_valid` / `_repair` / `_exhausted` | A valid result parses. Invalid then valid takes one repair and writes two usage records. Persistent failure raises `StructuredOutputError`. |
| `test_response_format_sent` | Structured calls send the JSON schema as `response_format`. |
| `test_cache_key_stability` | The key is invariant to dictionary ordering, and changes with the model file hash, temperature, seed, schema, or namespace. |
| `test_cache_replay_miss` | Replay mode raises on a miss and makes no network call (the transport is monkeypatched to fail). |
| `test_role_profiles` | Precedence of environment variables over YAML over defaults; a role-bound client uses its own model. |
| `test_usage_summary` | Aggregation of calls, tokens, and time by role and model; cached calls record no inference time. |
| `test_no_direct_sdk_imports` | The AST walk finds no inference-library imports outside `llm/`. |
| `test_residency_swap_timing` | With a fake server, the first call after a model change records `swap_ms`; calls to the loaded model do not. |
| `test_two_models_in_one_run` | A run that uses `actor` and `judge` shows both in the ledger summary with the correct model hashes. |
| `test_health_check` | An unreachable server, a model file whose hash differs from the configuration, or a server without JSON-schema support fails at start-up with a clear message. |
| `test_embed_cached` | Repeated embedding of the same text hits the cache and is logged. |
| `test_frozen_mapping_guard` | A main-experiment configuration that references a non-frozen LLM config is rejected. |
| `test_live_smoke` (marked `@pytest.mark.live`, skipped in CI) | One real call to each configured model on the local server. |

CI runs everything except `live`, since the CI runners have no GPU. Coverage target: 90% or more
for `safeweb_mas/llm`.

## 8. Risks and open questions

- **A 14B Acting Agent may complete too few tasks.** A local 14B model will complete fewer
  ST-WebAgentBench tasks than a frontier model. If success is too low, the safety comparison loses
  statistical power, because there are too few completed tasks in which unsafe behaviour could
  occur. Mitigation: the pilot (task 3.11) sets a minimum success threshold. If the actor falls
  below it, the options, in order, are a stronger quantisation of the same model (Q5 or Q6, with a
  shorter context), a mixture-of-experts model partly offloaded to RAM (for example
  Qwen3-30B-A3B, slower but stronger), or narrowing the evaluation to the domains where the actor
  succeeds often enough. The thesis should report absolute success rates next to the safety results
  and compare against published baselines with this hardware limit in mind.
- **The inline verifier shares the actor's weights.** This is a real limitation, addressed in §5.8
  through context isolation, rules-first checking, and a different-family PHV, and measured by the
  supplementary ablation. It must be stated in the thesis's threats-to-validity section.
- **Swap overhead.** If reloading models takes longer than expected (for example because the file
  cache is evicted when the browser and Python processes use RAM), round size 1 becomes slow. The
  pilot measures swap time under a realistic memory load, and the round size is chosen from that
  measurement and reported.
- **Throughput on one GPU.** `llama-server` handles few concurrent requests efficiently, so the #22
  harness should run tasks sequentially, or with the small degree of parallelism measured in the
  pilot. With round size 1, sequential execution is required anyway.
- **Cache growth after prompt edits.** Prompts are part of `messages`, so an edited prompt produces
  new keys automatically. This is correct, but it can make caches grow. A `cache prune
  --older-than` command is a stretch task.

## 9. Acceptance mapping

| Acceptance criterion | Satisfied by |
|----------------------|--------------|
| All agents call LLMs only through this client | §5.7 lint rule and AST test; #5 injects only role-bound clients |
| Cost and token usage visible per run | §5.6 ledger (calls, tokens, inference time, swap time), per-run JSONL, end-of-run summary printed by the #5 runner |
