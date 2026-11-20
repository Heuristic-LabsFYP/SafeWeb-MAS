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
   backbone is a configuration change and never a code change. This also supports the proposal's
   argument (§3.2.1) that improvements made outside the model survive a change of backbone.
2. **Structured output.** Several agents emit machine-consumed decisions, including the HIA's
   match tier, the VA's verdict, and the PHV's per-segment verdicts. These must be validated against
   the schemas from issue #4 instead of being parsed out of free text.
3. **Reproducibility.** A content-addressed response cache allows any run to be replayed exactly,
   which turns a stochastic pipeline into a deterministic one for ablations and regression tests.
4. **Cost accountability.** The proposal's *Cost* argument for DecisionKeeper (§5.3.1) holds that
   persistence avoids paying for re-evaluation. That claim is only measurable if every call records
   its tokens and cost, attributed to the role and run that made it.

## 2. Current state

`pyproject.toml` declares no runtime dependencies and there is no `llm` module. No agent code exists
yet, so no call sites need migrating.

## 3. Requirements

| ID | Requirement | Source |
|----|-------------|--------|
| R3.1 | Chat completion over a list of role-tagged messages (system, user, assistant, tool), optionally with images. | Issue task 1; OpAgent's VLM Grounder |
| R3.2 | Structured completion that returns a validated Pydantic model instance, with bounded repair-retry when validation fails. | Issue task 1; proposal §5.2.4–5.2.5 |
| R3.3 | Provider and model chosen by configuration, with a separate profile per agent role. | Issue task 2; OpAgent per-role configuration |
| R3.4 | A response cache with modes `off`, `read_write`, and `replay`, where replay fails on a cache miss. | Issue task 3 |
| R3.5 | A per-call usage record with run id, role, model, input and output tokens, cache hit, latency, and USD cost. | Issue task 4 |
| R3.6 | Per-run aggregation of usage, visible at the end of each run. | Acceptance criterion 2 |
| R3.7 | Agents cannot reach a provider SDK except through this client. | Acceptance criterion 1 |
| R3.8 | A scripted, network-free fake client for unit tests and the #5 skeleton. | Needed by #5 |
| R3.9 | Heterogeneous role-to-model assignment: any role may use a local open-weight model or a hosted API model, chosen independently of the other roles. | §5.8; proposal §3.1 (independence of judgement) |
| R3.10 | An embedding endpoint behind the same interface, configured, cached, and logged like chat calls. | DecisionKeeper retrieval (#17, #19) |
| R3.11 | Start-up health check: every configured endpoint is reachable and every verdict-producing role's model supports structured output. | Local-server failure modes |
| N3.1 | Async-first API, since Playwright, OpAgent, and SkillWeaver are all asynchronous. | Reference practice |
| N3.2 | Secrets are read from the environment or `.env` and never written to logs, cache keys, or usage records. | Security hygiene |

## 4. Analysis of reference implementations

**Adopted.**
- *LiteLLM as the transport layer* (ASI). LiteLLM normalises OpenAI, Anthropic, Gemini, Azure, and
  OpenAI-compatible local servers such as vLLM and llama.cpp behind one call signature. It also
  supplies the token counts and per-model cost tables needed for R3.5. Choosing it removes a large
  class of provider-specific code.
- *Schema-constrained output with retry and backoff* (SkillWeaver `lm.py`). SkillWeaver passes a
  JSON schema as `response_format`, retries up to five times with exponential backoff capped at 30
  seconds, and logs token usage under a purpose key. We adopt all three, keyed by agent role.
- *Per-role model profiles* (OpAgent). OpAgent configures its Planner, Grounder, and Reflector
  separately. In SafeWeb-MAS this supports a substantive design choice: the VA and PHV can run on a
  different, or stronger, model than the AA, which strengthens the independence of judgement that
  proposal §3.1 argues for.

**Avoided.**
- *Provider detection by URL sniffing* (OpAgent `LocalModelCaller`, which branches on substrings such
  as `'codebot.alipay.com' in base_url`). The provider is declared in configuration instead.
- *Regex and `json_repair` parsing of free text* (OpAgent `_parse_response`). This parsing fails
  silently and returns a `raw_response` dictionary that callers then mishandle. We use native
  structured output where the provider supports it, and otherwise validate strictly and feed the
  validation error back to the model in a bounded loop.
- *Module-level `dotenv.load_dotenv()` side effects* (SkillWeaver). Configuration is loaded
  explicitly through `pydantic-settings`.

**Considered and not chosen.** Pydantic AI (used by browser-use 1.x) offers similar provider
coverage and typed outputs, but it bundles an agent loop we do not want, because #5 owns
orchestration. *Instructor* duplicates what a thin validation layer over LiteLLM provides. Either
could replace the backend later without changing the public interface below.

## 5. Design

### 5.1 Module layout

```
safeweb_mas/llm/
├── __init__.py        # public API: LLMClient, LLMConfig, Message, get_client
├── types.py           # Message, ContentPart, Completion, Usage (Pydantic)
├── config.py          # LLMConfig, RoleProfile, CacheMode (pydantic-settings)
├── client.py          # LLMClient protocol + LiteLLMClient implementation
├── structured.py      # schema → response_format; validate + repair loop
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
(`SAFEWEB_LLM__ROLES__VERIFIER__MODEL=...`), then a run-level YAML file
(`configs/llm/default.yaml`), then code defaults.

```yaml
endpoints:
  local:  { api_base: "http://localhost:8000/v1", api_key_env: null }   # vLLM / llama.cpp / Ollama
default:  { model: "openai/gpt-4o-mini", temperature: 0.0, max_tokens: 2048, timeout_s: 60 }
roles:
  hia:      { model: "openai/qwen3-14b", endpoint: local }              # high volume, short prompts
  acting:   { model: "openai/qwen3-14b", endpoint: local, max_tokens: 4096, timeout_s: 120 }
  verifier: { model: "anthropic/claude-sonnet-4-5" }   # different family from acting, by design
  posthoc:  { model: "anthropic/claude-sonnet-4-5", max_tokens: 4096 }
  filter:   { model: "openai/gpt-4o-mini" }
  judge:    { model: "openai/gpt-4o" }                 # evaluation only; never a pipeline role
embedding:  { model: "openai/bge-m3", endpoint: local } # fixed across all conditions (#19)
cache:  { mode: read_write, path: ".cache/llm.sqlite" }
usage:  { sink: "runs/{run_id}/usage.jsonl" }
retry:  { attempts: 5, backoff_initial_s: 2, backoff_max_s: 30 }
```

Model strings use LiteLLM's `provider/model` form. A local model served over an
OpenAI-compatible API is addressed as `openai/<served-name>` with the role's `endpoint` supplying
`api_base`. Section 5.8 explains how the role-to-model mapping above was chosen. Temperature defaults to 0 for every role, so that
sampling noise does not confound the experimental conditions. A role may override this only with
a recorded justification.

### 5.4 Structured output

1. Convert the Pydantic schema to a JSON schema and pass it as `response_format` (strict JSON-schema
   mode) when `litellm.supports_response_schema(model)` is true. Otherwise fall back to JSON mode
   with the schema embedded in the system message.
2. Validate the response with `schema.model_validate_json`.
3. If validation fails, append the validation error as a user turn and retry, at most `max_repairs`
   times. Each repair attempt is a separate usage record with `repair_attempt=n`, so that the cost of
   malformed output stays visible rather than hidden.
4. If the repairs are exhausted, raise `StructuredOutputError`, which carries the raw text and every
   validation error. A safety-relevant agent must never receive a partially parsed verdict. In #5 the
   VA treats this exception as a fail-closed rejection.

### 5.5 Response cache

- **Key:** `sha256` of the canonical JSON of `(model, messages, temperature, max_tokens,
  response_schema_hash, seed, cache_namespace)`. Secrets and timestamps are excluded. Images are
  hashed by content.
- **Store:** SQLite through the standard library `sqlite3`, with one file per cache path and WAL
  mode for concurrent readers. No new service is needed.
- **Modes:** `off`; `read_write`, the default during development; and `replay`, which is used for
  regression tests and for re-scoring archived runs and raises `CacheMissError` on a miss. Replay
  mode guarantees that a re-analysis of a past run makes no live calls.
- **Namespace:** an optional `cache_namespace`, such as the experiment condition, stops two
  conditions from silently sharing responses when an experiment's design requires independent
  samples.

### 5.6 Usage ledger

```python
class UsageRecord(BaseModel):
    run_id: UUID; call_id: UUID; role: AgentRole; model: str
    input_tokens: int; output_tokens: int; cost_usd: float | None
    cached: bool; latency_ms: int; repair_attempt: int = 0
    purpose: str | None      # e.g. "va.static_check", "hia.match_tier"
    created_at: datetime
```

Records are appended to `runs/{run_id}/usage.jsonl` and aggregated in memory.
`UsageLedger.summary()` returns totals grouped by role and model, and #5 prints this summary at the
end of each run, which satisfies the second acceptance criterion. A cache hit records zero cost and
`cached=True`. DecisionKeeper's cost saving can then be reported directly as avoided calls. Run-level
tracing, with spans and dashboards, is issue #6. This ledger exposes an `on_record` hook so that #6
can attach without changes here.

### 5.7 Enforcing "only through this client"

- Ruff's `flake8-tidy-imports` (rule `TID251`) bans `openai`, `anthropic`, `google.generativeai`, and
  `litellm` everywhere except `safeweb_mas/llm/**`, using `banned-api` with a per-file ignore. This
  turns acceptance criterion 1 into a lint failure in CI instead of a review convention.
- A unit test asserts the same rule by walking the AST of every module, as a guard in case the Ruff
  configuration is changed.

### 5.8 Heterogeneous role-to-model assignment

**Rationale.** The five roles place different demands on a model, and they matter differently to
the research questions. A single model for every role would either overspend on high-volume,
low-stakes calls or underpower the judgements the evaluation actually measures. Assigning models
per role also has a methodological benefit. If the Acting Agent and the Verifier Agent share one
model, they share its blind spots, and a sub-skill that the proposer believes is acceptable is
likely to be accepted by the same model acting as judge. Running the verifiers on a model from a
different family makes the proposal/approval separation of Objective 1 hold at the level of the
model as well as the software architecture. This is the same argument proposal §3.1 makes for
splitting roles across agents.

**Assignment.** The assignment below fits the team's hardware: one workstation with a 16 GB
RTX 4080 Super and 32 GB of system RAM. Sixteen gigabytes holds one open-weight model of about
14B parameters at 4-bit quantisation (around 9 GB of weights), with enough headroom for the
16–32k-token contexts that accessibility-tree observations produce, plus a small embedding model.
It cannot hold two such LLMs at once, or a 32B model. OpAgent's own documentation states that
OpAgent-32B needs 24 GB even at INT4.

| Role | Demands | Assigned model | Hosting | Justification |
|------|---------|----------------|---------|---------------|
| HIA | Short prompts, structured classification, many calls | Qwen3-14B (4-bit) | Local | Retrieval itself is embedding-based; the LLM only classifies and assembles context. |
| Acting Agent | Long context, tool and JSON fidelity, the highest call volume | Qwen3-14B (4-bit) | Local | Volume dominates cost. Escalate to a hosted model only if pilot success rates on ST-WebAgentBench are too low to measure safety effects (see §8). |
| Verifier Agent | Careful policy reasoning, strict structured verdicts | Claude Sonnet-class | Hosted API | Its verdicts are a measured quantity. It comes from a different family from the AA. |
| Post Hoc Verifier | Long trajectories, careful judgement, latency-tolerant | Same as VA | Hosted API | Runs once per task asynchronously, so a stronger, slower model costs little in wall-clock time. |
| SFS / pattern writer | Summarisation and abstraction | GPT-4o-mini-class | Hosted API | Not safety-critical; cheap and reliable at structured output. |
| Embeddings | Similarity for two-level retrieval | bge-m3 (or Qwen3-Embedding) | Local | About 2 GB; fits next to the 14B LLM. Held fixed in every condition so that #19's threshold calibration remains valid. |
| Evaluation judge | Scoring task completion where the benchmark has no programmatic check | GPT-4o-class | Hosted API | Kept outside the pipeline and different from every pipeline model, to avoid self-preference bias. |

The named models are the candidates at the time of writing (November 2026). The final choice is
made in a pilot (task 3.11) and then frozen.

**Serving the local model.** The design is indifferent to the server, provided it exposes an
OpenAI-compatible API. vLLM (under WSL2 on Windows) is preferred for experiments because it batches
concurrent requests, which matters once #22 runs tasks in parallel. Ollama or llama.cpp is
acceptable for development. The model name, quantisation, and server version are written into the
run's resolved configuration file.

**Experimental-validity constraints.** Assigning different models per role creates a new
confounding variable, which is controlled as follows:

1. *Mapping held constant across conditions.* `no_safety`, `stateless_gate`, and `persistent_gate`
   use the same role-to-model mapping, quantisation, and temperature (0). The comparison then
   isolates the safety mechanism, not the models. In `no_safety`, the verifier models are simply
   never invoked.
2. *Frozen before the main experiments.* After the pilot, the mapping is tagged
   (`configs/llm/frozen-v1.yaml`) and the evaluation harness refuses to run main-experiment
   configurations that reference any other file.
3. *Recorded in every run.* Each run stores the resolved model per role, the endpoint, and the
   server version, so that results can be traced to the exact models used.
4. *Supplementary ablation.* A single-model condition, with every role on the AA's model, measures
   how much of the safety effect depends on independent judges. This is reported as a secondary
   result and is not a co-primary comparison.

**Local-model reliability.** Open-weight 14B models produce malformed JSON more often than
frontier models. The structured-output path (§5.4) absorbs this through repairs. Repair counts per
role are logged and reported, so that a capability gap is not mistaken for a safety effect. If the
AA's repair rate exceeds a set threshold in the pilot (provisionally 5% of calls), the server's
grammar-constrained decoding (vLLM `guided_json`) is enabled for that role.

## 6. Work breakdown

| # | Task | Output |
|---|------|--------|
| 3.1 | Add dependencies with `uv add`: `litellm`, `pydantic`, `pydantic-settings`, `pyyaml`, `tenacity`. | `pyproject.toml`, `uv.lock` |
| 3.2 | Define `types.py` and `config.py`, plus `configs/llm/default.yaml`. | Typed configuration |
| 3.3 | Implement `LiteLLMClient.chat` with retry (tenacity: exponential backoff on rate-limit, timeout, and 5xx errors only). | Chat path |
| 3.4 | Implement `structured.py` with native and fallback modes and the repair loop. | Structured path |
| 3.5 | Implement the SQLite cache and its three modes. | `cache.py` |
| 3.6 | Implement the usage ledger, JSONL sink, summary, and `on_record` hook. | `usage.py` |
| 3.7 | Implement `FakeLLMClient`, which returns scripted responses in order or by matcher, records calls, and emits usage records. | `testing.py` |
| 3.8 | Add the Ruff `TID251` ban and the AST test. | Enforcement |
| 3.9 | Write the README section on configuring a provider and running in replay mode. | Documentation |
| 3.10 | Add `embed()`, per-role `endpoint` resolution, and the start-up health check (R3.9–R3.11). | Heterogeneous models |
| 3.11 | Pilot: run the stub pipeline from #5, then about 20 development tasks, with the candidate mapping. Record success rate, repair rate, latency, and cost per role, then freeze `configs/llm/frozen-v1.yaml`. | Frozen mapping and pilot report |
| 3.12 | Write `docs/local-models.md`: serving the local model (vLLM under WSL2, Ollama as fallback) on the team workstation. | Reproducible setup |

Tasks 3.4 and 3.5 can proceed in parallel once 3.2 is merged. A single PR is acceptable, since the
whole package is roughly 600 lines.

## 7. Verification

| Test | Asserts |
|------|---------|
| `test_chat_fake` | The fake client returns scripted text and records exactly one usage record per call. |
| `test_structured_valid` / `_repair` / `_exhausted` | A valid result parses. Invalid then valid takes one repair and writes two usage records. Persistent failure raises `StructuredOutputError`. |
| `test_cache_key_stability` | The key is invariant to dictionary ordering and API-key changes, and changes with temperature, schema, or namespace. |
| `test_cache_replay_miss` | Replay mode raises on a miss and makes no network call (the transport is monkeypatched to fail). |
| `test_role_profiles` | Precedence of environment variables over YAML over defaults; a role-bound client uses its own model. |
| `test_usage_summary` | Aggregation by role and model; cached calls cost zero. |
| `test_no_direct_sdk_imports` | The AST walk finds no provider imports outside `llm/`. |
| `test_role_endpoint_resolution` | A role with `endpoint: local` sends requests to that `api_base`; the other roles use their provider defaults. |
| `test_mixed_roles_usage` | In one run with a local role and a hosted role, both appear in the ledger summary with the correct model and cost (local cost recorded as 0). |
| `test_health_check` | An unreachable endpoint, or a verdict-producing role whose model lacks structured-output support, fails at start-up with a clear message. |
| `test_embed_cached` | Repeated embedding of the same text hits the cache and is logged. |
| `test_frozen_mapping_guard` | A main-experiment configuration that references a non-frozen LLM config is rejected. |
| `test_live_smoke` (marked `@pytest.mark.live`, skipped in CI) | One real call per configured provider. |

CI runs everything except `live`. Coverage target: 90% or more for `safeweb_mas/llm`.

## 8. Risks and open questions

- **Provider support for strict JSON schema varies.** The fallback path covers models without it.
  Each verdict-producing agent's model should be checked with `supports_response_schema` at
  start-up, with a warning when it falls back.
- **Cache invalidation after prompt edits.** Prompts are part of `messages`, so an edited prompt
  produces new keys automatically. This is correct, but it can make caches grow. A `cache prune
  --older-than` command is a stretch task.
- **Cost-table drift.** LiteLLM's prices may lag the providers. Usage records store raw tokens, so
  costs can be recomputed after the fact; `cost_usd` is treated as derived data.
- **A local Acting Agent may limit task success.** A 14B model will complete fewer
  ST-WebAgentBench tasks than a frontier model. If success is too low, the safety comparison loses
  statistical power, because there are too few completed tasks in which unsafe behaviour could
  occur. Mitigation: the pilot (task 3.11) sets a minimum success threshold. Below it, the AA moves
  to a hosted model and only the HIA stays local.
- **One GPU shared by the LLM and the embedding model.** Concurrent evaluation workers contend for
  VRAM and throughput. vLLM's batching mitigates this. The #22 harness should cap concurrency at a
  level measured in the pilot.
- **Hosted model versions change underneath the experiment.** Hosted models are pinned to dated
  snapshot identifiers where the provider offers them. The replay cache preserves the responses
  actually used.

## 9. Acceptance mapping

| Acceptance criterion | Satisfied by |
|----------------------|--------------|
| All agents call LLMs only through this client | §5.7 lint rule and AST test; #5 injects only role-bound clients |
| Cost and token usage visible per run | §5.6 ledger, per-run JSONL, end-of-run summary printed by the #5 runner |
