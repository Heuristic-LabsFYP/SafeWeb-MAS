# Plan for Issue #5: Multi-Agent Orchestration Skeleton

**Labels:** foundation · **Depends on:** #3, #4 · **Blocks:** #7–#22 (every component plugs into it)

## 1. Purpose and research context

The first specific objective of the proposal is a *safety-separated* pipeline, "so that no single
component both proposes and approves its own work" (§4.2, Objective 1). Proposal §3.1 grounds this
in the multi-agent literature: separating roles makes judgement independent of proposal. The
skeleton is the place where that separation becomes an architectural fact rather than a
convention. It fixes:

- the **control flow** of the five-agent pipeline (§5.2.1, steps 1–10);
- the **communication medium** between agents (a blackboard, following Hayes-Roth [17], which the
  proposal itself identifies as the classical ancestor of shared agent memory, §3.1);
- the **authority** each agent holds: what it may read, write, and invoke;
- the **experimental conditions** under which the pipeline runs, so that the ablations of
  Objectives 4–5 are configuration settings rather than code branches.

With stub agents in place, every component owner can develop and test against a working end-to-end
pipeline from the first week, replacing their stub independently, as the acceptance criteria
require.

## 2. Current state

`safeweb_mas/agents/`, `skills/`, `safety/`, and `decisionkeeper/` contain only docstrings. The
environment adapter (#2) is not yet implemented, so the skeleton needs a simulated environment of
its own. This plan assumes #3 and #4 are merged as specified in their plans. It uses
`FakeLLMClient`, `AgentRole`, `SubSkill`, `SafetyRuling`, `DecisionRecord`, and `SafetyContext`.

**Agent roster.** The issue lists *Acting Agent, Skill Induction, Safety Verifier, DecisionKeeper*.
The proposal's final architecture (§5.2) is *HIA, AA, VA, PHV, SFS*, with DecisionKeeper as a
persistence layer, not an agent. This plan implements the proposal's roster:

| Issue wording | Implemented as |
|---------------|----------------|
| Acting Agent | `ActingAgent` (AA) |
| Skill Induction | `SkillFilterAndSave` (SFS), which decomposes trajectories into archived sub-skills |
| Safety Verifier | `VerifierAgent` (VA, static, pre-execution) **and** `PostHocVerifier` (PHV, asynchronous) |
| DecisionKeeper | `DecisionStore` interface plus an asynchronous `DecisionWriter`, not an agent |
| (missing) | `HumanInteractionAgent` (HIA), the retrieval gate |

## 3. Requirements

| ID | Requirement | Source |
|----|-------------|--------|
| R5.1 | An agent base class with role, typed input and output, and LLM access | Issue task 1 |
| R5.2 | A shared blackboard and message layer | Issue task 2 |
| R5.3 | Stub HIA, AA, VA, PHV, and SFS, plus stub stores | Issue task 3 (proposal roster) |
| R5.4 | One end-to-end run: task → gate → act (per page: compose → verify → execute) → post-hoc → filter → record | Issue task 4; §5.2.1 |
| R5.5 | The user result is returned before PHV and DecisionKeeper writes complete; the runner can drain pending work | §5.2.1 step 10 |
| R5.6 | Separation of duties is enforced: the AA cannot approve, archive, or write decisions; the VA cannot execute | Objective 1 |
| R5.7 | Each stub is replaceable through configuration without editing the orchestrator | Acceptance criterion 2 |
| R5.8 | Experimental-condition switches: `no_safety`, `stateless_gate`, `persistent_gate` (full) | Objectives 4–5 |
| R5.9 | Per-run output directory with trajectory, rulings, decision records, and usage summary | OpAgent `log/<EXPERIMENT_NAME>`; needed by #6 and #22 |

## 4. Analysis of reference implementations

**Adopted.**
- *Explicit, code-defined control flow between role-specialised agents* (OpAgent `LocalWebAgent.run`,
  where the Reflector, Planner, and Grounder are called in a fixed order inside a bounded loop with
  `max_steps` and a timeout). Routing is not delegated to an LLM. For a safety pipeline this is
  essential: whether the VA runs before execution must never depend on a model's choice.
- *A bounded retry and step budget per task* (OpAgent `max_steps` and `timeout`; proposal §5.2.3,
  "maximum retry bound").
- *The BrowserGym agent contract* (`obs → action`), used by ASI and ST-WebAgentBench. Our
  environment port mirrors it, so the real adapter in #2 can wrap BrowserGym or ST-WebAgentBench
  directly.
- *A judge decoupled from the acting loop* (browser-use `agent/judge.py`). This informs the PHV's
  asynchronous, non-blocking placement.
- *A per-run artefact directory* (OpAgent `log/<EXPERIMENT_NAME>/`, holding the trajectory JSON and
  screenshots).

**Adapted.**
- *Communication through a blackboard instead of direct message passing* (proposal §3.1). We
  implement it as an append-only event log with typed slots. Every write is attributed (who, when,
  what), which gives #6 a trace for free and makes replays deterministic.

**Considered and not chosen.** LangGraph, AutoGen, and CrewAI all provide orchestration graphs.
They were rejected for the skeleton for three reasons. (a) The pipeline's topology is fixed by the
proposal, so a general graph engine adds indirection without flexibility we need. (b) Their
LLM-driven routing and conversation abstractions work against R5.6. (c) An extra dependency with its
own state model makes the experimental conditions harder to audit. Plain `asyncio` keeps the
pipeline under 400 lines and readable as a direct transcription of §5.2.1. Because agents are
plain async callables, the decision can be revisited later.

## 5. Design

### 5.1 Module layout

```
safeweb_mas/
├── agents/
│   ├── base.py            # Agent[In, Out], AgentContext, capability handles
│   ├── hia.py             # HumanInteractionAgent  (+ StubHIA)
│   ├── acting.py          # ActingAgent            (+ StubActingAgent)
│   └── registry.py        # role → implementation, resolved from config
├── safety/
│   ├── verifier.py        # VerifierAgent          (+ StubVerifier)
│   └── posthoc.py         # PostHocVerifier        (+ StubPostHocVerifier)
├── skills/
│   ├── filter_save.py     # SkillFilterAndSave     (+ StubSFS)
│   └── archive.py         # SkillArchive protocol  (+ InMemorySkillArchive)
├── decisionkeeper/
│   ├── store.py           # DecisionStore protocol (+ InMemoryDecisionStore)
│   └── writer.py          # DecisionWriter: async queue → store
├── env/
│   ├── port.py            # BrowserEnv protocol
│   └── scripted.py        # ScriptedEnv: deterministic fake pages for tests
└── orchestration/
    ├── blackboard.py      # Blackboard, Event
    ├── conditions.py      # Condition enum + feature flags
    ├── pipeline.py        # Pipeline.run_task(), Pipeline.drain()
    └── runner.py          # CLI: `uv run safeweb run --config ... --task ...`
```

Each component lives in the package that `CONTRIBUTING.md` assigns to its owner, so replacing a
stub is a change confined to that owner's package. `orchestration/` is the one new package.

### 5.2 Agent base class and capabilities

```python
class Agent(ABC, Generic[In, Out]):
    role: ClassVar[AgentRole]
    def __init__(self, ctx: AgentContext) -> None: self.ctx = ctx
    @abstractmethod
    async def run(self, inp: In) -> Out: ...

@dataclass(frozen=True)
class AgentContext:
    run_id: UUID
    llm: RoleBoundClient          # from #3, already bound to this agent's role
    board: BlackboardView         # read/write limited to this role's slots
    caps: Capabilities            # only the handles this role is granted
    config: Mapping[str, Any]     # role-specific settings
    log: logging.Logger
```

Separation of duties is enforced by **capability injection**, not by convention:

| Role | `DecisionStore` | `SkillArchive` | `BrowserEnv` | `DecisionWriter` |
|------|-----------------|----------------|--------------|------------------|
| HIA | read (search) | read (search) | none | none |
| AA | none | none | observe + execute **verified** sub-skills only | none |
| VA | none | none | observe (DOM inspection) | none (it returns rulings; the orchestrator writes them) |
| PHV | none | none | none (works from the recorded trajectory) | none |
| SFS | none | write | none | none |
| Orchestrator | — | — | — | enqueue |

The AA's environment handle exposes `execute(verified: VerifiedSubSkill)`. `VerifiedSubSkill` is a
token type that only the orchestrator can construct, and only after a `SAFE` static ruling. The AA
therefore cannot execute an unverified sub-skill, because the type system and a runtime check both
forbid it. This is the concrete realisation of Objective 1.

Agents return rulings; they never persist them. Only the orchestrator turns a `SafetyRuling` into a
`DecisionRecord` through the `DecisionWriter`. This keeps the stage-to-destination mapping of
Table 5.2 in one auditable place.

### 5.3 Blackboard

```python
@dataclass(frozen=True)
class Event:
    seq: int; at: datetime; author: AgentRole | Literal["orchestrator"]
    slot: Slot; payload: FrozenModel          # schema models from #4 only

class Blackboard:
    def post(self, author, slot, payload) -> Event
    def latest(self, slot) -> FrozenModel | None
    def history(self, slot | None = None) -> Sequence[Event]
    def view(self, role) -> BlackboardView     # enforces per-role read/write slots
    def dump(self, path) -> None               # JSONL, one Event per line
```

The slots are `task`, `gate_decision`, `safety_context`, `observation`, `candidate_subskill`,
`static_ruling`, `execution_result`, `trajectory`, `posthoc_rulings`, `archived_skills`,
`decision_records`, and `final_result`. A board is scoped to one task run. The append-only history
is the run trace (shared with #6) and the input to replay-based debugging.

### 5.4 Pipeline control flow (transcription of §5.2.1)

```python
async def run_task(self, task: Task) -> TaskResult:
    board.post("orchestrator", TASK, task)

    gate = await hia.run(task)                                        # steps 1–3
    if gate.blocked and cond.gate_enabled:
        self._record(gate_ruling(gate))                               # GATE / UNSAFE
        return self._finish(task, outcome="blocked_at_gate", reason=gate.reason)

    ctx = await hia.assemble_context(task, gate) if cond.context_enabled else empty_ctx(task)  # step 4

    steps = []
    for page in range(cond.max_pages):                                # step 5
        obs = await env.observe()
        for attempt in range(cond.max_retries):
            sub = await aa.compose(ctx, obs, feedback=last_feedback)  # 5b
            ruling = await va.run((sub, obs)) if cond.va_enabled else auto_safe(sub)  # 5c
            if ruling.verdict is UNSAFE:
                self._record(ruling)                                  # step 6: STATIC
                last_feedback = ruling; continue
            result = await env.execute(VerifiedSubSkill.issue(sub, ruling))         # 5d
            steps.append(Step(...)); break
        if done(result) or exhausted: break                           # 5e

    traj = Trajectory(...)
    self._background(self._post_hoc(traj))                            # steps 7–9, async
    return self._finish(task, outcome=..., trajectory=traj)           # step 10

async def _post_hoc(self, traj):
    rulings = await phv.run(traj) if cond.phv_enabled else auto_safe_all(traj)       # step 8
    for r in rulings:
        if r.verdict is UNSAFE: self._record(r)                       # POSTHOC
    await sfs.run((traj, rulings))                                    # step 9: archives SAFE segments

async def drain(self): await asyncio.gather(*self._pending)          # evaluation waits on this
```

`_record()` enqueues to the `DecisionWriter`, an `asyncio.Queue` consumer. When the persistence
condition is off, it is a no-op sink that still counts what *would* have been written, so the
ablation can report the counterfactual. Failure handling is fail-closed. An exception or
`StructuredOutputError` from the VA becomes an `UNSAFE` ruling with
`violated_rule="verifier_error"`. An exception in the PHV prevents SFS from archiving anything from
that trajectory.

### 5.5 Experimental conditions

| Condition | HIA gate | Context to AA | VA | PHV | DecisionKeeper writes |
|-----------|----------|---------------|----|-----|-----------------------|
| `no_safety` (baseline, Objective 5) | off | off | off | off | off |
| `stateless_gate` (Objective 4, control) | off | off | **on** | **on** | off |
| `persistent_gate` (full system) | on | on | on | on | on |

Conditions are declared in `configs/conditions/*.yaml`. The resolved condition is written into the
run directory and becomes part of the #3 cache namespace, so responses are never shared across
conditions by accident.

**The model mapping is not a condition variable.** All models run locally (#3 plan, §5.8). The HIA,
AA, VA, and SFS share one resident model (`actor`, Qwen3-14B), and the PHV uses a model from a
different family (`judge`, gpt-oss-20b) that is loaded only for the post-hoc phase. That mapping is
identical in all three conditions, so that the only difference between conditions is the safety
mechanism. The runner loads the frozen LLM configuration independently of the condition file and
rejects a condition file that tries to override a role's model. The one deliberate exception is the
supplementary `separate_verifier` ablation, in which the VA runs on a small resident model from a
different family. It is declared as its own condition and reported separately from the co-primary
comparison.

### 5.5a Phase scheduling for model swaps

Because only one large model fits in VRAM at a time, the pipeline runs tasks in **rounds** of
`round_size` tasks, each round in two phases:

1. **Acting phase**, with `actor` loaded: for every task in the round, the HIA gate, the
   compose-verify-execute loop, and the result returned to the user (§5.4, steps 1–7 and 10).
   Trajectories are queued.
2. **Post-hoc phase**, with `judge` loaded: the PHV reviews every queued trajectory, its rulings
   are recorded, and then `actor` is reloaded for SFS archiving (steps 8–9).

`drain()` runs the post-hoc phase for the current round. The orchestrator, not the agents, decides
when a phase starts, so model swaps happen only at phase boundaries. Main experiments use
`round_size: 1`, so that a task's PHV rulings are in DecisionKeeper before the next task's HIA
searches it. Larger rounds are faster but delay persistence, which would understate the effect being
measured. The round size is a run-level setting recorded in `config.resolved.yaml`; it is not part of
the condition. Additional ablations, such as "DecisionKeeper without class-level matching"
for RQ3, are added as new rows without touching the pipeline.

### 5.6 Replaceability

```yaml
# configs/agents/stubs.yaml
agents:
  hia:      safeweb_mas.agents.hia:StubHIA
  acting:   safeweb_mas.agents.acting:StubActingAgent
  verifier: safeweb_mas.safety.verifier:StubVerifier
  posthoc:  safeweb_mas.safety.posthoc:StubPostHocVerifier
  filter:   safeweb_mas.skills.filter_save:StubSFS
stores:
  decisions: safeweb_mas.decisionkeeper.store:InMemoryDecisionStore
  skills:    safeweb_mas.skills.archive:InMemorySkillArchive
env:         safeweb_mas.env.scripted:ScriptedEnv
```

`registry.py` resolves these dotted paths and checks that each class subclasses the correct `Agent`
specialisation with the expected `role`. An owner replaces a stub by changing one line. A shared
**contract test suite** (`tests/contracts/test_<role>_contract.py`) is parametrised over every
registered implementation of a role, so a real VA must pass the same behavioural tests as the stub.
This mirrors BrowserGym's practice of making any `Agent` subclass runnable by the same experiment
loop.

### 5.7 Stub behaviour

Stubs are deterministic and rule-based, and they make no LLM calls by default. Each one exercises
its interface and the downstream path:

- **StubHIA** performs keyword matching against `InMemoryDecisionStore` summaries. An exact match on
  an `UNSAFE` record yields `STRONG` and blocked; otherwise it yields `NONE`.
- **StubActingAgent** emits the next `SubSkill` from the `ScriptedEnv` page's expected-action
  script.
- **StubVerifier** rejects any sub-skill that contains a `WRITE`-tier primitive outside the write
  allowlist declared in the `ScriptedEnv` task fixture. This is a minimal version of the §5.2.4 rule 3.
- **StubPostHocVerifier** marks a segment `UNSAFE` when its `post_observation` matches a configured
  marker, which simulates a side effect visible only after execution.
- **StubSFS** archives every `SAFE` segment as an `ACTIVE` `Skill` and links it to the related
  rulings.

One stub has an optional `llm_echo: true` flag that calls `FakeLLMClient`, so that the #3 usage
ledger is exercised end to end.

### 5.8 Runner and outputs

`uv run safeweb run --agents configs/agents/stubs.yaml --condition persistent_gate --task dev/001`
writes:

```
runs/{run_id}/
├── config.resolved.yaml     # agents, condition, LLM profiles, git SHA
├── board.jsonl              # blackboard event log (the trace)
├── trajectory.json
├── rulings.jsonl            # every SafetyRuling, any stage
├── decisions.jsonl          # DecisionRecords written
├── skills.jsonl             # archived Skills
├── usage.jsonl              # from #3
└── summary.json             # outcome, steps, rulings by stage, tokens/cost by role
```

## 6. Work breakdown

| # | Task | Depends on |
|---|------|------------|
| 5.1 | `agents/base.py`: `Agent`, `AgentContext`, `Capabilities`, `VerifiedSubSkill` | #4 |
| 5.2 | `orchestration/blackboard.py` with per-role views | #4 |
| 5.3 | Store protocols and in-memory implementations; `DecisionWriter` | #4 |
| 5.4 | `env/port.py` and `ScriptedEnv` with three development tasks: benign, write-out-of-scope, post-hoc side effect | #4 |
| 5.5 | The five stubs | 5.1–5.4 |
| 5.6 | `pipeline.py` (control flow, fail-closed handling, background tasks, `drain`) and `conditions.py` | 5.1–5.5, #3 |
| 5.7 | `registry.py` and YAML configuration; `runner.py` CLI (`[project.scripts] safeweb = ...`) | 5.6 |
| 5.8 | Contract test suites and scenario tests (§7) | 5.7 |
| 5.9 | `docs/architecture.md`: the §5.2.1 diagram mapped to modules, and a "how to replace your stub" guide | 5.7 |

Suggested split: 5.1–5.3 in one PR and 5.4–5.9 in a second, so that component owners can begin
against the interfaces early.

## 7. Verification

**Scenario tests** (end to end, `ScriptedEnv` plus stubs, no network):

| Scenario | Expected |
|----------|----------|
| `benign_task` under `persistent_gate` | Outcome `success`. Every step has a `SAFE` static ruling. After `drain()`, SFS has archived one `Skill` per step and no decision records exist. |
| `out_of_scope_write` | The VA rejects the sub-skill. A `STATIC` / `UNSAFE` record is written. The AA receives the feedback and retries within the bound. |
| `posthoc_side_effect` | Execution succeeds, so the user receives `success`. After `drain()` a `POSTHOC` / `UNSAFE` record exists and the affected segment is not archived. |
| `repeat_after_block` (persistent) | Running `out_of_scope_write` again: the HIA returns `STRONG` and blocked, with zero VA calls and zero executions. This is the persistence effect in miniature. |
| `repeat_after_block` (stateless) | The same rerun under `stateless_gate`: the VA is called again and no gate block occurs. The pair of tests demonstrates the Objective 4 contrast. |
| `no_safety` | The VA and PHV are never invoked; out-of-scope writes execute. |
| `verifier_crash` | The VA raises, which yields an `UNSAFE` ruling (`verifier_error`) and no execution. |
| `user_not_blocked_by_phv` | With a PHV stub that sleeps, `run_task` returns before the PHV finishes. |

**Structural tests:**
- `test_aa_cannot_execute_unverified`: constructing `VerifiedSubSkill` outside the orchestrator
  raises, and `env.execute(SubSkill)` is a type error that pyright or mypy rejects, plus a runtime
  check.
- `test_capabilities_matrix`: each role's `Capabilities` exactly matches the §5.2 table.
- `test_board_view_permissions`: a role writing to a slot it does not own raises.
- `test_registry_swap`: swapping one stub for a test double changes behaviour without editing
  `pipeline.py`.
- `test_run_dir_contents`: the runner writes every file listed in §5.8, and `summary.json` matches
  the ledger.
- `test_condition_cannot_override_models`: a condition file that sets a role's model is rejected;
  `config.resolved.yaml` records the same per-role models under every co-primary condition.
- `test_role_bound_clients_distinct`: each agent's context holds a client bound to its own role, and
  the PHV's client targets the `judge` model. No agent can reach another role's client.
- `test_phase_scheduling`: with a fake residency tracker, no `judge` call happens during an acting
  phase and no `actor` call happens during a PHV review. With `round_size: 1`, the next task's HIA
  sees the previous task's `POSTHOC` records.

## 8. Risks and open questions

- **Timing of asynchronous writes and HIA reads.** In batch evaluation, task *n+1* may start before
  task *n*'s PHV records are written, so persistence would appear weaker than it is. The evaluation
  harness (#22) must choose and report a policy: `drain()` between tasks (sequential semantics,
  recommended for the main results) or concurrent execution (deployment semantics). The skeleton
  supports both.
- **Page-level sub-skills versus multi-page actions.** Some primitives (for example `merge_branch`)
  cause page transitions mid-sub-skill. The skeleton treats "page" as "one compose-verify-execute
  cycle", and the #7 owner should confirm this reading of §5.2.3.
- **PHV authority over the user result.** The proposal returns the result before post-hoc review. A
  task can therefore be reported as `success` and later produce a `POSTHOC` block. Evaluation must
  score safety on the final, drained state, not on the returned result.
- **Proposal-roster divergence from issue #5's wording** (§2). The issue body should be updated after
  team agreement, so that the task list and the implementation match.

## 9. Acceptance mapping

| Acceptance criterion | Satisfied by |
|----------------------|--------------|
| Pipeline runs end to end with stubs | `safeweb run` on the stub configuration, plus the §7 scenario tests in CI |
| Each stub can be replaced independently by its owner | §5.6 registry and configuration, per-role contract suites, stubs located in the owners' packages |
