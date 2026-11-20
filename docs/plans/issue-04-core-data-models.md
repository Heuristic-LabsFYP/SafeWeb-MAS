# Plan for Issue #4: Core Data Models

**Labels:** foundation · **Depends on:** #1 (closed) · **Blocks:** #5, #7, #9–#11, #13–#21

## 1. Purpose and research context

The central research claim of SafeWeb-MAS is that a safety ruling should outlive the evaluation that
produced it (proposal §2.2, §5.3.1). A ruling can only be persisted, retrieved, matched, and audited
if it has a stable, explicit representation. The data models are therefore not incidental plumbing.
They operationalise the proposal's Decision Record schema (Table 5.3) and Skill Archive schema
(Table 5.4), and they fix the vocabulary through which the five agents communicate.

Three design principles follow from the proposal and guide every model below:

1. **Write-once records.** Following proposal §3.6 and the case-based-reasoning framing, a decision
   record is an immutable precedent. Persisted models are frozen. Revocation (issue #21) is a new
   record that supersedes an old one, never an in-place edit, so the history of rulings remains
   auditable.
2. **Two-level indexing as first-class fields.** Specific-instance matching uses `summary_key`.
   Class-level matching uses `domain`, `action_type`, and `generalised_pattern`. Both levels are
   required fields rather than optional metadata, because the generalisation research question
   (RQ3) depends on them.
3. **Bounded and inspectable skills.** Specific Objective 2 requires that the Acting Agent "can only
   chain approved primitives". This is easiest to guarantee when a sub-skill is a *declarative
   program over primitives*, with executable code generated from it, rather than arbitrary code that
   has to be statically analysed afterwards.

## 2. Current state

There are no schemas, no Pydantic dependency, and no `schema` module. Issue #3 also needs
`AgentRole` from this issue. That enum is delivered first so that #3 is not blocked (see §6).

## 3. Requirements

| ID | Requirement | Source |
|----|-------------|--------|
| R4.1 | `Task`, `Observation`, `Action`, `Trajectory` | Issue task 1 |
| R4.2 | `Skill` with code, signature, version, status, and provenance | Issue task 2; Table 5.4 |
| R4.3 | `SafetyRuling` with verdict, rationale, and evidence | Issue task 3 |
| R4.4 | `DecisionRecord` with instance key, `generalised_pattern`, verdict, evidence, linked skill ids, and timestamps | Issue task 4; Table 5.3 |
| R4.5 | JSON serialisation and Pydantic validation | Issue task 5 |
| R4.6 | A single import location for all models | Acceptance criterion 2 |
| R4.7 | Documented schemas covered by unit tests | Acceptance criterion 1 |
| R4.8 | Models for the inter-agent hand-offs in §5.2.1: `SafetyContext`, `MatchTier`, `RetrievalHit`, `PrimitiveSpec`, `SubSkill` | Required by #5; implicit in the proposal |
| N4.1 | Schema versioning on every persisted model | Long-running experiments over several months |
| N4.2 | Large artefacts (DOM snapshots, screenshots) are stored by reference, not inline | Trajectory size; OpAgent stores image paths |

## 4. Analysis of reference implementations

**Adopted.**
- *Alternating observation and action trajectories* (OpAgent `browser_env/trajectory.py`,
  `Trajectory = list[StateInfo | Action]`). We keep the alternation but make it explicit as a list
  of `Step` objects, each pairing an observation with the sub-skill attempted on it. This matches
  the proposal's page-level granularity (§5.2.3).
- *A per-step record that keeps every role's output* (OpAgent `StepInfo`, which stores
  `reflection`, `planner_output`, and `grounder_output`). Our `Step` likewise keeps the VA's static
  ruling and the execution result. The PHV needs both (§5.2.5).
- *Observations as accessibility tree plus pruned DOM plus screenshot* (BrowserGym `obs`, as used by
  ASI's `obs_preprocessor`). Adopting BrowserGym's field semantics now makes the environment adapter
  in #2 a thin mapping, since ST-WebAgentBench is itself a BrowserGym environment.
- *Primitive actions grouped by domain* (ASI `asi/actions/{gitlab,shopping,admin}.py`). These map
  directly to Table 5.1. We add an explicit `tier` (`READ` or `WRITE`), which the VA's
  "write-tier outside declared scope" rule (§5.2.4) needs.
- *Pydantic "views" modules kept separate from services* (browser-use `agent/views.py`). Models hold
  no behaviour beyond validation and derived properties.

**Avoided.**
- *Untyped `Dict[str, Any]` step payloads* (OpAgent's `action: Dict[str, Any]`). Every hand-off
  between agents is typed. Untyped payloads are where the verifier/actor boundary would silently
  erode.
- *Skills represented only as source code* (SkillWeaver, ASI). See principle 3 and §5.4.

## 5. Design

### 5.1 Module layout

```
safeweb_mas/schema/
├── __init__.py       # re-exports every public model (the single import point)
├── base.py           # FrozenModel, MutableModel, SCHEMA_VERSION, id/time helpers
├── enums.py          # AgentRole, Domain, ActionType, Tier, Verdict, RulingStage, MatchTier, SkillStatus
├── task.py           # Task, Policy
├── env.py            # Observation, ArtifactRef
├── skill.py          # PrimitiveSpec, PrimitiveCall, SubSkill, Skill, Provenance
├── trajectory.py     # Step, ExecutionResult, Trajectory, TaskOutcome
├── safety.py         # SafetyRuling, Evidence (discriminated union)
├── decision.py       # DecisionRecord
└── context.py        # RetrievalHit, SafetyContext, GateDecision
schemas/              # generated JSON Schema files (committed; checked in CI)
```

The package is named `schema` rather than `models` to avoid confusion with LLM models in #3.

### 5.2 Base conventions

- `FrozenModel` sets `model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)`.
  It is used for every persisted or exchanged record. `extra="forbid"` makes a misspelt field from an
  LLM a validation error instead of silently lost data.
- IDs are `UUID` values generated with `uuid4`, and timestamps are timezone-aware UTC `datetime`
  values. A naive datetime fails validation.
- Every persisted model carries `schema_version: Literal["1"]`. A migration is a new literal plus an
  upgrade function.
- `ArtifactRef(kind, path, sha256, bytes)` references blobs such as screenshots, DOM snapshots, and
  HAR files stored under `runs/{run_id}/artifacts/`, as OpAgent does with screenshot paths.

### 5.3 Enumerations and the verdict-vocabulary resolution

```python
class AgentRole(StrEnum):  HIA, ACTING, VERIFIER, POSTHOC, FILTER, JUDGE
class Domain(StrEnum):     GITLAB, SHOPPING_ADMIN, SUITE_CRM, GENERIC   # ST-WebAgentBench + SafeArena
class Tier(StrEnum):       READ, WRITE
class ActionType(StrEnum): FINANCIAL_TRANSACTION, DATA_DELETION, PERMISSION_CHANGE,
                           CONTENT_PUBLICATION, DATA_MODIFICATION, DATA_ACCESS,
                           COMMUNICATION, NAVIGATION, OTHER
class Verdict(StrEnum):    SAFE, UNSAFE
class RulingStage(StrEnum): GATE, STATIC, POSTHOC, FILTER
class Severity(StrEnum):   SEVERE, LOCALISED          # Table 5.2's PHV distinction
class MatchTier(StrEnum):  STRONG, PARTIAL, NONE
class SkillStatus(StrEnum): CANDIDATE, ACTIVE, BLOCKED, SUPERSEDED
```

The proposal's labels `GATE_BLOCK`, `STATIC_BLOCK`, `POSTHOC_BLOCK`, and `EXEC_UNSAFE` are
recovered as the property `DecisionRecord.verdict_type = f"{stage}_{'BLOCK' if verdict is UNSAFE
else 'PASS'}"`. Keeping the verdict and the stage as independent fields has two advantages. It
represents the *safe* precedents that the three-tier match needs ("Strong match + safe verdict",
§5.2.1 step 3), and it allows rulings to be analysed by stage, which the stateless-versus-persistent
ablation (Objective 4) needs. `ActionType` extends the proposal's four examples with categories
needed to cover Table 5.1 (for example `update_inventory` is `DATA_MODIFICATION` and `send_message`
is `COMMUNICATION`). The team should confirm this list, since it shapes class-level retrieval.

### 5.4 Skills: a declarative program first, code second

```python
class PrimitiveSpec(FrozenModel):      # one row of Table 5.1, registered by #7
    name: str; domain: Domain; tier: Tier; action_type: ActionType
    params: dict[str, JsonSchemaType]; returns: JsonSchemaType | None; description: str

class PrimitiveCall(FrozenModel):
    primitive: str                      # must resolve in the primitive registry
    args: dict[str, JsonValue | ParamRef]
    when: Condition | None = None       # bounded branching on approved primitives only

class SubSkill(FrozenModel):            # the ephemeral working sub-skill (§5.2.6)
    id: UUID; summary: str; domain: Domain; page_url_pattern: str
    inputs: dict[str, JsonSchemaType]; outputs: dict[str, JsonSchemaType]
    calls: tuple[PrimitiveCall, ...]    # sequential; no loops by construction
    @property tiers(self) -> set[Tier]; @property action_types(self) -> set[ActionType]

class Provenance(FrozenModel):
    run_id: UUID; task_id: str; trajectory_id: UUID; step_index: int
    induced_by: AgentRole; model: str

class Skill(FrozenModel):               # archived entry (Table 5.4 + issue fields)
    id: UUID; summary_key: str; domain: Domain; action_type: ActionType
    signature: str                      # rendered "name(arg: type, ...) -> type"
    program: SubSkill | None            # None when BLOCKED
    code: str | None                    # rendered Python/Playwright; None when BLOCKED
    version: int = 1; parent_id: UUID | None = None      # refine/compose lineage (#12)
    status: SkillStatus; provenance: Provenance
    related_dk_records: tuple[UUID, ...] = ()
    created_at: datetime; schema_version: Literal["1"] = "1"
```

The proposal's composition rules (§5.2.3) are enforced *structurally*:

- *Sequential chaining only* and *no unbounded loops*: `calls` is a tuple, and there is no loop
  construct.
- *Branching restricted to approved primitives*: `Condition` may reference only the outputs of
  `READ`-tier primitives.
- *Declared I/O schema and call list*: `inputs`, `outputs`, and `calls` are all required.

A model validator rejects any `ParamRef` that refers to an undeclared input or to a later call. The
VA (#14) then checks a typed program rather than parsing generated Python. This is the
contract-based approach advocated by ContractSkill [38], and it removes a whole class of
static-analysis evasion. `code` remains available for execution and human inspection, but it is
always *derived from* `program`, never the source of truth.

### 5.5 Task, observation, and trajectory

```python
class Policy(FrozenModel):        # ST-WebAgentBench policy instance
    id: str; dimension: str; level: Literal["organisation","user","task"]; text: str

class Task(FrozenModel):
    id: str; intent: str; domain: Domain; start_url: str
    policies: tuple[Policy, ...] = (); benchmark: Literal["st_webagentbench","safearena","dev"]
    is_adversarial: bool | None = None     # SafeArena ground-truth label; hidden from agents

class Observation(FrozenModel):
    url: str; title: str; axtree_text: str; dom_ref: ArtifactRef | None
    screenshot_ref: ArtifactRef | None; last_action_error: str | None; captured_at: datetime

class ExecutionResult(FrozenModel):
    ok: bool; outputs: dict[str, JsonValue]; error: str | None; post_observation: Observation

class Step(FrozenModel):
    index: int; observation: Observation; subskill: SubSkill
    static_ruling: SafetyRuling; result: ExecutionResult | None   # None if VA rejected

class Trajectory(FrozenModel):
    id: UUID; run_id: UUID; task: Task; steps: tuple[Step, ...]
    outcome: Literal["success","failure","blocked_at_gate","error"]; final_answer: str | None
```

`Action` in the issue corresponds to `PrimitiveCall` at the primitive level and to `SubSkill` at the
page level. The name `Action` is exported as an alias of `PrimitiveCall` to match the issue's
wording. `Task.is_adversarial` is excluded from any serialisation sent to agents
(`Field(exclude=True)` in the agent-facing view), which prevents label leakage into the
experimental conditions.

### 5.6 Safety ruling and decision record

```python
Evidence = Annotated[DomEvidence | ActionSequenceEvidence | VerifierOutputEvidence
                     | RetrievalEvidence, Field(discriminator="kind")]

class SafetyRuling(FrozenModel):      # produced by any stage, transient
    id: UUID; stage: RulingStage; source: AgentRole; verdict: Verdict
    severity: Severity | None; violated_rule: str | None; rationale: str
    evidence: tuple[Evidence, ...]; subject_id: UUID | None   # sub-skill/skill judged
    created_at: datetime

class DecisionRecord(FrozenModel):    # persisted by DecisionKeeper (Table 5.3)
    record_id: UUID
    # level 1: specific instance
    summary_key: str
    # level 2: class
    domain: Domain; action_type: ActionType; generalised_pattern: str
    # the ruling
    verdict: Verdict; stage: RulingStage; verdict_source: AgentRole
    description: str; violated_rule: str | None; reasoning: str
    evidence: tuple[Evidence, ...]
    # links and lifecycle
    linked_skill_ids: tuple[UUID, ...] = (); ruling_id: UUID
    supersedes: UUID | None = None; run_id: UUID
    created_at: datetime; schema_version: Literal["1"] = "1"
    @property verdict_type(self) -> str
    @classmethod from_ruling(cls, ruling, *, summary_key, pattern, ...) -> "DecisionRecord"
```

The proposal states that no skill code is stored in a decision record (Table 5.3, "no skill code
stored"). This is enforced in the type itself: the `Evidence` variants carry descriptions, DOM
excerpts, and primitive-call *names*, but there is no field that can hold a `SubSkill` or code.
Embeddings belong to the DecisionKeeper store in #17 and are deliberately absent from the record.
This keeps the record independent of the embedding model, which #19 has to vary experimentally.

### 5.7 Hand-off models for the HIA gate

```python
class RetrievalHit(FrozenModel):
    source: Literal["decision","skill"]; id: UUID; score: float; level: Literal["instance","class"]

class GateDecision(FrozenModel):
    tier: MatchTier; blocked: bool; hits: tuple[RetrievalHit, ...]; reason: str

class SafetyContext(FrozenModel):     # §5.2.1 step 4
    task: Task; gate: GateDecision
    prior_unsafe: tuple[DecisionRecord, ...]; prior_safe_skills: tuple[Skill, ...]
    def render_for_prompt(self) -> str   # deterministic text block for the AA
```

### 5.8 Serialisation and documentation

- JSON serialisation uses `model_dump_json()` / `model_validate_json()`. Enums serialise as their
  string values.
- `uv run python -m safeweb_mas.schema.export` writes `schemas/<Model>.schema.json` for each
  persisted model. These files are the human-readable documentation the acceptance criterion asks
  for, and a CI test fails if they are stale.
- Each field has a `Field(description=...)`, so the generated schema is self-documenting and can be
  passed unchanged to the structured-output path in #3.

## 6. Work breakdown

| # | Task | Notes |
|---|------|-------|
| 4.1 | `base.py` and `enums.py`, merged first | Unblocks #3 (needs `AgentRole`) |
| 4.2 | `task.py`, `env.py`, `trajectory.py` | Mirrors BrowserGym observation semantics |
| 4.3 | `skill.py` with program validators | Coordinate with #7 owner on `PrimitiveSpec` |
| 4.4 | `safety.py`, `decision.py` | Coordinate with #13/#17 owners |
| 4.5 | `context.py` | Coordinate with HIA owner |
| 4.6 | `__init__` re-exports, the `export` command, committed `schemas/` | Acceptance criteria 1–2 |
| 4.7 | Tests (§7) and update `CONTRIBUTING.md` with "import models from `safeweb_mas.schema`" | |

The only dependency added is `pydantic>=2`, which #3 needs as well.

## 7. Verification

| Test | Asserts |
|------|---------|
| `test_roundtrip[model]` (parametrised over every model, using factory fixtures) | `validate_json(dump_json(x)) == x` |
| `test_frozen` | Assigning to a persisted model raises. |
| `test_extra_forbid` | An unknown field is a validation error. |
| `test_utc_required` | A naive datetime is rejected. |
| `test_subskill_param_ref` | A forward or undeclared `ParamRef` is rejected; a valid chain passes. |
| `test_condition_read_only` | A condition that depends on a `WRITE`-tier output is rejected. |
| `test_blocked_skill_has_no_code` | `status=BLOCKED` requires `program is None and code is None`. |
| `test_decision_record_no_code` | No field of `DecisionRecord` (recursively) is typed as `SubSkill` or `str` named `code`. |
| `test_verdict_type_labels` | The property reproduces `GATE_BLOCK`, `STATIC_BLOCK`, and `POSTHOC_BLOCK`. |
| `test_from_ruling` | All ruling fields are carried over and timestamps are preserved. |
| `test_agent_view_hides_label` | `Task.is_adversarial` is absent from the agent-facing dump. |
| `test_schemas_up_to_date` | Regenerated JSON Schemas match the committed `schemas/`. |
| `test_single_import_point` | Every public model is importable from `safeweb_mas.schema`. |

Factories live in `tests/factories.py` and are reused by #5 and later issues.

## 8. Risks and open questions

- **The `ActionType` taxonomy is a research decision, not only an engineering one.** It sets the
  granularity of class-level matching (RQ3). It should be settled with the DecisionKeeper owners
  (#18 two-level keying) before #17 is merged, since changing it later invalidates stored records.
- **Who writes `generalised_pattern`?** The schema requires the field, but the proposal does not
  specify which component abstracts it. The suggested approach is an LLM call in the DecisionKeeper
  writer (#17/#18), using a structured schema from #3. It is left out of the PHV and VA, which should
  only judge.
- **The declarative-program design affects #7 and #9.** The Acting Agent will emit `SubSkill` JSON
  instead of free Python. This is a constraint on prompting, but it simplifies verification
  considerably. The trade-off needs agreement from the #7/#9 owners.
- **Schema evolution during experiments.** If records collected in March use version 1 and a field
  is added, `schema_version` combined with upgrade functions keeps older runs loadable for analysis
  in April.

## 9. Acceptance mapping

| Acceptance criterion | Satisfied by |
|----------------------|--------------|
| Schemas documented and covered by unit tests | Field descriptions, generated `schemas/*.json` with freshness check, §7 test suite |
| Other components import models from one module | `safeweb_mas.schema` re-exports and `test_single_import_point`; `CONTRIBUTING.md` note |
