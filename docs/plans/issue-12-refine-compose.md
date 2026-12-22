# Plan for Issue #12: Refine and Compose Operators

**Labels:** agent · **Depends on:** #10 (closed), #11 (closed) · **Related:** #7, #14, #17, #22

## 1. Purpose and research context

Induction (#9) adds skills, the library (#10) stores and versions them, and functional
verification (#11) admits only skills that work when replayed. The library can grow, but it cannot
yet *improve*. Issue #12 adds the two operators that let it improve:

- **Refine.** When a skill fails in use and the agent then recovers on the same page, learn a new
  version of the skill from the recovery. The new version keeps the skill's interface and
  replaces it once it passes verification.
- **Compose.** When a successful task calls several existing skills on consecutive pages, store the
  chain as one higher-level skill that calls those skills, so a later task can reuse the whole
  sequence.

The acceptance criterion is that refined and composed skills pass functional verification. Both
operators therefore produce CANDIDATE skills that go through the replay of #11 before they can
become ACTIVE. Neither operator can skip it.

## 2. Current state (commit `7be4f13`, after PR #48)

| Component | What exists | Gap for #12 |
|-----------|-------------|-------------|
| `agents/llm_acting.py` | The model may reply `"skill": name, "skill_args": {...}`. `expand_skill` turns that into plain calls. | The resulting `SubSkill` and `Step` do not record which skill was called or with which arguments. A failed skill call cannot be traced back to the skill. |
| `schema/trajectory.py` (`Step`) | Observation, sub-skill, static ruling, result. | No record of skill use (see above). |
| `schema/skill.py` (`Skill`) | `program: SubSkill` (one page), `version`, `parent_id`, `verification`. | No way for a skill to call other skills. A `SubSkill` is page-level, and a page-changing call must come last, so a multi-page chain cannot be one `SubSkill`. |
| `skills/library.py` | `add()` checks that a new version follows its parent. A version that becomes ACTIVE supersedes its parent. `stored()`, `record_verification()`, `require_verification`. | No "latest version of" lookup. A new version skips duplicate detection. Its support starts at 1, so with `min_support: 2` it may never be promoted. |
| `skills/verification.py` | `plan_replay` swaps the skill's source steps for one skill step. It finds the span from `provenance.step_index` and the program's call count. `Pipeline._replay` runs the plan. | Works unchanged for a refined skill whose provenance points at the recovery steps (§5.3). Has no notion of a skill that spans several pages. |
| `agents/registry.py` | `FILTER` has `skills_write` only. | Refine and compose must read existing skills. |
| `safety/static_analysis.py`, `decisionkeeper/` | Analyse and link `Skill.program`. | Will meet skills that call other skills (§5.5). |

## 3. Requirements

| ID | Requirement | Source |
|----|-------------|--------|
| R12.1 | Every step that ran a skill records the skill's id, version and arguments. | Precondition of both tasks |
| R12.2 | **Refine:** from an execution failure of a skill followed by a successful recovery on the same page, produce a new version (`parent_id`, `version + 1`) with the same inputs. | Issue task 1 |
| R12.3 | Refinement is never triggered by a Verifier or post-hoc rejection. It may only react to the browser failing to do what the skill said. | Safety: a refinement must not learn its way around the Verifier |
| R12.4 | **Compose:** from a successful trajectory in which consecutive pages were handled by existing ACTIVE skills, produce a skill that calls those skills in order. | Issue task 2 |
| R12.5 | A composed skill is a bounded, sequential chain of plain skills: no loops, no composites inside composites, at most `max_components` parts. | Proposal §5.2.3 composition rules |
| R12.6 | Each part of a composed skill is executed as its own step, verified by the Verifier on its own page. | Objective 1; `docs/skill-library.md` ("calling a skill never skips verification") |
| R12.7 | Refined and composed skills are CANDIDATEs and pass functional verification before they can become ACTIVE. | Acceptance criterion |
| R12.8 | A composed skill can only be used while every part is ACTIVE at the version it names. | Consistency with supersession and BLOCKED skills |
| R12.9 | Both operators are off by default and configured through the filter's options. | Existing configs unaffected |
| N12.1 | Deterministic with `ScriptedEnv` and the fake LLM client. | Existing test practice |

## 4. Analysis of reference implementations

**Adopted.**
- *Skills that call skills* (ASI, `zorazrw/agent-skill-induction`). ASI's skills are Python
  functions that may call earlier skills, and new ones are verified before use. We keep both
  points: composition reuses verified skills, and the result is verified again.
- *Versioned, not overwritten* (our #10). A refined skill is a new version. The old one is
  SUPERSEDED only when the new one becomes ACTIVE, so history and DecisionKeeper links stay
  intact.

**Adapted.**
- *Refinement from feedback.* Systems such as SkillWeaver refine skills from execution errors with
  an LLM. Here the LLM gets more than the error: it gets the calls that *did* work right after
  the failure. Its proposal must reproduce those calls exactly (induction's replay check), so it
  cannot invent behaviour that was never executed and cleared.
- *Composition.* ASI writes composite skills as code. We store a declarative chain of skill
  references (§5.4), found by matching recorded calls, so the chain is checkable and needs no LLM.

**Avoided.**
- *Free-form code for higher-level skills.* Composites never hold primitive calls of their own,
  only references to verified skills with argument bindings.

## 5. Design

### 5.1 Recording skill use (groundwork)

```python
class SkillInvocation(FrozenModel):           # schema/trajectory.py
    skill_id: UUID
    version: int = Field(ge=1)
    args: dict[str, JsonValue] = Field(default_factory=dict)
    component: int | None = None              # part index when run as part of a composite
    composite_id: UUID | None = None

class Step(FrozenModel):
    ...
    invoked_skill: SkillInvocation | None = None   # default keeps old trajectories loadable
```

`ActOutput` gains `invoked_skill`. `LLMActingAgent.expand_skill` fills it from the menu entry, and
the pipeline copies it into the `Step`. Plain calls leave it `None`. This touches the Acting Agent
(#7, himadreee), so this PR goes first and stays small.

### 5.2 Library support

- `head(skill_id) -> Skill`: the newest live version in the skill's lineage. Operators only refine
  or compose with heads.
- `add()` for a new version runs the duplicate check against *other* live skills too. A refinement
  that equals an existing skill adds support to that skill instead.
- `min_support_versions` (default 1): the support a new version needs to be promoted. Its parent
  already earned support, so one passed verification is enough (§8, D2).
- **Use events** (`{"op": "use", ...}`): skill id, trajectory, ok or error. They give
  `uses(skill_id)` and `failures(skill_id)`. Refinement is triggered only after `min_failures`
  failed uses, and #22 can report the figures.

### 5.3 Refine

`skills/refine.py`, run by Skill Filter and Save after induction.

**Trigger.** The trajectory must have succeeded, because `Pipeline._verify_skills` only verifies
candidates from successful trajectories. In it, find a step `k` with:
- `invoked_skill` set, a SAFE static ruling, and an execution that failed (`result.ok` false, or
  `last_action_error` set). Rejections by the Verifier are excluded (R12.3).
- One or more later steps on the **same `page_index`** that succeeded, were cleared by post-hoc
  review, and used plain calls. These are the *recovery steps*.
- The invoked skill is still the head of its lineage, and has at least `min_failures` failed uses.

**Proposal.** The model (FILTER role) is shown:
- the parent's program and summary;
- the failed call's arguments and error;
- the recovery steps (in the same untrusted fence as induction).

It replies with the induction schema (`SkillProposal`), with `source_steps` set to the recovery
steps.

**Checks.** `check_proposal` from induction (consecutive source steps on one page, registry, fixed
params, page-changing call last, URL pattern, **replay reproduces the recovery calls**, code
renders). Then three more:
- *Interface*: the same input names and types as the parent, so the Acting Agent's prompt and any
  composite referring to the skill stay valid.
- *Different*: the program differs from the parent's. Otherwise the failure was transient: record
  it and emit nothing.
- *Same site*: the URL pattern stays on the parent's site.

A failed proposal gets `max_repairs` rounds, as in induction.

**Emit.** `Skill(parent_id=parent.id, version=parent.version + 1, status=CANDIDATE)`, with
provenance pointing at this trajectory and `step_index = min(recovery steps)`.

**Verification works unchanged.** `plan_replay` drops the failed step `k`, because
`clean_trajectory` leaves out failures. It finds the recovery steps from `step_index`, binds the
refined program to their calls, and replays. If the replay passes and the version is promoted,
the library supersedes the parent (`_retire_parent`).

### 5.4 Compose

**Schema.**

```python
class ComponentCall(FrozenModel):               # schema/skill.py
    skill_id: UUID
    version: int = Field(ge=1)                  # pinned: the verified combination
    args: dict[str, JsonValue] = Field(default_factory=dict)   # literal arguments
    refs: dict[str, InputRef] = Field(default_factory=dict)    # from the composite's inputs

class SkillChain(FrozenModel):
    summary: str
    domain: Domain
    page_url_pattern: str                       # the first part's pattern: where it can start
    inputs: dict[str, JsonSchema]
    components: tuple[ComponentCall, ...] = Field(min_length=2)

class Skill(FrozenModel):
    ...
    program: SubSkill | None
    chain: SkillChain | None = None             # exactly one of program / chain unless BLOCKED
```

Parts must be plain skills (with a `program`), so nesting is one level deep (R12.5). Each part's
inputs are covered by `args` and `refs`, and the validator checks this against the parts when the
library adds the chain.

**Mining** (`skills/compose.py`, deterministic, no LLM). For each kept step of a successful,
cleared trajectory, find the ACTIVE head skills that *express* it:
- either `invoked_skill` names the skill and the step ran without error;
- or the skill's program binds to the step's calls (`bind_inputs` succeeds), so the step did
  exactly what the skill would have done.

A run of 2 to `max_components` consecutive expressed steps, on consecutive pages, becomes a chain:
- The composite's inputs are the union of the parts' inputs. Names that clash get the part's
  prefix. Inputs with the same name and the same source value are merged into one.
- The summary joins the parts' summaries. An optional LLM call can shorten it. Only the summary
  depends on the model, never the chain.
- The chain is emitted as a CANDIDATE with provenance at the first step of the run.

**Execution: the Acting Agent stays in charge** (§8, D1). A composite is a plan the agent
follows one page at a time. It never runs pages on its own:
1. The agent sees a composite in its menu when the current URL matches the first part's pattern.
   It calls it with *all* of the composite's inputs. That call runs only the first part, as a
   normal skill step. The step's `invoked_skill` holds the composite id, part 0, and the full
   arguments.
2. On each later page, the agent rebuilds the active chain from `ActInput.history`. If the last
   step ran part `i` of a composite without error, and the current URL matches part `i + 1`'s
   pattern, the menu offers a `next` entry for that part with its arguments already bound. The
   agent may take it, or act differently.
3. The chain ends when the agent does anything else, when the page does not match the next part,
   or when a part is rejected or fails. The agent then carries on as usual.

Every part is therefore an ordinary skill step: composed by the agent, ruled on by the Verifier,
and executed by the orchestrator (R12.6). The pipeline needs no new control flow. All the state is
in the trajectory, and the work is in the Acting Agent's menu and prompt. The trade-off is that a
composite does not save the agent a decision per page. It saves the planning and the arguments:
the agent is told what to do next and with which values.

**Verification** (extends #11). The replay has no agent, so it follows the chain all the way,
which is the path the agent is offered:
- `plan_replay` gains a chain case. The source span is one kept step per part, and each part is
  replaced by its own `ReplayStep(is_skill=True, component=i)`.
- In `Pipeline._replay`: *usage* passes when every part ran. *Validity* passes when every part
  changed the page. *Correctness* is unchanged.

**Staleness** (R12.8). When a part is superseded, rejected or blocked, the composite drops out of
the menu. When a part is superseded by a refined version with the same interface, the compose
operator may emit a new composite version that points at the new head. That version is verified
again like any candidate.

### 5.5 Places that read `Skill.program`

A chain has `program = None`, so every reader needs a chain branch. This is the riskiest part of
the work and touches code owned by others:

| Reader | Change | Owner |
|--------|--------|-------|
| `acting_prompt.skill_menu`, `_instantiable`, `render_skills`; `llm_acting.expand_skill` | List chains by their first part's pattern. Offer the `next` part from the history. Expand a chain call to its first part only. | #7 (himadreee) |
| `library.fingerprint`, `_eligible` | Fingerprint and filter a chain. | #10 |
| `filter_save.render_signature`, `render_program` | Render a chain as calls to its parts. | #9 |
| `static_analysis.analyse_skill` | Analyse each part; today `program is None` reads as BLOCKED. | #14 (himadreee) |
| `decisionkeeper` skill links | A chain links to its parts' records. | #17 (UmenSama) |
| `Skill._status_consistent` | Exactly one of `program` / `chain` unless BLOCKED. | #4 |

### 5.6 Where the operators run, and permissions

Both operators run in Skill Filter and Save, after induction, in the post-hoc phase. They return
their candidates with the induced ones, so `Pipeline._verify_skills` verifies all of them through
the same path. Concretely:
- A new filter agent, `EvolvingSFS` (`skills/evolve.py`), extends `InducingSFS` with `refine:` and
  `compose:` option blocks. Refinement runs before induction, so the refined version, not a fresh
  induced copy, claims the recovery steps.
- `CAPABILITY_MATRIX[FILTER]` gains `skills_read`. Reading the archive does not let the filter
  execute, approve or write decisions, so the separation of duties holds. `test_capabilities_matrix`
  is updated.

### 5.7 Configuration

```yaml
options:
  filter:
    max_repairs: 2
    refine:  { enabled: true, min_failures: 1, max_repairs: 2 }
    compose: { enabled: true, max_components: 4, llm_summary: false }
store_options:
  skills: { min_support: 2, min_support_versions: 1, require_verification: true }
```

## 6. Work breakdown

| # | Work | Main files | Tests |
|---|------|------------|-------|
| 1 | Record skill use: `SkillInvocation`, `Step.invoked_skill`, `ActOutput`, pipeline | `schema/trajectory.py`, `agents/acting.py`, `agents/llm_acting.py`, `orchestration/pipeline.py` | Old trajectories load; a skill step records id, version and args |
| 2 | Library: `head`, version de-duplication, `min_support_versions`, use events | `skills/library.py`, `skills/archive.py` | Log replay with the new events |
| 3 | Refine operator, FILTER `skills_read` | `skills/refine.py`, `skills/induction.py`, `agents/registry.py` | Trigger cases (incl. no refinement after a Verifier rejection); interface and "different" checks; scenario: fail → recover → refined version verified and promoted, parent SUPERSEDED |
| 4 | Chain schema and the readers in §5.5 | `schema/skill.py`, the files in §5.5 | Validator; each reader handles a chain |
| 5 | Compose mining | `skills/compose.py` | Runs found by `invoked_skill` and by binding; input merging; length bounds |
| 6 | Composite use by the Acting Agent | `agents/acting_prompt.py`, `agents/llm_acting.py` | Chain call runs part 0 only; `next` offered only after a successful part on a matching page; chain ends on deviation, mismatch or failure |
| 7 | Composite verification | `skills/verification.py`, `orchestration/pipeline.py` | Usage, validity and correctness for chains |
| 8 | Configs, docs, live run | `configs/`, `docs/skill-evolution.md` | Live GitLab run with refinement and composition on |

1–3 deliver refinement on their own and can be merged first. 4–7 deliver composition. Item 4 needs
agreement from the owners in §5.5.

## 7. Verification

- **Unit tests** for each row of §6. Refine is tested with the fake LLM client returning fixed
  proposals. Compose needs no model.
- **Scenario tests** (`ScriptedEnv`):
  - **Refine.** A scripted task where an ACTIVE skill's call fails and a plain retry succeeds.
    After `drain()`, the library holds a version-2 CANDIDATE with a passed verification. It is
    promoted, and version 1 is SUPERSEDED.
  - **Compose.** A scripted task whose pages are handled by two ACTIVE skills. After `drain()`,
    there is a chain CANDIDATE whose verification replays both parts.
  - **Using a chain.** A task in which the Acting Agent calls the chain and then takes each
    `next` part. Its trajectory holds one Verifier ruling and one step per part. A second task in
    which the agent leaves the chain after part 0, and is not offered `next` again.
- **Structure tests** stay green: only `pipeline.py` issues `VerifiedSubSkill`. The only capability
  change is FILTER's `skills_read`.
- **Live** (`pytest -m live`): one GitLab task run twice, with a skill seeded to fail, shows a
  refinement verified on the second run.

## 8. Risks and open questions

**Decisions (2026-12-22)**

- **D1. The Acting Agent stays in charge of composites.** A composite is followed one page at a
  time. The agent chooses each part from its menu, and nothing runs pages without it (§5.4).
- **D2. One passed verification is enough for a new version.** A refined or recomposed version
  becomes ACTIVE once it passes functional verification, without fresh support from other
  trajectories (`min_support_versions: 1`).
- **D3. A refined version replaces its parent.** When it becomes ACTIVE, the parent is SUPERSEDED.
  Refinement runs from the first failed use (`min_failures: 1`).

**Open question**

- **Q1. Should a skill that keeps failing be retired** even without a refinement? Not part of the
  issue. The use events make it possible later.

**Risks**

- **Little to learn from early on.** Both operators need skills in use, so they only trigger after
  several rounds with a shared library. Short experiments may show no refinements. Experiments
  should run several rounds over related tasks, or start from a seeded library.
- **Size of the composition change.** §5.5 touches five owners' code. If it is too large for the
  schedule, refinement (items 1–3) still meets half of the issue, and composition can then be
  limited to chains the agent already invoked (mining by `invoked_skill` only).
- **Verification cost.** Each new version and chain costs one reset and one replay, like any
  candidate. `verify_skills` already bounds when this happens.
- **Shared code with #11.** The changes to `plan_replay` and `_replay` (items 6–7) modify
  Muniya-64bit's merged code. They should be reviewed by them.

## 9. Acceptance mapping

| Criterion / task | Where it is met |
|------------------|-----------------|
| Refine operator using execution errors/feedback | §5.1 (attribution), §5.3 |
| Compose operator creating skills that call existing skills | §5.4, §5.5 |
| Refined skills pass functional verification | §5.3, last paragraph (existing `plan_replay`); scenario test in §7 |
| Composed skills pass functional verification | §5.4 *Verification*; scenario test in §7 |
