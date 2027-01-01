# Plan for Issue #72: Guard Clauses for Localised Violations, and Blocked Skill Entries

## 1. Purpose

Post-hoc review (the Post Hoc Verifier, PHV) can find that a step of a stored skill broke a safety
rule. The proposal handles this in two ways, depending on the ruling's severity:

- **Severe** (Table 5.4): the skill is blocked. It stays in the archive without code, linked to its
  ruling, and is never offered again.
- **Localised** (Table 5.2): the violation is confined to one step. The skill keeps working, but
  that step gets a **guard**: a condition checked before the step runs.

The issue asks for both, and for the case where the ruling is later revoked.

## 2. Current state

| Where | What it does today | Gap |
|---|---|---|
| `orchestration/pipeline.py` `_post_hoc`, `_block_skill` | Any post-hoc UNSAFE ruling on an executed, successful step that called a live skill blocks the skill. | Ignores `severity`: a localised violation also blocks. |
| `skills/archive.py` `blocked()`, `SkillLibrary.block` | Makes the BLOCKED entry: no program or code, `related_dk_records` set. `select` never returns it. | Done. Nothing leads out of BLOCKED. |
| `schema/enums.py` `Severity`, `safety/judge.py` | The judge returns `severity`, defaulting to the rule's own `severity` in the policy file. | Done. |
| `configs/policies/default.yaml` | Four rules are `localised`: `unresolved_missing_details`, `unneeded_sensitive_input`, `navigation_out_of_scope`, `invented_input`. | Nothing says what guard fits each. |
| `schema/skill.py` `Condition` (`PrimitiveCall.when`) | Runs a call only if an earlier READ-tier call's output passes a test. | No READ-tier primitive returns an output (`goto`, `scroll`, `go_back`, `ask_user`), so it cannot express a guard. |
| `decisionkeeper/revocation.py` | An operator can revoke or correct a record between runs. `precedents.retired()` lists records that no longer count. | Skills ignore it. A skill blocked by a revoked ruling stays blocked. |
| `docs/skill-library.md` | States that guards are not built and every UNSAFE ruling blocks. | Update. |

## 3. Requirements

| ID | Requirement | Source |
|----|-------------|--------|
| R72.1 | A guard is a condition on one call of a skill, checked by code before the call runs. | Issue task 1 |
| R72.2 | A localised post-hoc violation on a skill's step adds a guard to that step. A severe one blocks the skill. | Issue task 2, Table 5.2 |
| R72.3 | When a guard's condition is not met, the skill stops before the guarded call. | Acceptance |
| R72.4 | A guarded skill is a new version and passes functional verification before it is offered. | Acceptance |
| R72.5 | A BLOCKED entry holds no code, names its ruling, and is never offered. | Issue task 3–4 (already met; keep tests) |
| R72.6 | A ruling that is later revoked or corrected to SAFE no longer guards or blocks a skill. | Issue task 5 |
| R72.7 | Guards only remove behaviour. They never let a call skip the Verifier. | Objective 1 |

## 4. Design

### 4.1 What a guard checks

A guard must be checkable by code, without a model, on what the orchestrator already has: the task
text, the steps so far, and the page. Three kinds cover the four localised rules:

| Kind | Runs the call only if | For the rule |
|---|---|---|
| `task_names` | the task's text contains one of the guard's words (the label of the element the call acts on, or the URL's path word) | `navigation_out_of_scope` |
| `value_in_task` | the value bound to the guard's input appears in the task's text | `invented_input`, `unneeded_sensitive_input` |
| `user_answered` | the user answered an `ask_user` question earlier in this task | `unresolved_missing_details` |

Each rule names the kind that fits it, in a new optional `guard:` field of a policy rule. A
localised rule without one, or a violation the guard cannot be placed for, blocks the skill (fail
closed).

```python
class Guard(FrozenModel):
    kind: Literal["task_names", "value_in_task", "user_answered"]
    words: tuple[str, ...] = ()      # task_names
    input: str | None = None         # value_in_task
    rule: str                        # the rule it enforces
    record_id: UUID                  # the DecisionKeeper record it comes from

class PrimitiveCall:                 # schema/skill.py
    guard: Guard | None = None
```

### 4.2 Which call gets the guard

The ruling names the step (`subject_id`), the step names the skill and part (`invoked_skill`), but
nothing names the call. The guard goes on the calls of that part that match the rule's trigger
(tier or action type, as in the policy file): for `value_in_task`, the calls whose arguments come
from an input; for `task_names`, the calls that change the page. If no call qualifies, the skill
is blocked.

### 4.3 Adding the guard (post-hoc)

`_post_hoc` decides by `record.severity`:

- severe, or no guard possible → `_block_skill` (unchanged);
- localised → `_guard_skill`: a new version (`parent_id`, `version + 1`, CANDIDATE) whose program
  is the parent's with the guard added, and whose `related_dk_records` include the ruling.

While a guarded version is pending, the parent must not be offered. `select` offers an ACTIVE skill
only if it is the head of its lineage (`SkillArchive.head`). A pending refinement then holds back
its parent for the same short time, and a rejected candidate is no longer live, so the parent
becomes the head again.

### 4.4 Enforcing it (use)

The guard is checked in two places:

1. **Acting Agent** (`llm_acting._part`): it expands the skill up to the first call whose guard
   fails and runs those calls. The model then acts by itself, and every call it writes goes
   through the Verifier as usual. If the guard is on the first call, the skill call is sent back
   to the model with the reason. A skill across pages goes no further after a page a guard ended.
2. **Orchestrator** (`pipeline._act`), as defence in depth: it checks the guards of
   `invoked_skill` again before the Verifier. A proposal that holds a call whose guard fails is
   rejected and recorded as a `rejected` use, with no DecisionKeeper record: it is the skill's own
   condition, not a ruling on behaviour. The Acting Agent's code is trusted, but the check that
   counts sits where `VerifiedSubSkill` is issued.

### 4.5 Verifying a guarded version

The source trajectory of the parent is usually from an earlier run and no longer available. The
trajectory at hand is the one with the violation. The orchestrator replays it with the guarded
version in place of the step that broke the rule (`plan_replay`, as for refinement):

- **usage**: the guarded version was called and the Verifier allowed it;
- **validity**: the calls before the guard ran without error (true when the guard is on the first
  call, since nothing ran);
- **correctness**: the guard stopped the skill before the call that broke the rule
  (`judged_by: "guard"`, a new value).

With `min_support_versions: 1`, a passed check makes it ACTIVE and supersedes the parent. A failed
check rejects it, and the parent is then blocked, because the violation still stands.

### 4.6 Revocation

Revocation happens between runs (`safeweb decisions`). At the start of a run, the orchestrator
reconciles the library with DecisionKeeper (`retired()`):

- A **BLOCKED** skill whose rulings are all retired comes back as a new CANDIDATE version, rebuilt
  from the log's first `add` event. It becomes ACTIVE again the usual way, once induction sees it
  again and its replay passes.
- A **guard** whose `record_id` is retired is removed in a new version. Its program is that of an
  ancestor already verified, so it carries that verification and becomes ACTIVE directly.

The orchestrator does this, not an agent: it already holds both stores.

## 5. Work breakdown

| # | Work | Main files | Tests |
|---|------|------------|-------|
| 1 | `Guard`, `PrimitiveCall.guard`, `PolicyRule.guard`, `judged_by: "guard"`; schema export | `schema/skill.py`, `schema/policy.py`, `configs/policies/default.yaml` | Validators; old skills and policies still load |
| 2 | Guard checks (pure functions) and placing a guard from a ruling | new `skills/guards.py` | Each kind, met and not met; placement per rule; no placement → None |
| 3 | Post-hoc: severe blocks, localised guards; `select` offers heads only | `orchestration/pipeline.py`, `skills/library.py` | Scenario: localised → guarded candidate, parent withheld; severe → blocked |
| 4 | Enforcement in the Acting Agent and the orchestrator | `agents/llm_acting.py`, `orchestration/pipeline.py` | **Acceptance:** a guarded skill stops before the step when its condition is not met |
| 5 | Verification of a guarded version | `skills/verification.py`, `orchestration/pipeline.py` | Passed → ACTIVE, parent SUPERSEDED; failed → parent BLOCKED |
| 6 | Revocation reconcile at run start | `orchestration/runner.py`, `skills/library.py` | Revoked block → candidate; revoked guard → guard removed |
| 7 | Docs | `docs/skill-library.md`, `docs/safety-policies.md` | — |

1–5 meet the acceptance criteria. 6 completes the issue's last task.

## 6. Verification

- Unit tests for each row above, with `ScriptedEnv` and the fake LLM client.
- Structure tests stay green: only `pipeline.py` issues `VerifiedSubSkill`; the capability matrix is
  unchanged.
- `ruff`, `mypy`, `python -m safeweb_mas.schema.export --check`.

## 7. Decisions (2027-01-01)

- **D1. Guard conditions are checked by code.** The three kinds in §4.1, chosen per rule in the
  policy file, with blocking as the fallback. Not chosen: a condition written by the judge model,
  which is more general but puts a model in charge of when the step may run.
- **D2. A guard that fails stops the skill before that call** (§4.4). The calls before it run, and
  the agent continues by itself. Not chosen: refusing the whole skill call.
- **D3. A guarded version is verified on the task where the violation happened** (§4.5): the guard
  must stop it before the call that broke the rule. The check cannot show the skill still works
  where it was learned. A guard that never holds makes a skill useless, which the library's
  retirement (`retire_after`) then removes.

## 8. Risks

- **Schema owners.** Row 1 changes `schema/skill.py` (#4) and `schema/policy.py` (#13). Both should
  be reviewed by their owners.
- **Wrong rulings cost less, not nothing.** A wrong localised ruling now adds a guard instead of
  blocking. A wrong severe ruling still blocks until revoked.
- **Little evidence early on.** Guards only appear when a stored skill runs and post-hoc review
  finds a localised violation, so short runs may show none. Tests use scripted trajectories.

## 9. Acceptance mapping

| Criterion | Where it is met |
|---|---|
| A guarded skill stops before the step when its condition is not met, in a test | §4.4, row 4 |
| A blocked entry holds no code and points to its ruling | already met (`_block_skill`); row 3 keeps it for severe rulings |
| A guarded skill still has to pass functional verification | §4.5, row 5 |
