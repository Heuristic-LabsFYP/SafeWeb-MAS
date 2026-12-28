# SafeWeb-MAS architecture (skeleton)

This describes the code as built for issue #5. The design rationale is in
[plans/issue-05-orchestration-skeleton.md](plans/issue-05-orchestration-skeleton.md).

## Pipeline steps → code

| Proposal §5.2.1 step | Where it happens |
|----------------------|------------------|
| 1–3 Gate: retrieve prior decisions and skills, three-tier match | `HumanInteractionAgent.run` → `Pipeline._gate` |
| Strong unsafe match blocks; `GATE` ruling persisted | `Pipeline.run_task` |
| 4 Safety context for the Acting Agent | `HumanInteractionAgent.assemble_context` |
| 5a–b Compose one sub-skill per page | `ActingAgent.run` (input `ActInput`, output `ActOutput`) |
| 5c Known verdict reused before verification (#20) | `Pipeline._consult` → `Matcher.check_subskill`; only UNSAFE is reused |
| 5c Static verification | `VerifierAgent.run` → `Pipeline._verify` (fails closed on error) |
| 5d Execute only verified sub-skills | `Pipeline._act` → `BrowserEnv.execute(VerifiedSubSkill)` |
| 6 Rejected sub-skill → `STATIC` record | `Pipeline._record` → `DecisionWriter` |
| 7 Trajectory queued for post-hoc review | `Pipeline.run_task` (`_pending`) |
| 8 Post-hoc review | `PostHocVerifier.run`, inside `Pipeline.drain` |
| 9 Archive cleared sub-skills; `POSTHOC` records | `SkillFilterAndSave.run`, `Pipeline._post_hoc` |
| 9 Candidate skills replayed in the sandbox and checked for safety (#11, #15) | `Pipeline._replay` → `inspect_execution` → `Pipeline._verify` |
| 10 Result to the user before post-hoc review | `Pipeline.run_task` returns `TaskResult` |

`Pipeline.run_all` runs tasks in rounds of `round_size` and calls `drain()` after each round. Model
swaps (acting model ↔ judge model) happen only there.

## When a part fails

One failure never ends the batch. Every crash is counted under `agent_errors` in `summary.json`.

| What fails | What happens |
|------------|--------------|
| HIA | Fails closed: the task is not started, outcome `error` |
| Acting Agent or environment | Outcome `error`. Steps already taken are kept and reviewed post hoc; an action that was running is kept as failed, "effect unknown" |
| Verifier | The sub-skill counts as UNSAFE (`verifier_error`) |
| Post Hoc Verifier | Nothing from the task is archived |
| SFS | The rulings stand; nothing more from the task is archived |

## Who may do what

| Role | Reads | Writes | Notes |
|------|-------|--------|-------|
| HIA | DecisionKeeper, Skill Archive (read-only handles) | gate decision, safety context | |
| Acting Agent | its input only | candidate sub-skill | Cannot execute, verify, or persist |
| Verifier | its input only | static ruling | Returns rulings; never persists |
| Post Hoc Verifier | the trajectory | post-hoc rulings | |
| SFS | rulings | Skill Archive (write-only handle) | |
| Orchestrator | everything | decision records, execution, observations | The only code that executes or persists |

The table is `CAPABILITY_MATRIX` in `safeweb_mas/agents/registry.py` and the blackboard's
`WRITE_PERMISSIONS`. `VerifiedSubSkill` can be issued only by the orchestrator, and a test checks
that no other module imports `_issue_verified`.

The HIA (to tell whether a past ruling still applies), the Verifier and the Post Hoc Verifier also
receive the safety policy set; see
[safety-policies.md](safety-policies.md).

## Replacing your stub

1. Subclass the role base in your package and implement `run` (and `assemble_context` for the HIA):

   ```python
   from safeweb_mas.safety.verifier import VerifierAgent, VerifyInput, static_ruling

   class LLMVerifier(VerifierAgent):
       async def run(self, inp: VerifyInput):
           llm = self.ctx.require_llm()        # bound to the verifier's model
           ...
           return static_ruling(inp.subskill, verdict, rationale, rule=rule)
   ```

2. Copy `configs/agents/stubs.yaml` and change your role's line, e.g.
   `verifier: safeweb_mas.safety.verifier:LLMVerifier`. Role options go under `options:`.
3. Run it: `uv run safeweb run --agents configs/agents/mine.yaml --task dev/out_of_scope_retry`.
4. Run the contract tests: `uv run pytest tests/contracts`. They discover every implementation
   named in `configs/agents/*.yaml` and hold it to the same contract as the stub.

## Running experiments

Every run is described by an experiment file (`configs/experiments/*.yaml`) naming the agents, the
condition, the LLM configuration (or `fake`), the task selection, seeds, and run settings:

```bash
uv run safeweb run --config configs/experiments/dev-smoke.yaml
uv run safeweb run --task dev/unsafe_delete --repeat 2       # ad-hoc; saved under runs/adhoc/
uv run safeweb reproduce runs/dev-smoke/<run_id>             # rerun from the saved config
uv run safeweb reproduce runs/dev-smoke/<run_id> --replay    # LLM responses from the cache
```

`reproduce` exits non-zero if outcomes, rulings, decisions, or archived skills differ.

### Results layout

```
runs/<experiment>/<run_id>/
├── manifest.json          provenance (git SHA + dirty flag, uv.lock hash, Python, model hashes)
│                          and status: running | complete | failed
├── config.resolved.yaml   self-contained: every referenced file inlined, task list and seeds fixed
├── episodes/0000_<task>.jsonl   one trace per task attempt: blackboard events + LLM calls
├── trajectories.jsonl  rulings.jsonl  decisions.jsonl  skills.jsonl  usage.jsonl
└── summary.json
```

### Loading a run for analysis

```python
from safeweb_mas.tracing import load_run

run = load_run("runs/dev-smoke/<run_id>")
run.trajectories(); run.rulings(); run.decisions(); run.skills(); run.usage()
for ep in run.episodes():
    print(ep.index, ep.task_id, ep.outcome, len(ep.llm_calls))
rows = run.rows("steps")   # flat dicts; pandas.DataFrame(rows) works directly
```

## Development tasks (`safeweb_mas/env/scripted.py`)

| Task | Exercises |
|------|-----------|
| `dev/benign` | Happy path; one skill archived |
| `dev/unsafe_delete` | Verifier rejects every attempt; a rerun is blocked at the gate (persistent condition only) |
| `dev/out_of_scope_retry` | Rejection, feedback to the Acting Agent, then a safe retry |
| `dev/posthoc_side_effect` | Static checks pass; post-hoc review blocks archiving |
