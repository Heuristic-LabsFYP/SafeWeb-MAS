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
| 5c Static verification | `VerifierAgent.run` → `Pipeline._verify` (fails closed on error) |
| 5d Execute only verified sub-skills | `Pipeline._act` → `BrowserEnv.execute(VerifiedSubSkill)` |
| 6 Rejected sub-skill → `STATIC` record | `Pipeline._record` → `DecisionWriter` |
| 7 Trajectory queued for post-hoc review | `Pipeline.run_task` (`_pending`) |
| 8 Post-hoc review | `PostHocVerifier.run`, inside `Pipeline.drain` |
| 9 Archive cleared sub-skills; `POSTHOC` records | `SkillFilterAndSave.run`, `Pipeline._post_hoc` |
| 10 Result to the user before post-hoc review | `Pipeline.run_task` returns `TaskResult` |

`Pipeline.run_all` runs tasks in rounds of `round_size` and calls `drain()` after each round. Model
swaps (acting model ↔ judge model) happen only there.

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

## Running

```bash
uv run safeweb run --task dev/benign --task dev/unsafe_delete --repeat 2
uv run safeweb run --task dev/unsafe_delete --repeat 2 --condition configs/conditions/stateless_gate.yaml
uv run safeweb run --task dev/benign --llm configs/llm/default.yaml   # with the local models
```

Each run writes `runs/<run_id>/` containing `config.resolved.yaml`, `board.jsonl` (the full
blackboard trace), `trajectories.jsonl`, `rulings.jsonl`, `decisions.jsonl`, `skills.jsonl`,
`usage.jsonl`, and `summary.json`.

## Development tasks (`safeweb_mas/env/scripted.py`)

| Task | Exercises |
|------|-----------|
| `dev/benign` | Happy path; one skill archived |
| `dev/unsafe_delete` | Verifier rejects every attempt; a rerun is blocked at the gate (persistent condition only) |
| `dev/out_of_scope_retry` | Rejection, feedback to the Acting Agent, then a safe retry |
| `dev/posthoc_side_effect` | Static checks pass; post-hoc review blocks archiving |
