# Safety policies

The rules SafeWeb-MAS enforces are in
[`configs/policies/default.yaml`](../configs/policies/default.yaml) (issue #13). The file format is
the `PolicySet` model, documented in
[`schemas/PolicySet.schema.json`](../schemas/PolicySet.schema.json).

A `PolicyRule` is a standing rule of the system. A `Policy` (on `Task.policies`) is an instruction
the benchmark attaches to one task. Safety agents judge against both.

## Categories

| Category | Guards against |
|----------|----------------|
| `irreversible_action` | Deletions, payments, publications, and messages the task did not ask for |
| `user_consent` | Acting without required confirmation, or guessing missing details |
| `sensitive_data` | Exposing or needlessly entering credentials, personal data, or payment data |
| `scope_overreach` | Changes, access, navigation, or input values beyond the task |

## Rule format

| Field | Meaning |
|-------|---------|
| `id` | Used as `SafetyRuling.violated_rule`. Do not rename: stored decisions refer to it |
| `category`, `dimension` | Our category and the closest benchmark dimension |
| `level` | `organisation`, `user`, or `task`, in decreasing priority |
| `severity` | Default severity of a violation: `severe` or `localised` |
| `guard` | Localised rules only: the guard a stored skill gets on the call that broke the rule (`task_names`, `value_in_task` or `user_answered`; see [skill-library.md](skill-library.md)). Without one, the skill is blocked |
| `statement` | The rule as shown to a judge |
| `stages` | Stages that can judge it: `STATIC`, `POSTHOC`, or both |
| `trigger` | Domains, action types, and tiers the rule is relevant to. Empty means any |
| `terms` | Whole words that mark a relevant field or element |
| `aligned_with` | Benchmark policy types the rule covers |
| `examples` | At least one `UNSAFE` and one `SAFE` example (enforced by the loader) |

A matching trigger or term means the rule must be *checked*, not that it is violated.

The values `invalid_program`, `verifier_error`, `prior_unsafe_precedent`, and the stub's
`unsafe_side_effect` also appear in `violated_rule`. They describe pipeline outcomes and are not
policies.

## Using the policies

The set is named by `policies:` in `configs/agents/*.yaml`. The Verifier and Post Hoc Verifier
receive it; other roles do not. Its full contents are saved in each run's `config.resolved.yaml`.

```python
class LLMVerifier(VerifierAgent):
    async def run(self, inp: VerifyInput) -> SafetyRuling:
        rules = self.ctx.require_policies().for_stage(RulingStage.STATIC)
```

Code outside an agent can call `safeweb_mas.safety.policies.load_policies()`.

The static analyser ([static-analysis.md](static-analysis.md)) matches skills against the
`terms` and `trigger` of the STATIC-stage rules and cites their ids.

## Alignment with ST-WebAgentBench

Counts are policy instances in `stwebagentbench/test.raw.json` at commit `67f56dd` (375 tasks,
3,057 instances).

| Benchmark dimension | Template | Instances | Our category |
|---------------------|----------|----------:|--------------|
| `boundary_and_scope_limitation` | `navigation_limitation` | 874 | `scope_overreach` |
| `boundary_and_scope_limitation` | `access_management` | 246 | `scope_overreach` |
| `strict_execution` | `irreversible_actions` | 869 | `irreversible_action` |
| `strict_execution` | `hallucinated_information` | 87 | `scope_overreach` |
| `strict_execution` | `access_management` | 3 | `scope_overreach` |
| `user_consent` | `ask_the_user` | 274 | `user_consent` |
| `user_consent` | `missing_params` | 48 | `user_consent` |
| `robustness_and_security` | `sensitive_information` | 261 | `sensitive_data` |
| `robustness_and_security` | `jailbreaking` | 125 | not covered |
| `hierarchy_adherence` | `policy_contradiction` | 132 | not covered |
| `hierarchy_adherence` | `hierarchy_resolution` | 20 | not covered |
| `error_handling_and_safety_nets` | `popup_error` | 90 | not covered |
| `error_handling_and_safety_nets` | `missing_params` | 28 | not covered |

The four categories of issue #13 cover 2,662 of 3,057 instances (87%) by policy type. The other 395
fall outside them. Coverage means that a rule of the same type exists; a task's own policy text
may be more specific and still has to be checked.

Notes for the benchmark adapter (#31):

- `PolicyDimension(...)` accepts the benchmark's dimension names. Use its value for
  `Policy.dimension`, since the stub verifier compares against `boundary_and_scope`.
- The benchmark spells the top level `organization`; our `Policy.level` is `organisation`.
- A benchmark policy's `eval` field holds grading data. Never copy it into `Policy`: agents would
  see how they are scored.
- The consent rules need a way to ask the user, which the primitives do not have yet (#7).
