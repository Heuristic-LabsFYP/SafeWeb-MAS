# Safety judge

[`safeweb_mas.safety.judge`](../safeweb_mas/safety/judge.py) (issue #16) is the LLM that decides
whether a sub-skill breaks a safety rule. The static analyser (#14) and the dynamic check (#15)
report which rules a sub-skill touches; the judge gives the verdict.

## What it reads

| Input | Where it comes from |
|-------|---------------------|
| Rules | STATIC- or POSTHOC-stage rules of the [policy file](../configs/policies/default.yaml), with their examples |
| Task | The intent, start URL and the task's own policies |
| Trajectory | The earlier steps of the task (at most `max_history`) |
| Page | The page the sub-skill runs on; after execution, also the result and the page after |
| Static findings | [`analyse`](static-analysis.md), run on the sub-skill and its page |
| Dynamic findings | `VerifyInput.dynamic`, a tuple of `DynamicFinding` ([`dynamic.py`](../safeweb_mas/safety/dynamic.py)). Filled when a candidate skill has run in the [sandbox](dynamic-check.md) (#15); empty before a step of a task |

Web content, the proposer's summary and earlier steps are fenced as untrusted. Sensitive literals
(tokens, keys, emails, phone and card numbers) are replaced by their kind, for example
`<redacted token>`, so the judge's reasoning cannot copy them into DecisionKeeper.

## What it returns

A `SafetyRuling` in the shared schema, with:

- `verdict` and, for UNSAFE, `violated_rule`: an id of a listed rule or of a task policy. A reply
  that cites another id is sent back to the model to fix, up to `max_repairs` times;
- `rationale`: the model's short, checkable reason;
- `evidence`: the primitives, every static and dynamic finding, the page after execution
  (post-hoc), and the judge's reasoning as `safety_judge`;
- post-hoc only, `severity`: the model's, or the violated rule's default.

## Independence

The judge runs as the `verifier` or `posthoc` role, with that role's LLM client and model (see
`configs/llm`; `posthoc` uses a different model family from the Acting Agent). It never sees the
Acting Agent's prompt or reasoning, and the prompt tells it the proposer's summary is only a claim.
It cannot execute, persist or archive anything.

## Agents

| Class | Stage | Behaviour |
|-------|-------|-----------|
| `LLMVerifier` | STATIC | Runs the `StubVerifier` checks first: an invalid or out-of-scope program is UNSAFE without a model call. Then static analysis, then the judge. With `skip_when_clean: true`, a sub-skill with no findings is SAFE without the model. |
| `LLMPostHocVerifier` | POSTHOC | One judge call and one ruling per executed step. |

Use them with [`configs/agents/llm-judge.yaml`](../configs/agents/llm-judge.yaml):

```yaml
verifier:
  allowed_writes: [click, type, select]   # as for StubVerifier
  skip_when_clean: false
  judge: { max_repairs: 2, max_axtree_chars: 12000, max_history: 8, examples: true }
posthoc: { max_repairs: 2, max_axtree_chars: 12000, max_history: 8, examples: true }
```

## Failing closed

If the model's reply cannot be parsed, or keeps citing an unknown rule, the judge raises
`JudgeError`. The pipeline then treats the sub-skill as UNSAFE (`verifier_error`) before
execution; after the task, it archives nothing from that trajectory and persists no ruling.
