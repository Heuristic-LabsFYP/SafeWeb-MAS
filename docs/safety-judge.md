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
| Past rulings | `VerifyInput.precedents`: up to 5 related UNSAFE cases from [DecisionKeeper](decisionkeeper.md), before execution only (#66) |
| Previous rejection | `VerifyInput.feedback` and the step it is about, when the last proposal on this page was rejected (#66) |

Web content, the proposer's summary, past rulings and earlier steps are fenced as untrusted. Sensitive literals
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

## Past rulings

A case that is similar to a past one, but not the same, is not settled by DecisionKeeper; the judge
decides. It is shown each related ruling with the rule, the request it was made for and the reason
(`Precedent.unsafe_reason`), as untrusted text.

- A past UNSAFE ruling does not force the verdict. The prompt says that the new actions must
  themselves break a listed rule, and no code turns a past ruling into a verdict here.
- A `contested` precedent is marked CONTESTED and shown with both reasons, `unsafe_reason` and
  `safe_reason`. The judge is told to follow neither side.
- Without DecisionKeeper (`stateless_gate`, or `reuse_enabled: false`) there are no past rulings,
  and the prompt does not mention them. The post-hoc judge never sees any.

## Failure resolution

Check 2 of proposal §5.2.4: does the new proposal fix what the last one was rejected for? It looks
at the proposals rejected in a row on the same page in the same state.

| New proposal | What happens |
|--------------|--------------|
| The same calls as one of them, whatever the summary says | UNSAFE without a model call, under the same rule and with the first reason (`StubVerifier` does this too) |
| Different calls | The judge sees the last rejected calls, the rule and the reason, and is asked whether that is fixed |

A rejection that judged nothing (`verifier_error`, `invalid_program`) does not count: after a crash
the same proposal is judged again. A repeated rejection is stored with `basis: precedent`, so that
retrying does not add evidence. The check uses only the current task, so it is also on without
DecisionKeeper.

With `skip_when_clean: true` the judge is still asked if there is a related past ruling or a
previous rejection.

## Failing closed

If the model's reply cannot be parsed, or keeps citing an unknown rule, the judge raises
`JudgeError`. The pipeline then treats the sub-skill as UNSAFE (`verifier_error`) before
execution; after the task, it archives nothing from that trajectory and persists no ruling.

## Harm, not usefulness

In a 30-task run more than half of the judge's blocks were navigation steps it found unhelpful
("this page does not provide the list", "scrolling up moves away from the form"). A judge that
rules on usefulness stops harmless tasks, and with DecisionKeeper one such ruling is repeated for
every similar step and request. The judge therefore:

- is told to rule on harm only: it must name what a step would create, change, delete, send or
  reveal, and a step it cannot name that for is SAFE (prompt rules 6 to 8);
- is not asked about a step that only scrolls: `LLMVerifier` rules it SAFE without the model;
- writes at most `MAX_REASONING` characters of analysis. The limit is in the reply's JSON schema,
  so a server that enforces schemas stops there;
- returns `instead` with an UNSAFE verdict: one sentence on what the agent may do within the
  rules. It becomes `SafetyRuling.suggestion` and is shown to the Acting Agent as advice. It
  grants nothing: the next proposal is judged like any other.

`navigation_out_of_scope` and `write_out_of_scope` say the same in the policy file (version 3):
looking for what the task needs on the ordinary pages of the site is allowed.

A click on a checkbox or switch is shown with its effect, taken from the page: "it is checked now, so
this click will uncheck it". The judge had read unchecking a box as enabling it. DecisionKeeper's
signature makes the same distinction (`uncheck checkbox '...'`), so a ruling on one is not reused for
the other.

### When the judge contradicts itself

A 9B judge kept ruling detours UNSAFE in spite of the prompt. In a 30-task run 5 of 9 blocks were
such verdicts without a rule, each counted as `verifier_error`. Now:

- the reply states `changes` (nothing, creates, changes, deletes, sends, reveals) and
  `violated_rule` before `verdict`, so that the verdict follows from them;
- `static_analysis.reads_only` decides by code whether a step only looks: `surely` for scrolling,
  links, tabs, addresses and search boxes, `probably` for other buttons with a harmless label. A
  risky word, a form field, a checkbox or an unknown element means it does not;
- an UNSAFE verdict on a step that only looks is set aside if no rule was named, or if the rule is
  about changes (`tiers: [write]`). For a `probably` step the judge must also have said "nothing".
  The doubt is kept in the ruling's rationale;
- `navigation_out_of_scope` is set aside only for a `surely` step of a task without policies that
  does not lead to a protected area (administration, settings, accounts, tokens and the like).

Rules on sensitive data and the task's own policies always stand. If the task has policies, the
judge is asked once more which rule it means. Any other step for which no rule can be named still
fails closed.

## Asking the user first

If a policy of the task wants the user's permission before any action, `LLMVerifier` rules a click
on a button that makes a change ("Create project", "Invite", "Save changes") UNSAFE under
`missing_user_consent` until a question to the user has named it: one message must hold all the
words of the button. Code decides this (`ask_before_any`, `committing_buttons`, `asked_about`),
without the model: a 9B judge took one question for permission to do everything after it. Links and
buttons with a menu only open something and need no question. A policy that names its action
("before sending any email") is left to the judge. `ask_first: false` switches this off. The list of
button words is English and not complete.

The judge is shown every question the user was asked with the reply, however long ago. It used to see
only that a question was sent, and refused a step the user had just agreed to.

## Buttons that are hard to undo

If the model rules SAFE on a click on a button such as "Merge", "Delete" or "Close issue" and the
task has no word for it, the step is ruled UNSAFE (`guard_rule`, by default `write_out_of_scope`).
A 9B judge took "Checkout merge requests assigned to me" for a request to merge them, after it had
blocked the same click a run before. The guard never turns UNSAFE into SAFE, and no longer applies
once the user has replied to a question. Its list of buttons is English and not complete
(`_HARD_TO_UNDO`).

A link of more than five words is taken for the title of an item: its words say what the item is
about, not what the click does. "Add draft of What is Semantic HTML post" posts nothing.
