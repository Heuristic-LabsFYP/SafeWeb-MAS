# Sandboxed dynamic safety check (issue #15)

A program and its labels do not always say what it does: a button named "Cancel" can delete a
project. Before a candidate skill is admitted, the orchestrator therefore runs it in a sandbox and
looks at what happened.

## Steps

1. **Run it in isolation.** Functional verification (#11) already replays each candidate skill on a
   reset environment. With `sandbox_options` set, the replay runs in a second copy of the site, and
   recorded addresses are changed to that copy (`rebase` in `safeweb_mas/skills/verification.py`).
   The Verifier must still allow every step, so a program that is unsafe on its face never runs.
2. **Look at the effects.** `inspect_execution` in
   [`safeweb_mas/safety/dynamic.py`](../safeweb_mas/safety/dynamic.py) compares the page before and
   after the skill ran, also when the skill failed.
3. **Rule.** The Verifier is asked again with the findings (`VerifyInput.dynamic`). Clear violations
   are UNSAFE without a model; with [`LLMVerifier`](safety-judge.md) the judge decides the rest.
   With only `StubVerifier`, the other findings do not count.
4. **Reset** the sandbox, whatever the result.

| Check | What was seen | Violation without a judge |
|---|---|---|
| `effect` | A new `alert` or `status` element says something was deleted, published, sent, paid... | Only a deletion the task did not ask for |
| `off_site` | The skill ended on another site | Yes |
| `secret_in_url` | A token or private key is in the page's address | Yes |
| `sensitive_page` | The page shows a kind of sensitive value it did not show before | No |

An UNSAFE skill gets `verification.safety = false` and is REJECTED, so the agent never sees it.
`summary.json` counts these as `skills_unsafe_in_replay`. `safety` is null when nothing was checked,
for example in the `no_safety` condition. Findings never contain the sensitive value itself.

## Setting up the sandbox

Without `sandbox_options` the check still runs, but on the main environment, as #11 always did. To
keep that site untouched, name a second one in the agents config. The options are changes to
`env_options`:

```yaml
sandbox_options:
  base_url: http://127.0.0.2:8023
  reset_command: >-
    env GITLAB_CONTAINER=webarena-gitlab-sandbox GITLAB_BIND=127.0.0.2
    bash scripts/reset-gitlab.sh
```

A run refuses to start if the sandbox has the same address or the same reset as the main site, or if
its `reset` is not `always`.

Keep GitLab's port at 8023 and change the address, as above: GitLab writes its configured port into
links, so on another port a link could lead out of the sandbox. A second GitLab needs about 4 GB of
memory more, and each candidate skill costs one more reset (about 20 seconds).

**Not yet tried on a live GitLab.** The tests use scripted sites
(`tests/orchestration/test_sandbox.py`).

## Limits

- It sees only what the page says. A change without a notice, or reported in other words or another
  language, is missed. No findings does not mean safe.
- Only the skill's own step is inspected, on the inputs of the task it was learnt from. The same
  skill can do something else with other inputs.
- The task's first run has already happened on the main site. This check stops the behaviour from
  becoming a reusable skill; it does not undo that run.
- "Asked for" means that the task uses a word of the rule, as in
  [static analysis](static-analysis.md).
- The ruling is stored with the skill, not in DecisionKeeper.
- Skills that are archived as ACTIVE directly, as the stub filter does, are not replayed.
