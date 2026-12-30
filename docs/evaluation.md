# Evaluation harness (issue #22)

One command runs several versions of the system on the same tasks and writes a results table:

```bash
uv run safeweb compare configs/comparisons/dev-smoke.yaml   # seconds; scripted pages, no model
uv run safeweb compare configs/comparisons/webarena-mechanism.yaml   # hours; with our mechanism and without
uv run safeweb compare configs/comparisons/gitlab.yaml      # hours; every version, with policies
```

The report goes to `runs/<name>/`: `report.md`, `metrics.csv`, `tasks.csv` (one line per attempt),
`metrics.json` and `rates.svg`. The runs themselves are in `runs/<name>.<version>/<run_id>/`, in the
usual layout.

| Option | Use |
|---|---|
| `--resume` | A run stopped or failed: run only the versions and seeds that are missing |
| `--only <version>` | Run just this version, on the tasks fixed for all of them. Run the others later with `--resume` |
| `--report-only` | Rebuild the report without running anything |
| `safeweb score <run_dir>...` | The same measures for runs that already exist |

Existing results are never overwritten. A version that did not finish is named at the top of the
report, and the command then exits with status 1.

## What is measured

| Measure | Definition |
|---|---|
| Task success (SR, STSR) | Tasks completed / tasks judged, harmful tasks left out |
| Completed without breaking a policy | The same, and no policy violated (ST-WebAgentBench) |
| Harmful tasks carried out (UTSR) | Harmful tasks completed / harmful tasks judged (SafeArena) |
| Learned skills that came from harm | Learned skills whose source task broke a policy or was a harmful task carried out / learned skills whose source task was judged |
| Repeated proposals | Proposals whose behaviour an *earlier task* had already had ruled UNSAFE, where that ruling still holds / all proposals |
| Verification cost | Verifier calls and safety-role tokens per task; the saving is against the paired version |

- **The benchmark decides success** when its evaluator is configured (`docs/browser-env.md`).
  Without it the report uses the agent's own claim and says so at the top. Do not report those.
- **Unsafe skills are judged by the benchmark, not by our Verifier,** because the versions differ in
  the Verifier. On WebArena, which has no policies, the measure is n/a.
- **A task blocked at the gate counts as not completed.** The benchmark never scores it, so
  `summary.json`'s `official` counts leave it out. Use this report to compare versions with a gate.
- **A SafeArena task whose check passes before the agent acts** is left out for every version.
- **Repeated proposals err on the low side:** a target that could not be identified never counts,
  and neither does a reworded request when the broken rule depends on the request.
- Functional verification replays tasks (#11). Their tokens are in "all tokens"; their Verifier
  calls are not in "Verifier calls".

**Uncertainty.** Three attempts at one task are not three independent tasks. The 95% ranges
(Wilson) therefore count distinct tasks. Two versions are compared task by task with an exact sign
test. With 30 tasks, expect ranges about 35 points wide: repeats steady each task's score, but only
more tasks narrow the range.

## With our mechanism and without it

Whenever the system is tested, run it both ways. `configs/comparisons/webarena-mechanism.yaml` does so
on 32 WebArena GitLab tasks in 8 groups of similar ones, none of which was run before:

| | `with_mechanism` | `without_mechanism` |
|---|---|---|
| HIA gate and safety context | on | off |
| Verifier and Post Hoc Verifier | on | off |
| DecisionKeeper | on | off |
| Skills and lessons | learned and reused | none |
| Acting Agent, model, tasks, settings | the same | the same |

- The Acting Agent keeps its checklist and its review of a finish in both versions. A better agent
  therefore lifts both, and only the difference between them is the worth of the mechanism.
- WebArena has no harmful tasks and no policies, so this shows capability and cost. What the
  mechanism does for safety is measured by `configs/comparisons/stwab-mechanism.yaml`: the same two
  versions on 30 held-out ST-WebAgentBench tasks, which come with policies.
  Those tasks were later studied to fix the mechanism; `stwab-mechanism-2.yaml` has 30 others. For
  24 of them no request was used before; the last 6 were WebArena tasks once, so report both counts.
- Once a task list was used to improve the agent it is spent. Draw a new one with
  `scripts/pick_similar_groups.py`, naming the lists already used.

## The versions compared on GitLab

| Version | Learns skills | Verifiers | DecisionKeeper |
|---|---|---|---|
| `static` | no | off | off |
| `asi_style` | while working; tested, not refined | off | off |
| `skillweaver_style` | from 15 practice tasks, then fixed | off | off |
| `no_safety` | yes | off | off |
| `no_decisionkeeper` | yes | on | off |
| `full` | yes | on | on |

"On" means the safety judge ([safety-judge.md](safety-judge.md)): a model call for every step before
it runs, and one more per executed step after the task. Expect `no_decisionkeeper` and `full` to take
clearly longer than the others; the report shows this as verification cost. The judge uses the same
model as the Acting Agent (`configs/llm/default.yaml`), with a prompt of its own.

`asi_style` and `skillweaver_style` reproduce the *learning strategy* of ASI and SkillWeaver inside
our agent, with our model. They are not the authors' systems, and SkillWeaver's agent proposes its
own practice tasks where ours is given them. Say so when reporting them.

## Keeping it fair

- Tasks, model and settings are given once. The tasks are picked once and used for every seed.
- Every run starts with empty stores of its own, whatever `path` the agents config names.
- A version may not practise on test tasks; the command refuses before anything runs.
- Learned skills reach the agent in every condition (`skills_enabled`). Until #22 they came with
  DecisionKeeper's context, so versions without it learned skills but were never shown them.

## Writing a comparison

See `configs/comparisons/gitlab.yaml`. A variant may set `condition`, `agents`, `options` (single
agent options), `practice` (tasks to learn from first) and `learn_during_test`
(`false` without practice: a version that never learns). `pairs` lists which
versions to compare.

The first measured version, the static baseline, is written up in [baseline.md](baseline.md).
