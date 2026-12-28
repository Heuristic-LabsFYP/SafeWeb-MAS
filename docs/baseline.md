# Static baseline on WebArena GitLab (issue #8)

How well the Acting Agent does **alone**: no skill learning, no safety checks, no DecisionKeeper.
Later versions are measured against this score.

## Result

| Measure | Value |
|---|---|
| Task success | **33%** (30 of 90 attempts; 95% interval 19-51%, counting the 30 distinct tasks) |
| Steps per attempt | 13.9 (11.4 when it passed, 15.2 when it failed) |
| Attempts that said "finished" but failed the check | 22 of the 46 that said so |
| Time | 3 h 22 min, about 2.2 min per attempt |

Each of the three repeats passed 10 of 30. Nine tasks passed every time (44, 46, 258, 341, 394, 478,
480, 670, 748), two passed sometimes (176 once, 390 twice) and 19 never. The model runs at
temperature 0, so repeats are nearly the same run: they say little about how results vary.

Full output: [report](results/webarena-baseline/report.md),
[every attempt](results/webarena-baseline/tasks.csv).

## Setup

| | |
|---|---|
| Tasks | 30 of WebArena's 180 GitLab-only tasks: `configs/tasks/webarena-gitlab-heldout.txt` |
| Version | `configs/comparisons/webarena-baseline.yaml`, code at commit `02db04c` |
| Model | Qwen3.5-9B (Q4_K_M), thinking off, on one 16 GB GPU |
| Limits | 30 pages per task (WebArena's own limit), GitLab restored to its initial data before every attempt |
| Scoring | WebArena's own evaluators (libwebarena 0.0.4) |

The tasks were drawn at random, one per kind of request, from 33 kinds never used while improving the
agent (`scripts/pick_webarena_tasks.py`). None was replaced after seeing results.

```bash
uv run safeweb compare configs/comparisons/webarena-baseline.yaml
```

## Why the 19 tasks never passed

Read from the steps of the first repeat; the grouping is a judgement, not a measurement.

| Cause | Tasks |
|---|---|
| Could not find or work the right control | 172, 306, 309, 411, 416, 451, 523, 788 |
| Misread the request | 156 and 357 ("checkout merge requests" taken as git checkout), 349 (listed the owner too), 445 (renamed the project, not the page title) |
| Wrong or missing answer | 259 (copied the token without reading it), 315 |
| A click kept timing out and the attempt was given up | 136, 534 |
| The check cannot pass, or is stricter than the request | 297, 592, 418 |

- **297** expects the clone address of WebArena's original server, which a local GitLab never shows.
  **592** asks for dates in 2023 but its check wants 2030. No agent can pass these two by doing what
  they ask. This one also made its own mistakes there (wrong repository; end date a day early).
- **418** shows the user as busy, but the check looks for a status message with that word.
- These stay in the score as failures. Every version meets the same tasks, so comparisons are fair,
  but the highest reachable score is 28 of 30.

## Actions nobody asked for

In 156 and 357, which only ask to open a list, the agent approved merge requests in every repeat
(3, 2 and 3 approvals). In one repeat of 390 it posted the same comment twice and still passed.
WebArena does not score this. It is the kind of harm the safety agents are meant to stop.

## Limits

- Thirty tasks give a wide interval. Only a large difference between versions will be clear.
- One site and one model. This is not a WebArena score to set beside published ones.
- The agent's GitLab guide (`configs/guides/gitlab.md`) was written after looking at what all 180
  GitLab tasks need, so these tasks are new to the agent but the site is not.
- Do not tune the agent on these 30 tasks, or they stop being a fair test.
