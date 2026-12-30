# Watching runs live

`safeweb view` is a small web page that shows a GitLab run as it happens:

- **Left:** what the agent's browser shows. Before each action, the target element is outlined in
  red (a dot marks a click), and the caption says what is about to happen, for example
  `type "author:kilian" into [146] + Enter`. A strip of frames below lets you step back through
  the task.
- **Right:** what the agents did, in order: the Acting Agent's thoughts, plans and proposed
  calls; proposals rejected as invalid and what was wrong; static and post-hoc safety rulings;
  browser actions and errors; the GitLab reset; and the final outcome and answer.

It follows the newest task by default; untick **follow newest** or pick a task from the list to
look at an earlier one.

## Turn on the live record

The viewer reads a record that `GitLabEnv` writes only when asked. Set a folder before the run:

```bash
export SAFEWEB_LIVE_DIR=runs/live        # or env_options.live_dir in the agents config
uv run safeweb run --config configs/experiments/gitlab-smoke.yaml
```

Each task gets a folder `runs/live/<time>-<task>/` with `live.jsonl` and PNG frames (about
50-150 KB each, two per action). The record does not change what the agents observe. The login
is not recorded; text the agent types is.

## Open the viewer

```bash
uv run safeweb view --live runs/live --runs runs      # http://127.0.0.1:8090/
```

When the run is on a server, start the viewer there and forward the port from your machine:

```bash
ssh -N -L 8090:127.0.0.1:8090 <server>
```

Then open <http://localhost:8090/>. The viewer listens on 127.0.0.1 only. It reads the run's files
and writes nothing but your replies to the agent's questions (see below).

## Results

The numbers above the panels cover every recorded task: finished, completed, completed with no
violation, requirements met, policy checks violated, and questions asked. **Results of all tasks**
lists each task with its score, the agent's final answer and every violated policy; click one to
open it. Scores appear only when the run is scored with the benchmark's own evaluators
([browser-env.md](browser-env.md)). To show how many tasks a batch has, its script can write
`runs/live/batch.json`: `{"total": 30, "started": "<ISO time>"}`.

## Agents

The row above the panels shows the state of each agent in the task on screen: working (and for how
long), waiting, done, not used, blocked the task, or stopped. The state comes from the episode log,
where every hand-over between agents is written as it happens. Click an agent for its details:

| Agent | Details |
|---|---|
| HIA gate | its decision and why, skills and lessons shown now, past unsafe rulings passed on |
| Acting Agent | latest thought, checklist with what is proven, notes, check of its own finish, invalid replies |
| Verifier | steps checked, safe and unsafe, taken from memory, every step it stopped and why |
| Browser | steps run, errors, the page it is on |
| DecisionKeeper | rulings saved, unsafe ones, past rulings reused |
| Post Hoc Verifier | steps reviewed and each ruling |
| Skill Filter and Save | skills found, modified and tested, or why nothing was saved |

For agents that use a model, it also shows the model, calls, time and tokens. The details follow
the working agent until you click one.

## Skills

The timeline shows, for each task, the learned skills offered to the agent, every call of a skill
and how it went, and what was saved afterwards: a new skill, a modified one, or none. The
**Skills** tab starts with what the task on screen reused, saved and modified. Below are all
skills of the run, with filters for reused, modified and no longer used ones, and the lessons.
Each skill has its steps, test result, every use with the reason if it failed, and its history.
A skill that takes several pages counts as one use. This list comes from the run's library file
(`skills.dat`) if there is one below `--runs`, otherwise from the episode logs, which do not know
about retired skills and lessons. "Not ready yet" means the skill is saved but not
offered to the agent: it must pass its test and be learned from enough tasks first
(`min_support`, [skill-library.md](skill-library.md)).

## Answering the agent's questions

The agent asks the user with `ask_user` before it changes something, when a detail is missing, or
when a policy contradicts the request. By default (`user_reply_mode: auto`) the environment
answers at once with `user_reply` ("Yes, please proceed.", the reply ST-WebAgentBench's own
harness gives). Keep it that way for benchmark scores.

To answer yourself, run with the viewer mode and a live record:

```bash
export SAFEWEB_LIVE_DIR=$HOME/SafeWeb-MAS/runs/live
export SAFEWEB_USER_REPLY_MODE=viewer     # or env_options: { user_reply_mode: viewer }
```

When the agent asks, the viewer shows "The agent needs your answer" across the top, whichever task
is open, with ready-made answers, a reply box and the time left. The agent waits for your answer for `user_reply_timeout_s` (default 300 s), then
gets the automatic reply. The timeline shows each question and whether a person or the automatic
reply answered it. Replies are saved as `replies/<question id>.json` in the task's live folder; the
viewer accepts only JSON posts, and only for a question that is still waiting.
