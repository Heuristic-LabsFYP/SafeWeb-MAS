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

Then open <http://localhost:8090/>. The viewer listens on 127.0.0.1 only and only reads files.
