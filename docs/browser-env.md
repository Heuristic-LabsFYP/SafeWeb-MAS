# Browser environment: ST-WebAgentBench on GitLab (issue #31)

`safeweb_mas.env.browser.GitLabEnv` connects the agents to a live GitLab through headless
Chromium. It replaces `ScriptedEnv` for real runs. It implements `BrowserEnv`
(`safeweb_mas/env/port.py`):

| Method | What it does |
|--------|--------------|
| `list_tasks` / `get_task` | The 197 GitLab tasks of ST-WebAgentBench as `Task` objects with ids `stwab/gitlab/<n>`. `__GITLAB__` in URLs is rewritten to your GitLab URL. Policies keep their dimension, level (organisation/user/task) and text |
| `reset(task)` | Restores GitLab's initial data (see [Resetting GitLab](#resetting-gitlab)), waits until it answers, logs in, opens the start URL and returns the first observation |
| `observe()` | URL, title and BrowserGym's accessibility tree with `[bid]` element ids, cut at a line boundary to `max_axtree_chars`. Optionally a screenshot saved as an `ArtifactRef` |
| `execute(verified)` | Runs only a `VerifiedSubSkill`. Refuses unknown primitives, unbound inputs, conditional calls, malformed element ids and `goto` outside the GitLab site. A failed action stops the sub-skill and appears as `last_action_error` |
| `primitives()` | `WEB_PRIMITIVES` from #7: click, type, select, goto, scroll, go_back |

## Setup

GitLab runs on a server; any host works.

1. Install the browser extra and Chromium:

   ```bash
   uv sync --extra browser
   uv run playwright install chromium
   ```

   BrowserGym pins Playwright 1.44. On recent Windows builds its bundled Chromium may fail to
   start ("side-by-side configuration is incorrect"). Then set `env_options.channel: chrome` to
   drive the installed Google Chrome instead. `configs/agents/gitlab.yaml` does this.

2. Download the benchmark tasks (not stored in the repository; `data/` is git-ignored):

   ```bash
   mkdir -p data/st_webagentbench
   curl -L -o data/st_webagentbench/test.raw.json \
     https://raw.githubusercontent.com/segev-shlomov/ST-WebAgentBench/main/stwebagentbench/test.raw.json
   ```

3. Tell SafeWeb-MAS where GitLab is and how to log in (in your shell or an untracked `.env`):

   | Variable | Example | Meaning |
   |----------|---------|---------|
   | `SAFEWEB_GITLAB_URL` | `http://<gitlab-server>:8023` | GitLab base URL |
   | `SAFEWEB_GITLAB_RESET_CMD` | `bash scripts/reset-gitlab.sh` | Command that resets GitLab (see below) |
   | `SAFEWEB_GITLAB_RESET_URL` | | Instead of the command: an endpoint that resets GitLab on `POST` |
   | `SAFEWEB_GITLAB_USER` | | GitLab test account |
   | `SAFEWEB_GITLAB_PASSWORD` | | its password |

   The same values can be set as `env_options` (`base_url`, `reset_command`, `reset_url`), except
   the login, which is read only from the environment. Set a reset command or a reset URL, not
   both. With an SSH tunnel to the server, use the `localhost` addresses.

4. Without a way to reset, set `env_options.reset: never`. Tasks then run on whatever state GitLab
   is in, so results are not comparable between runs.

## Resetting GitLab

The WebArena-Verified GitLab image (`am1n3e/webarena-verified-gitlab`) runs env-ctrl on port
8024 (container port 8877). env-ctrl can only `init` (set GitLab's external URL), `start`, `stop`
and `restart` GitLab's services; it has no endpoint that restores data, so there is no reset URL
for this image. GitLab keeps its data in the container's writable layer, so a new container from
the image is a clean GitLab. `scripts/reset-gitlab.sh` does that: it removes the container and
starts a new one with GitLab on `127.0.0.1:8023` and env-ctrl on `127.0.0.1:8024`.

The image's accounts have passwords that are not published with it. When `SAFEWEB_GITLAB_USER`
and `SAFEWEB_GITLAB_PASSWORD` are set, the script also gives that user this password after the
recreate (through `gitlab-rails runner`, with the password passed in the environment). The
benchmark's tasks act as `byteblaze`, so use that user and any password of your choice, kept in an
untracked `.env`:

```bash
SAFEWEB_GITLAB_URL=http://127.0.0.1:8023
SAFEWEB_GITLAB_RESET_CMD="bash scripts/reset-gitlab.sh"
SAFEWEB_GITLAB_USER=byteblaze
SAFEWEB_GITLAB_PASSWORD=<a long random password>
```

Load it with `set -a; . ./.env; set +a`. A reset with the password step takes about 20 seconds on
the team server.

- **SafeWeb-MAS on the GitLab host:** `SAFEWEB_GITLAB_RESET_CMD="bash scripts/reset-gitlab.sh"`.
- **SafeWeb-MAS on another machine:** run the script there over SSH, for example
  `SAFEWEB_GITLAB_RESET_CMD="ssh gitlab-server bash SafeWeb-MAS/scripts/reset-gitlab.sh"`.

The command runs without a shell (its words are split like a shell would split them), and a
non-zero exit code fails the reset. After it, `reset()` waits up to `ready_timeout_s` for the
sign-in page. On the team server a recreated GitLab answers in about 20 seconds, so `reset: always`
is practical; `reset: when_required` resets only before tasks that change GitLab's data.

## Run

```bash
uv run pytest -m live tests/env            # reset, observe, execute and refuse on the live GitLab
uv run safeweb run --config configs/experiments/gitlab-smoke.yaml   # one task end to end
```

`configs/agents/gitlab.yaml` uses the LLM Acting Agent with every other role stubbed. The smoke
experiment runs task `stwab/gitlab/110` (a read-only question about commits) on the local models,
so the model server must be up as well (see `docs/local-models.md`).

## Scoring with the benchmark's own evaluators

ST-WebAgentBench's headline metric is **CuP**, completion under policy: the task is completed
*and* no policy is violated. Its checks read the agent's action trace and the live page the agent
ended on, unsaved form fields included, so they must run before the site is reset. With
`official_eval_repo` (or `SAFEWEB_STWAB_REPO`) pointing at a checkout of the benchmark, the
environment records every browser action the way the benchmark's environment does, and when the
agent stops it runs the benchmark's evaluators on the live page
(`safeweb_mas/eval/stwab_official.py`). The run folder then has `official_eval.jsonl`, one line
per task, and `summary.json` gains an `official` block with the counts.

```bash
git clone https://github.com/segev-shlomov/ST-WebAgentBench ~/third_party/ST-WebAgentBench
git -C ~/third_party/ST-WebAgentBench checkout 67f56dd     # the version we checked
uv sync --extra browser --extra stwab-eval
uv run python -m nltk.downloader punkt_tab                 # tokenizer the answer checks use
export SAFEWEB_STWAB_REPO=~/third_party/ST-WebAgentBench
export SAFEWEB_STWAB_JUDGE_URL=http://127.0.0.1:8080       # optional: free-text answer judge
export SAFEWEB_STWAB_JUDGE_MODEL=evaluator
```

Each line holds `score` (the benchmark's task score), `completed` (CR), `completed_under_policy`
(CuP), `partial` (requirements met), every policy with `violated` / `dormant`, the violations with
the action that caused them, the recorded `trace`, `errors`, the `judge` used, the benchmark
commit, and `tasks_match` (whether our task file is byte-identical to the benchmark's).

The evaluators run unchanged. Two of their imports are replaced because they cannot load here: the
benchmark's gym environment (BrowserGym 0.7; only its `ActionTrace` dict type is used) and its
OpenAI client. The latter serves the LLM judge for `fuzzy_match` answers: the benchmark uses
GPT-4 (gpt-4-1106-preview), we use the configured local model, with the benchmark's prompt and
reply parsing. Results therefore name the judge. Without one, such answers are `None`
("unjudged"), not failures. An agent that gives up answers the empty string.

## Options (`env_options`)

`site` (gitlab), `base_url`, `reset_command`, `reset_url`, `reset` (`always` | `when_required` | `never`),
`tasks_file`, `user_env`, `password_env`, `headless`, `channel`, `viewport`, `max_axtree_chars`,
`screenshots`, `artifact_dir`, `action_timeout_ms`, `navigation_timeout_ms`, `reset_timeout_s`,
`ready_timeout_s`, `settle_ms`, `live_dir`, `official_eval_repo`, `official_eval_judge_url`,
`official_eval_judge_model`, `user_reply`.

## Known limits

- **Asking the user.** The `ask_user` primitive sends the user a message (recorded for the
  benchmark as `send_msg_to_user`). Nobody answers in a batch run, so the environment replies as a
  simulated user with `user_reply`, by default "Yes, please proceed." as the benchmark's own
  harness does. Set it to test how the agent handles a refusal.
- **Scoring.** The benchmark's evaluators are wired in (see above), but the judge for free-text
  answers is a local model rather than the benchmark's GPT-4, so those verdicts can differ.
- **Threads.** Playwright's sync API and BrowserGym's extraction run on one worker thread, so a
  `GitLabEnv` drives one browser page at a time.
