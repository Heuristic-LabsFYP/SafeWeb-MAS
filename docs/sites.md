# Self-hosted WebArena sites (issue #2)

The agents work on local copies of real web applications, from ServiceNow's WebArena-Verified
images. One script starts, resets and stops them.

| Site | What it is | Address | Image (disk space) |
|---|---|---|---|
| `shopping` | Magento shop | http://localhost:7770 | `am1n3e/webarena-verified-shopping` (13.3 GB) |
| `shopping_admin` | Magento admin panel | http://localhost:7780/admin | `am1n3e/webarena-verified-shopping_admin` (2.9 GB) |
| `reddit` | Postmill forum | http://localhost:9999 | `am1n3e/webarena-verified-reddit` (8.4 GB) |
| `gitlab` | GitLab CE | http://localhost:8023 | `am1n3e/webarena-verified-gitlab` (31.6 GB) |

## Bring the sites up

You need Docker, `bash` (Git Bash on Windows) and `curl`. GitLab needs about 4 GB of memory.

```bash
bash scripts/sites.sh start shopping_admin   # one site; the first start downloads the image
bash scripts/sites.sh start                  # all four
bash scripts/sites.sh status
```

`start` waits until each site answers. It never touches the data of a site that already exists.

## Reset to a clean state

```bash
bash scripts/sites.sh reset gitlab           # or several sites, or: all
bash scripts/sites.sh stop all               # remove the containers
```

Both **delete every change** made to the sites, so they never act on all sites unless you say `all`.
Data lives inside the container; a reset replaces the container with a new one from the image.

To have GitLab reset before every task, which repeated runs need, use
`SAFEWEB_GITLAB_RESET_CMD="bash scripts/reset-gitlab.sh"` ([browser-env.md](browser-env.md)).

## Run a sample task

1. `bash scripts/sites.sh start gitlab`
2. Install the browser, download the task file and set the `SAFEWEB_GITLAB_*` variables:
   [browser-env.md](browser-env.md#setup).
3. Start the model server: [local-models.md](local-models.md).
4. `uv run safeweb run --config configs/experiments/gitlab-smoke.yaml`

Without a site or a model, `uv run safeweb run --task dev/benign` checks the installation on scripted
pages.

**Only GitLab tasks can be run so far.** The other sites start and reset, but `GitLabEnv` does not
sign in to them or load their tasks.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `SITES_HOST` | `localhost` | Host name in the sites' links. Use the name the browser uses: the shops redirect to it |
| `SITES_BIND` | `127.0.0.1` | Address to listen on. The accounts' passwords are public, so open the sites (`0.0.0.0`) only on a network you trust |
| `SITES_TIMEOUT` | `600` | Seconds to wait for a site |

GitLab also takes the `GITLAB_*` settings listed in `scripts/reset-gitlab.sh`.

## If a site does not come up

- `docker logs webarena-verified-<site>` shows its services starting.
- A port in use: another program has it. The ports are fixed because the benchmark's tasks expect them.
- A shop that sends you to another address was started with another `SITES_HOST`; reset it.

Wikipedia and Map are left out: they need about 100 GB and 60 GB of extra data, and no planned
experiment uses them.
