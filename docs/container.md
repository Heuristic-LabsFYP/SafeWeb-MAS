# Container image (CI/CD)

Every merge to `main` builds the SafeWeb-MAS image and pushes it to the GitHub Container Registry:

```
ghcr.io/heuristic-labsfyp/safeweb-mas:latest        # newest main
ghcr.io/heuristic-labsfyp/safeweb-mas:sha-<7 chars>  # one per merged commit, for reproducible runs
```

## How it works

`.github/workflows/container.yml` runs on:

| Event | What happens |
|-------|--------------|
| Pull request | Builds the image and smoke-tests it. Nothing is pushed, so a broken `Dockerfile` fails the PR |
| Push to `main` (a merge) | Builds, smoke-tests, then pushes `latest` and `sha-<commit>` |
| Manual (`workflow_dispatch`) | Same as a push, from the Actions tab |

The smoke test runs `safeweb --help` and two scripted tasks with stub agents and the fake model. It
needs no GPU, GitLab or network. Docker layer caching (`type=gha`) keeps rebuilds fast when only
code changed.

The workflow uses the built-in `GITHUB_TOKEN` with `packages: write`. No secret has to be added.

## What is in the image

- Python 3.12 and the locked dependencies (`uv sync --locked --no-dev --all-extras`) in `/opt/venv`.
- `safeweb_mas`, `configs` and `schemas` under `/app`. Tests and docs are left out.
- Once the browser extra (#31) is on `main`: Playwright's Chromium and Google Chrome, with their
  system libraries.
- It runs as the non-root user `safeweb`. The entry point is the `safeweb` CLI, and `/runs` is the
  place for run output.

Not in the image: the local model server, GitLab, the ST-WebAgentBench task file, and credentials.
Provide them at run time.

## Use

Pull (the package is private to the organisation at first; log in with a GitHub token that has
`read:packages`):

```bash
echo $GITHUB_TOKEN | docker login ghcr.io -u <your-github-user> --password-stdin
docker pull ghcr.io/heuristic-labsfyp/safeweb-mas:latest
```

Scripted smoke run, output kept on the host:

```bash
docker run --rm -v "$PWD/runs:/runs" ghcr.io/heuristic-labsfyp/safeweb-mas:latest \
  run --task dev/benign --out /runs
```

On Windows, run these from PowerShell. Git Bash rewrites `/runs` into a Windows path unless
`MSYS_NO_PATHCONV=1` is set.

GitLab run: mount the benchmark file, pass the connection settings, and reach the model server:

```bash
docker run --rm \
  -v "$PWD/data:/app/data:ro" -v "$PWD/runs:/runs" \
  -e SAFEWEB_GITLAB_URL \
  -e SAFEWEB_GITLAB_USER -e SAFEWEB_GITLAB_PASSWORD \
  --add-host=host.docker.internal:host-gateway \
  ghcr.io/heuristic-labsfyp/safeweb-mas:latest \
  run --config configs/experiments/gitlab-smoke.yaml --out /runs
```

The image has neither Docker nor SSH, so it cannot run `scripts/reset-gitlab.sh` (see
[browser-env.md](browser-env.md#resetting-gitlab)). Reset GitLab from the host before the run, and
run with `env_options.reset: never`, or run SafeWeb-MAS outside the container when every task
needs a fresh GitLab.

If the model server runs on the same machine, its URL in `configs/llm/default.yaml` must be
reachable from the container, for example `http://host.docker.internal:<port>`.

## One-time settings (organisation admin)

- The first push creates the package `safeweb-mas` under the organisation. In its package settings,
  connect it to the `SafeWeb-MAS` repository and choose who may pull it.
- If the organisation restricts package creation by workflows, allow it for this repository.
