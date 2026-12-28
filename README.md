# SafeWeb-MAS
SafeWeb-MAS: A Safe Skill-Evolving Multi-Agent System for Autonomous Web Agents with Decision Persistence (UoM CS4203 FYP)

## Quick start

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync           # install Python 3.12 + all dependencies into .venv
uv run pytest     # run the test suite
```

## Language models

All models run locally behind an OpenAI-compatible server; no hosted API is used. Agents reach
them only through `safeweb_mas.llm` (enforced by a Ruff rule). Model choices per role live in
[`configs/llm/default.yaml`](configs/llm/default.yaml); setup is described in
[docs/local-models.md](docs/local-models.md).

```bash
uv run pytest -m live   # smoke test against the running local server
```

Set `cache.mode: replay` to re-run a past experiment from the response cache without a GPU.

## Web sites

The agents run on self-hosted copies of the WebArena sites. `bash scripts/sites.sh start gitlab`
brings one up; [docs/sites.md](docs/sites.md) explains starting, resetting and running a sample task.

## Container image

Every merge to `main` builds and pushes `ghcr.io/heuristic-labsfyp/safeweb-mas` (tags `latest`
and `sha-<commit>`). See [docs/container.md](docs/container.md).

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow.
