# Contributing to SafeWeb-MAS

## Setup

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs the pinned Python version (see `.python-version`) automatically.

```bash
git clone https://github.com/Heuristic-LabsFYP/SafeWeb-MAS.git
cd SafeWeb-MAS
uv sync                          # create .venv and install everything
uv run pre-commit install        # run lint/format on every commit
```

Common commands:

| Task            | Command                    |
|-----------------|----------------------------|
| Run tests       | `uv run pytest`            |
| Lint            | `uv run ruff check .`      |
| Format          | `uv run ruff format .`     |
| Type check      | `uv run mypy`              |
| All hooks       | `uv run pre-commit run --all-files` |
| Add a dependency     | `uv add <package>`         |
| Add a dev dependency | `uv add --dev <package>`   |

Always add dependencies with `uv add` so `pyproject.toml` and `uv.lock` stay in sync, and commit both files.

## Project layout

| Package                      | Owns                                         |
|------------------------------|----------------------------------------------|
| `safeweb_mas/agents/`        | Acting agent, multi-agent orchestration      |
| `safeweb_mas/skills/`        | Skill induction, refine/compose, library     |
| `safeweb_mas/safety/`        | Safety policy, static/dynamic checks, judge  |
| `safeweb_mas/decisionkeeper/`| Decision persistence and retrieval           |
| `safeweb_mas/env/`           | WebArena + Playwright environment            |
| `safeweb_mas/eval/`          | Evaluation harness, baselines                |
| `safeweb_mas/schema/`        | Shared data models (import from here only)   |
| `safeweb_mas/tracing/`       | Run traces, results layout, run loader       |
| `tests/`                     | pytest tests                                 |

## Data models

All shared types live in `safeweb_mas.schema`. Import them from the package root
(`from safeweb_mas.schema import SubSkill`), never from a submodule. After changing a model,
regenerate the documented JSON Schemas and commit them:

```bash
uv run python -m safeweb_mas.schema.export
```

## Branching

- `main` is protected and always green. Never push to it directly.
- Branch from `main` using `<type>/<issue-number>-<short-description>`, e.g.
  `feat/9-skill-induction`, `fix/17-store-race`, `docs/22-eval-readme`.

## Commit style

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<optional scope>): <summary in imperative mood>
```

Types: `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `ci`.
Example: `feat(safety): add static skill analyser`.

## Pull requests

- One issue per PR where possible; put `Closes #<n>` in the description.
- CI (lint, format check, tests) must pass before merging.
- At least one teammate approval is required.
- Add or update tests for any behaviour you change.
- Keep PRs small and focused; prefer squash merging.
