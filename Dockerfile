# SafeWeb-MAS runtime image. Built and pushed by .github/workflows/container.yml on every merge to
# main; see docs/container.md.
#
#   docker run --rm ghcr.io/heuristic-labsfyp/safeweb-mas:latest run --task dev/benign --out /runs
#
# The local model server and GitLab are not in the image: point the image at them with the usual
# environment variables and configuration files.

FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON=python3.12 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright \
    PATH=/opt/venv/bin:$PATH

WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --all-extras --no-install-project

# Browsers for the GitLab environment (#31), when the browser extra is installed. Chrome is included
# because configs/agents/gitlab.yaml drives it through channel: chrome.
RUN if command -v playwright >/dev/null; then \
        apt-get update \
        && apt-get install -y --no-install-recommends curl ca-certificates gnupg \
        && playwright install --with-deps chromium chrome \
        && rm -rf /var/lib/apt/lists/*; \
    fi

COPY safeweb_mas ./safeweb_mas
COPY configs ./configs
COPY schemas ./schemas
RUN uv sync --locked --no-dev --all-extras

RUN useradd --create-home --uid 1000 safeweb \
    && mkdir -p /runs \
    && chown -R safeweb /app /runs
USER safeweb

ENTRYPOINT ["safeweb"]
CMD ["--help"]
