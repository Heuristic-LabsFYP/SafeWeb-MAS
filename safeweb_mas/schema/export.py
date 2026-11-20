"""Export JSON Schemas of persisted models to ``schemas/``.

Usage::

    uv run python -m safeweb_mas.schema.export          # (re)write schemas/
    uv run python -m safeweb_mas.schema.export --check  # exit 1 if schemas/ is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import PERSISTED_MODELS

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "schemas"


def render_all() -> dict[str, str]:
    """Filename → JSON text for every persisted model."""
    out: dict[str, str] = {}
    for model in PERSISTED_MODELS:
        schema = model.model_json_schema(mode="validation")
        out[f"{model.__name__}.schema.json"] = json.dumps(schema, indent=2, sort_keys=True) + "\n"
    return out


def stale_files(directory: Path = DEFAULT_DIR) -> list[str]:
    """Names of schema files that are missing or differ from the current models."""
    stale = []
    for name, text in render_all().items():
        path = directory / name
        # Normalise line endings: Windows checkouts may convert LF to CRLF.
        if not path.exists() or path.read_bytes().replace(b"\r\n", b"\n").decode() != text:
            stale.append(name)
    return stale


def write_all(directory: Path = DEFAULT_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in render_all().items():
        (directory / name).write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if schemas/ is out of date")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args(argv)
    if args.check:
        stale = stale_files(args.dir)
        if stale:
            print("stale schema files: " + ", ".join(stale), file=sys.stderr)
            return 1
        return 0
    write_all(args.dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
