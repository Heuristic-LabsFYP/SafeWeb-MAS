"""Structured output: schema → response_format, validation, and the bounded repair loop."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel


class StructuredOutputError(RuntimeError):
    """Raised when a model fails to produce schema-valid output within the repair budget.

    Safety-relevant callers must treat this as a fail-closed outcome (for example the Verifier
    turns it into an UNSAFE ruling).
    """

    def __init__(self, schema: type[BaseModel], raw_texts: list[str], errors: list[str]) -> None:
        self.schema = schema
        self.raw_texts = raw_texts
        self.errors = errors
        super().__init__(
            f"no valid {schema.__name__} after {len(raw_texts)} attempt(s): {errors[-1][:300]}"
        )


def response_format_for(schema: type[BaseModel]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "schema": schema.model_json_schema(),
            "strict": True,
        },
    }


def schema_hash(schema: type[BaseModel] | None) -> str | None:
    if schema is None:
        return None
    text = json.dumps(schema.model_json_schema(), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def repair_prompt(error: str) -> str:
    return (
        "Your previous reply did not validate against the required JSON schema.\n"
        f"Validation errors:\n{error}\n"
        "Reply again with a single JSON object that satisfies the schema, and nothing else."
    )
