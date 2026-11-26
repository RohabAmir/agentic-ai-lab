"""Tools: Python functions exposed to a model with a JSON schema.

``@tool`` derives the schema from the type hints and docstring, so a tool is
just a typed, documented function.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, get_type_hints

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[..., Any]

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}

    def __call__(self, **kwargs: Any) -> str:
        result = self.fn(**kwargs)
        return result if isinstance(result, str) else json.dumps(result, default=str)


def tool(fn: Callable[..., Any] | None = None, *, name: str | None = None):
    def wrap(f: Callable[..., Any]) -> Tool:
        hints = get_type_hints(f)
        props: dict[str, Any] = {}
        required = []
        for pname, param in inspect.signature(f).parameters.items():
            props[pname] = {"type": _JSON_TYPES.get(hints.get(pname, str), "string")}
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        schema = {
            "type": "object",
            "properties": props,
            "required": required,
            "additionalProperties": False,
        }
        doc = inspect.getdoc(f) or f.__name__
        return Tool(name or f.__name__, doc, schema, f)

    return wrap(fn) if fn else wrap
