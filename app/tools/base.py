"""Tool schema definitions and safe argument-validating tool dispatcher."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.llm.base import ToolDefinition
from app.tools.doc_tool import search_documents
from app.tools.sql_tool import sql_query

ToolHandler = Callable[..., dict[str, Any]]

SQL_QUERY_TOOL = ToolDefinition(
    name="sql_query",
    description=(
        "Execute a read-only PostgreSQL SELECT (or WITH ... SELECT) query against the AskBiz "
        "store database (tables: customers, categories, products, orders, order_items, payments). "
        "Use for counts, revenue, rankings, product lookups, customer lookups, and order status "
        "or delivery dates. Results are capped at 50 rows."
    ),
    parameters={
        "type": "object",
        "properties": {
            "sql": {
                "type": "string",
                "description": (
                    "A single valid PostgreSQL SELECT or WITH ... SELECT statement referencing "
                    "only the 6 allowed business tables."
                ),
            }
        },
        "required": ["sql"],
    },
)

SEARCH_DOCUMENTS_TOOL = ToolDefinition(
    name="search_documents",
    description=(
        "Search AskBiz store policy documents (return policy, shipping policy, warranty, FAQ, "
        "and privacy policy) using hybrid keyword and semantic search. Use for rules, fees, "
        "timeframes, eligibility criteria, exceptions, and company policies."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural-language search query describing the policy topic.",
            }
        },
        "required": ["query"],
    },
)


@dataclass(frozen=True)
class RegisteredTool:
    """Pairs a ToolDefinition schema with its required parameter and callable handler."""

    definition: ToolDefinition
    required_arg: str
    handler: ToolHandler


class ToolRegistry:
    """Registry and safe dispatcher for agent tools."""

    def __init__(self, tools: list[RegisteredTool]) -> None:
        self._tools: dict[str, RegisteredTool] = {t.definition.name: t for t in tools}

    def definitions(self, exclude: set[str] | None = None) -> list[ToolDefinition]:
        """Return normalized ToolDefinition schemas, optionally excluding disabled tools."""
        excluded = exclude or set()
        return [
            tool.definition
            for name, tool in self._tools.items()
            if name not in excluded
        ]

    def dispatch(self, name: str, arguments: Any) -> dict[str, Any]:
        """Validate tool name and arguments safely before invoking the tool handler."""
        registered = self._tools.get(name)
        if registered is None:
            available = ", ".join(sorted(self._tools))
            return {
                "error": f"Unknown tool '{name}'. Available tools: {available}.",
            }

        if not isinstance(arguments, dict):
            return {
                "error": (
                    f"Malformed arguments for tool '{name}': expected a JSON object, "
                    f"got {type(arguments).__name__}."
                ),
            }

        req_key = registered.required_arg
        if req_key not in arguments:
            return {
                "error": f"Missing required argument '{req_key}' for tool '{name}'.",
            }

        arg_value = arguments[req_key]
        if not isinstance(arg_value, str) or not arg_value.strip():
            return {
                "error": (
                    f"Invalid argument '{req_key}' for tool '{name}': "
                    "must be a non-empty string."
                ),
            }

        try:
            return registered.handler(arg_value)
        except Exception as exc:
            return {
                "error": f"Tool '{name}' failed unexpectedly ({type(exc).__name__}).",
            }


def build_default_tool_registry(
    *,
    sql_handler: ToolHandler | None = None,
    doc_handler: ToolHandler | None = None,
) -> ToolRegistry:
    """Construct the default AskBiz tool registry (overridable for tests)."""
    return ToolRegistry(
        tools=[
            RegisteredTool(
                definition=SQL_QUERY_TOOL,
                required_arg="sql",
                handler=sql_handler or sql_query,
            ),
            RegisteredTool(
                definition=SEARCH_DOCUMENTS_TOOL,
                required_arg="query",
                handler=doc_handler or search_documents,
            ),
        ]
    )
