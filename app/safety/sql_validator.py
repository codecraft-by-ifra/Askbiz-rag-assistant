"""PostgreSQL AST validator powered by sqlglot (no regex-based validation)."""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import errors as sqlglot_errors
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

from app.config import get_settings
from app.safety.allowlist import (
    ALLOWED_SCHEMA,
    ALLOWED_SCHEMAS_IN_QUERY,
    ALLOWED_TABLES,
    BLOCKED_FUNCTIONS,
    BLOCKED_SCHEMAS,
    BLOCKED_TABLES,
)


class SQLValidationError(ValueError):
    """Raised when generated SQL violates read-only, schema, function, or limit rules."""


@dataclass(frozen=True)
class ValidatedSQL:
    """Normalized, safe SQL output from AST validation."""

    sql: str
    tables_referenced: tuple[str, ...]
    had_explicit_limit: bool
    limit_was_capped: bool
    effective_limit: int


_ALLOWED_ROOT_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
    exp.Subquery,
)


def _build_disallowed_node_types() -> tuple[type[exp.Expression], ...]:
    names = [
        "Command",
        "Insert",
        "Update",
        "Delete",
        "Drop",
        "Alter",
        "Create",
        "Merge",
        "Set",
        "Into",
        "Transaction",
        "Commit",
        "Rollback",
        "TruncateTable",
        "Copy",
        "Grant",
        "Revoke",
        "Explain",
        "Analyze",
        "Vacuum",
        "LoadData",
        "AlterTable",
    ]
    types_list: list[type[exp.Expression]] = []
    for name in names:
        cls = getattr(exp, name, None)
        if isinstance(cls, type) and issubclass(cls, exp.Expression):
            types_list.append(cls)
    return tuple(types_list)


_DISALLOWED_NODE_TYPES = _build_disallowed_node_types()


def _is_inside_clause(node: exp.Expression, clause_types: tuple[type[exp.Expression], ...]) -> bool:
    """Return True if an AST node appears beneath one of clause_types."""
    cur = node.parent
    while cur is not None:
        if isinstance(cur, clause_types):
            return True
        if isinstance(cur, (exp.Select, exp.Union, exp.Subquery)):
            break
        cur = cur.parent
    return False


def _extract_select_aliases(expr: exp.Expression) -> set[str]:
    """Collect output column aliases exposed by a Select or SetOp expression."""
    if isinstance(expr, (exp.Union, exp.Intersect, exp.Except)):
        return _extract_select_aliases(expr.left)
    if not isinstance(expr, exp.Select):
        return set()

    aliases: set[str] = set()
    for proj in expr.selects:
        if isinstance(proj, exp.Alias) and proj.alias:
            aliases.add(proj.alias.lower())
        elif isinstance(proj, exp.Column) and proj.name:
            aliases.add(proj.name.lower())
    return aliases


def _resolve_scope_outputs(
    scope: Scope,
    known_cte_outputs: dict[int, set[str]],
) -> set[str] | None:
    """Resolve the set of column names exposed by a CTE or derived table scope."""
    if id(scope.expression) in known_cte_outputs:
        return known_cte_outputs[id(scope.expression)]

    expr = scope.expression
    if isinstance(expr, (exp.Union, exp.Intersect, exp.Except)):
        set_op_scopes = getattr(scope, "set_operation_scopes", None)
        if set_op_scopes:
            return _resolve_scope_outputs(set_op_scopes[0], known_cte_outputs)
        return _extract_select_aliases(expr.left)

    if not isinstance(expr, exp.Select):
        return None

    # Handle CTE explicit column rename syntax: WITH cte(a, b) AS (...)
    parent = expr.parent
    if isinstance(parent, exp.CTE) and parent.args.get("columns"):
        cols = {c.name.lower() for c in parent.args["columns"] if getattr(c, "name", None)}
        known_cte_outputs[id(expr)] = cols
        return cols

    source_cols = _get_scope_source_columns(scope, known_cte_outputs)
    exposed: set[str] = set()
    for proj in expr.selects:
        if isinstance(proj, exp.Star):
            for cols in source_cols.values():
                if cols is not None:
                    exposed.update(cols)
        elif isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
            tref = (proj.table or "").lower()
            cols = source_cols.get(tref)
            if cols is not None:
                exposed.update(cols)
        else:
            name = (proj.alias_or_name or "").lower()
            if name:
                exposed.add(name)

    known_cte_outputs[id(expr)] = exposed
    return exposed


def _get_scope_source_columns(
    scope: Scope,
    known_cte_outputs: dict[int, set[str]],
) -> dict[str, set[str] | None]:
    """Map each source alias in scope to its allowed column names."""
    mapping: dict[str, set[str] | None] = {}
    for alias, src in scope.sources.items():
        alias_key = alias.lower()
        if isinstance(src, exp.Table):
            table_name = (src.name or "").lower()
            allowed = ALLOWED_SCHEMA.get(table_name)
            mapping[alias_key] = set(allowed) if allowed is not None else None
        elif isinstance(src, Scope):
            mapping[alias_key] = _resolve_scope_outputs(src, known_cte_outputs)
    return mapping


def _validate_ast_safety_and_functions(root: exp.Expression) -> None:
    """Reject non-read-only nodes, empty SELECT lists, and dangerous functions."""
    if not isinstance(root, _ALLOWED_ROOT_TYPES):
        raise SQLValidationError(
            f"Only read-only SELECT or WITH ... SELECT queries are allowed "
            f"(got {type(root).__name__})."
        )

    for node in root.walk():
        if isinstance(node, _DISALLOWED_NODE_TYPES):
            raise SQLValidationError(
                f"Disallowed SQL operation '{type(node).__name__}'. "
                "Only read-only SELECT queries are permitted."
            )

        if isinstance(node, exp.Select) and not node.expressions:
            raise SQLValidationError("Invalid SELECT clause: missing selected expressions.")

        if isinstance(node, (exp.Func, exp.Anonymous)):
            candidates = {
                (node.sql_name() or "").lower(),
                (getattr(node, "name", "") or "").lower(),
            }
            if isinstance(node, exp.Anonymous) and node.this is not None:
                candidates.add(str(node.this).lower())
            blocked_hit = next((c for c in candidates if c in BLOCKED_FUNCTIONS), None)
            if blocked_hit:
                raise SQLValidationError(
                    f"Function '{blocked_hit}' is blocked for security reasons."
                )


def _validate_tables(root: exp.Expression) -> tuple[str, ...]:
    """Validate every table reference against allow-lists and CTE definitions."""
    cte_names = {
        cte.alias_or_name.lower()
        for cte in root.find_all(exp.CTE)
        if getattr(cte, "alias_or_name", None)
    }
    referenced_tables: set[str] = set()

    for tbl in root.find_all(exp.Table):
        catalog = (tbl.catalog or "").lower()
        schema = (tbl.db or "").lower()
        name = (tbl.name or "").lower()

        if catalog:
            raise SQLValidationError(
                f"Cross-catalog table reference '{tbl.sql(dialect='postgres')}' is not allowed."
            )

        if schema in BLOCKED_SCHEMAS or schema not in ALLOWED_SCHEMAS_IN_QUERY:
            raise SQLValidationError(
                f"Schema '{schema}' is not allowed. Query only the 6 public business tables."
            )

        if not name:
            raise SQLValidationError("Table reference is missing a table name.")

        # Allow unqualified CTE references when defined in a WITH clause
        if schema == "" and name in cte_names:
            continue

        if name in BLOCKED_TABLES or name not in ALLOWED_TABLES:
            allowed_list = ", ".join(sorted(ALLOWED_TABLES))
            raise SQLValidationError(
                f"Table '{name}' is not allowed. Allowed tables: {allowed_list}."
            )

        referenced_tables.add(name)

    return tuple(sorted(referenced_tables))


def _validate_columns(root: exp.Expression) -> None:
    """Validate column references per lexical scope against allowed tables and CTE outputs."""
    scopes = traverse_scope(root)
    known_cte_outputs: dict[int, set[str]] = {}
    scope_source_maps: dict[int, dict[str, set[str] | None]] = {}

    for scope in scopes:
        source_cols = _get_scope_source_columns(scope, known_cte_outputs)
        scope_source_maps[id(scope)] = source_cols
        _resolve_scope_outputs(scope, known_cte_outputs)

    for scope in scopes:
        source_cols = scope_source_maps[id(scope)]

        # Collect ancestor source maps for correlated subquery column resolution
        ancestor_maps: list[dict[str, set[str] | None]] = []
        parent = scope.parent
        while parent is not None:
            if id(parent) in scope_source_maps:
                ancestor_maps.append(scope_source_maps[id(parent)])
            parent = parent.parent

        select_aliases = _extract_select_aliases(scope.expression)
        if isinstance(scope.expression, (exp.Union, exp.Intersect, exp.Except)):
            union_cols = _resolve_scope_outputs(scope, known_cte_outputs) or set()
            select_aliases = select_aliases | union_cols

        # Check columns belonging to this scope (and catch any unvalidated raw columns in scope)
        cols_to_check = list(scope.columns)
        for col in cols_to_check:
            col_schema = (col.db or "").lower()
            if col_schema and col_schema not in ALLOWED_SCHEMAS_IN_QUERY:
                raise SQLValidationError(
                    f"Column qualifier schema '{col_schema}' is not allowed."
                )

            tbl_ref = (col.table or "").lower()

            # Handle qualified star: e.g. SELECT o.* FROM orders o
            if isinstance(col.this, exp.Star):
                if tbl_ref and tbl_ref not in source_cols:
                    if not any(tbl_ref in am for am in ancestor_maps):
                        raise SQLValidationError(
                            f"Unknown table or alias '{tbl_ref}' in '{col.sql(dialect='postgres')}'."
                        )
                continue

            col_name = (col.name or "").lower()
            if not col_name:
                continue

            if tbl_ref:
                allowed_for_alias = source_cols.get(tbl_ref)
                found_alias = tbl_ref in source_cols
                if not found_alias:
                    for am in ancestor_maps:
                        if tbl_ref in am:
                            allowed_for_alias = am[tbl_ref]
                            found_alias = True
                            break
                if not found_alias:
                    raise SQLValidationError(
                        f"Unknown table or alias '{tbl_ref}' for column '{col_name}'."
                    )
                if allowed_for_alias is not None and col_name not in allowed_for_alias:
                    raise SQLValidationError(
                        f"Column '{col_name}' is not allowed or does not exist on '{tbl_ref}'."
                    )
                continue

            # Unqualified column name
            in_local_source = any(
                cols is not None and col_name in cols for cols in source_cols.values()
            )
            in_ancestor = (
                col in scope.external_columns
                and any(
                    cols is not None and col_name in cols
                    for am in ancestor_maps
                    for cols in am.values()
                )
            )
            in_order_or_group_alias = (
                col_name in select_aliases
                and _is_inside_clause(col, (exp.Order, exp.Group))
            )
            in_union_order = (
                isinstance(scope.expression, (exp.Union, exp.Intersect, exp.Except))
                and col_name in select_aliases
            )

            if not (in_local_source or in_ancestor or in_order_or_group_alias or in_union_order):
                raise SQLValidationError(
                    f"Column '{col_name}' is not an allowed column in the current query scope."
                )


def _enforce_limit(root: exp.Expression, max_limit: int) -> tuple[bool, bool, int]:
    """Ensure outer query has a LIMIT <= max_limit; reject FETCH FIRST/NEXT bypasses."""
    if root.args.get("fetch") is not None:
        raise SQLValidationError(
            "Use LIMIT N instead of FETCH FIRST/NEXT so row caps can be enforced."
        )

    limit_node = root.args.get("limit")
    if isinstance(limit_node, exp.Fetch):
        raise SQLValidationError(
            "Use LIMIT N instead of FETCH FIRST/NEXT so row caps can be enforced."
        )
    if limit_node is None:
        root.set("limit", exp.Limit(expression=exp.Literal.number(max_limit)))
        return False, False, max_limit

    limit_expr = limit_node.expression
    if isinstance(limit_expr, exp.Neg):
        raise SQLValidationError("LIMIT must be a positive integer.")

    if isinstance(limit_expr, exp.Literal) and not limit_expr.is_string:
        try:
            requested = int(limit_expr.name)
        except ValueError:
            requested = None
        if requested is not None:
            if requested <= 0:
                raise SQLValidationError("LIMIT must be a positive integer.")
            if requested > max_limit:
                root.set("limit", exp.Limit(expression=exp.Literal.number(max_limit)))
                return True, True, max_limit
            return True, False, requested

    # Non-integer or non-numeric LIMIT (e.g. LIMIT ALL, subquery limit) -> enforce cap
    root.set("limit", exp.Limit(expression=exp.Literal.number(max_limit)))
    return True, True, max_limit


def validate_sql(sql: str, *, max_limit: int | None = None) -> ValidatedSQL:
    """Parse, validate, and normalize a PostgreSQL read-only query via sqlglot AST."""
    if not isinstance(sql, str) or not sql.strip():
        raise SQLValidationError("SQL query cannot be empty.")

    settings = get_settings()
    limit_cap = settings.sql_max_limit if max_limit is None else max_limit
    if limit_cap <= 0:
        raise ValueError("max_limit must be > 0.")

    try:
        tokens = sqlglot.tokenize(sql, read="postgres")
        semicolons = sum(
            1 for tok in tokens if tok.token_type == sqlglot.TokenType.SEMICOLON
        )
        if semicolons > 1:
            raise SQLValidationError("Only a single SQL SELECT statement is allowed.")
        statements = sqlglot.parse(sql, read="postgres")
    except sqlglot_errors.TokenError as exc:
        raise SQLValidationError(f"Invalid PostgreSQL syntax: {exc}") from exc
    except sqlglot_errors.ParseError as exc:
        raise SQLValidationError(f"Invalid PostgreSQL syntax: {exc}") from exc

    non_empty = [stmt for stmt in statements if stmt is not None]
    if not non_empty:
        raise SQLValidationError("SQL query is empty or contains only comments.")

    # Allow at most one trailing empty statement from a single trailing semicolon
    if len(non_empty) != 1 or len(statements) > 2 or (len(statements) == 2 and statements[1] is not None):
        raise SQLValidationError("Only a single SQL SELECT statement is allowed.")

    root = non_empty[0]

    _validate_ast_safety_and_functions(root)
    tables_referenced = _validate_tables(root)
    _validate_columns(root)
    had_explicit_limit, limit_was_capped, effective_limit = _enforce_limit(root, limit_cap)

    normalized_sql = root.sql(dialect="postgres")
    return ValidatedSQL(
        sql=normalized_sql,
        tables_referenced=tables_referenced,
        had_explicit_limit=had_explicit_limit,
        limit_was_capped=limit_was_capped,
        effective_limit=effective_limit,
    )
