"""Unit tests for SQLGlot AST validator and sql_query tool safety/serialization."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import OperationalError

from app.safety.sql_validator import SQLValidationError, validate_sql
from app.tools.sql_tool import sql_query


class TestValidQueries:
    def test_simple_select_injects_default_limit(self) -> None:
        res = validate_sql("SELECT id, status FROM orders")
        assert "LIMIT 50" in res.sql
        assert res.had_explicit_limit is False
        assert res.limit_was_capped is False
        assert res.effective_limit == 50
        assert res.tables_referenced == ("orders",)

    def test_trailing_semicolon_allowed(self) -> None:
        res = validate_sql("SELECT COUNT(*) AS total_orders FROM orders;")
        assert "LIMIT 50" in res.sql
        assert res.tables_referenced == ("orders",)

    def test_join_group_by_having_order_by_alias(self) -> None:
        sql = """
        SELECT c.name AS category_name, SUM(oi.line_total) AS revenue
        FROM order_items oi
        JOIN products p ON p.id = oi.product_id
        JOIN categories c ON c.id = p.category_id
        GROUP BY c.name
        HAVING SUM(oi.line_total) > 100
        ORDER BY revenue DESC
        LIMIT 10
        """
        res = validate_sql(sql)
        assert "LIMIT 10" in res.sql
        assert res.had_explicit_limit is True
        assert res.limit_was_capped is False
        assert res.effective_limit == 10
        assert res.tables_referenced == ("categories", "order_items", "products")

    def test_cte_and_window_function(self) -> None:
        sql = """
        WITH monthly_rev AS (
            SELECT
                DATE_TRUNC('month', order_date) AS month_start,
                SUM(total_amount) AS revenue
            FROM orders
            WHERE status <> 'cancelled'
            GROUP BY 1
        )
        SELECT
            month_start,
            revenue,
            RANK() OVER (ORDER BY revenue DESC) AS rev_rank
        FROM monthly_rev
        ORDER BY month_start DESC
        """
        res = validate_sql(sql)
        assert "LIMIT 50" in res.sql
        assert res.tables_referenced == ("orders",)

    def test_select_star_and_qualified_star(self) -> None:
        res1 = validate_sql("SELECT * FROM customers LIMIT 5")
        assert "LIMIT 5" in res1.sql

        res2 = validate_sql("SELECT o.*, p.status AS pay_status FROM orders o JOIN payments p ON p.order_id = o.id")
        assert "LIMIT 50" in res2.sql
        assert res2.tables_referenced == ("orders", "payments")

    def test_correlated_subquery_and_public_schema(self) -> None:
        sql = """
        SELECT c.id, c.full_name
        FROM public.customers c
        WHERE EXISTS (
            SELECT 1 FROM orders o
            WHERE o.customer_id = c.id AND o.status = 'delayed'
        )
        """
        res = validate_sql(sql)
        assert res.tables_referenced == ("customers", "orders")

    def test_union_query_gets_outer_limit(self) -> None:
        sql = """
        SELECT id FROM orders WHERE status = 'delayed'
        UNION
        SELECT order_id AS id FROM payments WHERE status = 'failed'
        """
        res = validate_sql(sql)
        assert "LIMIT 50" in res.sql
        assert res.tables_referenced == ("orders", "payments")


class TestLimitEnforcement:
    def test_excessive_limit_capped_to_max(self) -> None:
        res = validate_sql("SELECT id FROM orders LIMIT 500")
        assert "LIMIT 50" in res.sql
        assert "500" not in res.sql
        assert res.had_explicit_limit is True
        assert res.limit_was_capped is True
        assert res.effective_limit == 50

    def test_limit_all_replaced_with_max_limit(self) -> None:
        res = validate_sql("SELECT id FROM orders LIMIT ALL")
        assert "LIMIT 50" in res.sql
        assert res.limit_was_capped is True
        assert res.effective_limit == 50

    @pytest.mark.parametrize("bad_sql", [
        "SELECT id FROM orders LIMIT 0",
        "SELECT id FROM orders LIMIT -10",
        "SELECT id FROM orders FETCH FIRST 100 ROWS ONLY",
    ])
    def test_invalid_limit_or_fetch_rejected(self, bad_sql: str) -> None:
        with pytest.raises(SQLValidationError):
            validate_sql(bad_sql)


class TestSecurityBlocking:
    @pytest.mark.parametrize(
        "sql",
        [
            "",
            "   \n\t  ",
            "-- only a comment",
            "SELECT 1; DROP TABLE orders",
            "SELECT id FROM orders; SELECT id FROM customers",
            "SELECT id FROM orders;;",
        ],
    )
    def test_empty_and_multi_statement_rejected(self, sql: str) -> None:
        with pytest.raises(SQLValidationError):
            validate_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "INSERT INTO customers (full_name, email, country, city) VALUES ('a', 'b', 'c', 'd')",
            "UPDATE orders SET status = 'delivered' WHERE id = 1042",
            "DELETE FROM orders WHERE id = 1042",
            "DROP TABLE orders",
            "ALTER TABLE orders ADD COLUMN hack TEXT",
            "TRUNCATE TABLE orders",
            "CREATE TABLE evil (id INT)",
            "GRANT ALL ON orders TO PUBLIC",
            "REVOKE SELECT ON orders FROM askbiz_readonly",
            "COPY orders TO '/tmp/orders.csv'",
            "EXPLAIN SELECT * FROM orders",
            "VACUUM orders",
            "SET statement_timeout = 0",
            "DO $$ BEGIN PERFORM 1; END $$",
            "SELECT * INTO evil_copy FROM orders",
        ],
    )
    def test_dml_ddl_and_utility_statements_rejected(self, sql: str) -> None:
        with pytest.raises(SQLValidationError):
            validate_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM document_chunks",
            "SELECT content FROM public.document_chunks",
            "WITH x AS (SELECT content FROM document_chunks) SELECT * FROM x",
            "SELECT * FROM pg_catalog.pg_tables",
            "SELECT * FROM information_schema.columns",
            "SELECT * FROM pg_roles",
            "SELECT * FROM users",
        ],
    )
    def test_disallowed_tables_and_schemas_rejected(self, sql: str) -> None:
        with pytest.raises(SQLValidationError):
            validate_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT ssn FROM customers",
            "SELECT o.secret_note FROM orders o",
            "SELECT x.id FROM orders o",
            "SELECT c.amount FROM customers c",
            "SELECT * FROM orders WHERE unknown_col = 1",
        ],
    )
    def test_unknown_columns_and_aliases_rejected(self, sql: str) -> None:
        with pytest.raises(SQLValidationError):
            validate_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT pg_sleep(5)",
            "SELECT id FROM orders WHERE pg_sleep(1) IS NULL",
            "WITH slow AS (SELECT pg_sleep(2) AS s) SELECT * FROM slow",
            "SELECT pg_read_file('/etc/passwd')",
            "SELECT pg_ls_dir('.')",
            "SELECT dblink('dbname=postgres', 'SELECT 1')",
            "SELECT lo_import('/etc/passwd')",
            "SELECT lo_export(1234, '/tmp/out')",
            "SELECT current_setting('data_directory')",
            "SELECT set_config('statement_timeout', '0', false)",
            "SELECT pg_terminate_backend(123)",
        ],
    )
    def test_blocked_dangerous_functions_rejected(self, sql: str) -> None:
        with pytest.raises(SQLValidationError):
            validate_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT FROM orders",
            "SELECT * FROM orders WHERE (((",
            "TOTALLY INVALID SQL SYNTAX ###",
        ],
    )
    def test_unparseable_or_malformed_sql_rejected(self, sql: str) -> None:
        with pytest.raises(SQLValidationError):
            validate_sql(sql)


class TestSQLToolExecution:
    def test_validation_error_returns_structured_dict_without_db_call(self) -> None:
        mock_session = MagicMock()
        result = sql_query("DELETE FROM orders WHERE id = 1042", session=mock_session)

        mock_session.execute.assert_not_called()
        assert result["rows"] == []
        assert result["columns"] == []
        assert result["row_count"] == 0
        assert result["truncated"] is False
        assert result["error"] is not None

    def test_serializes_decimal_date_and_datetime(self) -> None:
        mock_result = MagicMock()
        mock_result.keys.return_value = ["id", "total_amount", "promised_delivery_date", "order_date"]
        mock_result.fetchall.return_value = [
            (
                1042,
                Decimal("629.98"),
                date(2026, 12, 11),
                datetime(2026, 12, 8, 13, 0, tzinfo=timezone.utc),
            )
        ]
        mock_session = MagicMock()
        mock_session.execute.return_value = mock_result

        res = sql_query(
            "SELECT id, total_amount, promised_delivery_date, order_date FROM orders WHERE id = 1042",
            session=mock_session,
        )
        assert res["error"] is None
        assert res["row_count"] == 1
        assert res["truncated"] is False
        assert res["rows"][0] == {
            "id": 1042,
            "total_amount": 629.98,
            "promised_delivery_date": "2026-12-11",
            "order_date": "2026-12-08T13:00:00+00:00",
        }

    def test_truncated_flag_when_limit_capped(self) -> None:
        mock_result = MagicMock()
        mock_result.keys.return_value = ["id"]
        mock_result.fetchall.return_value = [(i,) for i in range(50)]
        mock_session = MagicMock()
        mock_session.execute.return_value = mock_result

        res = sql_query("SELECT id FROM orders LIMIT 500", session=mock_session)
        assert res["truncated"] is True
        assert res["row_count"] == 50

    def test_db_error_is_sanitized_without_leaking_dsn(self) -> None:
        orig_exc = Exception(
            "connection to postgresql+psycopg://askbiz_readonly:secretpass@localhost:5432/askbiz "
            "failed: canceling statement due to statement timeout"
        )
        db_exc = OperationalError("SELECT 1", {}, orig_exc)
        mock_session = MagicMock()
        mock_session.execute.side_effect = db_exc

        res = sql_query("SELECT id FROM orders", session=mock_session)
        assert res["error"] is not None
        assert "secretpass" not in res["error"]
        assert "postgresql" not in res["error"]
        assert "statement timeout" in res["error"].lower()
