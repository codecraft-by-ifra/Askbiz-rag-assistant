"""Explicit table/column allow-lists and dangerous SQL function/schema blocklists."""

from __future__ import annotations

ALLOWED_SCHEMA: dict[str, frozenset[str]] = {
    "customers": frozenset({"id", "full_name", "email", "country", "city", "created_at"}),
    "categories": frozenset({"id", "name", "description"}),
    "products": frozenset(
        {
            "id",
            "sku",
            "name",
            "category_id",
            "unit_price",
            "stock_quantity",
            "is_active",
            "created_at",
        }
    ),
    "orders": frozenset(
        {
            "id",
            "customer_id",
            "status",
            "order_date",
            "promised_delivery_date",
            "actual_delivery_date",
            "total_amount",
            "shipping_method",
        }
    ),
    "order_items": frozenset(
        {"id", "order_id", "product_id", "quantity", "unit_price", "line_total"}
    ),
    "payments": frozenset(
        {"id", "order_id", "payment_method", "amount", "status", "paid_at"}
    ),
}

ALLOWED_TABLES: frozenset[str] = frozenset(ALLOWED_SCHEMA.keys())

ALLOWED_SCHEMAS_IN_QUERY: frozenset[str] = frozenset({"", "public"})

BLOCKED_SCHEMAS: frozenset[str] = frozenset(
    {"pg_catalog", "information_schema", "pg_toast", "pg_temp"}
)

BLOCKED_TABLES: frozenset[str] = frozenset(
    {
        "document_chunks",
        "pg_tables",
        "pg_class",
        "pg_roles",
        "pg_user",
        "pg_shadow",
        "pg_authid",
        "pg_stat_activity",
        "pg_settings",
        "pg_extension",
        "pg_proc",
        "pg_namespace",
        "pg_attribute",
        "pg_database",
    }
)

BLOCKED_FUNCTIONS: frozenset[str] = frozenset(
    {
        # Sleep / DoS
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        # Filesystem & Large Objects
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "pg_ls_logdir",
        "pg_ls_waldir",
        "pg_ls_tmpdir",
        "lo_import",
        "lo_export",
        "lo_get",
        "lo_put",
        "lo_open",
        "lo_read",
        "lo_write",
        # External network / FDW
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "dblink_send_query",
        "postgres_fdw_handler",
        # Configuration, session & backend control
        "current_setting",
        "set_config",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "pg_backend_pid",
        "pg_postmaster_start_time",
        "pg_conf_load_time",
        "pg_my_temp_schema",
        "inet_server_addr",
        "inet_client_addr",
        "query_to_xml",
        "has_table_privilege",
        "has_column_privilege",
        "pg_table_is_visible",
    }
)
