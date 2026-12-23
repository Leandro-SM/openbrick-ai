"""Offline unit and integration tests for openbrick_ai.warehouse."""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from openbrick_ai.warehouse import (
    DatabricksConfig,
    DatabricksWarehouseClient,
    DemoLakehouseClient,
    SQLGuardrailError,
    create_client,
    validate_sql_safety,
)


class TestSQLGuardrails:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM gold_support_tickets",
            "  select count(*) from silver_customers_crm  ",
            "WITH cte AS (SELECT * FROM gold_finops_dbu_usage) SELECT * FROM cte",
            "-- leading comment\nSELECT 1",
            "/* block comment */ SELECT ticket_id FROM gold_support_tickets",
            "SHOW TABLES IN main.default",
            "DESCRIBE TABLE main.default.gold_support_tickets",
            "SELECT REPLACE(category, 'a', 'b') FROM gold_support_tickets",
            "SELECT ') DELETE FROM x' AS txt",
        ],
    )
    def test_validate_sql_safety_allows_readonly_queries(self, sql: str) -> None:
        cleaned = validate_sql_safety(sql, read_only=True)
        assert cleaned == sql.strip()

    @pytest.mark.parametrize(
        "sql",
        [
            "DROP TABLE gold_support_tickets",
            "TRUNCATE TABLE gold_support_tickets",
            "DELETE FROM gold_support_tickets WHERE ticket_id = 'TCK-1001'",
            "UPDATE gold_support_tickets SET status = 'Closed'",
            "INSERT INTO gold_support_tickets VALUES ('x', 'y', 'z', 'a', 1.0, 'Open', 'msg')",
            "MERGE INTO silver_customers_crm USING src ON 1=1 WHEN MATCHED THEN DELETE",
            "ALTER TABLE gold_support_tickets ADD COLUMNS (x STRING)",
            "CREATE TABLE evil (id INT)",
            "REPLACE TABLE evil AS SELECT 1",
            "GRANT SELECT ON TABLE gold_support_tickets TO user",
            "REVOKE SELECT ON TABLE gold_support_tickets FROM user",
            "VACUUM gold_support_tickets",
            "OPTIMIZE gold_support_tickets",
            "-- sneaky comment\nDROP TABLE gold_support_tickets",
            "/* comment */ DELETE FROM gold_support_tickets",
            "SELECT * FROM gold_support_tickets; DROP TABLE gold_support_tickets",
            "WITH cte AS (SELECT 'TCK-1001' AS id) DELETE FROM gold_support_tickets WHERE ticket_id IN (SELECT id FROM cte)",
        ],
    )
    def test_validate_sql_safety_blocks_destructive_statements(self, sql: str) -> None:
        with pytest.raises(SQLGuardrailError) as exc_info:
            validate_sql_safety(sql, read_only=True)
        assert isinstance(exc_info.value, PermissionError)

    def test_validate_sql_safety_empty_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            validate_sql_safety("   \n\t ", read_only=True)

    def test_validate_sql_safety_bypassed_when_readonly_false(self) -> None:
        sql = "CREATE TABLE tmp_test (id INT)"
        assert validate_sql_safety(sql, read_only=False) == sql


class TestDatabricksConfigAndFactory:
    @pytest.mark.parametrize(
        "raw_host,expected",
        [
            ("https://adb-123456.7.azuredatabricks.net/", "adb-123456.7.azuredatabricks.net"),
            ("http://dbc-abc123.cloud.databricks.com///", "dbc-abc123.cloud.databricks.com"),
            ("  adb-999.azuredatabricks.net  ", "adb-999.azuredatabricks.net"),
            ("", ""),
        ],
    )
    def test_clean_hostname(self, raw_host: str, expected: str) -> None:
        cfg = DatabricksConfig(server_hostname=raw_host)
        assert cfg.clean_hostname == expected

    def test_create_client_returns_demo_when_demo_mode_or_empty_host(self) -> None:
        c1 = create_client(DatabricksConfig(demo_mode=True, server_hostname="adb-123.azuredatabricks.net"))
        c2 = create_client(DatabricksConfig(demo_mode=False, server_hostname="   "))
        assert isinstance(c1, DemoLakehouseClient)
        assert isinstance(c2, DemoLakehouseClient)
        assert c1.is_demo is True

    def test_create_client_returns_live_client_when_configured(self) -> None:
        cfg = DatabricksConfig(
            server_hostname="https://adb-123.azuredatabricks.net/",
            http_path="/sql/1.0/warehouses/abc",
            access_token="dapi_fake_token",
            demo_mode=False,
        )
        client = create_client(cfg)
        assert isinstance(client, DatabricksWarehouseClient)
        assert client.is_demo is False


class TestDemoLakehouseClient:
    def test_connection_and_seeded_tables(self) -> None:
        client = DemoLakehouseClient()
        ok, msg = client.test_connection()
        assert ok is True
        assert "demo_lakehouse.ops_analytics" in msg

        tables = client.list_tables()
        assert tables == [
            "gold_finops_dbu_usage",
            "gold_support_tickets",
            "silver_customers_crm",
        ]

    def test_get_table_schema_and_three_part_name(self) -> None:
        client = DemoLakehouseClient()
        schema = client.get_table_schema("demo_lakehouse.ops_analytics.gold_support_tickets")
        col_names = [c["name"] for c in schema]
        assert "ticket_id" in col_names
        assert "raw_message" in col_names
        assert all({"name", "type", "comment"} <= set(c.keys()) for c in schema)

    def test_query_df_limit_and_three_part_normalization(self) -> None:
        client = DemoLakehouseClient(read_only=True)
        df = client.query_df("SELECT * FROM demo_lakehouse.ops_analytics.gold_support_tickets", limit=3)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3

        with pytest.raises(SQLGuardrailError):
            client.query_df("DELETE FROM gold_support_tickets")

    def test_execute_statements_dry_run_vs_apply_and_comments(self) -> None:
        client = DemoLakehouseClient(read_only=True)
        stmts = [
            "CREATE TABLE IF NOT EXISTS demo_lakehouse.ops_analytics.ai_test_out (id BIGINT, note STRING);",
            "INSERT INTO demo_lakehouse.ops_analytics.ai_test_out VALUES (1, 'hello');",
            "COMMENT ON TABLE demo_lakehouse.ops_analytics.gold_support_tickets IS 'Tickets table';",
            "ALTER TABLE demo_lakehouse.ops_analytics.gold_support_tickets ALTER COLUMN raw_message COMMENT 'User text';",
            "ALTER TABLE demo_lakehouse.ops_analytics.silver_customers_crm ALTER COLUMN cpf_documento SET TAGS ('pii' = 'CPF_BR');",
        ]

        preview = client.execute_statements(stmts, dry_run=True)
        assert preview["dry_run"] is True
        assert preview["executed_count"] == 0
        assert preview["preview_count"] == len(stmts)
        assert "ai_test_out" not in client.list_tables()

        applied = client.execute_statements(stmts, dry_run=False)
        assert applied["dry_run"] is False
        assert applied["executed_count"] == len(stmts)
        assert "ai_test_out" in client.list_tables()

        out_df = client.query_df("SELECT * FROM ai_test_out")
        assert len(out_df) == 1
        assert out_df.iloc[0]["note"] == "hello"

        ticket_schema = client.get_table_schema("gold_support_tickets")
        comments = {c["name"]: c["comment"] for c in ticket_schema}
        assert comments["raw_message"] == "User text"

    def test_list_recent_failed_jobs(self) -> None:
        client = DemoLakehouseClient()
        jobs_all = client.list_recent_failed_jobs(limit=5)
        assert len(jobs_all) == 3
        assert all("error_summary" in j and "job_name" in j for j in jobs_all)

        jobs_two = client.list_recent_failed_jobs(limit=2)
        assert len(jobs_two) == 2

    def test_live_client_failed_jobs_uses_clean_query_params(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = []

        def fake_get(url, headers=None, params=None, timeout=15):
            calls.append((url, params))
            resp = MagicMock()
            resp.ok = True
            resp.raise_for_status = lambda: None
            if "runs/list" in url:
                resp.json.return_value = {
                    "runs": [
                        {
                            "run_id": 42,
                            "run_name": "nightly_etl",
                            "execution_duration": 1500,
                            "state": {"result_state": "FAILED", "state_message": "boom"},
                        }
                    ]
                }
            else:
                resp.json.return_value = {"error": "Spark OOM"}
            return resp

        monkeypatch.setattr("openbrick_ai.warehouse.requests.get", fake_get)
        client = DatabricksWarehouseClient(
            DatabricksConfig(
                server_hostname="adb-123.azuredatabricks.net",
                http_path="/sql/1.0/warehouses/x",
                access_token="dapi_test",
                demo_mode=False,
            )
        )
        failed = client.list_recent_failed_jobs(limit=5)
        assert len(failed) == 1
        assert failed[0]["error_summary"] == "Spark OOM"
        assert calls[0][1] == {"completed_only": "true", "limit": 25}
