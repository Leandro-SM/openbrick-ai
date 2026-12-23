"""Offline tests for openbrick_ai.batch_ai."""

from __future__ import annotations

import pandas as pd

from openbrick_ai.batch_ai import BATCH_PRESETS, BatchAIRunner, redact_pii_text, render_row_template
from openbrick_ai.llm import LLMConfig, LLMEngine
from openbrick_ai.warehouse import DemoLakehouseClient


class TestBatchHelpers:
    def test_redact_pii_text_masks_cpf_email_phone(self) -> None:
        raw = "Cliente CPF 394.812.650-19, email joao.silva@empresa.com.br, tel +55 11 98765-4321"
        redacted = redact_pii_text(raw)
        assert "394.812.650-19" not in redacted
        assert "joao.silva@empresa.com.br" not in redacted
        assert "98765-4321" not in redacted
        assert "[CPF_REDACTED]" in redacted
        assert "[EMAIL_REDACTED]" in redacted
        assert "[PHONE_REDACTED]" in redacted
        assert redact_pii_text(None) == ""

    def test_render_row_template(self) -> None:
        row = {"ticket_id": "TCK-1", "raw_message": "Erro de memória"}
        rendered = render_row_template("ID={{ticket_id}} Msg={{text}}", row, primary_col="raw_message")
        assert rendered == "ID=TCK-1 Msg=Erro de memória"


class TestBatchAIRunner:
    def test_ticket_triage_preset(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        runner = BatchAIRunner(client, llm)
        progress_events = []

        res = runner.run_batch(
            source_sql="SELECT ticket_id, department, raw_message FROM gold_support_tickets",
            target_column="raw_message",
            preset_key="ticket_triage",
            max_rows=4,
            max_workers=2,
            progress_cb=lambda frac, msg: progress_events.append((frac, msg)),
        )

        assert res.rows_processed == 4
        assert len(res.dataframe) == 4
        assert {"ai_category", "ai_urgency", "ai_sentiment", "ai_recommended_action"} <= set(res.dataframe.columns)
        assert res.estimated_tokens > 0
        assert res.estimated_dbu_usd_saved > 0
        assert len(res.writeback_sql) == 2
        assert len(progress_events) == 4
        assert progress_events[-1][0] == 1.0

    def test_sentiment_analysis_preset(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        runner = BatchAIRunner(client, llm)

        res = runner.run_batch(
            source_sql="SELECT ticket_id, raw_message FROM gold_support_tickets",
            target_column="raw_message",
            preset_key="sentiment_analysis",
            max_rows=3,
        )
        assert res.rows_processed == 3
        assert {"ai_sentiment", "ai_confidence"} <= set(res.dataframe.columns)

    def test_pii_redaction_preset_on_customers(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        runner = BatchAIRunner(client, llm)

        res = runner.run_batch(
            source_sql="SELECT customer_id, full_name, cpf_documento, customer_email, phone_whatsapp FROM silver_customers_crm",
            target_column="cpf_documento",
            preset_key="pii_redaction",
            max_rows=6,
        )
        assert res.rows_processed == 6
        assert "cpf_documento_redacted" in res.dataframe.columns
        assert "customer_email_redacted" in res.dataframe.columns
        assert "phone_whatsapp_redacted" in res.dataframe.columns
        non_null_cpfs = res.dataframe["cpf_documento_redacted"].dropna().tolist()
        assert all("[CPF_REDACTED]" in val or val == "" for val in non_null_cpfs)

    def test_custom_prompt_preset(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        runner = BatchAIRunner(client, llm)

        res = runner.run_batch(
            source_sql="SELECT ticket_id, department, raw_message FROM gold_support_tickets",
            target_column="raw_message",
            preset_key="custom_prompt",
            custom_template="Analyze ticket from {{department}}: {{text}}",
            max_rows=2,
        )
        assert res.rows_processed == 2
        assert any(col.startswith("ai_") for col in res.dataframe.columns)
        assert set(BATCH_PRESETS.keys()) == {"ticket_triage", "sentiment_analysis", "pii_redaction", "custom_prompt"}

    def test_empty_source_query_returns_empty_result(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        runner = BatchAIRunner(client, llm)

        res = runner.run_batch(
            source_sql="SELECT * FROM gold_support_tickets WHERE ticket_id = 'NONEXISTENT'",
            target_column="raw_message",
        )
        assert res.rows_processed == 0
        assert res.dataframe.empty
        assert res.writeback_sql == []

    def test_generate_writeback_sql_and_sqlite_round_trip(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        runner = BatchAIRunner(client, llm)

        res = runner.run_batch(
            source_sql="SELECT ticket_id, department, sla_hours, raw_message FROM gold_support_tickets",
            target_column="raw_message",
            preset_key="ticket_triage",
            max_rows=3,
            output_table="demo_lakehouse.ops_analytics.batch_roundtrip_out",
        )

        assert len(res.writeback_sql) == 2
        assert res.writeback_sql[0].startswith("CREATE TABLE IF NOT EXISTS")
        assert res.writeback_sql[1].startswith("INSERT INTO")

        dry = client.execute_statements(res.writeback_sql, dry_run=True)
        assert dry["dry_run"] is True
        assert "batch_roundtrip_out" not in client.list_tables()

        applied = client.execute_statements(res.writeback_sql, dry_run=False)
        assert applied["dry_run"] is False
        assert applied["executed_count"] == 2
        assert "batch_roundtrip_out" in client.list_tables()

        persisted = client.query_df("SELECT * FROM batch_roundtrip_out")
        assert len(persisted) == 3
        assert set(res.dataframe.columns) == set(persisted.columns)
        assert list(persisted["ticket_id"]) == list(res.dataframe["ticket_id"])

        assert BatchAIRunner.generate_writeback_sql(pd.DataFrame(), "x.y.z") == []
