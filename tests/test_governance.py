"""Offline tests for openbrick_ai.governance."""

from __future__ import annotations

from openbrick_ai.governance import GovernanceAuditor
from openbrick_ai.llm import LLMConfig, LLMEngine
from openbrick_ai.warehouse import DemoLakehouseClient


class TestGovernanceAuditor:
    def test_pii_detection_on_silver_customers_crm(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        auditor = GovernanceAuditor(client, llm)

        res = auditor.audit_tables(["silver_customers_crm"], sample_size=50)
        pii_by_col = dict(zip(res.summary_df["column"], res.summary_df["pii_classification"]))

        assert pii_by_col["cpf_documento"] == "CPF_BR"
        assert pii_by_col["customer_email"] == "EMAIL"
        assert pii_by_col["phone_whatsapp"] == "PHONE_BR"
        assert pii_by_col["full_name"] == "PERSON_NAME"
        assert pii_by_col["region"] == "NONE"
        assert res.pii_columns_found >= 4

    def test_audit_empty_list_audits_all_tables(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        auditor = GovernanceAuditor(client, llm)

        res = auditor.audit_tables([], sample_size=20)
        audited_tables = set(res.summary_df["table"].tolist())
        expected_tables = {f"{client.catalog}.{client.schema}.{t}" for t in client.list_tables()}
        assert audited_tables == expected_tables

    def test_mermaid_er_markdown_and_unity_catalog_ddl_and_apply(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        auditor = GovernanceAuditor(client, llm)

        res = auditor.audit_tables(["silver_customers_crm", "gold_support_tickets"], sample_size=25)

        assert res.mermaid_diagram.startswith("erDiagram")
        assert "SILVER_CUSTOMERS_CRM {" in res.mermaid_diagram
        assert "GOLD_SUPPORT_TICKETS {" in res.mermaid_diagram

        assert "# 📚 Lakehouse Data Dictionary & LGPD Governance Report" in res.markdown_dictionary
        assert "`CPF_BR`" in res.markdown_dictionary
        assert "`EMAIL`" in res.markdown_dictionary

        ddl_text = "\n".join(res.unity_catalog_sql)
        assert "COMMENT ON TABLE" in ddl_text
        assert "ALTER COLUMN cpf_documento COMMENT" in ddl_text
        assert "SET TAGS ('pii' = 'CPF_BR', 'lgpd_restricted' = 'true')" in ddl_text

        apply_res = client.execute_statements(res.unity_catalog_sql, dry_run=False)
        assert apply_res["dry_run"] is False
        assert apply_res["executed_count"] == len(res.unity_catalog_sql)

        updated_schema = {c["name"]: c["comment"] for c in client.get_table_schema("silver_customers_crm")}
        assert "[LGPD/PII: CPF_BR]" in updated_schema["cpf_documento"]
