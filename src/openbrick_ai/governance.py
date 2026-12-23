"""Bulk Governance, Unity Catalog Auto-Documentation & LGPD/GDPR PII Scanner."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List

import pandas as pd

from .llm import LLMEngine
from .warehouse import BaseWarehouseClient


PII_PATTERNS = {
    "CPF_BR": re.compile(r"^\d{3}\.?\d{3}\.?\d{3}-?\d{2}$"),
    "CNPJ_BR": re.compile(r"^\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}$"),
    "EMAIL": re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"),
    "PHONE_BR": re.compile(r"^(?:\+?55[\s-]?)?(?:\(?\d{2}\)?[\s-]?)?\d{4,5}[\s-]?\d{4}$"),
    "IPV4": re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$"),
}

SENSITIVE_NAME_HINTS = {
    "cpf": "CPF_BR",
    "cnpj": "CNPJ_BR",
    "documento": "GOV_ID",
    "email": "EMAIL",
    "e_mail": "EMAIL",
    "phone": "PHONE",
    "telefone": "PHONE",
    "whatsapp": "PHONE",
    "celular": "PHONE",
    "full_name": "PERSON_NAME",
    "nome": "PERSON_NAME",
    "salary": "FINANCIAL_SENSITIVE",
    "salario": "FINANCIAL_SENSITIVE",
    "token": "SECRET_CREDENTIAL",
    "password": "SECRET_CREDENTIAL",
    "senha": "SECRET_CREDENTIAL",
}

FRIENDLY_COL_DESCRIPTIONS = {
    "id": "Unique identifier key for the record.",
    "created_at": "Timestamp/date when the record was created.",
    "usage_date": "Reference date of platform resource usage.",
    "department": "Business department or cost center requesting the action.",
    "channel": "Origin communication channel (Teams, Slack, Portal, Email).",
    "sla_hours": "Elapsed service-level agreement time in hours.",
    "status": "Current lifecycle status of the operational item.",
    "raw_message": "Unstructured user text payload submitted in the request.",
    "region": "Geographic macro-region associated with the account.",
    "plan_tier": "Commercial subscription tier contracted by the customer.",
    "monthly_spend_brl": "Recurring monthly spend measured in Brazilian Reais (BRL).",
    "churn_risk_score": "Predictive churn probability score ranging from 0.0 (low) to 1.0 (high).",
    "dbu_consumed": "Total Databricks Units (DBUs) consumed during the billing window.",
    "estimated_cost_usd": "Estimated cloud + Databricks DBU cost in USD.",
    "idle_pct": "Percentage of cluster uptime spent idle without active Spark tasks.",
}


@dataclass
class GovernanceAuditResult:
    summary_df: pd.DataFrame
    markdown_dictionary: str
    mermaid_diagram: str
    unity_catalog_sql: List[str]
    pii_columns_found: int


class GovernanceAuditor:
    """Scans multiple Lakehouse tables in batch to generate Unity Catalog docs, quality stats, and LGPD PII tags."""

    def __init__(self, client: BaseWarehouseClient, llm: LLMEngine) -> None:
        self.client = client
        self.llm = llm

    def audit_tables(self, table_names: List[str], sample_size: int = 100) -> GovernanceAuditResult:
        if not table_names:
            table_names = self.client.list_tables()

        summary_rows: List[Dict[str, Any]] = []
        uc_sql: List[str] = []
        md_sections: List[str] = [
            "# 📚 Lakehouse Data Dictionary & LGPD Governance Report",
            "_Generated automatically by **OpenBrick-AI** (Zero Model-Serving DBUs)_\n",
        ]
        mermaid_lines: List[str] = ["erDiagram"]
        pii_total = 0

        for tbl in table_names:
            short_tbl = tbl.split(".")[-1]
            full_tbl = tbl if "." in tbl else f"{self.client.catalog}.{self.client.schema}.{short_tbl}"
            schema_cols = self.client.get_table_schema(tbl)
            sample_df = self.client.query_df(f"SELECT * FROM {tbl}", limit=sample_size)
            row_count = len(sample_df)

            ai_meta = self.llm.generate_json(
                f"Generate JSON key 'table_description' (1 concise sentence) for Databricks table '{short_tbl}' "
                f"with columns: {[c['name'] for c in schema_cols]}."
            )
            tbl_desc = str(ai_meta.get("table_description") or f"Curated Lakehouse table {short_tbl}.").replace("'", "''")
            uc_sql.append(f"COMMENT ON TABLE {full_tbl} IS '{tbl_desc}';")

            md_sections.append(f"## Table `{full_tbl}`")
            md_sections.append(f"> {tbl_desc}\n")
            md_sections.append("| Column | Type | Null % | Distinct | PII / LGPD Tag | Description |")
            md_sections.append("| :--- | :--- | :---: | :---: | :---: | :--- |")

            mermaid_lines.append(f"    {short_tbl.upper()} {{")

            for col_info in schema_cols:
                col = col_info["name"]
                col_type = col_info["type"]
                null_pct = 0.0
                distinct_cnt = 0
                pii_tag = "NONE"

                if col in sample_df.columns and row_count > 0:
                    series = sample_df[col]
                    null_pct = round(float(series.isna().mean() * 100.0), 1)
                    distinct_cnt = int(series.nunique(dropna=True))
                    pii_tag = self._detect_pii(col, series)

                if pii_tag != "NONE":
                    pii_total += 1

                desc = col_info.get("comment") or self._describe_column(col, pii_tag)
                safe_desc = desc.replace("'", "''")

                uc_sql.append(f"ALTER TABLE {full_tbl} ALTER COLUMN {col} COMMENT '{safe_desc}';")
                if pii_tag != "NONE":
                    uc_sql.append(
                        f"ALTER TABLE {full_tbl} ALTER COLUMN {col} SET TAGS ('pii' = '{pii_tag}', 'lgpd_restricted' = 'true');"
                    )

                badge = f"⚠️ `{pii_tag}`" if pii_tag != "NONE" else "✅ Public/Internal"
                md_sections.append(f"| `{col}` | `{col_type}` | {null_pct}% | {distinct_cnt} | {badge} | {desc} |")
                clean_mermaid_type = re.sub(r"[^a-zA-Z0-9]", "", col_type) or "STRING"
                mermaid_lines.append(f"        {clean_mermaid_type} {col}")

                summary_rows.append(
                    {
                        "table": full_tbl,
                        "column": col,
                        "type": col_type,
                        "null_pct": null_pct,
                        "distinct_sample": distinct_cnt,
                        "pii_classification": pii_tag,
                        "auto_description": desc,
                    }
                )

            mermaid_lines.append("    }")
            md_sections.append("")

        return GovernanceAuditResult(
            summary_df=pd.DataFrame(summary_rows),
            markdown_dictionary="\n".join(md_sections),
            mermaid_diagram="\n".join(mermaid_lines),
            unity_catalog_sql=uc_sql,
            pii_columns_found=pii_total,
        )

    @staticmethod
    def _detect_pii(col_name: str, series: pd.Series) -> str:
        low_col = col_name.lower()
        non_null = [str(v).strip() for v in series.dropna().head(25).tolist() if str(v).strip()]
        for label, pattern in PII_PATTERNS.items():
            if non_null and sum(1 for v in non_null if pattern.match(v)) >= max(1, len(non_null) // 2):
                return label
        for hint, tag in SENSITIVE_NAME_HINTS.items():
            if hint in low_col:
                return tag
        return "NONE"

    @staticmethod
    def _describe_column(col_name: str, pii_tag: str) -> str:
        low = col_name.lower()
        if low in FRIENDLY_COL_DESCRIPTIONS:
            base = FRIENDLY_COL_DESCRIPTIONS[low]
        elif low.endswith("_id"):
            entity = low[:-3].replace("_", " ")
            base = f"Primary or foreign identifier for {entity}."
        else:
            human = low.replace("_", " ").capitalize()
            base = f"{human} attribute recorded in the Lakehouse."
        if pii_tag != "NONE":
            return f"[LGPD/PII: {pii_tag}] {base}"
        return base
