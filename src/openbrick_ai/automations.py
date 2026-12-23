"""No-Code Business Report Builder, Spark Job Failure Doctor, Webhook Dispatcher & Playbook Exporter."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
import yaml

from .llm import LLMEngine
from .test_data import _quote_col_ident
from .warehouse import BaseWarehouseClient


ALLOWED_AGGS = {"COUNT", "SUM", "AVG", "MIN", "MAX"}


@dataclass
class BusinessReportResult:
    sql_generated: str
    dataframe: pd.DataFrame
    executive_summary: str
    markdown_report: str


class BusinessReportBuilder:
    """Empowers non-technical teams (Ops, Finance, HR, Commercial) to pull insights without writing SQL."""

    def __init__(self, client: BaseWarehouseClient, llm: LLMEngine) -> None:
        self.client = client
        self.llm = llm

    def build_visual_report(
        self,
        table_name: str,
        group_by_col: str,
        metric_col: str,
        agg_func: str = "COUNT",
        filter_col: str = "",
        filter_value: str = "",
        top_n: int = 20,
    ) -> BusinessReportResult:
        safe_tbl = re.sub(r"[^a-zA-Z0-9_.]", "", table_name)
        raw_schema = self.client.get_table_schema(safe_tbl)
        # Preserve StopIteration contract when table does not exist or has no visible columns
        first_entry = next(iter(raw_schema))
        schema_cols = {c["name"] for c in raw_schema}

        numeric_prefixes = (
            "BIGINT",
            "INT",
            "INTEGER",
            "SMALLINT",
            "TINYINT",
            "DOUBLE",
            "FLOAT",
            "REAL",
            "DECIMAL",
            "NUMERIC",
            "NUMBER",
        )
        numeric_cols = [
            c["name"]
            for c in raw_schema
            if str(c.get("type", "")).upper().strip().startswith(numeric_prefixes)
        ]
        non_id_string_cols = [
            c["name"]
            for c in raw_schema
            if c["name"] not in numeric_cols
            and not c["name"].lower().endswith("_id")
            and c["name"].lower() != "id"
        ]
        preferred_dims = [
            col_name
            for col_name in non_id_string_cols
            if not any(
                skip in col_name.lower()
                for skip in ("email", "cpf", "phone", "telefone", "comentario", "observacao", "raw_message", "mensagem", "feedback", "data", "date")
            )
        ]

        if group_by_col in schema_cols:
            safe_group = group_by_col
        elif preferred_dims:
            safe_group = preferred_dims[0]
        elif non_id_string_cols:
            safe_group = non_id_string_cols[0]
        else:
            safe_group = first_entry["name"]

        safe_agg = agg_func.upper() if agg_func.upper() in ALLOWED_AGGS else "COUNT"

        if metric_col in schema_cols:
            safe_metric = metric_col
        else:
            non_id_numeric = [c for c in numeric_cols if not c.lower().endswith("_id") and c.lower() != "id"]
            if non_id_numeric:
                safe_metric = non_id_numeric[0]
            elif numeric_cols:
                safe_metric = numeric_cols[0]
            else:
                safe_metric = safe_group
                if safe_agg in {"SUM", "AVG"}:
                    safe_agg = "COUNT"

        q_group = _quote_col_ident(safe_group)
        q_metric = _quote_col_ident(safe_metric)
        metric_expr = "COUNT(*)" if safe_agg == "COUNT" else f"ROUND({safe_agg}({q_metric}), 2)"
        where_clause = ""
        if filter_col and filter_col in schema_cols and filter_value.strip():
            escaped_val = filter_value.strip().replace("'", "''")
            q_filter = _quote_col_ident(filter_col)
            where_clause = (
                f"\nWHERE CAST({q_filter} AS TEXT) LIKE '%{escaped_val}%'"
                if self.client.is_demo
                else f"\nWHERE CAST({q_filter} AS STRING) ILIKE '%{escaped_val}%'"
            )

        sql = (
            f"SELECT\n"
            f"  {q_group} AS segment,\n"
            f"  {metric_expr} AS metric_value\n"
            f"FROM {safe_tbl}"
            f"{where_clause}\n"
            f"GROUP BY {q_group}\n"
            f"ORDER BY metric_value DESC\n"
            f"LIMIT {int(top_n)}"
        )

        df = self.client.query_df(sql)
        preview_records = df.head(10).to_dict(orient="records")
        summary = self.llm.generate(
            f"Create a concise 3-bullet executive business summary for non-technical stakeholders based on this "
            f"aggregation from '{safe_tbl}' ({safe_agg} of '{safe_metric}' grouped by '{safe_group}'):\n{preview_records}",
            system_prompt="You are a clear, executive Business Intelligence & Automation advisor.",
        )

        md = (
            f"# 📊 Executive Snapshot — `{safe_tbl}`\n\n"
            f"**Dimension:** `{safe_group}` · **Metric:** `{safe_agg}({safe_metric})`\n\n"
            f"## 🧠 AI Executive Summary\n{summary}\n\n"
            f"## 📋 Top Results\n{self._df_to_markdown(df)}\n"
        )
        return BusinessReportResult(sql_generated=sql, dataframe=df, executive_summary=summary, markdown_report=md)

    @staticmethod
    def _df_to_markdown(df: pd.DataFrame) -> str:
        if df.empty:
            return "_No matching records found._"
        cols = list(df.columns)
        lines = [
            "| " + " | ".join(str(c) for c in cols) + " |",
            "| " + " | ".join("---" for _ in cols) + " |",
        ]
        for _, row in df.head(25).iterrows():
            lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
        return "\n".join(lines)


class JobFailureDoctor:
    """Diagnoses failed Databricks PySpark/SQL runs and recommends code + FinOps cluster fixes."""

    def __init__(self, client: BaseWarehouseClient, llm: LLMEngine) -> None:
        self.client = client
        self.llm = llm

    def diagnose_failed_jobs(self, custom_error_log: str = "") -> str:
        if custom_error_log.strip():
            diagnosis = self.llm.generate(
                f"Diagnose this Databricks Spark/SQL failure log, explain the root cause simply, "
                f"and provide the exact PySpark/SQL fix + cluster FinOps advice:\n\n{custom_error_log}"
            )
            return f"## 🩺 Custom Error Log Diagnosis\n\n{diagnosis}"

        runs = self.client.list_recent_failed_jobs(limit=5)
        if not runs:
            return "✅ No failed Databricks job runs detected in the recent window."

        sections = ["# 🩺 Databricks Failed Jobs & FinOps Diagnosis\n"]
        for run in runs:
            diag = self.llm.generate(
                f"Job '{run['job_name']}' on cluster '{run['cluster_spec']}' burned {run['dbu_burned']} DBUs "
                f"and failed with:\n{run['error_summary']}\n\nProvide root cause, exact fix, and DBU savings tip."
            )
            sections.append(
                f"## 🔴 `{run['job_name']}` (Run `{run['run_id']}` · `{run['dbu_burned']} DBUs`)\n"
                f"- **Cluster:** `{run['cluster_spec']}`\n"
                f"- **Raw Error:** `{run['error_summary'][:320]}`\n\n"
                f"{diag}\n\n---"
            )
        return "\n".join(sections)


class WebhookDispatcher:
    """Sends automated alerts and business reports from Databricks/Colab to Teams, Power Automate, Slack, or Discord."""

    @staticmethod
    def build_payload(title: str, summary: str, target_type: str = "generic", metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        metrics = metrics or {}
        t = target_type.lower().strip()
        if t in {"slack", "discord"}:
            key = "content" if t == "discord" else "text"
            return {key: f"*{title}*\n\n{summary}\n\n`Metrics:` `{json.dumps(metrics, ensure_ascii=False)}`"}
        if t in {"teams", "power-automate"}:
            return {
                "type": "message",
                "title": title,
                "summary": summary,
                "metrics": metrics,
                "source": "OpenBrick-AI Automation Suite",
            }
        return {"title": title, "summary": summary, "metrics": metrics, "source": "OpenBrick-AI"}

    @classmethod
    def send(
        cls,
        webhook_url: str,
        title: str,
        summary: str,
        target_type: str = "power-automate",
        metrics: Optional[Dict[str, Any]] = None,
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        payload = cls.build_payload(title, summary, target_type=target_type, metrics=metrics)
        if dry_run or not webhook_url.strip():
            return {
                "sent": False,
                "dry_run": True,
                "status": "DRY-RUN Payload Preview (paste a real Webhook URL and uncheck Dry-Run to dispatch live)",
                "payload": payload,
            }
        resp = requests.post(webhook_url.strip(), json=payload, timeout=12)
        return {
            "sent": resp.ok,
            "dry_run": False,
            "http_status": resp.status_code,
            "status": "Webhook dispatched successfully!" if resp.ok else f"Webhook returned HTTP {resp.status_code}",
            "payload": payload,
        }


def export_playbook_bundle(
    playbook_name: str,
    sql_query: str,
    task_type: str,
    threshold_rows: int = 1,
    webhook_target: str = "power-automate",
) -> Dict[str, str]:
    """Export a configured Colab UI automation as a standalone YAML + Python cron/GitHub Action playbook."""
    slug = re.sub(r"[^a-z0-9_-]", "-", playbook_name.lower().strip()) or "openbrick-watchdog"
    spec = {
        "name": playbook_name,
        "version": "1.0",
        "engine": "openbrick-ai",
        "task_type": task_type,
        "schedule_cron": "0 8 * * 1-5",
        "warehouse_query": sql_query.strip(),
        "alert_condition": {"min_rows": int(threshold_rows)},
        "notification": {"channel": webhook_target, "webhook_env": "OPENBRICK_WEBHOOK_URL"},
    }
    yaml_str = yaml.safe_dump(spec, sort_keys=False, allow_unicode=True)

    py_script = f'''"""Auto-generated by OpenBrick-AI — Standalone Scheduled Playbook ({slug})."""
import os
from openbrick_ai import DatabricksConfig, LLMConfig, LLMEngine, WebhookDispatcher, create_client

def main() -> None:
    cfg = DatabricksConfig(
        server_hostname=os.environ.get("DATABRICKS_HOST", ""),
        http_path=os.environ.get("DATABRICKS_HTTP_PATH", ""),
        access_token=os.environ.get("DATABRICKS_TOKEN", ""),
        demo_mode=not bool(os.environ.get("DATABRICKS_HOST")),
    )
    client = create_client(cfg)
    llm = LLMEngine(LLMConfig(provider=os.environ.get("OPENBRICK_LLM_PROVIDER", "smart-offline")))

    sql = """{sql_query.strip()}"""
    df = client.query_df(sql, limit=200)
    print(f"[{playbook_name}] Retrieved {{len(df)}} rows.")

    if len(df) >= {int(threshold_rows)}:
        summary = llm.generate(f"Summarize actionable alerts for these {{len(df)}} rows:\\n{{df.head(10).to_dict(orient='records')}}")
        res = WebhookDispatcher.send(
            webhook_url=os.environ.get("OPENBRICK_WEBHOOK_URL", ""),
            title="{playbook_name}",
            summary=summary,
            target_type="{webhook_target}",
            metrics={{"rows_matched": len(df)}},
            dry_run=not bool(os.environ.get("OPENBRICK_WEBHOOK_URL")),
        )
        print(res["status"])

if __name__ == "__main__":
    main()
'''
    return {"yaml": yaml_str, "python": py_script}
