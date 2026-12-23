"""Batch AI Studio: Zero-DBU alternative to Databricks ai_query() running on Colab GPU or external LLMs."""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from .llm import LLMEngine
from .warehouse import BaseWarehouseClient


BATCH_PRESETS: Dict[str, Dict[str, str]] = {
    "ticket_triage": {
        "label": "Ticket & Incident Triage (Category + Urgency + Action)",
        "prompt": (
            "Analyze this operational ticket/message and classify it into JSON keys "
            "'category', 'urgency' (CRITICAL|HIGH|NORMAL), 'sentiment', and 'recommended_action':\n\n"
            "{{text}}"
        ),
    },
    "sentiment_analysis": {
        "label": "Customer / Team Sentiment & Confidence Score",
        "prompt": (
            "Evaluate the sentiment of the text below and return JSON keys "
            "'sentiment' (positive|neutral|negative) and 'confidence' (0.0 to 1.0):\n\n"
            "{{text}}"
        ),
    },
    "pii_redaction": {
        "label": "LGPD / GDPR Smart PII Redaction (Mask CPF, Email, Phone)",
        "prompt": "MASK_PII_DETERMINISTIC_AND_AI",
    },
    "custom_prompt": {
        "label": "Custom Prompt Template (use {{column_name}} placeholders)",
        "prompt": "Extract key insights as JSON keys 'summary' and 'tag' from: {{text}}",
    },
}


CPF_RE = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2}\)?[\s-]?)?\d{4,5}[\s-]?\d{4}\b")


def redact_pii_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = CPF_RE.sub("[CPF_REDACTED]", text)
    text = EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    text = PHONE_RE.sub("[PHONE_REDACTED]", text)
    return text


def render_row_template(template: str, row: Dict[str, Any], primary_col: str) -> str:
    rendered = template.replace("{{text}}", str(row.get(primary_col, "")))
    for k, v in row.items():
        rendered = rendered.replace(f"{{{{{k}}}}}", "" if v is None else str(v))
    return rendered


@dataclass
class BatchRunResult:
    dataframe: pd.DataFrame
    rows_processed: int
    elapsed_sec: float
    estimated_tokens: int
    estimated_dbu_usd_saved: float
    writeback_sql: List[str]


class BatchAIRunner:
    """Executes bulk row-level AI transformations outside Databricks Model Serving."""

    def __init__(self, client: BaseWarehouseClient, llm: LLMEngine) -> None:
        self.client = client
        self.llm = llm

    def run_batch(
        self,
        source_sql: str,
        target_column: str,
        preset_key: str = "ticket_triage",
        custom_template: str = "",
        max_rows: int = 50,
        max_workers: int = 4,
        output_table: str = "",
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> BatchRunResult:
        df = self.client.query_df(source_sql, limit=max_rows)
        if df.empty:
            return BatchRunResult(df, 0, 0.0, 0, 0.0, [])

        if target_column not in df.columns:
            target_column = df.columns[-1]

        preset = BATCH_PRESETS.get(preset_key, BATCH_PRESETS["custom_prompt"])
        template = custom_template.strip() if (preset_key == "custom_prompt" and custom_template.strip()) else preset["prompt"]

        start = time.perf_counter()
        records = df.to_dict(orient="records")

        def _process_one(idx_row: tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
            idx, row = idx_row
            if preset_key == "pii_redaction":
                masked: Dict[str, Any] = {}
                for col_name, val in row.items():
                    if isinstance(val, str):
                        red = redact_pii_text(val)
                        if red != val or col_name == target_column:
                            masked[f"{col_name}_redacted"] = red
                if not masked:
                    masked[f"{target_column}_redacted"] = redact_pii_text(row.get(target_column, ""))
                return masked

            prompt = render_row_template(template, row, target_column)
            parsed = self.llm.generate_json(
                prompt,
                system_prompt="You are an enterprise batch data enrichment engine. Respond ONLY with flat JSON key-values.",
            )
            return {f"ai_{k}": v for k, v in parsed.items()}

        enriched_cols: List[Dict[str, Any]] = [{} for _ in records]
        workers = max(1, min(int(max_workers), 8))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_count, (idx, res) in enumerate(
                zip(range(len(records)), pool.map(_process_one, enumerate(records))),
                start=1,
            ):
                enriched_cols[idx] = res
                if progress_cb:
                    progress_cb(done_count / len(records), f"Processed {done_count}/{len(records)} rows")

        ai_df = pd.DataFrame(enriched_cols)
        result_df = pd.concat([df.reset_index(drop=True), ai_df.reset_index(drop=True)], axis=1)
        elapsed = round(time.perf_counter() - start, 3)

        target_tbl = output_table.strip() or f"{self.client.catalog}.{self.client.schema}.ai_enriched_output"
        writeback_sql = self.generate_writeback_sql(result_df, target_tbl)

        return BatchRunResult(
            dataframe=result_df,
            rows_processed=len(result_df),
            elapsed_sec=elapsed,
            estimated_tokens=self.llm.total_tokens_est,
            estimated_dbu_usd_saved=self.llm.estimated_dbu_usd_saved,
            writeback_sql=writeback_sql,
        )

    @staticmethod
    def generate_writeback_sql(df: pd.DataFrame, full_table_name: str) -> List[str]:
        """Generate clean Delta Lake CREATE TABLE + batched INSERT INTO statements for write-back."""
        if df.empty:
            return []

        col_defs: List[str] = []
        for col in df.columns:
            safe_col = re.sub(r"[^a-zA-Z0-9_]", "_", str(col))
            dtype = df[col].dtype
            if pd.api.types.is_integer_dtype(dtype):
                sql_type = "BIGINT"
            elif pd.api.types.is_float_dtype(dtype):
                sql_type = "DOUBLE"
            else:
                sql_type = "STRING"
            col_defs.append(f"  {safe_col} {sql_type}")

        create_stmt = f"CREATE TABLE IF NOT EXISTS {full_table_name} (\n" + ",\n".join(col_defs) + "\n);"

        value_rows: List[str] = []
        for _, row in df.iterrows():
            vals: List[str] = []
            for v in row.tolist():
                if v is None or (isinstance(v, float) and pd.isna(v)):
                    vals.append("NULL")
                elif isinstance(v, (int, float)) and not isinstance(v, bool):
                    vals.append(str(v))
                else:
                    escaped = str(v).replace("'", "''")
                    vals.append(f"'{escaped}'")
            value_rows.append("  (" + ", ".join(vals) + ")")

        insert_stmt = f"INSERT INTO {full_table_name} VALUES\n" + ",\n".join(value_rows) + ";"
        return [create_stmt, insert_stmt]
