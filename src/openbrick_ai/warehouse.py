"""Unified Databricks SQL Warehouse & Local Demo Lakehouse connector with SQL Guardrails."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests


FORBIDDEN_READONLY_PATTERNS = re.compile(
    r"^\s*(DROP|TRUNCATE|DELETE|UPDATE|INSERT|MERGE|ALTER|CREATE|REPLACE|GRANT|REVOKE|COPY|OPTIMIZE|VACUUM)\b",
    re.IGNORECASE | re.MULTILINE,
)

DANGEROUS_MULTI_STMT = re.compile(
    r";\s*(DROP|TRUNCATE|DELETE|UPDATE|INSERT|MERGE|ALTER|CREATE|REPLACE|GRANT|REVOKE)\b",
    re.IGNORECASE,
)

DANGEROUS_CTE_DML = re.compile(
    r"\)\s*(DROP|TRUNCATE|DELETE|UPDATE|INSERT|MERGE|ALTER|CREATE|REPLACE|GRANT|REVOKE)\b",
    re.IGNORECASE,
)

_SQL_COMMENTS_RE = re.compile(r"(--[^\n]*)|(/\*[\s\S]*?\*/)")
_SQL_LITERALS_RE = re.compile(r"('(?:''|[^'])*')|(\"(?:\"\"|[^\"])*\")|(`[^`]*`)")
_SINGLE_QUOTED_RE = re.compile(r"('(?:''|[^'])*')")


def _transform_unquoted_sql(sql: str, transform_fn: Any) -> str:
    """Apply a SQL token transformation only outside single-quoted string literals."""
    parts = _SINGLE_QUOTED_RE.split(sql)
    return "".join(part if idx % 2 == 1 else transform_fn(part) for idx, part in enumerate(parts))


class SQLGuardrailError(PermissionError):
    """Raised when a SQL statement violates active read-only guardrails."""


def validate_sql_safety(sql: str, read_only: bool = True) -> str:
    """Validate SQL statement against destructive operations when read_only is active."""
    cleaned = (sql or "").strip()
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")

    # Strip SQL comments (including trailing -- comments without newline) and mask quoted literals
    no_comments = _SQL_COMMENTS_RE.sub(" ", cleaned).strip()
    inspected = _SQL_LITERALS_RE.sub(" '' ", no_comments).strip()
    if read_only:
        if (
            FORBIDDEN_READONLY_PATTERNS.search(inspected)
            or DANGEROUS_MULTI_STMT.search(inspected)
            or DANGEROUS_CTE_DML.search(inspected)
        ):
            raise SQLGuardrailError(
                "Blocked by Read-Only Guardrail: destructive or write SQL statements are disabled. "
                "Disable Read-Only mode or use Dry-Run preview for governance/write-back statements."
            )
    return cleaned


@dataclass
class DatabricksConfig:
    """Connection parameters for a Databricks SQL Warehouse & Workspace REST API."""

    server_hostname: str = ""
    http_path: str = ""
    access_token: str = ""
    catalog: str = "main"
    schema: str = "default"
    read_only: bool = True
    demo_mode: bool = True

    @property
    def clean_hostname(self) -> str:
        host = self.server_hostname.strip()
        host = re.sub(r"^https?://", "", host)
        return host.rstrip("/")


class BaseWarehouseClient:
    """Interface shared between real Databricks SQL Warehouses and the instant Demo Lakehouse."""

    is_demo: bool = False

    def test_connection(self) -> Tuple[bool, str]:
        raise NotImplementedError

    def list_tables(self) -> List[str]:
        raise NotImplementedError

    def get_table_schema(self, table_name: str) -> List[Dict[str, str]]:
        raise NotImplementedError

    def query_df(self, sql: str, limit: Optional[int] = None, bypass_readonly: bool = False) -> pd.DataFrame:
        raise NotImplementedError

    def execute_statements(self, statements: List[str], dry_run: bool = True) -> Dict[str, Any]:
        raise NotImplementedError

    def list_recent_failed_jobs(self, limit: int = 5) -> List[Dict[str, Any]]:
        raise NotImplementedError


class DemoLakehouseClient(BaseWarehouseClient):
    """In-memory SQLite Lakehouse simulating Bronze/Silver/Gold Databricks tables and failed Spark jobs.

    Allows anyone on Google Colab, GitHub, Reddit, or LinkedIn to test every feature in 1 click
    before pasting corporate Databricks credentials.
    """

    is_demo = True

    def __init__(self, read_only: bool = True) -> None:
        self.read_only = read_only
        self.catalog = "demo_lakehouse"
        self.schema = "ops_analytics"
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._register_spark_compat_functions()
        self._comments: Dict[str, str] = {}
        self._seed_demo_data()

    def _register_spark_compat_functions(self) -> None:
        """Register Databricks/Spark SQL complex constructor functions (ARRAY, MAP, NAMED_STRUCT) in SQLite."""
        self._conn.create_function(
            "ARRAY",
            -1,
            lambda *args: json.dumps(list(args), ensure_ascii=False),
        )
        self._conn.create_function(
            "MAP",
            -1,
            lambda *args: json.dumps(
                {str(args[i]): args[i + 1] for i in range(0, len(args) - 1, 2)},
                ensure_ascii=False,
            ),
        )
        self._conn.create_function(
            "NAMED_STRUCT",
            -1,
            lambda *args: json.dumps(
                {str(args[i]): args[i + 1] for i in range(0, len(args) - 1, 2)},
                ensure_ascii=False,
            ),
        )

    def _seed_demo_data(self) -> None:
        cur = self._conn.cursor()

        # 1. Gold IT & Business Support Tickets (ideal for Batch AI Triage & No-Code Reports)
        cur.execute(
            """
            CREATE TABLE gold_support_tickets (
                ticket_id TEXT PRIMARY KEY,
                created_at TEXT,
                department TEXT,
                channel TEXT,
                sla_hours REAL,
                status TEXT,
                raw_message TEXT
            )
            """
        )
        tickets = [
            ("TCK-1001", "2026-12-18", "Financeiro", "Teams", 6.5, "Open", "Urgente: job de fechamento fiscal travou no cluster de produção com erro de memória e a diretoria precisa do DRE até 18h!"),
            ("TCK-1002", "2026-12-18", "RH / P&C", "Portal", 1.2, "Resolved", "Novo colaborador João Silva entrou hoje e precisa de acesso de leitura ao catálogo silver_people no Databricks."),
            ("TCK-1003", "2026-12-19", "Comercial", "Slack", 4.8, "Open", "Dashboard de vendas regionais está com números zerados desde ontem à noite após atualização da tabela bronze_orders."),
            ("TCK-1004", "2026-12-19", "Operações", "Email", 9.4, "Escalated", "Pipeline de estoque duplicou 14.000 registros no warehouse principal, precisamos reverter o merge imediatamente."),
            ("TCK-1005", "2026-12-20", "SecOps", "Teams", 0.8, "Open", "Alerta: detectamos token pessoal expirado tentando autenticar 340 vezes no SQL Warehouse de analytics."),
            ("TCK-1006", "2026-12-20", "Marketing", "Portal", 2.1, "Resolved", "Gostaria de exportar a base segmentada de campanhas do Q4 em Excel sem depender de query SQL manual toda sexta-feira."),
            ("TCK-1007", "2026-12-21", "Engenharia", "Slack", 7.9, "Open", "Cluster interactive-ds-large ficou ligado 16 horas ocioso no fim de semana consumindo DBUs acima do orçamento."),
            ("TCK-1008", "2026-12-22", "Atendimento", "Email", 3.5, "Open", "Clientes reclamando de lentidão na consulta de pedidos; latência da view gold_customer_orders passou de 2s para 28s."),
        ]
        cur.executemany("INSERT INTO gold_support_tickets VALUES (?, ?, ?, ?, ?, ?, ?)", tickets)

        # 2. Silver Customers CRM (with synthetic Brazilian PII for LGPD/GDPR Governance Scanner)
        cur.execute(
            """
            CREATE TABLE silver_customers_crm (
                customer_id INTEGER PRIMARY KEY,
                full_name TEXT,
                cpf_documento TEXT,
                customer_email TEXT,
                phone_whatsapp TEXT,
                region TEXT,
                plan_tier TEXT,
                monthly_spend_brl REAL,
                churn_risk_score REAL
            )
            """
        )
        customers = [
            (101, "Mariana Costa", "394.812.650-19", "mariana.costa@empresa-exemplo.com.br", "+55 11 98765-4321", "Sudeste", "Enterprise", 18500.0, 0.12),
            (102, "Rafael Oliveira", "128.459.302-88", "rafael.oliveira@logistica-sul.com.br", "+55 41 99123-8877", "Sul", "Pro", 6400.0, 0.68),
            (103, "Camila Ferreira", "741.205.998-04", "camila@varejo-nordeste.com.br", "+55 81 99811-2233", "Nordeste", "Enterprise", 24900.0, 0.08),
            (104, "Bruno Almeida", "552.930.114-72", "bruno.almeida@techcentro.io", "+55 61 98444-1029", "Centro-Oeste", "Starter", 1490.0, 0.81),
            (105, "Juliana Mendes", None, "juliana.mendes@industria-sp.com.br", "+55 19 99771-3344", "Sudeste", "Pro", 8200.0, 0.24),
            (106, "Thiago Ribeiro", "819.334.710-55", None, "+55 31 98822-5566", "Sudeste", "Enterprise", 31200.0, 0.15),
        ]
        cur.executemany("INSERT INTO silver_customers_crm VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", customers)

        # 3. Gold FinOps Databricks DBU Consumption (for Business Reports, Charts & Cost Watchdogs)
        cur.execute(
            """
            CREATE TABLE gold_finops_dbu_usage (
                usage_date TEXT,
                workspace_env TEXT,
                workload_type TEXT,
                team_owner TEXT,
                cluster_name TEXT,
                dbu_consumed REAL,
                estimated_cost_usd REAL,
                idle_pct REAL
            )
            """
        )
        finops = [
            ("2026-12-18", "prod", "All-Purpose Compute", "Data Science", "ds-interactive-xlarge", 420.5, 231.28, 62.0),
            ("2026-12-18", "prod", "Jobs Compute", "Data Engineering", "job-elt-orders-hourly", 115.0, 34.50, 8.0),
            ("2026-12-19", "prod", "SQL Warehouse", "BI & Commercial", "wh-serverless-bi", 190.2, 133.14, 15.0),
            ("2026-12-19", "prod", "All-Purpose Compute", "Data Science", "ds-interactive-xlarge", 465.0, 255.75, 71.5),
            ("2026-12-20", "staging", "All-Purpose Compute", "Analytics", "stg-shared-cluster", 210.0, 115.50, 84.0),
            ("2026-12-21", "prod", "Model Serving", "Customer Ops", "llm-ticket-classifier", 390.0, 273.00, 35.0),
            ("2026-12-22", "prod", "Jobs Compute", "Finance", "job-closing-monthly", 142.8, 42.84, 5.0),
        ]
        cur.executemany("INSERT INTO gold_finops_dbu_usage VALUES (?, ?, ?, ?, ?, ?, ?, ?)", finops)
        self._conn.commit()

    def test_connection(self) -> Tuple[bool, str]:
        tables = self.list_tables()
        return True, f"Connected to Instant Demo Lakehouse ({self.catalog}.{self.schema}) — {len(tables)} tables ready."

    def list_tables(self) -> List[str]:
        cur = self._conn.cursor()
        rows = cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
        return [r[0] for r in rows]

    def get_table_schema(self, table_name: str) -> List[Dict[str, str]]:
        safe_table = re.sub(r"[^a-zA-Z0-9_]", "", table_name.split(".")[-1])
        cur = self._conn.cursor()
        rows = cur.execute(f"PRAGMA table_info({safe_table})").fetchall()
        return [
            {
                "name": r[1],
                "type": r[2] or "STRING",
                "comment": self._comments.get(f"{safe_table}.{r[1]}", ""),
            }
            for r in rows
        ]

    def query_df(self, sql: str, limit: Optional[int] = None, bypass_readonly: bool = False) -> pd.DataFrame:
        enforce_ro = self.read_only and not bypass_readonly
        cleaned = validate_sql_safety(sql, read_only=enforce_ro)
        # Normalize 3-part (and schema-qualified 2-part) Unity Catalog table names outside string literals
        known_tables = sorted(self.list_tables(), key=len, reverse=True)
        if known_tables:
            safe_sch = re.escape(self.schema)

            def _norm_query_tables(chunk: str) -> str:
                for tbl in known_tables:
                    esc_tbl = re.escape(tbl)
                    chunk = re.sub(
                        rf"`?[a-zA-Z0-9_]+`?\.`?[a-zA-Z0-9_]+`?\.`?({esc_tbl})`?(?![a-zA-Z0-9_`])",
                        r"\1",
                        chunk,
                    )
                    chunk = re.sub(
                        rf"`?(?:{safe_sch}|default)`?\.`?({esc_tbl})`?(?![a-zA-Z0-9_`])",
                        r"\1",
                        chunk,
                        flags=re.IGNORECASE,
                    )
                return chunk

            cleaned = _transform_unquoted_sql(cleaned, _norm_query_tables)
        if limit and re.match(r"^\s*SELECT\b", cleaned, re.IGNORECASE) and "LIMIT" not in cleaned.upper():
            cleaned = cleaned.rstrip(";") + f" LIMIT {int(limit)}"
        return pd.read_sql_query(cleaned, self._conn)

    def execute_statements(self, statements: List[str], dry_run: bool = True) -> Dict[str, Any]:
        executed: List[str] = []
        if dry_run:
            return {
                "dry_run": True,
                "executed_count": 0,
                "preview_count": len(statements),
                "status": "DRY-RUN PREVIEW (no changes applied to warehouse)",
                "statements": statements,
            }

        cur = self._conn.cursor()
        for stmt in statements:
            s = stmt.strip()
            if not s:
                continue
            # Simulate Unity Catalog COMMENT ON / ALTER TABLE ... COMMENT in SQLite demo
            m_col = re.search(
                r"ALTER\s+TABLE\s+([^\s]+)\s+ALTER\s+COLUMN\s+([^\s]+)\s+COMMENT\s+'((?:''|[^'])*)'",
                s,
                re.IGNORECASE,
            )
            m_tbl = re.search(r"COMMENT\s+ON\s+TABLE\s+([^\s]+)\s+IS\s+'((?:''|[^'])*)'", s, re.IGNORECASE)
            if m_col:
                tbl_short = m_col.group(1).strip("`").split(".")[-1].strip("`")
                col_short = m_col.group(2).strip("`")
                self._comments[f"{tbl_short}.{col_short}"] = m_col.group(3).replace("''", "'")
                executed.append(s)
            elif m_tbl or re.search(r"^\s*ALTER\s+TABLE\b[\s\S]*\bSET\s+TAGS\b", s, re.IGNORECASE):
                executed.append(s)
            else:
                m_drop = re.match(r"^\s*DROP\s+TABLE\s+(?:IF\s+EXISTS\s+)?([^\s;]+)", s, re.IGNORECASE)
                if m_drop:
                    dropped_short = m_drop.group(1).strip("`").split(".")[-1].strip("`")
                    for key in [k for k in self._comments if k.startswith(f"{dropped_short}.")]:
                        del self._comments[key]

                # Normalize 3-part/2-part table references and ANSI typed literals only outside string literals
                is_ddl = bool(re.match(r"^\s*(?:CREATE|ALTER)\s+TABLE\b", s, re.IGNORECASE))
                safe_sch = re.escape(self.schema)

                def _adapt_unquoted(chunk: str) -> str:
                    out = re.sub(
                        r"`?[a-zA-Z0-9_]+`?\.`?[a-zA-Z0-9_]+`?\.`?([a-zA-Z0-9_]+)`?(?![a-zA-Z0-9_`])",
                        r"\1",
                        chunk,
                    )
                    out = re.sub(
                        rf"`?(?:{safe_sch}|default)`?\.`?([a-zA-Z0-9_]+)`?(?![a-zA-Z0-9_`])",
                        r"\1",
                        out,
                        flags=re.IGNORECASE,
                    )
                    out = re.sub(r"\b(?:DATE|TIMESTAMP)\s+$", "", out, flags=re.IGNORECASE)
                    if is_ddl:
                        while re.search(r"\b(?:ARRAY|MAP|STRUCT)\s*<[^<>]*>", out, flags=re.IGNORECASE):
                            out = re.sub(r"\b(?:ARRAY|MAP|STRUCT)\s*<[^<>]*>", "TEXT", out, flags=re.IGNORECASE)
                        out = re.sub(r"\bSTRING\b", "TEXT", out, flags=re.IGNORECASE)
                        out = re.sub(r"\bDOUBLE\b", "REAL", out, flags=re.IGNORECASE)
                    return out

                s_sqlite = _transform_unquoted_sql(s, _adapt_unquoted)
                cur.execute(s_sqlite)
                executed.append(s)
        self._conn.commit()
        return {
            "dry_run": False,
            "executed_count": len(executed),
            "status": f"Successfully applied {len(executed)} statements to Demo Lakehouse.",
            "statements": executed,
        }

    def list_recent_failed_jobs(self, limit: int = 5) -> List[Dict[str, Any]]:
        return [
            {
                "run_id": 9841201,
                "job_name": "job_gold_fiscal_closing_daily",
                "cluster_spec": "4x i3.xlarge (Standard_DS3_v2) · Auto-termination: OFF",
                "duration_sec": 4120,
                "dbu_burned": 38.4,
                "error_summary": "org.apache.spark.SparkException: Job aborted due to stage failure: java.lang.OutOfMemoryError: Java heap space during SortMergeJoin on key 'company_branch_id' (94% of rows have NULL or '0001').",
            },
            {
                "run_id": 9841187,
                "job_name": "job_silver_inventory_merge",
                "cluster_spec": "2x i3.large · Photon: OFF",
                "duration_sec": 910,
                "dbu_burned": 11.2,
                "error_summary": "io.delta.exceptions.ConcurrentAppendException: Files were added to the root of the table by a concurrent update (job_bronze_to_silver_stream) while MERGE INTO silver.inventory was running.",
            },
            {
                "run_id": 9841102,
                "job_name": "job_customer_churn_batch_ai_query",
                "cluster_spec": "Serverless SQL + Model Serving ai_query()",
                "duration_sec": 2650,
                "dbu_burned": 96.5,
                "error_summary": "DATABRICKS_MODEL_SERVING_RATE_LIMIT (HTTP 429): Endpoint 'databricks-meta-llama-3-70b' exceeded provisioned throughput tokens/min while processing 45,000 support rows.",
            },
        ][:limit]


class DatabricksWarehouseClient(BaseWarehouseClient):
    """Production Databricks SQL Warehouse + Workspace REST API client."""

    is_demo = False

    def __init__(self, config: DatabricksConfig) -> None:
        self.config = config
        self.read_only = config.read_only
        self.catalog = config.catalog or "main"
        self.schema = config.schema or "default"

    def _connect(self):
        try:
            from databricks import sql as dbsql
        except ImportError as exc:
            raise RuntimeError(
                "Package 'databricks-sql-connector' is required for live Databricks connections. "
                "Install it with: pip install databricks-sql-connector"
            ) from exc

        if not (self.config.clean_hostname and self.config.http_path and self.config.access_token):
            raise ValueError("Server Hostname, HTTP Path, and Personal Access Token are all required.")

        return dbsql.connect(
            server_hostname=self.config.clean_hostname,
            http_path=self.config.http_path.strip(),
            access_token=self.config.access_token.strip(),
        )

    def test_connection(self) -> Tuple[bool, str]:
        try:
            df = self.query_df("SELECT current_user() AS user, current_catalog() AS cat, current_schema() AS sch")
            row = df.iloc[0].to_dict() if not df.empty else {}
            return (
                True,
                f"Connected to Databricks ({self.config.clean_hostname}) as {row.get('user', 'authenticated')} "
                f"[{self.catalog}.{self.schema}]",
            )
        except Exception as exc:
            return False, f"Connection failed: {exc}"

    def list_tables(self) -> List[str]:
        sql = f"SHOW TABLES IN `{self.catalog}`.`{self.schema}`"
        df = self.query_df(sql)
        if "tableName" in df.columns:
            return [f"{self.catalog}.{self.schema}.{t}" for t in df["tableName"].tolist()]
        if not df.empty:
            return df.iloc[:, 0].astype(str).tolist()
        return []

    def get_table_schema(self, table_name: str) -> List[Dict[str, str]]:
        full_name = table_name if "." in table_name else f"{self.catalog}.{self.schema}.{table_name}"
        df = self.query_df(f"DESCRIBE TABLE {full_name}")
        cols: List[Dict[str, str]] = []
        for _, row in df.iterrows():
            raw_col = row.get("col_name")
            if raw_col is None or pd.isna(raw_col):
                break
            col_name = str(raw_col).strip()
            if not col_name or col_name.startswith("#"):
                break
            raw_type = row.get("data_type")
            col_type = (
                "STRING"
                if (raw_type is None or pd.isna(raw_type) or not str(raw_type).strip())
                else str(raw_type).strip()
            )
            raw_comment = row.get("comment")
            col_comment = "" if (raw_comment is None or pd.isna(raw_comment)) else str(raw_comment).strip()
            cols.append(
                {
                    "name": col_name,
                    "type": col_type,
                    "comment": col_comment,
                }
            )
        return cols

    def query_df(self, sql: str, limit: Optional[int] = None, bypass_readonly: bool = False) -> pd.DataFrame:
        enforce_ro = self.read_only and not bypass_readonly
        cleaned = validate_sql_safety(sql, read_only=enforce_ro)
        if limit and re.match(r"^\s*SELECT\b", cleaned, re.IGNORECASE) and "LIMIT" not in cleaned.upper():
            cleaned = cleaned.rstrip(";") + f" LIMIT {int(limit)}"
        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(cleaned)
                rows = cursor.fetchall()
                columns = [desc[0] for desc in (cursor.description or [])]
                return pd.DataFrame(rows, columns=columns)

    def execute_statements(self, statements: List[str], dry_run: bool = True) -> Dict[str, Any]:
        clean_stmts = [s.strip() for s in statements if s and s.strip()]
        if dry_run:
            return {
                "dry_run": True,
                "executed_count": 0,
                "preview_count": len(clean_stmts),
                "status": "DRY-RUN PREVIEW (review statements before disabling Dry-Run)",
                "statements": clean_stmts,
            }
        with self._connect() as conn:
            with conn.cursor() as cursor:
                for stmt in clean_stmts:
                    cursor.execute(stmt)
        return {
            "dry_run": False,
            "executed_count": len(clean_stmts),
            "status": f"Executed {len(clean_stmts)} statements on Databricks SQL Warehouse.",
            "statements": clean_stmts,
        }

    def list_recent_failed_jobs(self, limit: int = 5) -> List[Dict[str, Any]]:
        url = f"https://{self.config.clean_hostname}/api/2.1/jobs/runs/list"
        headers = {"Authorization": f"Bearer {self.config.access_token.strip()}"}
        resp = requests.get(url, headers=headers, params={"completed_only": "true", "limit": 25}, timeout=15)
        resp.raise_for_status()
        runs = resp.json().get("runs", [])
        failed: List[Dict[str, Any]] = []
        for r in runs:
            state = r.get("state", {})
            if state.get("result_state") in {"FAILED", "TIMEDOUT", "INTERNAL_ERROR"}:
                run_id = r.get("run_id")
                err_msg = state.get("state_message", "Run failed")
                try:
                    out_resp = requests.get(
                        f"https://{self.config.clean_hostname}/api/2.1/jobs/runs/get-output",
                        headers=headers,
                        params={"run_id": run_id},
                        timeout=10,
                    )
                    if out_resp.ok:
                        err_msg = out_resp.json().get("error") or out_resp.json().get("error_trace") or err_msg
                except Exception:
                    pass
                failed.append(
                    {
                        "run_id": run_id,
                        "job_name": r.get("run_name", f"job_{r.get('job_id')}"),
                        "cluster_spec": str(r.get("cluster_spec", "Databricks Job Cluster"))[:120],
                        "duration_sec": round((r.get("execution_duration") or 0) / 1000.0, 1),
                        "dbu_burned": 0.0,
                        "error_summary": str(err_msg)[:1200],
                    }
                )
                if len(failed) >= limit:
                    break
        return failed


def create_client(config: DatabricksConfig) -> BaseWarehouseClient:
    """Factory returning either a live DatabricksWarehouseClient or the Instant DemoLakehouseClient."""
    if config.demo_mode or not config.clean_hostname:
        return DemoLakehouseClient(read_only=config.read_only)
    return DatabricksWarehouseClient(config)
