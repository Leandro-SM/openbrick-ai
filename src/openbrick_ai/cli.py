"""CLI entrypoint for OpenBrick-AI."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, List, Optional

from . import __version__
from .automations import BusinessReportBuilder, JobFailureDoctor
from .batch_ai import BATCH_PRESETS, BatchAIRunner
from .governance import GovernanceAuditor
from .llm import LLMConfig, LLMEngine
from .test_data import TEST_TABLE_PRESETS, TestTableGenerator
from .warehouse import BaseWarehouseClient, DatabricksConfig, SQLGuardrailError, create_client


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "nao", "não", "off"}


def _build_common_parent_parser() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    parent.add_argument("--host", help="Databricks workspace hostname (e.g. adb-xxx.azuredatabricks.net)")
    parent.add_argument("--http-path", dest="http_path", help="SQL Warehouse HTTP path")
    parent.add_argument("--token", help="Databricks Personal Access Token (PAT)")
    parent.add_argument("--catalog", help="Unity Catalog name (default: main)")
    parent.add_argument("--schema", help="Unity Catalog schema (default: default)")
    parent.add_argument("--demo", dest="demo", action="store_true", help="Force offline Demo Lakehouse mode")
    parent.add_argument("--no-demo", dest="demo", action="store_false", help="Use live Databricks Warehouse mode")
    parent.add_argument(
        "--provider",
        choices=["smart-offline", "gemini", "openai-compatible", "colab-local-gpu"],
        help="LLM provider (default: smart-offline)",
    )
    parent.add_argument("--model", help="LLM model identifier")
    parent.add_argument("--api-key", dest="api_key", help="API key for external LLM provider")
    return parent


def _resolve_configs(args: argparse.Namespace, force_demo: Optional[bool] = None) -> tuple[DatabricksConfig, LLMConfig]:
    host = getattr(args, "host", os.environ.get("DATABRICKS_HOST", ""))
    http_path = getattr(args, "http_path", os.environ.get("DATABRICKS_HTTP_PATH", ""))
    token = getattr(args, "token", os.environ.get("DATABRICKS_TOKEN", ""))
    catalog = getattr(args, "catalog", os.environ.get("DATABRICKS_CATALOG", "main"))
    schema = getattr(args, "schema", os.environ.get("DATABRICKS_SCHEMA", "default"))

    if force_demo is not None:
        demo_mode = force_demo
    elif hasattr(args, "demo"):
        demo_mode = bool(args.demo)
    else:
        demo_mode = _parse_bool_env("OPENBRICK_DEMO_MODE", True)

    db_cfg = DatabricksConfig(
        server_hostname=host,
        http_path=http_path,
        access_token=token,
        catalog=catalog,
        schema=schema,
        read_only=True,
        demo_mode=demo_mode,
    )

    provider = getattr(args, "provider", os.environ.get("OPENBRICK_LLM_PROVIDER", "smart-offline"))
    model = getattr(args, "model", os.environ.get("OPENBRICK_LLM_MODEL", "gemini-2.5-flash"))
    api_key = getattr(
        args,
        "api_key",
        os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY") or "",
    )
    llm_cfg = LLMConfig(provider=provider, model=model, api_key=api_key)
    return db_cfg, llm_cfg


def _build_clients(args: argparse.Namespace, force_demo: Optional[bool] = None) -> tuple[BaseWarehouseClient, LLMEngine]:
    db_cfg, llm_cfg = _resolve_configs(args, force_demo=force_demo)
    return create_client(db_cfg), LLMEngine(llm_cfg)


def _cmd_ui(args: argparse.Namespace) -> int:
    from .ui import launch_app

    db_cfg, _ = _resolve_configs(args)
    share = bool(getattr(args, "share", False))
    port = getattr(args, "port", None)
    if port is None and not share:
        port = 7860
    server_name = getattr(args, "server_name", "0.0.0.0")
    launch_app(
        server_name=server_name,
        server_port=port,
        share=share,
        default_demo_mode=db_cfg.demo_mode,
    )
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    client, llm = _build_clients(args)
    try:
        ok, msg = client.test_connection()
    except Exception as exc:
        ok, msg = False, str(exc)

    tables: List[str] = []
    if ok:
        try:
            tables = client.list_tables()
        except Exception as exc:
            msg = f"{msg} (aviso ao listar tabelas: {exc})"
            tables = []

    payload: dict[str, Any] = {
        "connected": ok,
        "message": msg,
        "demo_mode": client.is_demo,
        "catalog": getattr(client, "catalog", ""),
        "schema": getattr(client, "schema", ""),
        "tables": tables,
        "llm_provider": llm.config.provider,
        "llm_model": llm.config.model,
    }
    if getattr(args, "json_output", False):
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Status: {'OK' if ok else 'ERRO'} — {msg}")
        print(f"Modo Demo: {client.is_demo} | Catálogo: {payload['catalog']}.{payload['schema']}")
        print(f"Tabelas ({len(tables)}): {', '.join(tables) if tables else '(nenhuma)'}")
        print(f"LLM: {llm.config.provider} ({llm.config.model})")
    return 0 if ok else 1


def _cmd_query(args: argparse.Namespace) -> int:
    client, _ = _build_clients(args)
    try:
        df = client.query_df(args.sql, limit=args.limit)
    except SQLGuardrailError as exc:
        print(f"Erro de guardrail SQL: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Erro ao executar consulta: {exc}", file=sys.stderr)
        return 1

    if getattr(args, "json_output", False):
        print(df.to_json(orient="records", force_ascii=False, indent=2))
    else:
        if df.empty:
            print("(0 registros retornados)")
        else:
            print(df.to_string(index=False))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    client, llm = _build_clients(args)
    runner = BatchAIRunner(client, llm)
    try:
        result = runner.run_batch(
            source_sql=args.sql,
            target_column=args.column,
            preset_key=args.preset,
            max_rows=args.max_rows,
        )
    except SQLGuardrailError as exc:
        print(f"Erro de guardrail SQL: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Erro ao executar Batch AI: {exc}", file=sys.stderr)
        return 1

    print(
        f"Batch AI concluído: {result.rows_processed} linhas | "
        f"{result.elapsed_sec}s | ~{result.estimated_tokens} tokens | "
        f"Economia estimada: US$ {result.estimated_dbu_usd_saved:.4f}"
    )
    out_path = getattr(args, "out", "")
    if out_path:
        if out_path.lower().endswith(".json"):
            result.dataframe.to_json(out_path, orient="records", force_ascii=False, indent=2)
        else:
            result.dataframe.to_csv(out_path, index=False)
        print(f"Resultado salvo em: {out_path}")
    else:
        if not result.dataframe.empty:
            print(result.dataframe.to_string(index=False))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    client, llm = _build_clients(args)
    raw_tables = getattr(args, "tables", "") or ""
    tables = [t.strip() for t in raw_tables.split(",") if t.strip()]
    auditor = GovernanceAuditor(client, llm)
    try:
        result = auditor.audit_tables(tables, sample_size=args.sample_size)
    except SQLGuardrailError as exc:
        print(f"Erro de guardrail SQL: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Erro ao executar auditoria: {exc}", file=sys.stderr)
        return 1

    print(f"Auditoria concluída: {len(result.summary_df)} colunas analisadas | PII detectado: {result.pii_columns_found}")
    out_md = getattr(args, "out_md", "")
    if out_md:
        with open(out_md, "w", encoding="utf-8") as fh:
            fh.write(result.markdown_dictionary)
        print(f"Dicionário Markdown salvo em: {out_md}")
    else:
        print(result.markdown_dictionary)
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    client, llm = _build_clients(args)
    doctor = JobFailureDoctor(client, llm)
    custom_log = ""
    log_file = getattr(args, "log_file", "")
    if log_file:
        with open(log_file, "r", encoding="utf-8") as fh:
            custom_log = fh.read()
    diagnosis = doctor.diagnose_failed_jobs(custom_error_log=custom_log)
    print(diagnosis)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    client, llm = _build_clients(args)
    builder = BusinessReportBuilder(client, llm)
    try:
        res = builder.build_visual_report(
            table_name=args.table,
            group_by_col=args.group_by,
            metric_col=args.metric,
            agg_func=args.agg,
            top_n=args.top_n,
        )
    except SQLGuardrailError as exc:
        print(f"Erro de guardrail SQL: {exc}", file=sys.stderr)
        return 2
    except StopIteration:
        print(
            f"Erro ao gerar relatório: Tabela '{args.table}' não encontrada ou sem colunas disponíveis.",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        print(f"Erro ao gerar relatório: {detail}", file=sys.stderr)
        return 1

    print(res.markdown_report)
    print("\n--- SQL Gerado ---")
    print(res.sql_generated)
    return 0


def _cmd_seed(args: argparse.Namespace) -> int:
    client, llm = _build_clients(args)
    generator = TestTableGenerator(client, llm)
    try:
        res = generator.create_test_table(
            description=getattr(args, "prompt", "") or "",
            table_name=getattr(args, "table", "") or "",
            preset_key=getattr(args, "preset", "custom") or "custom",
            row_count=int(getattr(args, "rows", 15)),
            existing_table=getattr(args, "existing_table", "") or "",
            overwrite=bool(getattr(args, "overwrite", False)),
            dry_run=bool(getattr(args, "dry_run", False)),
        )
    except SQLGuardrailError as exc:
        print(f"Erro de guardrail SQL: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        print(f"Erro ao criar/popular tabela de teste: {detail}", file=sys.stderr)
        return 1

    out_path = getattr(args, "out", "") or ""
    if out_path:
        if out_path.lower().endswith(".json"):
            res.dataframe.to_json(out_path, orient="records", force_ascii=False, indent=2)
        else:
            res.dataframe.to_csv(out_path, index=False)

    if getattr(args, "json_output", False):
        payload = {
            "full_table_name": res.full_table_name,
            "short_table_name": res.short_table_name,
            "mode": res.mode,
            "rows_generated": res.rows_generated,
            "executed": res.executed,
            "dry_run": res.dry_run,
            "execution_status": res.execution_status,
            "columns": res.schema_columns,
            "sql_statements_count": len(res.sql_statements),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        mode_lbl = "DRY-RUN (apenas prévia SQL)" if res.dry_run else "CRIADA E POPULADA"
        print(
            f"Tabela de teste [{mode_lbl}]: {res.full_table_name} | "
            f"Modo: {res.mode} | Linhas: {res.rows_generated} | "
            f"Colunas: {len(res.schema_columns)} | Comandos SQL: {len(res.sql_statements)}"
        )
        if out_path:
            print(f"Dataset salvo em: {out_path}")
        elif not res.dataframe.empty:
            print(res.dataframe.head(10).to_string(index=False))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    client, llm = _build_clients(args, force_demo=True)
    ok, msg = client.test_connection()
    tables = client.list_tables()
    print("=== OpenBrick-AI Showcase Offline ===")
    print(f"[1/5] Warehouse: {'OK' if ok else 'ERRO'} — {msg}")
    print(f"      Tabelas: {', '.join(tables)}")

    runner = BatchAIRunner(client, llm)
    batch_res = runner.run_batch(
        source_sql="SELECT ticket_id, department, raw_message FROM gold_support_tickets",
        target_column="raw_message",
        preset_key="ticket_triage",
        max_rows=5,
    )
    print(
        f"[2/5] Batch AI: {batch_res.rows_processed} chamados classificados | "
        f"Economia: US$ {batch_res.estimated_dbu_usd_saved:.4f}"
    )

    auditor = GovernanceAuditor(client, llm)
    audit_res = auditor.audit_tables(["silver_customers_crm"], sample_size=50)
    print(
        f"[3/5] Governança & LGPD: {len(audit_res.summary_df)} colunas auditadas | "
        f"Colunas PII: {audit_res.pii_columns_found}"
    )

    builder = BusinessReportBuilder(client, llm)
    report_res = builder.build_visual_report(
        table_name="gold_finops_dbu_usage",
        group_by_col="workload_type",
        metric_col="estimated_cost_usd",
        agg_func="SUM",
        top_n=10,
    )
    print(f"[4/5] Relatório FinOps: {len(report_res.dataframe)} segmentos agregados")

    doctor = JobFailureDoctor(client, llm)
    diag = doctor.diagnose_failed_jobs()
    print(f"[5/5] Job Failure Doctor: {len(diag.splitlines())} linhas de diagnóstico geradas")
    print("=== Showcase concluído com sucesso ===")
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = _build_common_parent_parser()
    parser = argparse.ArgumentParser(
        prog="openbrick",
        description="OpenBrick-AI: Suíte Open-Source de IA e Automação para Databricks SQL Warehouses.",
        parents=[common],
    )
    parser.add_argument("--version", action="version", version=f"openbrick-ai {__version__}")

    subparsers = parser.add_subparsers(dest="command")

    p_ui = subparsers.add_parser("ui", parents=[common], help="Iniciar interface web Gradio")
    p_ui.add_argument("--server-name", default="0.0.0.0", help="Host de escuta (padrão: 0.0.0.0)")
    p_ui.add_argument("--port", type=int, default=None, help="Porta do servidor (padrão: 7860 sem --share)")
    p_ui.add_argument("--share", action="store_true", help="Criar link público Gradio")

    p_status = subparsers.add_parser("status", parents=[common], help="Testar conexão e listar tabelas")
    p_status.add_argument("--json", dest="json_output", action="store_true", help="Saída em JSON")

    p_query = subparsers.add_parser("query", parents=[common], help="Executar consulta SQL com guardrail")
    p_query.add_argument("--sql", required=True, help="Consulta SQL a executar")
    p_query.add_argument("--limit", type=int, default=100, help="Limite de linhas (padrão: 100)")
    p_query.add_argument("--json", dest="json_output", action="store_true", help="Saída em JSON")

    p_batch = subparsers.add_parser("batch", parents=[common], help="Executar Batch AI Studio em lote")
    p_batch.add_argument("--sql", default="SELECT * FROM gold_support_tickets", help="SQL de entrada")
    p_batch.add_argument("--column", default="raw_message", help="Coluna alvo para IA")
    p_batch.add_argument("--preset", default="ticket_triage", choices=list(BATCH_PRESETS.keys()), help="Preset de IA")
    p_batch.add_argument("--max-rows", type=int, default=20, help="Máximo de linhas (padrão: 20)")
    p_batch.add_argument("--out", default="", help="Arquivo de saída (.csv ou .json)")

    p_audit = subparsers.add_parser("audit", parents=[common], help="Auditoria de Governança e LGPD/PII")
    p_audit.add_argument("--tables", default="", help="Tabelas separadas por vírgula (vazio = todas)")
    p_audit.add_argument("--sample-size", type=int, default=100, help="Amostra por tabela (padrão: 100)")
    p_audit.add_argument("--out-md", default="", help="Salvar dicionário Markdown em arquivo")

    p_doctor = subparsers.add_parser("doctor", parents=[common], help="Diagnosticar jobs Spark/SQL com falha")
    p_doctor.add_argument("--log-file", default="", help="Caminho de arquivo de log customizado")

    p_report = subparsers.add_parser("report", parents=[common], help="Gerar relatório executivo No-Code")
    p_report.add_argument("--table", default="gold_finops_dbu_usage", help="Nome da tabela")
    p_report.add_argument("--group-by", default="workload_type", help="Coluna de agrupamento")
    p_report.add_argument("--metric", default="estimated_cost_usd", help="Coluna de métrica")
    p_report.add_argument("--agg", default="SUM", help="Agregação (COUNT, SUM, AVG, MIN, MAX)")
    p_report.add_argument("--top-n", type=int, default=20, help="Limite de segmentos (padrão: 20)")

    p_seed = subparsers.add_parser(
        "seed",
        parents=[common],
        help="Criar e popular tabelas de teste com dados sintéticos realistas",
    )
    p_seed.add_argument(
        "--prompt",
        default="",
        help="Descrição em linguagem natural do cenário (ex.: 'Simular CSAT de atendimentos de médico')",
    )
    p_seed.add_argument(
        "--preset",
        default="custom",
        choices=list(TEST_TABLE_PRESETS.keys()),
        help="Preset rápido de domínio (padrão: custom)",
    )
    p_seed.add_argument("--table", default="", help="Nome da tabela de destino (opcional; inferido automaticamente se vazio)")
    p_seed.add_argument("--existing-table", default="", help="Nome de uma tabela já existente para popular mantendo o schema")
    p_seed.add_argument("--rows", type=int, default=15, help="Quantidade de linhas sintéticas (padrão: 15)")
    p_seed.add_argument("--overwrite", action="store_true", help="Recriar tabela do zero se já existir (DROP & CREATE)")
    p_seed.add_argument("--dry-run", dest="dry_run", action="store_true", help="Apenas gerar SQL e prévia sem gravar no warehouse")
    p_seed.add_argument("--out", default="", help="Salvar dados gerados em arquivo (.csv ou .json)")
    p_seed.add_argument("--json", dest="json_output", action="store_true", help="Saída resumida em JSON")

    subparsers.add_parser("demo", parents=[common], help="Executar demonstração completa offline")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    handlers = {
        "ui": _cmd_ui,
        "status": _cmd_status,
        "query": _cmd_query,
        "batch": _cmd_batch,
        "audit": _cmd_audit,
        "doctor": _cmd_doctor,
        "report": _cmd_report,
        "seed": _cmd_seed,
        "demo": _cmd_demo,
    }
    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        return 0
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
