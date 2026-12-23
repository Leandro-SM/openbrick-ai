"""Interface visual multi-abas em Gradio para o OpenBrick-AI (pt-BR)."""

from __future__ import annotations

import inspect
import os
import re
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import pandas as pd
import plotly.express as px

from .automations import (
    ALLOWED_AGGS,
    BusinessReportBuilder,
    JobFailureDoctor,
    WebhookDispatcher,
    export_playbook_bundle,
)
from .batch_ai import BATCH_PRESETS, BatchAIRunner
from .governance import GovernanceAuditor
from .llm import LLMConfig, LLMEngine
from .test_data import TEST_TABLE_PRESETS, TestTableGenerator
from .warehouse import BaseWarehouseClient, DatabricksConfig, SQLGuardrailError, create_client


class _ClientHolder:
    """Mantém a conexão ativa em gr.State sem falhar no deepcopy de conexões SQLite."""

    def __init__(self, client: BaseWarehouseClient, config_key: Tuple[Any, ...]) -> None:
        self.client = client
        self.config_key = config_key

    def __deepcopy__(self, memo: Dict[int, Any]) -> "_ClientHolder":
        return _ClientHolder(self.client, self.config_key)


def _make_config_key(
    demo_mode: bool,
    read_only: bool,
    server_hostname: str,
    http_path: str,
    access_token: str,
    catalog: str,
    schema: str,
) -> Tuple[Any, ...]:
    return (
        bool(demo_mode),
        bool(read_only),
        (server_hostname or "").strip(),
        (http_path or "").strip(),
        (access_token or "").strip(),
        (catalog or "main").strip() or "main",
        (schema or "default").strip() or "default",
    )


def _ensure_client(
    holder: Optional[_ClientHolder],
    demo_mode: bool,
    read_only: bool,
    server_hostname: str,
    http_path: str,
    access_token: str,
    catalog: str,
    schema: str,
    force_recreate: bool = False,
) -> Tuple[_ClientHolder, BaseWarehouseClient]:
    key = _make_config_key(demo_mode, read_only, server_hostname, http_path, access_token, catalog, schema)
    if not force_recreate and isinstance(holder, _ClientHolder) and holder.config_key == key:
        return holder, holder.client

    cfg = DatabricksConfig(
        server_hostname=(server_hostname or "").strip(),
        http_path=(http_path or "").strip(),
        access_token=(access_token or "").strip(),
        catalog=(catalog or "main").strip() or "main",
        schema=(schema or "default").strip() or "default",
        read_only=bool(read_only),
        demo_mode=bool(demo_mode),
    )
    client = create_client(cfg)
    new_holder = _ClientHolder(client, key)
    return new_holder, client


def _build_llm(
    provider: str,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    max_tokens: int,
) -> LLMEngine:
    cfg = LLMConfig(
        provider=(provider or "smart-offline").strip(),
        model=(model or "gemini-2.5-flash").strip(),
        api_key=(api_key or "").strip(),
        base_url=(base_url or "http://localhost:11434/v1").strip(),
        temperature=float(temperature),
        max_tokens=int(max_tokens),
    )
    return LLMEngine(cfg)


def _format_llm_status(llm: LLMEngine) -> str:
    return (
        f"**Motor LLM ativo:** `{llm.config.provider}` (`{llm.config.model}`) · "
        f"**Chamadas:** `{llm.total_calls}` · **Tokens est.:** `{llm.total_tokens_est}` · "
        f"**Economia estimada (Zero DBUs Model Serving):** `US$ {llm.estimated_dbu_usd_saved:.4f}`"
    )


def _export_dataframe_files(df: Optional[pd.DataFrame], prefix: str) -> Tuple[Optional[str], Optional[str]]:
    if df is None or df.empty:
        return None, None
    tmp_dir = tempfile.mkdtemp(prefix=f"openbrick_{prefix}_")
    csv_path = os.path.join(tmp_dir, f"{prefix}.csv")
    xlsx_path = os.path.join(tmp_dir, f"{prefix}.xlsx")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    df.to_excel(xlsx_path, index=False, engine="openpyxl")
    return csv_path, xlsx_path


def _export_text_file(content: str, filename: str) -> Optional[str]:
    if not content:
        return None
    tmp_dir = tempfile.mkdtemp(prefix="openbrick_playbook_")
    file_path = os.path.join(tmp_dir, filename)
    with open(file_path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return file_path


def _schema_to_df(client: BaseWarehouseClient, table_name: str) -> pd.DataFrame:
    if not table_name:
        return pd.DataFrame(columns=["Coluna", "Tipo", "Comentário"])
    cols = client.get_table_schema(table_name)
    if not cols:
        return pd.DataFrame(columns=["Coluna", "Tipo", "Comentário"])
    return pd.DataFrame(
        [
            {
                "Coluna": c.get("name", ""),
                "Tipo": c.get("type", ""),
                "Comentário": c.get("comment", ""),
            }
            for c in cols
        ]
    )


def build_app(default_demo_mode: bool = True) -> gr.Blocks:
    """Constrói e retorna a interface Gradio multi-abas do OpenBrick-AI em Português (pt-BR)."""
    initial_client = create_client(DatabricksConfig(demo_mode=default_demo_mode, read_only=True))
    try:
        initial_tables = initial_client.list_tables() if default_demo_mode else []
    except Exception:
        initial_tables = []

    default_table = initial_tables[0] if initial_tables else None
    default_report_table = (
        "gold_finops_dbu_usage" if "gold_finops_dbu_usage" in initial_tables else default_table
    )

    blocks_kwargs: Dict[str, Any] = {
        "title": "OpenBrick-AI — Suíte de IA & Automação para Databricks",
    }
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    if "theme" in blocks_params and hasattr(gr, "themes"):
        blocks_kwargs["theme"] = gr.themes.Soft()

    with gr.Blocks(**blocks_kwargs) as demo:
        client_state = gr.State(value=None)
        writeback_sql_state = gr.State(value=[])
        uc_sql_state = gr.State(value=[])
        seed_sql_state = gr.State(value=[])

        gr.Markdown(
            "# 🧱 OpenBrick-AI — Suíte Open-Source de IA & Automação para Databricks\n"
            "Execute **Explorer SQL**, **Gerador de Tabelas de Teste (IA)**, **Batch AI Studio**, **Governança & LGPD** "
            "e **Automações FinOps** no Google Colab ou localmente com **Zero DBUs de Model Serving**."
        )

        with gr.Accordion("🔌 Conexão Databricks SQL Warehouse & Motor LLM", open=True):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 🗄️ SQL Warehouse & Lakehouse")
                    server_hostname = gr.Textbox(
                        label="Server Hostname (Workspace Databricks)",
                        placeholder="adb-1234567890123456.7.azuredatabricks.net",
                        value=os.environ.get("DATABRICKS_HOST", ""),
                    )
                    http_path = gr.Textbox(
                        label="HTTP Path (SQL Warehouse)",
                        placeholder="/sql/1.0/warehouses/abcdef1234567890",
                        value=os.environ.get("DATABRICKS_HTTP_PATH", ""),
                    )
                    access_token = gr.Textbox(
                        label="Personal Access Token (PAT)",
                        type="password",
                        placeholder="dapi...",
                        value=os.environ.get("DATABRICKS_TOKEN", ""),
                    )
                    with gr.Row():
                        catalog = gr.Textbox(
                            label="Catálogo (Unity Catalog)",
                            value=os.environ.get("DATABRICKS_CATALOG", "main"),
                        )
                        schema = gr.Textbox(
                            label="Schema",
                            value=os.environ.get("DATABRICKS_SCHEMA", "default"),
                        )
                    with gr.Row():
                        demo_mode = gr.Checkbox(
                            label="Modo Sandbox Offline (Demo Lakehouse)",
                            value=default_demo_mode,
                        )
                        read_only = gr.Checkbox(
                            label="Modo Somente Leitura (SQL Guardrail)",
                            value=True,
                        )
                    test_conn_btn = gr.Button("🔌 Testar Conexão e Listar Tabelas", variant="primary")
                    conn_status = gr.Markdown(
                        "✅ **Modo Sandbox Offline pronto** — clique em **Testar Conexão e Listar Tabelas** ou use os dados de demonstração."
                        if default_demo_mode
                        else "ℹ️ Preencha as credenciais do Databricks SQL Warehouse e clique em **Testar Conexão e Listar Tabelas**."
                    )

                with gr.Column(scale=1):
                    gr.Markdown("### 🧠 Motor LLM (Colab GPU / Gemini / OpenAI / Smart Offline)")
                    llm_provider = gr.Dropdown(
                        label="Provedor LLM",
                        choices=[
                            ("Smart Offline (Sem API Key / Sandbox)", "smart-offline"),
                            ("Google Gemini", "gemini"),
                            ("Compatível com OpenAI / Ollama", "openai-compatible"),
                            ("GPU Local no Colab (HuggingFace)", "colab-local-gpu"),
                        ],
                        value=os.environ.get("OPENBRICK_LLM_PROVIDER", "smart-offline"),
                    )
                    llm_model = gr.Textbox(
                        label="Modelo LLM",
                        value=os.environ.get("OPENBRICK_LLM_MODEL", "gemini-2.5-flash"),
                        placeholder="gemini-2.5-flash / llama3.2 / Qwen/Qwen2.5-1.5B-Instruct",
                    )
                    llm_api_key = gr.Textbox(
                        label="API Key do Provedor LLM",
                        type="password",
                        placeholder="AIza... ou sk-... (opcional no modo Smart Offline)",
                        value="",
                    )
                    llm_base_url = gr.Textbox(
                        label="Base URL (OpenAI-Compatible / Ollama)",
                        value="http://localhost:11434/v1",
                        placeholder="http://localhost:11434/v1",
                    )
                    with gr.Row():
                        llm_temperature = gr.Slider(
                            label="Temperatura",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.05,
                            value=0.1,
                        )
                        llm_max_tokens = gr.Slider(
                            label="Máximo de Tokens",
                            minimum=128,
                            maximum=2048,
                            step=64,
                            value=768,
                        )
                    llm_status = gr.Markdown(
                        "**Motor LLM ativo:** `smart-offline` (`gemini-2.5-flash`) · **Economia estimada:** `US$ 0.0000`"
                    )

        conn_inputs = [demo_mode, read_only, server_hostname, http_path, access_token, catalog, schema]
        llm_inputs = [llm_provider, llm_model, llm_api_key, llm_base_url, llm_temperature, llm_max_tokens]

        with gr.Tabs():
            # ==================== ABA 1: Explorer SQL & Lakehouse ====================
            with gr.Tab("🔍 Explorer SQL & Lakehouse"):
                with gr.Row():
                    explorer_table_dd = gr.Dropdown(
                        label="Tabela do Lakehouse",
                        choices=initial_tables,
                        value=default_table,
                        allow_custom_value=True,
                        scale=3,
                    )
                    refresh_tables_btn = gr.Button("🔄 Atualizar Tabelas", scale=1)

                schema_df = gr.Dataframe(
                    label="Schema e Comentários da Tabela",
                    interactive=False,
                )
                sql_editor = gr.Code(
                    label="Editor SQL",
                    language="sql",
                    value="SELECT * FROM gold_support_tickets LIMIT 20",
                )
                run_sql_btn = gr.Button("▶️ Executar Consulta", variant="primary")
                sql_status = gr.Markdown("ℹ️ Digite uma consulta `SELECT` e clique em **Executar Consulta**.")
                explorer_results_df = gr.Dataframe(
                    label="Resultados da Consulta",
                    interactive=False,
                )
                with gr.Row():
                    explorer_csv_file = gr.File(label="Download CSV")
                    explorer_xlsx_file = gr.File(label="Download Excel (.xlsx)")

            # ==================== ABA 2: Tabelas de Teste & Dados Sintéticos ====================
            with gr.Tab("🧪 Tabelas de Teste & Dados Sintéticos"):
                gr.Markdown(
                    "Descreva em linguagem natural o cenário que deseja simular (ex.: **CSAT de atendimentos médicos**, "
                    "**pedidos de e-commerce**, **transações PIX**) ou selecione uma **tabela já existente** no seu Databricks "
                    "para criar e popular registros sintéticos realistas automaticamente — prontos para usar em todas as outras abas."
                )
                with gr.Row():
                    seed_preset_dd = gr.Dropdown(
                        label="Cenário Rápido (Preset)",
                        choices=[(v["label"], k) for k, v in TEST_TABLE_PRESETS.items()],
                        value="medical_csat",
                        scale=2,
                    )
                    seed_target_mode = gr.Radio(
                        label="Modo de Destino no Lakehouse",
                        choices=[
                            ("Criar nova tabela (ou inserir se existir)", "create_new"),
                            ("Popular tabela já existente (usar schema atual)", "populate_existing"),
                        ],
                        value="create_new",
                        scale=2,
                    )
                with gr.Row():
                    seed_table_name = gr.Textbox(
                        label="Nome da Nova Tabela (deixe vazio para inferir automaticamente da descrição)",
                        value=TEST_TABLE_PRESETS["medical_csat"]["default_table"],
                        placeholder="Ex.: csat_atendimentos_medicos ou main.default.csat_medico",
                        scale=2,
                    )
                    seed_existing_table_dd = gr.Dropdown(
                        label="Tabela Existente Conectada (usada no modo 'Popular tabela já existente')",
                        choices=initial_tables,
                        value=default_table,
                        allow_custom_value=True,
                        scale=2,
                    )
                seed_prompt = gr.Textbox(
                    label="Descreva o que você quer simular",
                    lines=3,
                    value=TEST_TABLE_PRESETS["medical_csat"]["description"],
                    placeholder="Ex.: Quero simular um CSAT de atendimentos de médico com especialidade, tempo de espera, nota de 1 a 5 e comentário do paciente...",
                )
                with gr.Row():
                    seed_rows_slider = gr.Slider(
                        label="Quantidade de Linhas Sintéticas",
                        minimum=1,
                        maximum=500,
                        step=1,
                        value=20,
                        scale=2,
                    )
                    seed_auto_apply = gr.Checkbox(
                        label="Criar e popular automaticamente no Databricks / Lakehouse (desmarque para Dry-Run)",
                        value=True,
                        scale=2,
                    )
                    seed_overwrite = gr.Checkbox(
                        label="Recriar tabela do zero se já existir (DROP & CREATE)",
                        value=False,
                        scale=1,
                    )
                with gr.Row():
                    run_seed_btn = gr.Button("✨ Gerar, Criar e Popular Tabela", variant="primary", scale=3)
                    apply_seed_sql_btn = gr.Button("💾 Aplicar SQL da Prévia (pós Dry-Run)", variant="secondary", scale=1)
                seed_status = gr.Markdown(
                    "ℹ️ Descreva seu cenário (como **CSAT de atendimentos médicos**) e clique em **Gerar, Criar e Popular Tabela**."
                )
                seed_preview_df = gr.Dataframe(
                    label="Dados Sintéticos Gerados",
                    interactive=False,
                )
                with gr.Row():
                    seed_csv_file = gr.File(label="Download CSV Sintético")
                    seed_xlsx_file = gr.File(label="Download Excel Sintético (.xlsx)")
                with gr.Row():
                    seed_schema_df = gr.Dataframe(
                        label="Schema da Tabela (Colunas, Tipos e Comentários)",
                        interactive=False,
                    )
                    seed_sql_code = gr.Code(
                        label="SQL Gerado (CREATE TABLE + Comentários Unity Catalog + INSERT INTO)",
                        language="sql",
                        value="",
                    )

            # ==================== ABA 2: Batch AI Studio ====================
            with gr.Tab("🤖 Batch AI Studio"):
                gr.Markdown(
                    "Processe centenas ou milhares de linhas em lote fora do Databricks Model Serving "
                    "(alternativa com **Zero DBUs** ao `ai_query()`)."
                )
                batch_source_sql = gr.Textbox(
                    label="Consulta SQL de Origem",
                    lines=3,
                    value="SELECT ticket_id, department, raw_message FROM gold_support_tickets",
                    placeholder="SELECT ... FROM ...",
                )
                with gr.Row():
                    batch_target_col = gr.Textbox(
                        label="Coluna Alvo para IA",
                        value="raw_message",
                        placeholder="Ex.: raw_message",
                    )
                    batch_preset = gr.Dropdown(
                        label="Preset de Tarefa IA",
                        choices=[
                            ("Triagem de Chamados e Incidentes (Categoria + Urgência + Ação)", "ticket_triage"),
                            ("Análise de Sentimento e Confiança", "sentiment_analysis"),
                            ("Mascaramento Inteligente de PII / LGPD (CPF, Email, Telefone)", "pii_redaction"),
                            ("Template Personalizado ({{coluna}})", "custom_prompt"),
                        ],
                        value="ticket_triage",
                    )
                batch_custom_tpl = gr.Textbox(
                    label="Template Personalizado (use {{nome_coluna}} ou {{text}})",
                    lines=2,
                    value=BATCH_PRESETS["custom_prompt"]["prompt"],
                    placeholder="Extraia resumo e tag em JSON de: {{text}}",
                )
                with gr.Row():
                    batch_max_rows = gr.Slider(label="Máximo de Linhas", minimum=1, maximum=200, step=1, value=20)
                    batch_max_workers = gr.Slider(label="Workers Paralelos", minimum=1, maximum=8, step=1, value=4)
                    batch_output_table = gr.Textbox(
                        label="Tabela de Destino (Write-Back Delta)",
                        value="demo_lakehouse.ops_analytics.ai_enriched_output",
                        placeholder="catalogo.schema.tabela_destino",
                    )
                run_batch_btn = gr.Button("🚀 Executar Batch AI", variant="primary")
                batch_kpis = gr.Markdown("ℹ️ Configure os parâmetros e clique em **Executar Batch AI**.")
                batch_results_df = gr.Dataframe(label="Dataset Enriquecido pela IA", interactive=False)
                with gr.Row():
                    batch_csv_file = gr.File(label="Download CSV Enriquecido")
                    batch_xlsx_file = gr.File(label="Download Excel Enriquecido (.xlsx)")

                batch_writeback_code = gr.Code(
                    label="Prévia do SQL de Write-Back (Delta Lake)",
                    language="sql",
                    value="",
                )
                with gr.Row():
                    batch_dry_run = gr.Checkbox(
                        label="Dry-Run (Apenas Prévia — Não alterar o Lakehouse)",
                        value=True,
                    )
                    apply_writeback_btn = gr.Button("💾 Aplicar Write-Back", variant="secondary")
                writeback_status = gr.Markdown("")

            # ==================== ABA 3: Governança & LGPD ====================
            with gr.Tab("🛡️ Governança & LGPD"):
                gr.Markdown(
                    "Audite tabelas do Lakehouse em lote para detectar **dados pessoais (CPF, Email, Telefone, IP)**, "
                    "gerar dicionário de dados, diagrama ER e DDL do Unity Catalog."
                )
                with gr.Row():
                    gov_tables_input = gr.Textbox(
                        label="Tabelas para Auditar (separadas por vírgula; deixe vazio para auditar todas)",
                        placeholder="Ex.: silver_customers_crm, gold_support_tickets",
                        value="",
                        scale=3,
                    )
                    gov_sample_size = gr.Slider(
                        label="Tamanho da Amostra por Tabela",
                        minimum=10,
                        maximum=500,
                        step=10,
                        value=100,
                        scale=1,
                    )
                run_audit_btn = gr.Button("🔎 Auditar Catálogo & PII", variant="primary")
                gov_kpis = gr.Markdown("ℹ️ Clique em **Auditar Catálogo & PII** para iniciar a varredura.")
                gov_summary_df = gr.Dataframe(
                    label="Resumo da Auditoria e Classificação LGPD/PII",
                    interactive=False,
                )
                with gr.Accordion("📚 Dicionário de Dados (Markdown)", open=True):
                    gov_md_dict = gr.Markdown("")
                with gr.Row():
                    gov_mermaid = gr.Code(label="Diagrama ER (Mermaid)", language="markdown", value="")
                    gov_uc_sql = gr.Code(label="Comandos SQL Unity Catalog (COMMENT & TAGS)", language="sql", value="")
                with gr.Row():
                    gov_dry_run = gr.Checkbox(
                        label="Dry-Run (Apenas Prévia — Não aplicar comentários/tags)",
                        value=True,
                    )
                    apply_uc_btn = gr.Button("🏷️ Aplicar Comentários/Tags", variant="secondary")
                gov_apply_status = gr.Markdown("")

            # ==================== ABA 4: Automações, FinOps & Jobs ====================
            with gr.Tab("⚡ Automações, FinOps & Jobs"):
                gr.Markdown("## 📊 Relatórios Executivos No-Code")
                with gr.Row():
                    rep_table_dd = gr.Dropdown(
                        label="Tabela",
                        choices=initial_tables,
                        value=default_report_table,
                        allow_custom_value=True,
                    )
                    rep_group_col = gr.Textbox(
                        label="Agrupar por (Dimensão)",
                        value="workload_type",
                        placeholder="Ex.: workload_type",
                    )
                    rep_metric_col = gr.Textbox(
                        label="Coluna de Métrica",
                        value="estimated_cost_usd",
                        placeholder="Ex.: estimated_cost_usd",
                    )
                    rep_agg = gr.Dropdown(
                        label="Agregação",
                        choices=[
                            ("Contagem (COUNT)", "COUNT"),
                            ("Soma (SUM)", "SUM"),
                            ("Média (AVG)", "AVG"),
                            ("Mínimo (MIN)", "MIN"),
                            ("Máximo (MAX)", "MAX"),
                        ],
                        value="SUM",
                    )
                with gr.Row():
                    rep_filter_col = gr.Textbox(
                        label="Coluna de Filtro (Opcional)",
                        value="",
                        placeholder="Ex.: workspace_env",
                    )
                    rep_filter_val = gr.Textbox(
                        label="Valor do Filtro (Opcional)",
                        value="",
                        placeholder="Ex.: prod",
                    )
                    rep_top_n = gr.Slider(
                        label="Top N Segmentos",
                        minimum=3,
                        maximum=50,
                        step=1,
                        value=20,
                    )
                run_report_btn = gr.Button("📊 Gerar Relatório", variant="primary")
                rep_status = gr.Markdown("")
                rep_plot = gr.Plot(label="Gráfico Executivo (Plotly)")
                rep_md = gr.Markdown("")
                with gr.Row():
                    rep_sql = gr.Code(label="SQL Gerado Automaticamente", language="sql", value="")
                    rep_df = gr.Dataframe(label="Dados Agregados", interactive=False)

                gr.Markdown("---\n## 🩺 Job Failure Doctor (Diagnóstico PySpark / Delta / Model Serving)")
                doc_custom_log = gr.Textbox(
                    label="Log de Erro Customizado (Opcional — deixe vazio para inspecionar falhas recentes)",
                    lines=4,
                    placeholder="Cole um stack trace Spark/SQL (ex.: OutOfMemoryError, ConcurrentAppendException)...",
                    value="",
                )
                run_doctor_btn = gr.Button("🩺 Diagnosticar Jobs com Falha", variant="primary")
                doc_output = gr.Markdown("")

                gr.Markdown("---\n## 📣 Webhooks & Exportação de Playbooks (YAML + Python)")
                with gr.Row():
                    pb_name = gr.Textbox(
                        label="Nome do Playbook / Alerta",
                        value="Alerta FinOps DBU Ocioso",
                    )
                    pb_task_type = gr.Textbox(
                        label="Tipo de Tarefa",
                        value="finops_watchdog",
                    )
                    pb_threshold = gr.Number(
                        label="Limiar Mínimo de Linhas para Alerta",
                        value=1,
                        precision=0,
                    )
                pb_sql = gr.Textbox(
                    label="Consulta SQL de Monitoramento",
                    lines=2,
                    value="SELECT cluster_name, team_owner, idle_pct, estimated_cost_usd FROM gold_finops_dbu_usage WHERE idle_pct >= 50",
                )
                with gr.Row():
                    wh_channel = gr.Dropdown(
                        label="Canal de Destino",
                        choices=[
                            ("Power Automate", "power-automate"),
                            ("Microsoft Teams", "teams"),
                            ("Slack", "slack"),
                            ("Discord", "discord"),
                            ("Webhook Genérico", "generic"),
                        ],
                        value="power-automate",
                    )
                    wh_url = gr.Textbox(
                        label="URL do Webhook",
                        placeholder="https://prod-xx.westus.logic.azure.com/...",
                        value="",
                    )
                    wh_dry_run = gr.Checkbox(
                        label="Dry-Run (Simular payload sem enviar HTTP)",
                        value=True,
                    )
                with gr.Row():
                    wh_send_btn = gr.Button("📣 Disparar/Simular Webhook", variant="secondary")
                    pb_export_btn = gr.Button("📦 Exportar Playbook (YAML + Python)", variant="primary")
                wh_response_json = gr.JSON(label="Resposta / Payload do Webhook")
                with gr.Row():
                    pb_yaml_code = gr.Code(label="Playbook YAML (Agendamento & Condição)", language="yaml", value="")
                    pb_py_code = gr.Code(label="Script Python Standalone", language="python", value="")
                with gr.Row():
                    pb_yaml_file = gr.File(label="Download Playbook (.yaml)")
                    pb_py_file = gr.File(label="Download Script (.py)")

        # ==================== CALLBACKS ====================

        def on_test_connection(
            holder: Optional[_ClientHolder],
            is_demo: bool,
            is_ro: bool,
            host: str,
            path: str,
            token: str,
            cat: str,
            sch: str,
        ):
            try:
                new_holder, client = _ensure_client(
                    holder, is_demo, is_ro, host, path, token, cat, sch, force_recreate=True
                )
                ok, msg = client.test_connection()
                tables = client.list_tables() if ok else []
                first_tbl = tables[0] if tables else None
                rep_tbl = "gold_finops_dbu_usage" if "gold_finops_dbu_usage" in tables else first_tbl
                sch_df = _schema_to_df(client, first_tbl) if first_tbl else pd.DataFrame(columns=["Coluna", "Tipo", "Comentário"])
                status_icon = "✅" if ok else "❌"
                status_txt = (
                    f"{status_icon} **{msg}** · Tabelas disponíveis ({len(tables)}): "
                    f"`{', '.join(tables) if tables else 'nenhuma'}`"
                )
                return (
                    new_holder,
                    status_txt,
                    gr.update(choices=tables, value=first_tbl),
                    gr.update(choices=tables, value=rep_tbl),
                    gr.update(choices=tables, value=first_tbl),
                    sch_df,
                )
            except Exception as exc:
                return (
                    holder,
                    f"❌ **Erro ao conectar:** {exc}",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    pd.DataFrame(columns=["Coluna", "Tipo", "Comentário"]),
                )

        def on_refresh_tables(
            holder: Optional[_ClientHolder],
            is_demo: bool,
            is_ro: bool,
            host: str,
            path: str,
            token: str,
            cat: str,
            sch: str,
        ):
            try:
                new_holder, client = _ensure_client(holder, is_demo, is_ro, host, path, token, cat, sch)
                tables = client.list_tables()
                first_tbl = tables[0] if tables else None
                rep_tbl = "gold_finops_dbu_usage" if "gold_finops_dbu_usage" in tables else first_tbl
                sch_df = _schema_to_df(client, first_tbl) if first_tbl else pd.DataFrame(columns=["Coluna", "Tipo", "Comentário"])
                return (
                    new_holder,
                    gr.update(choices=tables, value=first_tbl),
                    gr.update(choices=tables, value=rep_tbl),
                    gr.update(choices=tables, value=first_tbl),
                    sch_df,
                    f"🔄 Lista de tabelas atualizada ({len(tables)} encontradas).",
                )
            except Exception as exc:
                return holder, gr.update(), gr.update(), gr.update(), pd.DataFrame(), f"❌ Erro ao listar tabelas: {exc}"

        def on_select_table(
            holder: Optional[_ClientHolder],
            is_demo: bool,
            is_ro: bool,
            host: str,
            path: str,
            token: str,
            cat: str,
            sch: str,
            table_name: Optional[str],
        ):
            try:
                new_holder, client = _ensure_client(holder, is_demo, is_ro, host, path, token, cat, sch)
                sch_df = _schema_to_df(client, table_name or "")
                return new_holder, sch_df
            except Exception:
                return holder, pd.DataFrame(columns=["Coluna", "Tipo", "Comentário"])

        def on_run_sql(
            holder: Optional[_ClientHolder],
            is_demo: bool,
            is_ro: bool,
            host: str,
            path: str,
            token: str,
            cat: str,
            sch: str,
            sql_text: str,
        ):
            new_holder, client = _ensure_client(holder, is_demo, is_ro, host, path, token, cat, sch)
            try:
                df = client.query_df(sql_text)
                csv_p, xlsx_p = _export_dataframe_files(df, "openbrick_consulta")
                return (
                    new_holder,
                    f"✅ Consulta executada com sucesso: **{len(df)}** linhas retornadas.",
                    df,
                    csv_p,
                    xlsx_p,
                )
            except SQLGuardrailError as exc:
                return (
                    new_holder,
                    f"⚠️ **Bloqueado pelo SQL Guardrail (Modo Somente Leitura):** {exc}",
                    pd.DataFrame(),
                    None,
                    None,
                )
            except Exception as exc:
                return (
                    new_holder,
                    f"❌ **Erro ao executar SQL:** {exc}",
                    pd.DataFrame(),
                    None,
                    None,
                )

        def on_run_batch(
            holder: Optional[_ClientHolder],
            is_demo: bool,
            is_ro: bool,
            host: str,
            path: str,
            token: str,
            cat: str,
            sch: str,
            provider: str,
            model: str,
            api_key: str,
            base_url: str,
            temperature: float,
            max_tokens: int,
            source_sql: str,
            target_col: str,
            preset_key: str,
            custom_tpl: str,
            max_rows: int,
            max_workers: int,
            output_table: str,
        ):
            new_holder, client = _ensure_client(holder, is_demo, is_ro, host, path, token, cat, sch)
            llm = _build_llm(provider, model, api_key, base_url, temperature, max_tokens)
            try:
                runner = BatchAIRunner(client, llm)
                res = runner.run_batch(
                    source_sql=source_sql,
                    target_column=target_col,
                    preset_key=preset_key,
                    custom_template=custom_tpl,
                    max_rows=int(max_rows),
                    max_workers=int(max_workers),
                    output_table=output_table,
                )
                if res.rows_processed == 0:
                    return (
                        new_holder,
                        [],
                        "⚠️ A consulta de origem não retornou registros para processar.",
                        pd.DataFrame(),
                        "",
                        None,
                        None,
                        _format_llm_status(llm),
                    )
                kpi_md = (
                    f"✅ **Batch AI concluído!** · **Linhas:** `{res.rows_processed}` · "
                    f"**Tempo:** `{res.elapsed_sec}s` · **Tokens est.:** `{res.estimated_tokens}` · "
                    f"**Economia DBU estimada:** `US$ {res.estimated_dbu_usd_saved:.4f}`"
                )
                preview_sql = "\n\n".join(res.writeback_sql)
                csv_p, xlsx_p = _export_dataframe_files(res.dataframe, "openbrick_batch_ai")
                return (
                    new_holder,
                    res.writeback_sql,
                    kpi_md,
                    res.dataframe,
                    preview_sql,
                    csv_p,
                    xlsx_p,
                    _format_llm_status(llm),
                )
            except SQLGuardrailError as exc:
                return (
                    new_holder,
                    [],
                    f"⚠️ **Bloqueado pelo SQL Guardrail:** {exc}",
                    pd.DataFrame(),
                    "",
                    None,
                    None,
                    _format_llm_status(llm),
                )
            except Exception as exc:
                return (
                    new_holder,
                    [],
                    f"❌ **Erro no Batch AI:** {exc}",
                    pd.DataFrame(),
                    "",
                    None,
                    None,
                    _format_llm_status(llm),
                )

        def on_apply_writeback(
            holder: Optional[_ClientHolder],
            is_demo: bool,
            is_ro: bool,
            host: str,
            path: str,
            token: str,
            cat: str,
            sch: str,
            statements: List[str],
            dry_run: bool,
        ):
            new_holder, client = _ensure_client(holder, is_demo, is_ro, host, path, token, cat, sch)
            if not statements:
                return (
                    new_holder,
                    "⚠️ Execute o **Batch AI** primeiro para gerar os comandos SQL de write-back.",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            try:
                res = client.execute_statements(list(statements), dry_run=bool(dry_run))
                tables = client.list_tables()
                if res.get("dry_run"):
                    msg = f"🧪 **Dry-Run:** `{res.get('preview_count', len(statements))}` comandos SQL prontos para execução. Desmarque **Dry-Run** para gravar no Lakehouse."
                else:
                    msg = f"✅ **Write-Back aplicado!** `{res.get('executed_count', 0)}` comandos executados com sucesso (`{res.get('status', '')}`)."
                return (
                    new_holder,
                    msg,
                    gr.update(choices=tables),
                    gr.update(choices=tables),
                    gr.update(choices=tables),
                )
            except Exception as exc:
                return new_holder, f"❌ **Erro ao aplicar Write-Back:** {exc}", gr.update(), gr.update(), gr.update()

        def on_change_seed_preset(preset_key: str):
            info = TEST_TABLE_PRESETS.get(preset_key or "custom", TEST_TABLE_PRESETS["custom"])
            return info.get("description", ""), info.get("default_table", "")

        def on_generate_test_table(
            holder: Optional[_ClientHolder],
            is_demo: bool,
            is_ro: bool,
            host: str,
            path: str,
            token: str,
            cat: str,
            sch: str,
            provider: str,
            model: str,
            api_key: str,
            base_url: str,
            temperature: float,
            max_tokens: int,
            preset_key: str,
            target_mode: str,
            target_tbl: str,
            existing_tbl: Optional[str],
            prompt_text: str,
            row_count: int,
            auto_apply: bool,
            overwrite: bool,
        ):
            new_holder, client = _ensure_client(holder, is_demo, is_ro, host, path, token, cat, sch)
            llm = _build_llm(provider, model, api_key, base_url, temperature, max_tokens)
            try:
                use_existing = (target_mode or "create_new") == "populate_existing"
                existing_arg = (existing_tbl or "").strip() if use_existing else ""
                table_arg = "" if use_existing else (target_tbl or "").strip()

                generator = TestTableGenerator(client, llm)
                res = generator.create_test_table(
                    description=prompt_text or "",
                    table_name=table_arg,
                    preset_key=preset_key or "custom",
                    row_count=int(row_count),
                    existing_table=existing_arg,
                    overwrite=bool(overwrite),
                    dry_run=not bool(auto_apply),
                )

                sch_preview_df = pd.DataFrame(
                    [
                        {
                            "Coluna": c.get("name", ""),
                            "Tipo": c.get("type", ""),
                            "Comentário": c.get("comment", ""),
                        }
                        for c in res.schema_columns
                    ]
                )
                csv_p, xlsx_p = _export_dataframe_files(res.dataframe, f"openbrick_teste_{res.short_table_name}")
                sql_preview = "\n\n".join(res.sql_statements)

                tables = client.list_tables()
                selected_tbl = None
                for cand in (res.full_table_name, res.short_table_name):
                    if cand in tables:
                        selected_tbl = cand
                        break

                overwrite_note = (
                    "\n\nℹ️ _Nota de segurança: 'Recriar tabela do zero (DROP & CREATE)' foi ignorado no modo "
                    "**Popular tabela já existente** para preservar os registros originais da tabela._"
                    if (use_existing and bool(overwrite))
                    else ""
                )

                if res.dry_run:
                    status_md = (
                        f"🧪 **Prévia gerada em modo Dry-Run!** · **Tabela alvo:** `{res.full_table_name}` · "
                        f"**Linhas sintéticas:** `{res.rows_generated}` · **Colunas:** `{len(res.schema_columns)}` · "
                        f"Clique em **Aplicar SQL da Prévia** ou marque a execução automática para criar no Lakehouse."
                        f"{overwrite_note}"
                    )
                else:
                    status_md = (
                        f"✅ **Tabela criada e populada com sucesso!** · **Tabela:** `{res.full_table_name}` · "
                        f"**Modo:** `{res.mode}` · **Linhas inseridas:** `{res.rows_generated}` · "
                        f"**Colunas:** `{len(res.schema_columns)}` · "
                        f"**Economia DBU estimada:** `US$ {res.estimated_dbu_usd_saved:.4f}`\n\n"
                        f"👉 _A tabela já está disponível nas abas **Explorer SQL**, **Batch AI Studio**, **Governança & LGPD** e **Relatórios No-Code**!_"
                        f"{overwrite_note}"
                    )

                dd_update = gr.update(choices=tables, value=selected_tbl) if selected_tbl else gr.update(choices=tables)
                explorer_sch_update = _schema_to_df(client, selected_tbl) if (selected_tbl and not res.dry_run) else gr.update()
                return (
                    new_holder,
                    [] if not res.dry_run else res.sql_statements,
                    status_md,
                    res.dataframe,
                    sch_preview_df,
                    sql_preview,
                    csv_p,
                    xlsx_p,
                    dd_update,
                    dd_update,
                    dd_update,
                    _format_llm_status(llm),
                    explorer_sch_update,
                )
            except Exception as exc:
                return (
                    new_holder,
                    [],
                    f"❌ **Erro ao gerar/criar tabela de teste:** {exc}",
                    pd.DataFrame(),
                    pd.DataFrame(columns=["Coluna", "Tipo", "Comentário"]),
                    "",
                    None,
                    None,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    _format_llm_status(llm),
                    gr.update(),
                )

        def on_apply_seed_sql(
            holder: Optional[_ClientHolder],
            is_demo: bool,
            is_ro: bool,
            host: str,
            path: str,
            token: str,
            cat: str,
            sch: str,
            statements: List[str],
        ):
            new_holder, client = _ensure_client(holder, is_demo, is_ro, host, path, token, cat, sch)
            if not statements:
                return (
                    new_holder,
                    "⚠️ Gere uma prévia em **Dry-Run** primeiro (ou gere uma nova prévia se o SQL anterior já foi aplicado).",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    [],
                    gr.update(),
                )
            try:
                res = client.execute_statements(list(statements), dry_run=False)
                tables = client.list_tables()
                selected_tbl = None
                for stmt in statements:
                    m_tbl = re.search(
                        r"(?:CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?|INSERT\s+INTO\s+)([^\s(;]+)",
                        stmt,
                        re.IGNORECASE,
                    )
                    if m_tbl:
                        raw_target = m_tbl.group(1).strip("`")
                        short_target = raw_target.split(".")[-1]
                        for cand in (raw_target, short_target):
                            if cand in tables:
                                selected_tbl = cand
                                break
                    if selected_tbl:
                        break

                dd_update = gr.update(choices=tables, value=selected_tbl) if selected_tbl else gr.update(choices=tables)
                explorer_sch_update = _schema_to_df(client, selected_tbl) if selected_tbl else gr.update()
                msg = (
                    f"✅ **SQL aplicado com sucesso no Lakehouse!** `{res.get('executed_count', 0)}` comandos executados "
                    f"(`{res.get('status', '')}`). A tabela já está pronta para uso em todas as abas."
                )
                return (
                    new_holder,
                    msg,
                    dd_update,
                    dd_update,
                    dd_update,
                    [],
                    explorer_sch_update,
                )
            except Exception as exc:
                return (
                    new_holder,
                    f"❌ **Erro ao aplicar SQL da tabela de teste:** {exc}",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    list(statements),
                    gr.update(),
                )

        def on_run_audit(
            holder: Optional[_ClientHolder],
            is_demo: bool,
            is_ro: bool,
            host: str,
            path: str,
            token: str,
            cat: str,
            sch: str,
            provider: str,
            model: str,
            api_key: str,
            base_url: str,
            temperature: float,
            max_tokens: int,
            tables_raw: str,
            sample_size: int,
        ):
            new_holder, client = _ensure_client(holder, is_demo, is_ro, host, path, token, cat, sch)
            llm = _build_llm(provider, model, api_key, base_url, temperature, max_tokens)
            try:
                table_list = [t.strip() for t in (tables_raw or "").split(",") if t.strip()]
                auditor = GovernanceAuditor(client, llm)
                res = auditor.audit_tables(table_list, sample_size=int(sample_size))
                kpi = (
                    f"✅ **Auditoria concluída!** · **Colunas analisadas:** `{len(res.summary_df)}` · "
                    f"**Colunas com PII/LGPD detectadas:** `{res.pii_columns_found}` · "
                    f"**Comandos Unity Catalog gerados:** `{len(res.unity_catalog_sql)}`"
                )
                return (
                    new_holder,
                    res.unity_catalog_sql,
                    kpi,
                    res.summary_df,
                    res.markdown_dictionary,
                    res.mermaid_diagram,
                    "\n".join(res.unity_catalog_sql),
                    _format_llm_status(llm),
                )
            except Exception as exc:
                return (
                    new_holder,
                    [],
                    f"❌ **Erro na auditoria de governança:** {exc}",
                    pd.DataFrame(),
                    "",
                    "",
                    "",
                    _format_llm_status(llm),
                )

        def on_apply_uc_sql(
            holder: Optional[_ClientHolder],
            is_demo: bool,
            is_ro: bool,
            host: str,
            path: str,
            token: str,
            cat: str,
            sch: str,
            statements: List[str],
            dry_run: bool,
        ):
            new_holder, client = _ensure_client(holder, is_demo, is_ro, host, path, token, cat, sch)
            if not statements:
                return new_holder, "⚠️ Execute **Auditar Catálogo & PII** primeiro para gerar os comandos Unity Catalog.", pd.DataFrame()
            try:
                res = client.execute_statements(list(statements), dry_run=bool(dry_run))
                tables = client.list_tables()
                sch_df = _schema_to_df(client, tables[0]) if tables else pd.DataFrame()
                if res.get("dry_run"):
                    msg = f"🧪 **Dry-Run:** `{res.get('preview_count', len(statements))}` comandos `COMMENT` / `SET TAGS` prontos. Desmarque **Dry-Run** para aplicar."
                else:
                    msg = f"✅ **Comentários e Tags aplicados!** `{res.get('executed_count', 0)}` comandos executados com sucesso."
                return new_holder, msg, sch_df
            except Exception as exc:
                return new_holder, f"❌ **Erro ao aplicar comentários/tags:** {exc}", pd.DataFrame()

        def on_run_report(
            holder: Optional[_ClientHolder],
            is_demo: bool,
            is_ro: bool,
            host: str,
            path: str,
            token: str,
            cat: str,
            sch: str,
            provider: str,
            model: str,
            api_key: str,
            base_url: str,
            temperature: float,
            max_tokens: int,
            table_name: str,
            group_col: str,
            metric_col: str,
            agg_func: str,
            filter_col: str,
            filter_val: str,
            top_n: int,
        ):
            new_holder, client = _ensure_client(holder, is_demo, is_ro, host, path, token, cat, sch)
            llm = _build_llm(provider, model, api_key, base_url, temperature, max_tokens)
            if not table_name or not str(table_name).strip():
                return (
                    new_holder,
                    "⚠️ Selecione ou informe uma tabela válida para gerar o relatório.",
                    None,
                    "",
                    "",
                    pd.DataFrame(),
                    _format_llm_status(llm),
                )
            try:
                schema_cols = client.get_table_schema(str(table_name).strip())
                if not schema_cols:
                    return (
                        new_holder,
                        f"⚠️ A tabela `{table_name}` não foi encontrada ou não possui colunas visíveis.",
                        None,
                        "",
                        "",
                        pd.DataFrame(),
                        _format_llm_status(llm),
                    )
                builder = BusinessReportBuilder(client, llm)
                res = builder.build_visual_report(
                    table_name=str(table_name).strip(),
                    group_by_col=(group_col or "").strip(),
                    metric_col=(metric_col or "").strip(),
                    agg_func=agg_func if agg_func in ALLOWED_AGGS else "COUNT",
                    filter_col=(filter_col or "").strip(),
                    filter_value=(filter_val or "").strip(),
                    top_n=int(top_n),
                )
                if res.dataframe.empty:
                    return (
                        new_holder,
                        "ℹ️ Nenhum registro encontrado para os filtros informados.",
                        None,
                        res.markdown_report,
                        res.sql_generated,
                        res.dataframe,
                        _format_llm_status(llm),
                    )
                fig = px.bar(
                    res.dataframe,
                    x="segment",
                    y="metric_value",
                    title=f"{table_name} — {agg_func}({metric_col or group_col}) por {group_col or 'segmento'}",
                    labels={"segment": "Segmento", "metric_value": "Valor"},
                    text_auto=True,
                )
                fig.update_layout(template="plotly_white", xaxis_tickangle=-25)
                return (
                    new_holder,
                    f"✅ Relatório gerado com **{len(res.dataframe)}** segmentos.",
                    fig,
                    res.markdown_report,
                    res.sql_generated,
                    res.dataframe,
                    _format_llm_status(llm),
                )
            except Exception as exc:
                return (
                    new_holder,
                    f"❌ **Erro ao gerar relatório:** {exc}",
                    None,
                    "",
                    "",
                    pd.DataFrame(),
                    _format_llm_status(llm),
                )

        def on_run_doctor(
            holder: Optional[_ClientHolder],
            is_demo: bool,
            is_ro: bool,
            host: str,
            path: str,
            token: str,
            cat: str,
            sch: str,
            provider: str,
            model: str,
            api_key: str,
            base_url: str,
            temperature: float,
            max_tokens: int,
            custom_log: str,
        ):
            new_holder, client = _ensure_client(holder, is_demo, is_ro, host, path, token, cat, sch)
            llm = _build_llm(provider, model, api_key, base_url, temperature, max_tokens)
            try:
                doctor = JobFailureDoctor(client, llm)
                diag = doctor.diagnose_failed_jobs(custom_error_log=custom_log or "")
                return new_holder, diag, _format_llm_status(llm)
            except Exception as exc:
                return new_holder, f"❌ **Erro ao diagnosticar jobs:** {exc}", _format_llm_status(llm)

        def on_send_webhook(
            title: str,
            sql_query: str,
            task_type: str,
            threshold_rows: float,
            channel: str,
            url: str,
            dry_run: bool,
        ):
            try:
                res = WebhookDispatcher.send(
                    webhook_url=url or "",
                    title=title or "Alerta OpenBrick-AI",
                    summary=f"Playbook '{task_type}' monitorando consulta (limiar >= {int(threshold_rows or 1)} linhas): {sql_query}",
                    target_type=channel or "power-automate",
                    metrics={"threshold_rows": int(threshold_rows or 1), "task_type": task_type},
                    dry_run=bool(dry_run),
                )
                return res
            except Exception as exc:
                return {"sent": False, "error": str(exc)}

        def on_export_playbook(
            title: str,
            sql_query: str,
            task_type: str,
            threshold_rows: float,
            channel: str,
        ):
            bundle = export_playbook_bundle(
                playbook_name=title or "Alerta OpenBrick-AI",
                sql_query=sql_query or "SELECT 1",
                task_type=task_type or "finops_watchdog",
                threshold_rows=int(threshold_rows or 1),
                webhook_target=channel or "power-automate",
            )
            yaml_path = _export_text_file(bundle["yaml"], "openbrick_playbook.yaml")
            py_path = _export_text_file(bundle["python"], "openbrick_playbook.py")
            return bundle["yaml"], bundle["python"], yaml_path, py_path

        # ==================== WIRE EVENTS ====================
        demo.load(
            fn=on_test_connection,
            inputs=[client_state, *conn_inputs],
            outputs=[client_state, conn_status, explorer_table_dd, rep_table_dd, seed_existing_table_dd, schema_df],
        )

        test_conn_btn.click(
            fn=on_test_connection,
            inputs=[client_state, *conn_inputs],
            outputs=[client_state, conn_status, explorer_table_dd, rep_table_dd, seed_existing_table_dd, schema_df],
        )
        refresh_tables_btn.click(
            fn=on_refresh_tables,
            inputs=[client_state, *conn_inputs],
            outputs=[client_state, explorer_table_dd, rep_table_dd, seed_existing_table_dd, schema_df, sql_status],
        )
        explorer_table_dd.change(
            fn=on_select_table,
            inputs=[client_state, *conn_inputs, explorer_table_dd],
            outputs=[client_state, schema_df],
        )
        run_sql_btn.click(
            fn=on_run_sql,
            inputs=[client_state, *conn_inputs, sql_editor],
            outputs=[client_state, sql_status, explorer_results_df, explorer_csv_file, explorer_xlsx_file],
        )

        seed_preset_dd.change(
            fn=on_change_seed_preset,
            inputs=[seed_preset_dd],
            outputs=[seed_prompt, seed_table_name],
        )
        run_seed_btn.click(
            fn=on_generate_test_table,
            inputs=[
                client_state,
                *conn_inputs,
                *llm_inputs,
                seed_preset_dd,
                seed_target_mode,
                seed_table_name,
                seed_existing_table_dd,
                seed_prompt,
                seed_rows_slider,
                seed_auto_apply,
                seed_overwrite,
            ],
            outputs=[
                client_state,
                seed_sql_state,
                seed_status,
                seed_preview_df,
                seed_schema_df,
                seed_sql_code,
                seed_csv_file,
                seed_xlsx_file,
                explorer_table_dd,
                rep_table_dd,
                seed_existing_table_dd,
                llm_status,
                schema_df,
            ],
        )
        apply_seed_sql_btn.click(
            fn=on_apply_seed_sql,
            inputs=[client_state, *conn_inputs, seed_sql_state],
            outputs=[
                client_state,
                seed_status,
                explorer_table_dd,
                rep_table_dd,
                seed_existing_table_dd,
                seed_sql_state,
                schema_df,
            ],
        )

        run_batch_btn.click(
            fn=on_run_batch,
            inputs=[
                client_state,
                *conn_inputs,
                *llm_inputs,
                batch_source_sql,
                batch_target_col,
                batch_preset,
                batch_custom_tpl,
                batch_max_rows,
                batch_max_workers,
                batch_output_table,
            ],
            outputs=[
                client_state,
                writeback_sql_state,
                batch_kpis,
                batch_results_df,
                batch_writeback_code,
                batch_csv_file,
                batch_xlsx_file,
                llm_status,
            ],
        )
        apply_writeback_btn.click(
            fn=on_apply_writeback,
            inputs=[client_state, *conn_inputs, writeback_sql_state, batch_dry_run],
            outputs=[client_state, writeback_status, explorer_table_dd, rep_table_dd, seed_existing_table_dd],
        )

        run_audit_btn.click(
            fn=on_run_audit,
            inputs=[client_state, *conn_inputs, *llm_inputs, gov_tables_input, gov_sample_size],
            outputs=[
                client_state,
                uc_sql_state,
                gov_kpis,
                gov_summary_df,
                gov_md_dict,
                gov_mermaid,
                gov_uc_sql,
                llm_status,
            ],
        )
        apply_uc_btn.click(
            fn=on_apply_uc_sql,
            inputs=[client_state, *conn_inputs, uc_sql_state, gov_dry_run],
            outputs=[client_state, gov_apply_status, schema_df],
        )

        run_report_btn.click(
            fn=on_run_report,
            inputs=[
                client_state,
                *conn_inputs,
                *llm_inputs,
                rep_table_dd,
                rep_group_col,
                rep_metric_col,
                rep_agg,
                rep_filter_col,
                rep_filter_val,
                rep_top_n,
            ],
            outputs=[client_state, rep_status, rep_plot, rep_md, rep_sql, rep_df, llm_status],
        )
        run_doctor_btn.click(
            fn=on_run_doctor,
            inputs=[client_state, *conn_inputs, *llm_inputs, doc_custom_log],
            outputs=[client_state, doc_output, llm_status],
        )
        wh_send_btn.click(
            fn=on_send_webhook,
            inputs=[pb_name, pb_sql, pb_task_type, pb_threshold, wh_channel, wh_url, wh_dry_run],
            outputs=[wh_response_json],
        )
        pb_export_btn.click(
            fn=on_export_playbook,
            inputs=[pb_name, pb_sql, pb_task_type, pb_threshold, wh_channel],
            outputs=[pb_yaml_code, pb_py_code, pb_yaml_file, pb_py_file],
        )

    return demo


def launch_app(
    server_name: str = "0.0.0.0",
    server_port: Optional[int] = None,
    share: bool = False,
    default_demo_mode: bool = True,
) -> Any:
    """Inicializa a interface Gradio do OpenBrick-AI com compatibilidade Gradio 4/5/6."""
    demo = build_app(default_demo_mode=default_demo_mode)
    launch_params = inspect.signature(demo.launch).parameters
    launch_kwargs: Dict[str, Any] = {
        "server_name": server_name,
        "share": bool(share),
    }
    if server_port is not None:
        launch_kwargs["server_port"] = int(server_port)
    if "theme" in launch_params and "theme" not in inspect.signature(gr.Blocks.__init__).parameters and hasattr(gr, "themes"):
        launch_kwargs["theme"] = gr.themes.Soft()
    return demo.launch(**launch_kwargs)
