"""Testes dos componentes visuais do notebook (notebook_ui.py) em modo Sandbox Offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openbrick_ai import (
    BatchAIRunner,
    BusinessReportBuilder,
    DatabricksConfig,
    GovernanceAuditor,
    JobFailureDoctor,
    LLMConfig,
    LLMEngine,
    build_executive_plotly_figure,
    create_client,
    display_card,
    render_batch_and_governance_card,
    render_environment_card,
    render_executive_report_card,
    render_gradio_launch_card,
    render_install_banner,
    render_seed_result_card,
)
from openbrick_ai.test_data import TestTableGenerator

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "OpenBrick_AI_Colab.ipynb"


@pytest.fixture()
def sandbox():
    client = create_client(DatabricksConfig(demo_mode=True, read_only=True))
    llm = LLMEngine(LLMConfig(provider="smart-offline"))
    return client, llm


def _assert_card(html: str, *needles: str) -> None:
    assert isinstance(html, str) and html.strip().startswith("<div")
    assert "<script" not in html.lower()
    for needle in needles:
        assert needle in html, f"'{needle}' ausente do cartão"


def test_install_banner_reflects_connector_state():
    ready = render_install_banner(version="9.9.9", databricks_connector_ready=True)
    light = render_install_banner(version="9.9.9", databricks_connector_ready=False)
    _assert_card(ready, "9.9.9")
    _assert_card(light, "9.9.9")
    assert ready != light


def test_environment_card_shows_mode_catalog_and_tables():
    html = render_environment_card(
        connected=True,
        message="ok",
        demo_mode=True,
        read_only=True,
        catalog="demo_lakehouse",
        schema="ops_analytics",
        llm_provider="smart-offline",
        llm_model="smart-offline",
        tables=["gold_support_tickets", "silver_customers_crm"],
    )
    _assert_card(html, "demo_lakehouse.ops_analytics", "gold_support_tickets", "silver_customers_crm", "smart-offline")


def test_environment_card_escapes_untrusted_message():
    html = render_environment_card(
        connected=False,
        message="<script>alert('x')</script>",
        demo_mode=False,
        read_only=False,
        catalog="main",
        schema="default",
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        tables=[],
    )
    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html


def test_seed_result_card_for_medical_csat(sandbox):
    client, llm = sandbox
    result = TestTableGenerator(client, llm).create_test_table(
        description="Quero simular um CSAT de atendimentos de médico",
        table_name="csat_atendimentos_medicos",
        row_count=6,
        dry_run=False,
    )
    _assert_card(render_seed_result_card(result), "csat_atendimentos_medicos", "nota_csat")


def test_batch_and_governance_card(sandbox):
    client, llm = sandbox
    batch = BatchAIRunner(client, llm).run_batch(
        source_sql="SELECT ticket_id, raw_message FROM gold_support_tickets",
        target_column="raw_message",
        preset_key="sentiment_analysis",
        max_rows=4,
    )
    audit = GovernanceAuditor(client, llm).audit_tables(["silver_customers_crm"], sample_size=20)
    html = render_batch_and_governance_card(batch, audit, preset_key="sentiment_analysis")
    _assert_card(html, "sentiment_analysis", "silver_customers_crm")
    # Batch opcional: o cartão deve renderizar mesmo sem resultado de Batch AI
    _assert_card(render_batch_and_governance_card(None, audit))


def test_executive_report_card_and_plotly_figure(sandbox):
    client, llm = sandbox
    report = BusinessReportBuilder(client, llm).build_visual_report(
        table_name="gold_finops_dbu_usage",
        group_by_col="workload_type",
        metric_col="estimated_cost_usd",
        agg_func="SUM",
    )
    doctor_md = JobFailureDoctor(client, llm).diagnose_failed_jobs()
    html = render_executive_report_card(report, title="FinOps", doctor_markdown=doctor_md, metric_unit="US$")
    _assert_card(html, "FinOps", "All-Purpose Compute")
    fig = build_executive_plotly_figure(report)
    assert fig is not None and len(fig.data) >= 1


def test_gradio_launch_card_variants():
    shared = render_gradio_launch_card(share=True, demo_mode=True)
    local = render_gradio_launch_card(share=False, demo_mode=False)
    _assert_card(shared)
    _assert_card(local)
    assert shared != local


def test_display_card_falls_back_without_ipython(monkeypatch, capsys):
    import builtins

    real_import = builtins.__import__

    def _no_ipython(name, *args, **kwargs):
        if name.startswith("IPython"):
            raise ImportError("sem IPython")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_ipython)
    display_card("<div><b>Olá</b></div>", fallback_text="Texto alternativo")
    out = capsys.readouterr().out
    assert out.strip() != ""


def test_notebook_cells_use_visual_cards_and_forms():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    for cell in code_cells:
        src = "".join(cell["source"])
        assert src.lstrip().startswith("#@title"), f"célula {cell.get('id')} sem formulário #@title"
        assert cell.get("metadata", {}).get("cellView") == "form"
    joined = "\n".join("".join(c["source"]) for c in code_cells)
    for fn in (
        "render_install_banner",
        "render_environment_card",
        "render_seed_result_card",
        "render_batch_and_governance_card",
        "render_executive_report_card",
        "render_gradio_launch_card",
    ):
        assert fn in joined, f"notebook não usa {fn}"
