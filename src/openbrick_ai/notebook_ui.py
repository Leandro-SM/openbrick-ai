"""Componentes visuais ricos (HTML/CSS + Plotly) para Google Colab e Jupyter Notebooks.

Projetado para oferecer alto contraste tanto no Tema Claro quanto no Tema Escuro do
Google Colab, JupyterLab, VS Code e visualização estática no GitHub, sem exigir
dependências pesadas em tempo de importação.
"""

from __future__ import annotations

import html
import math
import numbers
import re
from typing import Any, Iterable, List, Optional, Sequence

import pandas as pd

from .automations import BusinessReportResult
from .batch_ai import BatchRunResult
from .governance import GovernanceAuditResult
from .test_data import TestTableResult

_FONT_STACK = (
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
)
_MONO_STACK = (
    "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"
)


def _esc(value: Any) -> str:
    """Escapa qualquer valor dinâmico para HTML seguro (prevenindo XSS e quebra por tipos como ARRAY<STRING>)."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def _is_missing(value: Any) -> bool:
    """Detecta None/NaN com segurança mesmo para listas, dicionários ou arrays de tipos complexos Delta."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, (list, dict, tuple, set)):
        return False
    try:
        res = pd.isna(value)
        if isinstance(res, bool):
            return res
    except Exception:
        return False
    return False


def _truncate(text: str, max_len: int = 110) -> str:
    clean = str(text or "").strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max(1, max_len - 1)].rstrip() + "…"


def _pill(
    label: str,
    bg: str = "#1e293b",
    fg: str = "#e2e8f0",
    border: str = "#334155",
) -> str:
    return (
        f'<span style="display:inline-block;padding:3px 10px;border-radius:999px;'
        f"background-color:{bg};color:{fg};border:1px solid {border};"
        f'font-size:11.5px;font-weight:600;line-height:1.4;white-space:nowrap;">'
        f"{_esc(label)}</span>"
    )


def _kpi_tile(
    label: str,
    value: str,
    subtext: str = "",
    accent: str = "#38bdf8",
) -> str:
    sub_html = (
        f'<div style="font-size:11.5px;color:#94a3b8;margin-top:4px;line-height:1.35;">{_esc(subtext)}</div>'
        if subtext
        else ""
    )
    return (
        '<td style="background-color:#1e293b;color:#f8fafc;border:1px solid #334155;'
        f"border-top:3px solid {accent};border-radius:10px;padding:12px 14px;"
        'vertical-align:top;width:25%;">'
        f'<div style="font-size:11px;text-transform:uppercase;letter-spacing:0.06em;'
        f'color:#94a3b8;font-weight:700;">{_esc(label)}</div>'
        f'<div style="font-size:18px;font-weight:800;color:#f8fafc;margin-top:5px;'
        f'word-break:break-word;line-height:1.25;">{_esc(value)}</div>'
        f"{sub_html}"
        "</td>"
    )


def _kpi_grid(tiles: Sequence[str]) -> str:
    if not tiles:
        return ""
    return (
        '<table role="presentation" style="width:100%;border-collapse:separate;'
        'border-spacing:10px;margin:10px -10px 6px -10px;background-color:transparent;">'
        f"<tr>{''.join(tiles)}</tr>"
        "</table>"
    )


def _card_shell(
    step_badge: str,
    title: str,
    subtitle: str,
    body_html: str,
    right_pills_html: str = "",
    accent_gradient: str = "linear-gradient(90deg, #FF3621 0%, #fb923c 45%, #38bdf8 100%)",
) -> str:
    right_block = (
        f'<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">{right_pills_html}</div>'
        if right_pills_html
        else ""
    )
    return (
        f'<div style="font-family:{_FONT_STACK};background-color:#0f172a;color:#f8fafc;'
        "border:1px solid #334155;border-radius:14px;overflow:hidden;"
        'box-shadow:0 8px 24px rgba(2,6,23,0.35);margin:8px 0 14px 0;">'
        f'<div style="height:4px;background:{accent_gradient};"></div>'
        '<div style="padding:16px 20px;">'
        '<div style="display:flex;justify-content:space-between;align-items:flex-start;'
        'gap:12px;flex-wrap:wrap;margin-bottom:8px;">'
        "<div>"
        f'<div style="display:inline-block;padding:2px 9px;border-radius:6px;'
        "background-color:#1e293b;color:#fb923c;border:1px solid #475569;"
        'font-size:10.5px;font-weight:800;letter-spacing:0.08em;text-transform:uppercase;'
        f'margin-bottom:6px;">{_esc(step_badge)}</div>'
        f'<div style="font-size:18px;font-weight:800;color:#f8fafc;line-height:1.3;">{_esc(title)}</div>'
        f'<div style="font-size:13px;color:#cbd5e1;margin-top:3px;line-height:1.45;">{_esc(subtitle)}</div>'
        "</div>"
        f"{right_block}"
        "</div>"
        f"{body_html}"
        "</div>"
        "</div>"
    )


def _format_inline_md(escaped_line: str) -> str:
    """Converte **negrito** e `código` em linha já escapada com html.escape()."""
    out = re.sub(
        r"`([^`]+)`",
        (
            f'<code style="font-family:{_MONO_STACK};background-color:#0b1220;color:#7dd3fc;'
            'padding:1px 6px;border-radius:4px;border:1px solid #1e293b;font-size:12px;">\\1</code>'
        ),
        escaped_line,
    )
    out = re.sub(
        r"\*\*([^*]+)\*\*",
        r'<strong style="color:#f8fafc;font-weight:700;">\1</strong>',
        out,
    )
    return out


def _format_markdown_block(md_text: str) -> str:
    """Renderiza Markdown simples (títulos, bullets, blocos de código) em HTML seguro de alto contraste."""
    raw = str(md_text or "").strip()
    if not raw:
        return '<div style="color:#94a3b8;font-size:12.5px;">Nenhum detalhe disponível.</div>'

    lines = raw.splitlines()
    parts: List[str] = []
    in_code = False
    code_buf: List[str] = []
    in_list = False

    def _close_list() -> None:
        nonlocal in_list
        if in_list:
            parts.append("</ul>")
            in_list = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            _close_list()
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                parts.append(
                    f'<pre style="font-family:{_MONO_STACK};background-color:#020617;color:#e2e8f0;'
                    "border:1px solid #334155;border-radius:8px;padding:10px 12px;margin:8px 0;"
                    f'overflow-x:auto;font-size:12px;line-height:1.45;"><code>{_esc(chr(10).join(code_buf))}</code></pre>'
                )
                code_buf = []
            continue

        if in_code:
            code_buf.append(line)
            continue

        if not stripped:
            _close_list()
            continue

        if stripped in {"---", "***", "___"}:
            _close_list()
            parts.append('<hr style="border:none;border-top:1px solid #334155;margin:10px 0;">')
            continue

        if stripped.startswith("### "):
            _close_list()
            heading = _format_inline_md(_esc(stripped[4:].strip()))
            parts.append(
                f'<div style="font-size:13.5px;font-weight:700;color:#f8fafc;margin:10px 0 4px 0;">{heading}</div>'
            )
        elif stripped.startswith("## "):
            _close_list()
            heading = _format_inline_md(_esc(stripped[3:].strip()))
            parts.append(
                f'<div style="font-size:14.5px;font-weight:800;color:#fb923c;margin:12px 0 5px 0;">{heading}</div>'
            )
        elif stripped.startswith("# "):
            _close_list()
            heading = _format_inline_md(_esc(stripped[2:].strip()))
            parts.append(
                f'<div style="font-size:15.5px;font-weight:800;color:#f8fafc;margin:8px 0 6px 0;">{heading}</div>'
            )
        elif stripped.startswith(("- ", "* ")) or re.match(r"^\d+\.\s+", stripped):
            if not in_list:
                parts.append(
                    '<ul style="margin:6px 0 8px 18px;padding:0;color:#e2e8f0;font-size:13px;line-height:1.55;">'
                )
                in_list = True
            item_txt = re.sub(r"^(?:[-*]|\d+\.)\s+", "", stripped)
            parts.append(f'<li style="margin-bottom:4px;">{_format_inline_md(_esc(item_txt))}</li>')
        else:
            _close_list()
            parts.append(
                f'<div style="font-size:13px;color:#e2e8f0;line-height:1.55;margin:4px 0;">'
                f"{_format_inline_md(_esc(stripped))}</div>"
            )

    _close_list()
    if in_code and code_buf:
        parts.append(
            f'<pre style="font-family:{_MONO_STACK};background-color:#020617;color:#e2e8f0;'
            "border:1px solid #334155;border-radius:8px;padding:10px 12px;margin:8px 0;"
            f'overflow-x:auto;font-size:12px;line-height:1.45;"><code>{_esc(chr(10).join(code_buf))}</code></pre>'
        )
    return "".join(parts)


def _collapsible_sql(title: str, statements: Sequence[str], max_chars: int = 3200) -> str:
    joined = "\n\n".join(s.strip() for s in statements if s and s.strip())
    if not joined:
        return ""
    if len(joined) > max_chars:
        joined = joined[:max_chars].rstrip() + "\n-- ... [SQL truncado para visualização rápida]"
    return (
        '<details style="margin-top:12px;background-color:#111827;border:1px solid #334155;'
        'border-radius:9px;padding:8px 12px;">'
        f'<summary style="cursor:pointer;font-size:12.5px;font-weight:700;color:#cbd5e1;'
        f'outline:none;">{_esc(title)}</summary>'
        f'<pre style="font-family:{_MONO_STACK};background-color:#020617;color:#a5f3fc;'
        "border:1px solid #1e293b;border-radius:7px;padding:10px 12px;margin:8px 0 4px 0;"
        f'overflow-x:auto;font-size:11.5px;line-height:1.45;white-space:pre-wrap;"><code>{_esc(joined)}</code></pre>'
        "</details>"
    )


def _format_cell_value(col_name: str, value: Any) -> str:
    """Formata células de DataFrame com badges semânticos para CSAT, sentimento, urgência, PII e NULL."""
    if _is_missing(value):
        return _pill("NULL", bg="#1e293b", fg="#64748b", border="#334155")

    low_col = str(col_name or "").lower()

    if isinstance(value, bool) or type(value).__name__ == "bool_":
        is_true = bool(value)
        return (
            _pill("true", bg="#064e3b", fg="#6ee7b7", border="#059669")
            if is_true
            else _pill("false", bg="#3f1d2e", fg="#fda4af", border="#be123c")
        )

    # Notas CSAT (1 a 5)
    if ("csat" in low_col or low_col in {"nota", "avaliacao", "rating"}) and isinstance(
        value, numbers.Real
    ):
        fval = float(value)
        if not math.isnan(fval) and not math.isinf(fval) and 1.0 <= fval <= 5.0:
            score_num = int(round(fval))
            if score_num >= 4:
                return _pill(f"★ {score_num}/5", bg="#064e3b", fg="#6ee7b7", border="#059669")
            if score_num == 3:
                return _pill(f"★ {score_num}/5", bg="#451a03", fg="#fcd34d", border="#d97706")
            return _pill(f"★ {score_num}/5", bg="#450a0a", fg="#fca5a5", border="#dc2626")

    str_val = str(value).strip()
    up_val = str_val.upper()
    low_val = str_val.lower()

    # Badges de sentimento / urgência em colunas geradas por IA
    if low_col.startswith("ai_"):
        if low_val in {"positive", "positivo"}:
            return _pill(f"🟢 {str_val}", bg="#064e3b", fg="#6ee7b7", border="#059669")
        if low_val in {"negative", "negativo"}:
            return _pill(f"🔴 {str_val}", bg="#450a0a", fg="#fca5a5", border="#dc2626")
        if low_val in {"neutral", "neutro"}:
            return _pill(f"🔵 {str_val}", bg="#1e3a5f", fg="#93c5fd", border="#2563eb")
        if up_val == "CRITICAL":
            return _pill("🚨 CRITICAL", bg="#450a0a", fg="#fca5a5", border="#dc2626")
        if up_val == "HIGH":
            return _pill("⚠️ HIGH", bg="#451a03", fg="#fcd34d", border="#d97706")
        if up_val in {"NORMAL", "LOW"}:
            return _pill(f"✅ {up_val}", bg="#064e3b", fg="#6ee7b7", border="#059669")

    # Destaques de redação LGPD
    if any(tok in str_val for tok in ("[CPF_REDACTED]", "[EMAIL_REDACTED]", "[PHONE_REDACTED]")):
        escaped = _esc(_truncate(str_val, 160))
        for tok in ("[CPF_REDACTED]", "[EMAIL_REDACTED]", "[PHONE_REDACTED]"):
            badge = (
                '<span style="display:inline-block;padding:1px 6px;border-radius:4px;'
                "background-color:#3b0764;color:#e9d5ff;border:1px solid #7e22ce;"
                f'font-size:11px;font-weight:700;">{tok}</span>'
            )
            escaped = escaped.replace(tok, badge)
        return escaped

    if isinstance(value, numbers.Integral):
        return f'<span style="font-family:{_MONO_STACK};color:#e2e8f0;">{int(value)}</span>'

    if isinstance(value, numbers.Real):
        fval = float(value)
        if math.isinf(fval) or math.isnan(fval):
            return _esc(str(value))
        return f'<span style="font-family:{_MONO_STACK};color:#e2e8f0;">{fval:,.2f}</span>'

    short = _truncate(str_val, 95)
    return f'<span title="{_esc(str_val)}" style="color:#e2e8f0;">{_esc(short)}</span>'


def _render_dataframe_table(
    df: pd.DataFrame,
    max_rows: int = 8,
    highlight_prefixes: Iterable[str] = ("ai_",),
    highlight_suffixes: Iterable[str] = ("_redacted",),
) -> str:
    if df is None or df.empty:
        return (
            '<div style="background-color:#1e293b;color:#94a3b8;border:1px dashed #475569;'
            'border-radius:8px;padding:12px;font-size:12.5px;text-align:center;">'
            "Nenhum registro retornado para visualização."
            "</div>"
        )

    prefixes = tuple(highlight_prefixes)
    suffixes = tuple(highlight_suffixes)
    cols = list(df.columns)

    th_cells: List[str] = []
    for col in cols:
        col_str = str(col)
        is_ai = col_str.lower().startswith(prefixes) or col_str.lower().endswith(suffixes)
        bg = "#31102f" if is_ai else "#1e293b"
        fg = "#f9a8d4" if is_ai else "#cbd5e1"
        prefix_icon = "⚡ " if is_ai else ""
        th_cells.append(
            f'<th style="background-color:{bg};color:{fg};padding:8px 10px;text-align:left;'
            "font-size:11.5px;font-weight:700;border-bottom:1px solid #334155;"
            f'white-space:nowrap;">{prefix_icon}{_esc(col_str)}</th>'
        )

    body_rows: List[str] = []
    preview_df = df.head(max(1, int(max_rows)))
    for row_idx, (_, row) in enumerate(preview_df.iterrows()):
        row_bg = "#0f172a" if row_idx % 2 == 0 else "#131c31"
        tds: List[str] = []
        for col in cols:
            col_str = str(col)
            cell_html = _format_cell_value(col_str, row[col])
            tds.append(
                f'<td style="background-color:{row_bg};color:#e2e8f0;padding:7px 10px;'
                'font-size:12px;border-bottom:1px solid #1e293b;vertical-align:middle;">'
                f"{cell_html}</td>"
            )
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    footer = ""
    if len(df) > len(preview_df):
        footer = (
            f'<div style="font-size:11.5px;color:#94a3b8;margin-top:6px;text-align:right;">'
            f"Exibindo {len(preview_df)} de {len(df)} linhas disponíveis."
            "</div>"
        )

    return (
        '<div style="overflow-x:auto;border:1px solid #334155;border-radius:9px;margin-top:8px;">'
        '<table style="width:100%;border-collapse:collapse;background-color:#0f172a;color:#f8fafc;">'
        f"<thead><tr>{''.join(th_cells)}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
        "</div>"
        f"{footer}"
    )


def _pii_badge(pii_tag: str) -> str:
    tag = str(pii_tag or "NONE").strip().upper()
    if tag in {"", "NONE"}:
        return _pill("✅ Público / Interno", bg="#064e3b", fg="#6ee7b7", border="#059669")
    if tag in {"CPF_BR", "CNPJ_BR", "GOV_ID", "SECRET_CREDENTIAL"}:
        return _pill(f"🔴 {tag}", bg="#450a0a", fg="#fca5a5", border="#dc2626")
    if tag in {"EMAIL", "PHONE_BR", "PHONE", "FINANCIAL_SENSITIVE"}:
        return _pill(f"🟠 {tag}", bg="#451a03", fg="#fcd34d", border="#d97706")
    return _pill(f"🟡 {tag}", bg="#3b0764", fg="#e9d5ff", border="#7e22ce")


def render_install_banner(
    version: str,
    databricks_connector_ready: bool = False,
) -> str:
    """Renderiza banner compacto de confirmação após a instalação do pacote no Colab."""
    connector_pill = (
        _pill("🔌 Conector Databricks SQL: Instalado", bg="#064e3b", fg="#6ee7b7", border="#059669")
        if databricks_connector_ready
        else _pill(
            "🧪 Modo Leve: Sandbox Pronto (marque a opção para instalar databricks-sql-connector)",
            bg="#1e293b",
            fg="#cbd5e1",
            border="#475569",
        )
    )
    body = (
        '<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:6px;">'
        + _pill(f"📦 openbrick-ai v{version}", bg="#1e3a5f", fg="#93c5fd", border="#2563eb")
        + _pill("🎨 Gradio + Plotly prontos", bg="#064e3b", fg="#6ee7b7", border="#059669")
        + connector_pill
        + "</div>"
    )
    return _card_shell(
        step_badge="Passo 1.1 · Instalação Concluída",
        title="Ambiente OpenBrick-AI Instalado com Sucesso",
        subtitle="Siga para o Passo 1.2 abaixo para validar a conexão Lakehouse e o motor de IA.",
        body_html=body,
        right_pills_html=_pill("Zero Model-Serving DBUs", bg="#431407", fg="#fdba74", border="#ea580c"),
    )


def render_environment_card(
    connected: bool,
    message: str,
    demo_mode: bool,
    read_only: bool,
    catalog: str,
    schema: str,
    llm_provider: str,
    llm_model: str,
    tables: Sequence[str],
) -> str:
    """Renderiza painel visual de status do ambiente, Secrets, SQL Guardrails e tabelas do Lakehouse."""
    conn_pill = (
        _pill("🟢 CONECTADO", bg="#064e3b", fg="#6ee7b7", border="#059669")
        if connected
        else _pill("🔴 ERRO DE CONEXÃO", bg="#450a0a", fg="#fca5a5", border="#dc2626")
    )
    mode_pill = (
        _pill("🧪 SANDBOX OFFLINE", bg="#1e3a5f", fg="#93c5fd", border="#2563eb")
        if demo_mode
        else _pill("🏢 DATABRICKS SQL WAREHOUSE", bg="#431407", fg="#fdba74", border="#ea580c")
    )
    guard_pill = (
        _pill("🛡️ GUARDRAIL READ-ONLY ATIVO", bg="#064e3b", fg="#a7f3d0", border="#059669")
        if read_only
        else _pill("✍️ ESCRITA HABILITADA", bg="#451a03", fg="#fcd34d", border="#d97706")
    )

    kpis = _kpi_grid(
        [
            _kpi_tile(
                "Modo de Dados",
                "Sandbox SQLite" if demo_mode else "Databricks Warehouse",
                "Fallback automático sem credenciais" if demo_mode else "Conectado via Secrets/Env",
                accent="#38bdf8" if demo_mode else "#FF3621",
            ),
            _kpi_tile(
                "Catálogo · Schema",
                f"{catalog or 'main'}.{schema or 'default'}",
                "Proteção SQL Read-Only ativa" if read_only else "Escrita direta liberada",
                accent="#10b981",
            ),
            _kpi_tile(
                "Motor LLM",
                llm_provider or "smart-offline",
                f"Modelo: {llm_model or 'smart-offline'}",
                accent="#a855f7",
            ),
            _kpi_tile(
                "Tabelas Disponíveis",
                str(len(tables)),
                "Prontas para SQL, Batch AI & LGPD",
                accent="#f59e0b",
            ),
        ]
    )

    if tables:
        chips = "".join(
            f'<span style="display:inline-block;margin:3px 6px 3px 0;padding:4px 10px;'
            f"border-radius:7px;background-color:#1e293b;color:#e2e8f0;border:1px solid #334155;"
            f'font-family:{_MONO_STACK};font-size:12px;">🗄️ {_esc(tbl)}</span>'
            for tbl in tables
        )
    else:
        chips = '<span style="color:#94a3b8;font-size:12px;">Nenhuma tabela listada no momento.</span>'

    msg_box = (
        '<div style="background-color:#111827;border:1px solid #334155;border-radius:9px;'
        'padding:10px 12px;margin-top:8px;">'
        f'<div style="font-size:12px;color:#cbd5e1;"><strong style="color:#f8fafc;">Diagnóstico:</strong> '
        f"{_esc(message)}</div>"
        '<div style="font-size:11.5px;color:#94a3b8;margin-top:8px;margin-bottom:4px;font-weight:700;'
        'text-transform:uppercase;letter-spacing:0.05em;">Tabelas Detectadas no Catálogo</div>'
        f"<div>{chips}</div>"
        "</div>"
    )

    return _card_shell(
        step_badge="Passo 1.2 · Diagnóstico de Conexão & IA",
        title="Ambiente Configurado e Validado",
        subtitle="Credenciais, SQL Guardrails e motor de inferência prontos para execução.",
        body_html=kpis + msg_box,
        right_pills_html=conn_pill + mode_pill + guard_pill,
    )


def render_seed_result_card(
    result: TestTableResult,
    max_preview_rows: int = 8,
) -> str:
    """Renderiza vitrine visual para criação/população de tabelas sintéticas de teste."""
    mode_labels = {
        "create_new": "✨ Nova Tabela Sintética",
        "populate_existing": "📥 População de Tabela Existente",
        "clone_schema": "🧬 Clone de Schema",
    }
    mode_badge = _pill(
        mode_labels.get(result.mode, f"🧪 {result.mode}"),
        bg="#1e3a5f",
        fg="#93c5fd",
        border="#2563eb",
    )
    exec_badge = (
        _pill("🛡️ SIMULAÇÃO DRY-RUN (NÃO GRAVADO)", bg="#451a03", fg="#fcd34d", border="#d97706")
        if result.dry_run
        else _pill("✅ APLICADO NO LAKEHOUSE", bg="#064e3b", fg="#6ee7b7", border="#059669")
    )

    kpis = _kpi_grid(
        [
            _kpi_tile(
                "Tabela Destino",
                result.short_table_name or result.full_table_name,
                result.full_table_name,
                accent="#FF3621",
            ),
            _kpi_tile(
                "Linhas Sintéticas",
                str(result.rows_generated),
                "Dry-Run seguro (prévia SQL)" if result.dry_run else "Inseridas e consultáveis via SQL",
                accent="#10b981",
            ),
            _kpi_tile(
                "Colunas Mapeadas",
                str(len(result.schema_columns)),
                "Com tipos e comentários Unity Catalog",
                accent="#38bdf8",
            ),
            _kpi_tile(
                "Economia Model Serving",
                f"US$ {result.estimated_dbu_usd_saved:.4f}",
                f"{result.estimated_tokens} tokens est. · Zero DBUs",
                accent="#a855f7",
            ),
        ]
    )

    col_chips = "".join(
        f'<span title="{_esc(c.get("comment", ""))}" style="display:inline-block;'
        "margin:3px 6px 3px 0;padding:3px 9px;border-radius:6px;background-color:#1e293b;"
        f'border:1px solid #334155;font-size:11.5px;color:#f8fafc;font-family:{_MONO_STACK};">'
        f'{_esc(c.get("name", ""))} '
        f'<span style="color:#38bdf8;font-weight:700;">{_esc(c.get("type", "STRING"))}</span></span>'
        for c in result.schema_columns
    )

    schema_strip = (
        '<div style="background-color:#111827;border:1px solid #334155;border-radius:9px;'
        'padding:10px 12px;margin:8px 0;">'
        '<div style="font-size:11.5px;font-weight:700;color:#94a3b8;text-transform:uppercase;'
        'letter-spacing:0.05em;margin-bottom:5px;">Schema Projetado (passe o mouse para ver comentários)</div>'
        f"<div>{col_chips}</div>"
        "</div>"
    )

    table_title = (
        '<div style="font-size:12.5px;font-weight:700;color:#cbd5e1;margin-top:10px;">'
        f"📋 Amostra dos Dados Gerados ({_esc(result.short_table_name)})</div>"
    )
    table_html = _render_dataframe_table(result.dataframe, max_rows=max_preview_rows)
    sql_html = _collapsible_sql(
        f"🔍 Ver DDL & INSERT SQL Gerados ({len(result.sql_statements)} instrução/ões)",
        result.sql_statements,
    )

    return _card_shell(
        step_badge="Passo 2 · Estúdio de Dados Sintéticos",
        title=f"Tabela de Teste: {result.full_table_name}",
        subtitle=result.table_comment or result.execution_status,
        body_html=kpis + schema_strip + table_title + table_html + sql_html,
        right_pills_html=mode_badge + exec_badge,
    )


def render_batch_and_governance_card(
    batch_result: Optional[BatchRunResult],
    audit_result: GovernanceAuditResult,
    preset_key: str = "sentiment_analysis",
    max_batch_rows: int = 5,
    max_audit_rows: int = 12,
) -> str:
    """Renderiza painel unificado do Batch AI Studio + Auditoria de Governança Unity Catalog / LGPD."""
    rows_proc = batch_result.rows_processed if batch_result else 0
    elapsed = batch_result.elapsed_sec if batch_result else 0.0
    saved_usd = batch_result.estimated_dbu_usd_saved if batch_result else 0.0
    est_tokens = batch_result.estimated_tokens if batch_result else 0

    audit_df = audit_result.summary_df if audit_result and audit_result.summary_df is not None else pd.DataFrame()
    total_cols_audited = len(audit_df)
    tables_audited = int(audit_df["table"].nunique()) if ("table" in audit_df.columns and not audit_df.empty) else 0
    pii_count = int(audit_result.pii_columns_found) if audit_result else 0

    pii_pill = (
        _pill(f"⚠️ {pii_count} Coluna(s) com PII / LGPD", bg="#450a0a", fg="#fca5a5", border="#dc2626")
        if pii_count > 0
        else _pill("✅ 0 Colunas Sensíveis Detectadas", bg="#064e3b", fg="#6ee7b7", border="#059669")
    )
    preset_pill = _pill(f"⚡ Preset: {preset_key or 'batch_ai'}", bg="#31102f", fg="#f9a8d4", border="#a21caf")

    kpis = _kpi_grid(
        [
            _kpi_tile(
                "Batch AI Processado",
                f"{rows_proc} linhas",
                f"Tempo: {elapsed:.2f}s · Preset {preset_key or 'auto'}",
                accent="#ec4899",
            ),
            _kpi_tile(
                "Economia Estimada",
                f"US$ {saved_usd:.4f}",
                f"{est_tokens} tokens · Zero Model-Serving DBUs",
                accent="#10b981",
            ),
            _kpi_tile(
                "Escopo Auditado",
                f"{total_cols_audited} colunas",
                f"Em {tables_audited} tabela(s) do Lakehouse",
                accent="#38bdf8",
            ),
            _kpi_tile(
                "Scanner LGPD / PII",
                f"{pii_count} sensível(eis)",
                "Tags Unity Catalog geradas automaticamente" if pii_count > 0 else "Nenhuma exposição detectada",
                accent="#ef4444" if pii_count > 0 else "#10b981",
            ),
        ]
    )

    sections: List[str] = [kpis]

    if batch_result is not None and not batch_result.dataframe.empty:
        sections.append(
            '<div style="font-size:13px;font-weight:800;color:#f8fafc;margin-top:10px;">'
            "⚡ Resultados do Enriquecimento em Lote (Batch AI Studio — colunas ⚡ geradas pela IA)</div>"
        )
        sections.append(_render_dataframe_table(batch_result.dataframe, max_rows=max_batch_rows))

    # Tabela visual de Governança & LGPD priorizando colunas com PII no topo
    sections.append(
        '<div style="font-size:13px;font-weight:800;color:#f8fafc;margin-top:14px;">'
        "🛡️ Auditoria de Qualidade, Catálogo & Scanner LGPD (Unity Catalog)</div>"
    )
    if audit_df.empty:
        sections.append(
            '<div style="background-color:#1e293b;color:#94a3b8;border-radius:8px;padding:10px;'
            'margin-top:6px;font-size:12px;">Nenhuma coluna auditada.</div>'
        )
    else:
        sorted_df = audit_df.copy()
        if "pii_classification" in sorted_df.columns:
            sorted_df["_has_pii"] = sorted_df["pii_classification"].astype(str).str.upper().ne("NONE")
            sorted_df = sorted_df.sort_values(by=["_has_pii"], ascending=False, kind="mergesort").drop(
                columns=["_has_pii"]
            )

        preview_audit = sorted_df.head(max(1, int(max_audit_rows)))
        audit_rows_html: List[str] = []
        for idx, (_, row) in enumerate(preview_audit.iterrows()):
            bg = "#0f172a" if idx % 2 == 0 else "#131c31"
            tbl_short = str(row.get("table", "")).split(".")[-1]
            col_name = str(row.get("column", ""))
            col_type = str(row.get("type", "STRING"))
            raw_null = row.get("null_pct", 0.0)
            null_pct = 0.0 if _is_missing(raw_null) else max(0.0, min(100.0, float(raw_null)))
            distinct_cnt = row.get("distinct_sample", 0)
            pii_tag = str(row.get("pii_classification", "NONE"))
            desc = _truncate(str(row.get("auto_description", "")), 95)

            bar_color = "#10b981" if null_pct < 5.0 else ("#f59e0b" if null_pct < 25.0 else "#ef4444")
            null_cell = (
                '<div style="min-width:74px;">'
                f'<div style="font-size:11px;color:#cbd5e1;font-family:{_MONO_STACK};">{null_pct:.1f}%</div>'
                '<div style="width:100%;height:5px;background-color:#1e293b;border-radius:999px;margin-top:2px;">'
                f'<div style="width:{max(3.0, null_pct) if null_pct > 0 else 0.0:.1f}%;height:5px;'
                f'background-color:{bar_color};border-radius:999px;"></div></div></div>'
            )

            audit_rows_html.append(
                "<tr>"
                f'<td style="background-color:{bg};color:#cbd5e1;padding:7px 9px;font-size:11.5px;'
                f'border-bottom:1px solid #1e293b;font-family:{_MONO_STACK};">{_esc(tbl_short)}</td>'
                f'<td style="background-color:{bg};color:#f8fafc;padding:7px 9px;font-size:12px;font-weight:700;'
                f'border-bottom:1px solid #1e293b;font-family:{_MONO_STACK};">{_esc(col_name)}</td>'
                f'<td style="background-color:{bg};color:#38bdf8;padding:7px 9px;font-size:11.5px;'
                f'border-bottom:1px solid #1e293b;font-family:{_MONO_STACK};">{_esc(col_type)}</td>'
                f'<td style="background-color:{bg};color:#e2e8f0;padding:7px 9px;border-bottom:1px solid #1e293b;">'
                f"{null_cell}</td>"
                f'<td style="background-color:{bg};color:#e2e8f0;padding:7px 9px;font-size:11.5px;'
                f'border-bottom:1px solid #1e293b;font-family:{_MONO_STACK};text-align:center;">'
                f"{_esc(distinct_cnt)}</td>"
                f'<td style="background-color:{bg};color:#e2e8f0;padding:7px 9px;border-bottom:1px solid #1e293b;">'
                f"{_pii_badge(pii_tag)}</td>"
                f'<td style="background-color:{bg};color:#cbd5e1;padding:7px 9px;font-size:11.5px;'
                f'border-bottom:1px solid #1e293b;">{_esc(desc)}</td>'
                "</tr>"
            )

        headers = ["Tabela", "Coluna", "Tipo", "Null %", "Distintos", "Classificação LGPD", "Descrição Automática"]
        ths = "".join(
            f'<th style="background-color:#1e293b;color:#cbd5e1;padding:8px 9px;text-align:left;'
            f'font-size:11.5px;font-weight:700;border-bottom:1px solid #334155;white-space:nowrap;">{h}</th>'
            for h in headers
        )
        sections.append(
            '<div style="overflow-x:auto;border:1px solid #334155;border-radius:9px;margin-top:8px;">'
            '<table style="width:100%;border-collapse:collapse;background-color:#0f172a;color:#f8fafc;">'
            f"<thead><tr>{ths}</tr></thead>"
            f"<tbody>{''.join(audit_rows_html)}</tbody>"
            "</table></div>"
        )
        if len(sorted_df) > len(preview_audit):
            sections.append(
                f'<div style="font-size:11.5px;color:#94a3b8;margin-top:5px;text-align:right;">'
                f"Exibindo {len(preview_audit)} de {len(sorted_df)} colunas auditadas (colunas com PII priorizadas no topo)."
                "</div>"
            )

    if batch_result and batch_result.writeback_sql:
        sections.append(
            _collapsible_sql("💾 Ver SQL de Write-Back do Batch AI (Delta Lake)", batch_result.writeback_sql)
        )
    if audit_result and audit_result.unity_catalog_sql:
        sections.append(
            _collapsible_sql(
                f"🏛️ Ver DDL Unity Catalog & Tags LGPD ({len(audit_result.unity_catalog_sql)} comandos)",
                audit_result.unity_catalog_sql,
            )
        )

    return _card_shell(
        step_badge="Passo 3 · Batch AI & Governança LGPD",
        title="Enriquecimento com IA em Lote & Auditoria Unity Catalog",
        subtitle="Inferência paralela fora de endpoints pagos + detecção automática de dados pessoais sensíveis.",
        body_html="".join(sections),
        right_pills_html=preset_pill + pii_pill,
    )


def render_executive_report_card(
    report: BusinessReportResult,
    title: str = "Relatório Executivo No-Code",
    doctor_markdown: str = "",
    metric_unit: str = "",
) -> str:
    """Renderiza relatório executivo com gráfico de barras HTML responsivo + diagnóstico FinOps opcional."""
    df = report.dataframe if report and report.dataframe is not None else pd.DataFrame()
    numeric_vals: List[float] = []
    if not df.empty and "metric_value" in df.columns:
        for v in df["metric_value"].tolist():
            if not _is_missing(v):
                try:
                    fv = float(v)
                    if not math.isnan(fv) and not math.isinf(fv):
                        numeric_vals.append(fv)
                except (TypeError, ValueError):
                    pass

    total_val = sum(v for v in numeric_vals if v > 0)
    max_val = max(numeric_vals) if numeric_vals else 0.0
    top_segment = str(df.iloc[0]["segment"]) if (not df.empty and "segment" in df.columns) else "—"
    top_val = numeric_vals[0] if numeric_vals else 0.0

    unit_prefix = f"{metric_unit} " if metric_unit else ""
    kpis = _kpi_grid(
        [
            _kpi_tile(
                "Segmentos Analisados",
                str(len(df)),
                "Agrupamento automático seguro",
                accent="#38bdf8",
            ),
            _kpi_tile(
                "Líder do Ranking",
                _truncate(top_segment, 28),
                f"Topo: {unit_prefix}{top_val:,.2f}",
                accent="#FF3621",
            ),
            _kpi_tile(
                "Soma Positiva no Escopo",
                f"{unit_prefix}{total_val:,.2f}",
                "Agregado direto do Lakehouse",
                accent="#10b981",
            ),
            _kpi_tile(
                "Job Failure Doctor",
                "Ativo" if doctor_markdown.strip() else "Opcional",
                "Diagnóstico Spark & FinOps" if doctor_markdown.strip() else "Marque no formulário para rodar",
                accent="#f59e0b",
            ),
        ]
    )

    summary_box = (
        '<div style="background-color:#111827;border:1px solid #334155;border-left:4px solid #38bdf8;'
        'border-radius:9px;padding:12px 14px;margin:10px 0;">'
        '<div style="font-size:11.5px;font-weight:800;color:#38bdf8;text-transform:uppercase;'
        'letter-spacing:0.06em;margin-bottom:6px;">🧠 Síntese Executiva Gerada por IA</div>'
        f"{_format_markdown_block(report.executive_summary)}"
        "</div>"
    )

    # Gráfico de barras horizontais HTML/CSS (zero JS, renderiza no Colab e GitHub)
    chart_rows: List[str] = []
    palette = ["#FF3621", "#fb923c", "#38bdf8", "#10b981", "#a855f7", "#eab308"]
    if not df.empty and "segment" in df.columns and "metric_value" in df.columns:
        for idx, (_, row) in enumerate(df.head(12).iterrows()):
            bg = "#0f172a" if idx % 2 == 0 else "#131c31"
            seg = str(row["segment"])
            raw_m = row["metric_value"]
            try:
                val = 0.0 if _is_missing(raw_m) else float(raw_m)
                if math.isnan(val) or math.isinf(val):
                    val = 0.0
            except (TypeError, ValueError):
                val = 0.0

            pct_of_max = (max(0.0, val) / max_val * 100.0) if max_val > 0 else 0.0
            share_pct = (max(0.0, val) / total_val * 100.0) if total_val > 0 else 0.0
            bar_color = palette[idx % len(palette)]

            chart_rows.append(
                "<tr>"
                f'<td style="background-color:{bg};color:#94a3b8;padding:8px 10px;font-size:11.5px;'
                f'border-bottom:1px solid #1e293b;font-family:{_MONO_STACK};width:36px;">#{idx + 1}</td>'
                f'<td style="background-color:{bg};color:#f8fafc;padding:8px 10px;font-size:12.5px;'
                f'font-weight:700;border-bottom:1px solid #1e293b;width:28%;">{_esc(seg)}</td>'
                f'<td style="background-color:{bg};color:#e2e8f0;padding:8px 10px;'
                'border-bottom:1px solid #1e293b;width:46%;">'
                '<div style="width:100%;height:10px;background-color:#1e293b;border-radius:999px;overflow:hidden;">'
                f'<div style="width:{max(2.0, pct_of_max) if val > 0 else 0.0:.1f}%;height:10px;'
                f'background-color:{bar_color};border-radius:999px;"></div></div></td>'
                f'<td style="background-color:{bg};color:#f8fafc;padding:8px 10px;font-size:12px;'
                f'font-weight:700;border-bottom:1px solid #1e293b;font-family:{_MONO_STACK};'
                f'text-align:right;white-space:nowrap;">{_esc(unit_prefix)}{val:,.2f}</td>'
                f'<td style="background-color:{bg};color:#94a3b8;padding:8px 10px;font-size:11.5px;'
                f'border-bottom:1px solid #1e293b;font-family:{_MONO_STACK};text-align:right;white-space:nowrap;">'
                f"{share_pct:.1f}%</td>"
                "</tr>"
            )

    if chart_rows:
        chart_html = (
            '<div style="font-size:13px;font-weight:800;color:#f8fafc;margin-top:10px;">'
            "📊 Ranking Visual por Segmento</div>"
            '<div style="overflow-x:auto;border:1px solid #334155;border-radius:9px;margin-top:7px;">'
            '<table style="width:100%;border-collapse:collapse;background-color:#0f172a;color:#f8fafc;">'
            "<thead><tr>"
            '<th style="background-color:#1e293b;color:#cbd5e1;padding:8px 10px;text-align:left;font-size:11.5px;border-bottom:1px solid #334155;">#</th>'
            '<th style="background-color:#1e293b;color:#cbd5e1;padding:8px 10px;text-align:left;font-size:11.5px;border-bottom:1px solid #334155;">Segmento</th>'
            '<th style="background-color:#1e293b;color:#cbd5e1;padding:8px 10px;text-align:left;font-size:11.5px;border-bottom:1px solid #334155;">Distribuição Relativa</th>'
            '<th style="background-color:#1e293b;color:#cbd5e1;padding:8px 10px;text-align:right;font-size:11.5px;border-bottom:1px solid #334155;">Valor</th>'
            '<th style="background-color:#1e293b;color:#cbd5e1;padding:8px 10px;text-align:right;font-size:11.5px;border-bottom:1px solid #334155;">Share</th>'
            "</tr></thead>"
            f"<tbody>{''.join(chart_rows)}</tbody>"
            "</table></div>"
        )
    else:
        chart_html = _render_dataframe_table(df)

    sql_html = _collapsible_sql("🔍 Ver Consulta SQL Gerada Automaticamente", [report.sql_generated])

    doctor_html = ""
    if doctor_markdown and doctor_markdown.strip():
        doctor_html = (
            '<details open style="margin-top:14px;background-color:#111827;border:1px solid #475569;'
            'border-left:4px solid #FF3621;border-radius:9px;padding:10px 14px;">'
            '<summary style="cursor:pointer;font-size:13px;font-weight:800;color:#fca5a5;outline:none;">'
            "🩺 Job Failure Doctor — Diagnóstico de Falhas Spark/SQL & Recomendações FinOps</summary>"
            f'<div style="margin-top:8px;">{_format_markdown_block(doctor_markdown)}</div>'
            "</details>"
        )

    return _card_shell(
        step_badge="Passo 4 · Analytics Executivo & FinOps",
        title=title,
        subtitle="Indicadores agregados sem código, síntese para negócios e diagnóstico proativo de jobs Databricks.",
        body_html=kpis + summary_box + chart_html + sql_html + doctor_html,
        right_pills_html=_pill("📊 No-Code BI + FinOps", bg="#064e3b", fg="#6ee7b7", border="#059669"),
    )


def build_executive_plotly_figure(
    report: BusinessReportResult,
    title: str = "Indicadores Executivos por Segmento",
) -> Any:
    """Constrói figura interativa Plotly estilizada no tema escuro OpenBrick (opcional)."""
    import plotly.express as px

    df = report.dataframe if (report and report.dataframe is not None) else pd.DataFrame(columns=["segment", "metric_value"])
    if df.empty:
        fig = px.bar(title=title)
    else:
        fig = px.bar(
            df,
            x="segment",
            y="metric_value",
            color="segment",
            text_auto=".2s",
            title=title,
            color_discrete_sequence=["#FF3621", "#38bdf8", "#10b981", "#f59e0b", "#a855f7", "#fb923c"],
        )
    fig.update_layout(
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        font={"color": "#f8fafc", "family": "Segoe UI, Roboto, sans-serif"},
        title_font={"size": 16, "color": "#f8fafc"},
        showlegend=False,
        margin={"l": 40, "r": 24, "t": 52, "b": 44},
        height=340,
        xaxis={"title": "Segmento", "gridcolor": "#334155"},
        yaxis={"title": "Métrica", "gridcolor": "#334155"},
    )
    return fig


def render_gradio_launch_card(share: bool = True, demo_mode: bool = True) -> str:
    """Renderiza guia visual amigável antes de abrir o aplicativo web multi-abas Gradio."""
    share_pill = (
        _pill("🌐 Link Público *.gradio.live Ativo", bg="#064e3b", fg="#6ee7b7", border="#059669")
        if share
        else _pill("💻 Execução Local no Notebook", bg="#1e3a5f", fg="#93c5fd", border="#2563eb")
    )
    mode_pill = (
        _pill("🧪 Inicia no Modo Sandbox", bg="#1e293b", fg="#cbd5e1", border="#475569")
        if demo_mode
        else _pill("🏢 Inicia Conectado ao Databricks", bg="#431407", fg="#fdba74", border="#ea580c")
    )

    tabs = [
        ("🔍 Aba 1 · Explorer SQL", "Consulte tabelas com proteção Read-Only e exporte CSV/Excel."),
        ("🧪 Aba 2 · Tabelas Sintéticas", "Crie ou popule tabelas de teste em linguagem natural."),
        ("⚡ Aba 3 · Batch AI Studio", "Triagem, sentimento e mascaramento LGPD em paralelo."),
        ("🛡️ Aba 4 · Governança & LGPD", "Dicionário de dados, diagrama Mermaid e tags Unity Catalog."),
        ("📊 Aba 5 · Automações & FinOps", "Gráficos No-Code, Job Doctor e alertas Teams/Slack."),
    ]
    tab_items = "".join(
        '<div style="background-color:#111827;border:1px solid #334155;border-radius:8px;padding:8px 11px;'
        'margin-bottom:6px;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;">'
        f'<span style="font-size:12.5px;font-weight:700;color:#fb923c;">{_esc(name)}</span>'
        f'<span style="font-size:12px;color:#cbd5e1;">{_esc(desc)}</span>'
        "</div>"
        for name, desc in tabs
    )

    tip = (
        '<div style="font-size:12px;color:#94a3b8;margin-top:8px;">'
        "💡 <strong style=\"color:#f8fafc;\">Dica para usuários de negócio:</strong> "
        "aguarde alguns segundos até o painel interativo carregar logo abaixo (ou clique em "
        "<code style=\"background:#020617;color:#7dd3fc;padding:1px 5px;border-radius:4px;\">Running on public URL</code> "
        "para abrir em tela cheia em uma nova guia do navegador)."
        "</div>"
    )

    return _card_shell(
        step_badge="Passo 5 · Aplicativo Visual Completo",
        title="Iniciando Central Web OpenBrick-AI (Gradio 1-Click)",
        subtitle="Todas as 5 suítes reunidas em uma interface visual sem código em Português (pt-BR).",
        body_html=f'<div style="margin-top:8px;">{tab_items}</div>{tip}',
        right_pills_html=share_pill + mode_pill,
    )


def display_card(html_content: str, fallback_text: str = "") -> None:
    """Exibe um cartão HTML no IPython/Jupyter/Colab ou imprime resumo limpo em terminais puros."""
    try:
        from IPython import get_ipython  # type: ignore
        from IPython.display import HTML, display  # type: ignore

        if get_ipython() is not None:
            display(HTML(html_content))
            return
    except Exception:
        pass

    if fallback_text:
        print(fallback_text)
    else:
        plain = re.sub(r"<[^>]+>", " ", html_content)
        plain = re.sub(r"\s+", " ", plain).strip()
        print(plain[:400])
