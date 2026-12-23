"""Gerador e Populador Automático de Tabelas de Teste & Dados Sintéticos para Databricks e Demo Lakehouse."""

from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .llm import LLMEngine
from .warehouse import BaseWarehouseClient


MAX_SYNTHETIC_ROWS = 1000

SUPPORTED_SQL_TYPES = {
    "STRING",
    "BIGINT",
    "INT",
    "DOUBLE",
    "BOOLEAN",
    "DATE",
    "TIMESTAMP",
}

_RESERVED_SQL_WORDS = {
    "select",
    "from",
    "where",
    "table",
    "group",
    "order",
    "by",
    "drop",
    "delete",
    "insert",
    "update",
    "create",
    "alter",
    "values",
    "into",
    "join",
    "on",
    "as",
    "and",
    "or",
    "not",
    "null",
    "true",
    "false",
    "primary",
    "key",
    "index",
    "view",
    "union",
    "limit",
    "having",
    "distinct",
    "case",
    "when",
    "then",
    "else",
    "end",
    "between",
    "in",
    "is",
    "like",
    "set",
    "exists",
    "cross",
    "inner",
    "left",
    "right",
    "full",
    "outer",
    "using",
    "with",
    "grant",
    "revoke",
    "references",
    "foreign",
    "unique",
    "check",
    "constraint",
    "default",
    "all",
    "desc",
    "asc",
    "to",
    "for",
}

_PT_STOPWORDS = {
    "quero",
    "gostaria",
    "preciso",
    "simular",
    "criar",
    "gerar",
    "popular",
    "montar",
    "tabela",
    "base",
    "dados",
    "dataset",
    "teste",
    "testes",
    "sinteticos",
    "sintetico",
    "para",
    "com",
    "sem",
    "sobre",
    "uma",
    "uns",
    "umas",
    "meu",
    "minha",
    "nosso",
    "nossa",
    "databricks",
    "lakehouse",
    "openbrick",
    "que",
    "dos",
    "das",
    "nos",
    "nas",
    "por",
    "mais",
}

TEST_TABLE_PRESETS: Dict[str, Dict[str, str]] = {
    "medical_csat": {
        "label": "CSAT de Atendimentos Médicos (Clínica / Hospital / Telemedicina)",
        "default_table": "csat_atendimentos_medicos",
        "description": (
            "Simular pesquisa de CSAT de atendimentos médicos com id do atendimento, data, paciente, "
            "e-mail, especialidade médica, médico responsável, canal (Presencial ou Telemedicina), "
            "tempo de espera em minutos, nota CSAT de 1 a 5, NPS de 0 a 10, resolução na primeira consulta "
            "e comentário livre do paciente."
        ),
    },
    "ecommerce_orders": {
        "label": "Pedidos & Avaliações de E-commerce (Varejo Digital)",
        "default_table": "pedidos_ecommerce_teste",
        "description": (
            "Simular pedidos de e-commerce brasileiro com id do pedido, data, nome e e-mail do cliente, "
            "categoria do produto, forma de pagamento (PIX, Cartão, Boleto), UF de entrega, valor em BRL, "
            "prazo de entrega em dias, nota de avaliação (1 a 5), status e comentário do cliente."
        ),
    },
    "financial_pix_fraud": {
        "label": "Transações PIX & Monitoramento Antifraude",
        "default_table": "transacoes_pix_teste",
        "description": (
            "Simular transações financeiras PIX com id da transação, data/hora, titular, CPF, "
            "canal bancário, cidade/UF, valor em BRL, score de risco de fraude (0 a 1), "
            "transação bloqueada (booleano) e motivo da análise antifraude."
        ),
    },
    "hr_people_analytics": {
        "label": "Pesquisa de Clima & People Analytics (RH / eNPS)",
        "default_table": "clima_colaboradores_teste",
        "description": (
            "Simular pesquisa de clima organizacional e eNPS de RH com matrícula, data, colaborador, "
            "e-mail corporativo, diretoria, modelo de trabalho (Remoto, Híbrido, Presencial), "
            "tempo de casa em meses, nota eNPS (0 a 10), risco de turnover e feedback aberto."
        ),
    },
    "custom": {
        "label": "Descrição Livre / Qualquer Cenário de Negócio",
        "default_table": "",
        "description": "",
    },
}


_BR_FIRST_NAMES = [
    "Ana Beatriz",
    "Lucas",
    "Mariana",
    "Rafael",
    "Camila",
    "Gabriel",
    "Juliana",
    "Pedro Henrique",
    "Fernanda",
    "Thiago",
    "Larissa",
    "Bruno",
    "Letícia",
    "Gustavo",
    "Patrícia",
    "Rodrigo",
    "Aline",
    "Matheus",
    "Carolina",
    "Felipe",
]

_BR_LAST_NAMES = [
    "Silva",
    "Souza",
    "Oliveira",
    "Santos",
    "Ferreira",
    "Costa",
    "Ribeiro",
    "Almeida",
    "Carvalho",
    "Gomes",
    "Martins",
    "Araújo",
    "Mendes",
    "Barbosa",
    "Rocha",
]


def _strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text or "")
    return norm.encode("ascii", "ignore").decode("ascii")


def sanitize_sql_identifier(
    raw: str,
    fallback: str = "campo",
    prefix_digit: str = "col_",
    allow_reserved: bool = False,
) -> str:
    """Converte qualquer texto em um identificador SQL seguro (snake_case ASCII)."""
    ascii_txt = _strip_accents(str(raw or "")).lower().strip()
    cleaned = re.sub(r"[^a-z0-9_]+", "_", ascii_txt)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = f"{prefix_digit}{cleaned}"
    if not allow_reserved and cleaned in _RESERVED_SQL_WORDS:
        cleaned = f"{cleaned}_val"
    return cleaned[:64]


def normalize_table_identifier(
    table_name: str,
    catalog: str = "main",
    schema: str = "default",
) -> Tuple[str, str]:
    """Normaliza nome de tabela em `(full_table_name, short_table_name)` com 3 partes seguras."""
    raw = (table_name or "").strip().replace("`", "")
    raw_parts = [p.strip() for p in raw.split(".") if p.strip()]

    safe_cat = sanitize_sql_identifier(catalog or "main", fallback="main", prefix_digit="cat_", allow_reserved=True)
    safe_sch = sanitize_sql_identifier(schema or "default", fallback="default", prefix_digit="sch_", allow_reserved=True)

    if len(raw_parts) >= 3:
        c = sanitize_sql_identifier(raw_parts[-3], fallback=safe_cat, prefix_digit="cat_", allow_reserved=True)
        s = sanitize_sql_identifier(raw_parts[-2], fallback=safe_sch, prefix_digit="sch_", allow_reserved=True)
        t = sanitize_sql_identifier(raw_parts[-1], fallback="tabela_teste", prefix_digit="tbl_")
    elif len(raw_parts) == 2:
        c = safe_cat
        s = sanitize_sql_identifier(raw_parts[0], fallback=safe_sch, prefix_digit="sch_", allow_reserved=True)
        t = sanitize_sql_identifier(raw_parts[1], fallback="tabela_teste", prefix_digit="tbl_")
    elif len(raw_parts) == 1:
        c = safe_cat
        s = safe_sch
        t = sanitize_sql_identifier(raw_parts[0], fallback="tabela_teste", prefix_digit="tbl_")
    else:
        c = safe_cat
        s = safe_sch
        t = "tabela_teste"

    return f"{c}.{s}.{t}", t


def _quote_col_ident(col_name: str) -> str:
    """Envolve nomes de colunas reservados ou especiais em backticks compatíveis com Databricks e SQLite."""
    clean = str(col_name or "").strip().strip("`")
    if clean.lower() in _RESERVED_SQL_WORDS or not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", clean):
        return f"`{clean}`"
    return clean


def _split_top_level_commas(spec: str) -> List[str]:
    """Divide argumentos de tipos complexos (ex.: MAP<STRING, ARRAY<INT>>) respeitando aninhamento `<...>`."""
    parts: List[str] = []
    depth = 0
    buf: List[str] = []
    for ch in spec:
        if ch == "<":
            depth += 1
            buf.append(ch)
        elif ch == ">":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_struct_fields(struct_sql_type: str) -> List[Tuple[str, str]]:
    """Extrai pares `(field_name, normalized_type)` de um tipo `STRUCT<...>`."""
    up = struct_sql_type.strip()
    m = re.match(r"^STRUCT\s*<([\s\S]*)>$", up, flags=re.IGNORECASE)
    if not m:
        return [("valor", "STRING")]
    inner = m.group(1).strip()
    if not inner:
        return [("valor", "STRING")]
    fields: List[Tuple[str, str]] = []
    for idx, entry in enumerate(_split_top_level_commas(inner), start=1):
        if ":" in entry:
            f_name, f_type = entry.split(":", 1)
        else:
            tokens = entry.split(None, 1)
            f_name = tokens[0] if tokens else f"campo_{idx}"
            f_type = tokens[1] if len(tokens) > 1 else "STRING"
        clean_name = f_name.strip().strip("`") or f"campo_{idx}"
        fields.append((clean_name, normalize_sql_type(f_type)))
    return fields or [("valor", "STRING")]


def normalize_sql_type(raw_type: str) -> str:
    """Mapeia tipos variados de SQL/SQLite/Spark (incluindo ARRAY/MAP/STRUCT) para tipos compatíveis com Databricks Delta SQL."""
    cleaned = re.sub(r"\bGENERATED\s+(?:ALWAYS|BY\s+DEFAULT)\s+AS\s+IDENTITY\b", "", raw_type or "STRING", flags=re.IGNORECASE)
    cleaned = re.sub(r"\bNOT\s+NULL\b", "", cleaned, flags=re.IGNORECASE).strip()
    up = (cleaned or "STRING").upper().strip()

    m_arr = re.match(r"^ARRAY\s*<([\s\S]+)>$", up)
    if m_arr:
        return f"ARRAY<{normalize_sql_type(m_arr.group(1))}>"
    if up == "ARRAY":
        return "ARRAY<STRING>"

    m_map = re.match(r"^MAP\s*<([\s\S]+)>$", up)
    if m_map:
        kv = _split_top_level_commas(m_map.group(1))
        k_t = normalize_sql_type(kv[0]) if kv else "STRING"
        v_t = normalize_sql_type(kv[1]) if len(kv) > 1 else "STRING"
        return f"MAP<{k_t}, {v_t}>"
    if up == "MAP":
        return "MAP<STRING, STRING>"

    m_struct = re.match(r"^STRUCT\s*<([\s\S]+)>$", up)
    if m_struct:
        parsed_fields = _parse_struct_fields(up)
        rendered = ", ".join(f"{fn}: {ft}" for fn, ft in parsed_fields)
        return f"STRUCT<{rendered}>"
    if up == "STRUCT":
        return "STRUCT<valor: STRING>"

    base = re.sub(r"\(.*\)", "", up).strip()
    if base in {"BIGINT", "LONG", "INTEGER", "SMALLINT", "TINYINT"}:
        return "BIGINT"
    if base == "INT":
        return "INT"
    if base in {"DOUBLE", "FLOAT", "REAL", "DECIMAL", "NUMERIC", "NUMBER"}:
        return "DOUBLE"
    if base in {"BOOLEAN", "BOOL"}:
        return "BOOLEAN"
    if base == "DATE":
        return "DATE"
    if base in {"TIMESTAMP", "DATETIME", "TIMESTAMP_NTZ"}:
        return "TIMESTAMP"
    return "STRING"


def _detect_domain(description: str, preset_key: str = "custom") -> str:
    low = _strip_accents(description or "").lower().strip()
    if low:
        sql_tech_ctx = any(
            k in low
            for k in ["sql", "query", "warehouse", "lakehouse", "spark", "cluster", "banco de dados", "etl"]
        )
        fleet_logistics_ctx = any(
            k in low
            for k in ["frota", "motorista", "placa", "veiculo", "caminhao", "frete", "manutencao", "sinistro", "vistoria"]
        )

        med_strong = sum(
            2
            for k in [
                "medic",
                "clinica",
                "hospital",
                "paciente",
                "especialidade",
                "telemedicina",
                "prontuario",
                "ambulator",
                "doutor",
                "enferm",
            ]
            if k in low
        )
        if not sql_tech_ctx and "consulta" in low and ("csat" in low or "atendimento" in low or med_strong > 0):
            med_strong += 1
        if "saude" in low and not any(k in low for k in ["colaborador", "funcionario", "rh", "recursos humanos"]):
            med_strong += 1

        ecom_score = 0
        if not fleet_logistics_ctx:
            ecom_score += sum(2 for k in ["ecommerce", "e-commerce", "carrinho", "varejo", "loja"] if k in low)
            ecom_score += sum(1 for k in ["pedido", "entrega", "produto"] if k in low and med_strong == 0)

        pix_score = sum(
            2 for k in ["pix", "fraude", "antifraude", "cartao", "fatura", "cobranca", "correntista"] if k in low
        )
        if "transac" in low:
            pix_score += 2
        if "banco" in low and "banco de dados" not in low:
            pix_score += 1

        hr_score = sum(
            2
            for k in [
                "colaborador",
                "enps",
                "turnover",
                "recursos humanos",
                "funcionario",
                "clima organizacional",
                "pesquisa de clima",
            ]
            if k in low
        )
        if "clima" in low or "diretoria" in low:
            hr_score += 1

        scores = {
            "medical_csat": med_strong,
            "ecommerce_orders": ecom_score,
            "financial_pix_fraud": pix_score,
            "hr_people_analytics": hr_score,
        }
        best_domain, best_score = max(scores.items(), key=lambda kv: kv[1])
        if best_score > 0 and not fleet_logistics_ctx:
            return best_domain

        if ("csat" in low or "nps" in low or "satisfacao" in low) and not fleet_logistics_ctx:
            return "service_csat"

        return "custom"

    if preset_key in {"medical_csat", "ecommerce_orders", "financial_pix_fraud", "hr_people_analytics"}:
        return preset_key

    return "custom"


def infer_table_name_from_prompt(description: str, preset_key: str = "custom") -> str:
    """Infere um nome de tabela semântico em snake_case a partir da descrição do usuário."""
    domain = _detect_domain(description, preset_key=preset_key)
    if domain in TEST_TABLE_PRESETS and TEST_TABLE_PRESETS[domain]["default_table"]:
        return TEST_TABLE_PRESETS[domain]["default_table"]
    if domain == "service_csat":
        return "pesquisa_csat_atendimentos"

    ascii_low = _strip_accents(description).lower()
    tokens = [
        tok
        for tok in re.findall(r"[a-z][a-z0-9]{2,}", ascii_low)
        if tok not in _PT_STOPWORDS
    ]
    if not tokens:
        return "tabela_dados_teste"
    chosen = "_".join(tokens[:4])
    if not chosen.endswith("_teste"):
        chosen = f"{chosen}_teste"
    return sanitize_sql_identifier(chosen, fallback="tabela_dados_teste", prefix_digit="tbl_")


@dataclass
class TestTableResult:
    """Resultado completo da geração e população de uma tabela de teste."""

    __test__ = False

    full_table_name: str
    short_table_name: str
    mode: str
    table_comment: str
    schema_columns: List[Dict[str, str]]
    dataframe: pd.DataFrame
    rows_generated: int
    sql_statements: List[str]
    executed: bool
    dry_run: bool
    execution_status: str
    estimated_tokens: int
    estimated_dbu_usd_saved: float


class TestTableGenerator:
    """Cria e popula automaticamente tabelas de teste sintéticas no Databricks ou Demo Lakehouse."""

    __test__ = False

    def __init__(self, client: BaseWarehouseClient, llm: LLMEngine) -> None:
        self.client = client
        self.llm = llm

    def create_test_table(
        self,
        description: str = "",
        table_name: str = "",
        preset_key: str = "custom",
        row_count: int = 15,
        existing_table: str = "",
        overwrite: bool = False,
        include_comments: bool = True,
        dry_run: bool = False,
        batch_size: int = 100,
        seed: Optional[int] = 42,
    ) -> TestTableResult:
        try:
            n_rows = int(row_count)
        except (TypeError, ValueError) as exc:
            raise ValueError("A quantidade de linhas sintéticas deve ser um número inteiro válido.") from exc

        if n_rows < 1:
            raise ValueError("A quantidade de linhas sintéticas deve ser pelo menos 1.")
        if n_rows > MAX_SYNTHETIC_ROWS:
            raise ValueError(f"A quantidade máxima por execução é de {MAX_SYNTHETIC_ROWS} linhas.")

        preset_info = TEST_TABLE_PRESETS.get(preset_key, TEST_TABLE_PRESETS["custom"])
        clean_existing = (existing_table or "").strip()
        user_desc = (description or "").strip()
        if user_desc:
            resolved_desc = user_desc
        elif clean_existing:
            resolved_desc = f"Simular registros realistas para popular a tabela {clean_existing}."
        else:
            resolved_desc = preset_info.get("description", "").strip()
        if not resolved_desc:
            raise ValueError("A descrição do cenário de teste não pode estar vazia.")

        existing_cols: List[Dict[str, str]] = []
        start_index = 1
        id_prefix: Optional[str] = None
        id_width = 4

        if clean_existing:
            existing_cols = self._fetch_validated_existing_schema(clean_existing)
            if table_name and table_name.strip():
                req_full, req_short = normalize_table_identifier(
                    table_name.strip(),
                    catalog=self.client.catalog,
                    schema=self.client.schema,
                )
                ex_full, ex_short = self._preserve_existing_table_identifier(clean_existing)
                if req_short.lower() != ex_short.lower() or req_full.lower() != ex_full.lower():
                    mode = "clone_schema"
                    full_tbl, short_tbl = req_full, req_short
                else:
                    mode = "populate_existing"
                    full_tbl, short_tbl = ex_full, ex_short
            else:
                mode = "populate_existing"
                full_tbl, short_tbl = self._preserve_existing_table_identifier(clean_existing)

            if mode == "populate_existing":
                first_insertable = next(
                    (c for c in existing_cols if not c.get("identity_always")),
                    existing_cols[0],
                )
                start_index, id_prefix, id_width = self._detect_existing_id_offset(
                    clean_existing,
                    first_insertable["name"],
                    first_insertable["type"],
                )
        else:
            mode = "create_new"
            raw_tbl = (table_name or "").strip() or infer_table_name_from_prompt(resolved_desc, preset_key=preset_key)
            full_tbl, short_tbl = normalize_table_identifier(
                raw_tbl,
                catalog=self.client.catalog,
                schema=self.client.schema,
            )

        rng = random.Random(seed)
        provider = (self.llm.config.provider or "smart-offline").lower().strip()

        schema_cols: List[Dict[str, str]] = []
        rows: List[Dict[str, Any]] = []
        table_comment = ""

        if provider != "smart-offline":
            llm_tbl_name, llm_comment, llm_cols, llm_rows = self._try_live_llm_generation(
                description=resolved_desc,
                row_count=min(n_rows, 20),
                existing_cols=existing_cols,
                start_index=start_index,
                mode=mode,
                preset_key=preset_key,
                id_prefix=id_prefix,
                id_width=id_width,
                rng=rng,
            )
            if mode == "create_new" and not (table_name or "").strip() and llm_tbl_name:
                full_tbl, short_tbl = normalize_table_identifier(
                    llm_tbl_name,
                    catalog=self.client.catalog,
                    schema=self.client.schema,
                )
            if llm_cols and llm_rows:
                schema_cols = llm_cols
                table_comment = llm_comment
                rows = llm_rows[:n_rows]
                if len(rows) < n_rows:
                    extra_rows = self._synthesize_rows_for_schema(
                        schema_cols=schema_cols,
                        description=resolved_desc,
                        preset_key=preset_key,
                        row_count=n_rows - len(rows),
                        start_index=start_index + len(rows),
                        id_prefix=id_prefix,
                        id_width=id_width,
                        rng=rng,
                    )
                    rows.extend(extra_rows)

        if not schema_cols or not rows:
            if provider == "smart-offline":
                self.llm.generate_json(f"synthetic_table_plan: {resolved_desc[:240]}")
            off_comment, off_cols, off_rows = self._generate_offline_dataset(
                description=resolved_desc,
                preset_key=preset_key,
                row_count=n_rows,
                existing_cols=existing_cols,
                start_index=start_index,
                id_prefix=id_prefix,
                id_width=id_width,
                rng=rng,
            )
            schema_cols = off_cols
            table_comment = off_comment
            rows = off_rows

        if not table_comment:
            table_comment = f"Tabela sintética de teste ({short_tbl}) gerada pelo OpenBrick-AI."

        df = self._rows_to_typed_dataframe(rows, schema_cols)
        create_ddl = mode in {"create_new", "clone_schema"}
        sql_statements = self.generate_table_sql(
            df=df,
            full_table_name=full_tbl,
            schema_columns=schema_cols,
            table_comment=table_comment,
            create_ddl=create_ddl,
            overwrite=bool(overwrite) and create_ddl,
            include_comments=bool(include_comments) and create_ddl,
            batch_size=max(1, int(batch_size)),
        )

        exec_res = self.client.execute_statements(sql_statements, dry_run=bool(dry_run))
        return TestTableResult(
            full_table_name=full_tbl,
            short_table_name=short_tbl,
            mode=mode,
            table_comment=table_comment,
            schema_columns=schema_cols,
            dataframe=df,
            rows_generated=len(df),
            sql_statements=sql_statements,
            executed=not bool(exec_res.get("dry_run", dry_run)),
            dry_run=bool(exec_res.get("dry_run", dry_run)),
            execution_status=str(exec_res.get("status", "")),
            estimated_tokens=self.llm.total_tokens_est,
            estimated_dbu_usd_saved=self.llm.estimated_dbu_usd_saved,
        )

    def _fetch_validated_existing_schema(self, existing_table: str) -> List[Dict[str, str]]:
        safe_ref = self._validate_existing_table_ref(existing_table)
        cols = self.client.get_table_schema(safe_ref)
        if not cols:
            raise ValueError(
                f"A tabela existente '{existing_table}' não foi encontrada ou não possui colunas visíveis no Lakehouse."
            )
        normalized: List[Dict[str, Any]] = []
        for col in cols:
            raw_name = str(col.get("name", "")).strip()
            if not raw_name or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", raw_name):
                continue
            raw_type_str = str(col.get("type", "STRING"))
            raw_comment_str = str(col.get("comment", "") or "")
            is_identity_always = bool(
                col.get("identity_always")
                or re.search(
                    r"\bGENERATED\s+ALWAYS\s+AS\s+IDENTITY\b",
                    f"{raw_type_str} {raw_comment_str}",
                    flags=re.IGNORECASE,
                )
            )
            entry: Dict[str, Any] = {
                "name": raw_name,
                "type": normalize_sql_type(raw_type_str),
                "comment": raw_comment_str,
            }
            if is_identity_always:
                entry["identity_always"] = True
            normalized.append(entry)
        if not normalized or not any(not c.get("identity_always") for c in normalized):
            raise ValueError(f"A tabela '{existing_table}' não possui colunas SQL válidas para população.")
        return normalized

    @staticmethod
    def _validate_existing_table_ref(table_ref: str) -> str:
        cleaned = (table_ref or "").strip().replace("`", "")
        parts = [p.strip() for p in cleaned.split(".") if p.strip()]
        if not parts or len(parts) > 3 or not all(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", p) for p in parts):
            raise ValueError(f"Identificador de tabela inválido: '{table_ref}'.")
        return ".".join(parts)

    def _preserve_existing_table_identifier(self, existing_table: str) -> Tuple[str, str]:
        validated = self._validate_existing_table_ref(existing_table)
        parts = validated.split(".")
        short = parts[-1]
        if len(parts) == 3:
            return validated, short
        if len(parts) == 2:
            cat = sanitize_sql_identifier(self.client.catalog, fallback="main", prefix_digit="cat_")
            return f"{cat}.{parts[0]}.{short}", short
        cat = sanitize_sql_identifier(self.client.catalog, fallback="main", prefix_digit="cat_")
        sch = sanitize_sql_identifier(self.client.schema, fallback="default", prefix_digit="sch_")
        return f"{cat}.{sch}.{short}", short

    def _detect_existing_id_offset(
        self,
        table_ref: str,
        first_col: str,
        first_col_type: str,
    ) -> Tuple[int, Optional[str], int]:
        q_col = _quote_col_ident(first_col)

        if first_col_type in {"BIGINT", "INT"}:
            try:
                agg_df = self.client.query_df(
                    f"SELECT MAX({q_col}) AS max_id, COUNT(*) AS total_cnt FROM {table_ref}"
                )
                if not agg_df.empty:
                    max_val = agg_df.iloc[0].get("max_id")
                    cnt_val = agg_df.iloc[0].get("total_cnt")
                    if max_val is not None and not pd.isna(max_val):
                        return int(float(max_val)) + 1, None, 0
                    if cnt_val is not None and not pd.isna(cnt_val) and int(cnt_val) > 0:
                        return int(cnt_val) + 1, None, 0
            except Exception:
                pass
            return 1, None, 0

        total_cnt = 0
        try:
            cnt_df = self.client.query_df(f"SELECT COUNT(*) AS total_cnt FROM {table_ref}")
            if not cnt_df.empty and cnt_df.iloc[0].get("total_cnt") is not None:
                total_cnt = int(cnt_df.iloc[0]["total_cnt"])
        except Exception:
            total_cnt = 0

        try:
            sample = self.client.query_df(
                f"SELECT {q_col} AS id_val FROM {table_ref} "
                f"WHERE {q_col} IS NOT NULL "
                f"ORDER BY LENGTH({q_col}) DESC, {q_col} DESC",
                limit=200,
            )
        except Exception:
            return (total_cnt + 1 if total_cnt > 0 else 1), None, 4

        if sample.empty or "id_val" not in sample.columns:
            return (total_cnt + 1 if total_cnt > 0 else 1), None, 4

        series = sample["id_val"].dropna()
        if series.empty:
            return (total_cnt + 1 if total_cnt > 0 else 1), None, 4

        max_num = 0
        detected_prefix: Optional[str] = None
        detected_width = 4
        for val in series.astype(str).tolist():
            m = re.match(r"^(.*?)(\d+)$", val.strip())
            if m:
                num = int(m.group(2))
                if num > max_num or (num == max_num and detected_prefix is None):
                    max_num = num
                    detected_prefix = m.group(1)
                    detected_width = len(m.group(2))
        if detected_prefix is not None and max_num > 0:
            return max_num + 1, detected_prefix, detected_width
        return max(total_cnt, len(sample)) + 1, None, 4

    def _try_live_llm_generation(
        self,
        description: str,
        row_count: int,
        existing_cols: List[Dict[str, Any]],
        start_index: int,
        mode: str = "create_new",
        preset_key: str = "custom",
        id_prefix: Optional[str] = None,
        id_width: int = 4,
        rng: Optional[random.Random] = None,
    ) -> Tuple[str, str, List[Dict[str, Any]], List[Dict[str, Any]]]:
        local_rng = rng or random.Random(42)
        domain = _detect_domain(description, preset_key=preset_key)
        base_date = date(2026, 12, 1)

        schema_instruction = ""
        if existing_cols:
            cols_spec = [{"name": c["name"], "type": c["type"]} for c in existing_cols if not c.get("identity_always")]
            id_hint = (
                f" Format sequential IDs as '{id_prefix}{start_index:0{max(1, id_width)}d}'."
                if id_prefix is not None
                else f" Start sequential IDs at {start_index}."
            )
            schema_instruction = (
                f"\nIMPORTANT: The target table already exists. You MUST use these exact columns and types: "
                f"{cols_spec}.{id_hint}"
            )

        prompt = (
            "Design a realistic Databricks test dataset in Brazilian Portuguese (pt-BR) matching the user's request.\n"
            f"User scenario: {description}\n"
            f"Generate exactly {row_count} diverse, realistic synthetic rows.{schema_instruction}\n"
            "Return strictly valid JSON with keys:\n"
            "- 'table_name': snake_case table name\n"
            "- 'table_comment': concise Portuguese table description\n"
            "- 'columns': list of {'name': str, 'type': 'STRING'|'BIGINT'|'DOUBLE'|'BOOLEAN'|'DATE'|'TIMESTAMP', 'comment': str}\n"
            "- 'rows': list of row dicts keyed by column 'name'"
        )

        prev_max_tokens = self.llm.config.max_tokens
        try:
            self.llm.config.max_tokens = max(prev_max_tokens, 2048)
            payload = self.llm.generate_json(
                prompt,
                system_prompt="You are a senior Databricks Lakehouse synthetic test data architect. Output strictly valid JSON.",
            )
        except Exception:
            return "", "", [], []
        finally:
            self.llm.config.max_tokens = prev_max_tokens

        if not isinstance(payload, dict):
            return "", "", [], []

        raw_cols = payload.get("columns")
        raw_rows = payload.get("rows")
        if not isinstance(raw_rows, list) or not raw_rows:
            return "", "", [], []

        raw_name_by_final: Dict[str, str] = {}
        if existing_cols:
            final_cols = existing_cols
            raw_name_by_final = {c["name"]: c["name"] for c in existing_cols}
        else:
            if not isinstance(raw_cols, list) or not raw_cols:
                return "", "", [], []
            final_cols, raw_name_by_final = self._sanitize_and_dedup_columns_with_mapping(raw_cols)
            if not final_cols:
                return "", "", [], []

        insertable_cols = [c for c in final_cols if not c.get("identity_always")]
        first_insertable_name = insertable_cols[0]["name"] if insertable_cols else ""

        # Map exact raw LLM keys first, falling back to sanitized keys, rejecting 0%-matched rows
        coerced_rows: List[Dict[str, Any]] = []
        for item in raw_rows:
            if not isinstance(item, dict) or not item:
                continue
            norm_lookup: Dict[str, Any] = {}
            for k, v in item.items():
                sk = sanitize_sql_identifier(k, fallback="col")
                if sk not in norm_lookup:
                    norm_lookup[sk] = v

            matched_cols = 0
            raw_matched: Dict[str, Tuple[bool, Any]] = {}
            for col in final_cols:
                c_name = col["name"]
                orig_key = raw_name_by_final.get(c_name, c_name)
                sk_target = sanitize_sql_identifier(c_name, fallback="col")
                if orig_key in item:
                    raw_matched[c_name] = (True, item[orig_key])
                    matched_cols += 1
                elif c_name in item:
                    raw_matched[c_name] = (True, item[c_name])
                    matched_cols += 1
                elif sk_target in norm_lookup:
                    raw_matched[c_name] = (True, norm_lookup[sk_target])
                    matched_cols += 1
                else:
                    raw_matched[c_name] = (False, None)

            if matched_cols == 0:
                continue

            row_offset = len(coerced_rows)
            row_idx = start_index + row_offset
            is_bad = (row_offset % 4) == 3
            row_out: Dict[str, Any] = {}
            for col in final_cols:
                c_name = col["name"]
                c_type = col["type"]
                low_c = _strip_accents(c_name).lower()
                is_first_insertable = (c_name == first_insertable_name)
                found_key, raw_val = raw_matched[c_name]

                # In populate_existing mode, guarantee non-colliding sequential IDs on primary/first ID column
                if (
                    mode == "populate_existing"
                    and is_first_insertable
                    and (
                        low_c == "id"
                        or low_c.endswith("_id")
                        or low_c.startswith("id_")
                        or id_prefix is not None
                        or c_type in {"BIGINT", "INT"}
                    )
                ):
                    row_out[c_name] = self._generate_column_value(
                        col_name=c_name,
                        col_type=c_type,
                        is_first_col=True,
                        idx=row_idx,
                        offset=row_offset,
                        is_bad=is_bad,
                        domain=domain,
                        description=description,
                        id_prefix=id_prefix,
                        id_width=id_width,
                        base_date=base_date,
                        rng=local_rng,
                    )
                elif found_key:
                    row_out[c_name] = self._coerce_value(raw_val, c_type)
                else:
                    row_out[c_name] = self._generate_column_value(
                        col_name=c_name,
                        col_type=c_type,
                        is_first_col=is_first_insertable,
                        idx=row_idx,
                        offset=row_offset,
                        is_bad=is_bad,
                        domain=domain,
                        description=description,
                        id_prefix=id_prefix,
                        id_width=id_width,
                        base_date=base_date,
                        rng=local_rng,
                    )
            coerced_rows.append(row_out)

        if not coerced_rows:
            return "", "", [], []

        tbl_name = str(payload.get("table_name") or "").strip()
        tbl_comment = str(payload.get("table_comment") or "").strip()
        return tbl_name, tbl_comment, final_cols, coerced_rows

    @classmethod
    def _sanitize_and_dedup_columns(cls, raw_cols: List[Any]) -> List[Dict[str, str]]:
        cols, _ = cls._sanitize_and_dedup_columns_with_mapping(raw_cols)
        return cols

    @staticmethod
    def _sanitize_and_dedup_columns_with_mapping(
        raw_cols: List[Any],
    ) -> Tuple[List[Dict[str, str]], Dict[str, str]]:
        seen: set[str] = set()
        out: List[Dict[str, str]] = []
        raw_map: Dict[str, str] = {}
        for idx, item in enumerate(raw_cols, start=1):
            if not isinstance(item, dict):
                continue
            orig = str(item.get("name", f"coluna_{idx}"))
            base = sanitize_sql_identifier(orig, fallback=f"coluna_{idx}")
            name = base
            suffix = 2
            while name in seen:
                name = f"{base}_{suffix}"
                suffix += 1
            seen.add(name)
            raw_map[name] = orig
            out.append(
                {
                    "name": name,
                    "type": normalize_sql_type(str(item.get("type", "STRING"))),
                    "comment": str(item.get("comment") or f"Coluna {name} gerada automaticamente."),
                }
            )
        return out, raw_map

    def _generate_offline_dataset(
        self,
        description: str,
        preset_key: str,
        row_count: int,
        existing_cols: List[Dict[str, str]],
        start_index: int,
        id_prefix: Optional[str],
        id_width: int,
        rng: random.Random,
    ) -> Tuple[str, List[Dict[str, str]], List[Dict[str, Any]]]:
        domain = _detect_domain(description, preset_key=preset_key)

        if existing_cols:
            schema_cols = existing_cols
            table_comment = f"Tabela existente populada com dados sintéticos ({domain}) pelo OpenBrick-AI."
            rows = self._synthesize_rows_for_schema(
                schema_cols=schema_cols,
                description=description,
                preset_key=preset_key,
                row_count=row_count,
                start_index=start_index,
                id_prefix=id_prefix,
                id_width=id_width,
                rng=rng,
            )
            return table_comment, schema_cols, rows

        # Honor explicit user column specifications (e.g., "com colunas col1, col2, col3") even inside known domains
        explicit_header = bool(
            re.search(
                r"(?:com\s+(?:as\s+|os\s+)?(?:colunas?|campos?)\b|(?:colunas?|campos?)\s*:)",
                description,
                re.IGNORECASE,
            )
        )
        if explicit_header:
            custom_cols = self._extract_explicit_columns(description)
            if len(custom_cols) >= 2:
                table_comment = f"Tabela sintética de teste gerada a partir do cenário: {description[:140]}"
                rows = self._synthesize_rows_for_schema(
                    schema_cols=custom_cols,
                    description=description,
                    preset_key=preset_key,
                    row_count=row_count,
                    start_index=start_index,
                    id_prefix=id_prefix,
                    id_width=id_width,
                    rng=rng,
                )
                return table_comment, custom_cols, rows

        if domain == "medical_csat":
            return self._build_medical_csat_dataset(row_count=row_count, start_index=start_index, rng=rng)
        if domain == "ecommerce_orders":
            return self._build_ecommerce_dataset(row_count=row_count, start_index=start_index, rng=rng)
        if domain == "financial_pix_fraud":
            return self._build_pix_fraud_dataset(row_count=row_count, start_index=start_index, rng=rng)
        if domain == "hr_people_analytics":
            return self._build_hr_climate_dataset(row_count=row_count, start_index=start_index, rng=rng)

        schema_cols, table_comment = self._infer_custom_schema(description, domain=domain)
        rows = self._synthesize_rows_for_schema(
            schema_cols=schema_cols,
            description=description,
            preset_key=preset_key,
            row_count=row_count,
            start_index=start_index,
            id_prefix=id_prefix,
            id_width=id_width,
            rng=rng,
        )
        return table_comment, schema_cols, rows

    def _build_medical_csat_dataset(
        self,
        row_count: int,
        start_index: int,
        rng: random.Random,
    ) -> Tuple[str, List[Dict[str, str]], List[Dict[str, Any]]]:
        table_comment = (
            "Pesquisa sintética de CSAT e NPS de atendimentos médicos ambulatoriais e telemedicina "
            "gerada pelo OpenBrick-AI."
        )
        schema_cols = [
            {"name": "atendimento_id", "type": "STRING", "comment": "Identificador único do atendimento médico."},
            {"name": "data_atendimento", "type": "DATE", "comment": "Data de realização da consulta médica."},
            {"name": "paciente_nome", "type": "STRING", "comment": "Nome completo do paciente atendido."},
            {"name": "paciente_email", "type": "STRING", "comment": "E-mail do paciente para envio da pesquisa CSAT."},
            {"name": "especialidade", "type": "STRING", "comment": "Especialidade médica do atendimento."},
            {"name": "medico_responsavel", "type": "STRING", "comment": "Médico responsável pela consulta."},
            {"name": "canal_atendimento", "type": "STRING", "comment": "Modalidade do atendimento (Presencial, Telemedicina, Pronto Atendimento)."},
            {"name": "tempo_espera_min", "type": "BIGINT", "comment": "Tempo de espera na recepção ou sala virtual em minutos."},
            {"name": "nota_csat", "type": "BIGINT", "comment": "Nota CSAT de satisfação do atendimento (1 = Muito Insatisfeito a 5 = Muito Satisfeito)."},
            {"name": "nps_score", "type": "BIGINT", "comment": "Nota NPS de recomendação da clínica/hospital (0 a 10)."},
            {"name": "resolvido_primeira_consulta", "type": "BOOLEAN", "comment": "Indica se a queixa clínica foi resolvida na primeira consulta."},
            {"name": "comentario_paciente", "type": "STRING", "comment": "Feedback aberto do paciente após o atendimento médico."},
        ]

        specialties_doctors = [
            ("Cardiologia", "Dra. Helena Martins"),
            ("Pediatria", "Dr. Carlos Eduardo Lima"),
            ("Ortopedia", "Dr. Marcelo D'Ávila"),
            ("Dermatologia", "Dra. Beatriz Nogueira"),
            ("Clínica Geral", "Dr. Renato Azevedo"),
            ("Ginecologia", "Dra. Patrícia Campos"),
            ("Neurologia", "Dr. André Vasconcelos"),
        ]
        channels = ["Presencial", "Telemedicina", "Pronto Atendimento"]

        positive_comments_inperson = [
            "Médico muito atencioso, explicou o diagnóstico com calma e pontualidade exemplar.",
            "Equipe de enfermagem e médico super cuidadosos, saí com todos os exames encaminhados.",
            "Consulta esclarecedora, quase não houve espera na recepção e o tratamento já fez efeito.",
            "Atendimento humanizado e acolhedor, recomendo fortemente a clínica.",
        ]
        positive_comments_tele = [
            "Excelente atendimento na telemedicina, receita digital chegou no aplicativo em 2 minutos.",
            "Médico muito atencioso na teleconsulta, áudio e vídeo ótimos e pontualidade exemplar.",
            "Consulta online esclarecedora, pedido de exames enviado por e-mail imediatamente.",
        ]
        neutral_comments = [
            "O médico foi bom e tirou minhas dúvidas, mas a triagem demorou cerca de 25 minutos para liberar o atendimento.",
            "Consulta correta e objetiva, porém houve pequena espera na confirmação do convênio.",
            "Bom atendimento clínico, mas o agendamento e a confirmação inicial poderiam ser mais ágeis.",
        ]
        negative_comments = [
            "Atraso de mais de 50 minutos na fila de espera e consulta muito apressada, saí insatisfeito.",
            "Demorou demais para iniciar o atendimento, falta de comunicação sobre o atraso da agenda.",
            "Péssimo tempo de espera, sistema travou no cadastro do convênio e o atendimento durou 5 minutos.",
            "Infelizmente houve muito atraso e precisei remarcar exames por erro na guia médica.",
        ]

        base_date = date(2026, 12, 1)
        score_cycle = [5, 5, 4, 5, 3, 2, 5, 4, 1, 4]
        rows: List[Dict[str, Any]] = []

        for offset in range(row_count):
            idx = start_index + offset
            first = _BR_FIRST_NAMES[(idx + rng.randint(0, 5)) % len(_BR_FIRST_NAMES)]
            last = _BR_LAST_NAMES[(idx * 3 + rng.randint(0, 5)) % len(_BR_LAST_NAMES)]
            full_name = f"{first} {last}"
            email_slug = f"{_strip_accents(first).lower().replace(' ', '.')}.{_strip_accents(last).lower()}"
            email = f"{email_slug}{idx}@pacientes-exemplo.com.br"

            spec, doctor = specialties_doctors[(offset + rng.randint(0, 2)) % len(specialties_doctors)]
            channel = channels[(offset + rng.randint(0, 1)) % len(channels)]
            csat = score_cycle[offset % len(score_cycle)]

            if csat >= 4:
                pos_pool = positive_comments_tele if channel == "Telemedicina" else positive_comments_inperson
                wait_min = rng.randint(4, 18) if channel == "Telemedicina" else rng.randint(8, 22)
                nps = rng.randint(9, 10) if csat == 5 else rng.randint(7, 9)
                resolved = True
                comment = pos_pool[(offset + rng.randint(0, 2)) % len(pos_pool)]
            elif csat == 3:
                wait_min = rng.randint(22, 38)
                nps = rng.randint(5, 7)
                resolved = rng.choice([True, False])
                comment = neutral_comments[offset % len(neutral_comments)]
            else:
                wait_min = rng.randint(45, 85)
                nps = rng.randint(0, 4)
                resolved = False
                comment = negative_comments[offset % len(negative_comments)]

            dt_val = (base_date + timedelta(days=offset % 22)).isoformat()
            rows.append(
                {
                    "atendimento_id": f"ATD-2026-{idx:04d}",
                    "data_atendimento": dt_val,
                    "paciente_nome": full_name,
                    "paciente_email": email,
                    "especialidade": spec,
                    "medico_responsavel": doctor,
                    "canal_atendimento": channel,
                    "tempo_espera_min": wait_min,
                    "nota_csat": csat,
                    "nps_score": nps,
                    "resolvido_primeira_consulta": resolved,
                    "comentario_paciente": comment,
                }
            )
        return table_comment, schema_cols, rows

    def _build_ecommerce_dataset(
        self,
        row_count: int,
        start_index: int,
        rng: random.Random,
    ) -> Tuple[str, List[Dict[str, str]], List[Dict[str, Any]]]:
        table_comment = "Pedidos e avaliações sintéticas de e-commerce brasileiro gerados pelo OpenBrick-AI."
        schema_cols = [
            {"name": "pedido_id", "type": "STRING", "comment": "Código único do pedido no e-commerce."},
            {"name": "data_pedido", "type": "DATE", "comment": "Data da compra."},
            {"name": "cliente_nome", "type": "STRING", "comment": "Nome do comprador."},
            {"name": "cliente_email", "type": "STRING", "comment": "E-mail cadastrado do cliente."},
            {"name": "categoria_produto", "type": "STRING", "comment": "Categoria principal do item adquirido."},
            {"name": "forma_pagamento", "type": "STRING", "comment": "Meio de pagamento (PIX, Cartão de Crédito, Boleto)."},
            {"name": "uf_entrega", "type": "STRING", "comment": "Estado (UF) de destino da entrega."},
            {"name": "valor_pedido_brl", "type": "DOUBLE", "comment": "Valor total pago pelo pedido em Reais (BRL)."},
            {"name": "prazo_entrega_dias", "type": "BIGINT", "comment": "Tempo total de entrega em dias corridos."},
            {"name": "nota_avaliacao", "type": "BIGINT", "comment": "Avaliação pós-entrega do cliente (1 a 5)."},
            {"name": "status_pedido", "type": "STRING", "comment": "Status logístico atual do pedido."},
            {"name": "comentario_cliente", "type": "STRING", "comment": "Avaliação textual sobre produto e entrega."},
        ]
        categories = ["Eletrônicos", "Informática", "Casa & Decoração", "Esporte & Lazer", "Moda", " Beleza & Saúde"]
        payments = ["PIX", "Cartão de Crédito", "PIX", "Boleto"]
        ufs = ["SP", "RJ", "MG", "PR", "RS", "PE", "BA", "DF", "SC"]
        base_date = date(2026, 12, 1)
        rows: List[Dict[str, Any]] = []

        for offset in range(row_count):
            idx = start_index + offset
            first = _BR_FIRST_NAMES[idx % len(_BR_FIRST_NAMES)]
            last = _BR_LAST_NAMES[(idx * 2) % len(_BR_LAST_NAMES)]
            delayed = (offset % 5) == 4
            rating = rng.randint(1, 2) if delayed else rng.randint(4, 5)
            days = rng.randint(12, 24) if delayed else rng.randint(1, 6)
            status = "Atrasado na Transportadora" if delayed else "Entregue"
            comment = (
                "Entrega atrasou muito além do prazo prometido e embalagem veio amassada."
                if delayed
                else "Produto original, chegou super rápido e muito bem embalado!"
            )
            rows.append(
                {
                    "pedido_id": f"PED-{10000 + idx}",
                    "data_pedido": (base_date + timedelta(days=offset % 22)).isoformat(),
                    "cliente_nome": f"{first} {last}",
                    "cliente_email": f"{_strip_accents(first).lower().replace(' ', '.')}.{idx}@cliente-loja.com.br",
                    "categoria_produto": categories[offset % len(categories)].strip(),
                    "forma_pagamento": payments[offset % len(payments)],
                    "uf_entrega": ufs[offset % len(ufs)],
                    "valor_pedido_brl": round(rng.uniform(79.90, 3499.90), 2),
                    "prazo_entrega_dias": days,
                    "nota_avaliacao": rating,
                    "status_pedido": status,
                    "comentario_cliente": comment,
                }
            )
        return table_comment, schema_cols, rows

    def _build_pix_fraud_dataset(
        self,
        row_count: int,
        start_index: int,
        rng: random.Random,
    ) -> Tuple[str, List[Dict[str, str]], List[Dict[str, Any]]]:
        table_comment = "Transações sintéticas PIX para testes de motor antifraude e governança LGPD."
        schema_cols = [
            {"name": "transacao_id", "type": "STRING", "comment": "Identificador E2E sintético da transação PIX."},
            {"name": "data_transacao", "type": "DATE", "comment": "Data da liquidação ou bloqueio preventivo."},
            {"name": "titular_nome", "type": "STRING", "comment": "Nome do titular da conta de origem."},
            {"name": "cpf_titular", "type": "STRING", "comment": "CPF sintético para testes de mascaramento LGPD."},
            {"name": "canal_origem", "type": "STRING", "comment": "Canal digital utilizado (App Mobile, Internet Banking, Open Finance)."},
            {"name": "uf_origem", "type": "STRING", "comment": "UF geolocalizada da sessão."},
            {"name": "valor_brl", "type": "DOUBLE", "comment": "Valor da transferência PIX em BRL."},
            {"name": "score_risco_fraude", "type": "DOUBLE", "comment": "Score do modelo antifraude de 0.0 a 1.0."},
            {"name": "bloqueio_preventivo", "type": "BOOLEAN", "comment": "Indica se a transação sofreu bloqueio cautelar."},
            {"name": "motivo_analise", "type": "STRING", "comment": "Resumo da regra acionada pelo motor de risco."},
        ]
        channels = ["App Mobile", "Internet Banking", "Open Finance"]
        ufs = ["SP", "RJ", "MG", "GO", "PR", "CE", "AM"]
        base_date = date(2026, 12, 1)
        rows: List[Dict[str, Any]] = []

        for offset in range(row_count):
            idx = start_index + offset
            first = _BR_FIRST_NAMES[idx % len(_BR_FIRST_NAMES)]
            last = _BR_LAST_NAMES[(idx * 5) % len(_BR_LAST_NAMES)]
            suspicious = (offset % 4) == 3
            risk = round(rng.uniform(0.78, 0.98), 2) if suspicious else round(rng.uniform(0.02, 0.32), 2)
            amount = round(rng.uniform(4800.0, 19500.0), 2) if suspicious else round(rng.uniform(25.0, 1450.0), 2)
            cpf = f"{100 + (idx % 899):03d}.{200 + ((idx * 7) % 799):03d}.{300 + ((idx * 13) % 699):03d}-{10 + (idx % 89):02d}"
            reason = (
                "Alerta urgente: novo dispositivo não reconhecido em horário noturno com valor atípico."
                if suspicious
                else "Transação dentro do perfil comportamental habitual do correntista."
            )
            rows.append(
                {
                    "transacao_id": f"PIX-2026-{idx:05d}",
                    "data_transacao": (base_date + timedelta(days=offset % 22)).isoformat(),
                    "titular_nome": f"{first} {last}",
                    "cpf_titular": cpf,
                    "canal_origem": channels[offset % len(channels)],
                    "uf_origem": ufs[offset % len(ufs)],
                    "valor_brl": amount,
                    "score_risco_fraude": risk,
                    "bloqueio_preventivo": suspicious,
                    "motivo_analise": reason,
                }
            )
        return table_comment, schema_cols, rows

    def _build_hr_climate_dataset(
        self,
        row_count: int,
        start_index: int,
        rng: random.Random,
    ) -> Tuple[str, List[Dict[str, str]], List[Dict[str, Any]]]:
        table_comment = "Pesquisa sintética de clima organizacional e eNPS para testes de People Analytics."
        schema_cols = [
            {"name": "colaborador_id", "type": "STRING", "comment": "Matrícula sintética do colaborador."},
            {"name": "data_resposta", "type": "DATE", "comment": "Data de preenchimento do pulso de clima."},
            {"name": "nome_colaborador", "type": "STRING", "comment": "Nome do colaborador."},
            {"name": "email_corporativo", "type": "STRING", "comment": "E-mail corporativo."},
            {"name": "diretoria", "type": "STRING", "comment": "Diretoria ou área de negócio."},
            {"name": "modelo_trabalho", "type": "STRING", "comment": "Regime atual (Remoto, Híbrido, Presencial)."},
            {"name": "tempo_casa_meses", "type": "BIGINT", "comment": "Tempo de empresa em meses."},
            {"name": "nota_enps", "type": "BIGINT", "comment": "Nota eNPS de recomendação como lugar para trabalhar (0 a 10)."},
            {"name": "risco_turnover", "type": "DOUBLE", "comment": "Score estimado de risco de desligamento voluntário (0.0 a 1.0)."},
            {"name": "feedback_clima", "type": "STRING", "comment": "Comentário aberto na pesquisa de clima."},
        ]
        dirs = ["Engenharia & Dados", "Produto", "Comercial", "Operações", "Financeiro", "Atendimento"]
        work_modes = ["Remoto", "Híbrido", "Presencial"]
        base_date = date(2026, 12, 1)
        rows: List[Dict[str, Any]] = []

        for offset in range(row_count):
            idx = start_index + offset
            first = _BR_FIRST_NAMES[idx % len(_BR_FIRST_NAMES)]
            last = _BR_LAST_NAMES[(idx * 4) % len(_BR_LAST_NAMES)]
            low_morale = (offset % 4) == 2
            enps = rng.randint(2, 5) if low_morale else rng.randint(8, 10)
            turnover = round(rng.uniform(0.65, 0.92), 2) if low_morale else round(rng.uniform(0.05, 0.28), 2)
            feedback = (
                "Sobrecarga constante em fechamentos e pouca clareza sobre plano de carreira."
                if low_morale
                else "Ótima autonomia técnica, liderança acessível e excelente equilíbrio no trabalho."
            )
            rows.append(
                {
                    "colaborador_id": f"MAT-{5000 + idx}",
                    "data_resposta": (base_date + timedelta(days=offset % 22)).isoformat(),
                    "nome_colaborador": f"{first} {last}",
                    "email_corporativo": f"{_strip_accents(first).lower().replace(' ', '.')}.{idx}@empresa-corp.com.br",
                    "diretoria": dirs[offset % len(dirs)],
                    "modelo_trabalho": work_modes[offset % len(work_modes)],
                    "tempo_casa_meses": rng.randint(3, 72),
                    "nota_enps": enps,
                    "risco_turnover": turnover,
                    "feedback_clima": feedback,
                }
            )
        return table_comment, schema_cols, rows

    def _extract_explicit_columns(self, description: str) -> List[Dict[str, str]]:
        """Extrai lista explícita de colunas somente quando o usuário realmente enumera campos (e não frases preposicionadas)."""
        m_explicit = re.search(
            r"(?:com\s+(?:as\s+|os\s+)?(?:colunas?|campos?)\s*:?\s*|(?:colunas?|campos?)\s*:\s*)([^\n.;]+)",
            description,
            re.IGNORECASE,
        )
        tail = ""
        if m_explicit:
            tail = m_explicit.group(1)
        else:
            m_comma_list = re.search(r"\bcom\s+([^\n.;]+)", description, re.IGNORECASE)
            if m_comma_list and ("," in m_comma_list.group(1) or "_" in m_comma_list.group(1)):
                tail = m_comma_list.group(1)

        if not tail:
            return []

        extracted_cols: List[Dict[str, str]] = []
        raw_items = re.split(r",|\s+e\s+|\s+and\s+|/", tail)
        if not m_explicit and len(raw_items) < 2:
            return []

        for item in raw_items:
            cleaned_phrase = re.sub(r"\([^)]*\)", "", item).strip()
            tokens = [
                t
                for t in re.findall(r"[A-Za-zÀ-ÿ0-9_]+", cleaned_phrase)
                if _strip_accents(t).lower() not in {"de", "do", "da", "dos", "das", "o", "a", "os", "as", "em", "um", "uma", "na", "no"}
            ]
            if not tokens:
                continue
            col_name = sanitize_sql_identifier("_".join(tokens[:3]), fallback="")
            if not col_name or len(col_name) < 2:
                continue
            col_type = self._infer_column_type_from_name(col_name)
            extracted_cols.append(
                {
                    "name": col_name,
                    "type": col_type,
                    "comment": f"Atributo {col_name} extraído da descrição do cenário.",
                }
            )

        if len(extracted_cols) < 2:
            return []

        deduped = self._sanitize_and_dedup_columns(extracted_cols)
        names = {c["name"] for c in deduped}
        if not any(n == "id" or n.endswith("_id") or n.startswith("id_") for n in names):
            deduped.insert(
                0,
                {"name": "registro_id", "type": "STRING", "comment": "Identificador único do registro sintético."},
            )
        if not any("data" in n or "date" in n for n in names):
            deduped.insert(
                1,
                {"name": "data_referencia", "type": "DATE", "comment": "Data de referência do registro."},
            )
        return deduped[:14]

    def _infer_custom_schema(
        self,
        description: str,
        domain: str = "custom",
    ) -> Tuple[List[Dict[str, str]], str]:
        table_comment = f"Tabela sintética de teste gerada a partir do cenário: {description[:140]}"

        if domain == "service_csat":
            return [
                {"name": "pesquisa_id", "type": "STRING", "comment": "Identificador único da resposta CSAT."},
                {"name": "data_atendimento", "type": "DATE", "comment": "Data do atendimento avaliado."},
                {"name": "cliente_nome", "type": "STRING", "comment": "Nome do cliente atendido."},
                {"name": "canal", "type": "STRING", "comment": "Canal do atendimento."},
                {"name": "tempo_espera_min", "type": "BIGINT", "comment": "Tempo de espera em minutos."},
                {"name": "nota_csat", "type": "BIGINT", "comment": "Nota CSAT de 1 a 5."},
                {"name": "comentario", "type": "STRING", "comment": "Comentário aberto sobre a experiência."},
            ], table_comment

        deduped = self._extract_explicit_columns(description)
        if deduped:
            return deduped, table_comment

        return [
            {"name": "registro_id", "type": "STRING", "comment": "Identificador único do registro de teste."},
            {"name": "data_referencia", "type": "DATE", "comment": "Data de referência do evento."},
            {"name": "responsavel_nome", "type": "STRING", "comment": "Nome do responsável ou cliente associado."},
            {"name": "categoria", "type": "STRING", "comment": "Categoria operacional do registro."},
            {"name": "status", "type": "STRING", "comment": "Status atual do processo."},
            {"name": "valor_metrica", "type": "DOUBLE", "comment": "Valor numérico principal para análises e relatórios."},
            {"name": "nota_qualidade", "type": "BIGINT", "comment": "Indicador inteiro de avaliação (1 a 5)."},
            {"name": "observacao", "type": "STRING", "comment": "Texto descritivo para testes de Batch AI."},
        ], table_comment

    @staticmethod
    def _infer_column_type_from_name(col_name: str) -> str:
        low = col_name.lower()
        if low.startswith(("is_", "tem_", "flag_", "ativo", "resolvido", "bloqueado")):
            return "BOOLEAN"
        if any(k in low for k in ["data_hora", "timestamp", "created_at", "updated_at"]):
            return "TIMESTAMP"
        if low.startswith(("data", "dt_")) or low.endswith("_date") or low == "data":
            return "DATE"
        if any(
            k in low
            for k in ["valor", "preco", "custo", "receita", "spend", "cost", "pct", "percent", "taxa", "risco", "salario", "comissao", "brl", "usd"]
        ):
            return "DOUBLE"
        if any(
            k in low
            for k in ["nota", "csat", "nps", "enps", "qtd", "quantidade", "tempo", "minutos", "horas", "dias", "meses", "idade", "km", "numero", "count"]
        ):
            return "BIGINT"
        return "STRING"

    def _synthesize_rows_for_schema(
        self,
        schema_cols: List[Dict[str, str]],
        description: str,
        preset_key: str,
        row_count: int,
        start_index: int,
        id_prefix: Optional[str],
        id_width: int,
        rng: random.Random,
    ) -> List[Dict[str, Any]]:
        domain = _detect_domain(description, preset_key=preset_key)
        base_date = date(2026, 12, 1)
        rows: List[Dict[str, Any]] = []

        for offset in range(row_count):
            idx = start_index + offset
            is_bad = (offset % 4) == 3
            row: Dict[str, Any] = {}
            for col_pos, col in enumerate(schema_cols):
                c_name = col["name"]
                c_type = normalize_sql_type(col["type"])
                row[c_name] = self._generate_column_value(
                    col_name=c_name,
                    col_type=c_type,
                    is_first_col=(col_pos == 0),
                    idx=idx,
                    offset=offset,
                    is_bad=is_bad,
                    domain=domain,
                    description=description,
                    id_prefix=id_prefix,
                    id_width=id_width,
                    base_date=base_date,
                    rng=rng,
                )
            rows.append(row)
        return rows

    def _generate_column_value(
        self,
        col_name: str,
        col_type: str,
        is_first_col: bool,
        idx: int,
        offset: int,
        is_bad: bool,
        domain: str,
        description: str,
        id_prefix: Optional[str],
        id_width: int,
        base_date: date,
        rng: random.Random,
    ) -> Any:
        low = _strip_accents(col_name).lower()
        first = _BR_FIRST_NAMES[idx % len(_BR_FIRST_NAMES)]
        last = _BR_LAST_NAMES[(idx * 3) % len(_BR_LAST_NAMES)]

        if col_type.startswith("ARRAY<"):
            elem_type = normalize_sql_type(col_type[6:-1])
            return [
                self._generate_column_value(
                    col_name=f"{col_name}_item",
                    col_type=elem_type,
                    is_first_col=False,
                    idx=idx,
                    offset=offset,
                    is_bad=is_bad,
                    domain=domain,
                    description=description,
                    id_prefix=None,
                    id_width=4,
                    base_date=base_date,
                    rng=rng,
                ),
                self._generate_column_value(
                    col_name=f"{col_name}_item",
                    col_type=elem_type,
                    is_first_col=False,
                    idx=idx + 1,
                    offset=offset + 1,
                    is_bad=False,
                    domain=domain,
                    description=description,
                    id_prefix=None,
                    id_width=4,
                    base_date=base_date,
                    rng=rng,
                ),
            ]

        if col_type.startswith("MAP<"):
            kv = _split_top_level_commas(col_type[4:-1])
            k_type = normalize_sql_type(kv[0]) if kv else "STRING"
            v_type = normalize_sql_type(kv[1]) if len(kv) > 1 else "STRING"
            k_val = "origem" if k_type == "STRING" else self._generate_column_value(
                col_name="chave",
                col_type=k_type,
                is_first_col=False,
                idx=idx,
                offset=offset,
                is_bad=is_bad,
                domain=domain,
                description=description,
                id_prefix=None,
                id_width=4,
                base_date=base_date,
                rng=rng,
            )
            v_val = self._generate_column_value(
                col_name=f"{col_name}_val",
                col_type=v_type,
                is_first_col=False,
                idx=idx,
                offset=offset,
                is_bad=is_bad,
                domain=domain,
                description=description,
                id_prefix=None,
                id_width=4,
                base_date=base_date,
                rng=rng,
            )
            return {k_val: v_val}

        if col_type.startswith("STRUCT<"):
            return {
                f_name: self._generate_column_value(
                    col_name=f_name,
                    col_type=f_type,
                    is_first_col=False,
                    idx=idx,
                    offset=offset,
                    is_bad=is_bad,
                    domain=domain,
                    description=description,
                    id_prefix=None,
                    id_width=4,
                    base_date=base_date,
                    rng=rng,
                )
                for f_name, f_type in _parse_struct_fields(col_type)
            }

        if col_type == "BOOLEAN":
            return not is_bad

        if col_type == "DATE":
            return (base_date + timedelta(days=offset % 25)).isoformat()

        if col_type == "TIMESTAMP":
            dt_str = (base_date + timedelta(days=offset % 25)).isoformat()
            hour = 8 + (idx % 11)
            minute = (idx * 7) % 60
            return f"{dt_str} {hour:02d}:{minute:02d}:00"

        if col_type in {"BIGINT", "INT"}:
            if is_first_col or low == "id" or low.endswith("_id") or low.startswith("id_"):
                return idx
            if "csat" in low or "avaliacao" in low or "qualidade" in low or "nota" in low and "nps" not in low:
                return rng.randint(1, 2) if is_bad else rng.randint(4, 5)
            if "nps" in low:
                return rng.randint(0, 5) if is_bad else rng.randint(8, 10)
            if "espera" in low or "minuto" in low or "tempo" in low:
                return rng.randint(45, 80) if is_bad else rng.randint(5, 20)
            if "km" in low:
                return rng.randint(15000, 185000)
            if "idade" in low:
                return rng.randint(19, 74)
            return rng.randint(1, 120)

        if col_type == "DOUBLE":
            if "risco" in low or "churn" in low or "score" in low:
                return round(rng.uniform(0.68, 0.96), 2) if is_bad else round(rng.uniform(0.04, 0.30), 2)
            if "sla" in low:
                return round(rng.uniform(6.0, 14.5), 1) if is_bad else round(rng.uniform(0.5, 3.5), 1)
            if "pct" in low or "idle" in low or "taxa" in low:
                return round(rng.uniform(55.0, 92.0), 1) if is_bad else round(rng.uniform(5.0, 32.0), 1)
            return round(rng.uniform(85.0, 4800.0), 2)

        # STRING columns
        if is_first_col or low == "id" or low.endswith("_id") or low.startswith("id_"):
            if id_prefix is not None:
                return f"{id_prefix}{idx:0{max(1, id_width)}d}"
            prefix = "ATD-" if domain == "medical_csat" else ("TCK-" if "ticket" in low else "REG-")
            return f"{prefix}{idx:04d}"

        if "cpf" in low:
            return f"{100 + (idx % 899):03d}.{200 + ((idx * 7) % 799):03d}.{300 + ((idx * 13) % 699):03d}-{10 + (idx % 89):02d}"
        if "email" in low or "e_mail" in low:
            slug = f"{_strip_accents(first).lower().replace(' ', '.')}.{idx}"
            return f"{slug}@exemplo-teste.com.br"
        if any(k in low for k in ["phone", "telefone", "whatsapp", "celular"]):
            return f"+55 11 9{8100 + (idx % 1800):04d}-{1000 + ((idx * 17) % 8999):04d}"
        if "medico" in low or "doutor" in low:
            doctors = ["Dra. Helena Martins", "Dr. Carlos Lima", "Dr. Marcelo D'Ávila", "Dra. Beatriz Nogueira"]
            return doctors[offset % len(doctors)]
        if "especialidade" in low:
            specs = ["Cardiologia", "Pediatria", "Ortopedia", "Dermatologia", "Clínica Geral"]
            return specs[offset % len(specs)]
        if any(k in low for k in ["nome", "full_name", "paciente", "cliente", "motorista", "colaborador", "titular"]):
            return f"{first} {last}"
        if "placa" in low:
            letters = "ABCDEFGHJKLMNPRSTUVWXYZ"
            return f"{letters[idx % len(letters)]}{letters[(idx * 3) % len(letters)]}{letters[(idx * 5) % len(letters)]}{idx % 10}{letters[(idx * 7) % len(letters)]}{10 + (idx % 89):02d}"
        if any(k in low for k in ["data", "date", "created_at", "usage_date"]):
            return (base_date + timedelta(days=offset % 25)).isoformat()
        if any(k in low for k in ["canal", "channel"]):
            opts = ["Presencial", "Telemedicina", "App Mobile"] if domain == "medical_csat" else ["Teams", "Portal", "Slack", "Email"]
            return opts[offset % len(opts)]
        if any(k in low for k in ["department", "departamento", "diretoria", "area", "team"]):
            depts = ["Atendimento Clínico", "Operações", "Financeiro", "Comercial", "Engenharia", "RH"]
            return depts[offset % len(depts)]
        if any(k in low for k in ["region", "regiao", "uf"]):
            regions = ["Sudeste", "Sul", "Nordeste", "Centro-Oeste", "Norte"]
            return regions[offset % len(regions)]
        if any(k in low for k in ["tier", "plano"]):
            tiers = ["Enterprise", "Pro", "Starter"]
            return tiers[offset % len(tiers)]
        if "status" in low:
            return ("Atrasado / Crítico" if is_bad else "Concluído") if domain != "custom" else ("Open" if is_bad else "Resolved")
        if any(k in low for k in ["comentario", "raw_message", "mensagem", "feedback", "observacao", "motivo", "descricao"]):
            if domain == "medical_csat":
                return (
                    "Demorou 55 minutos na recepção e houve atraso na consulta médica."
                    if is_bad
                    else "Atendimento médico excelente, pontual e explicação muito clara."
                )
            return (
                f"Alerta urgente no cenário ({description[:60]}): atraso e problema reportado no item {idx}."
                if is_bad
                else f"Operação concluída dentro do SLA esperado para o registro {idx}."
            )
        if any(k in low for k in ["categoria", "segmento", "workload", "tipo"]):
            cats = ["Consultas Eletivas", "Retorno", "Exames", "Teleconsulta"] if domain == "medical_csat" else ["Operacional", "Financeiro", "Comercial", "Digital"]
            return cats[offset % len(cats)]

        return f"Valor_{col_name}_{idx}"

    @classmethod
    def _coerce_value(cls, val: Any, sql_type: str) -> Any:
        if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            return None

        norm_type = normalize_sql_type(sql_type)
        if norm_type.startswith("ARRAY<"):
            elem_type = normalize_sql_type(norm_type[6:-1])
            if isinstance(val, str):
                try:
                    parsed = json.loads(val)
                    if isinstance(parsed, list):
                        val = parsed
                except Exception:
                    val = [val]
            if isinstance(val, (list, tuple)):
                return [cls._coerce_value(v, elem_type) for v in val]
            return [cls._coerce_value(val, elem_type)]

        if norm_type.startswith("MAP<"):
            kv = _split_top_level_commas(norm_type[4:-1])
            k_type = normalize_sql_type(kv[0]) if kv else "STRING"
            v_type = normalize_sql_type(kv[1]) if len(kv) > 1 else "STRING"
            if isinstance(val, str):
                try:
                    parsed = json.loads(val)
                    if isinstance(parsed, dict):
                        val = parsed
                except Exception:
                    val = {"valor": val}
            if isinstance(val, dict):
                return {cls._coerce_value(k, k_type): cls._coerce_value(v, v_type) for k, v in val.items()}
            return {cls._coerce_value("valor", k_type): cls._coerce_value(val, v_type)}

        if norm_type.startswith("STRUCT<"):
            fields = _parse_struct_fields(norm_type)
            if isinstance(val, str):
                try:
                    parsed = json.loads(val)
                    if isinstance(parsed, dict):
                        val = parsed
                except Exception:
                    val = {}
            src = val if isinstance(val, dict) else {}
            return {fn: cls._coerce_value(src.get(fn), ft) for fn, ft in fields}
        if norm_type == "BOOLEAN":
            if isinstance(val, bool):
                return val
            low = str(val).strip().lower()
            return low in {"true", "1", "sim", "yes", "s", "verdadeiro"}

        if norm_type in {"BIGINT", "INT"}:
            if isinstance(val, bool):
                return int(val)
            try:
                return int(float(str(val).strip().replace(",", ".")))
            except (TypeError, ValueError):
                return 0

        if norm_type == "DOUBLE":
            if isinstance(val, bool):
                return float(int(val))
            try:
                num = float(str(val).strip().replace(",", "."))
                return None if (math.isnan(num) or math.isinf(num)) else round(num, 4)
            except (TypeError, ValueError):
                return 0.0

        text = re.sub(r"[\r\n\t]+", " ", str(val)).strip()
        if norm_type == "DATE":
            m = re.match(r"^(\d{4}-\d{2}-\d{2})", text)
            return m.group(1) if m else "2026-12-15"
        if norm_type == "TIMESTAMP":
            m = re.match(r"^(\d{4}-\d{2}-\d{2})[T\s](\d{2}:\d{2}:\d{2})", text)
            if m:
                return f"{m.group(1)} {m.group(2)}"
            m_date = re.match(r"^(\d{4}-\d{2}-\d{2})", text)
            return f"{m_date.group(1)} 10:00:00" if m_date else "2026-12-15 10:00:00"
        return text

    @classmethod
    def _rows_to_typed_dataframe(
        cls,
        rows: List[Dict[str, Any]],
        schema_cols: List[Dict[str, str]],
    ) -> pd.DataFrame:
        col_names = [c["name"] for c in schema_cols]
        if not rows:
            return pd.DataFrame(columns=col_names)

        normalized_rows: List[Dict[str, Any]] = []
        for r in rows:
            normalized_rows.append(
                {c["name"]: cls._coerce_value(r.get(c["name"]), c["type"]) for c in schema_cols}
            )
        return pd.DataFrame(normalized_rows, columns=col_names)

    @classmethod
    def generate_table_sql(
        cls,
        df: pd.DataFrame,
        full_table_name: str,
        schema_columns: List[Dict[str, str]],
        table_comment: str = "",
        create_ddl: bool = True,
        overwrite: bool = False,
        include_comments: bool = True,
        batch_size: int = 100,
    ) -> List[str]:
        """Gera comandos SQL compatíveis com Databricks SQL Warehouse (Delta Lake) e Demo Lakehouse."""
        statements: List[str] = []

        if create_ddl:
            if overwrite:
                statements.append(f"DROP TABLE IF EXISTS {full_table_name};")

            col_defs = [
                f"  {_quote_col_ident(col['name'])} {normalize_sql_type(col['type'])}"
                for col in schema_columns
            ]
            create_stmt = f"CREATE TABLE IF NOT EXISTS {full_table_name} (\n" + ",\n".join(col_defs) + "\n);"
            statements.append(create_stmt)

            if include_comments:
                if table_comment:
                    safe_tbl_comment = re.sub(r"[\r\n]+", " ", table_comment).strip().replace("'", "''")
                    statements.append(f"COMMENT ON TABLE {full_table_name} IS '{safe_tbl_comment}';")
                for col in schema_columns:
                    c_comment = (col.get("comment") or "").strip()
                    if c_comment:
                        safe_col_comment = re.sub(r"[\r\n]+", " ", c_comment).replace("'", "''")
                        statements.append(
                            f"ALTER TABLE {full_table_name} ALTER COLUMN {_quote_col_ident(col['name'])} COMMENT '{safe_col_comment}';"
                        )

        if df.empty:
            return statements

        insert_cols = [
            c for c in schema_columns if create_ddl or not c.get("identity_always")
        ]
        if not insert_cols:
            return statements

        col_names = [c["name"] for c in insert_cols]
        col_types = [normalize_sql_type(c["type"]) for c in insert_cols]
        col_list_sql = ", ".join(_quote_col_ident(c_name) for c_name in col_names)

        records = df[col_names].to_dict(orient="records")
        step = max(1, int(batch_size))
        for start in range(0, len(records), step):
            chunk = records[start : start + step]
            value_tuples: List[str] = []
            for rec in chunk:
                formatted_vals = [
                    cls._format_sql_literal(rec.get(c_name), c_type)
                    for c_name, c_type in zip(col_names, col_types)
                ]
                value_tuples.append("  (" + ", ".join(formatted_vals) + ")")
            insert_stmt = (
                f"INSERT INTO {full_table_name} ({col_list_sql}) VALUES\n"
                + ",\n".join(value_tuples)
                + ";"
            )
            statements.append(insert_stmt)

        return statements

    @classmethod
    def _format_sql_literal(cls, val: Any, sql_type: str) -> str:
        if val is None:
            return "NULL"
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return "NULL"
        if not isinstance(val, (list, dict, tuple, set)) and bool(pd.isna(val)):
            return "NULL"

        if sql_type.startswith("ARRAY<"):
            elem_type = normalize_sql_type(sql_type[6:-1])
            items = list(val) if isinstance(val, (list, tuple)) else [val]
            rendered_items = ", ".join(cls._format_sql_literal(v, elem_type) for v in items)
            return f"ARRAY({rendered_items})"

        if sql_type.startswith("MAP<"):
            kv = _split_top_level_commas(sql_type[4:-1])
            k_type = normalize_sql_type(kv[0]) if kv else "STRING"
            v_type = normalize_sql_type(kv[1]) if len(kv) > 1 else "STRING"
            mapping = val if isinstance(val, dict) else {"valor": val}
            pairs: List[str] = []
            for k, v in mapping.items():
                pairs.append(cls._format_sql_literal(k, k_type))
                pairs.append(cls._format_sql_literal(v, v_type))
            return f"MAP({', '.join(pairs)})"

        if sql_type.startswith("STRUCT<"):
            fields = _parse_struct_fields(sql_type)
            src = val if isinstance(val, dict) else {}
            struct_args: List[str] = []
            for fn, ft in fields:
                escaped_fn = fn.replace("'", "''")
                struct_args.append(f"'{escaped_fn}'")
                struct_args.append(cls._format_sql_literal(src.get(fn), ft))
            return f"NAMED_STRUCT({', '.join(struct_args)})"

        if sql_type == "BOOLEAN":
            return "TRUE" if bool(val) else "FALSE"

        if sql_type in {"BIGINT", "INT"}:
            return str(int(val))

        if sql_type == "DOUBLE":
            return str(float(val))

        escaped = re.sub(r"[\r\n]+", " ", str(val)).replace("'", "''")
        if sql_type == "DATE":
            return f"DATE '{escaped}'"
        if sql_type == "TIMESTAMP":
            return f"TIMESTAMP '{escaped}'"
        return f"'{escaped}'"
