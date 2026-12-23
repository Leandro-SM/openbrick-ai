"""Comprehensive offline & edge-case tests for synthetic test table creation and population (openbrick_ai.test_data, CLI, and UI)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import gradio as gr
import pandas as pd
import pytest

from openbrick_ai import (
    TEST_TABLE_PRESETS,
    BatchAIRunner,
    BusinessReportBuilder,
    DatabricksConfig,
    DatabricksWarehouseClient,
    DemoLakehouseClient,
    GovernanceAuditor,
    LLMConfig,
    LLMEngine,
    TestTableGenerator,
    cli,
    infer_table_name_from_prompt,
    normalize_table_identifier,
    sanitize_sql_identifier,
)
from openbrick_ai.ui import build_app


class TestIdentifierAndTypeSafety:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("CSAT Médico 2026!", "csat_medico_2026"),
            ("123_tabela", "col_123_tabela"),
            ("select", "select_val"),
            ("table", "table_val"),
            ("   ---   ", "campo"),
            ("atendimento; DROP TABLE x;--", "atendimento_drop_table_x"),
        ],
    )
    def test_sanitize_sql_identifier(self, raw: str, expected: str) -> None:
        assert sanitize_sql_identifier(raw) == expected

    def test_normalize_table_identifier_variants(self) -> None:
        assert normalize_table_identifier("csat_médico", "main", "default") == (
            "main.default.csat_medico",
            "csat_medico",
        )
        assert normalize_table_identifier("clinica.csat_médico", "main", "default") == (
            "main.clinica.csat_medico",
            "csat_medico",
        )
        assert normalize_table_identifier("`prod_cat`.`saúde`.`123_csat`", "main", "default") == (
            "prod_cat.saude.tbl_123_csat",
            "tbl_123_csat",
        )
        assert normalize_table_identifier("", "main", "default") == (
            "main.default.tabela_teste",
            "tabela_teste",
        )

    def test_infer_table_name_from_prompt(self) -> None:
        assert (
            infer_table_name_from_prompt("quero simular um CSAT de atendimentos de médico")
            == "csat_atendimentos_medicos"
        )
        assert infer_table_name_from_prompt("Simular pedidos de loja online") == "pedidos_ecommerce_teste"
        assert infer_table_name_from_prompt("Monitoramento de fraude no PIX") == "transacoes_pix_teste"
        assert (
            infer_table_name_from_prompt("Controle de manutenção de frota logística")
            == "controle_manutencao_frota_logistica_teste"
        )


class TestMedicalCSATEndToEndWorkflow:
    def test_medical_csat_created_and_usable_across_all_openbrick_modules(self) -> None:
        client = DemoLakehouseClient(read_only=True)
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        gen = TestTableGenerator(client, llm)

        res = gen.create_test_table(
            description="quero simular um CSAT de atendimentos de médico",
            row_count=16,
            dry_run=False,
        )

        assert res.executed is True
        assert res.dry_run is False
        assert res.short_table_name == "csat_atendimentos_medicos"
        assert res.full_table_name == "demo_lakehouse.ops_analytics.csat_atendimentos_medicos"
        assert res.rows_generated == 16
        assert "csat_atendimentos_medicos" in client.list_tables()

        # 1. Explorer SQL & Unity Catalog column comments
        queried = client.query_df("SELECT * FROM demo_lakehouse.ops_analytics.csat_atendimentos_medicos")
        assert len(queried) == 16
        assert set(queried["nota_csat"]).issubset({1, 2, 3, 4, 5})
        assert all(0 <= int(v) <= 10 for v in queried["nps_score"])
        assert all("@pacientes-exemplo.com.br" in em for em in queried["paciente_email"])

        schema = client.get_table_schema("csat_atendimentos_medicos")
        comments_map = {c["name"]: c["comment"] for c in schema}
        assert "CSAT" in comments_map["nota_csat"]

        # 2. Batch AI Studio (Sentiment analysis on patient comments)
        batch_runner = BatchAIRunner(client, llm)
        batch_res = batch_runner.run_batch(
            source_sql="SELECT atendimento_id, nota_csat, comentario_paciente FROM csat_atendimentos_medicos",
            target_column="comentario_paciente",
            preset_key="sentiment_analysis",
            max_rows=10,
        )
        assert batch_res.rows_processed == 10
        assert "ai_sentiment" in batch_res.dataframe.columns
        low_csat_sentiments = set(
            batch_res.dataframe.loc[batch_res.dataframe["nota_csat"] <= 2, "ai_sentiment"].tolist()
        )
        assert low_csat_sentiments == {"negative"}

        # 3. Governance & LGPD PII Scanner
        auditor = GovernanceAuditor(client, llm)
        audit_res = auditor.audit_tables(["csat_atendimentos_medicos"], sample_size=50)
        assert audit_res.pii_columns_found >= 2
        pii_tags = set(audit_res.summary_df["pii_classification"].tolist())
        assert "EMAIL" in pii_tags
        assert "PERSON_NAME" in pii_tags

        # 4. No-Code Executive Report Builder
        report_builder = BusinessReportBuilder(client, llm)
        rep_res = report_builder.build_visual_report(
            table_name="csat_atendimentos_medicos",
            group_by_col="especialidade",
            metric_col="nota_csat",
            agg_func="AVG",
            top_n=10,
        )
        assert not rep_res.dataframe.empty
        assert "AVG(nota_csat)" in rep_res.sql_generated


class TestExistingTablePopulationAndPresets:
    def test_populate_existing_table_with_string_pk_twice_without_collision(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        gen = TestTableGenerator(client, llm)

        before_cnt = len(client.query_df("SELECT * FROM gold_support_tickets"))
        assert before_cnt == 8

        r1 = gen.create_test_table(
            description="Novos chamados críticos de lentidão e pipeline",
            existing_table="gold_support_tickets",
            row_count=4,
            dry_run=False,
        )
        assert r1.mode == "populate_existing"
        assert r1.executed is True
        assert list(r1.dataframe["ticket_id"]) == ["TCK-1009", "TCK-1010", "TCK-1011", "TCK-1012"]

        r2 = gen.create_test_table(
            description="Mais chamados de suporte de engenharia",
            existing_table="gold_support_tickets",
            row_count=3,
            dry_run=False,
        )
        assert list(r2.dataframe["ticket_id"]) == ["TCK-1013", "TCK-1014", "TCK-1015"]

        after_df = client.query_df("SELECT * FROM gold_support_tickets")
        assert len(after_df) == 15

    def test_populate_existing_table_with_integer_pk_and_clone_schema(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        gen = TestTableGenerator(client, llm)

        pop_res = gen.create_test_table(
            description="Novos clientes enterprise do Sudeste",
            existing_table="silver_customers_crm",
            row_count=3,
            dry_run=False,
        )
        assert pop_res.mode == "populate_existing"
        assert list(pop_res.dataframe["customer_id"]) == [107, 108, 109]
        assert len(client.query_df("SELECT * FROM silver_customers_crm")) == 9

        # Clone existing schema into a brand-new sandbox table
        clone_res = gen.create_test_table(
            description="Clientes simulados para homologação",
            existing_table="silver_customers_crm",
            table_name="crm_homologacao_clone",
            row_count=5,
            dry_run=False,
        )
        assert clone_res.mode == "clone_schema"
        assert "crm_homologacao_clone" in client.list_tables()
        assert len(client.query_df("SELECT * FROM crm_homologacao_clone")) == 5
        assert len(client.query_df("SELECT * FROM silver_customers_crm")) == 9

    @pytest.mark.parametrize("preset_key", ["medical_csat", "ecommerce_orders", "financial_pix_fraud", "hr_people_analytics"])
    def test_all_builtin_presets_create_and_populate(self, preset_key: str) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        gen = TestTableGenerator(client, llm)

        res = gen.create_test_table(preset_key=preset_key, row_count=6, dry_run=False)
        assert res.executed is True
        assert res.rows_generated == 6
        assert res.short_table_name == TEST_TABLE_PRESETS[preset_key]["default_table"]
        persisted = client.query_df(f"SELECT * FROM {res.short_table_name}")
        assert len(persisted) == 6

    def test_custom_prompt_column_extraction_and_preset_override(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        gen = TestTableGenerator(client, llm)

        # Custom prompt with explicit column hints, even if preset_key was left as 'medical_csat'
        res = gen.create_test_table(
            description="Quero criar tabela de manutenção de frota com placa_veiculo, motorista, km_rodado, custo_reparo e observacao",
            preset_key="medical_csat",
            row_count=7,
            dry_run=False,
        )
        col_types = {c["name"]: c["type"] for c in res.schema_columns}
        assert "placa_veiculo" in col_types
        assert "motorista" in col_types
        assert col_types["km_rodado"] == "BIGINT"
        assert col_types["custo_reparo"] == "DOUBLE"
        assert "observacao" in col_types
        assert len(client.query_df(f"SELECT * FROM {res.short_table_name}")) == 7


class TestLiveLLMAndDatabricksWarehouseMock:
    def test_live_llm_deduplicates_columns_expands_rows_and_restores_max_tokens(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="gemini", max_tokens=512))

        fake_payload = {
            "table_name": "Pesquisa Clínica Ágil",
            "table_comment": "Tabela d'água e saúde\ncom quebra de linha",
            "columns": [
                {"name": "ID Atendimento", "type": "STRING", "comment": "Chave d'água"},
                {"name": "Nota", "type": "INTEGER", "comment": "Nota 1..5"},
                {"name": "nota!", "type": "DECIMAL(10,2)", "comment": "Nota duplicada normalizada"},
                {"name": "Ativo", "type": "BOOL", "comment": "Flag booleana"},
                {"name": "Data", "type": "DATE", "comment": "Data ISO"},
            ],
            "rows": [
                {"ID Atendimento": "A-1", "Nota": "5", "nota!": "9,5", "Ativo": "Sim", "Data": "2026-12-20"},
                {"ID Atendimento": "A-2", "Nota": 2, "nota!": 4.25, "Ativo": False, "Data": "2026-12-21T10:00:00"},
            ],
        }
        llm.generate_json = MagicMock(return_value=fake_payload)  # type: ignore[method-assign]

        gen = TestTableGenerator(client, llm)
        res = gen.create_test_table(
            description="Simular pesquisa clínica",
            row_count=8,
            dry_run=False,
        )

        # Restores max_tokens after temporarily boosting for JSON generation
        assert llm.config.max_tokens == 512
        assert res.short_table_name == "pesquisa_clinica_agil"
        assert [c["name"] for c in res.schema_columns] == ["id_atendimento", "nota", "nota_2", "ativo", "data"]
        assert res.rows_generated == 8

        queried = client.query_df("SELECT * FROM pesquisa_clinica_agil")
        assert len(queried) == 8
        assert queried.iloc[0]["nota"] == 5
        assert float(queried.iloc[0]["nota_2"]) == 9.5

        schema = client.get_table_schema("pesquisa_clinica_agil")
        comments = {c["name"]: c["comment"] for c in schema}
        assert comments["id_atendimento"] == "Chave d'água"

    def test_live_llm_missing_api_key_falls_back_gracefully(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="gemini", api_key=""))
        gen = TestTableGenerator(client, llm)

        res = gen.create_test_table(
            description="Quero simular um CSAT de atendimentos de médico",
            row_count=5,
            dry_run=False,
        )
        assert res.executed is True
        assert res.rows_generated == 5
        assert res.short_table_name == "csat_atendimentos_medicos"

    def test_databricks_warehouse_client_executes_batched_delta_sql(self, monkeypatch: pytest.MonkeyPatch) -> None:
        executed_sql: list[str] = []

        mock_cursor = MagicMock()
        mock_cursor.execute.side_effect = lambda stmt: executed_sql.append(stmt)
        mock_cursor.__enter__.return_value = mock_cursor
        mock_cursor.__exit__.return_value = False

        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.__exit__.return_value = False

        db_client = DatabricksWarehouseClient(
            DatabricksConfig(
                server_hostname="adb-123.azuredatabricks.net",
                http_path="/sql/1.0/warehouses/xyz",
                access_token="dapi_dummy",
                catalog="prod_catalog",
                schema="clinical_ops",
                demo_mode=False,
            )
        )
        monkeypatch.setattr(db_client, "_connect", lambda: mock_conn)

        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        gen = TestTableGenerator(db_client, llm)
        res = gen.create_test_table(
            description="quero simular um CSAT de atendimentos de médico",
            row_count=25,
            batch_size=10,
            overwrite=True,
            dry_run=False,
        )

        assert res.full_table_name == "prod_catalog.clinical_ops.csat_atendimentos_medicos"
        assert res.executed is True
        assert executed_sql[0] == "DROP TABLE IF EXISTS prod_catalog.clinical_ops.csat_atendimentos_medicos;"
        assert executed_sql[1].startswith("CREATE TABLE IF NOT EXISTS prod_catalog.clinical_ops.csat_atendimentos_medicos")
        insert_stmts = [s for s in executed_sql if s.startswith("INSERT INTO")]
        assert len(insert_stmts) == 3  # 25 rows chunked by batch_size=10 -> 10 + 10 + 5
        assert "DATE '2026-12-" in insert_stmts[0]


class TestEdgeCasesAndSecurity:
    def test_dry_run_and_overwrite_semantics(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        gen = TestTableGenerator(client, llm)

        dry_res = gen.create_test_table(
            description="Simular CSAT de atendimentos médicos",
            table_name="csat_dry_test",
            row_count=4,
            dry_run=True,
        )
        assert dry_res.dry_run is True
        assert dry_res.executed is False
        assert len(dry_res.dataframe) == 4
        assert "csat_dry_test" not in client.list_tables()

        # Apply twice without overwrite -> 4 + 4 = 8 rows
        gen.create_test_table(description="Simular CSAT médico", table_name="csat_overwrite_test", row_count=4, overwrite=False)
        gen.create_test_table(description="Simular CSAT médico", table_name="csat_overwrite_test", row_count=4, overwrite=False)
        assert len(client.query_df("SELECT * FROM csat_overwrite_test")) == 8

        # Apply with overwrite=True -> resets to 3 rows
        gen.create_test_table(description="Simular CSAT médico", table_name="csat_overwrite_test", row_count=3, overwrite=True)
        assert len(client.query_df("SELECT * FROM csat_overwrite_test")) == 3

    def test_string_literals_with_three_part_domains_and_sql_keywords_not_corrupted(self) -> None:
        client = DemoLakehouseClient()
        df = pd.DataFrame(
            [
                {
                    "id": 1,
                    "email": "doutor@clinica.med.br",
                    "nota_texto": "Paciente citou STRING, DOUBLE, SET TAGS e Dr. D'Ávila",
                    "dt": "2026-12-22",
                }
            ]
        )
        cols = [
            {"name": "id", "type": "BIGINT", "comment": "ID"},
            {"name": "email", "type": "STRING", "comment": "Email"},
            {"name": "nota_texto", "type": "STRING", "comment": "Texto"},
            {"name": "dt", "type": "DATE", "comment": "Data"},
        ]
        stmts = TestTableGenerator.generate_table_sql(
            df=df,
            full_table_name="demo_lakehouse.ops_analytics.literal_safety_tbl",
            schema_columns=cols,
        )
        client.execute_statements(stmts, dry_run=False)
        out = client.query_df("SELECT * FROM demo_lakehouse.ops_analytics.literal_safety_tbl")
        assert out.iloc[0]["email"] == "doutor@clinica.med.br"
        assert out.iloc[0]["nota_texto"] == "Paciente citou STRING, DOUBLE, SET TAGS e Dr. D'Ávila"
        assert out.iloc[0]["dt"] == "2026-12-22"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"description": "   ", "preset_key": "custom"},
            {"description": "CSAT médico", "row_count": 0},
            {"description": "CSAT médico", "row_count": -3},
            {"description": "CSAT médico", "row_count": 1001},
            {"description": "CSAT médico", "row_count": "invalido"},  # type: ignore[dict-item]
            {"description": "CSAT médico", "existing_table": "tabela_inexistente_xyz"},
            {"description": "CSAT médico", "existing_table": "gold_support_tickets; DROP TABLE silver_customers_crm"},
        ],
    )
    def test_invalid_inputs_raise_value_error(self, kwargs: dict) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        gen = TestTableGenerator(client, llm)
        with pytest.raises(ValueError):
            gen.create_test_table(**kwargs)
        # Ensure existing tables remain intact
        assert "silver_customers_crm" in client.list_tables()

    def test_hostile_new_table_name_is_sanitized_without_sql_injection(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        gen = TestTableGenerator(client, llm)

        res = gen.create_test_table(
            description="Simular CSAT médico",
            table_name="123 csat; DROP TABLE silver_customers_crm --",
            row_count=1,
            dry_run=False,
        )
        assert res.executed is True
        assert "silver_customers_crm" in client.list_tables()
        assert res.short_table_name in client.list_tables()


class TestCLIAndUITestTables:
    def test_cli_seed_create_and_export_and_error_codes(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = cli.main(
            [
                "seed",
                "--prompt",
                "Quero simular um CSAT de atendimentos de médico",
                "--rows",
                "6",
                "--json",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["short_table_name"] == "csat_atendimentos_medicos"
        assert payload["rows_generated"] == 6
        assert payload["executed"] is True

        out_csv = tmp_path / "ecommerce_seed.csv"
        rc_csv = cli.main(
            [
                "seed",
                "--preset",
                "ecommerce_orders",
                "--rows",
                "4",
                "--dry-run",
                "--out",
                str(out_csv),
            ]
        )
        assert rc_csv == 0
        assert out_csv.exists()
        assert "DRY-RUN" in capsys.readouterr().out

        rc_err = cli.main(["seed", "--prompt", "", "--preset", "custom"])
        assert rc_err == 1
        err_txt = capsys.readouterr().err
        assert "Erro ao criar/popular tabela de teste" in err_txt

    def test_ui_includes_synthetic_test_tables_tab_and_callbacks_execute(self) -> None:
        blocks = build_app(default_demo_mode=True)
        assert isinstance(blocks, gr.Blocks)
        config_json = json.dumps(blocks.get_config_file(), ensure_ascii=False, default=str)
        assert "Tabelas de Teste & Dados Sintéticos" in config_json
        assert "Gerar, Criar e Popular Tabela" in config_json
        assert "CSAT de Atendimentos Médicos" in config_json

        fns_by_name = {fn.fn.__name__: fn.fn for fn in blocks.fns.values() if hasattr(fn, "fn")}
        assert "on_generate_test_table" in fns_by_name
        assert "on_apply_seed_sql" in fns_by_name
        assert "on_change_seed_preset" in fns_by_name

        desc, tbl = fns_by_name["on_change_seed_preset"]("medical_csat")
        assert "CSAT" in desc
        assert tbl == "csat_atendimentos_medicos"

        # Execute Dry-Run followed by Apply via UI callbacks directly
        gen_out = fns_by_name["on_generate_test_table"](
            None,
            True,
            True,
            "",
            "",
            "",
            "main",
            "default",
            "smart-offline",
            "gemini-2.5-flash",
            "",
            "http://localhost:11434/v1",
            0.1,
            768,
            "medical_csat",
            "create_new",
            "csat_ui_callback_tbl",
            None,
            "Quero simular um CSAT de atendimentos de médico",
            5,
            False,  # Dry-Run first
            False,
        )
        holder, sql_stmts, status_md, df_preview = gen_out[0], gen_out[1], gen_out[2], gen_out[3]
        assert "Dry-Run" in status_md
        assert len(df_preview) == 5
        assert len(sql_stmts) > 0
        assert "csat_ui_callback_tbl" not in holder.client.list_tables()

        apply_out = fns_by_name["on_apply_seed_sql"](
            holder,
            True,
            True,
            "",
            "",
            "",
            "main",
            "default",
            sql_stmts,
        )
        holder2, apply_msg = apply_out[0], apply_out[1]
        assert "SQL aplicado com sucesso" in apply_msg
        assert "csat_ui_callback_tbl" in holder2.client.list_tables()
