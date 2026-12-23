"""Offline tests for openbrick_ai.ui, app.py, and openbrick_ai.cli."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import gradio as gr
import pytest

from openbrick_ai import __version__, cli
from openbrick_ai.ui import build_app


class TestPackageAndAppSafety:
    def test_importing_openbrick_ai_does_not_import_gradio(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", "import sys, openbrick_ai; assert 'gradio' not in sys.modules"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_build_app_returns_gradio_blocks_with_ptbr_labels(self) -> None:
        blocks = build_app(default_demo_mode=True)
        assert isinstance(blocks, gr.Blocks)

        config = blocks.get_config_file()
        config_json = json.dumps(config, ensure_ascii=False, default=str)
        for expected_ptbr in [
            "Explorer SQL & Lakehouse",
            "Batch AI Studio",
            "Governança & LGPD",
            "Automações, FinOps & Jobs",
            "Modo Sandbox Offline",
            "Executar Consulta",
            "Aplicar Write-Back",
        ]:
            assert expected_ptbr in config_json

    def test_app_py_imports_safely_without_launching_server(self) -> None:
        import app as root_app

        assert hasattr(root_app, "get_app")
        blocks = root_app.get_app(default_demo_mode=True)
        assert isinstance(blocks, gr.Blocks)
        assert root_app._parse_bool_env("NON_EXISTENT_ENV_VAR_XYZ", True) is True


class TestCLI:
    def test_version_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc_info:
            cli.main(["--version"])
        assert exc_info.value.code == 0
        captured = capsys.readouterr()
        assert f"openbrick-ai {__version__}" in captured.out

    def test_status_json(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = cli.main(["status", "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["connected"] is True
        assert payload["demo_mode"] is True
        assert payload["llm_provider"] == "smart-offline"
        assert "gold_support_tickets" in payload["tables"]

    def test_query_allowed_and_guardrail_block(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc_ok = cli.main(
            [
                "query",
                "--sql",
                "SELECT ticket_id, department FROM gold_support_tickets",
                "--limit",
                "2",
                "--json",
            ]
        )
        assert rc_ok == 0
        rows = json.loads(capsys.readouterr().out)
        assert len(rows) == 2

        rc_blocked = cli.main(["query", "--sql", "DROP TABLE gold_support_tickets"])
        assert rc_blocked == 2
        err_out = capsys.readouterr().err
        assert "guardrail" in err_out.lower()

    def test_batch_command_and_output_file(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        out_csv = tmp_path / "batch_out.csv"
        rc = cli.main(
            [
                "batch",
                "--sql",
                "SELECT ticket_id, raw_message FROM gold_support_tickets",
                "--column",
                "raw_message",
                "--preset",
                "ticket_triage",
                "--max-rows",
                "3",
                "--out",
                str(out_csv),
            ]
        )
        assert rc == 0
        assert out_csv.exists()
        assert "Batch AI concluído: 3 linhas" in capsys.readouterr().out

    def test_audit_command_and_markdown_export(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        out_md = tmp_path / "dictionary.md"
        rc = cli.main(
            [
                "audit",
                "--tables",
                "silver_customers_crm",
                "--sample-size",
                "20",
                "--out-md",
                str(out_md),
            ]
        )
        assert rc == 0
        assert out_md.exists()
        md_text = out_md.read_text(encoding="utf-8")
        assert "CPF_BR" in md_text
        assert "Auditoria concluída" in capsys.readouterr().out

    def test_doctor_demo_and_custom_log(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        rc_demo = cli.main(["doctor"])
        assert rc_demo == 0
        assert "SortMergeJoin" in capsys.readouterr().out

        log_file = tmp_path / "spark.log"
        log_file.write_text("io.delta.exceptions.ConcurrentAppendException: conflict", encoding="utf-8")
        rc_custom = cli.main(["doctor", "--log-file", str(log_file)])
        assert rc_custom == 0
        assert "Custom Error Log Diagnosis" in capsys.readouterr().out

    def test_report_command(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = cli.main(
            [
                "report",
                "--table",
                "gold_finops_dbu_usage",
                "--group-by",
                "workload_type",
                "--metric",
                "estimated_cost_usd",
                "--agg",
                "SUM",
                "--top-n",
                "5",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "Executive Snapshot" in out
        assert "SELECT" in out

    def test_demo_command(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = cli.main(["demo"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "[1/5] Warehouse: OK" in out
        assert "[5/5] Job Failure Doctor" in out
        assert "Showcase concluído com sucesso" in out

    def test_global_flags_work_before_and_after_subcommands(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc_before = cli.main(["--provider", "smart-offline", "--demo", "status", "--json"])
        assert rc_before == 0
        p1 = json.loads(capsys.readouterr().out)

        rc_after = cli.main(["status", "--json", "--provider", "smart-offline", "--demo"])
        assert rc_after == 0
        p2 = json.loads(capsys.readouterr().out)

        assert p1["demo_mode"] is True
        assert p2["demo_mode"] is True
        assert p1["llm_provider"] == p2["llm_provider"] == "smart-offline"

        # Verify --no-demo after subcommand is NOT clobbered by top-level defaults
        parser = cli.build_parser()
        args_after = parser.parse_args(["status", "--no-demo", "--host", "adb-test.azuredatabricks.net"])
        db_cfg, _ = cli._resolve_configs(args_after)
        assert db_cfg.demo_mode is False
        assert db_cfg.clean_hostname == "adb-test.azuredatabricks.net"

    def test_status_no_demo_invalid_host_returns_error_json_without_traceback(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = cli.main(["status", "--json", "--no-demo", "--host", "nonexistent.invalid"])
        assert rc == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["connected"] is False
        assert payload["demo_mode"] is False
        assert payload["tables"] == []

    def test_batch_guardrail_block_returns_exit_code_2(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = cli.main(["batch", "--sql", "DROP TABLE gold_support_tickets"])
        assert rc == 2
        err_out = capsys.readouterr().err
        assert "guardrail" in err_out.lower()

    def test_report_missing_table_returns_exit_code_1_with_clear_stderr(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = cli.main(["report", "--table", "tabela_inexistente"])
        assert rc == 1
        err_out = capsys.readouterr().err.strip()
        assert err_out
        assert "tabela_inexistente" in err_out
        assert not err_out.endswith(":")
