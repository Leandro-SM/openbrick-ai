"""Offline tests for openbrick_ai.automations."""

from __future__ import annotations

import pytest
import yaml

from openbrick_ai.automations import (
    ALLOWED_AGGS,
    BusinessReportBuilder,
    JobFailureDoctor,
    WebhookDispatcher,
    export_playbook_bundle,
)
from openbrick_ai.llm import LLMConfig, LLMEngine
from openbrick_ai.warehouse import DemoLakehouseClient


class TestBusinessReportBuilder:
    @pytest.mark.parametrize("agg", sorted(ALLOWED_AGGS))
    def test_aggregations_and_top_n(self, agg: str) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        builder = BusinessReportBuilder(client, llm)

        res = builder.build_visual_report(
            table_name="gold_finops_dbu_usage",
            group_by_col="workload_type",
            metric_col="estimated_cost_usd",
            agg_func=agg,
            top_n=3,
        )
        assert "GROUP BY workload_type" in res.sql_generated
        assert "LIMIT 3" in res.sql_generated
        assert not res.dataframe.empty
        assert len(res.dataframe) <= 3
        assert list(res.dataframe.columns) == ["segment", "metric_value"]
        assert "Executive Snapshot" in res.markdown_report
        assert res.executive_summary

    def test_filters_and_empty_result(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        builder = BusinessReportBuilder(client, llm)

        filtered = builder.build_visual_report(
            table_name="gold_finops_dbu_usage",
            group_by_col="team_owner",
            metric_col="dbu_consumed",
            agg_func="SUM",
            filter_col="workspace_env",
            filter_value="staging",
        )
        assert len(filtered.dataframe) == 1
        assert filtered.dataframe.iloc[0]["segment"] == "Analytics"

        empty = builder.build_visual_report(
            table_name="gold_finops_dbu_usage",
            group_by_col="team_owner",
            metric_col="dbu_consumed",
            agg_func="SUM",
            filter_col="workspace_env",
            filter_value="does_not_exist_xyz",
        )
        assert empty.dataframe.empty
        assert "_No matching records found._" in empty.markdown_report

    def test_invalid_table_raises_stop_iteration_and_invalid_cols_fallback(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        builder = BusinessReportBuilder(client, llm)

        with pytest.raises(StopIteration):
            builder.build_visual_report(
                table_name="nonexistent_table_xyz",
                group_by_col="col_a",
                metric_col="col_b",
            )


class TestJobFailureDoctor:
    def test_diagnose_demo_failed_jobs(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        doctor = JobFailureDoctor(client, llm)

        report = doctor.diagnose_failed_jobs()
        assert "Databricks Failed Jobs & FinOps Diagnosis" in report
        assert "job_gold_fiscal_closing_daily" in report
        assert "SortMergeJoin" in report
        assert "ConcurrentAppendException" in report
        assert "429" in report

    def test_diagnose_custom_error_log(self) -> None:
        client = DemoLakehouseClient()
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        doctor = JobFailureDoctor(client, llm)

        report = doctor.diagnose_failed_jobs(
            custom_error_log="java.lang.OutOfMemoryError during SortMergeJoin on company_branch_id"
        )
        assert "Custom Error Log Diagnosis" in report
        assert "SortMergeJoin" in report

    def test_diagnose_no_failed_jobs(self) -> None:
        client = DemoLakehouseClient()
        client.list_recent_failed_jobs = lambda limit=5: []  # type: ignore[method-assign]
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        doctor = JobFailureDoctor(client, llm)

        report = doctor.diagnose_failed_jobs()
        assert "No failed Databricks job runs detected" in report


class TestWebhookDispatcherAndPlaybook:
    @pytest.mark.parametrize(
        "target,expected_key",
        [
            ("power-automate", "summary"),
            ("teams", "type"),
            ("slack", "text"),
            ("discord", "content"),
            ("generic", "title"),
        ],
    )
    def test_webhook_dry_run_payloads(self, target: str, expected_key: str) -> None:
        res = WebhookDispatcher.send(
            webhook_url="https://example.invalid/webhook",
            title="FinOps Alert",
            summary="Idle cluster detected",
            target_type=target,
            metrics={"idle_pct": 84},
            dry_run=True,
        )
        assert res["sent"] is False
        assert res["dry_run"] is True
        assert expected_key in res["payload"]
        if target in {"power-automate", "teams"}:
            assert res["payload"]["type"] == "message"

    def test_empty_url_forces_dry_run(self) -> None:
        res = WebhookDispatcher.send(
            webhook_url="",
            title="Alert",
            summary="Body",
            target_type="generic",
            dry_run=False,
        )
        assert res["dry_run"] is True
        assert res["sent"] is False

    def test_export_playbook_bundle_valid_yaml_and_compilable_python(self) -> None:
        bundle = export_playbook_bundle(
            playbook_name="Alerta FinOps Ocioso",
            sql_query="SELECT * FROM gold_finops_dbu_usage WHERE idle_pct >= 50",
            task_type="finops_watchdog",
            threshold_rows=2,
            webhook_target="teams",
        )
        assert set(bundle.keys()) == {"yaml", "python"}

        parsed_yaml = yaml.safe_load(bundle["yaml"])
        assert parsed_yaml["name"] == "Alerta FinOps Ocioso"
        assert parsed_yaml["engine"] == "openbrick-ai"
        assert parsed_yaml["alert_condition"]["min_rows"] == 2
        assert parsed_yaml["notification"]["channel"] == "teams"

        compiled = compile(bundle["python"], "<exported_playbook>", "exec")
        assert compiled is not None
