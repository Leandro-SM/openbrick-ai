"""Offline tests for openbrick_ai.llm."""

from __future__ import annotations

import pytest

from openbrick_ai.llm import LLMConfig, LLMEngine


class TestSmartOfflineLLM:
    def test_ticket_triage_json_response(self) -> None:
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        data = llm.generate_json(
            "Analyze this ticket and return urgency and category: Urgente: job de fechamento travou com erro de memória!"
        )
        assert data["category"] == "Data Pipeline & Quality"
        assert data["urgency"] == "CRITICAL"
        assert "sentiment" in data
        assert "recommended_action" in data

    def test_sentiment_json_response(self) -> None:
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        neg = llm.generate_json("Evaluate sentiment of: Clientes reclamando de erro lento no sistema")
        assert neg["sentiment"] == "negative"
        assert neg["confidence"] >= 0.8

        pos = llm.generate_json("Evaluate sentiment of: Gostaria de exportar a base em Excel")
        assert pos["sentiment"] == "neutral_or_positive"

    def test_governance_table_description_json_response(self) -> None:
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        res = llm.generate_json("Generate JSON key 'table_description' for table customers")
        assert "table_description" in res
        assert "business_owner_hint" in res

    @pytest.mark.parametrize(
        "prompt,expected_fragment",
        [
            ("java.lang.OutOfMemoryError during SortMergeJoin on company_branch_id", "SortMergeJoin"),
            ("io.delta.exceptions.ConcurrentAppendException in MERGE INTO", "Delta Lake"),
            ("HTTP 429 rate limit on ai_query() endpoint", "Batch Studio"),
            ("Summarize executive KPIs for FinOps", "Executive Highlights"),
        ],
    )
    def test_markdown_responses(self, prompt: str, expected_fragment: str) -> None:
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        out = llm.generate(prompt, expect_json=False)
        assert expected_fragment in out

    def test_fallback_on_missing_api_key_and_provider_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        gemini_llm = LLMEngine(LLMConfig(provider="gemini", api_key=""))
        json_out = gemini_llm.generate_json("Analyze ticket urgency: Alerta token expirado")
        assert json_out["category"] == "SecOps & Access"
        assert json_out["urgency"] == "CRITICAL"

        md_out = gemini_llm.generate("Summarize FinOps report", expect_json=False)
        assert "Executive Highlights" in md_out
        assert "fell back to Smart-Offline" in md_out

        openai_llm = LLMEngine(LLMConfig(provider="openai-compatible", api_key=""))
        monkeypatch.setattr(openai_llm, "_call_openai_compat", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("conn refused")))
        fallback_json = openai_llm.generate_json("Return sentiment for: tudo certo")
        assert fallback_json["sentiment"] == "neutral_or_positive"

    def test_telemetry_and_dbu_savings_calculation(self) -> None:
        llm = LLMEngine(LLMConfig(provider="smart-offline"))
        assert llm.total_calls == 0
        assert llm.total_tokens_est == 0
        assert llm.estimated_dbu_usd_saved == 0.0

        llm.generate("Test prompt one")
        llm.generate_json("Analyze ticket category and urgency")

        assert llm.total_calls == 2
        assert llm.total_tokens_est > 0
        assert llm.total_latency_ms >= 0.0
        expected_saved = round((llm.total_tokens_est / 1000.0) * 0.015 + (llm.total_calls * 0.004), 4)
        assert llm.estimated_dbu_usd_saved == expected_saved
        assert llm.estimated_dbu_usd_saved > 0.0
