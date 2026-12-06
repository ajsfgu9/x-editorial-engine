"""End-to-end tests: trend_report.json -> editorial cycle -> PNG card -> Telegram -> watcher & LLM failover."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any

from src.daemon import TrendReportWatcher
from src.llm_client import DualLLMClient
from src.main import run_editorial_cycle
from src.state_store import EditorialStateStore


class _DummyResp:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload


class _DummyTelegramSession:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.photos: list[str] = []
        self.documents: list[str] = []

    def post(
        self,
        url: str,
        json: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        timeout: int = 20,
    ) -> _DummyResp:
        if "sendMessage" in url and json:
            self.messages.append(json)
        elif "sendPhoto" in url and files:
            self.photos.append(files["photo"][0])
        elif "sendDocument" in url and files:
            self.documents.append(files["document"][0])
        return _DummyResp(200, {"ok": True})


def _write_sample_trend_report(path: str, now: datetime) -> None:
    fresh_iso = (now - timedelta(hours=4)).isoformat()
    stale_iso = (now - timedelta(hours=44)).isoformat()
    payload = {
        "generated_at_utc": now.isoformat(),
        "trigger_reason": "scheduled_timer",
        "llm_chain": "OpenRouter",
        "output_1_external_trends": [
            {
                "cluster_id": "ext_sglang_01",
                "label": "SGLang FP4 disaggregated KV-cache serving engine cuts latency 38%",
                "trend_score": 84.0,
                "evidence_confidence": 0.92,
                "signal_count": 3,
                "platforms": ["github", "hacker_news"],
                "max_engagement_rate_per_hour": 145.0,
                "avg_velocity_z": 2.4,
                "top_terms": ["sglang", "fp4", "kv-cache", "disaggregated"],
                "sources": [
                    {
                        "platform": "github",
                        "source_name": "GitHub Velocity",
                        "title": "SGLang FP4 disaggregated serving",
                        "url": "https://github.com/sgl-project/sglang",
                        "published_at_utc": fresh_iso,
                        "score": 420.0,
                        "comments": 35.0,
                        "engagement_rate_per_hour": 145.0,
                    }
                ],
            },
            {
                "cluster_id": "ext_stale_02",
                "label": "Generic mainstream roundup already trending for 2 days",
                "trend_score": 81.0,
                "evidence_confidence": 0.85,
                "signal_count": 7,
                "platforms": ["hacker_news", "github", "lobsters"],
                "max_engagement_rate_per_hour": 60.0,
                "sources": [
                    {
                        "platform": "hacker_news",
                        "source_name": "TechCrunch",
                        "title": "Generic mainstream roundup",
                        "url": "https://techcrunch.com/weekly-ai-roundup",
                        "published_at_utc": stale_iso,
                        "score": 180.0,
                        "comments": 90.0,
                        "engagement_rate_per_hour": 60.0,
                    }
                ],
            },
        ],
        "output_2_database_viral_matches": {
            "has_viral_db_matches": "YES",
            "matched_count": 1,
            "matched_database_items": [
                {
                    "bot_name": "ai_software_stack",
                    "db_item_id": 101,
                    "composite_id": "ai_software_stack:101",
                    "title": "SGLang FP4 Disaggregated KV-Cache Engine Cuts MoE Decode Latency by 38%",
                    "url": "https://github.com/sgl-project/sglang/releases/v0.6",
                    "source": "GitHub Releases",
                    "domain": "Inference Serving",
                    "published_at": fresh_iso,
                    "db_relevance_score": 9.4,
                    "bottleneck_addressed": "Prefill-decode HBM bandwidth contention vs monolithic serving",
                    "specific_tech": "SGLang FP4 disaggregated KV-cache",
                    "why_it_matters": "Cuts decode latency 38% on NVIDIA H200 clusters without new silicon.",
                    "thesis": "Inference serving orchestration drives more $/token savings than raw FLOPS.",
                    "matched_cluster_id": "ext_sglang_01",
                    "matched_trend_label": "SGLang FP4 disaggregated KV-cache serving engine cuts latency 38%",
                    "matched_platforms": ["github", "hacker_news"],
                    "matched_trend_score": 84.0,
                    "combined_match_score": 86.5,
                    "match_utility_score": 85.2,
                    "information_gain": 1.0,
                    "corroboration_type": "cross_source",
                    "match_type": "direct",
                    "llm_verified": True,
                }
            ],
            "previral_standalone_picks": [
                {
                    "bot_name": "ai_hardware",
                    "db_item_id": 55,
                    "composite_id": "ai_hardware:55",
                    "title": "TSMC CoWoS-L 3.5x reticle interposer warpage creates 18% yield cliff vs CoWoS-S",
                    "url": "https://semiengineering.com/cowos-l-warpage-cliff",
                    "source": "Semiconductor Engineering",
                    "domain": "Advanced Packaging",
                    "published_at": fresh_iso,
                    "published_age_hours": 4.0,
                    "db_relevance_score": 9.3,
                    "specific_tech": "TSMC CoWoS-L 3.5x reticle interposer",
                    "bottleneck_addressed": "Thermomechanical interposer warpage yield cliff for $NVDA Blackwell",
                    "why_it_matters": "18% packaging yield drop tightens 2027 GPU supply and accelerates glass substrate CapEx.",
                    "thesis": "Packaging yield caps hyperscaler GPU ramp more than EUV wafer starts.",
                    "x_virality_score": 88.0,
                    "quant_previral_score": 82.0,
                    "blended_previral_score": 85.6,
                    "x_archetype": "supply_chain_alpha",
                    "target_cashtags": ["$TSM", "$NVDA"],
                    "convergence_count": 2,
                    "corpus_novelty": 0.91,
                },
                {
                    "bot_name": "frontier_deeptech",
                    "db_item_id": 77,
                    "composite_id": "frontier_deeptech:77",
                    "title": "Startup announces strategic partnership and webinar fireside chat",
                    "url": "https://example.com/pr-fluff-webinar",
                    "source": "TechCrunch",
                    "domain": "General",
                    "published_at": fresh_iso,
                    "published_age_hours": 4.0,
                    "db_relevance_score": 7.6,
                    "why_it_matters": "Excited to announce partnership and event recap.",
                    "x_virality_score": 68.0,
                    "blended_previral_score": 65.0,
                },
            ],
        },
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def test_full_end_to_end_pipeline_and_telegram_photo_delivery(tmp_path, monkeypatch) -> None:
    now = datetime.now(timezone.utc)
    report_path = str(tmp_path / "trend_report.json")
    _write_sample_trend_report(report_path, now)

    monkeypatch.setenv("ENABLE_TELEGRAM_NOTIFY", "true")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:TEST")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")
    monkeypatch.setenv("SEND_TELEGRAM_DOCUMENTS", "true")

    tg = _DummyTelegramSession()
    report, md = run_editorial_cycle(
        trend_report_path=report_path,
        state_db_path=str(tmp_path / "editorial.db"),
        output_json_path=str(tmp_path / "out_report.json"),
        output_md_path=str(tmp_path / "out_brief.md"),
        cards_dir=str(tmp_path / "cards"),
        llm_client=DualLLMClient(provider="none"),
        fetch_live_evidence=False,
        render_visual_cards=True,
        max_selected_per_cycle=2,
        telegram_session=tg,
        now_utc=now,
    )

    assert report.decision_status == "PUBLISH_READY"
    assert len(report.selected_packages) >= 1
    assert os.path.isfile(tmp_path / "out_report.json")
    assert os.path.isfile(tmp_path / "out_brief.md")
    assert "# X Editorial Engine" in md

    # Verify winning package has compliant copy + rendered PNG card uploaded to Telegram
    pkg = report.selected_packages[0]
    assert pkg.winning_draft.lint.passed is True
    assert os.path.isfile(pkg.visual_card_path)
    assert len(tg.messages) >= 1
    assert tg.messages[0]["parse_mode"] == "HTML"
    assert len(tg.photos) == len(report.selected_packages)
    assert len(tg.documents) == 2

    # PR fluff & stale mainstream roundup must be dropped
    dropped_urls = {d.candidate.url for d in report.dropped_decisions}
    assert "https://example.com/pr-fluff-webinar" in dropped_urls
    assert "https://techcrunch.com/weekly-ai-roundup" in dropped_urls


def test_trend_report_watcher_detects_sha_changes(tmp_path) -> None:
    report_path = str(tmp_path / "trend_report.json")
    store = EditorialStateStore(str(tmp_path / "state.db"))
    watcher = TrendReportWatcher(report_path, store)

    # File does not exist yet
    changed0, _ = watcher.check_and_mark_changed()
    assert changed0 is False

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write('{"v": 1}')

    changed1, sig1 = watcher.check_and_mark_changed()
    assert changed1 is True and sig1 is not None

    # Unchanged file -> no trigger
    changed2, _ = watcher.check_and_mark_changed()
    assert changed2 is False

    # Updated content -> triggers
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write('{"v": 2, "extra": true}')
    changed3, sig3 = watcher.check_and_mark_changed(force_inspect=True)
    assert changed3 is True and sig3 != sig1


def test_dual_llm_auth_circuit_breaker_and_gemini_header_failover() -> None:
    calls: list[tuple[str, dict[str, str]]] = []

    class FailoverSession:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int = 75) -> _DummyResp:
            calls.append((url, headers))
            if "openrouter.ai" in url:
                return _DummyResp(401, {"error": "invalid api key"})
            return _DummyResp(
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "hidden reasoning", "thought": True},
                                    {"text": '{"ok": true}'},
                                ]
                            }
                        }
                    ]
                },
            )

    client = DualLLMClient(
        provider="openrouter",
        fallback_provider="gemini",
        openrouter_api_key="expired_or_key",
        gemini_api_key="valid_gem_key",
        gemini_model="gemini-2.5-flash-lite",
        session=FailoverSession(),
        max_retries=1,
    )
    res1 = client.generate_json("sys", "usr")
    assert res1 == {"ok": True}
    # Second call must skip tripped OpenRouter circuit and hit Gemini directly
    res2 = client.generate_json("sys", "usr")
    assert res2 == {"ok": True}
    assert len(calls) == 3  # 1 failed OR + 2 Gemini (OR was NOT called a 2nd time!)
    gem_url, gem_headers = calls[1]
    assert "key=" not in gem_url
    assert gem_headers["x-goog-api-key"] == "valid_gem_key"
