"""Unit tests for X weighted char counting, deterministic linter, LLM auto-repair loop, and Pillow visual cards."""

from __future__ import annotations

import json
import os
from typing import Any

from PIL import Image

from src.evidence_harvester import harvest_evidence_for_candidate
from src.llm_client import DualLLMClient
from src.models import CandidateItem, EditorialDecision, ThreadPost
from src.phoenix_scorer import score_candidate_phoenix
from src.post_architect import architect_editorial_package, build_physical_payload_plan
from src.post_linter import lint_draft, x_weighted_length
from src.visual_card import CARD_HEIGHT, CARD_WIDTH, render_visual_card_png


class _DummyResp:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        return self._payload


def _make_sample_decision() -> EditorialDecision:
    cand = CandidateItem(
        candidate_id="t2a_sglang",
        track="track_2a_match",
        title="SGLang FP4 disaggregated KV-cache serving cuts MoE decode latency by 38% on H200",
        url="https://github.com/sgl-project/sglang/releases/v0.6",
        canonical_url="https://github.com/sgl-project/sglang/releases/v0.6",
        source="GitHub Releases",
        domain="Inference Serving",
        age_hours=4.0,
        upstream_primary_score=86.0,
        db_relevance_score=9.3,
        trend_score=82.0,
        evidence_confidence=0.91,
        platforms=["github", "hacker_news"],
        specific_tech="SGLang FP4 disaggregated KV-cache",
        bottleneck_addressed="Prefill-decode interference and HBM bandwidth saturation vs monolithic serving",
        why_it_matters="Separating prefill and decode nodes cuts latency 38% and raises tok/s per $NVDA GPU.",
        thesis="Serving software unlocks 38% more throughput without waiting for next-gen silicon.",
    )
    ev = harvest_evidence_for_candidate(cand, fetch_live=False)
    ph = score_candidate_phoenix(cand, ev)
    return EditorialDecision(
        candidate=cand,
        evidence=ev,
        phoenix=ph,
        verdict="PUBLISH_ROOT",
        final_editorial_score=82.0,
    )


def test_x_weighted_length_counts_urls_and_wide_chars_accurately() -> None:
    assert x_weighted_length("hello world") == 11
    # Any URL regardless of string length counts as 23 chars on X
    assert x_weighted_length("Source: https://example.com/very/long/path/with/many/segments") == 8 + 23
    # CJK and emoji count as weight 2 each
    assert x_weighted_length("芯片🚀") == 6


def test_linter_catches_root_url_slop_hashtags_cashtag_stuffing_and_overlength() -> None:
    dec = _make_sample_decision()
    plan = build_physical_payload_plan(dec, max_weighted_chars=280)

    bad_post = ThreadPost(
        index=1,
        role="root_hook",
        text=(
            "Most people are watching GPUs, not serving! Check https://github.com/sgl-project/sglang "
            "$NVDA $AMD $INTC #AI #Tech " + ("verylongpaddingword " * 14)
        ),
    )
    res = lint_draft([bad_post], "", plan, dec.evidence, dec.candidate.combined_text())
    assert res.passed is False
    err_joined = " ".join(res.hard_errors)
    assert "exceeds X weighted limit" in err_joined
    assert "external URL" in err_joined
    assert "hashtag" in err_joined
    assert "cashtag" in err_joined
    assert "cliche_most_people" in err_joined
    assert "reply_1_source_receipt" in err_joined


def test_architect_auto_repairs_noncompliant_llm_draft_and_renders_png(tmp_path) -> None:
    dec = _make_sample_decision()
    calls = {"count": 0}

    class RepairTestLLMSession:
        def post(self, url: str, headers: dict[str, str], json_body: dict[str, Any] | None = None, **kwargs: Any) -> _DummyResp:
            calls["count"] += 1
            body = kwargs.get("json") or json_body or {}
            usr = body["messages"][1]["content"]
            if "HARD LINT ERRORS TO FIX" in usr:
                # Surgical repair fixes the URL & slop violation cleanly
                repaired = {
                    "posts": [
                        {
                            "index": 1,
                            "role": "root_hook",
                            "text": (
                                "$NVDA serving math just shifted: SGLang FP4 disaggregated KV-cache cuts MoE decode "
                                "latency by 38% without new silicon.\n\n"
                                "Separating prefill from decode removes HBM contention.\n\n"
                                "Do software kernels beat 2027 hardware upgrades on $/token?"
                            ),
                            "attach_visual": True,
                        }
                    ],
                    "reply_1_source_receipt": "Release notes & benchmarks: https://github.com/sgl-project/sglang/releases/v0.6",
                }
                return _DummyResp(200, {"choices": [{"message": {"content": json.dumps(repaired)}}]})

            # Initial draft intentionally has a hard violation in Variant A (root URL + slop)
            initial = {
                "variant_a_quant_shock": [
                    {
                        "index": 1,
                        "role": "root_hook",
                        "text": "Most people are watching GPUs. SGLang cuts latency 38%: https://github.com/sgl-project/sglang/releases/v0.6",
                        "attach_visual": True,
                    }
                ],
                "variant_b_contrarian_bottleneck": [
                    {
                        "index": 1,
                        "role": "root_hook",
                        "text": (
                            "HBM bandwidth isn't only a hardware problem.\n\n"
                            "SGLang FP4 disaggregated KV-cache cuts $NVDA MoE decode latency 38% by splitting prefill "
                            "and decode nodes.\n\n"
                            "Is serving orchestration now worth more than a node shrink?"
                        ),
                        "attach_visual": True,
                    }
                ],
                "reply_1_source_receipt": "Full release notes: https://github.com/sgl-project/sglang/releases/v0.6",
                "visual_card_spec": {
                    "kicker": "INFERENCE SERVING SHIFT",
                    "headline": "SGLang FP4 Disaggregated KV-Cache Cuts Decode Latency 38%",
                    "kpi_boxes": [
                        {"label": "DECODE LATENCY", "value": "-38%", "note": "On H200 MoE serving"},
                        {"label": "PRECISION", "value": "FP4", "note": "KV-cache disaggregated"},
                    ],
                    "comparison_rows": [
                        {"dimension": "Architecture", "baseline": "Monolithic prefill+decode", "shift": "Disaggregated nodes"},
                        {"dimension": "Bottleneck", "baseline": "HBM contention", "shift": "38% lower decode latency"},
                    ],
                    "bottom_takeaway": "Software serving architecture unlocks major $/token gains on existing GPUs.",
                },
                "first_2h_playbook": [
                    "Post with 1200x675 card attached and zero root URL.",
                    "Drop GitHub release URL in Reply #1.",
                ],
            }
            return _DummyResp(200, {"choices": [{"message": {"content": json.dumps(initial)}}]})

    llm = DualLLMClient(
        provider="openrouter",
        fallback_provider="",
        openrouter_api_key="test_key",
        session=RepairTestLLMSession(),
        max_retries=1,
    )

    pkg = architect_editorial_package(dec, llm_client=llm, max_weighted_chars=280)
    assert pkg.generation_mode == "llm"
    assert pkg.winning_draft.lint.passed is True
    assert all(p.weighted_chars <= 280 for p in pkg.winning_draft.posts)
    assert "http" not in pkg.winning_draft.posts[0].text
    assert "https://github.com/sgl-project/sglang/releases/v0.6" in pkg.winning_draft.reply_1_source_receipt
    assert calls["count"] >= 2  # Initial draft + surgical repair pass on Variant A

    # Verify Pillow visual card renders valid 1200x675 PNG
    out_png = str(tmp_path / "test_card.png")
    rendered = render_visual_card_png(pkg.visual_card_spec, out_png, archetype=pkg.physical_plan.archetype)
    assert os.path.isfile(rendered)
    with Image.open(rendered) as im:
        assert im.size == (CARD_WIDTH, CARD_HEIGHT)
        assert im.format == "PNG"
