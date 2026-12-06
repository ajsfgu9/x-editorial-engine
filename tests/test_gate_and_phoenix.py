"""Unit tests for 2026 Phoenix scoring, arbitrage windows, cooldowns, AuthorDiversity spacing, and No-Post discipline."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src.editorial_gate import arbitrate_candidates
from src.evidence_harvester import harvest_evidence_for_candidate
from src.models import CandidateItem
from src.phoenix_scorer import compute_author_diversity_multiplier, score_candidate_phoenix
from src.state_store import EditorialStateStore


def _make_strong_previral_candidate() -> CandidateItem:
    return CandidateItem(
        candidate_id="t2b_cowos",
        track="track_2b_previral",
        title="TSMC CoWoS-L 3.5x reticle interposer warpage cuts 2027 Blackwell Ultra yield by 18%",
        url="https://semiengineering.com/cowos-l-warpage-yield-cliff",
        canonical_url="https://semiengineering.com/cowos-l-warpage-yield-cliff",
        source="Semiconductor Engineering",
        domain="Advanced Packaging",
        bot_name="ai_hardware",
        age_hours=5.0,
        upstream_primary_score=88.0,
        db_relevance_score=9.4,
        evidence_confidence=0.90,
        corroboration_type="previral",
        specific_tech="TSMC CoWoS-L 3.5x reticle interposer",
        bottleneck_addressed="Thermomechanical warpage creating an 18% packaging yield cliff vs CoWoS-S",
        why_it_matters="Interposer warpage caps NVIDIA Blackwell GPU supply by 18% and shifts capex toward glass core substrates.",
        thesis="Packaging yield rather than wafer lithography is the binding margin constraint for $TSM and $NVDA.",
        convergence_count=2,
        corpus_novelty=0.92,
    )


def _make_pr_fluff_candidate() -> CandidateItem:
    return CandidateItem(
        candidate_id="t2b_pr",
        track="track_2b_previral",
        title="Acme Cloud announces strategic partnership and joins board webinar panel",
        url="https://example.com/acme-partnership-webinar",
        canonical_url="https://example.com/acme-partnership-webinar",
        source="TechCrunch",
        domain="Enterprise",
        age_hours=6.0,
        upstream_primary_score=74.0,
        db_relevance_score=7.5,
        why_it_matters="Company is excited to announce a fireside chat and strategic partnership.",
    )


def _make_saturated_late_candidate() -> CandidateItem:
    return CandidateItem(
        candidate_id="o1_sat",
        track="output_1_external",
        title="OpenAI releases minor SDK update after 40 hours of discussion across HN, GitHub, and Reddit",
        url="https://techcrunch.com/openai-sdk-roundup",
        canonical_url="https://techcrunch.com/openai-sdk-roundup",
        source="TechCrunch",
        age_hours=42.0,
        upstream_primary_score=85.0,
        trend_score=85.0,
        evidence_confidence=0.88,
        platforms=["hacker_news", "github", "reddit"],
        signal_count=8,
        why_it_matters="Broad mainstream coverage already digested across social platforms.",
    )


def test_phoenix_scorer_favors_hard_metric_bottleneck_over_pr_fluff() -> None:
    strong = _make_strong_previral_candidate()
    fluff = _make_pr_fluff_candidate()

    ev_strong = harvest_evidence_for_candidate(strong, fetch_live=False)
    ev_fluff = harvest_evidence_for_candidate(fluff, fetch_live=False)

    ph_strong = score_candidate_phoenix(strong, ev_strong)
    ph_fluff = score_candidate_phoenix(fluff, ev_fluff)

    assert ph_strong.arbitrage_window == "FIRST_MOVER"
    assert ph_strong.recommended_action == "PUBLISH_ROOT"
    assert ph_strong.attention_score >= 70.0
    assert "$TSM" in ph_strong.extracted_cashtags and "$NVDA" in ph_strong.extracted_cashtags

    assert ph_fluff.recommended_action == "DROP"
    assert ph_fluff.negative_risk_score > ph_strong.negative_risk_score
    assert any("PR fluff" in f for f in ph_fluff.risk_flags)


def test_author_diversity_multiplier_decays_exponentially() -> None:
    m0 = compute_author_diversity_multiplier(0)
    m1 = compute_author_diversity_multiplier(1)
    m2 = compute_author_diversity_multiplier(2)
    assert m0 == 1.0
    assert 0.25 < m2 < m1 < m0


def test_editorial_gate_drops_fluff_and_saturated_selects_only_true_winner(tmp_path) -> None:
    store = EditorialStateStore(str(tmp_path / "state.db"))
    items = [
        _make_strong_previral_candidate(),
        _make_pr_fluff_candidate(),
        _make_saturated_late_candidate(),
    ]
    bundled = [(c, harvest_evidence_for_candidate(c, fetch_live=False)) for c in items]

    selected, held, dropped, status = arbitrate_candidates(
        bundled,
        state_store=store,
        llm_client=None,
        min_publish_score=68.0,
    )

    assert status == "PUBLISH_READY"
    assert len(selected) == 1
    assert selected[0].candidate.candidate_id == "t2b_cowos"
    assert selected[0].verdict == "PUBLISH_ROOT"
    assert len(dropped) == 2
    assert all(d.rejection_reasons for d in dropped)


def test_spacing_hold_and_cooldown_dedup(tmp_path) -> None:
    store = EditorialStateStore(str(tmp_path / "state.db"))
    now = datetime.now(timezone.utc)

    # Simulate a root post decided 1.5 hours ago (inside 4h AuthorDiversity spacing window)
    store.record_selected_decision(
        candidate_id="prev_1",
        canonical_url="https://example.com/other-story",
        cluster_id="ext_other",
        title="Unrelated quantum error correction paper",
        domain="Quantum",
        archetype="benchmark_shock",
        cashtags=["$IONQ"],
        entities=["ionq"],
        verdict="PUBLISH_ROOT",
        editorial_score=76.0,
        phoenix_score=76.0,
        decided_at_utc=(now - timedelta(hours=1.5)).isoformat(),
    )

    strong = _make_strong_previral_candidate()
    ev = harvest_evidence_for_candidate(strong, fetch_live=False)

    # With breaking_override_score=99.0, spacing guard must HOLD instead of cannibalizing reach
    selected, held, dropped, status = arbitrate_candidates(
        [(strong, ev)],
        state_store=store,
        llm_client=None,
        min_publish_score=65.0,
        min_post_spacing_hours=4.0,
        breaking_override_score=99.0,
        now_utc=now,
    )
    assert status == "HOLD_SPACING"
    assert len(selected) == 0
    assert len(held) == 1
    assert "Spacing cooldown" in held[0].rejection_reasons[0]

    # Now record the same URL as already decided -> cooldown must DROP it as duplicate
    store.record_selected_decision(
        candidate_id=strong.candidate_id,
        canonical_url=strong.canonical_url,
        cluster_id="",
        title=strong.title,
        domain=strong.domain,
        archetype="supply_chain_alpha",
        cashtags=["$TSM"],
        entities=["tsmc"],
        verdict="PUBLISH_ROOT",
        editorial_score=80.0,
        phoenix_score=80.0,
        decided_at_utc=(now - timedelta(hours=6.0)).isoformat(),
    )
    selected2, held2, dropped2, status2 = arbitrate_candidates(
        [(strong, ev)],
        state_store=store,
        llm_client=None,
        now_utc=now,
    )
    assert status2 == "NO_POST_WORTHY"
    assert len(dropped2) == 1
    assert "Duplicate URL" in dropped2[0].rejection_reasons[0]
