"""Multi-Candidate Editorial Decision Gatekeeper.

Solves the core bottleneck after tech-trend-researcher:
"High scores from trend researcher could have many and not all of them are worth posting."

Applies 6 transparent, auditable gates:
1. Cooldown & Topic-Overlap Deduplication (against EditorialStateStore 72h memory)
2. Hard Evidence & Negative-Feedback Guard (kills PR fluff, thin stubs, weak self-echoes)
3. Arbitrage-Window Action Routing (blocks late/saturated trends from becoming root posts)
4. Optional Single-Batch LLM Managing Editor Tie-Breaker (0.55 Quant Phoenix + 0.45 LLM)
5. Portfolio Diversity Suppression (prevents 2 posts on the same cluster/ticker in one cycle)
6. AuthorDiversity Spacing & Daily Budget Guard + No-Post Discipline (at most 1 root/QT post
   per cycle; holds extra strong root candidates for the next spacing window rather than
   cannibalizing reach or forcing low-conviction posts)
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any

from src.llm_client import DualLLMClient
from src.models import CandidateItem, EditorialDecision, EvidenceBundle, PhoenixScoreBreakdown
from src.phoenix_scorer import score_candidate_phoenix
from src.state_store import EditorialStateStore

log = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "for", "of", "in", "on", "to", "with", "by",
        "is", "are", "was", "were", "from", "that", "this", "new", "how", "why",
        "what", "using", "into", "over", "more", "than", "about", "after", "its",
    }
)
_TOK_RE = re.compile(r"[a-z0-9][a-z0-9\-]{1,}")


def _topic_tokens(text: str) -> set[str]:
    return {t for t in _TOK_RE.findall((text or "").lower()) if len(t) >= 3 and t not in _STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _check_cooldown_conflict(
    candidate: CandidateItem,
    recent_history: list[dict[str, Any]],
) -> str | None:
    """Return a clear conflict reason if candidate duplicates a recently decided topic."""
    cand_tokens = _topic_tokens(f"{candidate.title} {candidate.specific_tech} {candidate.bottleneck_addressed}")
    for hist in recent_history:
        if hist.get("canonical_url") and hist["canonical_url"] == candidate.canonical_url:
            return f"Duplicate URL already selected ({hist.get('verdict')})"
        if candidate.cluster_id and hist.get("cluster_id") and hist["cluster_id"] == candidate.cluster_id:
            return f"Same external trend cluster ({candidate.cluster_id}) already covered"
        hist_tokens = _topic_tokens(str(hist.get("title") or ""))
        if _jaccard(cand_tokens, hist_tokens) >= 0.42:
            return f"Topic overlap with recently selected post: '{str(hist.get('title') or '')[:55]}'"
    return None


def arbitrate_candidates(
    candidates_with_evidence: list[tuple[CandidateItem, EvidenceBundle]],
    *,
    state_store: EditorialStateStore,
    llm_client: DualLLMClient | None = None,
    min_publish_score: float = 68.0,
    min_sniper_score: float = 60.0,
    max_selected_per_cycle: int = 2,
    max_root_per_cycle: int = 1,
    max_daily_root_posts: int = 3,
    min_post_spacing_hours: float = 4.0,
    breaking_override_score: float = 86.0,
    topic_cooldown_hours: int = 72,
    now_utc: datetime | None = None,
) -> tuple[list[EditorialDecision], list[EditorialDecision], list[EditorialDecision], str]:
    """Arbitrate all candidates into (selected, held, dropped, decision_status)."""
    now = now_utc or datetime.now(timezone.utc)
    if not candidates_with_evidence:
        return [], [], [], "NO_POST_WORTHY"

    recent_history = state_store.get_recent_selected(lookback_hours=topic_cooldown_hours, now_utc=now)
    posts_today = state_store.count_recent_posts(hours=24, now_utc=now)
    hours_since_last = state_store.hours_since_last_post(now_utc=now)
    arch_boosts = state_store.get_archetype_calibration_boosts()

    preliminary: list[tuple[CandidateItem, EvidenceBundle, PhoenixScoreBreakdown, list[str]]] = []
    dropped: list[EditorialDecision] = []

    # Gate 1 & 2: Cooldown dedup + Quantitative Phoenix Scoring + Hard Rejection Filters
    for cand, ev in candidates_with_evidence:
        phoenix = score_candidate_phoenix(
            cand,
            ev,
            posts_in_last_24h=posts_today,
            archetype_calibration_boosts=arch_boosts,
        )
        reject_reasons: list[str] = []

        conflict = _check_cooldown_conflict(cand, recent_history)
        if conflict:
            reject_reasons.append(conflict)

        if phoenix.recommended_action == "DROP":
            if phoenix.risk_flags:
                reject_reasons.extend(phoenix.risk_flags)
            else:
                reject_reasons.append(f"Below Phoenix viability bar ({phoenix.attention_score:.1f}/100)")

        if len(ev.metrics) == 0 and ev.evidence_richness_score < 22.0:
            reject_reasons.append("Insufficient concrete physical evidence (0 metrics, thin source)")

        if reject_reasons:
            dropped.append(
                EditorialDecision(
                    candidate=cand,
                    evidence=ev,
                    phoenix=phoenix,
                    verdict="DROP",
                    final_editorial_score=phoenix.attention_score,
                    rejection_reasons=list(dict.fromkeys(reject_reasons)),
                )
            )
            continue

        preliminary.append((cand, ev, phoenix, []))

    if not preliminary:
        dropped.sort(key=lambda d: d.final_editorial_score, reverse=True)
        return [], [], dropped, "NO_POST_WORTHY"

    # Sort shortlist by quantitative Phoenix attention score
    preliminary.sort(key=lambda row: (row[2].attention_score, row[1].evidence_richness_score), reverse=True)
    shortlist = preliminary[:8]
    overflow = preliminary[8:]

    for cand, ev, phoenix, _ in overflow:
        dropped.append(
            EditorialDecision(
                candidate=cand,
                evidence=ev,
                phoenix=phoenix,
                verdict="DROP",
                final_editorial_score=phoenix.attention_score,
                rejection_reasons=["Ranked outside top-8 editorial shortlist"],
            )
        )

    # Gate 4: Optional single-batch LLM Managing Editor Tie-Breaker
    llm_evals: dict[str, dict[str, Any]] = {}
    if llm_client is not None and llm_client.has_available_provider():
        llm_input = [
            {
                "candidate_id": cand.candidate_id,
                "track": cand.track,
                "title": cand.title,
                "source": cand.source,
                "age_hours": cand.age_hours,
                "arbitrage_window": ph.arbitrage_window,
                "phoenix_quant_score": ph.attention_score,
                "negative_risk": ph.negative_risk_score,
                "cashtags": ph.extracted_cashtags,
                "bottleneck": cand.bottleneck_addressed,
                "specific_tech": cand.specific_tech,
                "why_it_matters": cand.why_it_matters[:240],
                "extracted_metrics": [f"{m.value} ({m.context[:90]})" for m in ev.metrics[:4]],
                "has_primary_figure": bool(ev.figure_candidates),
                "comparison_pairs": ev.comparison_pairs[:2],
            }
            for cand, ev, ph, _ in shortlist
        ]
        llm_evals = llm_client.arbitrate_editorial_shortlist(llm_input, max_select=max_selected_per_cycle)

    # Blend Quant Phoenix + LLM Editorial Board
    evaluated: list[EditorialDecision] = []
    for cand, ev, phoenix, _ in shortlist:
        le = llm_evals.get(cand.candidate_id)
        llm_score: float | None = None
        llm_angle = ""
        verdict = phoenix.recommended_action
        reject_reasons: list[str] = []
        select_reasons: list[str] = list(phoenix.positive_drivers)

        if le is not None:
            llm_score = float(le["editorial_score"])
            llm_angle = str(le.get("sharpest_angle") or "")
            final_score = round(0.55 * phoenix.attention_score + 0.45 * llm_score, 1)
            llm_action = str(le.get("recommended_action") or "").upper()
            if not le.get("post_worthy", False) and llm_score < 62.0:
                verdict = "DROP"
                reject_reasons.append(le.get("reject_reason") or f"LLM Managing Editor rejected ({llm_score:.1f}/100)")
            elif llm_action in {"PUBLISH_ROOT", "QUOTE_TWEET", "SNIPER_REPLY", "DROP"}:
                if phoenix.arbitrage_window == "SATURATED_LATE" and llm_action == "PUBLISH_ROOT":
                    verdict = "SNIPER_REPLY"
                else:
                    verdict = llm_action
        else:
            final_score = phoenix.attention_score

        # Gate 6a: Threshold enforcement (No-Post Discipline)
        if verdict == "PUBLISH_ROOT" and final_score < min_publish_score:
            if final_score >= min_sniper_score and phoenix.arbitrage_window in {"RISING_WAVE", "CONTESTED_PEAK"}:
                verdict = "SNIPER_REPLY"
                select_reasons.append("Downgraded to Sniper Reply (below root bar, strong reply angle)")
            else:
                verdict = "DROP"
                reject_reasons.append(f"Final score {final_score:.1f} below PUBLISH_ROOT floor ({min_publish_score:.1f})")
        elif verdict in {"QUOTE_TWEET", "SNIPER_REPLY"} and final_score < min_sniper_score:
            verdict = "DROP"
            reject_reasons.append(f"Final score {final_score:.1f} below reply/QT floor ({min_sniper_score:.1f})")

        if verdict == "DROP":
            dropped.append(
                EditorialDecision(
                    candidate=cand,
                    evidence=ev,
                    phoenix=phoenix,
                    verdict="DROP",
                    final_editorial_score=final_score,
                    llm_editorial_score=llm_score,
                    llm_editorial_angle=llm_angle,
                    rejection_reasons=reject_reasons or ["Did not clear editorial conviction bar"],
                )
            )
        else:
            select_reasons.append(f"Window: {phoenix.arbitrage_window} | Archetype: {phoenix.archetype}")
            evaluated.append(
                EditorialDecision(
                    candidate=cand,
                    evidence=ev,
                    phoenix=phoenix,
                    verdict=verdict,
                    final_editorial_score=final_score,
                    llm_editorial_score=llm_score,
                    llm_editorial_angle=llm_angle,
                    selection_reasons=select_reasons[:5],
                )
            )

    evaluated.sort(key=lambda d: (d.final_editorial_score, d.evidence.evidence_richness_score), reverse=True)

    # Gate 5 & 6b: Portfolio Diversity + AuthorDiversity Spacing / Intra-Cycle Root Cap
    selected: list[EditorialDecision] = []
    held: list[EditorialDecision] = []
    selected_tokens: list[set[str]] = []
    selected_clusters: set[str] = set()
    selected_primary_tags: set[str] = set()
    selected_feed_posts = 0

    in_spacing_cooldown = hours_since_last is not None and hours_since_last < min_post_spacing_hours
    daily_budget_exhausted = posts_today >= max_daily_root_posts

    for dec in evaluated:
        cand = dec.candidate
        ctoks = _topic_tokens(f"{cand.title} {cand.specific_tech} {cand.bottleneck_addressed}")

        if cand.cluster_id and cand.cluster_id in selected_clusters:
            dec.verdict = "DROP"
            dec.rejection_reasons.append("Redundant cluster already represented by higher-ranked winner")
            dropped.append(dec)
            continue

        if any(_jaccard(ctoks, prev) >= 0.38 for prev in selected_tokens):
            dec.verdict = "DROP"
            dec.rejection_reasons.append("Semantic overlap with higher-ranked winner in this cycle")
            dropped.append(dec)
            continue

        primary_tag = dec.phoenix.extracted_cashtags[0] if dec.phoenix.extracted_cashtags else ""
        if primary_tag and primary_tag in selected_primary_tags and len(selected) >= 1:
            dec.verdict = "HOLD"
            dec.rejection_reasons.append(f"Held to diversify feed (another {primary_tag} post already selected)")
            held.append(dec)
            continue

        # AuthorDiversity protection for root / QT posts (sniper replies don't trigger feed author-diversity penalty)
        is_feed_post = dec.verdict in {"PUBLISH_ROOT", "QUOTE_TWEET"}
        if is_feed_post:
            if selected_feed_posts >= max_root_per_cycle:
                dec.verdict = "HOLD"
                dec.rejection_reasons.append(
                    f"Held for next +{min_post_spacing_hours:.0f}h window ({selected_feed_posts} root/QT post already selected this cycle — protects Phoenix AuthorDiversity)"
                )
                held.append(dec)
                continue
            if daily_budget_exhausted or in_spacing_cooldown:
                if dec.final_editorial_score >= breaking_override_score and not daily_budget_exhausted:
                    dec.selection_reasons.append(
                        f"Breaking override ({dec.final_editorial_score:.1f} >= {breaking_override_score:.1f}) bypassed spacing hold"
                    )
                else:
                    reason = (
                        f"Daily root-post budget full ({posts_today}/{max_daily_root_posts}) — protects Phoenix AuthorDiversity"
                        if daily_budget_exhausted
                        else f"Spacing cooldown active ({hours_since_last:.1f}h < {min_post_spacing_hours:.1f}h since last post)"
                    )
                    dec.verdict = "HOLD"
                    dec.rejection_reasons.append(reason)
                    held.append(dec)
                    continue

        if len(selected) >= max_selected_per_cycle:
            dec.verdict = "HOLD"
            dec.rejection_reasons.append(f"Queue cap reached (max {max_selected_per_cycle} per cycle)")
            held.append(dec)
            continue

        dec.rank = len(selected) + 1
        selected.append(dec)
        if is_feed_post:
            selected_feed_posts += 1
        selected_tokens.append(ctoks)
        if cand.cluster_id:
            selected_clusters.add(cand.cluster_id)
        if primary_tag:
            selected_primary_tags.add(primary_tag)

    dropped.sort(key=lambda d: d.final_editorial_score, reverse=True)
    held.sort(key=lambda d: d.final_editorial_score, reverse=True)

    if any(d.verdict in {"PUBLISH_ROOT", "QUOTE_TWEET"} for d in selected):
        status = "PUBLISH_READY"
    elif selected:
        status = "SNIPER_ONLY"
    elif held:
        status = "HOLD_SPACING"
    else:
        status = "NO_POST_WORTHY"

    log.info(
        "Editorial Gate verdict: %s (selected=%d, held=%d, dropped=%d, posts_today=%d).",
        status,
        len(selected),
        len(held),
        len(dropped),
        posts_today,
    )
    return selected, held, dropped, status
