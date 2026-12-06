"""Load and normalize all 3 candidate pools from tech-trend-researcher's trend_report.json.

Pools ingested:
1. `output_2_database_viral_matches.previral_standalone_picks` (Track 2B: First-Mover Pre-Viral)
2. `output_2_database_viral_matches.matched_database_items` (Track 2A: Trend-Jacking Matches)
3. `output_1_external_trends` (Output 1: Live External Momentum Waves)

Cross-track intelligence fusion:
- When a Track 2A match links to an Output 1 cluster (`matched_cluster_id`), it inherits
  the cluster's `evidence_confidence`, `signal_count`, `max_engagement_rate_per_hour`,
  `avg_velocity_z`, and external `sources`, while suppressing redundant duplicate entries
  of the same canonical URL.
"""

from __future__ import annotations

import email.utils
import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from src.models import CandidateItem

log = logging.getLogger(__name__)

TRACKING_PARAMS = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "ref",
        "source",
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
    }
)


def canonicalize_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    clean_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_PARAMS
    ]
    return urlunsplit(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path.rstrip("/") or "/",
            urlencode(clean_query),
            "",
        )
    )


def parse_dt_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"none", "null", "n/a", "unknown", "-"}:
        return None
    iso_cand = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        dt = datetime.fromisoformat(iso_cand)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt is not None:
            return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError, IndexError, OverflowError):
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _compute_age_hours(published_at: str | None, now_utc: datetime) -> float | None:
    dt = parse_dt_utc(published_at)
    if dt is None:
        return None
    return round(max(0.0, (now_utc - dt).total_seconds() / 3600.0), 2)


def _make_cid(prefix: str, key: str) -> str:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def load_trend_report_file(report_path: str) -> dict[str, Any]:
    if not report_path or not os.path.isfile(report_path):
        raise FileNotFoundError(f"Trend report JSON not found at: {report_path}")
    with open(report_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError("Trend report JSON root must be an object.")
    return payload


def extract_candidates_from_report(
    payload: dict[str, Any],
    now_utc: datetime | None = None,
) -> tuple[list[CandidateItem], str]:
    """Parse tech-trend-researcher JSON payload into unified, cross-enriched CandidateItems."""
    now = now_utc or datetime.now(timezone.utc)
    report_gen_at = str(payload.get("generated_at_utc") or now.isoformat())

    out1: list[dict[str, Any]] = list(payload.get("output_1_external_trends") or [])
    out2: dict[str, Any] = dict(payload.get("output_2_database_viral_matches") or {})
    track_2a: list[dict[str, Any]] = list(out2.get("matched_database_items") or [])
    track_2b: list[dict[str, Any]] = list(out2.get("previral_standalone_picks") or [])

    clusters_by_id: dict[str, dict[str, Any]] = {
        str(c.get("cluster_id") or ""): c for c in out1 if isinstance(c, dict) and c.get("cluster_id")
    }

    candidates: list[CandidateItem] = []
    seen_canonical_urls: set[str] = set()
    covered_cluster_ids: set[str] = set()

    # 1. Track 2B: Pre-Viral Standalone Picks (highest first-mover asymmetry)
    for raw in track_2b:
        if not isinstance(raw, dict):
            continue
        url = str(raw.get("url") or "").strip()
        canon = canonicalize_url(url)
        title = str(raw.get("title") or "").strip()
        if not title or not canon or canon in seen_canonical_urls:
            continue
        seen_canonical_urls.add(canon)

        age_h = raw.get("published_age_hours")
        if not isinstance(age_h, (int, float)):
            age_h = _compute_age_hours(raw.get("published_at"), now)

        blended = float(raw.get("blended_previral_score") or raw.get("x_virality_score") or 0.0)
        candidates.append(
            CandidateItem(
                candidate_id=_make_cid("t2b", f"{raw.get('composite_id') or canon}"),
                track="track_2b_previral",
                title=title,
                url=url,
                canonical_url=canon,
                source=str(raw.get("source") or raw.get("bot_name") or "unknown").strip(),
                domain=str(raw.get("domain") or "").strip(),
                bot_name=str(raw.get("bot_name") or "").strip(),
                composite_id=str(raw.get("composite_id") or "").strip(),
                published_at_utc=str(raw.get("published_at") or "").strip(),
                age_hours=round(float(age_h), 2) if age_h is not None else None,
                upstream_primary_score=round(blended, 1),
                db_relevance_score=float(raw.get("db_relevance_score") or 0.0),
                evidence_confidence=0.82,
                corroboration_type="previral",
                match_type="standalone",
                specific_tech=str(raw.get("specific_tech") or "").strip(),
                bottleneck_addressed=str(raw.get("bottleneck_addressed") or "").strip(),
                why_it_matters=str(raw.get("why_it_matters") or "").strip(),
                thesis=str(raw.get("thesis") or "").strip(),
                upstream_x_hook=str(raw.get("x_hook") or "").strip(),
                upstream_sniper_reply=str(raw.get("sniper_reply_angle") or "").strip(),
                upstream_reply_prompt=str(raw.get("reply_prompt") or "").strip(),
                upstream_visual_idea=str(raw.get("visual_idea") or "").strip(),
                upstream_archetype=str(raw.get("x_archetype") or "").strip(),
                upstream_cashtags=[str(t).strip() for t in (raw.get("target_cashtags") or []) if str(t).strip()],
                upstream_recommended_format=str(raw.get("recommended_format") or "").strip(),
                convergence_count=int(raw.get("convergence_count") or 1),
                corpus_novelty=float(raw.get("corpus_novelty") if raw.get("corpus_novelty") is not None else 0.75),
                adjacent_external_trend=str(raw.get("adjacent_external_trend") or "").strip(),
                virality_drivers=[str(d).strip() for d in (raw.get("virality_drivers") or []) if str(d).strip()],
            )
        )

    # 2. Track 2A: Trend-Jacking DB Matches (fused with parent Output 1 cluster telemetry)
    for raw in track_2a:
        if not isinstance(raw, dict):
            continue
        if raw.get("llm_verified") is False:
            continue
        url = str(raw.get("url") or "").strip()
        canon = canonicalize_url(url)
        title = str(raw.get("title") or "").strip()
        if not title or not canon or canon in seen_canonical_urls:
            continue
        seen_canonical_urls.add(canon)

        cid = str(raw.get("matched_cluster_id") or "").strip()
        parent_cluster = clusters_by_id.get(cid) or {}
        if cid:
            covered_cluster_ids.add(cid)

        platforms = [str(p).strip() for p in (raw.get("matched_platforms") or parent_cluster.get("platforms") or []) if p]
        trend_score = float(raw.get("matched_trend_score") or parent_cluster.get("trend_score") or 0.0)
        util_score = float(raw.get("match_utility_score") or raw.get("combined_match_score") or 0.0)
        ev_conf = float(parent_cluster.get("evidence_confidence") if parent_cluster.get("evidence_confidence") is not None else 0.78)
        sig_count = int(parent_cluster.get("signal_count") or max(1, len(platforms)))
        max_rate = float(parent_cluster.get("max_engagement_rate_per_hour") or 0.0)
        avg_z = parent_cluster.get("avg_velocity_z")
        ext_sources = list(parent_cluster.get("sources") or [])

        pub_str = str(raw.get("published_at") or "").strip()
        age_h = _compute_age_hours(pub_str, now)
        if age_h is None and ext_sources:
            age_h = _compute_age_hours(ext_sources[0].get("published_at_utc"), now)

        candidates.append(
            CandidateItem(
                candidate_id=_make_cid("t2a", f"{raw.get('composite_id') or canon}:{cid}"),
                track="track_2a_match",
                title=title,
                url=url,
                canonical_url=canon,
                source=str(raw.get("source") or raw.get("bot_name") or "unknown").strip(),
                domain=str(raw.get("domain") or "").strip(),
                bot_name=str(raw.get("bot_name") or "").strip(),
                composite_id=str(raw.get("composite_id") or "").strip(),
                published_at_utc=pub_str,
                age_hours=age_h,
                upstream_primary_score=round(util_score, 1),
                db_relevance_score=float(raw.get("db_relevance_score") or 0.0),
                trend_score=round(trend_score, 1),
                evidence_confidence=round(ev_conf, 3),
                match_utility_score=round(util_score, 1),
                information_gain=float(raw.get("information_gain") if raw.get("information_gain") is not None else 1.0),
                corroboration_type=str(raw.get("corroboration_type") or "cross_source").strip(),
                match_type=str(raw.get("match_type") or "direct").strip(),
                cluster_id=cid,
                matched_trend_label=str(raw.get("matched_trend_label") or parent_cluster.get("label") or "").strip(),
                platforms=platforms,
                signal_count=sig_count,
                max_engagement_rate_per_hour=round(max_rate, 2),
                avg_velocity_z=float(avg_z) if isinstance(avg_z, (int, float)) else None,
                top_terms=[str(t) for t in (raw.get("shared_terms") or parent_cluster.get("top_terms") or [])][:10],
                external_sources=ext_sources[:6],
                specific_tech=str(raw.get("specific_tech") or "").strip(),
                bottleneck_addressed=str(raw.get("bottleneck_addressed") or "").strip(),
                why_it_matters=str(raw.get("why_it_matters") or "").strip(),
                thesis=str(raw.get("thesis") or "").strip(),
                llm_rationale=str(raw.get("llm_rationale") or "").strip(),
                upstream_x_hook=str(raw.get("llm_x_hook") or "").strip(),
                upstream_sniper_reply=str(raw.get("llm_sniper_reply_angle") or "").strip(),
                upstream_reply_prompt=str(raw.get("llm_reply_prompt") or "").strip(),
                upstream_visual_idea=str(raw.get("llm_visual_idea") or "").strip(),
            )
        )

    # 3. Output 1: Standalone External Trends (only clusters not already represented by a stronger Track 2A match)
    for raw in out1:
        if not isinstance(raw, dict):
            continue
        cid = str(raw.get("cluster_id") or "").strip()
        if cid and cid in covered_cluster_ids:
            continue
        sources = list(raw.get("sources") or [])
        lead_src = sources[0] if sources and isinstance(sources[0], dict) else {}
        url = str(lead_src.get("url") or "").strip()
        canon = canonicalize_url(url)
        label = str(raw.get("label") or lead_src.get("title") or "").strip()
        if not label or not canon or canon in seen_canonical_urls:
            continue
        seen_canonical_urls.add(canon)

        llm_an = raw.get("llm_analysis") if isinstance(raw.get("llm_analysis"), dict) else {}
        pub_str = str(lead_src.get("published_at_utc") or "").strip()
        age_h = _compute_age_hours(pub_str, now)

        candidates.append(
            CandidateItem(
                candidate_id=_make_cid("o1", cid or canon),
                track="output_1_external",
                title=label,
                url=url,
                canonical_url=canon,
                source=str(lead_src.get("source_name") or lead_src.get("platform") or "external").strip(),
                domain="",
                published_at_utc=pub_str,
                age_hours=age_h,
                upstream_primary_score=round(float(raw.get("trend_score") or 0.0), 1),
                trend_score=round(float(raw.get("trend_score") or 0.0), 1),
                evidence_confidence=float(raw.get("evidence_confidence") if raw.get("evidence_confidence") is not None else 0.7),
                corroboration_type="external_only",
                match_type="standalone",
                cluster_id=cid,
                matched_trend_label=label,
                platforms=[str(p).strip() for p in (raw.get("platforms") or []) if p],
                signal_count=int(raw.get("signal_count") or len(sources) or 1),
                max_engagement_rate_per_hour=float(raw.get("max_engagement_rate_per_hour") or 0.0),
                avg_velocity_z=(
                    float(raw["avg_velocity_z"])
                    if isinstance(raw.get("avg_velocity_z"), (int, float))
                    else None
                ),
                top_terms=[str(t) for t in (raw.get("top_terms") or [])][:10],
                external_sources=sources[:6],
                why_it_matters=str(llm_an.get("summary") or "").strip(),
                bottleneck_addressed=str(llm_an.get("core_debate") or "").strip(),
            )
        )

    log.info(
        "Normalized %d unique candidates from trend_report.json (Track 2B=%d, Track 2A=%d, Output 1=%d).",
        len(candidates),
        sum(1 for c in candidates if c.track == "track_2b_previral"),
        sum(1 for c in candidates if c.track == "track_2a_match"),
        sum(1 for c in candidates if c.track == "output_1_external"),
    )
    return candidates, report_gen_at
