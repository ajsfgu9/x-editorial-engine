"""Reverse-Engineered 2026 X Phoenix Attention Model & Arbitrage Window Classifier.

Calibrated directly to X's open-sourced Phoenix ranking architecture
(`xai-org/x-algorithm`, `home-mixer/params/param.rs`):
- Positive action weights:
    share_via_copy_link     = +20.0
    reply_engaged_by_author = +20.0  (mutual-follow / author-engaged reply chain)
    reply                   =  +5.0
    quote                   =  +5.0
    share_via_dm            =  +5.0
    follow_author           =  +4.0
    share                   =  +2.0
    repost                  =  +1.0
    favorite                =  +0.708
    click_dwell             =  +0.40
    dwell_per_sec           =  +0.05 (capped contribution)
- Negative action weights:
    not_interested          = -53.07
    mute_author             = -58.80
    block_author            = -74.00
- Author Diversity Scorer:
    mult(k) = (1 - 0.25) * (0.65 ** k) + 0.25
  for the k-th original post from the same author inside a rolling 24h window.
"""

from __future__ import annotations

import math
import re

from src.models import CandidateItem, EvidenceBundle, PhoenixScoreBreakdown

PHOENIX_WEIGHTS: dict[str, float] = {
    "share_via_copy_link": 20.0,
    "reply_engaged_by_author": 20.0,
    "reply": 5.0,
    "quote": 5.0,
    "share_via_dm": 5.0,
    "follow_author": 4.0,
    "share": 2.0,
    "repost": 1.0,
    "favorite": 0.708,
    "click_dwell": 0.40,
    "not_interested": -53.07,
    "mute_author": -58.80,
}

# High-liquidity X cashtag anchors (FinTwit + Semiconductor/AI crossover)
ENTITY_TO_CASHTAG: dict[str, str] = {
    "nvidia": "$NVDA",
    "blackwell": "$NVDA",
    "rubin": "$NVDA",
    "cuda": "$NVDA",
    "nvlink": "$NVDA",
    "tsmc": "$TSM",
    "cowos": "$TSM",
    "cowos-l": "$TSM",
    "cowos-s": "$TSM",
    "a16": "$TSM",
    "asml": "$ASML",
    "high-na": "$ASML",
    "euv": "$ASML",
    "amd": "$AMD",
    "mi350": "$AMD",
    "mi400": "$AMD",
    "broadcom": "$AVGO",
    "micron": "$MU",
    "hbm4": "$MU",
    "hbm3e": "$MU",
    "intel": "$INTC",
    "18a": "$INTC",
    "google": "$GOOG",
    "alphabet": "$GOOG",
    "deepmind": "$GOOG",
    "tpu": "$GOOG",
    "meta": "$META",
    "microsoft": "$MSFT",
    "amazon": "$AMZN",
    "aws": "$AMZN",
    "trainium": "$AMZN",
    "apple": "$AAPL",
    "tesla": "$TSLA",
    "optimus": "$TSLA",
    "arm": "$ARM",
    "qualcomm": "$QCOM",
    "marvell": "$MRVL",
    "astera": "$ALAB",
    "lumentum": "$LITE",
    "coherent": "$COHR",
    "sandisk": "$SNDK",
    "synopsys": "$SNPS",
    "cadence": "$CDNS",
    "applied materials": "$AMAT",
    "lam research": "$LRCX",
    "bloom energy": "$BE",
    "nebius": "$NBIS",
    "ionq": "$IONQ",
    "rigetti": "$RGTI",
    "oklo": "$OKLO",
    "constellation": "$CEG",
    "cf industries": "$CF",
}

FLAGSHIP_PRIVATE_ENTITIES: tuple[str, ...] = (
    "openai",
    "anthropic",
    "claude",
    "deepseek",
    "xai",
    "grok",
    "spacex",
    "sk hynix",
    "kioxia",
    "samsung",
    "huawei",
    "ascend",
    "smic",
    "cerebras",
    "groq",
    "tenstorrent",
    "sglang",
    "vllm",
    "triton",
    "pytorch",
    "quantinuum",
    "psiquantum",
    "helion",
    "commonwealth fusion",
    "figure ai",
    "unitree",
    "crispr",
)

POLARITY_RE = re.compile(
    r"\b(?:"
    r"bottleneck|warpage|yield|cliff|shortage|ceiling|limit|limits|scrap|defect"
    r"|vs\.?|versus|replaces?|obsoletes?|beats?|outperforms?|surpass(?:es)?|kills?"
    r"|cheaper|faster|cuts?|halves?|doubles?|triples?|slashe?s|shrinks?"
    r"|latency|thermal|power wall|memory wall|bandwidth|margin|capex|squeeze"
    r"|ban|tariff|export control|sanction|disaggregated|collapse|failure|delay"
    r"|myth|wrong|misconception|overhyped|underrated|contrarian|trade-?off|breakthrough"
    r")\b",
    re.IGNORECASE,
)

PR_FLUFF_RE = re.compile(
    r"\b(?:"
    r"announces partnership|strategic partnership|joins board|board of directors"
    r"|names new|appoints|appointed as|webinar|podcast|fireside chat|panel discussion"
    r"|wins award|named a leader|magic quadrant|booth at|exhibit at|sponsor(?:ing|s)?"
    r"|press release|opens new office|ribbon cutting|hiring spree|career fair"
    r"|quarterly newsletter|weekly roundup|event recap|proud to announce|excited to announce"
    r")\b",
    re.IGNORECASE,
)

PRIMARY_HIGH_ASYM_SOURCES: tuple[str, ...] = (
    "arxiv",
    "biorxiv",
    "medrxiv",
    "github",
    "huggingface",
    "hugging face",
    "nature",
    "science",
    "ieee",
    "acm",
    "openreview",
)

SPECIALIST_TRADE_SOURCES: tuple[str, ...] = (
    "semiconductor engineering",
    "semiengineering",
    "semianalysis",
    "servethehome",
    "chips and cheese",
    "trendforce",
    "digitimes",
    "eetimes",
    "nextplatform",
    "next platform",
    "hpcwire",
    "world nuclear",
    "quantum insider",
    "fierce biotech",
    "endpoints news",
    "therobotreport",
)

SATURATED_MAINSTREAM_SOURCES: tuple[str, ...] = (
    "the verge",
    "techcrunch",
    "cnet",
    "engadget",
    "zdnet",
    "wired",
    "reuters",
    "bloomberg",
    "cnbc",
    "forbes",
    "business insider",
    "yahoo",
)


def compute_author_diversity_multiplier(
    posts_in_last_24h: int,
    decay: float = 0.65,
    floor: float = 0.25,
) -> float:
    """Model X Phoenix AuthorDiversityScorer decay for same-author posts in 24h."""
    k = max(0, int(posts_in_last_24h))
    return round((1.0 - floor) * (decay ** k) + floor, 4)


def extract_entities_and_cashtags(text: str, seed_cashtags: list[str] | None = None) -> tuple[list[str], list[str]]:
    low = (text or "").lower()
    entities: list[str] = []
    cashtags: list[str] = []
    seen_ent: set[str] = set()
    seen_tag: set[str] = set()

    for tag in seed_cashtags or []:
        t = tag.strip().upper()
        if t.startswith("$") and len(t) >= 2 and t not in seen_tag:
            seen_tag.add(t)
            cashtags.append(t)

    for ent, tag in ENTITY_TO_CASHTAG.items():
        if re.search(rf"\b{re.escape(ent)}\b", low):
            if ent not in seen_ent:
                seen_ent.add(ent)
                entities.append(ent)
            if tag not in seen_tag:
                seen_tag.add(tag)
                cashtags.append(tag)

    for ent in FLAGSHIP_PRIVATE_ENTITIES:
        if re.search(rf"\b{re.escape(ent)}\b", low) and ent not in seen_ent:
            seen_ent.add(ent)
            entities.append(ent)

    return entities[:6], cashtags[:5]


def classify_arbitrage_window(candidate: CandidateItem) -> str:
    """Classify where the candidate sits on the X attention lifecycle."""
    age_h = candidate.age_hours if candidate.age_hours is not None else 18.0
    src_low = f"{candidate.source} {candidate.url}".lower()
    is_mainstream = any(m in src_low for m in SATURATED_MAINSTREAM_SOURCES)

    if candidate.corroboration_type == "self_echo" and candidate.evidence_confidence < 0.45:
        return "WEAK_NOISE"
    if candidate.track == "output_1_external" and candidate.evidence_confidence < 0.35:
        return "WEAK_NOISE"

    # Track 2B First-Mover window: fresh primary/specialist intelligence not yet externally saturated
    if candidate.track == "track_2b_previral":
        if age_h <= 28.0 and not is_mainstream:
            return "FIRST_MOVER"
        if age_h <= 56.0:
            return "RISING_WAVE"
        return "SATURATED_LATE"

    # Track 2A / Output 1 external momentum waves
    plats = len(candidate.platforms)
    if age_h > 36.0 or (plats >= 3 and candidate.signal_count >= 6 and age_h > 14.0):
        return "SATURATED_LATE"
    if is_mainstream and age_h > 10.0:
        return "SATURATED_LATE"
    if plats >= 2 and candidate.signal_count >= 4 and age_h > 10.0:
        return "CONTESTED_PEAK"
    if candidate.trend_score >= 45.0 and candidate.evidence_confidence >= 0.50:
        return "RISING_WAVE"
    if candidate.track == "track_2a_match" and candidate.corroboration_type == "cross_source":
        return "RISING_WAVE"
    return "WEAK_NOISE"


def _classify_archetype(
    candidate: CandidateItem,
    evidence: EvidenceBundle,
    polarity_hits: list[str],
    cashtags: list[str],
) -> str:
    if candidate.upstream_archetype in {
        "contrarian_bottleneck",
        "benchmark_shock",
        "supply_chain_alpha",
        "architecture_breakdown",
        "david_vs_goliath",
    }:
        return candidate.upstream_archetype

    low = candidate.combined_text().lower()
    if any(w in low for w in ("replaces", "beats", "outperforms", "vs", "versus", "kills", "obsolete")):
        return "david_vs_goliath"
    if cashtags and any(
        w in low for w in ("yield", "warpage", "cowos", "packaging", "wafer", "fab", "shortage", "capex", "margin", "euv", "hbm", "substrate")
    ):
        return "supply_chain_alpha"
    if len(evidence.metrics) >= 2:
        return "benchmark_shock"
    if len(polarity_hits) >= 2 or len(candidate.bottleneck_addressed.strip()) >= 24:
        return "contrarian_bottleneck"
    return "architecture_breakdown"


def score_candidate_phoenix(
    candidate: CandidateItem,
    evidence: EvidenceBundle,
    *,
    posts_in_last_24h: int = 0,
    archetype_calibration_boosts: dict[str, float] | None = None,
) -> PhoenixScoreBreakdown:
    """Compute reverse-engineered X 2026 Phoenix expected attention utility and action recommendation."""
    full_text = f"{candidate.combined_text()} {evidence.raw_text_excerpt[:1200]}"
    low_src = f"{candidate.source} {candidate.url}".lower()

    entities, cashtags = extract_entities_and_cashtags(full_text, seed_cashtags=candidate.upstream_cashtags)
    polarity_hits = list(dict.fromkeys(m.lower() for m in POLARITY_RE.findall(full_text)))
    fluff_hits = PR_FLUFF_RE.findall(full_text)

    has_primary_src = any(k in low_src for k in PRIMARY_HIGH_ASYM_SOURCES)
    has_specialist_src = any(k in low_src for k in SPECIALIST_TRADE_SOURCES)
    is_mainstream = any(k in low_src for k in SATURATED_MAINSTREAM_SOURCES)
    n_metrics = len(evidence.metrics)
    n_comps = len(evidence.comparison_pairs)
    has_visual_asset = bool(evidence.figure_candidates or evidence.table_rows or n_metrics >= 2)
    has_bottleneck = len(candidate.bottleneck_addressed.strip()) >= 22

    window = classify_arbitrage_window(candidate)
    archetype = _classify_archetype(candidate, evidence, polarity_hits, cashtags)

    positive_drivers: list[str] = []
    risk_flags: list[str] = []

    # --- Predicted Phoenix action probabilities in calibrated realistic ranges ---
    # 1. P(share_via_copy_link) — THE king signal (+20.0): driven by hard metrics, tables, primary figures
    p_copy_link = (
        0.008
        + 0.016 * min(n_metrics, 4)
        + (0.014 if evidence.figure_candidates else 0.0)
        + (0.012 if evidence.table_rows or n_comps >= 1 else 0.0)
        + (0.012 if has_primary_src or has_specialist_src else 0.0)
    )
    if n_metrics >= 2:
        positive_drivers.append(f"Copy-link density: {n_metrics} grounded metrics")
    if evidence.figure_candidates:
        positive_drivers.append(f"Primary visual found ({len(evidence.figure_candidates)} figure(s))")

    # 2. P(reply) (+5.0) & P(reply_engaged_by_author / mutual) (+20.0): driven by polarity, bottlenecks & entity stakes
    p_reply = (
        0.010
        + 0.014 * min(len(polarity_hits), 4)
        + (0.016 if has_bottleneck else 0.0)
        + (0.010 if cashtags else (0.006 if entities else 0.0))
        + (0.010 if candidate.match_type == "adjacent" else 0.0)
    )
    p_mutual_reply = p_reply * (0.38 if (cashtags or entities) and (polarity_hits or has_bottleneck) else 0.18)
    if polarity_hits:
        positive_drivers.append(f"Debate polarity: {', '.join(polarity_hits[:3])}")

    # 3. P(quote) (+5.0): driven by contrarian tension + liquidity bridge + rising external wave
    p_quote = (
        0.006
        + 0.010 * min(len(polarity_hits), 3)
        + (0.012 if cashtags else 0.0)
        + (0.010 if window in {"FIRST_MOVER", "RISING_WAVE"} else 0.0)
    )

    # 4. P(share_via_dm) (+5.0): driven by info asymmetry + convergence + novelty
    p_dm = (
        0.006
        + (0.016 if has_primary_src else (0.012 if has_specialist_src else 0.0))
        + (0.010 if candidate.convergence_count >= 2 else 0.0)
        + 0.008 * max(0.0, min(1.0, candidate.corpus_novelty))
    )
    if has_primary_src:
        positive_drivers.append("High info asymmetry (primary research/repo)")
    elif has_specialist_src:
        positive_drivers.append("Specialist supply-chain source")

    # 5. P(follow_author) (+4.0), P(repost) (+1.0), P(favorite) (+0.708), P(click_dwell) (+0.40)
    p_follow = 0.005 + (0.012 if n_metrics >= 2 and (has_primary_src or has_specialist_src) else 0.0)
    p_repost = 0.015 + 0.010 * min(n_metrics, 3) + 0.008 * min(len(polarity_hits), 3)
    p_fav = 0.040 + 0.012 * min(len(entities), 3) + 0.010 * min(n_metrics, 3)
    p_click_dwell = 0.08 + (0.12 if has_visual_asset else 0.0) + 0.03 * min(n_metrics, 3)
    est_dwell_sec = min(40.0, 6.0 + 4.5 * min(n_metrics, 4) + (8.0 if has_visual_asset else 0.0))

    if cashtags:
        positive_drivers.append(f"X liquidity bridge: {' '.join(cashtags[:2])}")
    elif entities:
        positive_drivers.append(f"Flagship ecosystem: {', '.join(e.upper() for e in entities[:2])}")

    # --- Negative-feedback risk estimation (not_interested = -53.07, mute = -58.8) ---
    p_not_interested = 0.003
    p_mute = 0.001

    if fluff_hits:
        p_not_interested += 0.018 * min(len(fluff_hits), 3)
        p_mute += 0.008 * min(len(fluff_hits), 3)
        risk_flags.append(f"PR fluff detected ({fluff_hits[0]})")

    if n_metrics == 0 and not polarity_hits:
        p_not_interested += 0.016
        p_mute += 0.005
        risk_flags.append("Zero hard metrics & zero tension polarity")
    elif n_metrics == 0:
        p_not_interested += 0.007
        risk_flags.append("No quantitative metrics extracted")

    if is_mainstream and n_metrics < 2:
        p_not_interested += 0.010
        risk_flags.append("Mainstream rehash without unique metrics")

    if candidate.corroboration_type == "self_echo" and candidate.evidence_confidence < 0.65:
        p_not_interested += 0.012
        risk_flags.append("Low-confidence single-platform self-echo")

    if window == "SATURATED_LATE":
        p_not_interested += 0.010
        risk_flags.append("Late/saturated external window")

    if window == "WEAK_NOISE":
        p_not_interested += 0.014
        risk_flags.append("Weak external/evidence confidence")

    if not entities and not cashtags:
        p_not_interested += 0.005
        risk_flags.append("No flagship X entity/cashtag liquidity bridge")

    # Compute signed Phoenix Expected Value
    pos_ev = (
        PHOENIX_WEIGHTS["share_via_copy_link"] * p_copy_link
        + PHOENIX_WEIGHTS["reply_engaged_by_author"] * p_mutual_reply
        + PHOENIX_WEIGHTS["reply"] * p_reply
        + PHOENIX_WEIGHTS["quote"] * p_quote
        + PHOENIX_WEIGHTS["share_via_dm"] * p_dm
        + PHOENIX_WEIGHTS["follow_author"] * p_follow
        + PHOENIX_WEIGHTS["repost"] * p_repost
        + PHOENIX_WEIGHTS["favorite"] * p_fav
        + PHOENIX_WEIGHTS["click_dwell"] * p_click_dwell
        + 0.015 * est_dwell_sec
    )
    neg_ev = (
        abs(PHOENIX_WEIGHTS["not_interested"]) * p_not_interested
        + abs(PHOENIX_WEIGHTS["mute_author"]) * p_mute
    )
    raw_ev = pos_ev - neg_ev

    # Freshness decay aligned with X's 48h For-You candidate window (H = 30h)
    age_h = candidate.age_hours if candidate.age_hours is not None else 16.0
    freshness_mult = round(max(0.45, math.exp(-math.log(2.0) * (max(0.0, age_h) / 30.0))), 3)

    # Window & upstream conviction adjustment
    window_bonus = {
        "FIRST_MOVER": 10.0,
        "RISING_WAVE": 7.0,
        "CONTESTED_PEAK": 1.0,
        "SATURATED_LATE": -12.0,
        "WEAK_NOISE": -18.0,
    }.get(window, 0.0)

    # Upstream corroboration & confidence bonus (0-12 pts)
    upstream_norm = max(0.0, min(1.0, candidate.upstream_primary_score / 100.0))
    upstream_pts = 10.0 * upstream_norm * max(0.35, min(1.0, candidate.evidence_confidence))
    if candidate.corroboration_type == "cross_source" and candidate.track == "track_2a_match":
        upstream_pts += 4.0
        positive_drivers.append("Independent cross-source corroboration")

    # Calibrate raw_ev (typical strong candidate raw_ev ~ 1.4 .. 3.4) onto 0-100 scale
    base_score = 32.0 + raw_ev * 21.0 + window_bonus + upstream_pts
    # Apply mild freshness weighting so stale items decay smoothly
    calibrated = base_score * (0.72 + 0.28 * freshness_mult)

    # Optional empirical calibration boost from logged X post outcomes
    if archetype_calibration_boosts and archetype in archetype_calibration_boosts:
        calibrated += float(archetype_calibration_boosts[archetype])

    attention_score = round(max(0.0, min(100.0, calibrated)), 1)
    negative_risk_score = round(min(100.0, (neg_ev / 3.0) * 100.0), 1)
    author_div_mult = compute_author_diversity_multiplier(posts_in_last_24h)

    # Initial recommended action based on window + score + risk
    if fluff_hits or negative_risk_score >= 58.0 or window == "WEAK_NOISE":
        rec_action = "DROP"
    elif window == "SATURATED_LATE":
        if (candidate.match_type == "adjacent" or n_metrics >= 2) and attention_score >= 54.0:
            rec_action = "SNIPER_REPLY"
        else:
            rec_action = "DROP"
    elif window == "CONTESTED_PEAK":
        if evidence.figure_candidates and n_metrics >= 2 and attention_score >= 74.0:
            rec_action = "PUBLISH_ROOT"
        elif attention_score >= 58.0:
            rec_action = "QUOTE_TWEET"
        else:
            rec_action = "SNIPER_REPLY" if attention_score >= 50.0 else "DROP"
    else:
        # FIRST_MOVER or RISING_WAVE
        if attention_score >= 66.0:
            rec_action = "PUBLISH_ROOT"
        elif attention_score >= 55.0:
            rec_action = "SNIPER_REPLY"
        else:
            rec_action = "DROP"

    return PhoenixScoreBreakdown(
        attention_score=attention_score,
        raw_phoenix_ev=round(raw_ev, 3),
        negative_risk_score=negative_risk_score,
        arbitrage_window=window,
        recommended_action=rec_action,
        author_diversity_multiplier=author_div_mult,
        freshness_multiplier=freshness_mult,
        predicted_probs={
            "share_via_copy_link": round(p_copy_link, 4),
            "reply_engaged_by_author": round(p_mutual_reply, 4),
            "reply": round(p_reply, 4),
            "quote": round(p_quote, 4),
            "share_via_dm": round(p_dm, 4),
            "follow_author": round(p_follow, 4),
            "click_dwell": round(p_click_dwell, 4),
            "not_interested": round(p_not_interested, 4),
            "mute_author": round(p_mute, 4),
        },
        positive_drivers=positive_drivers[:5],
        risk_flags=risk_flags[:5],
        extracted_cashtags=cashtags[:3],
        extracted_entities=entities[:5],
        archetype=archetype,
    )
