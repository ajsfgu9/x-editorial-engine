"""Deterministic X/Twitter Pre-Flight Linter, Weighted Char Counter & Draft Quality Scorer.

Enforces physical X constraints BEFORE any draft reaches the user:
1. Official X weighted character count <= 280 per post (free-tier X safe: URLs=23, wide/CJK/emoji=2).
2. ZERO external URLs in root/thread posts (URLs allowed strictly in Reply #1 source receipt).
3. ZERO banned AI-slop / engagement-bait phrases.
4. Cashtag cap (<= 2) and Hashtag cap (default 0 — hashtags hurt Phoenix signal/noise).
5. Evidence grounding check: flags fabricated numbers not present in the source evidence.
6. Mobile above-the-fold hook check + scannable formatting score.
"""

from __future__ import annotations

import re
import unicodedata

from src.models import EvidenceBundle, LintResult, PhysicalPayloadPlan, ThreadPost

URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
CASHTAG_RE = re.compile(r"(?<!\w)\$[A-Z]{1,6}\b")
HASHTAG_RE = re.compile(r"(?<!\w)#[A-Za-z0-9_]+")
NUMERIC_CLAIM_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|x\b|nm\b|ms\b|gw\b|mw\b|tb/s\b|gb/s\b|pj/bit\b)", re.IGNORECASE)

BANNED_SLOP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cliche_most_people", re.compile(r"\bmost people (?:are watching|don't realize|miss)\b", re.IGNORECASE)),
    ("cliche_everyone_talking", re.compile(r"\beveryone is talking about\b", re.IGNORECASE)),
    ("cliche_new_paper", re.compile(r"^\s*(?:a\s+)?new paper (?:shows|reveals|proves)\b", re.IGNORECASE)),
    ("cliche_groundbreaking", re.compile(r"\b(?:groundbreaking|game[- ]changer|revolutionary|paradigm shift)\b", re.IGNORECASE)),
    ("cliche_heres_why", re.compile(r"\bhere(?:'s| is) why\b", re.IGNORECASE)),
    ("cliche_dive_in", re.compile(r"\blet(?:'s| us) dive in\b", re.IGNORECASE)),
    ("cliche_buckle_up", re.compile(r"\bbuckle up\b", re.IGNORECASE)),
    ("cliche_thread_emoji", re.compile(r"🧵|\b(?:a\s+)?thread\s*:", re.IGNORECASE)),
    ("cliche_engagement_bait", re.compile(r"\b(?:like and (?:rt|retweet)|retweet if you|follow me for more|drop a 🔥)\b", re.IGNORECASE)),
)


def x_weighted_length(text: str) -> int:
    """Compute X/Twitter weighted character count (URLs=23, wide/CJK/emoji=2, standard=1)."""
    if not text:
        return 0
    # Replace URLs with 23-char placeholder before char scan
    urls = URL_RE.findall(text)
    stripped = URL_RE.sub("", text)
    total = 23 * len(urls)
    for ch in stripped:
        cp = ord(ch)
        if cp >= 0x1100:
            # East Asian Wide/Fullwidth or Emoji / Astral planes count as weight 2 on X
            eaw = unicodedata.east_asian_width(ch)
            if eaw in ("W", "F") or cp >= 0x1F000 or (0x2600 <= cp <= 0x27BF):
                total += 2
                continue
        total += 1
    return total


def _extract_grounding_numbers(text: str) -> set[str]:
    return {re.sub(r"\s+", "", m.lower()) for m in NUMERIC_CLAIM_RE.findall(text or "")}


def lint_draft(
    posts: list[ThreadPost],
    reply_1: str,
    plan: PhysicalPayloadPlan,
    evidence: EvidenceBundle,
    candidate_text: str,
    *,
    max_cashtags: int = 2,
    max_hashtags: int = 0,
) -> LintResult:
    """Run deterministic pre-flight X compliance + Phoenix draft quality scoring."""
    hard_errors: list[str] = []
    warnings: list[str] = []
    char_counts: list[int] = []

    max_chars = int(plan.max_weighted_chars_per_post or 280)
    if not posts:
        return LintResult(passed=False, hard_errors=["Draft contains 0 posts."])

    grounded_pool = _extract_grounding_numbers(f"{candidate_text} {evidence.raw_text_excerpt}")
    all_body_text = "\n".join(p.text for p in posts)

    for p in posts:
        wlen = x_weighted_length(p.text)
        p.weighted_chars = wlen
        char_counts.append(wlen)

        if not p.text.strip():
            hard_errors.append(f"Post #{p.index} is empty.")
            continue
        if wlen > max_chars:
            hard_errors.append(f"Post #{p.index} exceeds X weighted limit ({wlen} > {max_chars} chars).")
        if URL_RE.search(p.text):
            hard_errors.append(
                f"Post #{p.index} contains an external URL (links must go strictly in Reply #1 to avoid Phoenix suppression)."
            )

        hashtags = HASHTAG_RE.findall(p.text)
        if len(hashtags) > max_hashtags:
            hard_errors.append(
                f"Post #{p.index} contains {len(hashtags)} hashtag(s) ({', '.join(hashtags[:3])}); max allowed is {max_hashtags}."
            )

        cashtags = list(dict.fromkeys(CASHTAG_RE.findall(p.text)))
        if len(cashtags) > max_cashtags:
            hard_errors.append(
                f"Post #{p.index} stuffs {len(cashtags)} cashtags ({', '.join(cashtags)}); max allowed is {max_cashtags}."
            )

        for slop_name, pat in BANNED_SLOP_PATTERNS:
            if pat.search(p.text):
                hard_errors.append(f"Post #{p.index} triggered banned AI-slop rule '{slop_name}'.")

    # Check Reply #1 source receipt
    if plan.link_placement == "REPLY_1_ONLY":
        if not reply_1.strip():
            hard_errors.append("reply_1_source_receipt is empty (source URL belongs in Reply #1).")
        else:
            rlen = x_weighted_length(reply_1)
            if rlen > max_chars:
                hard_errors.append(f"reply_1_source_receipt exceeds X weighted limit ({rlen} > {max_chars} chars).")
            if evidence.url.startswith(("http://", "https://")) and not URL_RE.search(reply_1):
                warnings.append("reply_1_source_receipt is missing the source URL.")

    # Grounding check: verify draft metrics are real & check how many must_include_metrics made it in
    draft_nums = _extract_grounding_numbers(all_body_text)
    ungrounded = sorted(n for n in draft_nums if n not in grounded_pool)
    if ungrounded:
        warnings.append(f"Unverified numeric claim(s) not seen in source/DB: {', '.join(ungrounded[:3])}")

    low_body = all_body_text.lower()
    metrics_hit = sum(
        1
        for m in plan.must_include_metrics
        if m.lower() in low_body or re.sub(r"\s+", "", m.lower()) in re.sub(r"\s+", "", low_body)
    )
    if plan.must_include_metrics and metrics_hit == 0:
        warnings.append("Draft omitted all required quantitative metrics from PhysicalPayloadPlan.")

    # Mobile above-the-fold opening line check
    first_line = posts[0].text.strip().splitlines()[0] if posts[0].text.strip() else ""
    if len(first_line) > 140:
        warnings.append(f"Opening line is long ({len(first_line)} chars); tighten first line <= 130 chars for mobile scroll stop.")

    # Draft Phoenix Quality Score (0-100) for Variant A vs Variant B selection
    score = 72.0
    score -= 18.0 * len(hard_errors)
    score -= 5.0 * len(warnings)
    score += min(14.0, 7.0 * metrics_hit)
    if 150 <= char_counts[0] <= min(268, max_chars):
        score += 6.0  # Sweet-spot density without truncation risk
    if len(first_line) <= 125:
        score += 5.0
    if "\n" in posts[0].text:
        score += 4.0  # Clean visual breathing room / dwell scannability
    if "?" in all_body_text:
        score += 4.0  # Concrete reply catalyst
    if ungrounded:
        score -= 10.0 * min(len(ungrounded), 2)

    return LintResult(
        passed=(len(hard_errors) == 0),
        hard_errors=hard_errors,
        warnings=warnings,
        weighted_char_counts=char_counts,
        draft_phoenix_score=round(max(0.0, min(100.0, score)), 1),
        metrics_included_count=metrics_hit,
        ungrounded_numbers=ungrounded[:5],
    )


def sanitize_post_deterministic(
    text: str,
    *,
    max_chars: int = 280,
    allow_url: bool = False,
    max_cashtags: int = 2,
) -> str:
    """Deterministic last-mile safety sanitizer guaranteeing hard X rules never break."""
    cleaned = (text or "").strip()
    if not allow_url:
        cleaned = URL_RE.sub("", cleaned)
    # Strip hashtags
    cleaned = HASHTAG_RE.sub("", cleaned)
    # Strip banned openers if present
    cleaned = re.sub(
        r"^(?:most people (?:are watching|don't realize)[^.!?\n]*[.!?]\s*|everyone is talking about[^.!?\n]*[.!?]\s*|new paper shows\s+|🧵\s*|thread:\s*)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Cap cashtags to max_cashtags
    seen_tags: list[str] = []

    def _keep_tag(match: re.Match[str]) -> str:
        tag = match.group(0)
        if tag in seen_tags:
            return tag
        if len(seen_tags) < max_cashtags:
            seen_tags.append(tag)
            return tag
        return tag[1:]  # Drop '$' prefix beyond cap

    cleaned = CASHTAG_RE.sub(_keep_tag, cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    # Enforce strict weighted length <= max_chars cleanly on word boundary
    while x_weighted_length(cleaned) > max_chars and len(cleaned) > 10:
        cut_target = max(10, len(cleaned) - max(4, x_weighted_length(cleaned) - max_chars + 2))
        truncated = cleaned[:cut_target].rsplit(" ", 1)[0].rstrip(" ,;:-")
        if not truncated or len(truncated) >= len(cleaned):
            truncated = cleaned[: max(10, len(cleaned) - 5)].rstrip()
        cleaned = truncated + "..."

    return cleaned
