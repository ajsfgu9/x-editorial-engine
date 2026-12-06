"""Physical Payload Architect & A/B Post Writer with Lint -> Surgical Auto-Repair Loop.

Answers the second half of the pipeline:
"It has to decide what physically must be included in the post to gain maximum attention."

For each selected EditorialDecision:
1. Builds a concrete `PhysicalPayloadPlan` specifying:
   - Exact format (`single_post_visual`, `mini_thread`, `quote_tweet`, `sniper_reply`)
   - Exact visual asset requirement (`PRIMARY_FIGURE_CROP`, `COMPARISON_TABLE_CARD`,
     `METRIC_DELTA_CARD`, `BOTTLENECK_CARD`, or `NONE_TEXT_REPLY`)
   - Exact grounded metrics, cashtags (<=2), bottleneck tension, and reply catalyst
   - Strict must-exclude rules (zero root URL, zero hashtags, zero AI slop, <=280 weighted chars)
2. Generates Variant A (Quant Shock) and Variant B (Contrarian Bottleneck) via DualLLMClient
   (with deterministic fallback for `--no-llm`).
3. Runs deterministic `lint_draft()` + up to 2 surgical LLM repair passes + final deterministic
   sanitizer so EVERY output is 100% copy-paste-ready and X-compliant.
4. Selects the higher-scoring variant as `winning_draft` and retains the runner-up as `alternate_draft`.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from src.llm_client import DualLLMClient
from src.models import (
    EditorialDecision,
    EditorialPackage,
    PhysicalPayloadPlan,
    PostDraft,
    ThreadPost,
)
from src.post_linter import lint_draft, sanitize_post_deterministic, x_weighted_length

log = logging.getLogger(__name__)


def _optimal_timing_note(now_utc: datetime | None = None) -> str:
    now = now_utc or datetime.now(timezone.utc)
    hour = now.hour
    if 13 <= hour <= 17:
        return "PRIME WINDOW NOW (13:00-17:59 UTC / US morning + EU afternoon overlap — highest Tech/FinTwit liquidity)."
    if 18 <= hour <= 22:
        return "GOOD WINDOW NOW (18:00-22:59 UTC / US midday-close Tech/FinTwit active window)."
    return (
        f"OFF-PEAK NOW ({hour:02d}:00 UTC). If non-breaking, schedule for 13:30-16:00 UTC "
        "(US market open / SF morning) for peak 2-hour Phoenix cold-start velocity."
    )


def build_physical_payload_plan(
    decision: EditorialDecision,
    *,
    max_weighted_chars: int = 280,
    now_utc: datetime | None = None,
) -> PhysicalPayloadPlan:
    """Decide exact physical format, visual asset, required facts, and constraints for maximum X attention."""
    cand = decision.candidate
    ev = decision.evidence
    ph = decision.phoenix
    action = decision.verdict

    # 1. Decide Format & Post Count
    if action == "SNIPER_REPLY":
        post_format = "sniper_reply"
        target_count = 1
    elif action == "QUOTE_TWEET":
        post_format = "quote_tweet"
        target_count = 1
    else:
        # PUBLISH_ROOT: use 3-post mini-thread only when rich multi-metric / deep bottleneck warrants it
        has_deep_thread_material = (
            len(ev.metrics) >= 3
            and (len(ev.comparison_pairs) >= 1 or len(cand.bottleneck_addressed.strip()) >= 30)
            and ph.archetype in {"supply_chain_alpha", "contrarian_bottleneck", "architecture_breakdown"}
        )
        if has_deep_thread_material or cand.upstream_recommended_format == "3_post_mini_thread":
            post_format = "mini_thread"
            target_count = 3
        else:
            post_format = "single_post_visual"
            target_count = 1

    # 2. Decide Physical Visual Asset Requirement
    scraped_figs = [
        {"url": f.url, "caption": f.caption or f.alt or "Primary figure"}
        for f in ev.figure_candidates[:3]
    ]
    if action == "SNIPER_REPLY":
        visual_type = "NONE_TEXT_REPLY"
        visual_directive = (
            "Text-only razor-sharp reply under a large active thread (attach cropped chart ONLY if replying with a primary paper plot)."
        )
    elif scraped_figs:
        visual_type = "PRIMARY_FIGURE_CROP"
        visual_directive = (
            f"Crop primary source figure ({scraped_figs[0]['caption'][:80]}) OR attach the auto-rendered "
            "1200x675 dark-mode KPI card (native image boosts Phoenix click-dwell + copy-link share rate)."
        )
    elif ev.table_rows or len(ev.comparison_pairs) >= 1:
        visual_type = "COMPARISON_TABLE_CARD"
        visual_directive = (
            "Attach auto-rendered 1200x675 dark-mode Before/After comparison table card "
            "(tables are X's highest-performing copy-link / DM reference artifact)."
        )
    elif len(ev.metrics) >= 2:
        visual_type = "METRIC_DELTA_CARD"
        visual_directive = (
            f"Attach auto-rendered 1200x675 KPI Metric Shock Card highlighting {', '.join(m.value for m in ev.metrics[:3])}."
        )
    else:
        visual_type = "BOTTLENECK_CARD"
        visual_directive = (
            "Attach auto-rendered 1200x675 Bottleneck Breakdown Card contrasting consensus vs. physical mechanism."
        )

    # 3. Lock Required Physical Elements
    must_metrics = [m.value for m in ev.metrics[:4]]
    must_cashtags = ph.extracted_cashtags[:2]
    must_entities = [e.upper() for e in ph.extracted_entities[:3]]

    if must_cashtags and (cand.domain or cand.bottleneck_addressed):
        audience = "CrossOver_FinTwit_Eng"
    elif must_cashtags:
        audience = "FinTwit"
    else:
        audience = "AI_Systems"

    tension = (
        decision.llm_editorial_angle
        or cand.bottleneck_addressed
        or cand.why_it_matters
        or cand.title
    )[:200]

    reply_catalyst = (
        cand.upstream_reply_prompt
        or f"Does {cand.specific_tech or cand.title[:55]} actually remove {cand.bottleneck_addressed[:55] or 'this bottleneck'}, or just push the limit downstream?"
    )

    must_exclude = [
        f"Strictly <= {max_weighted_chars} X-weighted chars per post (free-tier X safe)",
        "ZERO external URLs in root post / thread body (put link strictly in Reply #1)",
        "ZERO hashtags (#AI, #Tech, etc. banned)",
        "MAX 2 cashtags ($TICKER) placed naturally",
        "ZERO AI-slop openers ('Most people are watching', 'New paper shows', 'Here's why', 'Game-changer', '🧵')",
        "ZERO invented numbers (use ONLY verified metrics from evidence)",
    ]

    return PhysicalPayloadPlan(
        action=action,
        post_format=post_format,
        target_post_count=target_count,
        max_weighted_chars_per_post=max_weighted_chars,
        archetype=ph.archetype,
        audience_bridge=audience,
        visual_type=visual_type,
        visual_directive=visual_directive,
        scraped_figure_urls=scraped_figs,
        must_include_metrics=must_metrics,
        must_include_cashtags=must_cashtags,
        must_include_entities=must_entities,
        must_include_tension=tension,
        must_include_reply_catalyst=reply_catalyst,
        must_exclude_rules=must_exclude,
        link_placement="REPLY_1_ONLY",
        optimal_timing_note=_optimal_timing_note(now_utc),
    )


def build_default_visual_card_spec(
    decision: EditorialDecision,
    plan: PhysicalPayloadPlan,
) -> dict[str, Any]:
    """Build deterministic structured visual card content grounded 100% in harvested evidence."""
    cand = decision.candidate
    ev = decision.evidence

    kicker = (cand.domain or plan.archetype.replace("_", " ")).upper()[:34]
    headline = (cand.specific_tech or cand.title)[:74]

    kpi_boxes: list[dict[str, str]] = []
    for mf in ev.metrics[:3]:
        note = mf.context.replace(mf.value, "").strip(" ,.;:-")[:44]
        kpi_boxes.append({"label": "VERIFIED METRIC", "value": mf.value[:16], "note": note or cand.source[:36]})
    if not kpi_boxes:
        kpi_boxes.append(
            {
                "label": "PHOENIX SCORE",
                "value": f"{decision.final_editorial_score:.0f}/100",
                "note": decision.phoenix.arbitrage_window.replace("_", " "),
            }
        )

    rows: list[dict[str, str]] = []
    if ev.table_rows and len(ev.table_rows) >= 2:
        for r in ev.table_rows[1:4]:
            padded = (r + ["", "", ""])[:3]
            rows.append({"dimension": padded[0][:24], "baseline": padded[1][:34], "shift": padded[2][:34]})
    else:
        rows.append(
            {
                "dimension": "Bottleneck",
                "baseline": "Consensus / Incumbent limit",
                "shift": (cand.bottleneck_addressed or cand.title)[:56],
            }
        )
        rows.append(
            {
                "dimension": "Mechanism",
                "baseline": "Prior architecture",
                "shift": (cand.specific_tech or cand.why_it_matters or cand.title)[:56],
            }
        )
        rows.append(
            {
                "dimension": "Implication",
                "baseline": "Unpriced second-order effect",
                "shift": (cand.thesis or cand.why_it_matters or decision.llm_editorial_angle)[:56],
            }
        )

    takeaway = (decision.llm_editorial_angle or cand.why_it_matters or cand.title)[:96]
    return {
        "kicker": kicker,
        "cashtags": plan.must_include_cashtags[:2],
        "headline": headline,
        "kpi_boxes": kpi_boxes[:3],
        "comparison_rows": rows[:3],
        "bottom_takeaway": takeaway,
        "source_label": f"Source: {cand.source} | {decision.phoenix.arbitrage_window}",
    }


def _build_deterministic_variants(
    decision: EditorialDecision,
    plan: PhysicalPayloadPlan,
) -> tuple[list[ThreadPost], list[ThreadPost], str, list[str]]:
    """Build crisp, compliant, zero-slop Variant A and Variant B drafts for --no-llm or LLM fallback."""
    cand = decision.candidate
    ev = decision.evidence
    max_c = plan.max_weighted_chars_per_post

    tags = " ".join(plan.must_include_cashtags[:2])
    tag_prefix = f"{tags}: " if tags else ""
    lead_metric = plan.must_include_metrics[0] if plan.must_include_metrics else ""
    tech = cand.specific_tech or cand.title[:70]
    bottleneck = cand.bottleneck_addressed or cand.domain or "the current scaling wall"
    why = cand.why_it_matters or cand.thesis or cand.title

    if plan.post_format in {"sniper_reply", "quote_tweet"}:
        raw_a = (
            f"{tag_prefix}{lead_metric} shift on {bottleneck} — {tech}.\n\n{why}"
            if lead_metric
            else f"{tag_prefix}{tech} directly hits {bottleneck}.\n\n{why}"
        )
        raw_b = f"The overlooked constraint here is {bottleneck}.\n\n{tech} ({lead_metric or 'new data'}): {why}"
        role = "sniper_reply" if plan.post_format == "sniper_reply" else "quote_tweet"
        var_a = [
            ThreadPost(
                index=1,
                role=role,
                text=sanitize_post_deterministic(raw_a, max_chars=max_c, allow_url=False),
                attach_visual=(plan.post_format == "quote_tweet"),
            )
        ]
        var_b = [
            ThreadPost(
                index=1,
                role=role,
                text=sanitize_post_deterministic(raw_b, max_chars=max_c, allow_url=False),
                attach_visual=(plan.post_format == "quote_tweet"),
            )
        ]
    elif plan.post_format == "mini_thread":
        p1_a = (
            f"{tag_prefix}{tech} just posted {lead_metric} against {bottleneck}.\n\n"
            f"{why}"
            if lead_metric
            else f"{tag_prefix}{tech} targets {bottleneck}.\n\n{why}"
        )
        p1_b = (
            f"The real wall isn't headline specs — it's {bottleneck}.\n\n"
            f"{tag_prefix}{tech} ({lead_metric or cand.source}) shifts the curve."
        )
        m_list = ", ".join(plan.must_include_metrics[:3]) or "primary engineering data"
        p2 = (
            f"What changed physically:\n\n"
            f"{ev.comparison_pairs[0] if ev.comparison_pairs else why}\n\n"
            f"Key numbers: {m_list}."
        )
        p3 = (
            f"{cand.thesis or why}\n\n"
            f"{plan.must_include_reply_catalyst}"
        )
        var_a = [
            ThreadPost(1, "root_hook", sanitize_post_deterministic(p1_a, max_chars=max_c), attach_visual=True),
            ThreadPost(2, "mechanism", sanitize_post_deterministic(p2, max_chars=max_c), attach_visual=False),
            ThreadPost(3, "debate_close", sanitize_post_deterministic(p3, max_chars=max_c), attach_visual=False),
        ]
        var_b = [
            ThreadPost(1, "root_hook", sanitize_post_deterministic(p1_b, max_chars=max_c), attach_visual=True),
            ThreadPost(2, "mechanism", sanitize_post_deterministic(p2, max_chars=max_c), attach_visual=False),
            ThreadPost(3, "debate_close", sanitize_post_deterministic(p3, max_chars=max_c), attach_visual=False),
        ]
    else:
        # single_post_visual
        p1_a = (
            f"{tag_prefix}{tech}: {lead_metric} on {bottleneck}.\n\n"
            f"{why}\n\n{plan.must_include_reply_catalyst}"
            if lead_metric
            else f"{tag_prefix}{tech} targets {bottleneck}.\n\n{why}\n\n{plan.must_include_reply_catalyst}"
        )
        p1_b = (
            f"Real constraint: {bottleneck}.\n\n"
            f"{tag_prefix}{tech} ({lead_metric or cand.source}) changes the math — {why}"
        )
        var_a = [ThreadPost(1, "root_hook", sanitize_post_deterministic(p1_a, max_chars=max_c), attach_visual=True)]
        var_b = [ThreadPost(1, "root_hook", sanitize_post_deterministic(p1_b, max_chars=max_c), attach_visual=True)]

    reply_raw = f"Primary source ({cand.source}): {cand.url}"
    reply_1 = sanitize_post_deterministic(reply_raw, max_chars=max_c, allow_url=True)

    playbook = [
        f"Publish as {plan.post_format.replace('_', ' ')} with native visual attached and ZERO URL in root post.",
        "Immediately post Reply #1 containing the primary source link so readers can verify the numbers.",
        "Stay active for the first 60-120 minutes and reply to technical pushbacks (triggers Phoenix +20 mutual/author-reply boost).",
    ]
    return var_a, var_b, reply_1, playbook


def _parse_llm_posts(raw_posts: Any, default_role: str) -> list[ThreadPost]:
    posts: list[ThreadPost] = []
    if not isinstance(raw_posts, list):
        return posts
    for i, item in enumerate(raw_posts, start=1):
        if isinstance(item, str) and item.strip():
            posts.append(ThreadPost(index=i, role=default_role, text=item.strip(), attach_visual=(i == 1)))
        elif isinstance(item, dict) and str(item.get("text") or "").strip():
            posts.append(
                ThreadPost(
                    index=int(item.get("index") or i),
                    role=str(item.get("role") or default_role).strip(),
                    text=str(item.get("text") or "").strip(),
                    attach_visual=bool(item.get("attach_visual", i == 1)),
                )
            )
    return posts


def _lint_and_repair_variant(
    variant_name: str,
    posts: list[ThreadPost],
    reply_1: str,
    plan: PhysicalPayloadPlan,
    decision: EditorialDecision,
    llm_client: DualLLMClient | None,
    max_repair_passes: int = 2,
) -> PostDraft:
    """Run deterministic pre-flight linter + bounded LLM surgical repair + final hard sanitizer."""
    cand_text = decision.candidate.combined_text()
    lint_res = lint_draft(posts, reply_1, plan, decision.evidence, cand_text)
    repairs = 0

    while not lint_res.passed and repairs < max_repair_passes and llm_client is not None and llm_client.has_available_provider():
        repairs += 1
        repaired = llm_client.repair_post_draft(
            posts=[p.to_dict() for p in posts],
            reply_1=reply_1,
            hard_errors=lint_res.hard_errors,
            physical_plan=plan.to_dict(),
        )
        if not repaired:
            break
        new_posts = _parse_llm_posts(repaired.get("posts"), default_role=posts[0].role if posts else "root_hook")
        if new_posts:
            posts = new_posts
        if str(repaired.get("reply_1_source_receipt") or "").strip():
            reply_1 = str(repaired["reply_1_source_receipt"]).strip()
        lint_res = lint_draft(posts, reply_1, plan, decision.evidence, cand_text)

    # Last-mile deterministic guarantee if LLM repair still left a hard violation
    if not lint_res.passed:
        for p in posts:
            p.text = sanitize_post_deterministic(
                p.text,
                max_chars=plan.max_weighted_chars_per_post,
                allow_url=False,
                max_cashtags=2,
            )
            p.weighted_chars = x_weighted_length(p.text)
        if not reply_1.strip() and decision.candidate.url:
            reply_1 = f"Source ({decision.candidate.source}): {decision.candidate.url}"
        reply_1 = sanitize_post_deterministic(
            reply_1,
            max_chars=plan.max_weighted_chars_per_post,
            allow_url=True,
            max_cashtags=2,
        )
        lint_res = lint_draft(posts, reply_1, plan, decision.evidence, cand_text)

    return PostDraft(
        variant_name=variant_name,
        posts=posts,
        reply_1_source_receipt=reply_1,
        lint=lint_res,
        repair_passes=repairs,
    )


def architect_editorial_package(
    decision: EditorialDecision,
    *,
    llm_client: DualLLMClient | None = None,
    max_weighted_chars: int = 280,
    now_utc: datetime | None = None,
) -> EditorialPackage:
    """Create the complete, lint-verified execution package for one winning EditorialDecision."""
    plan = build_physical_payload_plan(decision, max_weighted_chars=max_weighted_chars, now_utc=now_utc)
    default_card_spec = build_default_visual_card_spec(decision, plan)

    det_a, det_b, det_reply, det_playbook = _build_deterministic_variants(decision, plan)
    gen_mode = "deterministic"
    card_spec = default_card_spec
    playbook = det_playbook
    var_a_posts = det_a
    var_b_posts = det_b
    reply_1 = det_reply

    if llm_client is not None and llm_client.has_available_provider():
        cand = decision.candidate
        ev = decision.evidence
        cand_ctx = {
            "title": cand.title,
            "source": cand.source,
            "url": cand.url,
            "domain": cand.domain,
            "specific_tech": cand.specific_tech,
            "bottleneck_addressed": cand.bottleneck_addressed,
            "why_it_matters": cand.why_it_matters,
            "thesis": cand.thesis,
            "llm_editorial_angle": decision.llm_editorial_angle,
            "matched_trend_label": cand.matched_trend_label,
            "grounded_metrics": [m.to_dict() for m in ev.metrics[:6]],
            "comparison_pairs": ev.comparison_pairs[:3],
            "key_quotes": ev.key_quotes[:3],
            "source_excerpt": ev.raw_text_excerpt[:1400],
        }
        llm_pkg = llm_client.draft_x_post_package(cand_ctx, plan.to_dict())
        if llm_pkg:
            default_role = "sniper_reply" if plan.post_format == "sniper_reply" else (
                "quote_tweet" if plan.post_format == "quote_tweet" else "root_hook"
            )
            parsed_a = _parse_llm_posts(llm_pkg.get("variant_a_quant_shock"), default_role=default_role)
            parsed_b = _parse_llm_posts(llm_pkg.get("variant_b_contrarian_bottleneck"), default_role=default_role)
            if parsed_a:
                var_a_posts = parsed_a
                gen_mode = "llm"
            if parsed_b:
                var_b_posts = parsed_b
                gen_mode = "llm"
            if str(llm_pkg.get("reply_1_source_receipt") or "").strip():
                reply_1 = str(llm_pkg["reply_1_source_receipt"]).strip()
            if isinstance(llm_pkg.get("first_2h_playbook"), list):
                cleaned_pb = [str(s).strip() for s in llm_pkg["first_2h_playbook"] if str(s).strip()]
                if cleaned_pb:
                    playbook = cleaned_pb[:4]
            if isinstance(llm_pkg.get("visual_card_spec"), dict):
                raw_vc = llm_pkg["visual_card_spec"]
                merged = dict(default_card_spec)
                for key in ("kicker", "headline", "bottom_takeaway"):
                    if str(raw_vc.get(key) or "").strip():
                        merged[key] = str(raw_vc[key]).strip()
                if isinstance(raw_vc.get("kpi_boxes"), list) and raw_vc["kpi_boxes"]:
                    merged["kpi_boxes"] = raw_vc["kpi_boxes"][:3]
                if isinstance(raw_vc.get("comparison_rows"), list) and raw_vc["comparison_rows"]:
                    merged["comparison_rows"] = raw_vc["comparison_rows"][:3]
                card_spec = merged

    draft_a = _lint_and_repair_variant("A_quant_shock", var_a_posts, reply_1, plan, decision, llm_client)
    draft_b = _lint_and_repair_variant("B_contrarian_bottleneck", var_b_posts, reply_1, plan, decision, llm_client)

    # Pick winning variant by (passed, draft_phoenix_score)
    if (draft_b.lint.passed, draft_b.lint.draft_phoenix_score) > (
        draft_a.lint.passed,
        draft_a.lint.draft_phoenix_score,
    ):
        winner, alt = draft_b, draft_a
    else:
        winner, alt = draft_a, draft_b

    return EditorialPackage(
        decision=decision,
        physical_plan=plan,
        winning_draft=winner,
        alternate_draft=alt,
        visual_card_spec=card_spec,
        first_2h_playbook=playbook,
        generation_mode=gen_mode,
    )
