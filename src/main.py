"""Main X Editorial Engine orchestrator & CLI entrypoint.

Workflow per cycle:
1. Load `trend_report.json` produced by `tech-trend-researcher` and fuse Output 1 + Track 2A + Track 2B.
2. Harvest public verifiable evidence (hard metrics, comparisons, primary figures, tables) from source URLs.
3. Run 2026 X Phoenix Expected Attention scoring + 6-gate Multi-Candidate Editorial Arbitrator.
4. For each selected winner (typically 0-2):
   - Build the exact `PhysicalPayloadPlan` (format, visual spec, required facts, hard rules).
   - Generate Variant A (Quant Shock) + Variant B (Contrarian Bottleneck) + Reply #1 receipt.
   - Enforce deterministic pre-flight linting (<=280 weighted chars, zero root URL, zero slop) + auto-repair.
   - Render a native 1200x675 dark-mode PNG visual card via Pillow.
5. Persist JSON + Markdown Editorial Brief, update SQLite WAL cooldown/cadence state, and push to Telegram.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

from src.daemon import TrendReportWatcher, run_editorial_daemon, touch_heartbeat
from src.editorial_gate import arbitrate_candidates
from src.evidence_harvester import harvest_evidence_for_candidate
from src.llm_client import DualLLMClient
from src.models import EditorialPackage, EditorialReport
from src.post_architect import architect_editorial_package
from src.report_loader import extract_candidates_from_report, load_trend_report_file
from src.state_store import EditorialStateStore
from src.telegram_notifier import deliver_editorial_report_to_telegram
from src.visual_card import render_visual_card_png

log = logging.getLogger("x-editorial-engine")


def _configure_logging() -> None:
    level_name = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    logging.basicConfig(
        level=getattr(logging, level_name, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def render_editorial_brief_markdown(report: EditorialReport) -> str:
    """Render a scannable, copy-paste-ready Markdown editorial brief + audit trail."""
    lines: list[str] = [
        "# X Editorial Engine — Publish Decision & Execution Brief",
        "",
        f"- **Decision Status**: **{report.decision_status}**",
        f"- **Generated (UTC)**: `{report.generated_at_utc}`",
        f"- **Trigger**: `{report.trigger_reason}`",
        f"- **LLM Chain**: `{report.llm_chain}`",
        f"- **Candidates Evaluated**: `{report.total_candidates_evaluated}` "
        f"(Selected: `{len(report.selected_packages)}`, Held: `{len(report.held_decisions)}`, Dropped: `{len(report.dropped_decisions)}`)",
        f"- **Cadence State Before Run**: `{report.posts_today_before_run}` root/QT post(s) in last 24h | "
        f"Hours since last post: `{report.hours_since_last_root_post if report.hours_since_last_root_post is not None else 'n/a'}`",
        "",
    ]

    if not report.selected_packages:
        lines.extend(["## Verdict: No Post Executed This Cycle", ""])
        if report.held_decisions:
            lines.append("High-conviction items were **held** to protect X Phoenix `AuthorDiversityScorer` spacing:")
            lines.append("")
            for h in report.held_decisions:
                lines.append(
                    f"- **[{h.final_editorial_score:.1f}]** {h.candidate.title} — "
                    f"_{'; '.join(h.rejection_reasons)}_"
                )
            lines.append("")
    else:
        lines.extend(["## Selected Execution Packages", ""])
        for pkg in report.selected_packages:
            dec = pkg.decision
            cand = dec.candidate
            plan = pkg.physical_plan
            win = pkg.winning_draft
            lines.extend(
                [
                    f"### #{dec.rank} [{dec.verdict}] {cand.title}",
                    "",
                    f"- **Final Editorial Score**: **{dec.final_editorial_score:.1f}/100** "
                    f"(Phoenix Quant: `{dec.phoenix.attention_score:.1f}`, Raw EV: `{dec.phoenix.raw_phoenix_ev:+.3f}`, Neg Risk: `{dec.phoenix.negative_risk_score:.0f}%`)",
                    f"- **Arbitrage Window**: `{dec.phoenix.arbitrage_window}` | **Archetype**: `{plan.archetype}` | **Audience**: `{plan.audience_bridge}`",
                    f"- **Format**: `{plan.post_format}` ({plan.target_post_count} post(s), max `{plan.max_weighted_chars_per_post}` weighted chars)",
                    f"- **Timing**: {plan.optimal_timing_note}",
                    f"- **Source**: [{cand.source}]({cand.url}) (`{cand.track}`)",
                    "",
                    "#### Physical Must-Include Blueprint",
                    "",
                    f"- **Visual Asset (`{plan.visual_type}`)**: {plan.visual_directive}",
                    f"- **Rendered PNG Card**: `{pkg.visual_card_path or 'none'}`",
                    f"- **Must-Include Metrics**: `{', '.join(plan.must_include_metrics) or 'none'}`",
                    f"- **Cashtags (<=2)**: `{' '.join(plan.must_include_cashtags) or 'none'}`",
                    f"- **Core Tension**: {plan.must_include_tension}",
                    f"- **Reply Catalyst**: {plan.must_include_reply_catalyst}",
                ]
            )
            if plan.scraped_figure_urls:
                lines.append("- **Scraped Primary Figures**:")
                for fg in plan.scraped_figure_urls:
                    lines.append(f"  - [{fg['caption'][:80]}]({fg['url']})")

            lines.extend(
                [
                    "",
                    f"#### Winning Copy (`{win.variant_name}` | Lint: `{'PASS' if win.lint.passed else 'WARN'}` | Draft Score: `{win.lint.draft_phoenix_score:.1f}`)",
                    "",
                ]
            )
            for p in win.posts:
                vis_note = " *(attach visual)*" if p.attach_visual else ""
                lines.extend(
                    [
                        f"**Post {p.index}/{len(win.posts)}** (`{p.weighted_chars}/{plan.max_weighted_chars_per_post}` weighted chars){vis_note}:",
                        "```text",
                        p.text,
                        "```",
                    ]
                )
            lines.extend(
                [
                    "**Reply #1 (Source Receipt)**:",
                    "```text",
                    win.reply_1_source_receipt,
                    "```",
                ]
            )
            if pkg.alternate_draft and pkg.alternate_draft.posts:
                lines.extend(
                    [
                        f"**Alternate Hook Variant (`{pkg.alternate_draft.variant_name}`, score `{pkg.alternate_draft.lint.draft_phoenix_score:.1f}`)**:",
                        "```text",
                        pkg.alternate_draft.posts[0].text,
                        "```",
                    ]
                )
            if pkg.first_2h_playbook:
                lines.append("#### First-2h Phoenix Execution Playbook")
                lines.append("")
                for step in pkg.first_2h_playbook:
                    lines.append(f"1. {step}")
            lines.append("")

    if report.dropped_decisions:
        lines.extend(
            [
                "## Rejected Candidates Audit Trail",
                "",
                "| Score | Track | Window | Title | Why Rejected |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for d in report.dropped_decisions[:12]:
            why = "; ".join(d.rejection_reasons[:2]).replace("|", "/")
            title_clean = d.candidate.title[:58].replace("|", "/")
            lines.append(
                f"| `{d.final_editorial_score:.1f}` | `{d.candidate.track}` | `{d.phoenix.arbitrage_window}` | "
                f"{title_clean} | {why[:95]} |"
            )

    return "\n".join(lines).strip() + "\n"


def run_editorial_cycle(
    *,
    trend_report_path: str,
    state_db_path: str,
    output_json_path: str,
    output_md_path: str,
    cards_dir: str,
    llm_client: DualLLMClient | None = None,
    fetch_live_evidence: bool = True,
    enable_jina_fallback: bool = True,
    render_visual_cards: bool = True,
    min_publish_score: float = 68.0,
    min_sniper_score: float = 60.0,
    max_selected_per_cycle: int = 2,
    max_daily_root_posts: int = 3,
    min_post_spacing_hours: float = 4.0,
    breaking_override_score: float = 86.0,
    topic_cooldown_hours: int = 72,
    max_weighted_chars: int = 280,
    trigger_reason: str = "manual",
    record_decisions_in_state: bool = True,
    http_session: Any | None = None,
    telegram_session: Any | None = None,
    now_utc: datetime | None = None,
) -> tuple[EditorialReport, str]:
    """Execute one full end-to-end editorial arbitration, drafting, linting, and card-rendering cycle."""
    now = now_utc or datetime.now(timezone.utc)
    state_store = EditorialStateStore(state_db_path)
    llm = llm_client or DualLLMClient()

    raw_report = load_trend_report_file(trend_report_path)
    candidates, report_gen_at = extract_candidates_from_report(raw_report, now_utc=now)

    posts_today_before = state_store.count_recent_posts(hours=24, now_utc=now)
    hours_since_last = state_store.hours_since_last_post(now_utc=now)

    # Harvest public physical evidence for the top candidates (capped at 16 to protect VPS bandwidth)
    candidates.sort(key=lambda c: (c.upstream_primary_score, c.db_relevance_score), reverse=True)
    harvest_pool = candidates[:16]
    candidates_with_evidence = [
        (
            cand,
            harvest_evidence_for_candidate(
                cand,
                fetch_live=fetch_live_evidence,
                enable_jina_fallback=enable_jina_fallback,
                session=http_session,
            ),
        )
        for cand in harvest_pool
    ]

    selected, held, dropped, decision_status = arbitrate_candidates(
        candidates_with_evidence,
        state_store=state_store,
        llm_client=llm,
        min_publish_score=min_publish_score,
        min_sniper_score=min_sniper_score,
        max_selected_per_cycle=max_selected_per_cycle,
        max_daily_root_posts=max_daily_root_posts,
        min_post_spacing_hours=min_post_spacing_hours,
        breaking_override_score=breaking_override_score,
        topic_cooldown_hours=topic_cooldown_hours,
        now_utc=now,
    )

    packages: list[EditorialPackage] = []
    for dec in selected:
        pkg = architect_editorial_package(
            dec,
            llm_client=llm,
            max_weighted_chars=max_weighted_chars,
            now_utc=now,
        )
        if render_visual_cards and pkg.physical_plan.visual_type != "NONE_TEXT_REPLY":
            ts_tag = now.strftime("%Y%m%d_%H%M%S")
            card_path = os.path.join(cards_dir, f"card_{ts_tag}_{dec.candidate.candidate_id}.png")
            try:
                pkg.visual_card_path = render_visual_card_png(
                    pkg.visual_card_spec,
                    output_path=card_path,
                    archetype=pkg.physical_plan.archetype,
                )
            except Exception as exc:
                log.warning("Visual card rendering failed for %s: %s", dec.candidate.candidate_id, exc)

        if record_decisions_in_state:
            state_store.record_selected_decision(
                candidate_id=dec.candidate.candidate_id,
                canonical_url=dec.candidate.canonical_url,
                cluster_id=dec.candidate.cluster_id,
                title=dec.candidate.title,
                domain=dec.candidate.domain,
                archetype=dec.phoenix.archetype,
                cashtags=dec.phoenix.extracted_cashtags,
                entities=dec.phoenix.extracted_entities,
                verdict=dec.verdict,
                editorial_score=dec.final_editorial_score,
                phoenix_score=dec.phoenix.attention_score,
                decided_at_utc=now.isoformat(),
            )
        packages.append(pkg)

    report = EditorialReport(
        generated_at_utc=now.isoformat(),
        trigger_reason=trigger_reason,
        source_report_path=trend_report_path,
        source_report_generated_at=report_gen_at,
        llm_chain=llm.active_label(),
        decision_status=decision_status,
        total_candidates_evaluated=len(candidates_with_evidence),
        posts_today_before_run=posts_today_before,
        hours_since_last_root_post=hours_since_last,
        selected_packages=packages,
        held_decisions=held,
        dropped_decisions=dropped,
    )
    brief_md = render_editorial_brief_markdown(report)

    for target_path in (output_json_path, output_md_path):
        parent = os.path.dirname(os.path.abspath(target_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, indent=2, ensure_ascii=False)
    with open(output_md_path, "w", encoding="utf-8") as fh:
        fh.write(brief_md)

    deliver_editorial_report_to_telegram(report, brief_md, session=telegram_session)
    state_store.prune_old_history(retain_days=90)
    return report, brief_md


def _cmd_record_outcome(args: argparse.Namespace) -> None:
    store = EditorialStateStore(args.state_db)
    proxy = store.record_outcome(
        history_id=args.history_id,
        impressions=args.impressions,
        likes=args.likes,
        replies=args.replies,
        reposts=args.reposts,
        quotes=args.quotes,
        bookmarks=args.bookmarks,
        copy_links=args.copy_links,
        profile_clicks=args.profile_clicks,
        x_post_url=args.url or "",
    )
    print(f"Recorded outcome for history_id={args.history_id}: realized_phoenix_proxy={proxy:.2f} / 1k impressions")


def main() -> None:
    load_dotenv()
    _configure_logging()

    parser = argparse.ArgumentParser(
        description="X Editorial Engine — Decision Gate, Phoenix Simulator, Post Architect & Visual Card Generator"
    )
    sub = parser.add_subparsers(dest="subcommand")

    # Optional feedback subcommand to calibrate archetype performance from real X analytics
    rec = sub.add_parser("record-outcome", help="Record realized X post engagement metrics for calibration")
    rec.add_argument("--history-id", type=int, required=True)
    rec.add_argument("--impressions", type=int, required=True)
    rec.add_argument("--likes", type=int, default=0)
    rec.add_argument("--replies", type=int, default=0)
    rec.add_argument("--reposts", type=int, default=0)
    rec.add_argument("--quotes", type=int, default=0)
    rec.add_argument("--bookmarks", type=int, default=0)
    rec.add_argument("--copy-links", type=int, default=0)
    rec.add_argument("--profile-clicks", type=int, default=0)
    rec.add_argument("--url", type=str, default="")
    rec.add_argument("--state-db", type=str, default=os.getenv("STATE_DB_PATH", "./data/editorial_state.db"))

    parser.add_argument(
        "--report-path",
        type=str,
        default=os.getenv("TREND_REPORT_PATH", "../tech-trend-researcher/data/trend_report.json"),
        help="Path to tech-trend-researcher's trend_report.json",
    )
    parser.add_argument("--once", action="store_true", help="Run one editorial cycle and exit")
    parser.add_argument("--no-llm", action="store_true", help="Run deterministically without LLM calls")
    parser.add_argument("--no-fetch", action="store_true", help="Skip live HTTP source evidence harvesting")
    parser.add_argument("--no-card", action="store_true", help="Skip Pillow PNG visual card rendering")
    parser.add_argument("--dry-run", action="store_true", help="Do not persist selected decisions into cooldown DB")
    args = parser.parse_args()

    if args.subcommand == "record-outcome":
        _cmd_record_outcome(args)
        return

    state_db = os.getenv("STATE_DB_PATH", "./data/editorial_state.db")
    out_json = os.getenv("OUTPUT_JSON_PATH", "./data/editorial_report.json")
    out_md = os.getenv("OUTPUT_MD_PATH", "./data/editorial_brief.md")
    cards_dir = os.getenv("VISUAL_CARDS_DIR", "./data/cards")
    hb_file = os.getenv("HEALTHCHECK_FILE", "./data/heartbeat.txt")

    llm_client = DualLLMClient(provider="none") if args.no_llm else DualLLMClient()
    log.info("Configured LLM chain: %s", llm_client.active_label())
    log.info("Watching trend report: %s", args.report_path)

    def _execute(reason: str) -> None:
        run_editorial_cycle(
            trend_report_path=args.report_path,
            state_db_path=state_db,
            output_json_path=out_json,
            output_md_path=out_md,
            cards_dir=cards_dir,
            llm_client=llm_client,
            fetch_live_evidence=(not args.no_fetch) and _env_bool("ENABLE_LIVE_EVIDENCE_FETCH", True),
            enable_jina_fallback=_env_bool("ENABLE_JINA_READER", True),
            render_visual_cards=(not args.no_card) and _env_bool("ENABLE_VISUAL_CARDS", True),
            min_publish_score=float(os.getenv("MIN_PUBLISH_SCORE", "68.0")),
            min_sniper_score=float(os.getenv("MIN_SNIPER_SCORE", "60.0")),
            max_selected_per_cycle=int(os.getenv("MAX_SELECTED_PER_CYCLE", "2")),
            max_daily_root_posts=int(os.getenv("MAX_DAILY_ROOT_POSTS", "3")),
            min_post_spacing_hours=float(os.getenv("MIN_POST_SPACING_HOURS", "4.0")),
            breaking_override_score=float(os.getenv("BREAKING_OVERRIDE_SCORE", "86.0")),
            topic_cooldown_hours=int(os.getenv("TOPIC_COOLDOWN_HOURS", "72")),
            max_weighted_chars=int(os.getenv("MAX_POST_CHARS", "280")),
            trigger_reason=reason,
            record_decisions_in_state=not args.dry_run,
        )

    daemon_enabled = (not args.once) and _env_bool("DAEMON_MODE", True)
    if not daemon_enabled:
        _execute("manual_once")
        touch_heartbeat(hb_file)
        return

    watcher = TrendReportWatcher(args.report_path, EditorialStateStore(state_db))
    run_editorial_daemon(
        cycle_callback=_execute,
        watcher=watcher,
        poll_seconds=int(os.getenv("REPORT_WATCH_POLL_SECONDS", "20")),
        heartbeat_path=hb_file,
        run_on_startup=_env_bool("RUN_ON_STARTUP", True),
    )


if __name__ == "__main__":
    main()
