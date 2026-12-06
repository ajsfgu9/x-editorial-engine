"""HTML-escaped Telegram delivery for Editorial Briefs, native PNG Visual Cards (sendPhoto), and JSON/MD artifacts."""

from __future__ import annotations

import html
import io
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

from src.http_client import build_http_session
from src.models import EditorialReport

log = logging.getLogger(__name__)

TELEGRAM_MAX_MSG_LEN = 3900


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=False)


def format_editorial_telegram_html(report: EditorialReport) -> str:
    """Format an EditorialReport into copy-paste-ready Telegram HTML."""
    lines: list[str] = [
        f"🧠 <b>X EDITORIAL ENGINE</b> (<code>{_esc(report.decision_status)}</code>)",
        f"🕒 <code>{_esc(report.generated_at_utc)}</code> | Trigger: <code>{_esc(report.trigger_reason)}</code>",
        (
            f"📊 Evaluated: <code>{report.total_candidates_evaluated}</code> | "
            f"Selected: <code>{len(report.selected_packages)}</code> | "
            f"Held: <code>{len(report.held_decisions)}</code> | "
            f"Dropped: <code>{len(report.dropped_decisions)}</code>"
        ),
        "",
    ]

    if not report.selected_packages:
        lines.append("🛑 <b>NO POST RECOMMENDED THIS CYCLE</b>")
        if report.held_decisions:
            lines.append("<i>High-conviction candidates were held to protect X Phoenix AuthorDiversity spacing:</i>")
            for h in report.held_decisions[:3]:
                reason = "; ".join(h.rejection_reasons[:2])
                lines.append(
                    f"• <b>[{h.final_editorial_score:.1f}]</b> {_esc(h.candidate.title[:80])}\n"
                    f"  └ Hold: <code>{_esc(reason[:140])}</code>"
                )
    else:
        for pkg in report.selected_packages:
            dec = pkg.decision
            cand = dec.candidate
            plan = pkg.physical_plan
            win = pkg.winning_draft
            tags = " ".join(plan.must_include_cashtags) or "-"
            metrics_str = ", ".join(plan.must_include_metrics[:4]) or "none"

            lines.extend(
                [
                    "━━━━━━━━━━━━━━━━━━━━",
                    f"🎯 <b>#{dec.rank} [{_esc(dec.verdict)} | {dec.final_editorial_score:.1f}/100]</b>",
                    f"<b>{_esc(cand.title[:110])}</b>",
                    (
                        f"• Format: <code>{_esc(plan.post_format)}</code> | "
                        f"Window: <code>{_esc(dec.phoenix.arbitrage_window)}</code> | "
                        f"Cashtags: <code>{_esc(tags)}</code>"
                    ),
                    (
                        f"• Phoenix EV: <code>{dec.phoenix.raw_phoenix_ev:+.2f}</code> | "
                        f"Neg Risk: <code>{dec.phoenix.negative_risk_score:.0f}%</code> | "
                        f"Lint: <code>{'PASS' if win.lint.passed else 'WARN'} ({win.lint.draft_phoenix_score:.0f})</code>"
                    ),
                    f"• <b>Physical Must-Include Metrics:</b> <code>{_esc(metrics_str)}</code>",
                    f"• <b>Visual Spec ({_esc(plan.visual_type)}):</b> {_esc(plan.visual_directive[:180])}",
                ]
            )
            if plan.scraped_figure_urls:
                fig_url = plan.scraped_figure_urls[0]["url"]
                lines.append(
                    f'• <b>Scraped Source Figure:</b> <a href="{html.escape(fig_url, quote=True)}">Open Primary Figure</a>'
                )
            lines.append(f"• <b>Timing:</b> {_esc(plan.optimal_timing_note)}")
            lines.append("")
            lines.append(f"✍️ <b>WINNING DRAFT ({_esc(win.variant_name)}) — COPY-PASTE READY:</b>")
            for p in win.posts:
                vis_badge = " [ATTACH VISUAL]" if p.attach_visual else ""
                lines.append(
                    f"<b>Post {p.index}/{len(win.posts)}</b> "
                    f"(<code>{p.weighted_chars}/{plan.max_weighted_chars_per_post} chars</code>){vis_badge}:\n"
                    f"<pre>{_esc(p.text)}</pre>"
                )
            lines.append(
                f"🔗 <b>Reply #1 (Source Receipt):</b>\n<pre>{_esc(win.reply_1_source_receipt)}</pre>"
            )

            if pkg.alternate_draft and pkg.alternate_draft.posts:
                alt = pkg.alternate_draft
                lines.append(
                    f"🔀 <b>Alt Hook ({_esc(alt.variant_name)}, score {alt.lint.draft_phoenix_score:.0f}):</b>\n"
                    f"<i>{_esc(alt.posts[0].text)}</i>"
                )

            if pkg.first_2h_playbook:
                lines.append("⚡ <b>First-2h Phoenix Playbook:</b>")
                for step in pkg.first_2h_playbook[:3]:
                    lines.append(f"• {_esc(step[:160])}")
            lines.append("")

    if report.dropped_decisions:
        lines.extend(
            [
                "━━━━━━━━━━━━━━━━━━━━",
                "🗑 <b>TOP REJECTED CANDIDATES (WHY WE SKIPPED):</b>",
            ]
        )
        for d in report.dropped_decisions[:5]:
            why_no = "; ".join(d.rejection_reasons[:2]) or "Below threshold"
            lines.append(
                f"• <code>{d.final_editorial_score:.1f}</code> {_esc(d.candidate.title[:70])} — "
                f"<i>{_esc(why_no[:120])}</i>"
            )

    return "\n".join(lines).strip()


def _chunk_html_lines(text: str, max_len: int = TELEGRAM_MAX_MSG_LEN) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    buf: list[str] = []
    cur_len = 0
    for line in text.splitlines(keepends=True):
        if cur_len + len(line) > max_len and buf:
            chunks.append("".join(buf).rstrip())
            buf = [line]
            cur_len = len(line)
        else:
            buf.append(line)
            cur_len += len(line)
    if buf:
        chunks.append("".join(buf).rstrip())
    return chunks


def send_telegram_message(
    bot_token: str,
    chat_id: str,
    html_text: str,
    session: Any | None = None,
) -> bool:
    if not bot_token or not chat_id:
        return False
    http = session or build_http_session()
    api_url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    all_ok = True
    for chunk in _chunk_html_lines(html_text):
        try:
            resp = http.post(
                api_url,
                json={
                    "chat_id": chat_id,
                    "text": chunk,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=20,
            )
            if not resp.ok:
                log.warning("Telegram sendMessage HTTP %s: %s", resp.status_code, resp.text[:200])
                all_ok = False
        except Exception as exc:
            log.warning("Telegram sendMessage failed: %s", exc)
            all_ok = False
    return all_ok


def send_telegram_photo(
    bot_token: str,
    chat_id: str,
    photo_path: str,
    caption: str = "",
    session: Any | None = None,
) -> bool:
    if not bot_token or not chat_id or not photo_path or not os.path.isfile(photo_path):
        return False
    http = session or build_http_session()
    api_url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
    try:
        with open(photo_path, "rb") as fh:
            img_bytes = fh.read()
        bio = io.BytesIO(img_bytes)
        bio.name = os.path.basename(photo_path)
        resp = http.post(
            api_url,
            data={"chat_id": chat_id, "caption": caption[:900]},
            files={"photo": (bio.name, bio, "image/png")},
            timeout=30,
        )
        if not resp.ok:
            log.warning("Telegram sendPhoto HTTP %s: %s", resp.status_code, resp.text[:200])
            return False
        return True
    except Exception as exc:
        log.warning("Telegram sendPhoto failed: %s", exc)
        return False


def send_telegram_document(
    bot_token: str,
    chat_id: str,
    filename: str,
    content_str: str,
    caption: str = "",
    session: Any | None = None,
) -> bool:
    if not bot_token or not chat_id:
        return False
    http = session or build_http_session()
    api_url = f"https://api.telegram.org/bot{bot_token}/sendDocument"
    bio = io.BytesIO(content_str.encode("utf-8"))
    bio.name = filename
    try:
        resp = http.post(
            api_url,
            data={"chat_id": chat_id, "caption": caption[:900]},
            files={"document": (filename, bio, "text/plain")},
            timeout=30,
        )
        if not resp.ok:
            log.warning("Telegram sendDocument HTTP %s: %s", resp.status_code, resp.text[:200])
            return False
        return True
    except Exception as exc:
        log.warning("Telegram sendDocument failed: %s", exc)
        return False


def deliver_editorial_report_to_telegram(
    report: EditorialReport,
    brief_md: str,
    *,
    bot_token: str | None = None,
    chat_id: str | None = None,
    send_documents: bool | None = None,
    notify_on_no_post: bool | None = None,
    session: Any | None = None,
) -> bool:
    enabled = os.getenv("ENABLE_TELEGRAM_NOTIFY", "true").strip().lower() in ("1", "true", "yes", "on")
    if not enabled and bot_token is None:
        return False

    if notify_on_no_post is None:
        notify_on_no_post = os.getenv("NOTIFY_ON_NO_POST", "false").strip().lower() in ("1", "true", "yes", "on")
    if not report.selected_packages and not notify_on_no_post:
        log.info("No selected posts (%s) and NOTIFY_ON_NO_POST=false; skipping Telegram push.", report.decision_status)
        return False

    token = (bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
    target_chat = (chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")).strip()
    if not token or not target_chat:
        log.info("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set; skipping Telegram delivery.")
        return False

    if send_documents is None:
        send_documents = os.getenv("SEND_TELEGRAM_DOCUMENTS", "true").strip().lower() in ("1", "true", "yes", "on")

    msg_html = format_editorial_telegram_html(report)
    ok = send_telegram_message(token, target_chat, msg_html, session=session)

    # Upload rendered 1200x675 PNG visual cards directly so operator can tap-save and post on X
    for pkg in report.selected_packages:
        if pkg.visual_card_path and os.path.isfile(pkg.visual_card_path):
            cap = f"#{pkg.decision.rank} Visual Card ({pkg.decision.verdict}): {pkg.decision.candidate.title[:120]}"
            send_telegram_photo(token, target_chat, pkg.visual_card_path, caption=cap, session=session)

    if send_documents:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        send_telegram_document(
            token,
            target_chat,
            f"editorial_brief_{ts}.md",
            brief_md,
            caption=f"X Editorial Brief ({report.decision_status})",
            session=session,
        )
        send_telegram_document(
            token,
            target_chat,
            f"editorial_report_{ts}.json",
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            caption=f"X Editorial JSON ({report.decision_status})",
            session=session,
        )
    return ok
