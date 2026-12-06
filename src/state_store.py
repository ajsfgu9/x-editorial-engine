"""SQLite WAL state store for cooldown memory, AuthorDiversity spacing, watermarks, and X outcome feedback."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any


class EditorialStateStore:
    """Persistent SQLite WAL store governing topic cooldowns, post cadence, and performance feedback."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS engine_state (
                    state_key TEXT PRIMARY KEY,
                    state_value TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS editorial_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    candidate_id TEXT NOT NULL,
                    canonical_url TEXT NOT NULL,
                    cluster_id TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    domain TEXT NOT NULL DEFAULT '',
                    archetype TEXT NOT NULL DEFAULT '',
                    cashtags_json TEXT NOT NULL DEFAULT '[]',
                    entities_json TEXT NOT NULL DEFAULT '[]',
                    verdict TEXT NOT NULL,
                    editorial_score REAL NOT NULL DEFAULT 0.0,
                    phoenix_score REAL NOT NULL DEFAULT 0.0,
                    decided_at_utc TEXT NOT NULL,
                    published_at_utc TEXT,
                    x_post_url TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_ed_hist_url
                    ON editorial_history (canonical_url, decided_at_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_ed_hist_verdict_time
                    ON editorial_history (verdict, decided_at_utc DESC);

                CREATE TABLE IF NOT EXISTS post_outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    history_id INTEGER NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    impressions INTEGER NOT NULL DEFAULT 0,
                    likes INTEGER NOT NULL DEFAULT 0,
                    replies INTEGER NOT NULL DEFAULT 0,
                    reposts INTEGER NOT NULL DEFAULT 0,
                    quotes INTEGER NOT NULL DEFAULT 0,
                    bookmarks INTEGER NOT NULL DEFAULT 0,
                    copy_links INTEGER NOT NULL DEFAULT 0,
                    profile_clicks INTEGER NOT NULL DEFAULT 0,
                    realized_phoenix_proxy REAL NOT NULL DEFAULT 0.0,
                    FOREIGN KEY (history_id) REFERENCES editorial_history(id)
                );
                """
            )

    def get_state(self, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_value FROM engine_state WHERE state_key = ?",
                (key,),
            ).fetchone()
            return str(row["state_value"]) if row else None

    def set_state(self, key: str, value: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO engine_state (state_key, state_value, updated_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(state_key) DO UPDATE SET
                    state_value = excluded.state_value,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (key, value, now_iso),
            )

    def record_selected_decision(
        self,
        *,
        candidate_id: str,
        canonical_url: str,
        cluster_id: str,
        title: str,
        domain: str,
        archetype: str,
        cashtags: list[str],
        entities: list[str],
        verdict: str,
        editorial_score: float,
        phoenix_score: float,
        decided_at_utc: str | None = None,
    ) -> int:
        ts = decided_at_utc or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO editorial_history (
                    candidate_id, canonical_url, cluster_id, title, domain,
                    archetype, cashtags_json, entities_json, verdict,
                    editorial_score, phoenix_score, decided_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate_id,
                    canonical_url,
                    cluster_id or "",
                    title,
                    domain or "",
                    archetype or "",
                    json.dumps(cashtags),
                    json.dumps(entities),
                    verdict,
                    float(editorial_score),
                    float(phoenix_score),
                    ts,
                ),
            )
            return int(cur.lastrowid or 0)

    def get_recent_selected(
        self,
        lookback_hours: int = 72,
        verdicts: tuple[str, ...] = ("PUBLISH_ROOT", "QUOTE_TWEET", "SNIPER_REPLY"),
        now_utc: datetime | None = None,
    ) -> list[dict[str, Any]]:
        now = now_utc or datetime.now(timezone.utc)
        cutoff = (now - timedelta(hours=max(1, int(lookback_hours)))).isoformat()
        placeholders = ",".join("?" for _ in verdicts)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM editorial_history
                WHERE decided_at_utc >= ? AND verdict IN ({placeholders})
                ORDER BY decided_at_utc DESC
                """,
                (cutoff, *verdicts),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            try:
                d["cashtags"] = json.loads(d.get("cashtags_json") or "[]")
            except Exception:
                d["cashtags"] = []
            try:
                d["entities"] = json.loads(d.get("entities_json") or "[]")
            except Exception:
                d["entities"] = []
            results.append(d)
        return results

    def count_recent_posts(
        self,
        hours: int = 24,
        verdicts: tuple[str, ...] = ("PUBLISH_ROOT", "QUOTE_TWEET"),
        now_utc: datetime | None = None,
    ) -> int:
        return len(self.get_recent_selected(lookback_hours=hours, verdicts=verdicts, now_utc=now_utc))

    def hours_since_last_post(
        self,
        verdicts: tuple[str, ...] = ("PUBLISH_ROOT", "QUOTE_TWEET"),
        now_utc: datetime | None = None,
    ) -> float | None:
        now = now_utc or datetime.now(timezone.utc)
        placeholders = ",".join("?" for _ in verdicts)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT decided_at_utc FROM editorial_history
                WHERE verdict IN ({placeholders})
                ORDER BY decided_at_utc DESC
                LIMIT 1
                """,
                verdicts,
            ).fetchone()
        if not row or not row["decided_at_utc"]:
            return None
        try:
            dt = datetime.fromisoformat(str(row["decided_at_utc"]).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return max(0.0, (now - dt).total_seconds() / 3600.0)
        except ValueError:
            return None

    def record_outcome(
        self,
        *,
        history_id: int,
        impressions: int,
        likes: int = 0,
        replies: int = 0,
        reposts: int = 0,
        quotes: int = 0,
        bookmarks: int = 0,
        copy_links: int = 0,
        profile_clicks: int = 0,
        x_post_url: str = "",
    ) -> float:
        """Record realized X post engagement to compute empirical Phoenix realized score."""
        now_iso = datetime.now(timezone.utc).isoformat()
        denom = max(100.0, float(impressions))
        # Phoenix-weighted engagement rate per 1k impressions
        weighted_actions = (
            20.0 * copy_links
            + 5.0 * replies
            + 5.0 * quotes
            + 4.0 * bookmarks
            + 1.0 * reposts
            + 0.708 * likes
            + 2.0 * profile_clicks
        )
        realized_proxy = round((weighted_actions / denom) * 1000.0, 2)

        with self._connect() as conn:
            if x_post_url:
                conn.execute(
                    "UPDATE editorial_history SET x_post_url = ?, published_at_utc = COALESCE(published_at_utc, ?) WHERE id = ?",
                    (x_post_url, now_iso, int(history_id)),
                )
            conn.execute(
                """
                INSERT INTO post_outcomes (
                    history_id, recorded_at_utc, impressions, likes, replies,
                    reposts, quotes, bookmarks, copy_links, profile_clicks,
                    realized_phoenix_proxy
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(history_id),
                    now_iso,
                    int(impressions),
                    int(likes),
                    int(replies),
                    int(reposts),
                    int(quotes),
                    int(bookmarks),
                    int(copy_links),
                    int(profile_clicks),
                    realized_proxy,
                ),
            )
        return realized_proxy

    def get_archetype_calibration_boosts(self, min_samples: int = 3) -> dict[str, float]:
        """Compute bounded empirical calibration adjustments (-5 to +5 pts) per archetype from logged outcomes."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT h.archetype, o.realized_phoenix_proxy
                FROM post_outcomes o
                JOIN editorial_history h ON h.id = o.history_id
                WHERE h.archetype != ''
                """
            ).fetchall()
        if len(rows) < min_samples:
            return {}

        all_vals = [float(r["realized_phoenix_proxy"]) for r in rows]
        global_mean = sum(all_vals) / max(1, len(all_vals))
        by_arch: dict[str, list[float]] = {}
        for r in rows:
            by_arch.setdefault(str(r["archetype"]), []).append(float(r["realized_phoenix_proxy"]))

        boosts: dict[str, float] = {}
        for arch, vals in by_arch.items():
            if len(vals) < min_samples or global_mean <= 0:
                continue
            rel_lift = (sum(vals) / len(vals) - global_mean) / global_mean
            boosts[arch] = round(max(-5.0, min(5.0, rel_lift * 6.0)), 2)
        return boosts

    def prune_old_history(self, retain_days: int = 90) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retain_days)).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM editorial_history WHERE decided_at_utc < ?",
                (cutoff,),
            )
            return cur.rowcount
