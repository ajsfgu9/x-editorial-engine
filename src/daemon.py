"""Fault-tolerant file-watcher daemon monitoring tech-trend-researcher's trend_report.json.

Uses lightweight `os.stat()` pre-checks + SHA-256 content fingerprinting persisted in
`EditorialStateStore`, so idle polls cost near-zero CPU/RAM and every new cycle written
by `tech-trend-researcher` triggers editorial arbitration automatically.
"""

from __future__ import annotations

import hashlib
import logging
import os
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from src.state_store import EditorialStateStore

log = logging.getLogger(__name__)


class TrendReportWatcher:
    """Watches trend_report.json for new content hashes with zero unnecessary disk reads."""

    STATE_KEY = "last_trend_report_sha256"

    def __init__(self, report_path: str, state_store: EditorialStateStore) -> None:
        self.report_path = report_path
        self.state_store = state_store
        self._last_stat_fp: str | None = None

    def _stat_fingerprint(self) -> str | None:
        if not self.report_path or not os.path.isfile(self.report_path):
            return None
        try:
            st = os.stat(self.report_path)
            return f"{st.st_mtime_ns}:{st.st_size}"
        except OSError:
            return None

    def _compute_file_sha256(self) -> str | None:
        if not self.report_path or not os.path.isfile(self.report_path):
            return None
        h = hashlib.sha256()
        try:
            with open(self.report_path, "rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            return h.hexdigest()
        except OSError as exc:
            log.warning("Could not hash %s: %s", self.report_path, exc)
            return None

    def check_and_mark_changed(self, force_inspect: bool = False) -> tuple[bool, str | None]:
        stat_fp = self._stat_fingerprint()
        if stat_fp is None:
            return False, None
        if not force_inspect and self._last_stat_fp == stat_fp:
            return False, self.state_store.get_state(self.STATE_KEY)

        self._last_stat_fp = stat_fp
        digest = self._compute_file_sha256()
        if not digest:
            return False, None

        saved = self.state_store.get_state(self.STATE_KEY)
        if saved != digest:
            self.state_store.set_state(self.STATE_KEY, digest)
            return True, digest[:12]
        return False, digest[:12]


def touch_heartbeat(heartbeat_path: str) -> None:
    if not heartbeat_path:
        return
    p = Path(heartbeat_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")


def run_editorial_daemon(
    cycle_callback: Callable[[str], None],
    watcher: TrendReportWatcher,
    *,
    poll_seconds: int = 20,
    heartbeat_path: str = "./data/heartbeat.txt",
    run_on_startup: bool = True,
    max_cycles: int | None = None,
) -> None:
    """Continuously watch trend_report.json and run editorial arbitration on every update."""
    poll_sec = max(1.0, float(poll_seconds))
    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        log.info("Received signal %s; shutting down editorial daemon gracefully.", signum)
        stop_event.set()

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    def _safe_run(reason: str) -> bool:
        try:
            cycle_callback(reason)
            return True
        except Exception:
            log.exception("Editorial cycle (%s) failed; daemon stays alive.", reason)
            return False

    log.info("Starting X Editorial Engine daemon (watching=%s, poll=%ds)", watcher.report_path, poll_seconds)

    changed, digest = watcher.check_and_mark_changed(force_inspect=True)
    if run_on_startup and os.path.isfile(watcher.report_path):
        _safe_run(f"startup:{digest or 'initial'}")
    elif changed and digest:
        _safe_run(f"report_update:{digest}")
    touch_heartbeat(heartbeat_path)

    cycles = 0
    while not stop_event.is_set() and (max_cycles is None or cycles < max_cycles):
        if stop_event.wait(timeout=poll_sec):
            break
        cycles += 1
        changed, digest = watcher.check_and_mark_changed()
        if changed and digest:
            log.info("Detected new trend_report.json (sha=%s); running editorial cycle.", digest)
            _safe_run(f"report_update:{digest}")
        touch_heartbeat(heartbeat_path)

    log.info("Editorial daemon stopped cleanly.")
