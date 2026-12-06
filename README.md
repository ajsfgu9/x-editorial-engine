# X Editorial Engine

The missing **Stage 3 (Decide What to Write + Decide What Physically Goes Into the Post)** built specifically to consume `trend_report.json` from [`tech-trend-researcher`](https://github.com/ajsfgu9/tech-trend-researcher).

## Why `tech-trend-researcher` Alone Isn't Enough

`tech-trend-researcher` surfaces up to 12 live external trends (`Output 1`), 6–15 database matches (`Track 2A`), and 3 pre-viral picks (`Track 2B`) every cycle—many scoring `70–90+`. Posting all of them destroys X reach because:

1. **Late/Saturated Trap**: A `92`-score trend already 18 hours old across 3 platforms gets buried if posted as an original root tweet—it should be a **Sniper Reply**, **Quote Tweet**, or **Drop**.
2. **AuthorDiversity Cannibalization**: X's 2026 Phoenix `AuthorDiversityScorer` exponentially decays your own reach if you post back-to-back within a few hours.
3. **Empty-Evidence Trap**: Stories without extractable numbers, physical deltas, or visualizable figures fail to trigger X's highest-weighted action (`share_via_copy_link = +20.0`).
4. **Physical Execution Failures**: Root URLs, hashtag spam, >2 cashtags, AI-slop openers, or exceeding X's 280 weighted-character free-tier limit kill distribution before a post clears the 2-hour cold-start window.

---

## Architecture

| Module | Role |
| --- | --- |
| `src/report_loader.py` | Normalizes **Output 1**, **Track 2A**, and **Track 2B** from `trend_report.json` and fuses external cluster velocity onto matching Track 2A items without duplicates. |
| `src/evidence_harvester.py` | Public-only source deep extractor (direct HTML, arXiv abstract + HTML figures, GitHub README, optional public Jina Reader fallback — zero cookies or paywall hacks). Extracts grounded `MetricFact` values, comparisons, HTML tables, and primary figure URLs. |
| `src/phoenix_scorer.py` | Reverse-engineered **2026 X Phoenix (`xai-org/x-algorithm`)** attention simulator (`copy_link +20`, `mutual_reply +20`, `reply +5`, `quote +5`, `dm_share +5`, `follow +4`, `not_interested -53.07`, `mute -58.8`), `AuthorDiversityScorer` decay, and **Arbitrage Window** classifier (`FIRST_MOVER`, `RISING_WAVE`, `CONTESTED_PEAK`, `SATURATED_LATE`, `WEAK_NOISE`). |
| `src/editorial_gate.py` | 6-gate Multi-Candidate Arbitrator: 72h SQLite cooldown dedup, PR-fluff & empty-evidence rejection, window-based action routing, single-batch LLM Managing Editor tie-breaker, portfolio diversity, cadence/spacing holds, and **No-Post Discipline** (`NO_POST_WORTHY` when nothing clears the bar). |
| `src/post_architect.py` | Decides the exact **Physical Payload Plan** (format, visual type, required grounded metrics, <=2 cashtags, tension, reply catalyst), writes **Variant A (Quant Shock)** + **Variant B (Contrarian Bottleneck)** + **Reply #1 Source Receipt**, and runs a bounded **Lint -> Surgical Auto-Repair** loop. |
| `src/post_linter.py` | Deterministic X pre-flight linter: exact X weighted char count (`<=280`, URLs=23, wide/CJK/emoji=2), zero root URL, zero hashtags, `<=2` cashtags, AI-slop banlist, and ungrounded-number hallucination detector. |
| `src/visual_card.py` | Lightweight Pillow (`<15 MB` RAM) dark-mode **1200×675** PNG infographic generator (KPI callout tiles + 3-row Baseline vs. Shift comparison table + source footer). |
| `src/telegram_notifier.py` | Delivers copy-paste-ready HTML briefs, uploads rendered PNG cards directly via `sendPhoto`, and attaches `editorial_brief.md` + `editorial_report.json`. |
| `src/daemon.py` | Lightweight `os.stat()` + SHA-256 watcher on `trend_report.json` that runs natively in `.venv`/systemd or inside Docker. |

---

## Quick Start (Native Python `.venv` — Recommended Alongside Non-Docker `tech-trend-researcher`)

```bash
git clone https://github.com/ajsfgu9/x-editorial-engine.git
cd x-editorial-engine

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
nano .env
```

Set `TREND_REPORT_PATH` in `.env` to your `tech-trend-researcher` output file (e.g. `/root/tech-trend-researcher/data/trend_report.json`), plus your `OPENROUTER_API_KEY` / `GEMINI_API_KEY` and Telegram credentials.

### Run Once (Test Immediately)

```bash
# Deterministic zero-API dry run (generates brief + PNG visual cards locally)
python -m src.main --once --no-llm --no-fetch --dry-run --report-path /path/to/trend_report.json

# Full live single cycle (harvests source evidence + LLM arbitration/writing + PNG card + Telegram)
python -m src.main --once --report-path /path/to/trend_report.json
```

### Run Continuously (Autonomous Watcher Daemon)

```bash
python -m src.main
```

Or deploy with Docker:

```bash
docker compose up -d --build
```

---

## Feedback & Calibration Loop

After posting a winning draft on X, log its realized 24h metrics so SQLite builds empirical archetype calibration adjustments (`-5` to `+5` pts) over time:

```bash
python -m src.main record-outcome \
  --history-id 1 \
  --impressions 48500 \
  --replies 42 \
  --quotes 14 \
  --bookmarks 110 \
  --copy-links 29 \
  --likes 340 \
  --url "https://x.com/yourhandle/status/123456789"
```

---

## Run Unit & End-to-End Tests

```bash
pytest -v
```
