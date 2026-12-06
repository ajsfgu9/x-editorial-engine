"""Public-only Evidence Harvester: extracts verifiable metrics, figures, tables & quotes from source URLs.

Design constraints:
- Strictly public HTTP fetching (zero cookies, zero paywall bypassing, zero Google News fallback).
- Special fast-paths for arXiv (abstract + arXiv HTML figures) and GitHub (README/release notes).
- Optional public Jina Reader fallback (`https://r.jina.ai/<url>`) when static HTML is JS-rendered.
- Extracts concrete `MetricFact` items with surrounding sentence context so the Post Architect and
  Pre-Flight Linter can enforce 100% grounded numbers (zero hallucinated stats).
"""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

from src.http_client import build_http_session
from src.models import CandidateItem, EvidenceBundle, FigureCandidate, MetricFact

log = logging.getLogger(__name__)

# Matches concrete engineering, financial, and clinical benchmarks (excludes bare years like 2026)
METRIC_PATTERN = re.compile(
    r"(?:"
    r"\$\d+(?:,\d{3})*(?:\.\d+)?\s*(?:[BMK]\b|billion\b|million\b|trillion\b|/[a-zA-Z0-9]+)"
    r"|\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:%"
    r"|x\b|×|nm\b|um\b|µm\b|mm\b|gb\b|tb\b|pb\b|mb\b|kb\b"
    r"|gb/s\b|tb/s\b|gbps\b|tbps\b|mw\b|gw\b|kw\b|w\b|kv\b|pj/bit\b|fj/bit\b"
    r"|ms\b|us\b|µs\b|ns\b|tflops\b|pflops\b|tops\b|ghz\b|mhz\b"
    r"|tok/s\b|tokens/s\b|tokens/sec\b|fps\b|qubits?\b|reticles?\b|layers?\b"
    r"|wph\b|wafer(?:s)?/hr\b|billion\b|million\b|trillion\b)"
    r"|\bphase\s*[123]\b"
    r"|\b0\.\d{2}\s*na\b"
    r")",
    re.IGNORECASE,
)

COMPARISON_RE = re.compile(
    r"([^.!?\n]{15,180}\b(?:vs\.?|versus|compared to|compared with|outperforms?|replaces?|faster than|cheaper than|lower than|up from|down from)\b[^.!?\n]{10,160})",
    re.IGNORECASE,
)

ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE)
GITHUB_REPO_RE = re.compile(r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", re.IGNORECASE)

BAD_IMG_HINTS = (
    "logo",
    "avatar",
    "icon",
    "favicon",
    "sprite",
    "badge",
    "shield",
    "gravatar",
    "pixel",
    "tracker",
    "banner-ad",
    "social",
    "author",
    "profile",
    "emoji",
)


def _split_sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(s.strip()) >= 15]


def extract_metrics_with_context(text: str, origin: str = "source", limit: int = 12) -> list[MetricFact]:
    """Extract verifiable numeric metrics paired with the exact sentence that grounds them."""
    facts: list[MetricFact] = []
    seen_keys: set[str] = set()
    for sent in _split_sentences(text):
        matches = METRIC_PATTERN.findall(sent)
        if not matches:
            continue
        for raw_m in matches:
            val = re.sub(r"\s+", " ", raw_m.strip())
            key = val.lower()
            if not val or key in seen_keys:
                continue
            seen_keys.add(key)
            facts.append(MetricFact(value=val, context=sent[:220], origin=origin))
            if len(facts) >= limit:
                return facts
    return facts


def extract_comparisons(text: str, limit: int = 5) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for m in COMPARISON_RE.findall(text or ""):
        cleaned = re.sub(r"\s+", " ", m.strip())
        key = cleaned.lower()[:60]
        if len(cleaned) >= 25 and key not in seen:
            seen.add(key)
            found.append(cleaned[:220])
        if len(found) >= limit:
            break
    return found


def _extract_html_artifacts(html_text: str, base_url: str) -> tuple[str, list[FigureCandidate], list[list[str]]]:
    soup = BeautifulSoup(html_text, "html.parser")

    # Remove non-content elements
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    figures: list[FigureCandidate] = []
    seen_img_urls: set[str] = set()

    # 1. Explicit <figure> tags (highest quality — arXiv HTML, technical blogs, research posts)
    for fig in soup.find_all("figure"):
        img = fig.find("img")
        if not img:
            continue
        src = str(img.get("src") or img.get("data-src") or "").strip()
        if not src or src.startswith("data:"):
            continue
        full_url = urljoin(base_url, src)
        low_url = full_url.lower()
        if any(bad in low_url for bad in BAD_IMG_HINTS) or full_url in seen_img_urls:
            continue
        cap_tag = fig.find("figcaption")
        caption = re.sub(r"\s+", " ", cap_tag.get_text(" ", strip=True)) if cap_tag else ""
        alt = str(img.get("alt") or "").strip()
        seen_img_urls.add(full_url)
        figures.append(FigureCandidate(url=full_url, caption=caption[:220], alt=alt[:160], source_hint="figure_tag"))
        if len(figures) >= 5:
            break

    # 2. Fallback standalone content <img> tags with descriptive alt/caption or chart filename
    if len(figures) < 3:
        for img in soup.find_all("img"):
            src = str(img.get("src") or img.get("data-src") or "").strip()
            if not src or src.startswith("data:"):
                continue
            full_url = urljoin(base_url, src)
            low_url = full_url.lower()
            if any(bad in low_url for bad in BAD_IMG_HINTS) or full_url in seen_img_urls:
                continue
            alt = str(img.get("alt") or "").strip()
            width = str(img.get("width") or "").strip()
            if width.isdigit() and int(width) < 180:
                continue
            is_likely_chart = any(
                k in (low_url + " " + alt.lower())
                for k in ("fig", "chart", "graph", "bench", "arch", "diagram", "table", "plot", "die", "perf", "latency", "yield")
            )
            if is_likely_chart or len(alt) >= 18:
                seen_img_urls.add(full_url)
                figures.append(FigureCandidate(url=full_url, caption=alt[:200], alt=alt[:160], source_hint="content_img"))
            if len(figures) >= 5:
                break

    # 3. Extract first compact HTML table (<= 6 rows) if present
    table_rows: list[list[str]] = []
    for table in soup.find_all("table"):
        rows: list[list[str]] = []
        for tr in table.find_all("tr")[:6]:
            cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True))[:60] for c in tr.find_all(["th", "td"])[:5]]
            if any(cells):
                rows.append(cells)
        if len(rows) >= 2:
            table_rows = rows
            break

    # 4. Extract clean article body text
    article_root = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs = [
        re.sub(r"\s+", " ", p.get_text(" ", strip=True))
        for p in article_root.find_all(["h1", "h2", "h3", "p", "li"])
        if len(p.get_text(" ", strip=True)) >= 25
    ]
    body_text = "\n".join(paragraphs)
    if len(body_text) < 250:
        body_text = re.sub(r"\s+", " ", article_root.get_text(" ", strip=True))

    return body_text[:8000], figures, table_rows


def _fetch_arxiv_evidence(
    arxiv_id: str,
    session: requests.Session,
    timeout: int = 12,
) -> tuple[str, list[FigureCandidate], list[list[str]], str]:
    """Fetch arXiv abstract page plus optional arXiv HTML version for native figures/tables."""
    text_chunks: list[str] = []
    figures: list[FigureCandidate] = []
    tables: list[list[str]] = []
    status = "failed"

    try:
        abs_url = f"https://arxiv.org/abs/{arxiv_id}"
        resp = session.get(abs_url, timeout=timeout)
        if resp.status_code == 200:
            body, _, _ = _extract_html_artifacts(resp.text, abs_url)
            if body:
                text_chunks.append(body)
                status = "arxiv_ok"
    except Exception as exc:
        log.debug("arXiv abs fetch failed for %s: %s", arxiv_id, exc)

    # Probe arXiv HTML rendering for extractable paper figures & result tables
    try:
        html_url = f"https://arxiv.org/html/{arxiv_id}"
        h_resp = session.get(html_url, timeout=timeout)
        if h_resp.status_code == 200 and "<figure" in h_resp.text.lower():
            h_body, figs, tbls = _extract_html_artifacts(h_resp.text, html_url)
            figures.extend(figs)
            if tbls:
                tables = tbls
            if len(h_body) > len("\n".join(text_chunks)):
                text_chunks.append(h_body[:5000])
            status = "arxiv_ok"
    except Exception as exc:
        log.debug("arXiv HTML figure probe skipped for %s: %s", arxiv_id, exc)

    return "\n".join(text_chunks)[:8000], figures[:5], tables[:6], status


def _fetch_github_evidence(
    owner: str,
    repo: str,
    session: requests.Session,
    timeout: int = 12,
) -> tuple[str, list[FigureCandidate], list[list[str]], str]:
    """Fetch public GitHub README via raw URLs (zero auth required for public repos)."""
    repo_clean = repo.removesuffix(".git")
    for branch in ("main", "master"):
        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo_clean}/{branch}/README.md"
        try:
            resp = session.get(raw_url, timeout=timeout)
            if resp.status_code == 200 and len(resp.text.strip()) >= 100:
                text = resp.text[:8000]
                figs: list[FigureCandidate] = []
                for alt, img_url in re.findall(r"!\[([^\]]*)\]\(([^)\s]+)\)", text):
                    full_img = (
                        img_url
                        if img_url.startswith(("http://", "https://"))
                        else f"https://raw.githubusercontent.com/{owner}/{repo_clean}/{branch}/{img_url.lstrip('./')}"
                    )
                    if not any(b in full_img.lower() for b in BAD_IMG_HINTS):
                        figs.append(FigureCandidate(url=full_img, caption=alt[:180], alt=alt[:160], source_hint="github_readme"))
                    if len(figs) >= 4:
                        break
                return text, figs, [], "github_ok"
        except Exception as exc:
            log.debug("GitHub README fetch failed for %s/%s (%s): %s", owner, repo_clean, branch, exc)
    return "", [], [], "failed"


def _fetch_jina_reader(url: str, session: requests.Session, timeout: int = 15) -> str:
    """Public Jina Reader markdown extraction fallback (no cookies/paywalls)."""
    try:
        resp = session.get(
            f"https://r.jina.ai/{url}",
            headers={"Accept": "text/plain"},
            timeout=timeout,
        )
        if resp.status_code == 200 and len(resp.text.strip()) >= 200:
            return resp.text[:8000]
    except Exception as exc:
        log.debug("Jina Reader fallback failed for %s: %s", url, exc)
    return ""


def harvest_evidence_for_candidate(
    candidate: CandidateItem,
    *,
    fetch_live: bool = True,
    enable_jina_fallback: bool = True,
    session: requests.Session | None = None,
    timeout: int = 12,
) -> EvidenceBundle:
    """Harvest verifiable physical evidence from candidate telemetry + public source URL."""
    http = session or build_http_session(total_retries=1)
    source_text = ""
    figures: list[FigureCandidate] = []
    tables: list[list[str]] = []
    fetch_status = "skipped"

    url = (candidate.url or "").strip()
    if fetch_live and url.startswith(("http://", "https://")):
        m_arxiv = ARXIV_ID_RE.search(url)
        m_gh = GITHUB_REPO_RE.search(url)
        host = urlsplit(url).netloc.lower()

        if m_arxiv:
            source_text, figures, tables, fetch_status = _fetch_arxiv_evidence(
                m_arxiv.group(1), http, timeout=timeout
            )
        elif m_gh and "/issues/" not in url and "/pull/" not in url:
            source_text, figures, tables, fetch_status = _fetch_github_evidence(
                m_gh.group(1), m_gh.group(2), http, timeout=timeout
            )
        elif host != "news.ycombinator.com":
            try:
                resp = http.get(url, timeout=timeout)
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if resp.status_code == 200 and ("html" in ctype or "text" in ctype):
                    source_text, figures, tables = _extract_html_artifacts(resp.text, url)
                    fetch_status = "ok" if len(source_text) >= 200 else "failed"
                else:
                    fetch_status = "failed"
            except Exception as exc:
                log.debug("Direct source fetch failed for %s: %s", url, exc)
                fetch_status = "failed"

            if fetch_status != "ok" and enable_jina_fallback:
                jina_txt = _fetch_jina_reader(url, http, timeout=timeout)
                if jina_txt:
                    source_text = jina_txt
                    fetch_status = "jina_ok"

    # Always combine candidate structured DB/trend telemetry with harvested live text
    telemetry_text = candidate.combined_text()
    telemetry_metrics = extract_metrics_with_context(telemetry_text, origin="db_telemetry", limit=8)
    source_metrics = extract_metrics_with_context(source_text, origin="source", limit=10) if source_text else []

    # Merge metrics deduplicated by normalized value
    merged_metrics: list[MetricFact] = []
    seen_vals: set[str] = set()
    for mf in telemetry_metrics + source_metrics:
        k = mf.value.lower()
        if k not in seen_vals:
            seen_vals.add(k)
            merged_metrics.append(mf)

    combined_corpus = f"{telemetry_text}\n{source_text}".strip()
    comparisons = extract_comparisons(combined_corpus, limit=5)

    # Extract concise high-signal sentences containing metrics or bottleneck shifts
    key_quotes: list[str] = []
    for sent in _split_sentences(source_text or telemetry_text):
        if METRIC_PATTERN.search(sent) and 40 <= len(sent) <= 220:
            key_quotes.append(sent)
        if len(key_quotes) >= 4:
            break

    # Compute transparent Evidence Richness Score (0-100)
    metric_pts = min(42.0, 18.0 + 8.0 * (len(merged_metrics) - 1)) if merged_metrics else 0.0
    comp_pts = min(18.0, 9.0 * len(comparisons))
    visual_pts = min(20.0, 12.0 if figures else 0.0) + (8.0 if tables else 0.0)
    depth_pts = 0.0
    if len(candidate.bottleneck_addressed.strip()) >= 20:
        depth_pts += 10.0
    if len(candidate.specific_tech.strip()) >= 8:
        depth_pts += 5.0
    if len(source_text.split()) >= 120:
        depth_pts += 5.0

    richness = round(min(100.0, metric_pts + comp_pts + visual_pts + depth_pts), 1)

    return EvidenceBundle(
        url=url,
        fetch_status=fetch_status,
        raw_text_excerpt=(source_text or telemetry_text)[:2000],
        metrics=merged_metrics[:12],
        comparison_pairs=comparisons,
        table_rows=tables[:6],
        figure_candidates=figures[:5],
        key_quotes=key_quotes,
        evidence_richness_score=richness,
        word_count=len(source_text.split()) if source_text else len(telemetry_text.split()),
    )
