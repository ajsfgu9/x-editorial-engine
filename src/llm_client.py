"""Dual-provider LLM client (OpenRouter + Official Gemini API with circuit breaker & failover).

Security & reliability:
- Sends Gemini API key strictly via `x-goog-api-key` header (never query params).
- Filters Gemini `thought: true` parts before JSON parsing.
- Per-provider HTTP 401/402/403 auth/billing cooldown circuit breaker so an expired key
  trips once and immediately fails over without spamming errors.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import requests

from src.http_client import build_http_session

log = logging.getLogger(__name__)

SUPPORTED_LLM_PROVIDERS = {"openrouter", "gemini", "none"}
AUTH_FAILURE_STATUS_CODES = frozenset({401, 402, 403})
DEFAULT_AUTH_COOLDOWN_SECONDS = 3600.0


def normalize_provider(name: str | None) -> str:
    val = (name or "").strip().lower()
    if val in {"google", "gemini-official", "google-gemini"}:
        return "gemini"
    return val


def parse_llm_json(text: str, provider_name: str = "LLM") -> dict[str, Any]:
    if not text or not text.strip():
        raise ValueError(f"{provider_name} returned empty text.")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError(f"{provider_name} JSON response was not an object.")
    return parsed


class DualLLMClient:
    """OpenRouter + Official Gemini API JSON client with auth circuit-breaking and failover."""

    def __init__(
        self,
        provider: str | None = None,
        fallback_provider: str | None = None,
        openrouter_api_key: str | None = None,
        openrouter_model: str | None = None,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
        session: requests.Session | None = None,
        max_retries: int = 3,
        auth_cooldown_seconds: float | None = None,
    ) -> None:
        raw_primary = provider if provider is not None else os.getenv("LLM_PROVIDER", "openrouter")
        raw_fallback = (
            fallback_provider
            if fallback_provider is not None
            else os.getenv("LLM_FALLBACK_PROVIDER", "gemini")
        )
        self.primary = normalize_provider(raw_primary) or "none"
        if self.primary not in SUPPORTED_LLM_PROVIDERS:
            log.warning("Unsupported LLM_PROVIDER=%r; defaulting to 'none'.", raw_primary)
            self.primary = "none"

        self.fallback = normalize_provider(raw_fallback)
        if self.fallback and (self.fallback not in {"openrouter", "gemini"} or self.fallback == self.primary):
            self.fallback = ""

        self.openrouter_api_key = (
            openrouter_api_key if openrouter_api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        ).strip()
        self.openrouter_model = (
            openrouter_model or os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-v4-flash")
        ).strip()
        self.gemini_api_key = (
            gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "")
        ).strip()
        self.gemini_model = (
            gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
        ).strip().removeprefix("models/")

        self.session = session or build_http_session(total_retries=1)
        self.max_retries = max(1, int(max_retries))
        self.auth_cooldown_seconds = float(
            auth_cooldown_seconds
            if auth_cooldown_seconds is not None
            else os.getenv("LLM_AUTH_COOLDOWN_SECONDS", str(DEFAULT_AUTH_COOLDOWN_SECONDS))
        )
        self._disabled_until: dict[str, tuple[float, str]] = {}
        self._warned_missing: set[str] = set()

    def _is_circuit_open(self, provider: str) -> bool:
        entry = self._disabled_until.get(provider)
        if not entry:
            return False
        until_ts, _ = entry
        if time.monotonic() < until_ts:
            return True
        self._disabled_until.pop(provider, None)
        return False

    def _trip_circuit(self, provider: str, status_code: int) -> None:
        until_ts = time.monotonic() + max(60.0, self.auth_cooldown_seconds)
        reason = f"HTTP {status_code}"
        self._disabled_until[provider] = (until_ts, reason)
        log.error(
            "%s auth/billing circuit breaker tripped (%s); skipping %s for %.0fs.",
            provider,
            reason,
            provider,
            self.auth_cooldown_seconds,
        )

    def provider_chain(self) -> list[str]:
        if self.primary == "none":
            return []
        chain = [self.primary]
        if self.fallback:
            chain.append(self.fallback)
        return chain

    def available_providers(self) -> list[str]:
        avail: list[str] = []
        for p in self.provider_chain():
            if self._is_circuit_open(p):
                continue
            if p == "openrouter" and not self.openrouter_api_key:
                if p not in self._warned_missing:
                    log.warning("Missing OPENROUTER_API_KEY; skipping OpenRouter.")
                    self._warned_missing.add(p)
                continue
            if p == "gemini" and not self.gemini_api_key:
                if p not in self._warned_missing:
                    log.warning("Missing GEMINI_API_KEY; skipping Gemini.")
                    self._warned_missing.add(p)
                continue
            avail.append(p)
        return avail

    def has_available_provider(self) -> bool:
        return bool(self.available_providers())

    def active_label(self) -> str:
        chain = self.provider_chain()
        if not chain:
            return "none (deterministic)"
        labels: list[str] = []
        for p in chain:
            base = f"Gemini ({self.gemini_model})" if p == "gemini" else f"OpenRouter ({self.openrouter_model})"
            if self._is_circuit_open(p):
                _, reason = self._disabled_until[p]
                base += f" [disabled: {reason}]"
            labels.append(base)
        return " -> fallback ".join(labels)

    def _call_openrouter(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> dict[str, Any] | None:
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.openrouter_model,
            "messages": [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": user_prompt.strip()},
            ],
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        for attempt in range(self.max_retries):
            try:
                resp = self.session.post(url, headers=headers, json=payload, timeout=75)
                if resp.status_code == 200:
                    text = resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")
                    return parse_llm_json(text, provider_name="OpenRouter")
                if resp.status_code in AUTH_FAILURE_STATUS_CODES:
                    self._trip_circuit("openrouter", resp.status_code)
                    return None
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                log.error("OpenRouter HTTP %s: %s", resp.status_code, resp.text[:260])
                return None
            except Exception as exc:
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                log.warning("OpenRouter exception: %s", exc)
                return None
        return None

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> dict[str, Any] | None:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_model}:generateContent"
        headers = {
            "x-goog-api-key": self.gemini_api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt.strip()}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt.strip()}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        for attempt in range(self.max_retries):
            try:
                resp = self.session.post(url, headers=headers, json=payload, timeout=75)
                if resp.status_code == 200:
                    data = resp.json()
                    cands = data.get("candidates") or []
                    parts = (cands[0].get("content") or {}).get("parts") or [] if cands else []
                    non_thought = [
                        str(p.get("text") or "")
                        for p in parts
                        if isinstance(p, dict) and p.get("text") and not p.get("thought")
                    ]
                    text = "".join(non_thought) or "".join(
                        str(p.get("text") or "") for p in parts if isinstance(p, dict)
                    )
                    return parse_llm_json(text, provider_name="Gemini")
                if resp.status_code in AUTH_FAILURE_STATUS_CODES:
                    self._trip_circuit("gemini", resp.status_code)
                    return None
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                log.error("Gemini HTTP %s: %s", resp.status_code, resp.text[:260])
                return None
            except Exception as exc:
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
                log.warning("Gemini exception: %s", exc)
                return None
        return None

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> dict[str, Any] | None:
        providers = self.available_providers()
        for idx, prov in enumerate(providers):
            if idx > 0:
                log.warning("Primary LLM failed; failing over to %s.", prov)
            res = (
                self._call_gemini(system_prompt, user_prompt, temperature=temperature)
                if prov == "gemini"
                else self._call_openrouter(system_prompt, user_prompt, temperature=temperature)
            )
            if res is not None:
                return res
        return None

    def arbitrate_editorial_shortlist(
        self,
        candidates_summary: list[dict[str, Any]],
        max_select: int = 2,
    ) -> dict[str, dict[str, Any]]:
        """Batch-evaluate shortlisted high-scoring candidates to separate true X bangers from boring noise."""
        if not candidates_summary or not self.has_available_provider():
            return {}

        system_prompt = (
            "You are the ruthless Managing Editor of a top AI-hardware, semiconductor, and frontier-tech "
            "X/Twitter account. Your job is to REJECT 70%+ of high-scoring news items because most "
            "'important' tech news flops on X.\n"
            "Evaluate every candidate strictly on X's 2026 Phoenix distribution mechanics:\n"
            "1. Copy-link / DM shareability (+20 weight): Is there a concrete number, physical limit, or "
            "before/after delta engineers or investors will paste into Slack/group chats?\n"
            "2. Reply & Quote-Tweet polarity (+5/+20 mutual): Does this challenge consensus, expose a "
            "hidden bottleneck, or create a clear winner vs loser?\n"
            "3. Zero-slop / Zero-PR check (-53.07 not_interested / -58.8 mute): Brutally downgrade press "
            "releases, vague partnerships, routine version bumps, or already-stale stories.\n"
            "Return strict JSON only."
        )
        user_prompt = (
            f"Evaluate these {len(candidates_summary)} shortlisted candidates. Recommend at most {max_select} "
            "as truly post-worthy (score >= 70). Be willing to score ALL of them < 65 if none deserve posting.\n\n"
            f"{json.dumps(candidates_summary, ensure_ascii=False, indent=2)}\n\n"
            "Return JSON with exact schema:\n"
            "{\n"
            '  "evaluations": [\n'
            "    {\n"
            '      "candidate_id": "exact candidate_id",\n'
            '      "editorial_score": 0-100,\n'
            '      "post_worthy": true or false,\n'
            '      "recommended_action": "PUBLISH_ROOT" | "QUOTE_TWEET" | "SNIPER_REPLY" | "DROP",\n'
            '      "sharpest_angle": "1 concrete sentence stating the non-obvious framing or tension",\n'
            '      "reject_reason": "short reason if not post_worthy, else empty string"\n'
            "    }\n"
            "  ]\n"
            "}"
        )
        parsed = self.generate_json(system_prompt, user_prompt, temperature=0.15)
        if not parsed:
            return {}

        out: dict[str, dict[str, Any]] = {}
        for row in parsed.get("evaluations") or []:
            if not isinstance(row, dict):
                continue
            cid = str(row.get("candidate_id") or "").strip()
            if not cid:
                continue
            try:
                score = max(0.0, min(100.0, float(row.get("editorial_score") or 0.0)))
            except (TypeError, ValueError):
                score = 0.0
            out[cid] = {
                "editorial_score": round(score, 1),
                "post_worthy": bool(row.get("post_worthy", False)),
                "recommended_action": str(row.get("recommended_action") or "").strip().upper(),
                "sharpest_angle": str(row.get("sharpest_angle") or "").strip(),
                "reject_reason": str(row.get("reject_reason") or "").strip(),
            }
        return out

    def draft_x_post_package(
        self,
        candidate_context: dict[str, Any],
        physical_plan: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Draft A/B hook variants, thread posts, Reply #1 receipt, visual card table, and 2h playbook."""
        if not self.has_available_provider():
            return None

        max_chars = int(physical_plan.get("max_weighted_chars_per_post") or 280)
        target_count = int(physical_plan.get("target_post_count") or 1)
        post_format = str(physical_plan.get("post_format") or "single_post_visual")

        system_prompt = (
            "You are an elite semiconductor, AI systems, and FinTwit X/Twitter writer. "
            "You write ultra-crisp, concrete, insider posts engineered for maximum X Phoenix attention.\n"
            "HARD PHYSICAL RULES (VIOLATION = AUTOMATIC FAILURE):\n"
            f"1. EVERY SINGLE POST MUST BE STRICTLY <= {max_chars} X-weighted characters (count emojis as 2 chars). "
            "Target 210-265 chars per post to leave safety margin.\n"
            "2. ZERO URLs (no http:// or https://) in the root post or thread body. Put the source URL ONLY in `reply_1_source_receipt`.\n"
            "3. ZERO hashtags (#AI, #Tech, etc. are BANNED). Use AT MOST 2 cashtags ($NVDA, $TSM) placed naturally.\n"
            "4. ZERO AI-slop clichés: NEVER use 'Most people are watching', 'Everyone is talking about', "
            "'New paper shows', 'In a groundbreaking', 'Here is why', 'Let us dive in', 'Game-changer', "
            "'Buckle up', 'Thread', '1/', or emoji bullets.\n"
            "5. ONLY use numbers/metrics explicitly grounded in the provided evidence. NEVER invent benchmarks.\n"
            "6. Opening line (first <= 120 chars) must state a concrete shock metric, bottleneck limit, or sharp contrast.\n"
            "7. Plain, direct, beginner-accessible yet technically accurate English — explain any deep jargon simply via concrete contrast.\n"
            "Return strict JSON only."
        )
        user_prompt = (
            f"Draft a complete X execution package in format `{post_format}` ({target_count} post(s) in the main sequence).\n\n"
            f"CANDIDATE & HARVESTED EVIDENCE:\n{json.dumps(candidate_context, ensure_ascii=False, indent=2)}\n\n"
            f"PHYSICAL PAYLOAD PLAN (MUST OBEY):\n{json.dumps(physical_plan, ensure_ascii=False, indent=2)}\n\n"
            "Return JSON with exact schema:\n"
            "{\n"
            '  "variant_a_quant_shock": [\n'
            '    {"index": 1, "role": "root_hook", "text": "<=265 chars, leads with concrete number/delta, NO URL", "attach_visual": true}\n'
            "  ],\n"
            '  "variant_b_contrarian_bottleneck": [\n'
            '    {"index": 1, "role": "root_hook", "text": "<=265 chars, leads with consensus vs physical reality tension, NO URL", "attach_visual": true}\n'
            "  ],\n"
            '  "reply_1_source_receipt": "<=260 chars containing the exact source URL + 1 concrete takeaway or debate prompt",\n'
            '  "visual_card_spec": {\n'
            '    "kicker": "2-4 WORD UPPERCASE TAG (e.g. PACKAGING BOTTLENECK)",\n'
            '    "headline": "Sharp <=72 char chart headline",\n'
            '    "kpi_boxes": [{"label": "METRIC NAME", "value": "EXACT VALUE", "note": "short context"}],\n'
            '    "comparison_rows": [\n'
            '      {"dimension": "Constraint", "baseline": "Old / Consensus", "shift": "New Evidence"}\n'
            "    ],\n"
            '    "bottom_takeaway": "1 crisp <=95 char takeaway line"\n'
            "  },\n"
            '  "first_2h_playbook": [\n'
            '    "Step 1 concrete action",\n'
            '    "Step 2 concrete action",\n'
            '    "Step 3 concrete action"\n'
            "  ]\n"
            "}"
        )
        return self.generate_json(system_prompt, user_prompt, temperature=0.3)

    def repair_post_draft(
        self,
        posts: list[dict[str, Any]],
        reply_1: str,
        hard_errors: list[str],
        physical_plan: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Surgical single-pass repair when deterministic pre-flight linter catches hard violations."""
        if not self.has_available_provider():
            return None

        max_chars = int(physical_plan.get("max_weighted_chars_per_post") or 280)
        system_prompt = (
            "You are a strict X/Twitter copy editor fixing deterministic pre-flight lint violations. "
            f"Keep the exact factual meaning and grounded numbers, obey <= {max_chars} X-weighted chars per post, "
            "ZERO URLs in root/thread posts, ZERO hashtags, <= 2 cashtags, and ZERO banned clichés. Return strict JSON only."
        )
        user_prompt = (
            f"HARD LINT ERRORS TO FIX:\n{json.dumps(hard_errors, indent=2)}\n\n"
            f"CURRENT POSTS:\n{json.dumps(posts, ensure_ascii=False, indent=2)}\n\n"
            f"CURRENT REPLY_1:\n{reply_1}\n\n"
            "Return JSON with exact schema:\n"
            "{\n"
            '  "posts": [{"index": 1, "role": "root_hook", "text": "fixed text", "attach_visual": true}],\n'
            '  "reply_1_source_receipt": "fixed reply 1 with URL"\n'
            "}"
        )
        return self.generate_json(system_prompt, user_prompt, temperature=0.1)
