"""Core typed data models for X Editorial Engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class MetricFact:
    """Single verifiable quantitative fact extracted from primary source or DB telemetry."""

    value: str
    context: str
    origin: str = "source"  # source | db_telemetry | external_cluster

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FigureCandidate:
    """Visual figure, chart, or architecture diagram discovered on the source page."""

    url: str
    caption: str = ""
    alt: str = ""
    source_hint: str = "html_img"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceBundle:
    """Physical evidence harvested from the candidate's public source URL and structured telemetry."""

    url: str
    fetch_status: str = "skipped"  # ok | jina_ok | arxiv_ok | github_ok | failed | skipped
    raw_text_excerpt: str = ""
    metrics: list[MetricFact] = field(default_factory=list)
    comparison_pairs: list[str] = field(default_factory=list)
    table_rows: list[list[str]] = field(default_factory=list)
    figure_candidates: list[FigureCandidate] = field(default_factory=list)
    key_quotes: list[str] = field(default_factory=list)
    evidence_richness_score: float = 0.0
    word_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "fetch_status": self.fetch_status,
            "raw_text_excerpt": self.raw_text_excerpt[:1200],
            "metrics": [m.to_dict() for m in self.metrics],
            "comparison_pairs": self.comparison_pairs,
            "table_rows": self.table_rows[:6],
            "figure_candidates": [f.to_dict() for f in self.figure_candidates[:5]],
            "key_quotes": self.key_quotes[:4],
            "evidence_richness_score": round(self.evidence_richness_score, 1),
            "word_count": self.word_count,
        }


@dataclass
class CandidateItem:
    """Unified candidate normalized from Output 1, Track 2A, or Track 2B of trend_report.json."""

    candidate_id: str
    track: str  # track_2b_previral | track_2a_match | output_1_external
    title: str
    url: str
    canonical_url: str
    source: str
    domain: str = ""
    bot_name: str = ""
    composite_id: str = ""
    published_at_utc: str = ""
    age_hours: float | None = None

    # Upstream scores from tech-trend-researcher
    upstream_primary_score: float = 0.0
    db_relevance_score: float = 0.0
    trend_score: float = 0.0
    evidence_confidence: float = 0.75
    match_utility_score: float = 0.0
    information_gain: float = 1.0
    corroboration_type: str = "cross_source"  # cross_source | same_platform_related | self_echo | previral | external_only
    match_type: str = "direct"  # direct | adjacent | standalone

    # External momentum telemetry
    cluster_id: str = ""
    matched_trend_label: str = ""
    platforms: list[str] = field(default_factory=list)
    signal_count: int = 1
    max_engagement_rate_per_hour: float = 0.0
    avg_velocity_z: float | None = None
    top_terms: list[str] = field(default_factory=list)
    external_sources: list[dict[str, Any]] = field(default_factory=list)

    # Technical depth & thesis
    specific_tech: str = ""
    bottleneck_addressed: str = ""
    why_it_matters: str = ""
    thesis: str = ""
    llm_rationale: str = ""
    upstream_x_hook: str = ""
    upstream_sniper_reply: str = ""
    upstream_reply_prompt: str = ""
    upstream_visual_idea: str = ""
    upstream_archetype: str = ""
    upstream_cashtags: list[str] = field(default_factory=list)
    upstream_recommended_format: str = ""
    convergence_count: int = 1
    corpus_novelty: float = 0.75
    adjacent_external_trend: str = ""
    virality_drivers: list[str] = field(default_factory=list)

    def combined_text(self) -> str:
        parts = [
            self.title,
            self.domain,
            self.specific_tech,
            self.bottleneck_addressed,
            self.why_it_matters,
            self.thesis,
            self.llm_rationale,
            self.matched_trend_label,
        ]
        return " ".join(p.strip() for p in parts if p and p.strip())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PhoenixScoreBreakdown:
    """Reverse-engineered 2026 X Phoenix (xai-org/x-algorithm) expected attention breakdown."""

    attention_score: float  # Calibrated 0-100 score
    raw_phoenix_ev: float  # Signed expected value under Phoenix weights
    negative_risk_score: float  # 0-100 estimate of not_interested / mute hazard
    arbitrage_window: str  # FIRST_MOVER | RISING_WAVE | CONTESTED_PEAK | SATURATED_LATE | WEAK_NOISE
    recommended_action: str  # PUBLISH_ROOT | QUOTE_TWEET | SNIPER_REPLY | HOLD | DROP
    author_diversity_multiplier: float = 1.0
    freshness_multiplier: float = 1.0
    predicted_probs: dict[str, float] = field(default_factory=dict)
    positive_drivers: list[str] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)
    extracted_cashtags: list[str] = field(default_factory=list)
    extracted_entities: list[str] = field(default_factory=list)
    archetype: str = "contrarian_bottleneck"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EditorialDecision:
    """Final gatekeeper verdict for a single candidate item."""

    candidate: CandidateItem
    evidence: EvidenceBundle
    phoenix: PhoenixScoreBreakdown
    verdict: str  # PUBLISH_ROOT | QUOTE_TWEET | SNIPER_REPLY | HOLD | DROP
    final_editorial_score: float
    llm_editorial_score: float | None = None
    llm_editorial_angle: str = ""
    rejection_reasons: list[str] = field(default_factory=list)
    selection_reasons: list[str] = field(default_factory=list)
    rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "verdict": self.verdict,
            "final_editorial_score": round(self.final_editorial_score, 1),
            "llm_editorial_score": round(self.llm_editorial_score, 1) if self.llm_editorial_score is not None else None,
            "llm_editorial_angle": self.llm_editorial_angle,
            "selection_reasons": self.selection_reasons,
            "rejection_reasons": self.rejection_reasons,
            "candidate": self.candidate.to_dict(),
            "phoenix": self.phoenix.to_dict(),
            "evidence": self.evidence.to_dict(),
        }


@dataclass
class PhysicalPayloadPlan:
    """Exact specification of what physically MUST and MUST NOT appear in the X post."""

    action: str  # PUBLISH_ROOT | QUOTE_TWEET | SNIPER_REPLY
    post_format: str  # single_post_visual | mini_thread | quote_tweet | sniper_reply
    target_post_count: int
    max_weighted_chars_per_post: int
    archetype: str
    audience_bridge: str  # FinTwit | AI_Systems | CrossOver_FinTwit_Eng
    visual_type: str  # PRIMARY_FIGURE_CROP | METRIC_DELTA_CARD | COMPARISON_TABLE_CARD | BOTTLENECK_CARD | NONE_TEXT_REPLY
    visual_directive: str
    scraped_figure_urls: list[dict[str, str]] = field(default_factory=list)
    must_include_metrics: list[str] = field(default_factory=list)
    must_include_cashtags: list[str] = field(default_factory=list)
    must_include_entities: list[str] = field(default_factory=list)
    must_include_tension: str = ""
    must_include_reply_catalyst: str = ""
    must_exclude_rules: list[str] = field(default_factory=list)
    link_placement: str = "REPLY_1_ONLY"
    optimal_timing_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LintResult:
    """Deterministic pre-flight X compliance and Phoenix quality audit."""

    passed: bool
    hard_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    weighted_char_counts: list[int] = field(default_factory=list)
    draft_phoenix_score: float = 0.0
    metrics_included_count: int = 0
    ungrounded_numbers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ThreadPost:
    """Single X post inside a root post, mini-thread, quote tweet, or sniper reply."""

    index: int
    role: str  # root_hook | mechanism | implication | debate_close | sniper_reply | quote_tweet
    text: str
    weighted_chars: int = 0
    attach_visual: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PostDraft:
    """Complete candidate post variant (Variant A or Variant B) with its lint score."""

    variant_name: str  # A_quant_shock | B_contrarian_bottleneck
    posts: list[ThreadPost]
    reply_1_source_receipt: str
    lint: LintResult
    repair_passes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant_name": self.variant_name,
            "posts": [p.to_dict() for p in self.posts],
            "reply_1_source_receipt": self.reply_1_source_receipt,
            "lint": self.lint.to_dict(),
            "repair_passes": self.repair_passes,
        }


@dataclass
class EditorialPackage:
    """Ready-to-publish execution package for one winning EditorialDecision."""

    decision: EditorialDecision
    physical_plan: PhysicalPayloadPlan
    winning_draft: PostDraft
    alternate_draft: PostDraft | None = None
    visual_card_path: str = ""
    visual_card_spec: dict[str, Any] = field(default_factory=dict)
    first_2h_playbook: list[str] = field(default_factory=list)
    generation_mode: str = "llm"  # llm | deterministic

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.to_dict(),
            "physical_plan": self.physical_plan.to_dict(),
            "winning_draft": self.winning_draft.to_dict(),
            "alternate_draft": self.alternate_draft.to_dict() if self.alternate_draft else None,
            "visual_card_path": self.visual_card_path,
            "visual_card_spec": self.visual_card_spec,
            "first_2h_playbook": self.first_2h_playbook,
            "generation_mode": self.generation_mode,
        }


@dataclass
class EditorialReport:
    """Top-level cycle output persisted to JSON, Markdown, and Telegram."""

    generated_at_utc: str
    trigger_reason: str
    source_report_path: str
    source_report_generated_at: str
    llm_chain: str
    decision_status: str  # PUBLISH_READY | SNIPER_ONLY | HOLD_SPACING | NO_POST_WORTHY
    total_candidates_evaluated: int
    posts_today_before_run: int
    hours_since_last_root_post: float | None
    selected_packages: list[EditorialPackage] = field(default_factory=list)
    held_decisions: list[EditorialDecision] = field(default_factory=list)
    dropped_decisions: list[EditorialDecision] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at_utc": self.generated_at_utc,
            "trigger_reason": self.trigger_reason,
            "source_report_path": self.source_report_path,
            "source_report_generated_at": self.source_report_generated_at,
            "llm_chain": self.llm_chain,
            "decision_status": self.decision_status,
            "total_candidates_evaluated": self.total_candidates_evaluated,
            "posts_today_before_run": self.posts_today_before_run,
            "hours_since_last_root_post": (
                round(self.hours_since_last_root_post, 2)
                if self.hours_since_last_root_post is not None
                else None
            ),
            "selected_packages": [p.to_dict() for p in self.selected_packages],
            "held_decisions": [d.to_dict() for d in self.held_decisions],
            "dropped_decisions": [d.to_dict() for d in self.dropped_decisions],
        }
