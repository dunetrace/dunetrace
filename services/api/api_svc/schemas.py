"""
Response models for the API. Uses Pydantic v2 in production, falls back to
stdlib dataclasses so tests can run without it installed.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional

try:
    from pydantic import BaseModel as _Base

    class _Model(_Base):
        pass

    _PYDANTIC = True
except ImportError:
    from dataclasses import dataclass, field as _field

    _PYDANTIC = False
    _Base = object  # type: ignore

    # Minimal compat shim: dataclass with a model_dump() method
    class _Model:  # type: ignore
        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)


if _PYDANTIC:
    # Pydantic models (production)

    class Page(_Model):
        total: int
        offset: int
        limit: int
        has_more: bool

    class AgentSummary(_Model):
        agent_id: str
        last_seen: Optional[float]
        run_count: int
        signal_count: int
        critical_count: int
        high_count: int
        sparkline: List[int] = []  # 7 daily signal counts, oldest→newest
        failure_types: Dict[str, int] = {}  # { "TOOL_LOOP": 3, ... }

    class AgentListResponse(_Model):
        agents: List[AgentSummary]
        page: Page

    class RunSummary(_Model):
        run_id: str
        agent_id: str
        agent_version: str
        started_at: Optional[float]
        completed_at: Optional[float]
        exit_reason: Optional[str]
        step_count: int
        total_tokens: Optional[int] = None
        cost_usd: Optional[float] = None
        signal_count: int
        has_signals: bool

    class RunEvent(_Model):
        event_type: str
        step_index: int
        timestamp: float
        payload: Dict[str, Any]
        parent_run_id: Optional[str]

    class RunSignal(_Model):
        id: int
        failure_type: str
        severity: str
        step_index: int
        confidence: float
        detected_at: float
        evidence: Dict[str, Any]
        #: {first_step, last_step} — the span this signal points at. Computed
        #: server-side from the detector's own evidence keys so the drill-down
        #: view focuses the right steps without re-deriving the mapping.
        focus: Dict[str, int] = {}
        shadow: bool = False
        title: str
        what: str
        why_it_matters: str
        evidence_summary: str
        suggested_fixes: List[Dict[str, Any]]

    class RunDetail(_Model):
        run_id: str
        agent_id: str
        agent_version: str
        started_at: Optional[float]
        completed_at: Optional[float]
        exit_reason: Optional[str]
        step_count: int
        total_tokens: Optional[int] = None
        cost_usd: Optional[float] = None
        events: List[RunEvent]
        signals: List[RunSignal]
        #: Policies in dry run that WOULD have fired on this run, with the step
        #: they matched on. Shown beside that step in the drill-down view.
        dry_run_verdicts: List[Dict[str, Any]] = []
        conversation_id: Optional[int] = None

    class ConversationRun(_Model):
        run_id: str
        agent_version: str
        started_at: float

    class ConversationSignal(_Model):
        id: int
        failure_type: str
        severity: str
        confidence: float
        detected_at: float
        evidence: Dict[str, Any]

    class ConversationDetail(_Model):
        id: int
        agent_id: str
        user_id: Optional[str] = None
        external_id: str
        first_run_at: float
        last_run_at: float
        run_count: int
        runs: List[ConversationRun]
        signals: List[ConversationSignal]

    class ConversationSummary(_Model):
        id: int
        agent_id: str
        user_id: Optional[str] = None
        external_id: str
        last_run_at: float
        run_count: int
        has_frustration_signal: bool

    class ConversationSearchResponse(_Model):
        conversations: List[ConversationSummary]
        page: Page

    # ── Calls (voice-focused view over conversations, Phase 2.1) ──
    class CallSummary(_Model):
        id: int
        agent_id: str
        external_id: str
        first_run_at: float
        last_run_at: float
        run_count: int
        duration_seconds: float
        completion_status: str  # natural | dropped | escalated
        silence_pct: float
        agent_talk_ms: int
        caller_talk_ms: int
        voice_signal_count: int
        cost_usd: float
        cost_breakdown: Dict[str, float]  # {stt, llm, tts, telephony}
        agent_talk_ratio: Optional[float] = None
        sentiment_trend: Optional[Any] = None  # placeholder until Phase 3

    class CallDetail(_Model):
        id: int
        agent_id: str
        external_id: str
        first_run_at: float
        last_run_at: float
        run_count: int
        duration_seconds: float
        completion_status: str
        silence_pct: float
        agent_talk_ms: int
        caller_talk_ms: int
        voice_signal_count: int
        cost_usd: float
        cost_breakdown: Dict[str, float]
        runs: List[Dict[str, Any]]
        voice_signals: List[str]
        timeline: List[Dict[str, Any]]
        recordings: List[Dict[str, Any]]  # recording.available payloads
        signal_jumps: List[Dict[str, Any]]  # {failure_type, seconds} deep-links
        agent_talk_ratio: Optional[float] = None
        sentiment_trend: Optional[Any] = None

    class CallListResponse(_Model):
        calls: List[CallSummary]
        page: Page

    class RunListResponse(_Model):
        runs: List[RunSummary]
        page: Page

    class SignalDetail(_Model):
        id: int
        failure_type: str
        severity: str
        run_id: str
        agent_id: str
        agent_version: str
        step_index: int
        confidence: float
        detected_at: float
        evidence: Dict[str, Any]
        alerted: bool
        shadow: bool
        co_signal_count: int = 0
        title: str
        what: str
        why_it_matters: str
        evidence_summary: str
        suggested_fixes: List[Dict[str, Any]]
        # True when a runtime policy can act on this failure type: some
        # in-path SDK detector produces it. Semantic findings, server-only
        # detectors and custom detectors are False; a signal policy naming
        # them is refused at create time because it could never fire.
        policy_enforceable: bool = False

    class SignalListResponse(_Model):
        signals: List[SignalDetail]
        page: Page

    class HealthResponse(_Model):
        """GET /health — liveness. No dependency state by design; see
        ReadyResponse for that."""

        status: str = "ok"
        version: str = "dev"

    class ReadyResponse(_Model):
        """GET /ready — readiness, not liveness: 503 body when the DB or the
        shared schema is not usable. Mirrors dunetrace_schemas.metrics.db_ready."""

        status: str = "ok"
        version: str = "dev"
        db: str = "unknown"
        schema_version: Optional[int] = None
        required: int = 0
        pool: Optional[Dict[str, Any]] = None

    # Insights models

    class InputHashPattern(_Model):
        input_hash: str
        failure_type: str
        triggered_count: int
        total_runs: int
        rate: float

    class VersionStat(_Model):
        agent_version: str
        run_count: int
        runs_with_signals: int
        signal_count: int
        signal_rate: float
        first_seen: Optional[float]
        last_seen: Optional[float]

    class SignalTrendPoint(_Model):
        failure_type: str
        agent_version: str
        day: str
        count: int

    class TimeToFirstTool(_Model):
        p25: Optional[float]
        p50: Optional[float]
        p75: Optional[float]
        avg_steps: Optional[float]
        runs_with_tool: int
        total_runs: int
        daily_trend: List[Dict[str, Any]]

    class HourlyPatternPoint(_Model):
        hour_of_day: int
        run_count: int
        signal_count: int
        signal_rate: float

    class FailureRatePoint(_Model):
        failure_type: str
        day: str
        total_runs: int
        affected_runs: int
        rate: float

    class SystemicPattern(_Model):
        failure_type: str
        total_runs: int
        affected_runs: int
        rate: float
        first_seen: Optional[float]
        last_seen: Optional[float]
        is_systemic: bool

    class DeployEvent(_Model):
        id: int
        version: str
        deployed_at: float
        meta: Dict[str, Any] = {}

    class CostStat(_Model):
        total_cost_usd: float
        wasted_cost_usd: float
        wasted_pct: float
        cost_by_failure_type: List[Dict[str, Any]] = []

    class DeployRegression(_Model):
        deploy_id: int
        version: str
        deployed_at: float
        before_runs: int
        before_signals: int
        before_rate: float
        after_runs: int
        after_signals: int
        after_rate: float
        delta_rate: float
        is_regression: bool

    class UserImpact(_Model):
        failure_type: str
        affected_users: int
        total_users: int
        user_impact_rate: float

    class FixRecord(_Model):
        id: int
        signal_id: int
        run_id: str
        failure_type: str
        severity: str
        agent_version: str
        fix_type: str
        applied_via: str
        langfuse_prompt_name: Optional[str]
        langfuse_version: Optional[int]
        applied_at: float
        runs_after: int
        recurrences_after: int
        verdict: str

    class FixListResponse(_Model):
        fixes: List[FixRecord]

    class AgentInsights(_Model):
        input_patterns: List[InputHashPattern]
        signal_trends: List[SignalTrendPoint]
        versions: List[VersionStat]
        time_to_tool: TimeToFirstTool
        hourly_pattern: List[HourlyPatternPoint]
        failure_rates: List[FailureRatePoint]
        systemic_patterns: List[SystemicPattern]
        deploy_events: List[DeployEvent] = []
        cost_stats: Optional[CostStat] = None
        deploy_regressions: List[DeployRegression] = []
        user_impact: List[UserImpact] = []

    class Issue(_Model):
        id: int
        agent_id: str
        failure_type: str
        status: str  # open | resolved | reopened
        first_seen: float
        last_seen: float
        resolved_at: Optional[float]
        affected_runs: int
        clean_runs_since: int
        resolution_notes: Optional[str] = None
        manually_resolved: bool = False

    class IssueListResponse(_Model):
        issues: List[Issue]
        total: int

    class AffectedRun(_Model):
        run_id: str
        detected_at: Optional[float] = None
        step_index: Optional[int] = None
        confidence: Optional[float] = None

    class IssueDetail(_Model):
        id: int
        agent_id: str
        failure_type: str
        status: str
        first_seen: float
        last_seen: float
        resolved_at: Optional[float]
        affected_runs_count: int
        clean_runs_since: int
        resolution_notes: Optional[str] = None
        manually_resolved: bool = False
        affected_runs: List[AffectedRun] = []
        root_cause: Optional[str] = None
        # Free text, always. A `dunetrace_native` fix is a runtime policy, not
        # prose, so it arrives here as a human-readable summary of the policy
        # and machine-readable in `suggested_policy` below — never as a
        # stringified dict, and never as a dict (which used to 500 this route
        # on every TOOL_LOOP / RETRY_STORM / CASCADING_TOOL_FAILURE /
        # STEP_COUNT_INFLATION issue whenever an LLM key was configured).
        suggested_fix: Optional[str] = None
        # PolicyCreate-shaped body (see routers/policies.py) for a
        # `dunetrace_native` fix — POST it to /v1/policies unchanged. None for
        # `customer_code` fixes, which only ever produce a diff.
        suggested_policy: Optional[Dict[str, Any]] = None
        # Which of the two fix paths this issue is on: "dunetrace_native" |
        # "customer_code". None when no root-cause analysis ran.
        fix_category: Optional[str] = None
        # Phase 4.3 (not yet built) will populate this — always empty for now.
        # See BACKLOG.md's Phase 4.2 entry.
        code_references: List[str] = []

    class IssueSearchResponse(_Model):
        issues: List[Issue]
        page: Page

    class ResolveIssueRequest(_Model):
        resolution_notes: str

    # Failure pattern models

    class FailureOverview(_Model):
        affected_runs: int
        total_runs: int
        rate: float
        avg_confidence: float
        first_seen: Optional[float]
        last_seen: Optional[float]
        severity_breakdown: Dict[str, int]

    class StepDistribution(_Model):
        p25: Optional[float]
        p50: Optional[float]
        p75: Optional[float]
        avg_step: Optional[float]

    class DailyTrendPoint(_Model):
        day: str
        affected_runs: int
        total_runs: int
        rate: float

    class CoOccurring(_Model):
        failure_type: str
        co_count: int
        co_rate: float

    class TopRun(_Model):
        run_id: str
        confidence: float
        severity: str
        step_index: int
        detected_at: Optional[float]
        evidence: Dict[str, Any]

    class FailurePatternAnalysis(_Model):
        failure_type: str
        overview: FailureOverview
        step_distribution: StepDistribution
        evidence_aggregates: List[Dict[str, Any]]
        daily_trend: List[DailyTrendPoint]
        co_occurring: List[CoOccurring]
        top_runs: List[TopRun]

    class TokenWindowStat(_Model):
        total_tokens: int
        prompt_tokens: int
        completion_tokens: int
        total_cost_usd: float
        run_count: int
        # Attribution: tokens/cost on runs that had ≥1 live signal.
        failed_run_tokens: int
        failed_run_cost_usd: float
        failed_run_count: int
        failed_pct: float
        # Avoidable: spend above the healthy baseline on failed runs.
        excess_tokens: int
        excess_cost_usd: float
        baseline_tokens: Optional[int] = None
        # Prevented: in-path blocks that stopped a run early.
        prevented_tokens: int
        prevented_cost_usd: float
        blocked_run_count: int
        # Forward projection of avoidable waste over 30 days.
        projected_monthly_excess_tokens: int
        projected_monthly_excess_cost_usd: float
        # Back-compat aliases (== failed_run_* attribution).
        wasted_tokens: int
        wasted_cost_usd: float
        wasted_pct: float
        wasted_run_count: int

    class AgentTokenStats(_Model):
        agent_id: str
        windows: Dict[str, Any]  # "1d" | "7d" | "30d" → TokenWindowStat dict
        waste_by_failure_type: List[Dict[str, Any]]

    class AgentHealthScore(_Model):
        agent_id: str
        score: Optional[int]  # None when <3 sample runs
        components: Dict[str, Any]  # keyed by component name
        sample_runs: int
        baseline_ready: bool  # False when <30 runs; token/latency components are neutral

    class PatternDay(_Model):
        date: str
        signal_count: int
        affected_runs: int

    class PatternRow(_Model):
        failure_type: str
        days: List[PatternDay]
        total_occurrences: int
        total_affected_runs: int
        total_runs: int
        pct_of_runs: float
        trending_up: bool

    class AgentPatterns(_Model):
        agent_id: str
        rows: List[PatternRow]

    class PatternsResponse(_Model):
        agents: List[AgentPatterns]

    # Phase 4.4 — performance trends

    class TrendPoint(_Model):
        day: str
        total_runs: int
        structural_signal_rate: float
        semantic_signal_rate: float
        cost_usd: float
        avg_latency_ms: Optional[float] = None

    class FailureModeDelta(_Model):
        failure_type: str
        current_rate: float
        previous_rate: float
        delta: float
        current_affected_runs: int
        previous_affected_runs: int

    class BaselineComparison(_Model):
        failure_type: str
        current_rate: float
        baseline_rate: float
        ratio: Optional[float] = None
        baseline_sample_runs: int
        baseline_ready: bool

    class AgentPerformanceTrends(_Model):
        agent_id: str
        window_days: int
        points: List[TrendPoint]
        failure_mode_deltas: List[FailureModeDelta]
        baseline_comparisons: List[BaselineComparison]

else:
    # Stdlib dataclass fallback (sandbox / testing)
    from dataclasses import dataclass, field

    @dataclass
    class Page:
        total: int
        offset: int
        limit: int
        has_more: bool

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class AgentSummary:
        agent_id: str
        last_seen: Optional[float]
        run_count: int
        signal_count: int
        critical_count: int
        high_count: int
        sparkline: List[int] = _field(default_factory=list)
        failure_types: Dict[str, int] = _field(default_factory=dict)

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class AgentListResponse:
        agents: List[Any]
        page: Page

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class RunSummary:
        run_id: str
        agent_id: str
        agent_version: str
        started_at: Optional[float]
        completed_at: Optional[float]
        exit_reason: Optional[str]
        step_count: int
        signal_count: int
        has_signals: bool

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class RunEvent:
        event_type: str
        step_index: int
        timestamp: float
        payload: Dict[str, Any]
        parent_run_id: Optional[str]

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class RunSignal:
        id: int
        failure_type: str
        severity: str
        step_index: int
        confidence: float
        detected_at: float
        evidence: Dict[str, Any]
        title: str
        what: str
        why_it_matters: str
        evidence_summary: str
        suggested_fixes: List[Dict[str, Any]]

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class RunDetail:
        run_id: str
        agent_id: str
        agent_version: str
        started_at: Optional[float]
        completed_at: Optional[float]
        exit_reason: Optional[str]
        step_count: int
        events: List[Any]
        signals: List[Any]
        dry_run_verdicts: List[Any] = _field(default_factory=list)
        conversation_id: Optional[int] = None

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class ConversationRun:
        run_id: str
        agent_version: str
        started_at: float

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class ConversationSignal:
        id: int
        failure_type: str
        severity: str
        confidence: float
        detected_at: float
        evidence: Dict[str, Any]

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class ConversationDetail:
        id: int
        agent_id: str
        external_id: str
        first_run_at: float
        last_run_at: float
        run_count: int
        runs: List[Any]
        signals: List[Any]
        user_id: Optional[str] = None

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class ConversationSummary:
        id: int
        agent_id: str
        external_id: str
        last_run_at: float
        run_count: int
        has_frustration_signal: bool
        user_id: Optional[str] = None

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class ConversationSearchResponse:
        conversations: List[Any]
        page: Page

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class CallSummary:
        id: int
        agent_id: str
        external_id: str
        first_run_at: float
        last_run_at: float
        run_count: int
        duration_seconds: float
        completion_status: str
        silence_pct: float
        agent_talk_ms: int
        caller_talk_ms: int
        voice_signal_count: int
        cost_usd: float
        cost_breakdown: dict
        agent_talk_ratio: Optional[float] = None
        sentiment_trend: Optional[Any] = None

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class CallDetail:
        id: int
        agent_id: str
        external_id: str
        first_run_at: float
        last_run_at: float
        run_count: int
        duration_seconds: float
        completion_status: str
        silence_pct: float
        agent_talk_ms: int
        caller_talk_ms: int
        voice_signal_count: int
        cost_usd: float
        cost_breakdown: dict
        runs: List[Any]
        voice_signals: List[Any]
        timeline: List[Any]
        recordings: List[Any]
        signal_jumps: List[Any]
        agent_talk_ratio: Optional[float] = None
        sentiment_trend: Optional[Any] = None

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class CallListResponse:
        calls: List[Any]
        page: Page

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class RunListResponse:
        runs: List[Any]
        page: Page

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class SignalDetail:
        id: int
        failure_type: str
        severity: str
        run_id: str
        agent_id: str
        agent_version: str
        step_index: int
        confidence: float
        detected_at: float
        evidence: Dict[str, Any]
        alerted: bool
        shadow: bool
        co_signal_count: int
        title: str
        what: str
        why_it_matters: str
        evidence_summary: str
        suggested_fixes: List[Dict[str, Any]]
        policy_enforceable: bool = False

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class SignalListResponse:
        signals: List[Any]
        page: Page

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class HealthResponse:
        status: str = "ok"
        version: str = "dev"

    @dataclass
    class ReadyResponse:
        status: str = "ok"
        version: str = "dev"
        db: str = "unknown"
        schema_version: Optional[int] = None
        required: int = 0
        pool: Optional[Dict[str, Any]] = None

    @dataclass
    class FailureRatePoint:
        failure_type: str
        day: str
        total_runs: int
        affected_runs: int
        rate: float

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class SystemicPattern:
        failure_type: str
        total_runs: int
        affected_runs: int
        rate: float
        first_seen: Optional[float]
        last_seen: Optional[float]
        is_systemic: bool

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class TokenWindowStat:
        total_tokens: int
        prompt_tokens: int
        completion_tokens: int
        wasted_tokens: int
        total_cost_usd: float
        wasted_cost_usd: float
        wasted_pct: float
        run_count: int
        wasted_run_count: int

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class AgentTokenStats:
        agent_id: str
        windows: Dict[str, Any]
        waste_by_failure_type: List[Any]

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class AgentHealthScore:
        agent_id: str
        score: Optional[int]
        components: Dict[str, Any]
        sample_runs: int
        baseline_ready: bool

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class PatternDay:
        date: str
        signal_count: int
        affected_runs: int

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class PatternRow:
        failure_type: str
        days: List[Any]
        total_occurrences: int
        total_affected_runs: int
        total_runs: int
        pct_of_runs: float
        trending_up: bool

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class AgentPatterns:
        agent_id: str
        rows: List[Any]

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class PatternsResponse:
        agents: List[Any]

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class CostStat:
        total_cost_usd: float
        wasted_cost_usd: float
        wasted_pct: float
        cost_by_failure_type: List[Any] = _field(default_factory=list)

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class DeployRegression:
        deploy_id: int
        version: str
        deployed_at: float
        before_runs: int
        before_signals: int
        before_rate: float
        after_runs: int
        after_signals: int
        after_rate: float
        delta_rate: float
        is_regression: bool

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class UserImpact:
        failure_type: str
        affected_users: int
        total_users: int
        user_impact_rate: float

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class FixRecord:
        id: int
        signal_id: int
        run_id: str
        failure_type: str
        severity: str
        agent_version: str
        fix_type: str
        applied_via: str
        langfuse_prompt_name: Optional[str]
        langfuse_version: Optional[int]
        applied_at: float
        runs_after: int
        recurrences_after: int
        verdict: str

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class FixListResponse:
        fixes: List[Any]

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class AgentInsights:
        input_patterns: List[Any]
        signal_trends: List[Any]
        versions: List[Any]
        time_to_tool: Any
        hourly_pattern: List[Any]
        failure_rates: List[Any]
        systemic_patterns: List[Any]
        deploy_events: List[Any] = _field(default_factory=list)
        cost_stats: Optional[Any] = None
        deploy_regressions: List[Any] = _field(default_factory=list)
        user_impact: List[Any] = _field(default_factory=list)

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    # Phase 4.4 — performance trends

    @dataclass
    class TrendPoint:
        day: str
        total_runs: int
        structural_signal_rate: float
        semantic_signal_rate: float
        cost_usd: float
        avg_latency_ms: Optional[float] = None

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class FailureModeDelta:
        failure_type: str
        current_rate: float
        previous_rate: float
        delta: float
        current_affected_runs: int
        previous_affected_runs: int

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class BaselineComparison:
        failure_type: str
        current_rate: float
        baseline_rate: float
        baseline_sample_runs: int
        baseline_ready: bool
        ratio: Optional[float] = None

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)

    @dataclass
    class AgentPerformanceTrends:
        agent_id: str
        window_days: int
        points: List[Any]
        failure_mode_deltas: List[Any]
        baseline_comparisons: List[Any]

        def model_dump(self):
            import dataclasses

            return dataclasses.asdict(self)
