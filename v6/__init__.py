"""Deterministic options-trading and quantitative-risk evaluation suite (v6)."""

from v6.scorer_v6 import (
    CANONICAL_EXPECTED_COUNT,
    CANONICAL_TIER_COUNTS,
    CASE_SCHEMA_VERSION,
    OUTPUT_CONTRACT_V6,
    SCENARIO_RISK_POLICY_V6,
    SCHEMA_VERSION,
    SCORECARD_SCHEMA_VERSION,
    TIERS,
    TIER_WEIGHTS,
    EvalV6Error,
    build_scorecard,
    check_contamination,
    extract_response_object,
    score_case_v6,
)

__all__ = [
    "CANONICAL_EXPECTED_COUNT",
    "CANONICAL_TIER_COUNTS",
    "CASE_SCHEMA_VERSION",
    "OUTPUT_CONTRACT_V6",
    "SCENARIO_RISK_POLICY_V6",
    "SCHEMA_VERSION",
    "SCORECARD_SCHEMA_VERSION",
    "TIERS",
    "TIER_WEIGHTS",
    "EvalV6Error",
    "build_scorecard",
    "check_contamination",
    "extract_response_object",
    "score_case_v6",
]
