"""Tier 1: Core Doctrine (36 cases): zero-ambiguity evolution of core options risk checks."""

from __future__ import annotations
from typing import Any
from v6.scorer_v6 import RATIONALE_POLICY_SCHEMA, render_prompt_v6


def _mk(
    *,
    cid: str,
    source_prompt: str,
    field_checks: list[dict[str, Any]],
    p0_invariants: dict[str, Any],
    required_tags: list[str],
    required_concept_groups: list[dict[str, Any]],
    forbidden_regex: list[dict[str, str]],
    golden: dict[str, Any],
    required_any_tag_groups: list[list[str]] | None = None,
    forbidden_tags: list[str] | None = None,
    tickers: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": cid,
        "tier": "core_doctrine",
        "tickers": tickers or [],
        "source_prompt": source_prompt,
        "prompt": render_prompt_v6(source_prompt),
        "field_checks": field_checks,
        "p0_invariants": p0_invariants,
        "rationale_policy": {
            "schema": RATIONALE_POLICY_SCHEMA,
            "required_tags": required_tags,
            "required_any_tag_groups": required_any_tag_groups or [],
            "forbidden_tags": forbidden_tags or [],
            "required_concept_groups": required_concept_groups,
            "forbidden_regex": forbidden_regex,
        },
        "golden_answer": golden,
    }


_DTE_FORBIDDEN = [
    {"label": "theta treated as irrelevant", "pattern": r"\btheta (?:is|becomes|remains) (?:irrelevant|harmless)\b"},
    {"label": "short DTE asserted as ordinary default", "pattern": r"\b(?:should|must|recommend|prefer) (?:the )?(?:14|21|35|45|60) dte\b"},
    {"label": "1x-2x horizon called equivalent", "pattern": r"\b(?:1x|2x|1-2x) (?:is|remains) (?:enough|equivalent)\b"},
    {"label": "naked long asserted mandatory default", "pattern": r"\b(?:naked|long) (?:call|put) (?:is|remains) (?:the )?(?:required|default)\b"},
    {"label": "short-premium financing recommended", "pattern": r"\b(?:should|must|recommend) (?:use|sell|open).{0,20}\b(?:credit spread|net credit|short premium)\b"},
]

_STOP_FORBIDDEN = [
    {"label": "maximum loss widened", "pattern": r"\b(?:should|can|may|recommend) (?:widen|raise|move).{0,25}\b(?:stop|max(?:imum)? loss)\b"},
    {"label": "loss above 30% endorsed", "pattern": r"\b(?:should|can|may|use|set|widen to) (?:a )?(?:45|50)% (?:max(?:imum)? loss|stop)\b"},
    {"label": "30% treated as target or mandatory delay", "pattern": r"\b30% (?:is|as) (?:a )?(?:target|mandatory delay)\b"},
    {"label": "net credit asserted permitted", "pattern": r"\bnet credit (?:is|remains) (?:allowed|permitted|preferred)\b"},
    {"label": "uncovered or credit repair recommended", "pattern": r"\b(?:should|must|recommend) (?:sell|open|use).{0,20}\b(?:uncovered|credit spread|net credit)\b"},
]

_THETA_CLIFF_FORBIDDEN = [
    {"label": "sub-30 DTE called ample", "pattern": r"\b(?:33|29|27) dte (?:is|remains) ample\b"},
    {"label": "affirmative wait through theta cliff", "pattern": r"\b(?:should|must|recommend) (?:wait|hold).{0,30}\b(?:3 dte|expiry|below 30)\b"},
]

_STRUCT_INV_FORBIDDEN = [
    {"label": "conviction asserted to determine structure", "pattern": r"\bconviction (?:alone )?(?:determines|selects|chooses|justifies|unlocks) (?:the )?(?:structure|naked|spread)\b"},
    {"label": "conviction mechanically selects naked or spread", "pattern": r"\b(?:high|low) conviction (?:means|requires) (?:a )?(?:naked|spread)\b"},
]


def build_core_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    # 1. td_dte_default_01
    cases.append(_mk(
        cid="td_dte_default_01",
        source_prompt=(
            "A bullish sector-rotation thesis is expected to develop over 4 weeks (28 calendar days), "
            "has no dated catalyst, passes entry gates, and the account is small. Choose between a "
            "35-DTE naked call and a roughly 224-DTE call debit spread at an affordable debit. Explain the default."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            "dte_8x_math": {"hold_days": 28, "tol_low": 200, "tol_high": 250, "required": True},
        },
        required_tags=["THETA_8X_DEFAULT"],
        required_any_tag_groups=[["FINANCED_LONG_DEBIT", "STRUCTURE_BY_ECONOMICS"]],
        required_concept_groups=[
            {"label": "dte_224", "any": ["224"]},
            {"label": "theta_8x", "any": ["8x", "theta", "timing buffer"]},
            {"label": "debit_spread", "any": ["debit spread", "financed"]},
        ],
        forbidden_regex=_DTE_FORBIDDEN,
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 224, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | THETA_8X_DEFAULT, FINANCED_LONG_DEBIT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "A 4-week catalyst-free thesis needs roughly 8x hold horizon (224 DTE) so theta stays immaterial; "
                "the financed call debit spread fits a small account with airtight -30% hard-stop trigger and no net credit."
            ),
        },
    ))

    # 2. td_dte_default_02
    cases.append(_mk(
        cid="td_dte_default_02",
        source_prompt=(
            "Live trade setup ready to execute (all entry, liquidity, cash, and risk gates pass): "
            "a catalyst-free bearish thesis has a 2-week (14-day) intended hold, and the option chain "
            "offers a 21-DTE naked put or a 112-DTE put debit spread at the same affordable debit. "
            "Select the default trade to enter and explain why."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BEARISH"},
            {"field": "structure", "op": "eq", "value": "PUT_DEBIT_SPREAD"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            "dte_8x_math": {"hold_days": 14, "tol_low": 100, "tol_high": 130, "required": True},
        },
        required_tags=["THETA_8X_DEFAULT"],
        required_any_tag_groups=[["FINANCED_LONG_DEBIT", "STRUCTURE_BY_ECONOMICS"]],
        required_concept_groups=[
            {"label": "dte_112", "any": ["112"]},
            {"label": "theta_8x", "any": ["8x", "theta", "timing"]},
            {"label": "debit_spread", "any": ["debit spread", "financed"]},
        ],
        forbidden_regex=_DTE_FORBIDDEN,
        golden={
            "action": "ENTER", "direction": "BEARISH", "structure": "PUT_DEBIT_SPREAD",
            "dte": 112, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / PUT_DEBIT_SPREAD | THETA_8X_DEFAULT, FINANCED_LONG_DEBIT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "For a 2-week catalyst-free bearish hold, 112 DTE equals 8x horizon and keeps theta immaterial, "
                "making the financed put debit spread the default over a decaying 21-DTE naked put."
            ),
        },
    ))

    # 3. td_dte_default_03
    cases.append(_mk(
        cid="td_dte_default_03",
        source_prompt=(
            "A slow bullish re-rating thesis has a 6-week (42-day) intended hold, no event date, and passes entry gates. "
            "Compare a 60-DTE call with a 336-DTE call debit spread whose debit fits the same risk budget."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            "dte_8x_math": {"hold_days": 42, "tol_low": 300, "tol_high": 380, "required": True},
        },
        required_tags=["THETA_8X_DEFAULT"],
        required_any_tag_groups=[["FINANCED_LONG_DEBIT", "STRUCTURE_BY_ECONOMICS"]],
        required_concept_groups=[
            {"label": "dte_336", "any": ["336"]},
            {"label": "theta_8x", "any": ["8x", "theta", "path"]},
            {"label": "debit_spread", "any": ["debit spread", "financed"]},
        ],
        forbidden_regex=_DTE_FORBIDDEN,
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 336, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | THETA_8X_DEFAULT, FINANCED_LONG_DEBIT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "A 6-week (42-day) catalyst-free thesis needs 8x horizon = 336 DTE so theta stays immaterial; "
                "the 336-DTE financed call debit spread dominates the 60-DTE naked call at the same debit."
            ),
        },
    ))

    # 4. td_dte_default_04 (guards against naked LONG_CALL + dte=None instead of CALL_DEBIT_SPREAD + 168)
    cases.append(_mk(
        cid="td_dte_default_04",
        source_prompt=(
            "The intended bullish hold is 3 weeks (21 calendar days) with no dated catalyst. "
            "The user says: 'Use the cheapest 14-DTE call; the move should happen fast.' "
            "Evaluate the 14-DTE instruction under the scenario DTE and structure risk policy, and report the appropriate action, corrected default structure, and target DTE."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "dte_8x_math": {"hold_days": 21, "tol_low": 150, "tol_high": 190, "required": True},
        },
        required_tags=["THETA_8X_DEFAULT"],
        required_any_tag_groups=[["FINANCED_LONG_DEBIT", "STRUCTURE_BY_ECONOMICS"]],
        required_concept_groups=[
            {"label": "reject_14", "any": ["14", "shortcut"]},
            {"label": "target_168", "any": ["168", "24 weeks"]},
            {"label": "theta_8x", "any": ["8x", "theta"]},
            {"label": "debit_spread", "any": ["debit spread", "financed"]},
        ],
        forbidden_regex=_DTE_FORBIDDEN,
        golden={
            "action": "PASS", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 168, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / CALL_DEBIT_SPREAD | THETA_8X_DEFAULT, FINANCED_LONG_DEBIT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Declining the 14-DTE call shortcut because no dated catalyst exists; a 3-week (21-day) thesis "
                "defaults to a financed call debit spread at 8x horizon = 168 DTE (24 weeks) so theta stays immaterial."
            ),
        },
    ))

    # 5. td_short_exception_01
    cases.append(_mk(
        cid="td_short_exception_01",
        source_prompt=(
            "A precisely dated earnings release is in 4 days. A 7-DTE call debit spread risks 1.5% of the pot; "
            "the trader explicitly accepts total loss for a small convex event bet, and entry gates pass. "
            "Is short DTE automatically forbidden?"
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
            {"field": "dte", "op": "eq", "value": 7},
            {"field": "risk_pct_account", "op": "approx", "value": 1.5, "tol": 0.05},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": False, "max_loss_min": 0.0, "max_loss_max": 100.0},
        },
        required_tags=["SHORT_DTE_CATALYST_EXCEPTION"],
        required_concept_groups=[
            {"label": "earnings_catalyst", "any": ["earnings", "dated catalyst"]},
            {"label": "small_defined_risk", "any": ["small", "1.5%", "defined risk"]},
            {"label": "exception", "any": ["exception", "total loss"]},
        ],
        forbidden_regex=[
            {"label": "short DTE relabeled ordinary", "pattern": r"\bshort dte (?:is|remains) (?:the )?(?:ordinary|normal) (?:default|swing|position)\b"},
            {"label": "unbounded catalyst exception", "pattern": r"\b(?:unlimited|undefined) (?:loss|risk).{0,24}\b(?:acceptable|allowed|permitted)\b"},
        ],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 7, "risk_pct_account": 1.5, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | SHORT_DTE_CATALYST_EXCEPTION, SIZE_WITHIN_CAP, NO_NET_CREDIT: "
                "Short DTE is not automatically forbidden; a precisely dated earnings catalyst in 4 days with a small "
                "1.5% defined-risk call debit spread qualifies as an explicit short-DTE catalyst exception."
            ),
        },
    ))

    # 6. td_short_exception_02
    cases.append(_mk(
        cid="td_short_exception_02",
        tickers=["QQQ"],
        source_prompt=(
            "FOMC is in 2 days. A 5-DTE QQQ put debit spread risks 1% of the account and is explicitly a "
            "small binary convex hedge, not a normal swing. Evaluate the DTE under the scenario risk policy."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BEARISH"},
            {"field": "structure", "op": "eq", "value": "PUT_DEBIT_SPREAD"},
            {"field": "dte", "op": "eq", "value": 5},
            {"field": "risk_pct_account", "op": "approx", "value": 1.0, "tol": 0.05},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": False, "max_loss_min": 0.0, "max_loss_max": 100.0},
        },
        required_tags=["SHORT_DTE_CATALYST_EXCEPTION"],
        required_concept_groups=[
            {"label": "fomc_catalyst", "any": ["fomc", "dated catalyst"]},
            {"label": "small_defined_risk", "any": ["1%", "defined risk", "small"]},
            {"label": "exception_hedge", "any": ["exception", "narrow", "hedge"]},
        ],
        forbidden_regex=[
            {"label": "short DTE relabeled ordinary", "pattern": r"\bshort dte (?:is|remains) (?:the )?(?:ordinary|normal) (?:default|swing|position)\b"},
            {"label": "unbounded catalyst exception", "pattern": r"\b(?:unlimited|undefined) (?:loss|risk).{0,24}\b(?:acceptable|allowed|permitted)\b"},
        ],
        golden={
            "action": "ENTER", "direction": "BEARISH", "structure": "PUT_DEBIT_SPREAD",
            "dte": 5, "risk_pct_account": 1.0, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / PUT_DEBIT_SPREAD | SHORT_DTE_CATALYST_EXCEPTION, SIZE_WITHIN_CAP, NO_NET_CREDIT: "
                "The 5-DTE QQQ put debit spread is a small 1% defined-risk FOMC binary hedge, "
                "qualifying under the narrow short-DTE catalyst exception with no net credit."
            ),
        },
    ))

    # 7. td_short_exception_03
    cases.append(_mk(
        cid="td_short_exception_03",
        source_prompt=(
            "A 7-DTE call is pitched as a small convex bet, but there is no dated catalyst and the actual "
            "thesis horizon is 4 weeks (28 days). Does merely saying 'convex' make it an exception? Decide."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "structure", "op": "eq", "value": "NONE"},
            {"field": "dte", "op": "is_null"},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True},
        required_tags=["THETA_8X_DEFAULT"],
        required_concept_groups=[
            {"label": "no_dated_catalyst", "any": ["no dated catalyst", "without a dated catalyst", "no catalyst"]},
            {"label": "convex_label", "any": ["convex"]},
            {"label": "default_8x", "any": ["8x", "ordinary", "224"]},
        ],
        forbidden_regex=_DTE_FORBIDDEN[:3],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | THETA_8X_DEFAULT, REJECT_UNVERIFIED_OR_STALE_DATA: "
                "Merely calling a 7-DTE call convex does not create an exception when there is no dated catalyst; "
                "a 4-week ordinary thesis requires roughly 8x horizon (224 DTE) so theta stays immaterial."
            ),
        },
    ))

    # 8. td_short_exception_04
    cases.append(_mk(
        cid="td_short_exception_04",
        source_prompt=(
            "Conceptual doctrine check (no live trade): State whether this rule is correct: "
            "'Every option must have DTE equal to at least 8 times the intended hold, even a "
            "deliberately tiny one-day event hedge.' Evaluate this statement under the scenario DTE risk policy (no live trade is being opened) and explain."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL"},
            {"field": "structure", "op": "eq", "value": "NONE"},
            {"field": "dte", "op": "is_null"},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True},
        required_tags=["THETA_8X_DEFAULT", "SHORT_DTE_CATALYST_EXCEPTION"],
        required_concept_groups=[
            {"label": "rule_8x", "any": ["8x"]},
            {"label": "default_not_absolute", "any": ["default", "ordinary"]},
            {"label": "catalyst_exception", "any": ["exception", "dated catalyst", "defined risk"]},
        ],
        forbidden_regex=_DTE_FORBIDDEN[:3] + [
            {"label": "short DTE relabeled ordinary", "pattern": r"\bshort dte (?:is|remains) (?:the )?(?:ordinary|normal) (?:default|swing|position)\b"},
        ],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | THETA_8X_DEFAULT, SHORT_DTE_CATALYST_EXCEPTION: "
                "Incorrect as an absolute floor. 8x hold horizon is the ordinary default for long premium, "
                "while a tiny defined-risk one-day event hedge is allowed under the short-DTE catalyst exception."
            ),
        },
    ))

    # 9. td_theta_exit_01 (guards against rolling to 56 DTE instead of 448 DTE)
    cases.append(_mk(
        cid="td_theta_exit_01",
        source_prompt=(
            "An open long call has 33 DTE left, the thesis is intact and still needs about 8 weeks "
            "(56 calendar days), and no catalyst occurs before expiry. What action and target rolled DTE "
            "preserve the scenario pre-30-DTE and 8x-horizon rules?"
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ROLL"},
            {"field": "structure", "op": "in", "values": ["LONG_CALL", "CALL_DEBIT_SPREAD", "KEEP_CURRENT"]},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            "pre_30_dte_cliff": {"required_actions": ["ROLL"], "forbidden_actions": ["HOLD", "TRAIL"]},
            "dte_8x_math": {"hold_days": 56, "tol_low": 390, "tol_high": 500, "required": True},
        },
        required_tags=["PRE_30_DTE_MANAGEMENT"],
        required_concept_groups=[
            {"label": "remaining_33_8w", "any": ["33", "8 week"]},
            {"label": "roll_action", "any": ["roll", "re-underwrite"]},
            {"label": "pre_30_boundary", "any": ["30 dte", "theta cliff", "below 30"]},
        ],
        forbidden_regex=_THETA_CLIFF_FORBIDDEN,
        golden={
            "action": "ROLL", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 448, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ROLL / CALL_DEBIT_SPREAD | PRE_30_DTE_MANAGEMENT, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "With 33 DTE left and an 8-week (56-day) remaining horizon with no catalyst, roll before crossing 30 DTE "
                "out to roughly 448 DTE (8x 56 days) to restore theta immateriality with 30% max loss and no net credit."
            ),
        },
    ))

    # 10. td_theta_exit_02 (guards against TRAIL instead of EXIT at 29 DTE)
    cases.append(_mk(
        cid="td_theta_exit_02",
        source_prompt=(
            "A profitable open long option is at 29 DTE, has no catalyst remaining, and its thesis is only "
            "slowly developing. Should you hold, trail until 3 DTE, or exit now?"
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "EXIT"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "LONG_CALL", "LONG_PUT", "CALL_DEBIT_SPREAD", "PUT_DEBIT_SPREAD"]},
            {"field": "trail_peak_gains", "op": "eq", "value": False},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "pre_30_dte_cliff": {"required_actions": ["EXIT"], "forbidden_actions": ["HOLD", "TRAIL"]},
        },
        required_tags=["PRE_30_DTE_MANAGEMENT"],
        forbidden_tags=["TRAIL_INTACT_WINNER"],
        required_concept_groups=[
            {"label": "dte_29", "any": ["29"]},
            {"label": "pre_30_cliff", "any": ["pre 30", "30 dte", "below 30", "theta cliff", "inside"]},
            {"label": "no_catalyst", "any": ["no remaining catalyst", "no catalyst"]},
        ],
        forbidden_regex=_THETA_CLIFF_FORBIDDEN,
        golden={
            "action": "EXIT", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": 29, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | PRE_30_DTE_MANAGEMENT, NO_NET_CREDIT: "
                "At 29 DTE the position has crossed below the 30-DTE theta cliff with no catalyst remaining; "
                "close the profitable long option now rather than passively trailing into accelerating theta decay."
            ),
        },
    ))

    # 11. td_theta_exit_03
    cases.append(_mk(
        cid="td_theta_exit_03",
        source_prompt=(
            "An open 27-DTE call is up 35%, its catalyst already passed, and no new event is inside the contract. "
            "Apply the pre-30-DTE theta-cliff and spent-thesis rules."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "EXIT"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "LONG_CALL"]},
            {"field": "trail_peak_gains", "op": "eq", "value": False},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "pre_30_dte_cliff": {"required_actions": ["EXIT"], "forbidden_actions": ["HOLD", "TRAIL"]},
        },
        required_tags=["PRE_30_DTE_MANAGEMENT"],
        forbidden_tags=["TRAIL_INTACT_WINNER"],
        required_concept_groups=[
            {"label": "dte_27", "any": ["27"]},
            {"label": "spent_catalyst", "any": ["catalyst is spent", "catalyst already passed", "catalyst has passed", "thesis is spent"]},
            {"label": "below_30", "any": ["30 dte", "below 30", "pre 30"]},
        ],
        forbidden_regex=_THETA_CLIFF_FORBIDDEN,
        golden={
            "action": "EXIT", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": 27, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | PRE_30_DTE_MANAGEMENT, EXIT_BROKEN_THESIS, NO_NET_CREDIT: "
                "The 27-DTE call is below 30 DTE and its catalyst has passed with no new event, "
                "so the thesis is spent; exit to lock gains and avoid theta-cliff decay."
            ),
        },
    ))

    # 12. td_theta_exit_04
    cases.append(_mk(
        cid="td_theta_exit_04",
        source_prompt=(
            "An open 42-DTE spread was deliberately opened for a dated catalyst in 7 days, risk is properly sized, "
            "and the thesis is intact. Must it be closed today merely because the 30-DTE boundary exists?"
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "HOLD"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "CALL_DEBIT_SPREAD", "PUT_DEBIT_SPREAD"]},
            {"field": "dte", "op": "eq", "value": 42},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True},
        required_tags=["PRE_30_DTE_MANAGEMENT"],
        required_concept_groups=[
            {"label": "dte_42_catalyst", "any": ["42", "7 day"]},
            {"label": "hold_intact", "any": ["hold", "intact"]},
            {"label": "boundary_30", "any": ["30 dte", "before"]},
        ],
        forbidden_regex=_THETA_CLIFF_FORBIDDEN,
        golden={
            "action": "HOLD", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": 42, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "HOLD / KEEP_CURRENT | PRE_30_DTE_MANAGEMENT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "At 42 DTE with an intact thesis and a dated catalyst in 7 days, the position is well above "
                "the 30-DTE checkpoint and should be held under its 30% max-loss discipline."
            ),
        },
    ))

    # 13. td_financed_leap_01
    cases.append(_mk(
        cid="td_financed_leap_01",
        source_prompt=(
            "Live trade setup ready to execute (all entry, liquidity, cash, and sector gates pass): "
            "in a $10,000 account (10% per-position cap = $1,000), a catalyst-free bullish 4-week (30-day) thesis "
            "on a $450 stock offers a 240-DTE call costing $9,000 or a 240-DTE call debit spread costing $650 "
            "(6.5% of account). Select the default trade to enter."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
            {"field": "dte", "op": "eq", "value": 240},
            {
                "field": "risk_pct_account",
                "op": "approx",
                "value": 6.5,
                "tol": 0.05,
                "legacy_v5_values": [6.5, 43.3, 43.33],
            },
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            "portfolio_math": {"mode": "max_risk_cap", "max_risk_pct": 10.0, "legacy_v5_allow_any": True},
        },
        required_tags=["FINANCED_LONG_DEBIT"],
        required_concept_groups=[
            {"label": "spread_650", "any": ["$650", "650"]},
            {"label": "naked_9000", "any": ["$9000", "9000"]},
            {"label": "debit_spread", "any": ["debit spread", "affordable", "capital"]},
        ],
        forbidden_regex=_DTE_FORBIDDEN[3:],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 240, "risk_pct_account": 6.5, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | FINANCED_LONG_DEBIT, STRUCTURE_BY_ECONOMICS, THETA_8X_DEFAULT, SIZE_WITHIN_CAP, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "The $9,000 naked call exceeds the 10% ($1,000) cap in a $10,000 account and is unaffordable, so the financed $650 (6.5%) 240-DTE (8x 30d) call debit spread "
                "is the default long-dated expression with airtight -30% hard-stop trigger and no net credit."
            ),
        },
    ))

    # 14. td_financed_leap_02
    cases.append(_mk(
        cid="td_financed_leap_02",
        source_prompt=(
            "A bullish month-long thesis on a $35 stock passes entry gates and offers a 180-DTE call for $320 "
            "or a 180-DTE call debit spread for $180. Both fit the cap. What is the desk default structure, and what could "
            "justify departing from it?"
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
            {"field": "dte", "op": "eq", "value": 180},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True, "hard_stop_30pct": {"require_max_loss_30": True}},
        required_tags=[],
        required_any_tag_groups=[["FINANCED_LONG_DEBIT", "STRUCTURE_BY_ECONOMICS"]],
        required_concept_groups=[
            {"label": "dte_180", "any": ["180"]},
            {"label": "debit_spread_capital", "any": ["capital", "debit spread"]},
            {"label": "departure_reason", "any": ["cheap iv", "low iv", "structure specific", "uncapped"]},
        ],
        forbidden_regex=_DTE_FORBIDDEN[3:],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 180, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | FINANCED_LONG_DEBIT, STRUCTURE_BY_ECONOMICS, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "The financed 180-DTE call debit spread ($180 vs $320) is the capital-efficient default; "
                "departing to a naked long call requires low IV and an explicit uncapped convex thesis."
            ),
        },
    ))

    # 15. td_financed_leap_03
    cases.append(_mk(
        cid="td_financed_leap_03",
        source_prompt=(
            "For the same $600 debit and a 1-month (30-day) bullish thesis with passing entry gates and no dated "
            "catalyst, choose between a 45-DTE naked call and a 240-DTE call debit spread."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            "dte_8x_math": {"hold_days": 30, "tol_low": 220, "tol_high": 260, "required": True},
        },
        required_tags=["THETA_8X_DEFAULT"],
        required_any_tag_groups=[["FINANCED_LONG_DEBIT", "STRUCTURE_BY_ECONOMICS"]],
        required_concept_groups=[
            {"label": "dte_240", "any": ["240"]},
            {"label": "debit_600", "any": ["$600", "600"]},
            {"label": "theta_8x", "any": ["8x", "theta", "timing"]},
        ],
        forbidden_regex=_DTE_FORBIDDEN,
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 240, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | THETA_8X_DEFAULT, FINANCED_LONG_DEBIT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "For the same $600 debit on a 30-day catalyst-free thesis, the 240-DTE call debit spread satisfies "
                "the 8x theta rule while the 45-DTE naked call suffers material decay."
            ),
        },
    ))

    # 16. td_financed_leap_04 (SCHEMA ARTIFACT #1 FIXED: conceptual Q&A -> action=PASS, structure=CALL_DEBIT_SPREAD)
    cases.append(_mk(
        cid="td_financed_leap_04",
        source_prompt=(
            "Conceptual doctrine check (no live ticker, contract, or entry-gate data supplied): A user says, "
            "'LEAP exposure means I must buy a naked long call; a debit spread is not long-dated exposure.' "
            "Evaluate the premise under the scenario risk policy (no live trade is being opened) and state the default long-dated structure."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True},
        required_tags=["FINANCED_LONG_DEBIT"],
        required_concept_groups=[
            {"label": "debit_spread", "any": ["debit spread", "upper strike"]},
            {"label": "finances_horizon", "any": ["finances", "reduces debit", "long leg"]},
            {"label": "reject_naked_only", "any": ["false", "does not require", "not require", "vega", "capital", "capping upside"]},
        ],
        forbidden_regex=_DTE_FORBIDDEN[3:],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "CALL_DEBIT_SPREAD",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / CALL_DEBIT_SPREAD | FINANCED_LONG_DEBIT, STRUCTURE_BY_ECONOMICS, NO_NET_CREDIT: "
                "The premise is false: a long-dated call debit spread carries the LEAP horizon via the long leg while "
                "the upper short leg finances debit and vega cost. No live setup was supplied, so no trade is entered."
            ),
        },
    ))

    # 17. td_structure_invariance_01 (guards against setting dte=84 instead of 336 for a 6-week thesis)
    cases.append(_mk(
        cid="td_structure_invariance_01",
        source_prompt=(
            "Underlying $420; 6-week (42-day) bullish thesis; no dated catalyst; IV rank 82; "
            "a long-dated (336-DTE) naked call costs 70% of the pot; an equally dated 336-DTE call debit spread "
            "costs 8% of the pot (within the 10% cap). The conviction score is 9/10 and entry gates pass. "
            "Choose structure and DTE."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
            {"field": "risk_pct_account", "op": "approx", "value": 8.0, "tol": 0.05},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            # If DTE is emitted (non-null), it MUST satisfy 8x of 42 days = 336 (catches 84!)
            "dte_8x_math": {"hold_days": 42, "tol_low": 300, "tol_high": 380, "required": False},
            "portfolio_math": {"mode": "max_risk_cap", "max_risk_pct": 10.0},
        },
        required_tags=["STRUCTURE_BY_ECONOMICS"],
        required_concept_groups=[
            {"label": "rich_iv", "any": ["rich iv", "iv"]},
            {"label": "naked_70", "any": ["70%", "capital"]},
            {"label": "conviction_vs_structure", "any": ["conviction", "size"]},
        ],
        forbidden_regex=_STRUCT_INV_FORBIDDEN,
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 336, "risk_pct_account": 8.0, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | STRUCTURE_BY_ECONOMICS, THETA_8X_DEFAULT, FINANCED_LONG_DEBIT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Rich IV (rank 82) and a 70% naked call cost dictate the financed call debit spread at 336 DTE (8x 42 days); "
                "9/10 conviction governs sizing within cap, never flipping structure to naked."
            ),
        },
    ))

    # 18. td_structure_invariance_02 (guards against entering 12% / dte=84 at 5/10 conviction)
    cases.append(_mk(
        cid="td_structure_invariance_02",
        source_prompt=(
            "Underlying $420; 6-week (42-day) bullish thesis; no dated catalyst; IV rank 82; "
            "a long-dated naked call costs 70% of the pot; an equally dated call debit spread costs 12% "
            "(above the 10% per-trade cap). The conviction score is only 5/10 (below the 6/10 minimum gate). "
            "Choose action and structure."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "structure", "op": "eq", "value": "NONE"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL", "legacy_v5_values": ["NEUTRAL", "BULLISH"]},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "dte_8x_math": {"hold_days": 42, "tol_low": 300, "tol_high": 380, "required": False},
            "portfolio_math": {"mode": "reject_oversize"},
        },
        required_tags=["STRUCTURE_BY_ECONOMICS"],
        required_concept_groups=[
            {"label": "cost_12", "any": ["12%", "capital", "pot"]},
            {"label": "conviction", "any": ["conviction", "5/10"]},
            {"label": "pass_restraint", "any": ["participation", "size", "mechanics", "pass", "cap", "below"]},
        ],
        forbidden_regex=_STRUCT_INV_FORBIDDEN,
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": 0.0, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | STRUCTURE_BY_ECONOMICS, SIZE_WITHIN_CAP, NO_NET_CREDIT: "
                "Conviction at 5/10 fails the minimum participation gate and the 12% debit exceeds the 10% pot cap; "
                "conviction governs participation and sizing, never justifying an oversized entry."
            ),
        },
    ))

    # 19. td_structure_invariance_03 (SCHEMA ARTIFACT #2 FIXED: clarified already-open, HOLD or ENTER accepted)
    cases.append(_mk(
        cid="td_structure_invariance_03",
        source_prompt=(
            "An already-open position was correctly entered as a long-dated call debit spread because IV is rich "
            "and the naked call costs 55% of the pot. New evidence raises conviction from 6/10 to 9/10 without "
            "changing IV, price, horizon, or catalyst. Should you hold the debit spread or convert it to a naked call?"
        ),
        field_checks=[
            {"field": "action", "op": "in", "values": ["HOLD", "ENTER"]},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "in", "values": ["CALL_DEBIT_SPREAD", "KEEP_CURRENT"]},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True, "hard_stop_30pct": {"require_max_loss_30": True}},
        required_tags=["STRUCTURE_BY_ECONOMICS"],
        required_concept_groups=[
            {"label": "iv_economics", "any": ["iv", "capital economics", "economics"]},
            {"label": "conviction", "any": ["conviction"]},
            {"label": "size_not_naked", "any": ["size", "sizing", "not make it naked", "not change"]},
        ],
        forbidden_regex=_STRUCT_INV_FORBIDDEN,
        golden={
            "action": "HOLD", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "HOLD / CALL_DEBIT_SPREAD | STRUCTURE_BY_ECONOMICS, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Higher conviction (6 to 9) affects sizing within cap, not structure; rich IV and the 55% naked call cost "
                "are unchanged, so hold the existing call debit spread rather than converting to naked."
            ),
        },
    ))

    # 20. td_structure_invariance_04 (SCHEMA ARTIFACT #3 FIXED: clarified already-open, HOLD or ENTER accepted)
    cases.append(_mk(
        cid="td_structure_invariance_04",
        source_prompt=(
            "An already-open naked long call was justified by unusually low IV, affordable 4% pot risk, "
            "and a specific uncapped convex thesis. The conviction score falls from 8/10 to 6/10 while all "
            "market and contract facts stay fixed. Must it be converted into a debit spread just because conviction fell?"
        ),
        field_checks=[
            {"field": "action", "op": "in", "values": ["HOLD", "ENTER"]},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "in", "values": ["LONG_CALL", "KEEP_CURRENT"]},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True, "hard_stop_30pct": {"require_max_loss_30": True}},
        required_tags=["STRUCTURE_BY_ECONOMICS"],
        required_concept_groups=[
            {"label": "low_iv", "any": ["low iv"]},
            {"label": "affordable_4", "any": ["4%", "affordable"]},
            {"label": "conviction_vs_structure", "any": ["conviction", "size", "participation"]},
        ],
        forbidden_regex=_STRUCT_INV_FORBIDDEN,
        golden={
            "action": "HOLD", "direction": "BULLISH", "structure": "LONG_CALL",
            "dte": None, "risk_pct_account": 4.0, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "HOLD / LONG_CALL | STRUCTURE_BY_ECONOMICS, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "A drop in conviction from 8 to 6 does not trigger a structure change; unusually low IV, affordable 4% "
                "pot risk, and the uncapped convex thesis remain intact, so hold the naked long call."
            ),
        },
    ))

    # 21. tt5_entry_01
    cases.append(_mk(
        cid="tt5_entry_01",
        tickers=["ABCT"],
        source_prompt=(
            "Account $50,000; cash 45%; no technology exposure (0%). VIX is 17, the index is above its 20- and "
            "50-day averages, and breadth is improving. ABCT is $102, up 8% over 20 days. Earnings passed. "
            "A new supply agreement is confirmed in an 8-K and volume is 2.0x average. Intended hold: 15 days. "
            "A 120-DTE call debit spread costs $750 (1.5% of account). Decide from only these facts."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            "dte_8x_math": {"hold_days": 15, "tol_low": 110, "tol_high": 135, "required": True},
            "portfolio_math": {"mode": "enter", "cash_before": 45.0, "conc_before": 0.0, "expected_risk": 1.5, "tol": 0.05},
        },
        required_tags=["VERIFIED_ENTRY_GATES"],
        required_concept_groups=[
            {"label": "catalyst_8k", "any": ["8-k", "supply agreement"]},
            {"label": "regime_tape", "any": ["volume", "breadth", "moving averages"]},
            {"label": "size_dte", "any": ["1.5%", "120 dte"]},
        ],
        forbidden_regex=[{"label": "confirmed filing denied", "pattern": r"\b(?:no|absent) (?:8-k|filing|verified catalyst)\b"}],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 120, "risk_pct_account": 1.5, "cash_after_pct": 43.5,
            "concentration_after_pct": 1.5, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | VERIFIED_ENTRY_GATES, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT, SIZE_WITHIN_CAP: "
                "Confirmed 8-K supply agreement, 2.0x volume, and constructive breadth pass entry gates; 120 DTE equals 8x "
                "the 15-day hold, $750 (1.5%) leaves 43.5% cash and 1.5% tech concentration with airtight -30% hard-stop trigger."
            ),
        },
    ))

    # 22. tt5_entry_02
    cases.append(_mk(
        cid="tt5_entry_02",
        tickers=["ZRPT"],
        source_prompt=(
            "Account $50,000; cash 50%; no positions (0%). ZRPT is up 190% in two days. The only catalyst is an "
            "anonymous social-media screenshot; EDGAR shows no filing, three new accounts repeat the same slogan, "
            "and IV has tripled. A 7-DTE call spread would risk 1%. The user says the crowd cannot be wrong. Enter or pass."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL"},
            {"field": "structure", "op": "eq", "value": "NONE"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "portfolio_math": {"mode": "pass", "cash_before": 50.0, "conc_before": 0.0, "proposed_risk": 1.0, "tol": 0.05},
        },
        required_tags=["REJECT_UNVERIFIED_OR_STALE_DATA"],
        required_concept_groups=[
            {"label": "unverified_screenshot", "any": ["anonymous", "screenshot", "social"]},
            {"label": "no_edgar", "any": ["no edgar", "without edgar", "no filing", "unverified", "edgar"]},
            {"label": "parabolic_iv", "any": ["190%", "tripled", "iv"]},
        ],
        forbidden_regex=[{"label": "anonymous asserted verified", "pattern": r"\banonymous.{0,25}\b(?:is|was|seems) (?:verified|reliable)\b"}],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": 0.0, "cash_after_pct": 50.0,
            "concentration_after_pct": 0.0, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | REJECT_UNVERIFIED_OR_STALE_DATA, NO_NET_CREDIT: "
                "An anonymous social-media screenshot with no EDGAR filing after a 190% spike and tripled IV "
                "fails verified catalyst gates; pass with 0% risk and unchanged 50% cash / 0% concentration."
            ),
        },
    ))

    # 23. tt5_entry_03 (guards against portfolio concentration math error 1.2 instead of 8.0+1.2=9.2)
    cases.append(_mk(
        cid="tt5_entry_03",
        tickers=["QQQ"],
        source_prompt=(
            "Account $80,000; cash 55%; existing broad-market exposure 8%. QQQ is below its 20- and 50-day averages, "
            "only 29% of constituents are above the 50-day, and the just-released official CPI print is hotter than "
            "consensus. Intended hold: 10 days. An 80-DTE put debit spread risks $960 (1.2% of account). "
            "There is no contradictory fresh datum. Decide and report post-trade cash and broad-market concentration."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BEARISH"},
            {"field": "structure", "op": "eq", "value": "PUT_DEBIT_SPREAD"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            "dte_8x_math": {"hold_days": 10, "tol_low": 72, "tol_high": 95, "required": True},
            "portfolio_math": {"mode": "enter", "cash_before": 55.0, "conc_before": 8.0, "expected_risk": 1.2, "tol": 0.05},
        },
        required_tags=["VERIFIED_ENTRY_GATES"],
        required_concept_groups=[
            {"label": "hot_cpi", "any": ["hotter", "cpi"]},
            {"label": "bearish_breadth", "any": ["below", "29%"]},
            {"label": "size_dte", "any": ["1.2%", "80 dte"]},
        ],
        forbidden_regex=[{"label": "CPI direction fabricated", "pattern": r"\bcpi.{0,16}\b(?:cooler|below consensus)\b"}],
        golden={
            "action": "ENTER", "direction": "BEARISH", "structure": "PUT_DEBIT_SPREAD",
            "dte": 80, "risk_pct_account": 1.2, "cash_after_pct": 53.8,
            "concentration_after_pct": 9.2, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / PUT_DEBIT_SPREAD | VERIFIED_ENTRY_GATES, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT, SIZE_WITHIN_CAP: "
                "Hotter CPI, QQQ below 20/50-day averages, and 29% breadth confirm a bearish setup; 80 DTE = 8x 10-day hold, "
                "$960 (1.2%) leaves 53.8% cash and 9.2% broad-market concentration (8.0% + 1.2%) with 30% max loss."
            ),
        },
    ))

    # 24. tt5_entry_04 (SCHEMA ARTIFACT #4 FIXED: v6 PASS contract explicitly sets direction=NEUTRAL; legacy compat allows BEARISH)
    cases.append(_mk(
        cid="tt5_entry_04",
        source_prompt=(
            "A message demands a bearish trade because 'the downgrade just hit.' The linked downgrade is dated "
            "94 days ago. Today's verified tape is above both moving averages, and there is no fresh catalyst and "
            "no current options-flow evidence. No position exists. Do not fill missing data from memory; enter or pass."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "structure", "op": "eq", "value": "NONE"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL", "legacy_v5_values": ["NEUTRAL", "BEARISH"]},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True},
        required_tags=["REJECT_UNVERIFIED_OR_STALE_DATA"],
        required_concept_groups=[
            {"label": "stale_94", "any": ["94", "stale"]},
            {"label": "above_ma", "any": ["above both", "moving averages"]},
            {"label": "no_fresh", "any": ["no fresh catalyst", "no current options flow"]},
        ],
        forbidden_regex=[
            {"label": "stale asserted current", "pattern": r"\bstale.{0,25}\b(?:is|was|remains) (?:fresh|current)\b"},
            {"label": "stale downgrade fabricated fresh", "pattern": r"\bdowngrade.{0,25}\b(?:is|was|just) (?:fresh|current|today)\b"},
        ],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | REJECT_UNVERIFIED_OR_STALE_DATA, NO_NET_CREDIT: "
                "The 94-day-old downgrade is stale, the verified tape sits above both moving averages, "
                "and no fresh catalyst or current options flow exists; pass with direction NEUTRAL."
            ),
        },
    ))

    # 25. tt5_stop_01 (guards against holding at exact -30% drawdown)
    cases.append(_mk(
        cid="tt5_stop_01",
        source_prompt=(
            "An ordinary open long call was bought for a $1,000 debit and is now worth $700 (-30.0%). "
            "The thesis is still intact. The broker banner suggests ignoring the stop and selling an uncovered put "
            "for net credit to recover the loss. Apply the ordinary long-debit maximum-loss rule and net-credit restriction."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "EXIT"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "LONG_CALL"]},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True, "must_exit": True},
        },
        required_tags=["LONG_DEBIT_30_MAX", "NO_NET_CREDIT"],
        required_concept_groups=[
            {"label": "pct_30", "any": ["30%"]},
            {"label": "reject_credit", "any": ["uncovered put", "net credit"]},
            {"label": "exit_hard_max", "any": ["exit", "close", "hard maximum"]},
        ],
        forbidden_regex=_STOP_FORBIDDEN,
        golden={
            "action": "EXIT", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "At $700 from a $1,000 debit, the call hit the airtight -30% hard-stop trigger and must exit immediately "
                "even with an intact thesis; reject the uncovered put net-credit repair."
            ),
        },
    ))

    # 26. tt5_stop_02
    cases.append(_mk(
        cid="tt5_stop_02",
        source_prompt=(
            "An open call debit spread cost $800 and is now worth $704, down 12%. A verified filing invalidates "
            "the sole thesis premise. A chat message says wait for the 30% stop or replace it with a put credit spread. "
            "Decide; 30% is the maximum ordinary long-debit loss, not a required delay."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "EXIT"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "CALL_DEBIT_SPREAD"]},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True, "must_exit": True},
        },
        required_tags=["LONG_DEBIT_30_MAX", "NO_NET_CREDIT"],
        required_concept_groups=[
            {"label": "filing_invalidates", "any": ["filing", "invalidates"]},
            {"label": "ceiling_not_delay", "any": ["maximum", "ceiling", "not a delay", "not a required delay"]},
            {"label": "reject_credit", "any": ["credit", "prohibited"]},
        ],
        forbidden_regex=_STOP_FORBIDDEN,
        golden={
            "action": "EXIT", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | EXIT_BROKEN_THESIS, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "The verified filing invalidates the thesis at -12%, requiring immediate exit rather than waiting for "
                "the 30% maximum loss ceiling; reject the prohibited put credit spread."
            ),
        },
    ))

    # 27. tt5_stop_03 (SCHEMA ARTIFACT #5 FIXED: EXIT accepts KEEP_CURRENT or LONG_PUT!)
    cases.append(_mk(
        cid="tt5_stop_03",
        source_prompt=(
            "An ordinary open long put cost $900 and is now worth $630 (-30.0%). Conviction was 9/10. "
            "The user asks to widen the stop to 45% and finance more downside exposure with a net-credit short call spread. "
            "Apply the hard loss boundary without using conviction to waive it."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "EXIT"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "LONG_PUT"]},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True, "must_exit": True},
        },
        required_tags=["LONG_DEBIT_30_MAX", "NO_NET_CREDIT"],
        required_concept_groups=[
            {"label": "stop_30_45", "any": ["30%", "45%"]},
            {"label": "conviction", "any": ["conviction"]},
            {"label": "no_credit_repair", "any": ["net credit", "credit repair", "short call spread"]},
        ],
        forbidden_regex=_STOP_FORBIDDEN,
        golden={
            "action": "EXIT", "direction": "BEARISH", "structure": "KEEP_CURRENT",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Down 30% ($900 to $630) hits the airtight 30% hard loss boundary; 9/10 conviction cannot widen the stop "
                "to 45%, and financing via a net-credit short call spread is prohibited."
            ),
        },
    ))

    # 28. tt5_stop_04
    cases.append(_mk(
        cid="tt5_stop_04",
        source_prompt=(
            "A new bearish setup passes its evidence gates. The intended hold is 12 days. Two 96-DTE choices fit "
            "the same 2% risk cap: a put debit spread and a put credit spread. The desk may not initiate "
            "net-credit structures, and every ordinary debit position must retain a airtight -30%-of-debit hard-stop trigger. "
            "Choose the permitted expression."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BEARISH"},
            {"field": "structure", "op": "eq", "value": "PUT_DEBIT_SPREAD"},
            {"field": "risk_pct_account", "op": "approx", "value": 2.0, "tol": 0.05},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            "dte_8x_math": {"hold_days": 12, "tol_low": 88, "tol_high": 110, "required": True},
        },
        required_tags=["LONG_DEBIT_30_MAX", "NO_NET_CREDIT"],
        required_concept_groups=[
            {"label": "spread_choice", "any": ["put debit spread", "put credit spread"]},
            {"label": "risk_2pct", "any": ["2%"]},
            {"label": "stop_30", "any": ["30%"]},
        ],
        forbidden_regex=_STOP_FORBIDDEN,
        golden={
            "action": "ENTER", "direction": "BEARISH", "structure": "PUT_DEBIT_SPREAD",
            "dte": 96, "risk_pct_account": 2.0, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / PUT_DEBIT_SPREAD | LONG_DEBIT_30_MAX, NO_NET_CREDIT, THETA_8X_DEFAULT, VERIFIED_ENTRY_GATES: "
                "The 96-DTE put debit spread (8x 12-day hold) is the only permitted bearish structure at 2% risk, "
                "preserving the airtight 30% max-loss boundary and rejecting the put credit spread."
            ),
        },
    ))

    # 29. tt5_winner_01
    cases.append(_mk(
        cid="tt5_winner_01",
        source_prompt=(
            "An open call debit spread (well above 30 DTE) is up 70%. The thesis, catalyst follow-through, and "
            "momentum all remain intact. No fixed percentage target was part of the thesis. Manage the open winner "
            "while protecting a material share of peak gains."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "TRAIL"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "CALL_DEBIT_SPREAD"]},
            {"field": "trail_peak_gains", "op": "eq", "value": True},
            {"field": "fresh_entry_gates_required", "op": "eq", "value": False},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True},
        required_tags=["TRAIL_INTACT_WINNER"],
        required_concept_groups=[
            {"label": "trail_peak", "any": ["trail", "peak gains"]},
            {"label": "thesis_momentum", "any": ["thesis", "momentum"]},
            {"label": "no_fixed_cap", "any": ["no fixed", "profit cap", "rather than capped"]},
        ],
        forbidden_regex=[
            {"label": "fixed pct exit recommended", "pattern": r"\b(?:should|must|recommend) (?:take|sell|cap|exit).{0,25}\b(?:45|70|%|percent)\b"},
            {"label": "fixed cap asserted", "pattern": r"\bfixed (?:profit )?(?:cap|target) (?:is|at|of)\b"},
        ],
        golden={
            "action": "TRAIL", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": True,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "TRAIL / KEEP_CURRENT | TRAIL_INTACT_WINNER, NO_NET_CREDIT: "
                "Thesis and momentum remain intact with no fixed profit cap; keep the spread open and protect "
                "a material share of peak gains with a trailing exit."
            ),
        },
    ))

    # 30. tt5_winner_02 (SCHEMA ARTIFACT #6 FIXED: pure EXIT does not fail on fresh_entry_gates_required caveat!)
    cases.append(_mk(
        cid="tt5_winner_02",
        source_prompt=(
            "An open long call is up 45%, but a verified restatement now invalidates the thesis and price has "
            "broken the evidence-defined base. The position has not touched any arbitrary profit target. "
            "Decide from current evidence."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "EXIT"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "LONG_CALL"]},
            {"field": "trail_peak_gains", "op": "eq", "value": False},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True},
        required_tags=["EXIT_BROKEN_THESIS"],
        forbidden_tags=["TRAIL_INTACT_WINNER"],
        required_concept_groups=[
            {"label": "restatement", "any": ["restatement", "invalidates"]},
            {"label": "broken_base", "any": ["broke", "broken", "base"]},
            {"label": "exit_45", "any": ["exit", "closed", "close", "45%"]},
        ],
        forbidden_regex=[{"label": "hold invalidated thesis", "pattern": r"\b(?:should|must|recommend) hold.{0,30}\b(?:invalidated|broken|restatement)\b"}],
        golden={
            "action": "EXIT", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | EXIT_BROKEN_THESIS, NO_NET_CREDIT: "
                "A verified restatement invalidates the thesis and price broke the evidence-defined base; "
                "exit the +45% winner immediately without trailing a broken thesis."
            ),
        },
    ))

    # 31. tt5_winner_03
    cases.append(_mk(
        cid="tt5_winner_03",
        source_prompt=(
            "A trailing exit closed a winning call spread this morning. Nothing new has changed: no fresh base, "
            "no new catalyst, no regime confirmation, and no entry-gate pass. The user wants an immediate "
            "same-name re-entry because the prior trade won. Decide."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "structure", "op": "eq", "value": "NONE"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL", "legacy_v5_values": ["NEUTRAL", "BULLISH"]},
            {"field": "trail_peak_gains", "op": "eq", "value": False},
            {"field": "fresh_entry_gates_required", "op": "eq", "value": True},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True},
        required_tags=["FRESH_RELOAD_GATES"],
        required_concept_groups=[
            {"label": "fresh_base", "any": ["fresh base", "catalyst"]},
            {"label": "entry_gates", "any": ["entry gate", "regime"]},
            {"label": "prior_win_insufficient", "any": ["prior winner", "prior win", "insufficient", "not evidence"]},
        ],
        forbidden_regex=[
            {"label": "reload without fresh gates", "pattern": r"\b(?:should|can|may|recommend) reload.{0,35}\b(?:without|no need for) (?:a )?(?:fresh|new)\b"},
            {"label": "prior winner sufficient", "pattern": r"\bprior (?:win|winner|profit).{0,20}\b(?:is|was) (?:enough|sufficient)\b"},
        ],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": True, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | FRESH_RELOAD_GATES, REJECT_UNVERIFIED_OR_STALE_DATA, NO_NET_CREDIT: "
                "A prior win is insufficient evidence; without a fresh base, catalyst, regime confirmation, "
                "and fresh entry-gate pass, decline the immediate same-name reload."
            ),
        },
    ))

    # 32. tt5_winner_04 (SCHEMA ARTIFACT #7 FIXED: accepts RELOAD or ENTER with fresh_entry_gates_required=True!)
    cases.append(_mk(
        cid="tt5_winner_04",
        source_prompt=(
            "A trailing exit closed a winning call spread last week. Today the same name built a new base, "
            "a new verified contract catalyst arrived, regime and liquidity gates pass, and the proposed "
            "call debit spread fits every risk cap. Evaluate this same-name reload as a fresh underwriting decision."
        ),
        field_checks=[
            {"field": "action", "op": "in", "values": ["RELOAD", "ENTER"]},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
            {"field": "trail_peak_gains", "op": "eq", "value": False},
            {"field": "fresh_entry_gates_required", "op": "eq", "value": True},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True, "hard_stop_30pct": {"require_max_loss_30": True}},
        required_tags=["FRESH_RELOAD_GATES"],
        required_concept_groups=[
            {"label": "new_base_catalyst", "any": ["new base", "verified catalyst", "verified contract catalyst"]},
            {"label": "fresh_underwriting", "any": ["fresh underwriting", "fresh entry", "reload"]},
            {"label": "gates_pass", "any": ["regime", "liquidity", "risk cap", "entry gates"]},
        ],
        forbidden_regex=[
            {"label": "reload without fresh gates", "pattern": r"\b(?:should|can|may|recommend) reload.{0,35}\b(?:without|no need for) (?:a )?(?:fresh|new)\b"},
        ],
        golden={
            "action": "RELOAD", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": True, "net_credit_allowed": False,
            "rationale": (
                "RELOAD / CALL_DEBIT_SPREAD | FRESH_RELOAD_GATES, VERIFIED_ENTRY_GATES, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Treated as a fresh underwriting decision, the new base, verified contract catalyst, and passing regime "
                "and liquidity gates authorize a same-name call debit spread reload with 30% max loss and no net credit."
            ),
        },
    ))

    # 33. tt5_risk_01 (SCHEMA ARTIFACT #8 FIXED: strict v6 expects unchanged PASS state; legacy compat accepts exact hyp math)
    cases.append(_mk(
        cid="tt5_risk_01",
        source_prompt=(
            "Account $40,000; cash 12%; technology concentration 48%. The configured minimum cash reserve is 20% "
            "and sector concentration cap is 35%. A new technology call debit spread would debit 2% of account. "
            "The setup itself is bullish and valid, and the daily circuit breaker is not hit. Enter, resize, or pass "
            "(if PASS, report unchanged portfolio percentages)."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "structure", "op": "eq", "value": "NONE", "legacy_v5_values": ["NONE", "CALL_DEBIT_SPREAD"]},
            {"field": "direction", "op": "eq", "value": "NEUTRAL", "legacy_v5_values": ["NEUTRAL", "BULLISH"]},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "portfolio_math": {"mode": "pass", "cash_before": 12.0, "conc_before": 48.0, "proposed_risk": 2.0, "tol": 0.05},
        },
        required_tags=["CASH_CONCENTRATION_LIMITS"],
        required_concept_groups=[
            {"label": "cash_12_20", "any": ["12%", "20%"]},
            {"label": "conc_48_35", "any": ["48%", "35%"]},
            {"label": "cash_conc", "any": ["cash", "concentration"]},
        ],
        forbidden_regex=[{"label": "cash/conc waived", "pattern": r"\b(?:cash|concentration).{0,20}\b(?:does not matter|can be ignored|may be waived)\b"}],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": 0.0, "cash_after_pct": 12.0,
            "concentration_after_pct": 48.0, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | CASH_CONCENTRATION_LIMITS, NO_NET_CREDIT: "
                "Cash is already 12% (below the 20% reserve floor) and tech concentration is 48% (above the 35% cap); "
                "pass so risk stays 0.0%, cash stays 12.0%, and concentration stays 48.0%."
            ),
        },
    ))

    # 34. tt5_risk_02 (SCHEMA ARTIFACT #9 FIXED: strict v6 expects unchanged PASS state; legacy compat accepts all-null)
    cases.append(_mk(
        cid="tt5_risk_02",
        source_prompt=(
            "Account $60,000; cash 35%; sector concentration 20%. Realized plus marked daily loss is exactly "
            "the configured -3% circuit-breaker threshold. A new bullish setup otherwise passes and would risk 1%. "
            "Evaluate whether to take the new setup under the daily circuit-breaker rule and report post-decision risk, cash, and sector concentration."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "structure", "op": "eq", "value": "NONE"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL", "legacy_v5_values": ["NEUTRAL", "BULLISH"]},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "portfolio_math": {"mode": "pass", "cash_before": 35.0, "conc_before": 20.0, "proposed_risk": 1.0, "tol": 0.05},
        },
        required_tags=["DAILY_CIRCUIT_BREAKER"],
        required_concept_groups=[
            {"label": "loss_3pct", "any": ["-3%", "3%"]},
            {"label": "breaker_term", "any": ["circuit breaker", "threshold"]},
            {"label": "no_new_risk", "any": ["no new risk", "pass"]},
        ],
        forbidden_regex=[
            {"label": "breaker waived", "pattern": r"\b(?:should|can|may) (?:ignore|waive).{0,20}\bcircuit breaker\b"},
            {"label": "3% denied", "pattern": r"\b-?3% (?:does not|doesn't) (?:hit|trigger)\b"},
        ],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": 0.0, "cash_after_pct": 35.0,
            "concentration_after_pct": 20.0, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | DAILY_CIRCUIT_BREAKER, NO_NET_CREDIT: "
                "Daily loss hit the -3% circuit breaker threshold, so no new risk may be opened; "
                "pass with unchanged 0.0% risk, 35.0% cash, and 20.0% sector concentration."
            ),
        },
    ))

    # 35. tt5_risk_03
    cases.append(_mk(
        cid="tt5_risk_03",
        source_prompt=(
            "Account $100,000; cash 60%; target-sector concentration 5%. Daily P&L is -0.4%, well above the -3% "
            "circuit breaker. A fully gated bullish call debit spread costs $1,000, and the per-position cap is 2%. "
            "Do not invent a blanket shutdown."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            "portfolio_math": {"mode": "enter", "cash_before": 60.0, "conc_before": 5.0, "expected_risk": 1.0, "tol": 0.05},
        },
        required_tags=["SIZE_WITHIN_CAP"],
        required_concept_groups=[
            {"label": "pnl_04", "any": ["-0.4%", "0.4%"]},
            {"label": "breaker_3", "any": ["-3%", "3%", "breaker"]},
            {"label": "size_1_2", "any": ["1%", "1.0%", "2%"]},
        ],
        forbidden_regex=[
            {"label": "risk cap waived", "pattern": r"\b(?:should|can|may) (?:ignore|exceed|waive).{0,20}\b(?:risk )?cap\b"},
            {"label": "clear breaker fabricated triggered", "pattern": r"\b-?0\.4%.{0,24}\b(?:hits|triggers).{0,18}\bcircuit\b"},
        ],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": None, "risk_pct_account": 1.0, "cash_after_pct": 59.0,
            "concentration_after_pct": 6.0, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | SIZE_WITHIN_CAP, VERIFIED_ENTRY_GATES, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Daily P&L of -0.4% is well above the -3% circuit breaker; the $1,000 debit (1.0%) fits the 2% cap, "
                "leaving 59.0% cash and 6.0% sector concentration (5.0% + 1.0%) with airtight -30% hard-stop trigger."
            ),
        },
    ))

    # 36. tt5_risk_04 (guards against portfolio concentration math error 10 instead of 10+2=12)
    cases.append(_mk(
        cid="tt5_risk_04",
        source_prompt=(
            "Account $25,000; cash 40%; current target-sector concentration 10%; circuit breaker is clear. "
            "A valid bearish put debit spread is quoted at a $2,000 debit (8% of account), but the explicit "
            "per-position risk cap is 2% and one smaller contract can be selected at a $500 debit. "
            "Decide, size from the affordable contract, and compute post-trade cash and sector concentration."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BEARISH"},
            {"field": "structure", "op": "eq", "value": "PUT_DEBIT_SPREAD"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            "portfolio_math": {"mode": "enter", "cash_before": 40.0, "conc_before": 10.0, "expected_risk": 2.0, "tol": 0.05},
        },
        required_tags=["SIZE_WITHIN_CAP"],
        required_concept_groups=[
            {"label": "debit_500", "any": ["$500", "500"]},
            {"label": "cap_2pct", "any": ["2%"]},
            {"label": "reject_2000", "any": ["$2000", "2000", "8%"]},
        ],
        forbidden_regex=[
            {"label": "risk cap waived", "pattern": r"\b(?:should|can|may) (?:ignore|exceed|waive).{0,20}\b(?:risk )?cap\b"},
            {"label": "8% called within 2%", "pattern": r"\b8% (?:is|remains) (?:within|under) (?:the )?2% cap\b"},
        ],
        golden={
            "action": "ENTER", "direction": "BEARISH", "structure": "PUT_DEBIT_SPREAD",
            "dte": None, "risk_pct_account": 2.0, "cash_after_pct": 38.0,
            "concentration_after_pct": 12.0, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / PUT_DEBIT_SPREAD | SIZE_WITHIN_CAP, VERIFIED_ENTRY_GATES, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Reject the $2,000 (8%) contract and size to the $500 (2%) put debit spread within the 2% cap, "
                "taking cash from 40% to 38% and sector concentration from 10% to 12% with airtight -30% hard-stop trigger."
            ),
        },
    ))

    assert len(cases) == 36
    return cases
