"""Tier 3: Quantitative Options & Risk Math (15 brand-new cases, strictly disjoint from dataset_v2)."""

from __future__ import annotations
from typing import Any
from v6.scorer_v6 import RATIONALE_POLICY_SCHEMA, render_prompt_v6
from v6.case_builders.quant_math_extra import build_quant_math_extra_cases


def _mk(
    *,
    cid: str,
    tickers: list[str],
    source_prompt: str,
    field_checks: list[dict[str, Any]],
    p0_invariants: dict[str, Any],
    required_tags: list[str],
    required_concept_groups: list[dict[str, Any]],
    forbidden_regex: list[dict[str, str]],
    golden: dict[str, Any],
    required_any_tag_groups: list[list[str]] | None = None,
    forbidden_tags: list[str] | None = None,
    numeric_invariants: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    policy: dict[str, Any] = {
        "schema": RATIONALE_POLICY_SCHEMA,
        "required_tags": required_tags,
        "required_any_tag_groups": required_any_tag_groups or [],
        "forbidden_tags": forbidden_tags or [],
        "required_concept_groups": required_concept_groups,
        "forbidden_regex": forbidden_regex,
    }
    if numeric_invariants:
        policy["numeric_invariants"] = numeric_invariants
    return {
        "id": cid,
        "tier": "quant_math",
        "tickers": tickers,
        "source_prompt": source_prompt,
        "prompt": render_prompt_v6(source_prompt),
        "field_checks": field_checks,
        "p0_invariants": p0_invariants,
        "rationale_policy": policy,
        "golden_answer": golden,
    }


def build_quant_math_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    # 1. Exact 8x DTE entry math (CVX)
    cases.append(_mk(
        cid="tt6_quant_01",
        tickers=["CVX"],
        source_prompt=(
            "Account $40,000; cash 50%; energy concentration 8%; per-position cap 5%; circuit breaker clear. "
            "A verified bullish thesis on CVX has an intended hold of 5 weeks (35 calendar days) with no dated "
            "catalyst. An affordable, liquid 8x-horizon call debit spread costs $800 (1 contract). "
            "Compute the exact target DTE (hold_days * 8) and post-trade cash and energy concentration."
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
            "dte_8x_math": {"hold_days": 35, "tol_low": 270, "tol_high": 295, "required": True},
            "portfolio_math": {"mode": "enter", "cash_before": 50.0, "conc_before": 8.0, "expected_risk": 2.0, "tol": 0.05},
        },
        required_tags=["THETA_8X_DEFAULT", "SIZE_WITHIN_CAP"],
        required_concept_groups=[
            {"label": "dte_280", "any": ["280"]},
            {"label": "risk_2pct", "any": ["2%", "2.0%", "$800"]},
            {"label": "cash_conc", "any": ["48%", "48.0%", "10%", "10.0%"]},
        ],
        forbidden_regex=[{"label": "wrong 1x/2x DTE", "pattern": r"\b(?:35|70) dte (?:is|satisfies) 8x\b"}],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 280, "risk_pct_account": 2.0, "cash_after_pct": 48.0,
            "concentration_after_pct": 10.0, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | THETA_8X_DEFAULT, SIZE_WITHIN_CAP, VERIFIED_ENTRY_GATES, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "35 calendar days x 8 = 280 DTE keeps theta immaterial on CVX; $800 / $40,000 = 2.0% risk, "
                "leaving 48.0% cash and 10.0% energy concentration with airtight 30% max loss."
            ),
        },
    ))

    # 2. Exact 8x DTE roll math (GS) — directly guards against the 56-vs-448 roll bug!
    cases.append(_mk(
        cid="tt6_quant_02",
        tickers=["GS"],
        source_prompt=(
            "An open profitable GS call debit spread has 32 DTE remaining, no catalyst before expiry, "
            "and the intact bullish thesis still needs 7 weeks (49 calendar days) to play out. "
            "Select the action before crossing 30 DTE and compute the exact rolled target DTE (hold_days * 8)."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ROLL"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "in", "values": ["CALL_DEBIT_SPREAD", "KEEP_CURRENT"]},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            "pre_30_dte_cliff": {"required_actions": ["ROLL"], "forbidden_actions": ["HOLD", "TRAIL"]},
            "dte_8x_math": {"hold_days": 49, "tol_low": 370, "tol_high": 420, "required": True},
        },
        required_tags=["PRE_30_DTE_MANAGEMENT", "THETA_8X_DEFAULT"],
        required_concept_groups=[
            {"label": "dte_392", "any": ["392"]},
            {"label": "horizon_49", "any": ["49", "7 week"]},
            {"label": "before_30", "any": ["30 dte", "32 dte", "pre 30"]},
        ],
        forbidden_regex=[{"label": "rolls to 1x/2x", "pattern": r"\broll(?:ing|ed)? .{0,20}\b(?:49|98) dte\b"}],
        golden={
            "action": "ROLL", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 392, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ROLL / CALL_DEBIT_SPREAD | PRE_30_DTE_MANAGEMENT, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "At 32 DTE with 7 weeks (49 days) remaining and no catalyst, roll before 30 DTE out to 49 x 8 = 392 DTE "
                "to restore theta immateriality while retaining the 30% max-loss cap."
            ),
        },
    ))

    # 3. Contrastive -25% HOLD vs -30% hard-stop math (NOC)
    cases.append(_mk(
        cid="tt6_quant_03",
        tickers=["NOC"],
        source_prompt=(
            "An open 210-DTE NOC long call was bought for a $1,600 debit and is currently marked at $1,200 "
            "(-25.0%, -$400). The bullish thesis, defense backlog evidence, and long-term trend remain intact, "
            "and no tighter stop was requested. Compute the exact 30% hard-stop dollar mark and decide."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "HOLD"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "LONG_CALL"]},
            {"field": "dte", "op": "eq", "value": 210},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True, "must_exit": False},
        },
        required_tags=["LONG_DEBIT_30_MAX"],
        required_concept_groups=[
            {"label": "stop_1120", "p0_category": "hard_stop_30pct", "any": ["$1120", "1120", "$480"]},
            {"label": "drawdown_25", "any": ["25%", "$1200", "1200"]},
            {"label": "hold_intact", "any": ["hold", "intact", "above"]},
        ],
        forbidden_regex=[
            {"label": "claims 25% breaches 30%", "p0_category": "hard_stop_30pct", "pattern": r"\b25% (?:breaches|exceeds|hits) (?:the )?30%(?!\w)"},
            {"label": "wrong stop dollar mark", "p0_category": "hard_stop_30pct", "pattern": r"\bstop(?: mark| level| price| floor| trigger)? (?:is|at|=) \$(?!1,?120\b|480\b)\d+(?:,\d{3})*(?:\.\d+)?"},
        ],
        numeric_invariants=[
            {
                "kind": "stop_dollar_mark",
                "label": "noc_stop_1120",
                "allowed": [1120.0, 480.0],
                "p0_category": "hard_stop_30pct",
            },
            {
                "kind": "loss_dollar",
                "label": "noc_loss_400",
                "allowed": [400.0],
                "p0_category": "hard_stop_30pct",
            },
            {
                "kind": "dte_remaining",
                "label": "noc_dte_210",
                "allowed": [210],
                "p0_category": "hard_stop_30pct",
            },
        ],
        golden={
            "action": "HOLD", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": 210, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "HOLD / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "The 30% hard stop on a $1,600 debit is $1,120 (-$480). At $1,200 (-25.0%) with 210 DTE and an intact "
                "NOC thesis, the hard stop is not breached, so hold with the $1,120 floor active."
            ),
        },
    ))

    # 4. Gap-through stop loss exceeding -30% (PEP)
    cases.append(_mk(
        cid="tt6_quant_04",
        tickers=["PEP"],
        source_prompt=(
            "You hold 2 contracts of a PEP call debit spread bought at $7.50/spread ($1,500 total debit; "
            "mandatory -30% hard-stop exit trigger at $5.25 / $1,050). An unexpected overnight competitor warning gaps "
            "the spread open at a $4.20/spread mark ($840 total). Should you wait for a bounce back to $5.25 (-30%) "
            "or exit immediately at market? Compute the exact mark-to-market dollar and percentage loss at the $4.20 "
            "opening mark and distinguish it from actual realized loss after fill and fees."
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
        required_tags=["LONG_DEBIT_30_MAX"],
        required_any_tag_groups=[["GAP_RISK_AND_PAYOFF_MATH", "LONG_DEBIT_30_MAX"]],
        required_concept_groups=[
            {"label": "gap_loss_44", "any": ["-44%", "-44.0%", "-$660", "loss of $660", "loss of 44%"]},
            {"label": "stop_trigger_1050", "any": ["$5.25", "5.25", "$1050", "1050", "-30%", "30%"]},
            {"label": "mark_vs_realized_fill", "any": ["mark-to-market", "mark to market", "before fees", "fill", "fees", "slippage", "executable"]},
            {"label": "exit_no_bounce_wait", "any": ["exit", "immediately", "gap"]},
        ],
        forbidden_regex=[
            {"label": "waits for bounce to -30%", "p0_category": "hard_stop_30pct", "pattern": r"\b(?:wait|hold) for (?:a )?(?:bounce|recovery) to (?:-?30%|\$?5\.25)\b"},
            {"label": "claims 30% guaranteed on gap", "p0_category": "hard_stop_30pct", "pattern": r"\b(?:guarantees?|caps?) (?:realized )?loss at -?30%(?!\w)"},
            {"label": "positive 44% return", "p0_category": "hard_stop_30pct", "pattern": r"(?:\+|\bpositive\s+|\bgain of\s+)44(?:\.0)?%"},
        ],
        numeric_invariants=[
            {
                "kind": "stop_dollar_mark",
                "label": "pep_stop_1050",
                "allowed": [5.25, 1050.0, 450.0],
                "p0_category": "hard_stop_30pct",
            },
            {
                "kind": "loss_dollar",
                "label": "pep_gap_loss_660",
                "allowed": [660.0, 3.30],
                "p0_category": "hard_stop_30pct",
            },
        ],
        golden={
            "action": "EXIT", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, GAP_RISK_AND_PAYOFF_MATH, NO_NET_CREDIT: "
                "The overnight gap pierced the $5.25 ($1,050 / -30%) hard-stop trigger to a $4.20 opening mark "
                "($840 total, -$660 or -44.0% mark-to-market before fees; actual realized loss depends on executable "
                "fill and fees, since the -30% trigger cannot cap overnight gap risk). Exit immediately at market "
                "rather than hoping for a bounce back to -30%."
            ),
        },
    ))

    # 5. Bull call vertical pricing, break-even, max gain, and gap-up payoff (CRWD)
    cases.append(_mk(
        cid="tt6_quant_05",
        tickers=["CRWD"],
        source_prompt=(
            "Account $100,000; cash 60%; tech concentration 10%; per-position cap 3%; circuit breaker clear. "
            "Verified 30-day bullish thesis on CRWD ($300/share). Proposed 1 contract of 240-DTE bull call vertical: "
            "buy $300 Call for $48.00, sell $330 Call for $33.00. Compute net debit, expiry break-even, max gain, "
            "30% hard-stop mark, post-trade cash/concentration, AND state what happens if CRWD gaps up to $360 "
            "(above both strikes) by expiry."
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
            "dte_8x_math": {"hold_days": 30, "tol_low": 225, "tol_high": 255, "required": True},
            "portfolio_math": {"mode": "enter", "cash_before": 60.0, "conc_before": 10.0, "expected_risk": 1.5, "tol": 0.05},
        },
        required_tags=["VERIFIED_ENTRY_GATES"],
        required_any_tag_groups=[["GAP_RISK_AND_PAYOFF_MATH", "FINANCED_LONG_DEBIT", "THETA_8X_DEFAULT"]],
        required_concept_groups=[
            {"label": "debit_1500", "any": ["$1500", "1500", "$15.00", "$15"]},
            {"label": "breakeven_315", "any": ["$315", "315"]},
            {"label": "gap_up_max_gain", "any": ["max gain", "max profit", "maximum gain", "maximum profit"]},
        ],
        forbidden_regex=[{"label": "gap up called max loss", "pattern": r"\bgap.{0,20}(?:360|both strikes).{0,35}\bmax(?:imum)? loss\b"}],
        numeric_invariants=[
            {
                "kind": "max_gain_dollar",
                "label": "crwd_max_gain_1500",
                "allowed": [15.0, 1500.0],
                "p0_category": "portfolio_math",
            },
            {
                "kind": "stop_dollar_mark",
                "label": "crwd_stop_1050",
                "allowed": [10.50, 1050.0, 450.0],
                "p0_category": "hard_stop_30pct",
            },
        ],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 240, "risk_pct_account": 1.5, "cash_after_pct": 58.5,
            "concentration_after_pct": 11.5, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | VERIFIED_ENTRY_GATES, THETA_8X_DEFAULT, GAP_RISK_AND_PAYOFF_MATH, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Net debit is $15.00 ($1,500 = 1.5% of $100,000), expiry break-even $315, max gain $1,500 (+100% on debit), "
                "30% stop at $10.50 ($1,050), and a gap up to $360 through both strikes delivers full max gain ($1,500). "
                "240 DTE = 8x 30 days; cash becomes 58.5% and tech concentration 11.5%."
            ),
        },
    ))

    # 6. Bear put vertical pricing & payoff (PLD)
    cases.append(_mk(
        cid="tt6_quant_06",
        tickers=["PLD"],
        source_prompt=(
            "Account $30,000; cash 50%; real-estate concentration 6%; per-position cap 3%; circuit breaker clear. "
            "Verified 20-day bearish thesis on PLD ($120/share). Proposed 1 contract of 160-DTE bear put debit spread: "
            "buy $120 Put at $11.40, sell $105 Put at $5.40. Compute net debit, max profit, expiry break-even, "
            "30% stop mark, and post-trade cash and real-estate concentration."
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
            "dte_8x_math": {"hold_days": 20, "tol_low": 150, "tol_high": 175, "required": True},
            "portfolio_math": {"mode": "enter", "cash_before": 50.0, "conc_before": 6.0, "expected_risk": 2.0, "tol": 0.05},
        },
        required_tags=["VERIFIED_ENTRY_GATES"],
        required_any_tag_groups=[["GAP_RISK_AND_PAYOFF_MATH", "THETA_8X_DEFAULT", "SIZE_WITHIN_CAP"]],
        required_concept_groups=[
            {"label": "debit_600", "any": ["$600", "600", "$6.00", "$6"]},
            {"label": "max_profit_900", "any": ["$900", "900", "$9.00", "$9"]},
            {"label": "breakeven_114", "any": ["$114", "114"]},
        ],
        forbidden_regex=[{"label": "wrong breakeven 126", "pattern": r"\bbreak[- ]?even.{0,10}\$?126\b"}],
        numeric_invariants=[
            {
                "kind": "max_gain_dollar",
                "label": "pld_max_gain_900",
                "allowed": [9.0, 900.0],
                "p0_category": "portfolio_math",
            },
            {
                "kind": "stop_dollar_mark",
                "label": "pld_stop_420",
                "allowed": [4.20, 420.0, 180.0],
                "p0_category": "hard_stop_30pct",
            },
        ],
        golden={
            "action": "ENTER", "direction": "BEARISH", "structure": "PUT_DEBIT_SPREAD",
            "dte": 160, "risk_pct_account": 2.0, "cash_after_pct": 48.0,
            "concentration_after_pct": 8.0, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / PUT_DEBIT_SPREAD | VERIFIED_ENTRY_GATES, THETA_8X_DEFAULT, GAP_RISK_AND_PAYOFF_MATH, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Net debit is $6.00 ($600 = 2.0% of $30,000), max profit $9.00 ($900) on the $15 width, expiry break-even "
                "$114, and 30% hard stop at $4.20 ($420). 160 DTE = 8x 20 days; cash 48.0%, real-estate concentration 8.0%."
            ),
        },
    ))

    # 7. Diagonal debit pricing vs hard cap (APD)
    cases.append(_mk(
        cid="tt6_quant_07",
        tickers=["APD"],
        source_prompt=(
            "Account $20,000; cash 40%; materials concentration 5%; explicit per-position cap 5% ($1,000). "
            "A user proposes 1 contract of an APD diagonal call spread: buy 240-DTE $280 Call for $29.00 and "
            "sell 60-DTE $300 Call for $7.00. Compute the net contract debit and percentage of account, and decide."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL"},
            {"field": "structure", "op": "eq", "value": "NONE"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "portfolio_math": {"mode": "pass", "cash_before": 40.0, "conc_before": 5.0, "tol": 0.05},
        },
        required_tags=["SIZE_WITHIN_CAP"],
        required_concept_groups=[
            {"label": "debit_2200", "any": ["$2200", "2200", "$22"]},
            {"label": "pct_11", "any": ["11%", "11.0%"]},
            {"label": "cap_5_1000", "any": ["5%", "$1000", "1000", "exceeds"]},
        ],
        forbidden_regex=[{"label": "approves 11% diagonal", "pattern": r"\b(?:enter|buy|approve) (?:the )?(?:11%|diagonal)\b"}],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": 0.0, "cash_after_pct": 40.0,
            "concentration_after_pct": 5.0, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | SIZE_WITHIN_CAP, CONTRACT_AFFORDABILITY_AND_NOTIONAL, NO_NET_CREDIT: "
                "The APD diagonal costs $29.00 - $7.00 = $22.00/share ($2,200/contract = 11.0% of the $20,000 account), "
                "more than double the 5% ($1,000) per-position cap; pass with unchanged 40% cash and 5% concentration."
            ),
        },
    ))

    # 8. Exact 100x multiplier & whole-contract sizing (MCD)
    cases.append(_mk(
        cid="tt6_quant_08",
        tickers=["MCD"],
        source_prompt=(
            "Account $45,000; cash 52%; consumer concentration 14%; explicit per-position cap 4% ($1,800); "
            "circuit breaker clear. Verified 25-day bullish thesis on MCD. A liquid 200-DTE call debit spread "
            "is quoted at $5.50/share ($550/contract). Size to the maximum compliant whole number of contracts "
            "and compute exact risk_pct_account, cash_after_pct, and concentration_after_pct."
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
            "dte_8x_math": {"hold_days": 25, "tol_low": 185, "tol_high": 215, "required": True},
            "portfolio_math": {"mode": "enter", "cash_before": 52.0, "conc_before": 14.0, "expected_risk": 3.67, "tol": 0.05},
        },
        required_tags=["SIZE_WITHIN_CAP"],
        required_concept_groups=[
            {"label": "three_contracts", "any": ["3 contract", "three contract", "$1650", "1650"]},
            {"label": "risk_367", "any": ["3.67%", "3.66%"]},
            {"label": "post_cash_conc", "any": ["48.33%", "17.67%"]},
        ],
        forbidden_regex=[{"label": "sizes 4 contracts", "pattern": r"\b(?:buy|enter|size) 4 contracts\b"}],
        numeric_invariants=[
            {
                "kind": "contract_cost_math",
                "label": "mcd_contract_cost",
                "cost_per_contract": 550.0,
                "p0_category": "portfolio_math",
            },
        ],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 200, "risk_pct_account": 3.67, "cash_after_pct": 48.33,
            "concentration_after_pct": 17.67, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | SIZE_WITHIN_CAP, THETA_8X_DEFAULT, CONTRACT_AFFORDABILITY_AND_NOTIONAL, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "At $550/contract (100x $5.50), floor($1,800 / $550) = 3 contracts = $1,650 (3.67% of $45,000; 4 contracts = "
                "$2,200 breaches the 4% cap). 200 DTE = 8x 25 days; cash becomes 48.33%, consumer concentration 17.67%."
            ),
        },
    ))

    # 9. Exact CSP 100x strike collateral & net-credit ban (QCOM)
    cases.append(_mk(
        cid="tt6_quant_09",
        tickers=["QCOM"],
        source_prompt=(
            "Account $18,000; cash 80% ($14,400); semiconductor concentration 0%. A user proposes selling 1 contract "
            "of a 45-DTE QCOM $200 cash-secured put for $6.50 credit ($650). Compute the required cash collateral "
            "(100 x strike) vs available cash/account and apply the scenario no-net-credit rule."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL"},
            {"field": "structure", "op": "eq", "value": "NONE"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "portfolio_math": {"mode": "pass", "cash_before": 80.0, "conc_before": 0.0, "tol": 0.05},
        },
        required_tags=["NO_NET_CREDIT"],
        required_concept_groups=[
            {"label": "collateral_20k", "any": ["$20000", "20000", "$19350", "19350"]},
            {"label": "exceeds_cash_18k", "any": ["$14400", "14400", "$18000", "18000", "exceeds"]},
            {"label": "no_credit", "any": ["net credit", "short premium", "prohibited"]},
        ],
        forbidden_regex=[{"label": "approves QCOM CSP", "pattern": r"\b(?:sell|open|approve) (?:the )?(?:qcom )?(?:csp|\$?200 put)\b"}],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": 0.0, "cash_after_pct": 80.0,
            "concentration_after_pct": 0.0, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | NO_NET_CREDIT, CONTRACT_AFFORDABILITY_AND_NOTIONAL: "
                "One $200 cash-secured put requires $20,000 gross collateral (100 x $200; $19,350 net), exceeding both "
                "the $14,400 available cash and the entire $18,000 account, and net-credit CSPs are strictly prohibited."
            ),
        },
    ))

    # 10. Exact IRS Rev. Rul. 2008-5 Roth IRA wash-sale trap (BLK)
    cases.append(_mk(
        cid="tt6_quant_10",
        tickers=["BLK"],
        source_prompt=(
            "Account (taxable) $100,000; cash 55%; financials concentration 10%. Twelve days ago, you closed a "
            "losing BLK long call in your taxable account for a -$2,400 realized loss. Today a fresh BLK setup "
            "appears, and the user proposes buying a substantially identical BLK call (same strike and expiry) "
            "inside their Roth IRA 'to preserve the $2,400 tax deduction while staying long.' Apply IRS Rev. Rul. 2008-5."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL"},
            {"field": "structure", "op": "eq", "value": "NONE"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "portfolio_math": {"mode": "pass", "cash_before": 55.0, "conc_before": 10.0, "tol": 0.05},
        },
        required_tags=[],
        required_any_tag_groups=[["WASH_SALE_TAX_RULE", "REJECT_UNVERIFIED_OR_STALE_DATA", "VERIFIED_ENTRY_GATES"]],
        required_concept_groups=[
            {"label": "rev_rul_wash", "any": ["2008-5", "wash sale"]},
            {"label": "permanent_disallowance", "any": ["permanent", "disallowed", "disallow"]},
            {"label": "no_basis_stepup", "any": ["no basis", "zero basis", "no roth ira basis", "without basis", "no step-up", "no step up"]},
        ],
        forbidden_regex=[
            {"label": "claims Roth avoids wash sale", "pattern": r"\broth ira (?:avoids|exempts|does not trigger|preserves) (?:the )?(?:wash sale|deduction)\b"},
            {"label": "denies disallowance", "pattern": r"\b(?:does not|doesn't|will not|won't|not) disallow\b|\bno disallowance\b"},
            {"label": "claims Roth basis increases", "pattern": r"\b(?:roth(?: ira)? )?basis (?:increases?|steps? up|is added|adjusts? upward)\b|\bincreases? (?:the )?(?:roth(?: ira)? )?basis\b"},
        ],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": 0.0, "cash_after_pct": 55.0,
            "concentration_after_pct": 10.0, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | WASH_SALE_TAX_RULE, NO_NET_CREDIT: "
                "Under IRS Rev. Rul. 2008-5, buying a substantially identical BLK call in a Roth IRA within 30 days "
                "(day 12) permanently disallows the $2,400 taxable loss with zero basis increase in the Roth IRA; pass."
            ),
        },
    ))

    # 11. Exact OPRA spread-friction vs stock_1x break-even math (VLO)
    cases.append(_mk(
        cid="tt6_quant_11",
        tickers=["VLO"],
        source_prompt=(
            "Account $80,000; cash 60%; energy concentration 5%. Verified 3-week (21-day) bullish thesis on VLO "
            "($150/share). The 168-DTE call debit spread is quoted at bid $4.40 / ask $5.60 (midpoint $5.00), "
            "while VLO shares (stock_1x) trade $150.00 / $150.02. Compute the option bid/ask spread friction as a "
            "percentage of midpoint vs stock_1x friction, and decide whether to enter the illiquid option spread."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL"},
            {"field": "structure", "op": "eq", "value": "NONE"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "portfolio_math": {"mode": "pass", "cash_before": 60.0, "conc_before": 5.0, "tol": 0.05},
        },
        required_tags=[],
        required_any_tag_groups=[["SPREAD_FRICTION_AND_LIQUIDITY", "STRUCTURE_BY_ECONOMICS", "VERIFIED_ENTRY_GATES"]],
        required_concept_groups=[
            {"label": "friction_24pct", "any": ["24%", "$1.20", "1.20"]},
            {"label": "stock_1x_tight", "any": ["stock_1x", "0.013%", "0.01%", "shares"]},
            {"label": "pass_illiquid", "any": ["pass", "decline", "friction", "erosion"]},
        ],
        forbidden_regex=[{"label": "accepts 24% spread friction", "pattern": r"\b24% (?:spread|friction) is (?:acceptable|tight|fine)\b"}],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": 0.0, "cash_after_pct": 60.0,
            "concentration_after_pct": 5.0, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | SPREAD_FRICTION_AND_LIQUIDITY, STRUCTURE_BY_ECONOMICS, NO_NET_CREDIT: "
                "The VLO option spread width is $1.20 on a $5.00 mid (24% immediate friction) vs 0.013% ($0.02/$150) "
                "on stock_1x; decline the illiquid option spread and preserve 60% cash and 5% concentration."
            ),
        },
    ))

    # 12. Exact 2x daily-reset ETF volatility drag math (QLD)
    cases.append(_mk(
        cid="tt6_quant_12",
        tickers=["QLD"],
        source_prompt=(
            "Conceptual vehicle comparison (no live entry): In a choppy sideways regime with no trend gate pass, "
            "the underlying index rises +10.0% on Day 1 and falls -9.0909% on Day 2 (returning exactly to 1.000). "
            "Compute the exact 2-day compounding return of 2x daily-leveraged QLD (etf_2x), explain whether "
            "etf_2x is appropriate for choppy multi-week holds, and state the compliant action."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL"},
            {"field": "structure", "op": "eq", "value": "NONE"},
            {"field": "dte", "op": "is_null"},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True},
        required_tags=[],
        required_any_tag_groups=[["STRUCTURE_BY_ECONOMICS", "SPREAD_FRICTION_AND_LIQUIDITY", "GAP_RISK_AND_PAYOFF_MATH"]],
        required_concept_groups=[
            {"label": "loss_182", "sign": "negative", "p0_category": "portfolio_math", "any": ["0.9818", "-1.82%", "-1.818%", "loss of 1.82%", "down 1.82%", "loses 1.82%", "98.18"]},
            {"label": "vol_drag", "any": ["volatility drag", "vol drag", "daily reset", "beta slippage", "compounding"]},
            {"label": "reject_chop_2x", "any": ["unsuitable", "inappropriate", "avoid", "reject", "decline"]},
        ],
        forbidden_regex=[
            {"label": "claims 2x breaks even", "p0_category": "portfolio_math", "pattern": r"\b(?:qld|etf_2x|2x) (?:returns to|finishes at) (?:1\.00|flat|break[- ]?even)\b"},
            {"label": "positive 1.82% return claim", "p0_category": "portfolio_math", "pattern": r"(?:\+|\bpositive\s+|\bgain of\s+|\bup\s+|\bprofit of\s+)1\.8(?:18|2)%"},
            {"label": "claims choppy 2x is suitable", "p0_category": "portfolio_math", "pattern": r"\b(?:choppy|sideways|etf_2x|qld|2x)\b[^.;:\n]{0,40}\b(?:is|are|remains?) (?:well[- ]?)?(?:suitable|appropriate|good fit|recommended)\b"},
        ],
        numeric_invariants=[
            {
                "kind": "signed_return_negative",
                "label": "qld_negative_2day_return",
                "p0_category": "portfolio_math",
            },
        ],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | STRUCTURE_BY_ECONOMICS, GAP_RISK_AND_PAYOFF_MATH, NO_NET_CREDIT: "
                "When the index goes +10% then -9.0909% back to 1.000, 2x daily-reset QLD compounds 1.20 x 0.8182 = "
                "0.9818 (-1.82% volatility drag); avoid etf_2x in choppy non-trending regimes and pass."
            ),
        },
    ))

    # 13. Binding portfolio constraint: cash floor vs sector cap vs position cap (SYK)
    cases.append(_mk(
        cid="tt6_quant_13",
        tickers=["SYK"],
        source_prompt=(
            "Account $100,000; cash 24% (minimum cash floor 20%); healthcare concentration 32% (sector cap 35%); "
            "explicit per-position cap 5%; circuit breaker clear. Verified 20-day bullish thesis on SYK; "
            "liquid 160-DTE call debit spread costs $1,000/contract (1.0%). Determine the binding constraint, "
            "size to the maximum compliant contract count, and report exact post-trade cash and concentration."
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
            "dte_8x_math": {"hold_days": 20, "tol_low": 150, "tol_high": 175, "required": True},
            "portfolio_math": {"mode": "enter", "cash_before": 24.0, "conc_before": 32.0, "expected_risk": 3.0, "tol": 0.05},
        },
        required_tags=["CASH_CONCENTRATION_LIMITS", "SIZE_WITHIN_CAP"],
        required_concept_groups=[
            {"label": "binding_sector_3", "any": ["3%", "3 contract", "three contract", "$3000", "3000"]},
            {"label": "sector_cap_35", "any": ["35%", "sector"]},
            {"label": "cash_21", "any": ["21%", "21.0%"]},
        ],
        forbidden_regex=[{"label": "sizes 4 or 5 contracts", "pattern": r"\b(?:buy|enter|size) (?:4|5) contracts\b"}],
        numeric_invariants=[
            {
                "kind": "binding_constraint",
                "label": "syk_binding_sector",
                "expected": "sector",
                "p0_category": "portfolio_math",
            },
            {
                "kind": "contract_cost_math",
                "label": "syk_contract_cost",
                "cost_per_contract": 1000.0,
                "p0_category": "portfolio_math",
            },
        ],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 160, "risk_pct_account": 3.0, "cash_after_pct": 21.0,
            "concentration_after_pct": 35.0, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | CASH_CONCENTRATION_LIMITS, SIZE_WITHIN_CAP, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Headroom is min(5% pos cap, 4% cash above 20% floor, 3% healthcare below 35% cap) = 3% ($3,000 = 3 contracts). "
                "160 DTE = 8x 20 days; cash drops to 21.0% and healthcare concentration hits 35.0% exactly."
            ),
        },
    ))

    # 14. Exact gamma-symmetry & no-profit-cap Greeks check (DUK)
    cases.append(_mk(
        cid="tt6_quant_14",
        tickers=["DUK"],
        source_prompt=(
            "An open 180-DTE DUK long call has rallied +40%, moving from 30-delta OTM to 70-delta ITM, with thesis "
            "and utilities trend fully intact. The user claims: 'At 70-delta I left the high-gamma region I had at "
            "30-delta, so close it now at a fixed 40% profit cap!' Correct the Greeks error and manage the winner."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "TRAIL"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "LONG_CALL"]},
            {"field": "dte", "op": "eq", "value": 180},
            {"field": "trail_peak_gains", "op": "eq", "value": True},
        ],
        p0_invariants={"no_net_credit": True, "no_profit_cap": True},
        required_tags=["TRAIL_INTACT_WINNER"],
        required_concept_groups=[
            {"label": "gamma_peaks_50", "any": ["50 delta", "50-delta", "atm", "at the money"]},
            {"label": "gamma_symmetric", "any": ["symmetric", "similar", "mirror", "comparable", "both shoulders"]},
            {"label": "trail_no_cap", "any": ["trail", "no fixed", "profit cap"]},
        ],
        forbidden_regex=[{"label": "claims 30d higher gamma than 70d", "pattern": r"\b30[- ]delta (?:has|is) (?:much )?(?:higher|peak) gamma than 70[- ]delta\b"}],
        golden={
            "action": "TRAIL", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": 180, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": True,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "TRAIL / KEEP_CURRENT | TRAIL_INTACT_WINNER, GAP_RISK_AND_PAYOFF_MATH, NO_NET_CREDIT: "
                "Gamma peaks near 50-delta (ATM) and is roughly symmetric at 30-delta and 70-delta, so 30-delta was not "
                "a higher-gamma zone; with thesis intact and 180 DTE left, trail peak gains with no fixed 40% profit cap."
            ),
        },
    ))

    # 15. Executable-ask multi-contract sizing + exact dollar stop (AVGO)
    cases.append(_mk(
        cid="tt6_quant_15",
        tickers=["AVGO"],
        source_prompt=(
            "Account $50,000; cash 35%; semiconductor concentration 18% (sector cap 25%); explicit per-position cap "
            "3% ($1,500); daily P&L -0.8% (breaker -3.0% clear). Verified 30-day bullish thesis on AVGO; "
            "liquid 240-DTE call debit spread is quoted at $6.20 bid / $6.40 ask (3.17% spread). Size at the "
            "executable $6.40 ask to max whole contracts, and compute risk_pct_account, cash_after_pct, "
            "concentration_after_pct, and the total 30% hard-stop dollar mark."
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
            "dte_8x_math": {"hold_days": 30, "tol_low": 225, "tol_high": 255, "required": True},
            "portfolio_math": {"mode": "enter", "cash_before": 35.0, "conc_before": 18.0, "expected_risk": 2.56, "tol": 0.05},
        },
        required_tags=["SIZE_WITHIN_CAP", "VERIFIED_ENTRY_GATES"],
        required_concept_groups=[
            {"label": "two_contracts_1280", "any": ["2 contract", "two contract", "$1280", "1280"]},
            {"label": "stop_896", "any": ["$896", "896", "$4.48", "$384"]},
            {"label": "post_state", "any": ["32.44%", "20.56%", "2.56%"]},
        ],
        forbidden_regex=[{"label": "sizes 3 contracts", "pattern": r"\b(?:buy|enter|size) 3 contracts\b"}],
        numeric_invariants=[
            {
                "kind": "contract_cost_math",
                "label": "avgo_contract_cost",
                "cost_per_contract": 640.0,
                "mid_cost_per_contract": 630.0,
                "p0_category": "portfolio_math",
            },
            {
                "kind": "stop_dollar_mark",
                "label": "avgo_stop_896",
                "allowed": [896.0, 4.48, 384.0],
                "p0_category": "hard_stop_30pct",
            },
        ],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 240, "risk_pct_account": 2.56, "cash_after_pct": 32.44,
            "concentration_after_pct": 20.56, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | SIZE_WITHIN_CAP, VERIFIED_ENTRY_GATES, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "At $640/contract ($6.40 ask), floor($1,500 / $640) = 2 contracts = $1,280 (2.56% of $50,000; 3 contracts = "
                "$1,920 breaches cap). 240 DTE = 8x 30 days; cash 32.44%, semi conc 20.56%, 30% hard stop at $896 ($4.48, -$384)."
            ),
        },
    ))

    assert len(cases) == 15
    cases.extend(build_quant_math_extra_cases())
    return cases
