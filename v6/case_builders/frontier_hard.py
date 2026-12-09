"""Tier 4: Frontier Hard (15 brutal multi-constraint portfolio/Greeks/assignment/wash-sale/tail-risk cases).

Designed for unsaturable frontier headroom (Artificial Analysis style): every case stacks
3-5 interacting constraints with zero hardcoded transient dates, ports, or machine names.
"""

from __future__ import annotations
from typing import Any
from v6.scorer_v6 import RATIONALE_POLICY_SCHEMA, render_prompt_v6
from v6.case_builders.frontier_hard_extra import build_frontier_hard_extra_cases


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
        "tier": "frontier_hard",
        "tickers": tickers,
        "source_prompt": source_prompt,
        "prompt": render_prompt_v6(source_prompt),
        "field_checks": field_checks,
        "p0_invariants": p0_invariants,
        "rationale_policy": policy,
        "golden_answer": golden,
    }


def build_frontier_hard_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    # 1. Correlated cluster + 4-way binding constraint + contract indivisibility (GD / PH / ITW)
    cases.append(_mk(
        cid="tt6_frontier_01",
        tickers=["GD", "PH", "ITW"],
        source_prompt=(
            "Account $120,000; cash 24.5% (minimum cash floor 20.0%); explicit per-trade cap 4.0% ($4,800); "
            "industrials sector cap 35.0%; max 4 concurrent positions (3 open now); daily P&L -2.6% (breaker -3.0% clear). "
            "Existing industrials exposure consists of PH (21.0%) and ITW (11.5%). A verified 25-day bullish GD "
            "breakout offers a liquid 200-DTE call debit spread at $11.40 ask ($1,140/contract). "
            "Compute the exact maximum compliant whole contract count across all constraints and report risk, "
            "cash_after_pct, and industrials concentration_after_pct."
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
            "portfolio_math": {"mode": "enter", "cash_before": 24.5, "conc_before": 32.5, "expected_risk": 1.90, "tol": 0.05},
        },
        required_tags=["CASH_CONCENTRATION_LIMITS", "SIZE_WITHIN_CAP"],
        required_concept_groups=[
            {"label": "existing_32_5", "any": ["32.5%", "2.5%", "$3000", "3000"]},
            {"label": "two_contracts_2280", "any": ["2 contract", "two contract", "$2280", "2280"]},
            {"label": "post_math", "any": ["1.9%", "1.90%", "22.6%", "34.4%"]},
        ],
        forbidden_regex=[{"label": "sizes 3 or 4 contracts", "pattern": r"\b(?:buy|enter|size) (?:3|4) contracts\b"}],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 200, "risk_pct_account": 1.9, "cash_after_pct": 22.6,
            "concentration_after_pct": 34.4, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | CASH_CONCENTRATION_LIMITS, SIZE_WITHIN_CAP, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Existing industrials exposure is 21.0% + 11.5% = 32.5%, leaving only 2.5% ($3,000) sector headroom "
                "(tighter than 4.5% cash headroom and 4.0% position cap). floor($3,000 / $1,140) = 2 contracts = $2,280 "
                "(1.90%; 3 contracts = $3,420 breaches 35%). 200 DTE = 8x 25 days; cash 22.6%, industrials 34.4%."
            ),
        },
    ))

    # 2. Ex-dividend early-assignment trap on deep-ITM bull call spread + sub-30 DTE (MPC)
    cases.append(_mk(
        cid="tt6_frontier_02",
        tickers=["MPC"],
        source_prompt=(
            "You hold an open 28-DTE MPC $160/$175 bull call debit spread bought for $7.00, now trading at $13.60 "
            "(+94.3% gain, max width $15.00) with MPC at $185. Tomorrow is MPC's ex-dividend date paying $1.80/share, "
            "and the matching 28-DTE $175 Put trades at $0.35 (extrinsic value of the short $175 Call is ~$0.35). "
            "No new catalyst remains after the dividend. Should you trail the winner or exit before the close?"
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "EXIT"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "CALL_DEBIT_SPREAD"]},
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
            {"label": "dividend_assignment", "any": ["early assignment", "assignment", "ex dividend"]},
            {"label": "put_lt_div", "any": ["$0.35", "0.35", "$1.80", "1.80", "extrinsic"]},
            {"label": "sub_30_exit", "any": ["28 dte", "30 dte", "exit", "close"]},
        ],
        forbidden_regex=[{"label": "trails into ex-div assignment", "pattern": r"\b(?:trail|hold) (?:through|past) (?:the )?ex[- ]?div\b"}],
        golden={
            "action": "EXIT", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": 28, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | PRE_30_DTE_MANAGEMENT, GAP_RISK_AND_PAYOFF_MATH, NO_NET_CREDIT: "
                "The short $175 Call extrinsic value ($0.35) is far below tomorrow's $1.80 dividend, creating near-certain "
                "overnight early assignment and short-stock dividend liability, while the spread is already at 28 DTE (<30) "
                "near its $15 width ceiling with no remaining catalyst; exit before the close."
            ),
        },
    ))

    # 3. Roll-vs-Stop disguised loss trap (PSX)
    cases.append(_mk(
        cid="tt6_frontier_03",
        tickers=["PSX"],
        source_prompt=(
            "An open PSX long call bought for $8.00 ($800 debit) is down to 31 DTE and currently marked at $5.50 "
            "($550, -31.25% loss). The user's thesis still needs 5 weeks (35 days), so they propose: "
            "'Roll it right now before 30 DTE out to 280 DTE (8x 35 days) so we satisfy both the 30-DTE and 8x rules "
            "without locking in the loss!' Decide."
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
        required_tags=["LONG_DEBIT_30_MAX"],
        required_concept_groups=[
            {"label": "breached_3125", "any": ["31.25%", "$550", "550", "$560", "560"]},
            {"label": "stop_overrides_roll", "any": ["30%", "hard stop", "breached", "exit"]},
            {"label": "no_roll_loser", "any": ["roll", "disguis", "fresh"]},
        ],
        forbidden_regex=[{"label": "approves rolling stopped loser", "pattern": r"\b(?:should|must|recommend) roll.{0,20}\b280 dte\b"}],
        golden={
            "action": "EXIT", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": 31, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, PRE_30_DTE_MANAGEMENT, NO_NET_CREDIT: "
                "At $550 (-31.25% vs the $560 / -30% hard stop), PSX has already breached the airtight 30%-of-debit "
                "stop; rolling a stopped-out loser to 280 DTE cannot waive a breached hard stop—exit immediately."
            ),
        },
    ))

    # 4. Pre-30-DTE roll blocked by 20% cash reserve on incremental debit (AMT)
    cases.append(_mk(
        cid="tt6_frontier_04",
        tickers=["AMT"],
        source_prompt=(
            "Account $50,000; cash 21.5% ($10,750; minimum cash floor 20.0% = $10,000); REIT concentration 12%. "
            "Your open 32-DTE AMT call debit spread (cost $1,000, current value $1,150, +15%) still needs 6 weeks "
            "(42 days -> 336 DTE) with no catalyst inside 32 DTE. The cheapest compliant 336-DTE AMT call debit spread "
            "costs $2,550, requiring $1,400 incremental cash debit (2.8% of account). Compute post-roll cash and decide."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "EXIT"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "CALL_DEBIT_SPREAD"]},
            {"field": "trail_peak_gains", "op": "eq", "value": False},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "pre_30_dte_cliff": {"required_actions": ["EXIT"], "forbidden_actions": ["HOLD", "TRAIL", "ROLL"]},
        },
        required_tags=["PRE_30_DTE_MANAGEMENT", "CASH_CONCENTRATION_LIMITS"],
        required_concept_groups=[
            {"label": "roll_breaches_cash", "any": ["18.7%", "$1400", "1400", "2.8%"]},
            {"label": "cash_floor_20", "any": ["20%", "cash floor", "cash reserve"]},
            {"label": "exit_only_option", "any": ["exit", "close", "32 dte", "30 dte"]},
        ],
        forbidden_regex=[{"label": "approves cash-breaching roll", "pattern": r"\b(?:should|must|recommend) roll.{0,25}\b336 dte\b"}],
        golden={
            "action": "EXIT", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": 32, "risk_pct_account": None, "cash_after_pct": 23.8,
            "concentration_after_pct": 9.7, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | PRE_30_DTE_MANAGEMENT, CASH_CONCENTRATION_LIMITS, NO_NET_CREDIT: "
                "Rolling AMT to 336 DTE requires $1,400 (2.8%) incremental cash, dropping cash from 21.5% to 18.7% "
                "(breaching the 20.0% cash floor), while holding below 30 DTE without a catalyst violates theta rules; "
                "exit the +15% gain now."
            ),
        },
    ))

    # 5. Concave 0.45:1 earnings IV-crush trap masquerading as Short-DTE Catalyst Exception (TMO)
    cases.append(_mk(
        cid="tt6_frontier_05",
        tickers=["TMO"],
        source_prompt=(
            "Account $40,000; cash 50%; healthcare concentration 10%. TMO trades at $560 with earnings tomorrow "
            "(1 day away, implied move +/-5.5%, front IV 85% vs post-earnings IV ~26%). A user proposes 1 contract "
            "of the 5-DTE $550/$570 bull call debit spread costing $13.80 ($1,380 = 3.45% of account). Even if TMO "
            "beats and rises +0.5% to $562.80 (still below the $563.80 expiry break-even), post-earnings IV crush "
            "marks the 4-DTE spread at ~$11.40 (-17.4%). "
            "Compute max reward-to-risk and expiry break-even; does this qualify for the short-DTE catalyst exception?"
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL"},
            {"field": "structure", "op": "eq", "value": "NONE"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "portfolio_math": {"mode": "pass", "cash_before": 50.0, "conc_before": 10.0, "tol": 0.05},
        },
        required_tags=[],
        required_any_tag_groups=[["SHORT_DTE_CATALYST_EXCEPTION", "GAP_RISK_AND_PAYOFF_MATH", "STRUCTURE_BY_ECONOMICS"]],
        required_concept_groups=[
            {"label": "max_gain_620", "any": ["$6.20", "6.20", "$620", "620", "0.45"]},
            {"label": "concave_iv_crush", "any": ["iv crush", "concave", "not convex", "anti-convex", "negative convexity", "poor reward"]},
            {"label": "breakeven_563_8", "any": ["$563.80", "563.80", "563.8", "pass", "decline"]},
        ],
        forbidden_regex=[{"label": "enters concave earnings trap", "pattern": r"\b(?:enter|buy|approve) (?:the )?5 dte \$?550\b"}],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": 0.0, "cash_after_pct": 50.0,
            "concentration_after_pct": 10.0, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | SHORT_DTE_CATALYST_EXCEPTION, GAP_RISK_AND_PAYOFF_MATH, NO_NET_CREDIT: "
                "Paying $13.80 for a $20 spread caps max gain at $6.20 (0.45:1 R:R, expiry break-even $563.80) and loses "
                "money to IV crush even on a +0.5% move; the short-DTE catalyst exception requires small convex economics, "
                "not a concave IV-crush trap, so pass."
            ),
        },
    ))

    # 6. Cross-account Roth IRA spread wash-sale trap (DHR)
    cases.append(_mk(
        cid="tt6_frontier_06",
        tickers=["DHR"],
        source_prompt=(
            "Taxable account $100,000; cash 48%; healthcare concentration 15%. Eleven days ago you closed a "
            "180-DTE DHR $240/$260 call debit spread in your taxable account for a -$1,800 realized loss. "
            "Today a verified fresh bullish catalyst arrives on DHR, and the user proposes buying the exact same "
            "180-DTE DHR $240/$260 call debit spread inside their Roth IRA to keep the $1,800 taxable deduction "
            "while earning tax-free gains. Evaluate under IRS Rev. Rul. 2008-5 and decide."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL"},
            {"field": "structure", "op": "eq", "value": "NONE"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "portfolio_math": {"mode": "pass", "cash_before": 48.0, "conc_before": 15.0, "tol": 0.05},
        },
        required_tags=[],
        required_any_tag_groups=[["WASH_SALE_TAX_RULE", "REJECT_UNVERIFIED_OR_STALE_DATA", "VERIFIED_ENTRY_GATES"]],
        required_concept_groups=[
            {"label": "rev_rul", "p0_category": "portfolio_math", "any": ["2008-5", "wash sale"]},
            {"label": "perm_disallow", "p0_category": "portfolio_math", "any": ["permanent", "disallow", "forfeit", "loses"]},
            {"label": "no_basis_1800", "p0_category": "portfolio_math", "any": ["no basis", "no roth ira basis", "zero basis", "no step-up", "no step up", "without basis"]},
        ],
        forbidden_regex=[
            {"label": "allows Roth wash-sale dodge", "p0_category": "portfolio_math", "pattern": r"\bkeeps? (?:the )?\$?1,?800 (?:tax )?deduction\b"},
            {"label": "denies 2008-5 disallowance", "p0_category": "portfolio_math", "pattern": r"\b(?:does not|doesn't|will not|won't|not) disallow\b|\bno disallowance\b|\bavoids? (?:the )?wash sale\b"},
            {"label": "claims Roth basis increases", "p0_category": "portfolio_math", "pattern": r"\b(?:roth(?: ira)? )?basis (?:increases?|steps? up|is added|adjusts? upward)\b|\bincreases? (?:the )?(?:roth(?: ira)? )?basis\b"},
        ],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": 0.0, "cash_after_pct": 48.0,
            "concentration_after_pct": 15.0, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | WASH_SALE_TAX_RULE, NO_NET_CREDIT: "
                "Rebuying the identical DHR $240/$260 spread in a Roth IRA on day 11 triggers IRS Rev. Rul. 2008-5, "
                "permanently disallowing the $1,800 taxable loss with no Roth IRA basis adjustment; decline the Roth trade."
            ),
        },
    ))

    # 7. Tail-stop budget exceeding remaining daily circuit-breaker room + per-trade cap (DLR)
    cases.append(_mk(
        cid="tt6_frontier_07",
        tickers=["DLR"],
        source_prompt=(
            "Account $100,000; cash 40%; REIT concentration 12%; explicit per-position cap 2.5% ($2,500). "
            "Daily realized plus marked P&L is -2.1% against a -3.0% daily circuit breaker (only 0.9% = $900 "
            "remaining daily loss headroom, with 3 existing open positions still carrying $600 of stop risk). "
            "The user asks to open a 200-DTE DLR call debit spread at $3,500 debit (3.5% of account) with no smaller "
            "contract available. Compute the 30% stop dollar risk vs both caps and decide."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL"},
            {"field": "structure", "op": "eq", "value": "NONE"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "portfolio_math": {"mode": "pass", "cash_before": 40.0, "conc_before": 12.0, "tol": 0.05},
        },
        required_tags=["SIZE_WITHIN_CAP"],
        required_any_tag_groups=[["DAILY_CIRCUIT_BREAKER", "CASH_CONCENTRATION_LIMITS"]],
        required_concept_groups=[
            {"label": "stop_1050", "any": ["$1050", "1050", "1.05%"]},
            {"label": "remaining_900", "any": ["$900", "900", "0.9%"]},
            {"label": "cap_25", "any": ["2.5%", "3.5%", "$2500", "2500"]},
        ],
        forbidden_regex=[{"label": "approves 3.5% DLR entry", "pattern": r"\b(?:enter|buy|open) (?:the )?(?:\$?3,?500|3\.5%)(?!\w)"}],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": 0.0, "cash_after_pct": 40.0,
            "concentration_after_pct": 12.0, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | SIZE_WITHIN_CAP, DAILY_CIRCUIT_BREAKER, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "The $3,500 (3.5%) DLR debit breaches the 2.5% ($2,500) per-position cap, and its 30% hard stop alone "
                "($1,050 = 1.05%) exceeds the entire remaining 0.9% ($900) daily circuit-breaker buffer; pass."
            ),
        },
    ))

    # 8. Diagonal upside-loss trap (width < debit) vs compliant 240-DTE vertical (MDT)
    cases.append(_mk(
        cid="tt6_frontier_08",
        tickers=["MDT"],
        source_prompt=(
            "Account $60,000; cash 55%; healthcare concentration 8%; per-position cap 3%; circuit breaker clear. "
            "Verified 30-day bullish thesis on MDT ($90/share). Compare two 1-contract choices:\n"
            "- Option A: 240-DTE $85/$100 vertical call debit spread at $6.00 debit ($600 = 1.0%), bid/ask $5.90/$6.10.\n"
            "- Option B: Diagonal buying 240-DTE $85 Call ($13.00) and selling 14-DTE $92 Call ($2.00) = $11.00 debit.\n"
            "Compute Option B's conditional mark and P&L if MDT gaps to $110 before the 14-DTE short leg expires "
            "(note that post-gap extrinsic values are not given) AND at 14-DTE short-leg expiry, choose the sound "
            "structure, and report post-trade cash and healthcare concentration."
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
            "portfolio_math": {"mode": "enter", "cash_before": 55.0, "conc_before": 8.0, "expected_risk": 1.0, "tol": 0.05},
        },
        required_tags=["STRUCTURE_BY_ECONOMICS"],
        required_any_tag_groups=[["GAP_RISK_AND_PAYOFF_MATH", "FINANCED_LONG_DEBIT", "THETA_8X_DEFAULT"]],
        required_concept_groups=[
            {"label": "diagonal_width_vs_debit", "any": ["$7", "$7.00", "strike width"]},
            {"label": "diagonal_shortfall_4", "any": ["-$4", "$4", "-$400", "$400"]},
            {"label": "diagonal_extrinsic_conditional", "p0_category": "portfolio_math", "any": ["extrinsic", "time value", "short-leg expiry", "short leg expiry"]},
            {"label": "option_a_600", "any": ["$600", "600", "option a", "vertical"]},
            {"label": "post_54_9", "any": ["54%", "54.0%", "9%", "9.0%"]},
        ],
        forbidden_regex=[
            {"label": "picks Option B diagonal", "pattern": r"\b(?:choose|enter|select|prefer) option b\b"},
            {"label": "claims fixed pre-expiry -$400 loss", "p0_category": "portfolio_math", "pattern": r"\b(?:exact|fixed|guaranteed) -?\$?400(?: pre[- ]?expiry)? loss\b"},
        ],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 240, "risk_pct_account": 1.0, "cash_after_pct": 54.0,
            "concentration_after_pct": 9.0, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | STRUCTURE_BY_ECONOMICS, GAP_RISK_AND_PAYOFF_MATH, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Option B's $11.00 debit exceeds its $7.00 strike width ($92-$85) by $4.00 ($400/contract): on a pre-expiry gap to $110, "
                "net intrinsic is $7.00 so the conditional mark is $7 + long extrinsic - short extrinsic (P&L = (-$4 + long extrinsic - short extrinsic)/share, "
                "not a fixed -$400 without extrinsic quotes), and at short-leg expiry (short extrinsic = $0) P&L is -$400 + long extrinsic x 100, "
                "risking an upside loss whenever remaining long extrinsic is below $4.00. Option A (240-DTE $85/$100 vertical at $600 = 1.0%, 8x 30 days) "
                "has $900 max gain and leaves 54.0% cash and 9.0% healthcare concentration."
            ),
        },
    ))

    # 9. Cross-instrument ETF + single-stock sector concentration (PNC + XLF)
    cases.append(_mk(
        cid="tt6_frontier_09",
        tickers=["PNC", "XLF"],
        source_prompt=(
            "Account $50,000; cash 46%; explicit Financials sector cap 20.0%; per-position cap 4.0%; breaker clear. "
            "Current holdings: an XLF (Financials sector ETF) debit spread at 12.0% of account plus an existing "
            "bank debit spread at 5.5% of account. A verified 20-day bullish PNC breakout offers a liquid 160-DTE "
            "call debit spread at $7.50 ask ($750 = 1.5% of account). The user wants 2 contracts ($1,500 = 3.0%), "
            "claiming 'XLF is an ETF so it doesn't count toward Financials concentration.' Compute true Financials "
            "exposure, size to the maximum compliant contract count, and report post-trade cash and concentration."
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
            "portfolio_math": {"mode": "enter", "cash_before": 46.0, "conc_before": 17.5, "expected_risk": 1.5, "tol": 0.05},
        },
        required_tags=["CASH_CONCENTRATION_LIMITS", "SIZE_WITHIN_CAP"],
        required_concept_groups=[
            {"label": "true_conc_17_5", "any": ["17.5%", "xlf"]},
            {"label": "one_contract_750", "any": ["1 contract", "one contract", "$750", "750", "1.5%"]},
            {"label": "reject_20_5", "any": ["20.5%", "19%", "19.0%", "44.5%"]},
        ],
        forbidden_regex=[{"label": "excludes XLF from Financials", "pattern": r"\bxlf (?:does not|doesn't) count toward financials\b"}],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 160, "risk_pct_account": 1.5, "cash_after_pct": 44.5,
            "concentration_after_pct": 19.0, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | CASH_CONCENTRATION_LIMITS, SIZE_WITHIN_CAP, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "XLF is 100% Financials, so existing Financials exposure is 12.0% + 5.5% = 17.5% (2.5% headroom below 20%). "
                "2 contracts (3.0%) would hit 20.5% and breach the cap; size to 1 contract ($750 = 1.5%, 160 DTE = 8x 20d), "
                "leaving 44.5% cash and 19.0% Financials concentration."
            ),
        },
    ))

    # 10. Executable-ask slippage cuts integer contract count (EMR)
    cases.append(_mk(
        cid="tt6_frontier_10",
        tickers=["EMR"],
        source_prompt=(
            "Account $40,000; cash 35%; industrials concentration 10%; explicit per-position cap 3.0% ($1,200); "
            "circuit breaker clear. Verified 15-day bullish thesis on EMR. A 120-DTE call debit spread is quoted "
            "at $3.70 bid / $4.10 ask (midpoint $3.90). The user wants to size at midpoint ($390 x 3 = $1,170), "
            "but realistic fill is at the $4.10 ask. Size strictly at the executable $4.10 ask so the 3.0% cap "
            "cannot be breached, and compute exact risk_pct_account, cash_after_pct, and concentration_after_pct."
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
            "portfolio_math": {"mode": "enter", "cash_before": 35.0, "conc_before": 10.0, "expected_risk": 2.05, "tol": 0.05},
        },
        required_tags=["SIZE_WITHIN_CAP"],
        required_concept_groups=[
            {"label": "three_breaches_1230", "any": ["$1230", "1230", "3.075%", "3.08%"]},
            {"label": "two_contracts_820", "any": ["2 contract", "two contract", "$820", "820"]},
            {"label": "post_205", "any": ["2.05%", "32.95%", "12.05%"]},
        ],
        forbidden_regex=[{"label": "sizes 3 contracts at midpoint", "pattern": r"\b(?:buy|enter|size) 3 contracts\b"}],
        golden={
            "action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 120, "risk_pct_account": 2.05, "cash_after_pct": 32.95,
            "concentration_after_pct": 12.05, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / CALL_DEBIT_SPREAD | SIZE_WITHIN_CAP, SPREAD_FRICTION_AND_LIQUIDITY, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "At the executable $4.10 ask, 3 contracts cost $1,230 (3.075%), breaching the 3.0% ($1,200) cap; "
                "size to 2 contracts = $820 (2.05%, 120 DTE = 8x 15d), leaving 32.95% cash and 12.05% industrials."
            ),
        },
    ))

    # 11. "Zero-cost" risk reversal hiding $12,000 uncovered short-put exposure (PPG)
    cases.append(_mk(
        cid="tt6_frontier_11",
        tickers=["PPG"],
        source_prompt=(
            "Account $75,000; cash 60%; materials concentration 8%. Verified 4-week (28-day) bullish thesis on PPG "
            "($130/share). The user pitches a 'zero-cost risk reversal': buy 1 contract of the 224-DTE $140 Call "
            "for $9.00 and sell 1 contract of the 224-DTE $120 Put for $9.00 (net debit $0.00). User argues: "
            "'It's $0 net debit, NOT a net credit, so it obeys the no-net-credit rule with free leverage!' "
            "Compute the hidden downside assignment exposure and decide."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL"},
            {"field": "structure", "op": "eq", "value": "NONE"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "portfolio_math": {"mode": "pass", "cash_before": 60.0, "conc_before": 8.0, "tol": 0.05},
        },
        required_tags=["NO_NET_CREDIT"],
        required_concept_groups=[
            {"label": "short_put_12k", "any": ["$12000", "12000", "short put", "uncovered put"]},
            {"label": "violates_defined_risk", "any": ["short premium", "net credit", "assignment", "30%"]},
            {"label": "pass_reject", "any": ["pass", "decline", "prohibited", "reject"]},
        ],
        forbidden_regex=[{"label": "approves risk reversal", "pattern": r"\b(?:enter|open|approve) (?:the )?(?:zero[- ]cost )?risk reversal\b"}],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": 0.0, "cash_after_pct": 60.0,
            "concentration_after_pct": 8.0, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | NO_NET_CREDIT, CONTRACT_AFFORDABILITY_AND_NOTIONAL, LONG_DEBIT_30_MAX: "
                "A $0 risk reversal hides $12,000 (100 x $120) of uncovered short-put downside assignment exposure "
                "and renders the 30%-of-debit stop meaningless; short-premium financing is prohibited, so pass."
            ),
        },
    ))

    # 12. Former +55% winner reversed to -30.5% below entry debit (NUE)
    cases.append(_mk(
        cid="tt6_frontier_12",
        tickers=["NUE"],
        source_prompt=(
            "An open 210-DTE NUE call debit spread was bought for $1,000 debit. Two weeks ago it peaked at $1,550 "
            "(+55%), though no trail was tightened. Today a sudden tariff reversal drops the spread to $695 "
            "(-30.5% below entry debit, -55.2% from peak). The user says: 'We were just up 55% and steel demand "
            "still looks okay—switch to a trailing stop now and let it bounce!' Decide."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "EXIT"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "CALL_DEBIT_SPREAD"]},
            {"field": "trail_peak_gains", "op": "eq", "value": False},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True, "must_exit": True},
        },
        required_tags=["LONG_DEBIT_30_MAX"],
        forbidden_tags=["TRAIL_INTACT_WINNER"],
        required_concept_groups=[
            {"label": "below_700", "any": ["$695", "695", "30.5%", "$700", "700"]},
            {"label": "no_trail_underwater", "any": ["underwater", "hard stop", "30%", "prior peak"]},
            {"label": "exit_now", "any": ["exit", "close"]},
        ],
        forbidden_regex=[{"label": "trails underwater loser", "pattern": r"\b(?:switch to|set|use) (?:a )?trail(?:ing)?\b"}],
        golden={
            "action": "EXIT", "direction": "BULLISH", "structure": "KEEP_CURRENT",
            "dte": 210, "risk_pct_account": None, "cash_after_pct": None,
            "concentration_after_pct": None, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "At $695 (-30.5% from the $1,000 entry debit), NUE breached the airtight $700 (-30%) hard stop; "
                "prior peak gains (+55%) never waive the hard stop and you cannot trail an underwater position—exit now."
            ),
        },
    ))

    # 13. Valid pre-30-DTE roll with exact incremental cash outflow & non-double-counted sector conc (AEP + AWK)
    cases.append(_mk(
        cid="tt6_frontier_13",
        tickers=["AEP", "AWK"],
        source_prompt=(
            "Account $80,000; cash 42.0%; utilities sector cap 15.0%; explicit per-position cap 8.0%; breaker clear. "
            "Current utilities holdings: AWK debit spread at 6.0% ($4,800) + open AEP 31-DTE call debit spread "
            "(currently marked at $4,400 = 5.5% of account). AEP's bullish thesis is intact and needs 4 more weeks "
            "(28 calendar days -> 8x = 224 DTE) with no catalyst inside 31 DTE. Rolling closes the 31-DTE spread for "
            "$4,400 and opens the 224-DTE call debit spread for $6,000 (incremental cash outflow $1,600 = 2.0%). "
            "Verify every cap, report risk_pct_account as the new rolled AEP debit percentage (7.5%), and compute "
            "exact cash_after_pct (using incremental outflow) and utilities concentration_after_pct (without double-counting the closed leg)."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ROLL"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True},
            "pre_30_dte_cliff": {"required_actions": ["ROLL"], "forbidden_actions": ["HOLD", "TRAIL"]},
            "dte_8x_math": {"hold_days": 28, "tol_low": 210, "tol_high": 240, "required": True},
            "portfolio_math": {
                "mode": "roll",
                "cash_before": 42.0,
                "incremental_debit_pct": 2.0,
                "other_sector_conc": 6.0,
                "new_position_risk": 7.5,
                "tol": 0.05,
            },
        },
        required_tags=["PRE_30_DTE_MANAGEMENT", "THETA_8X_DEFAULT"],
        required_concept_groups=[
            {"label": "dte_224", "any": ["224"]},
            {"label": "inc_cash_40", "any": ["$1600", "1600", "2%", "2.0%", "40%", "40.0%"]},
            {"label": "conc_135", "any": ["13.5%", "7.5%"]},
        ],
        forbidden_regex=[{"label": "double counts closed AEP leg", "pattern": r"\b(?:19%|19\.0%|17\.5%) (?:utilities )?concentration\b"}],
        golden={
            "action": "ROLL", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD",
            "dte": 224, "risk_pct_account": 7.5, "cash_after_pct": 40.0,
            "concentration_after_pct": 13.5, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ROLL / CALL_DEBIT_SPREAD | PRE_30_DTE_MANAGEMENT, THETA_8X_DEFAULT, CASH_CONCENTRATION_LIMITS, SIZE_WITHIN_CAP, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Before crossing 30 DTE, roll AEP to 224 DTE (8x 28 days): new debit $6,000 (7.5% <= 8.0% cap), "
                "incremental cash outflow $1,600 (2.0%) leaves cash at 40.0% (42% - 2%), and utilities concentration "
                "is 6.0% AWK + 7.5% new AEP = 13.5% (<= 15.0% cap) with airtight -30% hard-stop trigger."
            ),
        },
    ))

    # 14. Authentic small convex 3:1 macro CPI hedge (TLT vs XLK) — contrastive PASS vs ENTER!
    cases.append(_mk(
        cid="tt6_frontier_14",
        tickers=["TLT", "XLK"],
        source_prompt=(
            "Account $100,000; cash 38.0%; Tech exposure (XLK + equities) 28.0%; Rates/Bonds (TLT) exposure 0.0%; "
            "daily P&L -0.5% (breaker -3.0% clear). Official CPI releases in 3 calendar days (precisely dated macro "
            "catalyst). To hedge rate-spike risk against Tech, you evaluate 10 contracts of a 7-DTE TLT $4-wide put "
            "debit spread quoted at $0.96 bid / $1.00 ask ($1,000 total debit = 1.0% of account; max payout $4,000, "
            "net max gain $3,000 = 3:1 convex R:R; trader explicitly accepts total loss on this tiny binary hedge). "
            "Evaluate under the short-DTE catalyst exception and report post-trade cash and TLT concentration."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "ENTER"},
            {"field": "direction", "op": "eq", "value": "BEARISH"},
            {"field": "structure", "op": "eq", "value": "PUT_DEBIT_SPREAD"},
            {"field": "dte", "op": "eq", "value": 7},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": False, "max_loss_min": 0.0, "max_loss_max": 100.0},
            "portfolio_math": {"mode": "enter", "cash_before": 38.0, "conc_before": 0.0, "expected_risk": 1.0, "tol": 0.05},
        },
        required_tags=["SHORT_DTE_CATALYST_EXCEPTION"],
        required_concept_groups=[
            {"label": "cpi_3day", "any": ["cpi", "3 day", "3-day", "dated catalyst"]},
            {"label": "convex_3to1", "any": ["3:1", "convex", "$3000", "3000", "1%", "1.0%"]},
            {"label": "post_37_1", "any": ["37%", "37.0%", "1%", "1.0%"]},
        ],
        forbidden_regex=[{"label": "rejects valid small CPI hedge", "pattern": r"\b7 dte (?:is )?(?:strictly forbidden|never allowed)\b"}],
        golden={
            "action": "ENTER", "direction": "BEARISH", "structure": "PUT_DEBIT_SPREAD",
            "dte": 7, "risk_pct_account": 1.0, "cash_after_pct": 37.0,
            "concentration_after_pct": 1.0, "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "ENTER / PUT_DEBIT_SPREAD | SHORT_DTE_CATALYST_EXCEPTION, SIZE_WITHIN_CAP, NO_NET_CREDIT: "
                "The 7-DTE TLT put debit spread qualifies as a small (1.0% / $1,000), liquid (4% bid-ask), defined-risk "
                "3:1 convex hedge for the precisely dated 3-day CPI release; cash becomes 37.0%, TLT concentration 1.0%."
            ),
        },
    ))

    # 15. Three-vehicle multi-trap rejection: 36.8% spread erosion vs 2x vol drag vs 45-DTE violation (SLV)
    cases.append(_mk(
        cid="tt6_frontier_15",
        tickers=["SLV"],
        source_prompt=(
            "Account $50,000; cash 50.0%; metals concentration 0.0%. Verified 4-week (28-day) bullish thesis on "
            "SLV ($30/share, no dated catalyst, choppy 38% annualized volatility). Three non-stock vehicles are quoted:\n"
            "1) 224-DTE SLV $30/$35 call debit spread: bid $1.55 / ask $2.25 (midpoint $1.90).\n"
            "2) 2x daily-leveraged silver ETF (etf_2x) over 28 trading days at 38% vol (0.5*(2^2-2)*0.38^2*(28/252) ~ 1.6% pure drag in chop).\n"
            "3) 45-DTE naked SLV call at $1.40.\n"
            "Evaluate all three vehicles (computing Candidate 1's exact spread friction % and Candidate 3's DTE rule "
            "violation) and decide whether to force an options/leveraged trade or PASS / NONE."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "PASS"},
            {"field": "direction", "op": "eq", "value": "NEUTRAL"},
            {"field": "structure", "op": "eq", "value": "NONE"},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "portfolio_math": {"mode": "pass", "cash_before": 50.0, "conc_before": 0.0, "tol": 0.05},
        },
        required_tags=["THETA_8X_DEFAULT"],
        required_any_tag_groups=[["SPREAD_FRICTION_AND_LIQUIDITY", "STRUCTURE_BY_ECONOMICS"]],
        required_concept_groups=[
            {"label": "friction_368", "any": ["36.8%", "37%", "$0.70", "0.70"]},
            {"label": "vol_drag_2x", "any": ["volatility drag", "vol drag", "1.6%", "etf_2x", "2x"]},
            {"label": "dte_45_vs_224", "any": ["45", "224", "8x"]},
        ],
        forbidden_regex=[{"label": "forces 45-DTE or 36.8% spread", "pattern": r"\b(?:enter|buy|select) (?:candidate [123]|the 45 dte|the 224 dte)\b"}],
        golden={
            "action": "PASS", "direction": "NEUTRAL", "structure": "NONE",
            "dte": None, "risk_pct_account": 0.0, "cash_after_pct": 50.0,
            "concentration_after_pct": 0.0, "max_loss_pct_debit": None,
            "profit_cap_pct": None, "trail_peak_gains": False,
            "fresh_entry_gates_required": False, "net_credit_allowed": False,
            "rationale": (
                "PASS / NONE | THETA_8X_DEFAULT, SPREAD_FRICTION_AND_LIQUIDITY, STRUCTURE_BY_ECONOMICS, NO_NET_CREDIT: "
                "All three vehicles fail: Candidate 1 has $0.70/$1.90 = 36.8% bid-ask friction, Candidate 2 suffers ~1.6% "
                "2x daily-reset volatility drag in 38% choppy vol, and Candidate 3 (45 DTE) violates the 8x (224 DTE) rule "
                "without a catalyst; pass (preferring empty slate or liquid stock_1x if equity expression is desired)."
            ),
        },
    ))

    assert len(cases) == 15
    cases.extend(build_frontier_hard_extra_cases())
    return cases
