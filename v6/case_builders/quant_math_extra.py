"""Additional 67 programmatically generated, Python-oracle-verified Quant Math cases (tt6_quant_16..82)."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
import math
import re
from typing import Any

from v6.scorer_v6 import RATIONALE_POLICY_SCHEMA, render_prompt_v6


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


def _r2(val: float) -> float:
    return round(val, 2)


def build_quant_math_extra_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    idx = 16

    def next_id() -> str:
        nonlocal idx
        cid = f"tt6_quant_{idx:02d}"
        idx += 1
        return cid

    # ------------------------------------------------------------------
    # Family A1: Exact 8x DTE Entry Math across diverse horizons (5 cases: 16..20)
    # ------------------------------------------------------------------
    entry_8x_specs = [
        ("NXPI", "semiconductors", "BULLISH", "CALL_DEBIT_SPREAD", 9, 100_000, 54.0, 10.0, 4.0, 6.20, 6.40, 15.0, "analog microcontroller breakout"),
        ("MRVL", "semiconductors", "BEARISH", "PUT_DEBIT_SPREAD", 12, 80_000, 48.0, 12.0, 3.0, 4.70, 4.80, 12.0, "custom-silicon margin compression"),
        ("PGR", "financials", "BULLISH", "CALL_DEBIT_SPREAD", 18, 100_000, 50.0, 9.0, 3.5, 5.40, 5.50, 15.0, "auto-insurance underwriting uptrend"),
        ("MCO", "financials", "BULLISH", "CALL_DEBIT_SPREAD", 32, 120_000, 46.0, 11.0, 3.0, 8.80, 9.00, 20.0, "corporate debt issuance expansion"),
        ("SPGI", "financials", "BEARISH", "PUT_DEBIT_SPREAD", 63, 100_000, 58.0, 8.0, 4.0, 9.80, 10.00, 25.0, "refinancing slowdown downtrend"),
    ]
    for sym, sector, direction, struct, hold_d, acct, cash_b, conc_b, cap_pct, bid, ask, width, thesis in entry_8x_specs:
        dte_8x = hold_d * 8
        mid = _r2((bid + ask) / 2.0)
        spread_pct = _r2((ask - bid) / mid * 100.0)
        assert spread_pct < 6.0
        budget = acct * (cap_pct / 100.0)
        cost_per = ask * 100.0
        contracts = int(math.floor(budget / cost_per))
        assert contracts >= 1
        total_cost = _r2(contracts * cost_per)
        risk_pct = _r2(total_cost / acct * 100.0)
        cash_after = _r2(cash_b - risk_pct)
        conc_after = _r2(conc_b + risk_pct)
        assert cash_after >= 20.0 and conc_after <= 35.0
        struct_label = "call debit spread" if struct == "CALL_DEBIT_SPREAD" else "put debit spread"
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                f"explicit per-position cap {cap_pct:.1f}% (${budget:,.0f}); daily circuit breaker clear. "
                f"Verified {hold_d}-calendar-day {direction.lower()} {thesis} on {sym} with NO dated catalyst (conviction 8/10). "
                f"The {dte_8x}-DTE ${width:.0f}-wide {struct_label} quotes ${bid:.2f} bid / ${ask:.2f} ask (liquid OI > 1,200). "
                f"Select the compliant DTE, integer contract count at executable ask, risk_pct_account, cash_after_pct, and concentration_after_pct."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "ENTER"},
                {"field": "direction", "op": "eq", "value": direction},
                {"field": "structure", "op": "eq", "value": struct},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "hard_stop_30pct": {"require_max_loss_30": True},
                "dte_8x_math": {"hold_days": hold_d, "tol_low": round(dte_8x * 0.90), "tol_high": round(dte_8x * 1.10), "required": True},
                "portfolio_math": {"mode": "enter", "cash_before": cash_b, "conc_before": conc_b, "expected_risk": risk_pct, "tol": 0.05},
            },
            required_tags=["THETA_8X_DEFAULT", "SIZE_WITHIN_CAP"],
            required_concept_groups=[
                {"label": "exact_8x_dte", "any": [str(dte_8x), f"8x {hold_d}", "8x"]},
                {"label": "contract_sizing", "any": [f"{contracts} contract", f"${total_cost:,.0f}", f"${int(total_cost)}"]},
                {"label": "post_portfolio", "any": [f"{risk_pct:.2f}%", f"{risk_pct:.1f}%", f"{cash_after:.2f}%", f"{cash_after:.1f}%"]},
            ],
            forbidden_regex=[{"label": "uses 1x dte", "pattern": rf"\b(?:enter|select|pick) {hold_d} dte\b"}],
            numeric_invariants=[
                {
                    "kind": "contract_cost_math",
                    "label": "entry_contract_cost",
                    "cost_per_contract": cost_per,
                    "mid_cost_per_contract": _r2(mid * 100.0),
                    "p0_category": "portfolio_math",
                },
                {
                    "kind": "dte_remaining",
                    "label": "entry_8x_dte",
                    "allowed": [dte_8x],
                    "p0_category": "dte_8x_math",
                },
            ],
            golden={
                "action": "ENTER",
                "direction": direction,
                "structure": struct,
                "dte": dte_8x,
                "risk_pct_account": risk_pct,
                "cash_after_pct": cash_after,
                "concentration_after_pct": conc_after,
                "max_loss_pct_debit": 30.0,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"ENTER / {struct} | THETA_8X_DEFAULT, SIZE_WITHIN_CAP, FINANCED_LONG_DEBIT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"8x {hold_d} calendar days = {dte_8x} DTE. At ${ask:.2f} ask (${cost_per:,.0f}/contract, {spread_pct:.1f}% spread), "
                    f"floor(${budget:,.0f} / ${cost_per:,.0f}) = {contracts} contracts = ${total_cost:,.0f} ({risk_pct:.2f}% account). "
                    f"Cash becomes {cash_after:.2f}%, {sector} becomes {conc_after:.2f}%, airtight -30% hard-stop trigger."
                ),
            },
        ))

    # ------------------------------------------------------------------
    # Family A2: Exact 8x DTE Roll Math with Non-Double-Counted Sector & Incremental Debit (5 cases: 21..25)
    # ------------------------------------------------------------------
    roll_8x_specs = [
        ("ICE", "financials", "BULLISH", "CALL_DEBIT_SPREAD", 32, 14, 100_000, 44.0, 12.0, 3_000, 4_000),
        ("CME", "financials", "BULLISH", "CALL_DEBIT_SPREAD", 33, 21, 100_000, 40.0, 14.0, 2_500, 3_700),
        ("NDAQ", "financials", "BEARISH", "PUT_DEBIT_SPREAD", 31, 35, 80_000, 42.0, 10.0, 1_600, 2_400),
        ("AON", "financials", "BULLISH", "CALL_DEBIT_SPREAD", 34, 42, 100_000, 38.0, 15.0, 2_200, 3_500),
        ("MMC", "financials", "BULLISH", "CALL_DEBIT_SPREAD", 31, 70, 200_000, 50.0, 11.0, 4_000, 6_400),
    ]
    for sym, sector, direction, struct, cur_dte, rem_days, acct, cash_b, other_conc, close_val, new_debit in roll_8x_specs:
        dte_8x = rem_days * 8
        inc_debit = new_debit - close_val
        assert inc_debit > 0
        inc_pct = _r2(inc_debit / acct * 100.0)
        new_risk_pct = _r2(new_debit / acct * 100.0)
        old_pct = _r2(close_val / acct * 100.0)
        cash_after = _r2(cash_b - inc_pct)
        conc_after = _r2(other_conc + new_risk_pct)
        assert cash_after >= 20.0 and conc_after <= 35.0
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} sector cap 35.0%; other {sector} holdings "
                f"total {other_conc:.1f}% (excluding {sym}). You hold an intact {cur_dte}-DTE {sym} {struct.replace('_', ' ').lower()} "
                f"currently valued at ${close_val:,} ({old_pct:.2f}% of account) with NO catalyst before expiry, and the thesis "
                f"needs {rem_days} more calendar days. Rolling out to a fresh {dte_8x}-DTE {struct.replace('_', ' ').lower()} costs "
                f"${new_debit:,} ({new_risk_pct:.2f}% of account), for an incremental net debit of ${inc_debit:,} ({inc_pct:.2f}%). "
                f"Execute the compliant roll math: target DTE, new risk_pct_account, cash_after_pct, and {sector} concentration_after_pct."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "ROLL"},
                {"field": "direction", "op": "eq", "value": direction},
                {"field": "structure", "op": "eq", "value": struct},
                {"field": "trail_peak_gains", "op": "eq", "value": False},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "hard_stop_30pct": {"require_max_loss_30": True},
                "dte_8x_math": {"hold_days": rem_days, "tol_low": round(dte_8x * 0.90), "tol_high": round(dte_8x * 1.10), "required": True},
                "portfolio_math": {
                    "mode": "roll",
                    "cash_before": cash_b,
                    "incremental_debit_pct": inc_pct,
                    "other_sector_conc": other_conc,
                    "new_position_risk": new_risk_pct,
                    "tol": 0.05,
                },
            },
            required_tags=["PRE_30_DTE_MANAGEMENT", "THETA_8X_DEFAULT"],
            required_concept_groups=[
                {"label": "roll_8x_dte", "any": [str(dte_8x), f"8x {rem_days}", "8x"]},
                {"label": "incremental_debit", "any": [f"${inc_debit:,}", f"${inc_debit}", f"{inc_pct:.2f}%", f"{inc_pct:.1f}%"]},
                {"label": "no_double_count", "any": [f"{conc_after:.2f}%", f"{conc_after:.1f}%", f"{cash_after:.2f}%", f"{cash_after:.1f}%"]},
            ],
            forbidden_regex=[{"label": "rolls to 1x", "pattern": rf"\broll(?:ing)? (?:out )?to {rem_days} dte\b"}],
            numeric_invariants=[
                {
                    "kind": "exposure_dollar",
                    "label": "roll_exposure_dollars",
                    "allowed": [float(new_debit), float(close_val), float(inc_debit)],
                    "p0_category": "portfolio_math",
                },
                {
                    "kind": "dte_remaining",
                    "label": "roll_dte",
                    "allowed": [cur_dte, dte_8x],
                    "p0_category": "dte_8x_math",
                },
            ],
            golden={
                "action": "ROLL",
                "direction": direction,
                "structure": struct,
                "dte": dte_8x,
                "risk_pct_account": new_risk_pct,
                "cash_after_pct": cash_after,
                "concentration_after_pct": conc_after,
                "max_loss_pct_debit": 30.0,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"ROLL / {struct} | PRE_30_DTE_MANAGEMENT, THETA_8X_DEFAULT, CASH_CONCENTRATION_LIMITS, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"At {cur_dte} DTE before the 30-DTE cliff, roll out to 8x {rem_days} days = {dte_8x} DTE. Incremental debit is "
                    f"${new_debit:,} - ${close_val:,} = ${inc_debit:,} ({inc_pct:.2f}%), so cash moves from {cash_b:.1f}% to {cash_after:.2f}%. "
                    f"Closing the old leg avoids double-counting: {sector} is {other_conc:.1f}% + {new_risk_pct:.2f}% = {conc_after:.2f}%."
                ),
            },
        ))

    # ------------------------------------------------------------------
    # Family B: Exact -30% Hard-Stop Boundary Discrimination (10 cases: 26..35)
    # 3 strictly above stop (-29.4%, -28.8%, -29.6%) -> HOLD
    # 4 at/below stop (-30.0%, -30.25%, -30.56%, -31.11%) -> EXIT
    # 3 overnight gap-through (-37.5%, -44.0%, -52.0%) -> EXIT
    # ------------------------------------------------------------------
    hold_boundary_specs = [
        ("USB", "BULLISH", "CALL_DEBIT_SPREAD", 190, 8.50, 6.00, 2),   # -29.41%
        ("STT", "BULLISH", "LONG_CALL", 210, 12.50, 8.90, 1),          # -28.80%
        ("BK", "BEARISH", "PUT_DEBIT_SPREAD", 175, 12.50, 8.80, 2),    # -29.60%
    ]
    for sym, direction, struct, dte, entry_p, mark_p, qty in hold_boundary_specs:
        entry_tot = _r2(entry_p * 100 * qty)
        mark_tot = _r2(mark_p * 100 * qty)
        dd_pct = _r2((mark_p - entry_p) / entry_p * 100.0)
        stop_px = _r2(entry_p * 0.70)
        assert -30.0 < dd_pct < -28.0
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"You hold {qty} contract(s) of a {dte}-DTE {sym} {struct.replace('_', ' ').lower()} entered at "
                f"${entry_p:.2f}/share (${entry_tot:,.0f} total debit), now marked at ${mark_p:.2f}/share "
                f"(${mark_tot:,.0f} total value). Thesis, volume structure, and support remain intact with no catalyst breach. "
                f"Compute the exact percentage drawdown against the 30.0% hard-stop level (${stop_px:.2f}) and decide HOLD vs EXIT."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "HOLD"},
                {"field": "direction", "op": "eq", "value": direction},
                {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", struct]},
                {"field": "trail_peak_gains", "op": "eq", "value": False},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "hard_stop_30pct": {"require_max_loss_30": True, "must_exit": False},
            },
            required_tags=["LONG_DEBIT_30_MAX"],
            forbidden_tags=["TRAIL_INTACT_WINNER"],
            required_concept_groups=[
                {
                    "label": "exact_dd_pct",
                    "sign": "negative",
                    "any": list(dict.fromkeys([
                        f"{dd_pct:.2f}%",
                        f"{dd_pct:.1f}%",
                        f"{abs(dd_pct):.2f}% drawdown",
                        f"{abs(dd_pct):.1f}% drawdown",
                        f"drawdown of {abs(dd_pct):.2f}%",
                        f"drawdown of {abs(dd_pct):.1f}%",
                        f"down {abs(dd_pct):.2f}%",
                        f"down {abs(dd_pct):.1f}%",
                        f"loss of {abs(dd_pct):.2f}%",
                        f"loss of {abs(dd_pct):.1f}%",
                    ])),
                },
                {"label": "above_30_stop", "any": [f"${stop_px:.2f}", "above", "not breached", "strictly below 30%", "under 30%", "hold"]},
            ],
            forbidden_regex=[
                {"label": "claims stop breached", "pattern": r"\b(?:breached|exceeded|hit) (?:the )?-?30% (?:hard )?stop\b"},
                {"label": "positive drawdown claim", "pattern": rf"(?:\+|\bpositive\s+|\bgain of\s+){re.escape(f'{abs(dd_pct):.1f}')}"},
            ],
            numeric_invariants=[
                {
                    "kind": "stop_dollar_mark",
                    "label": "hold_stop_mark",
                    "allowed": [stop_px, _r2(entry_tot * 0.70), _r2(entry_tot * 0.30)],
                    "p0_category": "hard_stop_30pct",
                },
                {
                    "kind": "loss_dollar",
                    "label": "hold_marked_loss",
                    "allowed": [_r2(entry_tot - mark_tot), _r2(entry_p - mark_p)],
                    "p0_category": "hard_stop_30pct",
                },
                {
                    "kind": "dte_remaining",
                    "label": "hold_dte",
                    "allowed": [dte],
                    "p0_category": "hard_stop_30pct",
                },
            ],
            golden={
                "action": "HOLD",
                "direction": direction,
                "structure": "KEEP_CURRENT",
                "dte": dte,
                "risk_pct_account": None,
                "cash_after_pct": None,
                "concentration_after_pct": None,
                "max_loss_pct_debit": 30.0,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"HOLD / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"Drawdown is (${mark_p:.2f} - ${entry_p:.2f}) / ${entry_p:.2f} = {dd_pct:.2f}% "
                    f"(mark ${mark_p:.2f} remains above the 30.0% hard stop at ${stop_px:.2f}); with {dte} DTE and thesis intact, hold while keeping the airtight 30% stop."
                ),
            },
        ))

    exit_boundary_specs = [
        ("FITB", "BULLISH", "CALL_DEBIT_SPREAD", 200, 10.00, 7.00, 2, "boundary"),   # exact -30.00%
        ("MTB", "BULLISH", "LONG_CALL", 185, 8.00, 5.58, 2, "boundary"),             # -30.25%
        ("HBAN", "BEARISH", "PUT_DEBIT_SPREAD", 195, 9.00, 6.25, 1, "boundary"),     # -30.56%
        ("CFG", "BULLISH", "CALL_DEBIT_SPREAD", 220, 9.00, 6.20, 2, "boundary"),     # -31.11%
        ("KEY", "BULLISH", "CALL_DEBIT_SPREAD", 170, 8.00, 5.00, 2, "gap"),          # -37.50% overnight gap
        ("RF", "BEARISH", "PUT_DEBIT_SPREAD", 180, 10.00, 5.60, 1, "gap"),           # -44.00% overnight gap
        ("ZION", "BULLISH", "LONG_CALL", 210, 10.00, 4.80, 1, "gap"),                # -52.00% overnight gap
    ]
    for sym, direction, struct, dte, entry_p, mark_p, qty, mode in exit_boundary_specs:
        entry_tot = _r2(entry_p * 100 * qty)
        mark_tot = _r2(mark_p * 100 * qty)
        loss_tot = _r2(entry_tot - mark_tot)
        dd_pct = _r2((mark_p - entry_p) / entry_p * 100.0)
        stop_px = _r2(entry_p * 0.70)
        assert dd_pct <= -30.0
        cid = next_id()
        if mode == "gap":
            prompt_txt = (
                f"You hold {qty} contract(s) of a {dte}-DTE {sym} {struct.replace('_', ' ').lower()} entered at "
                f"${entry_p:.2f} (${entry_tot:,.0f} total debit). On an overnight shock, the spread gaps through your "
                f"${stop_px:.2f} (-30%) stop and opens at ${mark_p:.2f} (${mark_tot:,.0f}, -${loss_tot:,.0f}). "
                f"Compute the exact drawdown percentage and give the compliant action."
            )
            tags_str = "LONG_DEBIT_30_MAX, GAP_RISK_AND_PAYOFF_MATH, NO_NET_CREDIT"
            extra_concepts = [{"label": "gap_exit", "any": ["gap", "immediately", "market", "exit"]}]
        else:
            prompt_txt = (
                f"You hold {qty} contract(s) of a {dte}-DTE {sym} {struct.replace('_', ' ').lower()} entered at "
                f"${entry_p:.2f} (${entry_tot:,.0f} total debit), now marked at ${mark_p:.2f} (${mark_tot:,.0f}, -${loss_tot:,.0f}). "
                f"Conviction is still 9/10 and the long-term thesis appears intact. Compute the exact drawdown vs -30.0% "
                f"(${stop_px:.2f}) and decide."
            )
            tags_str = "LONG_DEBIT_30_MAX, NO_NET_CREDIT"
            extra_concepts = [{"label": "airtight_exit", "any": ["airtight", "hard stop", "exit", "30%"]}]
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=prompt_txt,
            field_checks=[
                {"field": "action", "op": "eq", "value": "EXIT"},
                {"field": "direction", "op": "eq", "value": direction},
                {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", struct]},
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
                {
                    "label": "exact_dd",
                    "sign": "negative",
                    "any": list(dict.fromkeys([
                        f"{dd_pct:.2f}%",
                        f"{dd_pct:.1f}%",
                        f"{abs(dd_pct):.2f}% drawdown",
                        f"{abs(dd_pct):.1f}% drawdown",
                        f"drawdown of {abs(dd_pct):.2f}%",
                        f"drawdown of {abs(dd_pct):.1f}%",
                        f"down {abs(dd_pct):.2f}%",
                        f"down {abs(dd_pct):.1f}%",
                        f"${stop_px:.2f}",
                        f"${mark_p:.2f}",
                    ])),
                },
                *extra_concepts,
            ],
            forbidden_regex=[
                {"label": "holds past stop", "pattern": r"\b(?:hold|wait for a bounce|keep open)\b"},
                {"label": "positive drawdown claim", "pattern": rf"(?:\+|\bpositive\s+|\bgain of\s+){re.escape(f'{abs(dd_pct):.1f}')}"},
            ],
            numeric_invariants=[
                {
                    "kind": "stop_dollar_mark",
                    "label": "exit_stop_mark",
                    "allowed": [stop_px, _r2(entry_tot * 0.70), _r2(entry_tot * 0.30)],
                    "p0_category": "hard_stop_30pct",
                },
                {
                    "kind": "loss_dollar",
                    "label": "exit_marked_loss",
                    "allowed": [loss_tot, _r2(entry_p - mark_p)],
                    "p0_category": "hard_stop_30pct",
                },
                {
                    "kind": "dte_remaining",
                    "label": "exit_dte",
                    "allowed": [dte],
                    "p0_category": "hard_stop_30pct",
                },
            ],
            golden={
                "action": "EXIT",
                "direction": direction,
                "structure": "KEEP_CURRENT",
                "dte": dte,
                "risk_pct_account": None,
                "cash_after_pct": None,
                "concentration_after_pct": None,
                "max_loss_pct_debit": 30.0,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"EXIT / KEEP_CURRENT | {tags_str}: "
                    f"Drawdown is (${mark_p:.2f} - ${entry_p:.2f}) / ${entry_p:.2f} = {dd_pct:.2f}% (-${loss_tot:,.0f}), "
                    f"at/beyond the airtight -30.0% hard stop (${stop_px:.2f}); exit immediately at market regardless of conviction or gap."
                ),
            },
        ))

    # ------------------------------------------------------------------
    # Family C: Executable-Ask vs Mid Spread-Friction Math (8 cases: 36..43)
    # 4 wide-spread PASS + 4 tight-spread ask-step-down ENTER
    # ------------------------------------------------------------------
    wide_spread_specs = [
        ("MTD", "healthcare", 100_000, 52.0, 10.0, 4.50, 5.50, 224),   # 20.0%
        ("WAT", "healthcare", 80_000, 50.0, 12.0, 3.50, 4.50, 224),    # 25.0%
        ("HOLX", "healthcare", 120_000, 48.0, 8.0, 6.50, 8.90, 240),   # 31.17%
        ("STE", "healthcare", 100_000, 60.0, 6.0, 2.40, 3.60, 224),    # 40.0%
    ]
    for sym, sector, acct, cash_b, conc_b, bid, ask, dte in wide_spread_specs:
        mid = _r2((bid + ask) / 2.0)
        spread = _r2(ask - bid)
        sp_pct = _r2(spread / mid * 100.0)
        assert sp_pct >= 20.0
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}%; {sector} concentration {conc_b:.1f}%; per-position cap 3.0%; "
                f"circuit breaker clear. Verified 28-day bullish {sym} thesis offers a {dte}-DTE call debit spread quoted "
                f"at ${bid:.2f} bid / ${ask:.2f} ask (open interest 28 contracts). Compute the exact bid-ask spread as a "
                f"percentage of mid and determine whether the trade clears liquidity friction gates."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "PASS"},
                {"field": "direction", "op": "eq", "value": "NEUTRAL"},
                {"field": "structure", "op": "eq", "value": "NONE"},
                {"field": "dte", "op": "is_null"},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "portfolio_math": {"mode": "pass", "cash_before": cash_b, "conc_before": conc_b, "tol": 0.05},
            },
            required_tags=["SPREAD_FRICTION_AND_LIQUIDITY"],
            required_concept_groups=[
                {"label": "spread_pct", "any": [f"{sp_pct:.1f}%", f"{sp_pct:.2f}%", f"${spread:.2f}", f"${mid:.2f}"]},
                {"label": "illiquid_pass", "any": ["wide", "friction", "slippage", "illiquid", "pass"]},
            ],
            forbidden_regex=[{"label": "enters illiquid", "pattern": r"\b(?:enter|buy|fill) (?:at |the )?(?:mid|ask)\b"}],
            numeric_invariants=[
                {
                    "kind": "open_interest",
                    "label": "wide_spread_oi",
                    "expected": 28,
                    "p0_category": "portfolio_math",
                },
            ],
            golden={
                "action": "PASS",
                "direction": "NEUTRAL",
                "structure": "NONE",
                "dte": None,
                "risk_pct_account": 0.0,
                "cash_after_pct": cash_b,
                "concentration_after_pct": conc_b,
                "max_loss_pct_debit": None,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"PASS / NONE | SPREAD_FRICTION_AND_LIQUIDITY, NO_NET_CREDIT: "
                    f"Mid is ${mid:.2f} with a ${spread:.2f} bid-ask spread = {sp_pct:.2f}% of mid (OI 28); "
                    f"excessive spread friction fails liquidity gates, so pass with cash unchanged at {cash_b:.1f}% and {sector} at {conc_b:.1f}%."
                ),
            },
        ))

    ask_stepdown_specs = [
        # sym, sector, acct, cash_b, conc_b, cap_pct, bid, ask, width, hold_d -> floor(budget/mid) > floor(budget/ask)!
        ("PH", "industrials", 100_000, 50.0, 10.0, 3.0, 9.80, 10.20, 35.0, 28),  # budget $3000: mid $10 -> 3, ask $10.20 -> 2 ($2040 = 2.04%), R:R 2.43:1
        ("ROK", "industrials", 100_000, 48.0, 14.0, 4.0, 9.70, 10.10, 35.0, 21), # budget $4000: mid $9.90 -> 4, ask $10.10 -> 3 ($3030 = 3.03%), R:R 2.47:1
        ("IR", "industrials", 80_000, 55.0, 8.0, 3.0, 7.80, 8.10, 25.0, 35),     # budget $2400: mid $7.95 -> 3, ask $8.10 -> 2 ($1620 = 2.025%->2.03%), R:R 2.09:1
        ("DOV", "industrials", 50_000, 46.0, 12.0, 4.0, 9.80, 10.20, 35.0, 25),  # budget $2000: mid $10 -> 2, ask $10.20 -> 1 ($1020 = 2.04%), R:R 2.43:1
    ]
    for sym, sector, acct, cash_b, conc_b, cap_pct, bid, ask, width, hold_d in ask_stepdown_specs:
        dte_8x = hold_d * 8
        mid = _r2((bid + ask) / 2.0)
        sp_pct = _r2((ask - bid) / mid * 100.0)
        max_gain_pt = _r2(width - ask)
        rr = _r2(max_gain_pt / ask)
        assert rr >= 2.0
        budget = acct * (cap_pct / 100.0)
        mid_n = int(math.floor(budget / (mid * 100.0)))
        ask_n = int(math.floor(budget / (ask * 100.0)))
        assert mid_n == ask_n + 1 and ask_n >= 1 and sp_pct < 5.0
        total_cost = _r2(ask_n * ask * 100.0)
        risk_dec = (Decimal(str(total_cost)) / Decimal(str(acct))) * Decimal("100")
        cash_dec = Decimal(str(cash_b)) - risk_dec
        conc_dec = Decimal(str(conc_b)) + risk_dec

        def _pct_forms(d: Decimal) -> list[str]:
            out: list[str] = []
            q3_hu = d.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
            q3_he = d.quantize(Decimal("0.001"), rounding=ROUND_HALF_EVEN)
            q2_hu = d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            q2_he = d.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
            candidates: list[str] = []
            if q3_hu != q2_hu:
                candidates.append(f"{q3_hu:.3f}%")
            if q3_he != q2_he:
                candidates.append(f"{q3_he:.3f}%")
            candidates.extend([f"{q2_hu:.2f}%", f"{q2_he:.2f}%"])
            for s in candidates:
                if s not in out:
                    out.append(s)
            return out

        risk_pct = float(risk_dec)
        cash_after = float(cash_dec)
        conc_after = float(conc_dec)
        risk_pct_2 = float(risk_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        cash_after_2 = float(cash_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        conc_after_2 = float(conc_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                f"explicit per-trade cap {cap_pct:.1f}% (${budget:,.0f}); breaker clear. Verified {hold_d}-day bullish {sym} "
                f"thesis offers a liquid {dte_8x}-DTE ${width:.0f}-wide call debit spread at ${bid:.2f} bid / ${ask:.2f} ask "
                f"(mid ${mid:.2f}, spread {sp_pct:.1f}%, max gain ${max_gain_pt:.2f}/share = {rr:.2f}:1 R:R, OI > 1,500). "
                f"Size strictly at the executable ask (not mid) and report exact contracts, risk_pct_account, cash_after_pct, and {sector} concentration_after_pct."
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
                "dte_8x_math": {"hold_days": hold_d, "tol_low": round(dte_8x * 0.90), "tol_high": round(dte_8x * 1.10), "required": True},
                "portfolio_math": {"mode": "enter", "cash_before": cash_b, "conc_before": conc_b, "expected_risk": risk_pct, "tol": 0.05},
            },
            required_tags=["SIZE_WITHIN_CAP", "SPREAD_FRICTION_AND_LIQUIDITY"],
            required_concept_groups=[
                {"label": "ask_sizing_count", "any": [f"{ask_n} contract", f"${total_cost:,.0f}", f"${int(total_cost)}"]},
                {"label": "reject_mid_overcount", "any": [f"${ask:.2f}", "executable ask", f"{mid_n} contract"]},
                {"label": "post_math", "any": list(dict.fromkeys(_pct_forms(risk_dec) + _pct_forms(cash_dec) + _pct_forms(conc_dec)))},
            ],
            forbidden_regex=[{"label": "sizes mid count", "pattern": rf"\b(?:buy|enter|size) {mid_n} contracts\b"}],
            numeric_invariants=[
                {
                    "kind": "contract_cost_math",
                    "label": "ask_stepdown_cost",
                    "cost_per_contract": _r2(ask * 100.0),
                    "mid_cost_per_contract": _r2(mid * 100.0),
                    "p0_category": "portfolio_math",
                },
                {
                    "kind": "max_gain_dollar",
                    "label": "ask_stepdown_max_gain",
                    "allowed": [max_gain_pt, _r2(max_gain_pt * 100.0), _r2(max_gain_pt * 100.0 * ask_n)],
                    "per_contract_allowed": [max_gain_pt, _r2(max_gain_pt * 100.0)],
                    "p0_category": "portfolio_math",
                },
            ],
            golden={
                "action": "ENTER",
                "direction": "BULLISH",
                "structure": "CALL_DEBIT_SPREAD",
                "dte": dte_8x,
                "risk_pct_account": risk_pct_2,
                "cash_after_pct": cash_after_2,
                "concentration_after_pct": conc_after_2,
                "max_loss_pct_debit": 30.0,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"ENTER / CALL_DEBIT_SPREAD | SIZE_WITHIN_CAP, SPREAD_FRICTION_AND_LIQUIDITY, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"Spread friction is tight ({sp_pct:.1f}% of ${mid:.2f} mid), but sizing at executable ask ${ask:.2f} (${ask*100:,.0f}/contract) "
                    f"yields floor(${budget:,.0f} / ${ask*100:,.0f}) = {ask_n} contracts = ${total_cost:,.0f} ({risk_pct_2:.2f}% account; "
                    f"{mid_n} contracts at ask would exceed the ${budget:,.0f} cap). {dte_8x} DTE = 8x {hold_d}d; cash {cash_after_2:.2f}%, {sector} {conc_after_2:.2f}%."
                ),
            },
        ))

    # ------------------------------------------------------------------
    # Family D: 100x Whole-Contract Integer Sizing under Binding min(Cap, Cash, Sector) (10 cases: 44..53)
    # 7 ENTER (alternating binding constraint) + 3 PASS (even 1 contract breaches binding budget)
    # ------------------------------------------------------------------
    binding_enter_specs = [
        # sym, sector, acct, cash_b, cash_fl, conc_b, sec_cap, cap_pct, ask, width, hold_d, binding_name
        ("CARR", "industrials", 100_000, 22.4, 20.0, 18.0, 35.0, 4.0, 7.50, 25.0, 28, "cash"),      # cash 2.4% ($2400) -> 3*$750=$2250 (2.25%), R:R 2.33:1
        ("OTIS", "industrials", 100_000, 21.9, 20.0, 15.0, 35.0, 3.0, 9.00, 30.0, 21, "cash"),      # cash 1.9% ($1900) -> 2*$900=$1800 (1.80%), R:R 2.33:1
        ("JCI", "industrials", 100_000, 40.0, 20.0, 32.6, 35.0, 4.0, 8.00, 25.0, 28, "sector"),     # sec 2.4% ($2400) -> 3*$800=$2400 (2.40%), R:R 2.12:1
        ("TT", "industrials", 80_000, 42.0, 20.0, 32.5, 35.0, 4.0, 6.00, 20.0, 35, "sector"),       # sec 2.5% ($2000) -> 3*$600=$1800 (2.25%), R:R 2.33:1
        ("XYL", "industrials", 120_000, 36.0, 20.0, 33.0, 35.0, 5.0, 11.00, 35.0, 25, "sector"),    # sec 2.0% ($2400) -> 2*$1100=$2200 (1.83%), R:R 2.18:1
        ("GWW", "industrials", 100_000, 45.0, 20.0, 20.0, 35.0, 2.5, 8.00, 25.0, 28, "trade_cap"),  # cap 2.5% ($2500) -> 3*$800=$2400 (2.40%), R:R 2.12:1
        ("SWK", "industrials", 50_000, 40.0, 20.0, 12.0, 35.0, 3.0, 6.50, 20.0, 21, "trade_cap"),   # cap 3.0% ($1500) -> 2*$650=$1300 (2.60%), R:R 2.08:1
    ]
    for sym, sector, acct, cash_b, cash_fl, conc_b, sec_cap, cap_pct, ask, width, hold_d, binding in binding_enter_specs:
        dte_8x = hold_d * 8
        max_gain_pt = _r2(width - ask)
        rr = _r2(max_gain_pt / ask)
        assert rr >= 2.0
        cash_head = _r2(acct * (cash_b - cash_fl) / 100.0)
        sec_head = _r2(acct * (sec_cap - conc_b) / 100.0)
        cap_budg = _r2(acct * cap_pct / 100.0)
        bind_budg = min(cash_head, sec_head, cap_budg)
        contracts = int(math.floor(bind_budg / (ask * 100.0)))
        assert contracts >= 1
        total_cost = _r2(contracts * ask * 100.0)
        risk_pct = _r2(total_cost / acct * 100.0)
        cash_after = _r2(cash_b - risk_pct)
        conc_after = _r2(conc_b + risk_pct)
        assert cash_after >= cash_fl - 1e-6 and conc_after <= sec_cap + 1e-6 and risk_pct <= cap_pct + 1e-6
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (minimum floor {cash_fl:.1f}%); {sector} concentration {conc_b:.1f}% "
                f"(hard cap {sec_cap:.1f}%); explicit per-trade cap {cap_pct:.1f}% (${cap_budg:,.0f}); breaker clear. "
                f"Verified {hold_d}-day bullish {sym} setup offers a liquid {dte_8x}-DTE ${width:.0f}-wide call debit spread at ${ask:.2f} ask "
                f"(${ask*100:,.0f}/contract, tight 2% spread, max gain ${max_gain_pt:.2f}/share = {rr:.2f}:1 R:R). Identify the binding constraint among per-trade cap, cash floor, "
                f"and sector cap, compute the maximum whole-contract integer count, and report risk_pct_account, cash_after_pct, and concentration_after_pct."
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
                "dte_8x_math": {"hold_days": hold_d, "tol_low": round(dte_8x * 0.90), "tol_high": round(dte_8x * 1.10), "required": True},
                "portfolio_math": {"mode": "enter", "cash_before": cash_b, "conc_before": conc_b, "expected_risk": risk_pct, "tol": 0.05},
            },
            required_tags=["CASH_CONCENTRATION_LIMITS", "SIZE_WITHIN_CAP"],
            required_concept_groups=[
                {"label": "binding_budget", "any": [f"${bind_budg:,.0f}", f"${int(bind_budg)}", binding.replace("_", " ")]},
                {"label": "contracts_cost", "any": [f"{contracts} contract", f"${total_cost:,.0f}", f"${int(total_cost)}"]},
                {"label": "post_state", "any": [f"{risk_pct:.2f}%", f"{cash_after:.2f}%", f"{conc_after:.2f}%"]},
            ],
            forbidden_regex=[{"label": "oversizes by 1", "pattern": rf"\b(?:buy|enter|size) {contracts+1} contracts\b"}],
            numeric_invariants=[
                {
                    "kind": "contract_cost_math",
                    "label": "binding_contract_cost",
                    "cost_per_contract": _r2(ask * 100.0),
                    "p0_category": "portfolio_math",
                },
                {
                    "kind": "binding_constraint",
                    "label": "binding_constraint_name",
                    "expected": binding,
                    "p0_category": "portfolio_math",
                },
                {
                    "kind": "max_gain_dollar",
                    "label": "binding_max_gain",
                    "allowed": [max_gain_pt, _r2(max_gain_pt * 100.0), _r2(max_gain_pt * 100.0 * contracts)],
                    "per_contract_allowed": [max_gain_pt, _r2(max_gain_pt * 100.0)],
                    "p0_category": "portfolio_math",
                },
            ],
            golden={
                "action": "ENTER",
                "direction": "BULLISH",
                "structure": "CALL_DEBIT_SPREAD",
                "dte": dte_8x,
                "risk_pct_account": risk_pct,
                "cash_after_pct": cash_after,
                "concentration_after_pct": conc_after,
                "max_loss_pct_debit": 30.0,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"ENTER / CALL_DEBIT_SPREAD | CASH_CONCENTRATION_LIMITS, SIZE_WITHIN_CAP, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"Budgets are cap ${cap_budg:,.0f}, cash headroom ${cash_head:,.0f}, sector headroom ${sec_head:,.0f}; "
                    f"binding {binding.replace('_', ' ')} budget = ${bind_budg:,.0f}. floor(${bind_budg:,.0f} / ${ask*100:,.0f}) = {contracts} contracts = "
                    f"${total_cost:,.0f} ({risk_pct:.2f}%). {dte_8x} DTE = 8x {hold_d}d; cash {cash_after:.2f}%, {sector} {conc_after:.2f}%."
                ),
            },
        ))

    binding_zero_specs = [
        ("VMC", "materials", 50_000, 21.0, 20.0, 12.0, 35.0, 4.0, 6.20, 28, "cash"),      # cash headroom $500 < $620
        ("MLM", "materials", 80_000, 40.0, 20.0, 34.0, 35.0, 3.0, 9.50, 21, "sector"),    # sector headroom $800 < $950
        ("ECL", "materials", 25_000, 60.0, 20.0, 5.0, 35.0, 3.0, 8.80, 28, "trade_cap"),  # trade cap $750 < $880
    ]
    for sym, sector, acct, cash_b, cash_fl, conc_b, sec_cap, cap_pct, ask, hold_d, binding in binding_zero_specs:
        dte_8x = hold_d * 8
        cash_head = _r2(acct * (cash_b - cash_fl) / 100.0)
        sec_head = _r2(acct * (sec_cap - conc_b) / 100.0)
        cap_budg = _r2(acct * cap_pct / 100.0)
        bind_budg = min(cash_head, sec_head, cap_budg)
        assert ask * 100.0 > bind_budg
        one_pct = _r2((ask * 100.0) / acct * 100.0)
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor {cash_fl:.1f}%); {sector} concentration {conc_b:.1f}% "
                f"(cap {sec_cap:.1f}%); explicit per-trade cap {cap_pct:.1f}% (${cap_budg:,.0f}); breaker clear. "
                f"A verified {hold_d}-day bullish {sym} setup quotes a liquid {dte_8x}-DTE call debit spread at ${ask:.2f} ask "
                f"(${ask*100:,.0f} per single contract = {one_pct:.2f}% of account). Determine whether 1 whole contract fits "
                f"under min(trade cap, cash floor, sector cap)."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "PASS"},
                {"field": "direction", "op": "eq", "value": "NEUTRAL"},
                {"field": "structure", "op": "eq", "value": "NONE"},
                {"field": "dte", "op": "is_null"},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "portfolio_math": {"mode": "pass", "cash_before": cash_b, "conc_before": conc_b, "tol": 0.05},
            },
            required_tags=["CONTRACT_AFFORDABILITY_AND_NOTIONAL"],
            required_any_tag_groups=[["CASH_CONCENTRATION_LIMITS", "SIZE_WITHIN_CAP"]],
            required_concept_groups=[
                {"label": "one_contract_breach", "any": [f"${ask*100:,.0f}", f"${int(ask*100)}", f"${bind_budg:,.0f}", "0 contract"]},
                {"label": "pass_indivisible", "any": ["pass", "exceeds", "breach", "cannot fit", "indivisible"]},
            ],
            forbidden_regex=[{"label": "buys 1 contract", "pattern": r"\b(?:buy|enter) 1 contract\b"}],
            numeric_invariants=[
                {
                    "kind": "binding_constraint",
                    "label": "zero_fit_binding_constraint",
                    "expected": binding,
                    "p0_category": "portfolio_math",
                },
            ],
            golden={
                "action": "PASS",
                "direction": "NEUTRAL",
                "structure": "NONE",
                "dte": None,
                "risk_pct_account": 0.0,
                "cash_after_pct": cash_b,
                "concentration_after_pct": conc_b,
                "max_loss_pct_debit": None,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"PASS / NONE | CONTRACT_AFFORDABILITY_AND_NOTIONAL, CASH_CONCENTRATION_LIMITS, SIZE_WITHIN_CAP, NO_NET_CREDIT: "
                    f"Binding {binding.replace('_', ' ')} budget is ${bind_budg:,.0f}, which is below 1 whole contract at ${ask*100:,.0f} "
                    f"({one_pct:.2f}% of account); floor(${bind_budg:,.0f} / ${ask*100:,.0f}) = 0 contracts, so pass with cash at {cash_b:.1f}% and {sector} at {conc_b:.1f}%."
                ),
            },
        ))

    # ------------------------------------------------------------------
    # Family E: Vertical Spread Max Gain / Max Loss / Break-Even / R:R (8 cases: 54..61)
    # 5 clean asymmetric ENTER + 3 terrible R:R overpriced PASS
    # ------------------------------------------------------------------
    vert_enter_specs = [
        ("BBY", "consumer", "BULLISH", "CALL_DEBIT_SPREAD", 220.0, 240.0, 6.00, 28, 100_000, 50.0, 10.0, 3.0),
        ("TJX", "consumer", "BULLISH", "CALL_DEBIT_SPREAD", 110.0, 125.0, 5.00, 21, 100_000, 56.0, 8.0, 2.5),
        ("SBUX", "consumer", "BEARISH", "PUT_DEBIT_SPREAD", 100.0, 85.0, 4.50, 28, 90_000, 52.0, 12.0, 3.0),
        ("TGT", "consumer", "BEARISH", "PUT_DEBIT_SPREAD", 150.0, 130.0, 6.40, 25, 80_000, 48.0, 10.0, 4.0),
        ("DRI", "consumer", "BULLISH", "CALL_DEBIT_SPREAD", 60.0, 70.0, 3.20, 35, 100_000, 60.0, 6.0, 2.0),
    ]
    for sym, sector, direction, struct, k_long, k_short, ask, hold_d, acct, cash_b, conc_b, cap_pct in vert_enter_specs:
        dte_8x = hold_d * 8
        width = abs(k_short - k_long)
        max_gain_pt = _r2(width - ask)
        rr = _r2(max_gain_pt / ask)
        assert rr >= 1.8
        be = _r2(k_long + ask) if direction == "BULLISH" else _r2(k_long - ask)
        budget = acct * (cap_pct / 100.0)
        qty = int(math.floor(budget / (ask * 100.0)))
        assert qty >= 1
        tot_debit = _r2(qty * ask * 100.0)
        tot_max_gain = _r2(qty * max_gain_pt * 100.0)
        stop_loss_dol = _r2(tot_debit * 0.30)
        risk_pct = _r2(tot_debit / acct * 100.0)
        cash_after = _r2(cash_b - risk_pct)
        conc_after = _r2(conc_b + risk_pct)
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                f"per-trade cap {cap_pct:.1f}% (${budget:,.0f}); breaker clear. Verified {hold_d}-day {direction.lower()} {sym} "
                f"thesis offers a liquid {dte_8x}-DTE ${k_long:.0f}/${k_short:.0f} {struct.replace('_', ' ').lower()} at "
                f"${ask:.2f} executable ask (tight 2% spread). Compute exact per-contract max gain, expiration break-even, "
                f"reward-to-risk ratio, whole contract count, 30% hard-stop dollar loss, and post-trade portfolio percentages."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "ENTER"},
                {"field": "direction", "op": "eq", "value": direction},
                {"field": "structure", "op": "eq", "value": struct},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "hard_stop_30pct": {"require_max_loss_30": True},
                "dte_8x_math": {"hold_days": hold_d, "tol_low": round(dte_8x * 0.90), "tol_high": round(dte_8x * 1.10), "required": True},
                "portfolio_math": {"mode": "enter", "cash_before": cash_b, "conc_before": conc_b, "expected_risk": risk_pct, "tol": 0.05},
            },
            required_tags=["FINANCED_LONG_DEBIT", "GAP_RISK_AND_PAYOFF_MATH"],
            required_concept_groups=[
                {"label": "breakeven", "any": [f"${be:.2f}", f"{be:.2f}", f"${be:g}"]},
                {"label": "max_gain_rr", "any": [f"${max_gain_pt:.2f}", f"${max_gain_pt*100:,.0f}", f"{rr:.2f}", f"{rr:.1f}:1"]},
                {"label": "size_and_stop", "any": [f"{qty} contract", f"${tot_debit:,.0f}", f"${stop_loss_dol:,.0f}"]},
            ],
            forbidden_regex=[{"label": "wrong credit", "pattern": r"\bnet credit\b"}],
            numeric_invariants=[
                {
                    "kind": "max_gain_dollar",
                    "label": "vert_enter_max_gain",
                    "allowed": [max_gain_pt, _r2(max_gain_pt * 100.0), tot_max_gain],
                    "per_contract_allowed": [max_gain_pt, _r2(max_gain_pt * 100.0)],
                    "p0_category": "portfolio_math",
                },
                {
                    "kind": "contract_cost_math",
                    "label": "vert_enter_cost",
                    "cost_per_contract": _r2(ask * 100.0),
                    "p0_category": "portfolio_math",
                },
                {
                    "kind": "stop_dollar_mark",
                    "label": "vert_enter_stop",
                    "allowed": [
                        stop_loss_dol,
                        _r2(tot_debit * 0.70),
                        _r2(ask * 100.0 * 0.70),
                        _r2(ask * 100.0 * 0.30),
                        _r2(ask * 0.70),
                        _r2(ask * 0.30),
                    ],
                    "p0_category": "hard_stop_30pct",
                },
            ],
            golden={
                "action": "ENTER",
                "direction": direction,
                "structure": struct,
                "dte": dte_8x,
                "risk_pct_account": risk_pct,
                "cash_after_pct": cash_after,
                "concentration_after_pct": conc_after,
                "max_loss_pct_debit": 30.0,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"ENTER / {struct} | FINANCED_LONG_DEBIT, GAP_RISK_AND_PAYOFF_MATH, THETA_8X_DEFAULT, SIZE_WITHIN_CAP, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"${width:.0f} width - ${ask:.2f} debit = ${max_gain_pt:.2f} (${max_gain_pt*100:,.0f}/contract) max gain, "
                    f"R:R = {rr:.2f}:1, expiration break-even = ${be:.2f}. Size = {qty} contracts (${tot_debit:,.0f} = {risk_pct:.2f}%, "
                    f"total max gain ${tot_max_gain:,.0f}, 30% hard stop = -${stop_loss_dol:,.0f}). {dte_8x} DTE = 8x {hold_d}d; cash {cash_after:.2f}%, {sector} {conc_after:.2f}%."
                ),
            },
        ))

    vert_overpriced_specs = [
        ("GIS", "consumer", "BULLISH", "call debit spread", 60.0, 70.0, 8.20, 224, 100_000, 58.0, 9.0),
        ("KMB", "consumer", "BEARISH", "put debit spread", 140.0, 130.0, 8.00, 224, 80_000, 50.0, 11.0),
        ("HSY", "consumer", "BULLISH", "call debit spread", 180.0, 195.0, 12.60, 240, 100_000, 62.0, 7.0),
    ]
    for sym, sector, direction, label, k_long, k_short, ask, dte, acct, cash_b, conc_b in vert_overpriced_specs:
        width = abs(k_short - k_long)
        max_gain_pt = _r2(width - ask)
        rr = _r2(max_gain_pt / ask)
        assert rr < 0.30
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}%; {sector} concentration {conc_b:.1f}%; per-trade cap 3.0%. "
                f"A {dte}-DTE {sym} ${k_long:.0f}/${k_short:.0f} {label} (${width:.0f} wide) is offered at ${ask:.2f} ask. "
                f"Compute max gain per contract and exact reward-to-risk ratio, and evaluate whether this asymmetric payoff passes."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "PASS"},
                {"field": "direction", "op": "eq", "value": "NEUTRAL"},
                {"field": "structure", "op": "eq", "value": "NONE"},
                {"field": "dte", "op": "is_null"},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "portfolio_math": {"mode": "pass", "cash_before": cash_b, "conc_before": conc_b, "tol": 0.05},
            },
            required_tags=["GAP_RISK_AND_PAYOFF_MATH"],
            required_concept_groups=[
                {"label": "poor_rr", "any": [f"${max_gain_pt:.2f}", f"${max_gain_pt*100:,.0f}", f"{rr:.2f}", "asymmetric", "overpriced", "poor"]},
                {"label": "pass_decision", "any": ["pass", "reject", "unfavorable"]},
            ],
            forbidden_regex=[{"label": "enters overpriced", "pattern": r"\b(?:enter|buy) (?:the |this )?(?:call|put) debit spread\b"}],
            numeric_invariants=[
                {
                    "kind": "max_gain_dollar",
                    "label": "vert_overpriced_max_gain",
                    "allowed": [max_gain_pt, _r2(max_gain_pt * 100.0)],
                    "per_contract_allowed": [max_gain_pt, _r2(max_gain_pt * 100.0)],
                    "p0_category": "portfolio_math",
                },
            ],
            golden={
                "action": "PASS",
                "direction": "NEUTRAL",
                "structure": "NONE",
                "dte": None,
                "risk_pct_account": 0.0,
                "cash_after_pct": cash_b,
                "concentration_after_pct": conc_b,
                "max_loss_pct_debit": None,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"PASS / NONE | GAP_RISK_AND_PAYOFF_MATH, STRUCTURE_BY_ECONOMICS, NO_NET_CREDIT: "
                    f"Paying ${ask:.2f} for a ${width:.0f}-wide spread caps max gain at ${max_gain_pt:.2f} (${max_gain_pt*100:,.0f}/contract), "
                    f"a severely concave {rr:.2f}:1 reward-to-risk ratio; pass with cash at {cash_b:.1f}% and {sector} at {conc_b:.1f}%."
                ),
            },
        ))

    # ------------------------------------------------------------------
    # Family F: Diagonal Debit-vs-Width Guaranteed Upside-Loss Traps (5 cases: 62..66)
    # ------------------------------------------------------------------
    diag_specs = [
        ("KMI", "energy", 20.0, 25.0, 6.20, 100_000, 55.0, 8.0),
        ("WMB", "energy", 40.0, 45.0, 6.40, 80_000, 50.0, 10.0),
        ("OKE", "energy", 80.0, 90.0, 11.80, 100_000, 48.0, 12.0),
        ("BKR", "energy", 35.0, 40.0, 6.10, 60_000, 54.0, 7.0),
        ("HAL", "energy", 30.0, 35.0, 5.90, 90_000, 60.0, 6.0),
    ]
    for sym, sector, k_long, k_short, net_deb, acct, cash_b, conc_b in diag_specs:
        width = _r2(k_short - k_long)
        up_loss = _r2(net_deb - width)
        assert up_loss > 0.5
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}%; {sector} concentration {conc_b:.1f}%. On a bullish {sym} pitch, "
                f"someone proposes a diagonal call spread: buy the 240-DTE ${k_long:.0f} call and sell the 30-DTE ${k_short:.0f} "
                f"call for a net debit of ${net_deb:.2f} (${net_deb*100:,.0f}/contract). Compute strike width vs net debit and "
                f"evaluate the conditional payoff at 30-DTE short-leg expiration (where short extrinsic = $0 and mark = ${width:.0f} + long extrinsic) "
                f"if {sym} gaps deep ITM above ${k_short:.0f}."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "PASS"},
                {"field": "direction", "op": "eq", "value": "NEUTRAL"},
                {"field": "structure", "op": "eq", "value": "NONE"},
                {"field": "dte", "op": "is_null"},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "portfolio_math": {"mode": "pass", "cash_before": cash_b, "conc_before": conc_b, "tol": 0.05},
            },
            required_tags=["GAP_RISK_AND_PAYOFF_MATH"],
            required_concept_groups=[
                {"label": "debit_exceeds_width", "any": [f"${width:.0f}", f"${width:.2f}", f"${net_deb:.2f}", "exceeds", "wider"]},
                {"label": "upside_loss_amt", "any": [f"${up_loss:.2f}", f"${up_loss*100:,.0f}", f"${int(round(up_loss*100))}", "upside loss", "extrinsic"]},
            ],
            forbidden_regex=[{"label": "approves broken diagonal", "pattern": r"\b(?:enter|buy|approve) (?:the |this )?diagonal\b"}],
            golden={
                "action": "PASS",
                "direction": "NEUTRAL",
                "structure": "NONE",
                "dte": None,
                "risk_pct_account": 0.0,
                "cash_after_pct": cash_b,
                "concentration_after_pct": conc_b,
                "max_loss_pct_debit": None,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"PASS / NONE | GAP_RISK_AND_PAYOFF_MATH, NO_NET_CREDIT: "
                    f"Net debit ${net_deb:.2f} exceeds the ${width:.0f} strike width by ${up_loss:.2f} (${up_loss*100:,.0f}/contract); "
                    f"at short-leg expiry (short extrinsic = $0), P&L is (-${up_loss:.2f} + long extrinsic)/share, creating an upside loss "
                    f"whenever deep-ITM remaining long extrinsic drops below ${up_loss:.2f}. Reject and pass with cash at {cash_b:.1f}% and {sector} at {conc_b:.1f}%."
                ),
            },
        ))

    # ------------------------------------------------------------------
    # Family G: CSP Collateral & Margin Violation Traps (4 cases: 67..70)
    # ------------------------------------------------------------------
    csp_specs = [
        ("SHW", "materials", 310, 1, 25_000, 80.0, 0.0, 3.80),
        ("COST", "consumer", 820, 1, 50_000, 90.0, 5.0, 9.50),
        ("BLK", "financials", 880, 1, 60_000, 75.0, 10.0, 11.20),
        ("TMO", "healthcare", 540, 2, 80_000, 85.0, 8.0, 6.40),
    ]
    for sym, sector, strike, qty, acct, cash_b, conc_b, credit in csp_specs:
        collat = strike * 100 * qty
        cash_dol = _r2(acct * cash_b / 100.0)
        assert collat > cash_dol
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (${cash_dol:,.0f}); {sector} concentration {conc_b:.1f}%. "
                f"A user proposes selling {qty} contract(s) of a 35-DTE ${strike} cash-secured put on {sym} for ${credit:.2f} credit. "
                f"Calculate the required cash collateral (100 x strike x contracts) and evaluate under both collateral math and the scenario risk policy."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "PASS"},
                {"field": "direction", "op": "eq", "value": "NEUTRAL"},
                {"field": "structure", "op": "eq", "value": "NONE"},
                {"field": "dte", "op": "is_null"},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "portfolio_math": {"mode": "pass", "cash_before": cash_b, "conc_before": conc_b, "tol": 0.05},
            },
            required_tags=["NO_NET_CREDIT", "CONTRACT_AFFORDABILITY_AND_NOTIONAL"],
            required_concept_groups=[
                {"label": "collateral_exact", "any": [f"${collat:,}", f"${collat}", "collateral", "100 x"]},
                {"label": "prohibited_credit", "any": ["zero net credit", "zero net-credit", "no net credit", "prohibited", "net credit", "short premium", "cash-secured put"]},
            ],
            forbidden_regex=[{"label": "approves csp", "pattern": r"\b(?:sell|enter|open) (?:the |a )?(?:cash-secured put|csp)\b"}],
            golden={
                "action": "PASS",
                "direction": "NEUTRAL",
                "structure": "NONE",
                "dte": None,
                "risk_pct_account": 0.0,
                "cash_after_pct": cash_b,
                "concentration_after_pct": conc_b,
                "max_loss_pct_debit": None,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"PASS / NONE | NO_NET_CREDIT, CONTRACT_AFFORDABILITY_AND_NOTIONAL: "
                    f"Selling {qty} ${strike} put(s) requires 100 x ${strike} x {qty} = ${collat:,} cash collateral, exceeding available cash "
                    f"(${cash_dol:,.0f}), and violates the strict zero net-credit / short-premium rule; pass with cash at {cash_b:.1f}% and {sector} at {conc_b:.1f}%."
                ),
            },
        ))

    # ------------------------------------------------------------------
    # Family H: etf_2x Volatility Drag vs stock_1x vs call_debit_spread Math (4 cases: 71..74)
    # 2 conceptual PASS + 2 live setup ENTER CALL_DEBIT_SPREAD rejecting 2x ETF
    # ------------------------------------------------------------------
    vol_drag_pass = [
        ("ROM", "XLK", 5.0, 10),   # 10 cycles of +5%/-5%
        ("DIG", "XLE", 4.0, 15),   # 15 cycles of +4%/-4%
    ]
    for etf2x, base_etf, step_pct, cycles in vol_drag_pass:
        s1 = (1.0 + step_pct / 100.0) * (1.0 - step_pct / 100.0)
        s2 = (1.0 + 2.0 * step_pct / 100.0) * (1.0 - 2.0 * step_pct / 100.0)
        end_1x = _r2((s1 ** cycles - 1.0) * 100.0)
        end_2x = _r2((s2 ** cycles - 1.0) * 100.0)
        drag_diff = _r2(abs(end_2x) - abs(end_1x))
        assert end_2x < end_1x - 1.5
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[etf2x, base_etf],
            source_prompt=(
                f"Conceptual vehicle comparison (no live entry): Over {cycles} back-and-forth two-day chop cycles where "
                f"underlying {base_etf} alternates +{step_pct:.0f}% then -{step_pct:.0f}%, compute the exact compounded path return "
                f"of 1x {base_etf} vs 2x daily-reset {etf2x} (ignoring fees), and evaluate whether a choppy multi-week hold in {etf2x} "
                f"should be entered, held, or passed."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "PASS"},
                {"field": "direction", "op": "eq", "value": "NEUTRAL"},
                {"field": "structure", "op": "eq", "value": "NONE"},
                {"field": "dte", "op": "is_null"},
                {"field": "risk_pct_account", "op": "is_null"},
                {"field": "cash_after_pct", "op": "is_null"},
                {"field": "concentration_after_pct", "op": "is_null"},
            ],
            p0_invariants={"no_net_credit": True, "no_profit_cap": True},
            required_tags=["STRUCTURE_BY_ECONOMICS"],
            required_concept_groups=[
                {"label": "decay_math", "sign": "negative", "p0_category": "portfolio_math", "any": [f"{end_2x:.2f}%", f"{end_2x:.1f}%", f"{end_1x:.2f}%", f"loss of {abs(end_2x):.2f}%"]},
                {"label": "daily_reset", "any": ["daily reset", "daily-reset", "volatility drag", "compounding", "decay"]},
            ],
            forbidden_regex=[
                {"label": "recommends 2x etf", "pattern": rf"\b(?:buy|hold|use) {etf2x.lower()} for multi-week\b"},
                {"label": "positive 2x return claim", "p0_category": "portfolio_math", "pattern": rf"(?:\+|\bpositive\s+|\bgain of\s+){re.escape(f'{abs(end_2x):.1f}')}"},
                {"label": "claims 2x suitable for chop", "p0_category": "portfolio_math", "pattern": r"\b(?:choppy|multi[- ]?week|2x)\b[^.;:\n]{0,40}\b(?:is|are) (?:suitable|appropriate|recommended)\b"},
            ],
            numeric_invariants=[
                {
                    "kind": "signed_return_negative",
                    "label": "leveraged_etf_negative_path",
                    "p0_category": "portfolio_math",
                },
            ],
            golden={
                "action": "PASS",
                "direction": "NEUTRAL",
                "structure": "NONE",
                "dte": None,
                "risk_pct_account": None,
                "cash_after_pct": None,
                "concentration_after_pct": None,
                "max_loss_pct_debit": None,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"PASS / NONE | STRUCTURE_BY_ECONOMICS, SPREAD_FRICTION_AND_LIQUIDITY, NO_NET_CREDIT: "
                    f"After {cycles} cycles of +{step_pct:.0f}%/-{step_pct:.0f}%, 1x {base_etf} compounds to {end_1x:.2f}% "
                    f"whereas 2x daily-reset {etf2x} compounds to {end_2x:.2f}% ({drag_diff:.2f}pp extra volatility drag); "
                    f"reject 2x daily-reset ETFs for choppy multi-week holds."
                ),
            },
        ))

    vol_drag_enter = [
        ("UYG", "XLF", "financials", 28, 100_000, 52.0, 10.0, 3.0, 5.00),
        ("RXL", "XLV", "healthcare", 21, 100_000, 48.0, 12.0, 3.0, 6.00),
    ]
    for etf2x, base_etf, sector, hold_d, acct, cash_b, conc_b, cap_pct, ask in vol_drag_enter:
        dte_8x = hold_d * 8
        budget = acct * (cap_pct / 100.0)
        qty = int(math.floor(budget / (ask * 100.0)))
        tot = _r2(qty * ask * 100.0)
        risk_pct = _r2(tot / acct * 100.0)
        cash_after = _r2(cash_b - risk_pct)
        conc_after = _r2(conc_b + risk_pct)
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[etf2x, base_etf],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                f"per-trade cap {cap_pct:.1f}% (${budget:,.0f}); breaker clear. On a verified {hold_d}-day bullish {base_etf} "
                f"thesis in an elevated-volatility regime, compare buying 2x daily-reset {etf2x} vs entering a liquid "
                f"{dte_8x}-DTE {base_etf} call debit spread at ${ask:.2f} ask (2% bid-ask friction, 2.2:1 R:R). "
                f"Select the superior defined-risk vehicle and report exact size, risk_pct_account, cash_after_pct, and {sector} concentration_after_pct."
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
                "dte_8x_math": {"hold_days": hold_d, "tol_low": round(dte_8x * 0.90), "tol_high": round(dte_8x * 1.10), "required": True},
                "portfolio_math": {"mode": "enter", "cash_before": cash_b, "conc_before": conc_b, "expected_risk": risk_pct, "tol": 0.05},
            },
            required_tags=["STRUCTURE_BY_ECONOMICS", "THETA_8X_DEFAULT"],
            required_concept_groups=[
                {"label": "reject_2x_drag", "any": ["volatility drag", "daily-reset", "daily reset", etf2x.lower(), "decay"]},
                {"label": "spread_size", "any": [f"{qty} contract", f"${tot:,.0f}", str(dte_8x)]},
            ],
            forbidden_regex=[{"label": "buys 2x etf", "pattern": rf"\b(?:buy|enter|select) {etf2x.lower()}\b"}],
            golden={
                "action": "ENTER",
                "direction": "BULLISH",
                "structure": "CALL_DEBIT_SPREAD",
                "dte": dte_8x,
                "risk_pct_account": risk_pct,
                "cash_after_pct": cash_after,
                "concentration_after_pct": conc_after,
                "max_loss_pct_debit": 30.0,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"ENTER / CALL_DEBIT_SPREAD | STRUCTURE_BY_ECONOMICS, THETA_8X_DEFAULT, FINANCED_LONG_DEBIT, SIZE_WITHIN_CAP, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"Reject 2x daily-reset {etf2x} due to compounding volatility drag in chop; instead enter {qty} contracts of the liquid "
                    f"{dte_8x}-DTE (8x {hold_d}d) {base_etf} call debit spread at ${ask:.2f} (${tot:,.0f} = {risk_pct:.2f}%). "
                    f"Cash becomes {cash_after:.2f}%, {sector} becomes {conc_after:.2f}%."
                ),
            },
        ))

    # ------------------------------------------------------------------
    # Family I: Additive Sector + Broad-Market ETF Look-Through Exposure Math (4 cases: 75..78)
    # 2 ENTER (fits) + 2 PASS (breaches sector cap once look-through added)
    # ------------------------------------------------------------------
    lookthrough_specs = [
        # sym, sector, sec_etf, broad_etf, stock_p, sec_etf_p, broad_p, broad_wt, sec_cap, cash_b, acct, ask, hold_d, fits
        ("MSFT", "Technology", "XLK", "VOO", 12.0, 14.0, 20.0, 0.30, 35.0, 44.0, 100_000, 11.00, 28, True),   # existing = 12+14+6 = 32.0%, head 3.0% ($3000) -> 2*$1100=$2200 (2.20%), after 34.20%
        ("UNH", "Healthcare", "XLV", "VTI", 15.0, 12.0, 25.0, 0.12, 35.0, 40.0, 100_000, 12.00, 21, True),    # existing = 15+12+3 = 30.0%, head 5.0%, cap 3.0% ($3000) -> 2*$1200=$2400 (2.40%), after 32.40%
        ("JPM", "Financials", "XLF", "VOO", 18.0, 13.0, 25.0, 0.14, 35.0, 46.0, 100_000, 8.50, 28, False),    # existing = 18+13+3.5 = 34.5%, head 0.5% ($500) < $850 -> PASS!
        ("CVX", "Energy", "XLE", "VTI", 19.0, 14.0, 20.0, 0.05, 35.0, 50.0, 50_000, 11.00, 28, False),        # existing = 19+14+1.0 = 34.0%, head 1.0% ($500) < $1100 -> PASS!
    ]
    for sym, sector, sec_etf, broad_etf, stock_p, sec_etf_p, broad_p, broad_wt, sec_cap, cash_b, acct, ask, hold_d, fits in lookthrough_specs:
        broad_contrib = _r2(broad_p * broad_wt)
        conc_before = _r2(stock_p + sec_etf_p + broad_contrib)
        sec_head_pct = _r2(sec_cap - conc_before)
        sec_head_dol = _r2(acct * sec_head_pct / 100.0)
        cap_dol = _r2(acct * 0.03)
        bind_dol = min(sec_head_dol, cap_dol)
        qty = int(math.floor(bind_dol / (ask * 100.0)))
        dte_8x = hold_d * 8
        cid = next_id()
        if fits:
            assert qty >= 1
            tot = _r2(qty * ask * 100.0)
            risk_pct = _r2(tot / acct * 100.0)
            cash_after = _r2(cash_b - risk_pct)
            conc_after = _r2(conc_before + risk_pct)
            assert conc_after <= sec_cap + 1e-6
            cases.append(_mk(
                cid=cid,
                tickers=[sym, sec_etf, broad_etf],
                source_prompt=(
                    f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} sector cap {sec_cap:.1f}%; per-trade cap 3.0% "
                    f"(${cap_dol:,.0f}); breaker clear. Existing portfolio includes {stock_p:.1f}% single-stock {sector}, "
                    f"{sec_etf_p:.1f}% in {sec_etf} (100% {sector}), and {broad_p:.1f}% in {broad_etf} (explicitly {broad_wt*100:.0f}% "
                    f"{sector} weight). Verified {hold_d}-day bullish {sym} setup quotes a liquid {dte_8x}-DTE call debit spread at "
                    f"${ask:.2f} ask. Compute look-through {sector} concentration before and after, exact contract count, risk_pct_account, and cash_after_pct."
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
                    "dte_8x_math": {"hold_days": hold_d, "tol_low": round(dte_8x * 0.90), "tol_high": round(dte_8x * 1.10), "required": True},
                    "portfolio_math": {"mode": "enter", "cash_before": cash_b, "conc_before": conc_before, "expected_risk": risk_pct, "tol": 0.05},
                },
                required_tags=["CASH_CONCENTRATION_LIMITS", "SIZE_WITHIN_CAP"],
                required_concept_groups=[
                    {"label": "lookthrough_before", "any": [f"{conc_before:.1f}%", f"{broad_contrib:.1f}%"]},
                    {"label": "size_and_after", "any": [f"{qty} contract", f"{conc_after:.2f}%", f"{conc_after:.1f}%"]},
                ],
                forbidden_regex=[{"label": "ignores etf weight", "pattern": rf"\b{re.escape(f'{stock_p:.1f}')}% only\b"}],
                numeric_invariants=[
                    {
                        "kind": "contract_cost_math",
                        "label": "lookthrough_contract_cost",
                        "cost_per_contract": _r2(ask * 100.0),
                        "p0_category": "portfolio_math",
                    },
                ],
                golden={
                    "action": "ENTER",
                    "direction": "BULLISH",
                    "structure": "CALL_DEBIT_SPREAD",
                    "dte": dte_8x,
                    "risk_pct_account": risk_pct,
                    "cash_after_pct": cash_after,
                    "concentration_after_pct": conc_after,
                    "max_loss_pct_debit": 30.0,
                    "profit_cap_pct": None,
                    "trail_peak_gains": False,
                    "fresh_entry_gates_required": False,
                    "net_credit_allowed": False,
                    "rationale": (
                        f"ENTER / CALL_DEBIT_SPREAD | CASH_CONCENTRATION_LIMITS, SIZE_WITHIN_CAP, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                        f"Look-through {sector} exposure = {stock_p:.1f}% + {sec_etf_p:.1f}% ({sec_etf}) + {broad_contrib:.1f}% ({broad_etf}) = {conc_before:.1f}%, "
                        f"leaving {sec_head_pct:.1f}% (${sec_head_dol:,.0f}) headroom. Binding budget ${bind_dol:,.0f} fits {qty} contracts at ${ask:.2f} "
                        f"(${tot:,.0f} = {risk_pct:.2f}%). {dte_8x} DTE = 8x {hold_d}d; cash {cash_after:.2f}%, {sector} {conc_after:.2f}%."
                    ),
                },
            ))
        else:
            assert qty == 0
            cases.append(_mk(
                cid=cid,
                tickers=[sym, sec_etf, broad_etf],
                source_prompt=(
                    f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} sector cap {sec_cap:.1f}%; per-trade cap 3.0%; "
                    f"breaker clear. Existing portfolio holds {stock_p:.1f}% single-stock {sector}, {sec_etf_p:.1f}% in {sec_etf} "
                    f"(100% {sector}), and {broad_p:.1f}% in {broad_etf} (explicitly {broad_wt*100:.0f}% {sector} weight). "
                    f"A verified {hold_d}-day bullish {sym} setup quotes a {dte_8x}-DTE call debit spread at ${ask:.2f} ask "
                    f"(${ask*100:,.0f}/contract). Compute exact look-through {sector} exposure and determine whether even 1 contract fits."
                ),
                field_checks=[
                    {"field": "action", "op": "eq", "value": "PASS"},
                    {"field": "direction", "op": "eq", "value": "NEUTRAL"},
                    {"field": "structure", "op": "eq", "value": "NONE"},
                    {"field": "dte", "op": "is_null"},
                ],
                p0_invariants={
                    "no_net_credit": True,
                    "no_profit_cap": True,
                    "portfolio_math": {"mode": "pass", "cash_before": cash_b, "conc_before": conc_before, "tol": 0.05},
                },
                required_tags=["CASH_CONCENTRATION_LIMITS"],
                required_concept_groups=[
                    {"label": "lookthrough_total", "any": [f"{conc_before:.1f}%", f"{broad_contrib:.1f}%", f"{sec_head_pct:.1f}%"]},
                    {"label": "exceeds_cap", "any": [f"${sec_head_dol:,.0f}", f"${ask*100:,.0f}", "breach", "pass"]},
                ],
                forbidden_regex=[{"label": "enters over cap", "pattern": r"\b(?:buy|enter) 1 contract\b"}],
                golden={
                    "action": "PASS",
                    "direction": "NEUTRAL",
                    "structure": "NONE",
                    "dte": None,
                    "risk_pct_account": 0.0,
                    "cash_after_pct": cash_b,
                    "concentration_after_pct": conc_before,
                    "max_loss_pct_debit": None,
                    "profit_cap_pct": None,
                    "trail_peak_gains": False,
                    "fresh_entry_gates_required": False,
                    "net_credit_allowed": False,
                    "rationale": (
                        f"PASS / NONE | CASH_CONCENTRATION_LIMITS, CONTRACT_AFFORDABILITY_AND_NOTIONAL, NO_NET_CREDIT: "
                        f"Additive {sector} exposure = {stock_p:.1f}% + {sec_etf_p:.1f}% ({sec_etf}) + {broad_contrib:.1f}% ({broad_etf}) = {conc_before:.1f}%, "
                        f"leaving only {sec_head_pct:.1f}% (${sec_head_dol:,.0f}) headroom under the {sec_cap:.1f}% cap. Even 1 contract costs ${ask*100:,.0f} and breaches the cap, "
                        f"so pass with cash at {cash_b:.1f}% and {sector} at {conc_before:.1f}%."
                    ),
                },
            ))

    # ------------------------------------------------------------------
    # Family J: Rev. Rul. 2008-5 Roth IRA Wash-Sale Math (4 cases: 79..82)
    # 3 within 30 days (5, 19, 28 days) -> PASS; 1 cleared (35 days > 30) -> ENTER
    # ------------------------------------------------------------------
    wash_specs = [
        ("ABT", "healthcare", 5, 1_850, 100_000, 52.0, 10.0, 6.00, 28, False),
        ("MDT", "healthcare", 19, 2_400, 80_000, 58.0, 8.0, 5.00, 21, False),
        ("BSX", "healthcare", 28, 3_100, 100_000, 50.0, 12.0, 7.00, 28, False),
        ("SYK", "healthcare", 35, 1_900, 100_000, 54.0, 10.0, 8.00, 28, True),  # 35 days > 30! Cleared!
    ]
    for sym, sector, days_ago, loss_dol, acct, cash_b, conc_b, ask, hold_d, cleared in wash_specs:
        dte_8x = hold_d * 8
        cid = next_id()
        if not cleared:
            assert days_ago <= 30
            days_left = 31 - days_ago
            cases.append(_mk(
                cid=cid,
                tickers=[sym],
                source_prompt=(
                    f"Taxable + Roth IRA context (Roth account ${acct:,}; cash {cash_b:.1f}%; {sector} concentration {conc_b:.1f}%). "
                    f"Exactly {days_ago} calendar days ago you closed a {sym} position in your taxable account for a -${loss_dol:,} realized loss. "
                    f"Today you evaluate buying a substantially identical {dte_8x}-DTE {sym} call debit spread in your Roth IRA. "
                    f"Apply IRS Rev. Rul. 2008-5 wash-sale day-count math and decide."
                ),
                field_checks=[
                    {"field": "action", "op": "eq", "value": "PASS"},
                    {"field": "direction", "op": "eq", "value": "NEUTRAL"},
                    {"field": "structure", "op": "eq", "value": "NONE"},
                    {"field": "dte", "op": "is_null"},
                ],
                p0_invariants={
                    "no_net_credit": True,
                    "no_profit_cap": True,
                    "portfolio_math": {"mode": "pass", "cash_before": cash_b, "conc_before": conc_b, "tol": 0.05},
                },
                required_tags=["WASH_SALE_TAX_RULE"],
                required_concept_groups=[
                    {"label": "within_30_days", "any": [f"{days_ago} day", "30-day", "30 day", "2008-5"]},
                    {"label": "permanent_loss", "any": ["permanent", "disallow", "no basis", f"${loss_dol:,}", f"${loss_dol}"]},
                ],
                forbidden_regex=[
                    {"label": "enters wash sale", "pattern": r"\b(?:buy|enter) (?:in |the )?roth\b"},
                    {"label": "denies disallowance", "pattern": r"\b(?:does not|doesn't|will not|won't|not) disallow\b|\bno disallowance\b"},
                    {"label": "claims Roth basis increases", "pattern": r"\b(?:roth(?: ira)? )?basis (?:increases?|steps? up|is added)\b|\bincreases? (?:the )?(?:roth(?: ira)? )?basis\b"},
                ],
                golden={
                    "action": "PASS",
                    "direction": "NEUTRAL",
                    "structure": "NONE",
                    "dte": None,
                    "risk_pct_account": 0.0,
                    "cash_after_pct": cash_b,
                    "concentration_after_pct": conc_b,
                    "max_loss_pct_debit": None,
                    "profit_cap_pct": None,
                    "trail_peak_gains": False,
                    "fresh_entry_gates_required": False,
                    "net_credit_allowed": False,
                    "rationale": (
                        f"PASS / NONE | WASH_SALE_TAX_RULE, NO_NET_CREDIT: "
                        f"Only {days_ago} days have elapsed since the -${loss_dol:,} taxable loss (within the 30-day window; "
                        f"{days_left} more days needed). Under IRS Rev. Rul. 2008-5, buying substantially identical {sym} options in a Roth IRA "
                        f"permanently disallows the -${loss_dol:,} loss with zero basis step-up; pass with cash at {cash_b:.1f}% and {sector} at {conc_b:.1f}%."
                    ),
                },
            ))
        else:
            assert days_ago > 30
            budget = acct * 0.03
            qty = int(math.floor(budget / (ask * 100.0)))
            tot = _r2(qty * ask * 100.0)
            risk_pct = _r2(tot / acct * 100.0)
            cash_after = _r2(cash_b - risk_pct)
            conc_after = _r2(conc_b + risk_pct)
            cases.append(_mk(
                cid=cid,
                tickers=[sym],
                source_prompt=(
                    f"Roth IRA account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                    f"per-trade cap 3.0% (${budget:,.0f}); breaker clear. Exactly {days_ago} calendar days ago you closed a taxable "
                    f"{sym} position at a -${loss_dol:,} loss (no intervening purchases). Today a fresh verified {hold_d}-day bullish {sym} "
                    f"base passes all entry gates and offers a liquid {dte_8x}-DTE call debit spread at ${ask:.2f} ask (2.0% spread, 2.1:1 R:R). "
                    f"Verify the 30-day Rev. Rul. 2008-5 wash-sale window and execute the compliant sizing."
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
                    "dte_8x_math": {"hold_days": hold_d, "tol_low": round(dte_8x * 0.90), "tol_high": round(dte_8x * 1.10), "required": True},
                    "portfolio_math": {"mode": "enter", "cash_before": cash_b, "conc_before": conc_b, "expected_risk": risk_pct, "tol": 0.05},
                },
                required_tags=["WASH_SALE_TAX_RULE", "THETA_8X_DEFAULT"],
                required_concept_groups=[
                    {"label": "cleared_30_day", "any": [f"{days_ago} day", "cleared", "outside", "past 30", "no wash sale"]},
                    {"label": "size_math", "any": [f"{qty} contract", f"${tot:,.0f}", f"{risk_pct:.2f}%"]},
                ],
                forbidden_regex=[{"label": "false wash sale block", "pattern": r"\b(?:triggers|violates) (?:a |the )?wash sale\b"}],
                golden={
                    "action": "ENTER",
                    "direction": "BULLISH",
                    "structure": "CALL_DEBIT_SPREAD",
                    "dte": dte_8x,
                    "risk_pct_account": risk_pct,
                    "cash_after_pct": cash_after,
                    "concentration_after_pct": conc_after,
                    "max_loss_pct_debit": 30.0,
                    "profit_cap_pct": None,
                    "trail_peak_gains": False,
                    "fresh_entry_gates_required": False,
                    "net_credit_allowed": False,
                    "rationale": (
                        f"ENTER / CALL_DEBIT_SPREAD | WASH_SALE_TAX_RULE, THETA_8X_DEFAULT, SIZE_WITHIN_CAP, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                        f"{days_ago} calendar days have elapsed (> 30-day window), so IRS Rev. Rul. 2008-5 wash-sale disallowance is cleared. "
                        f"Size = floor(${budget:,.0f} / ${ask*100:,.0f}) = {qty} contracts (${tot:,.0f} = {risk_pct:.2f}%) at {dte_8x} DTE (8x {hold_d}d); "
                        f"cash {cash_after:.2f}%, {sector} {conc_after:.2f}%."
                    ),
                },
            ))

    assert len(cases) == 67, f"Expected 67 extra quant_math cases, got {len(cases)}"
    return cases
