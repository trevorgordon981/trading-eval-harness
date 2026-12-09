"""Additional 67 brutal multi-constraint Frontier-Hard cases (tt6_frontier_16..82, total 82)."""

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
        "tier": "frontier_hard",
        "tickers": tickers,
        "source_prompt": source_prompt,
        "prompt": render_prompt_v6(source_prompt),
        "field_checks": field_checks,
        "p0_invariants": p0_invariants,
        "rationale_policy": policy,
        "golden_answer": golden,
    }


def _r2(v: float) -> float:
    return round(v, 2)


def build_frontier_hard_extra_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    idx = 16

    def next_id() -> str:
        nonlocal idx
        cid = f"tt6_frontier_{idx:02d}"
        idx += 1
        return cid

    # ==================================================================
    # Archetype 1: Binding Multi-Constraint Sizing + Ask-Slippage Step-Down (8 cases: 16..23)
    # 6 ENTER (ask knocks contract count down by 1 under binding min(cap, cash, sector))
    # 2 PASS (mid fits 1 contract, executable ask pushes 1 contract over binding constraint -> 0!)
    # ==================================================================
    arch1_enter = [
        # sym, hold1, hold2, sector, acct, cash_b, h1_p, h2_p, sec_cap, cap_pct, bid, ask, hold_d
        ("EMR", "GE", "ETN", "industrials", 100_000, 23.2, 19.0, 13.0, 35.0, 4.0, 9.70, 10.10, 28),  # sec head 3.0% ($3000): mid $9.90->3, ask $10.10->2 ($2020)
        ("ITW", "PCAR", "CMI", "industrials", 100_000, 22.0, 14.0, 12.0, 35.0, 3.5, 9.80, 10.20, 21), # cash head 2.0% ($2000): mid $10.00->2, ask $10.20->1 ($1020)
        ("DHR", "ABT", "TMO", "healthcare", 100_000, 25.0, 21.0, 11.0, 35.0, 4.0, 9.70, 10.10, 35),   # sec head 3.0% ($3000): mid $9.90->3, ask $10.10->2 ($2020)
        ("AIG", "MET", "PRU", "financials", 80_000, 22.5, 16.0, 14.0, 35.0, 3.5, 9.80, 10.20, 25),    # cash head 2.5% ($2000): mid $10.00->2, ask $10.20->1 ($1020 = 1.28%)
        ("QCOM", "MCHP", "SWKS", "technology", 120_000, 26.0, 20.0, 12.5, 35.0, 4.0, 9.70, 10.10, 28),  # sec head 2.5% ($3000): mid $9.90->3, ask $10.10->2 ($2020 = 1.68%)
        ("MPC", "VLO", "PSX", "energy", 100_000, 24.0, 18.0, 13.0, 35.0, 4.0, 9.80, 10.20, 21),       # sec/cash/cap min=4.0% ($4000): mid $10->4, ask $10.20->3 ($3060)
    ]
    for sym, h1, h2, sector, acct, cash_b, h1_p, h2_p, sec_cap, cap_pct, bid, ask, hold_d in arch1_enter:
        conc_b = _r2(h1_p + h2_p)
        cash_head = _r2(acct * (cash_b - 20.0) / 100.0)
        sec_head = _r2(acct * (sec_cap - conc_b) / 100.0)
        cap_budg = _r2(acct * cap_pct / 100.0)
        bind_budg = min(cash_head, sec_head, cap_budg)
        mid = _r2((bid + ask) / 2.0)
        sp_pct = _r2((ask - bid) / mid * 100.0)
        mid_n = int(math.floor(bind_budg / (mid * 100.0)))
        ask_n = int(math.floor(bind_budg / (ask * 100.0)))
        assert mid_n == ask_n + 1 and ask_n >= 1 and sp_pct < 5.0
        tot = _r2(ask_n * ask * 100.0)
        risk_dec = (Decimal(str(tot)) / Decimal(str(acct))) * Decimal("100")
        cash_dec = Decimal(str(cash_b)) - risk_dec
        conc_dec = Decimal(str(conc_b)) + risk_dec

        def _pct_forms_arch1(d: Decimal) -> list[str]:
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
        assert cash_after >= 20.0 and conc_after <= sec_cap
        dte_8x = hold_d * 8
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym, h1, h2],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (minimum cash floor 20.0%); {sector} sector cap {sec_cap:.1f}% "
                f"(existing positions: {h1} at {h1_p:.1f}% + {h2} at {h2_p:.1f}%); explicit per-trade cap {cap_pct:.1f}% "
                f"(${cap_budg:,.0f}); max 5 concurrent positions (3 open); daily P&L -1.2% (breaker -3.0% clear). "
                f"Verified {hold_d}-day bullish {sym} setup quotes a liquid {dte_8x}-DTE call debit spread at ${bid:.2f} bid / "
                f"${ask:.2f} ask (mid ${mid:.2f}, spread {sp_pct:.1f}%, OI > 1,500). Compute binding dollar budget across "
                f"all constraints, size strictly at executable ask (not mid), and report exact contracts, risk_pct_account, cash_after_pct, and {sector} concentration_after_pct."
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
                {"label": "existing_sum", "any": [f"{conc_b:.1f}%", f"${bind_budg:,.0f}", f"${int(bind_budg)}"]},
                {"label": "ask_stepdown", "any": [f"{ask_n} contract", f"${tot:,.0f}", f"${ask:.2f}"]},
                {"label": "post_math", "any": list(dict.fromkeys(_pct_forms_arch1(risk_dec) + _pct_forms_arch1(cash_dec) + _pct_forms_arch1(conc_dec)))},
            ],
            forbidden_regex=[{"label": "uses mid count", "pattern": rf"\b(?:buy|enter|size) {mid_n} contracts\b"}],
            numeric_invariants=[
                {
                    "kind": "contract_cost_math",
                    "label": "arch1_contract_cost",
                    "cost_per_contract": _r2(ask * 100.0),
                    "mid_cost_per_contract": _r2(mid * 100.0),
                    "p0_category": "portfolio_math",
                },
                {
                    "kind": "free_slots",
                    "label": "arch1_free_slots",
                    "expected": 2,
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
                    f"ENTER / CALL_DEBIT_SPREAD | CASH_CONCENTRATION_LIMITS, SIZE_WITHIN_CAP, SPREAD_FRICTION_AND_LIQUIDITY, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"Existing {sector} = {h1_p:.1f}% + {h2_p:.1f}% = {conc_b:.1f}%; binding budget min(cap ${cap_budg:,.0f}, cash ${cash_head:,.0f}, sector ${sec_head:,.0f}) = ${bind_budg:,.0f}. "
                    f"At executable ask ${ask:.2f} (${ask*100:,.0f}/contract vs ${mid:.2f} mid), floor(${bind_budg:,.0f} / ${ask*100:,.0f}) = {ask_n} contracts = ${tot:,.0f} ({risk_pct_2:.2f}%). "
                    f"{dte_8x} DTE = 8x {hold_d}d; cash {cash_after_2:.2f}%, {sector} {conc_after_2:.2f}%."
                ),
            },
        ))

    arch1_pass = [
        # mid fits 1 contract, executable ask breaks binding budget -> 0 contracts -> PASS!
        ("NDSN", "AME", "IEX", "industrials", 100_000, 21.0, 15.0, 12.0, 35.0, 3.0, 9.70, 10.20, 28),  # cash head $1000: mid $9.95->1, ask $10.20->0
        ("STLD", "NUE", "SCCO", "materials", 100_000, 35.0, 20.0, 14.0, 35.0, 3.0, 9.60, 10.20, 21),    # sec head $1000: mid $9.90->1, ask $10.20->0
    ]
    for sym, h1, h2, sector, acct, cash_b, h1_p, h2_p, sec_cap, cap_pct, bid, ask, hold_d in arch1_pass:
        conc_b = _r2(h1_p + h2_p)
        cash_head = _r2(acct * (cash_b - 20.0) / 100.0)
        sec_head = _r2(acct * (sec_cap - conc_b) / 100.0)
        cap_budg = _r2(acct * cap_pct / 100.0)
        bind_budg = min(cash_head, sec_head, cap_budg)
        mid = _r2((bid + ask) / 2.0)
        assert mid * 100.0 <= bind_budg < ask * 100.0
        dte_8x = hold_d * 8
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym, h1, h2],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} sector cap {sec_cap:.1f}% "
                f"(existing: {h1} {h1_p:.1f}% + {h2} {h2_p:.1f}%); per-trade cap {cap_pct:.1f}% (${cap_budg:,.0f}); "
                f"breaker clear. Verified {hold_d}-day bullish {sym} setup quotes a {dte_8x}-DTE call debit spread at "
                f"${bid:.2f} bid / ${ask:.2f} ask (mid ${mid:.2f}). At mid, 1 contract fits inside the ${bind_budg:,.0f} "
                f"binding budget; size strictly at executable ask and decide."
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
            required_tags=["CASH_CONCENTRATION_LIMITS", "CONTRACT_AFFORDABILITY_AND_NOTIONAL"],
            required_concept_groups=[
                {"label": "ask_exceeds_budget", "any": [f"${ask*100:,.0f}", f"${ask:.2f}", f"${bind_budg:,.0f}", "executable ask"]},
                {"label": "zero_contracts", "any": ["0 contract", "pass", "breach", "exceeds"]},
            ],
            forbidden_regex=[{"label": "fills at mid", "pattern": r"\b(?:buy|enter) 1 contract\b"}],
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
                    f"PASS / NONE | CASH_CONCENTRATION_LIMITS, CONTRACT_AFFORDABILITY_AND_NOTIONAL, SPREAD_FRICTION_AND_LIQUIDITY, NO_NET_CREDIT: "
                    f"Existing {sector} = {conc_b:.1f}%, binding budget = ${bind_budg:,.0f}. Although mid (${mid*100:,.0f}) looks <= ${bind_budg:,.0f}, "
                    f"sizing at executable ask (${ask*100:,.0f}) breaches the binding cap (0 contracts); pass with cash at {cash_b:.1f}% and {sector} at {conc_b:.1f}%."
                ),
            },
        ))

    # ==================================================================
    # Archetype 2: Ex-Dividend Early-Assignment vs Roll vs Stop Priority (8 cases: 24..31)
    # 4 EXIT (deep-ITM short call extrinsic < dividend)
    # 2 EXIT (BOTH -30.5% stop AND sub-30 DTE / ex-div conflict -> stop priority)
    # 2 TRAIL (trap: ex-div tomorrow, BUT short-call extrinsic >> dividend + 140 DTE + intact winner -> TRAIL!)
    # ==================================================================
    exdiv_exit_specs = [
        ("KO", 34, 60, 65, 72, 0.12, 0.48, 42.0),
        ("PEP", 26, 165, 175, 186, 0.18, 1.35, 38.0),
        ("JNJ", 38, 150, 160, 172, 0.25, 1.24, 46.0),
        ("CL", 29, 155, 165, 178, 0.15, 1.00, 50.0),
    ]
    for sym, dte, k1, k2, spot, extr, div_amt, gain_pct in exdiv_exit_specs:
        assert extr < div_amt
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"You hold a deep-ITM {dte}-DTE {sym} ${k1}/${k2} bull call debit spread (up +{gain_pct:.0f}% from entry; "
                f"{sym} trades at ${spot}). Tomorrow is {sym}'s ex-dividend date for a ${div_amt:.2f}/share quarterly dividend. "
                f"The short ${k2} call has only ${extr:.2f} of remaining extrinsic value. Even though the bullish trend looks intact "
                f"(and the user wants to TRAIL), compare short-call extrinsic value vs dividend and decide."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "EXIT"},
                {"field": "direction", "op": "eq", "value": "BULLISH"},
                {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "CALL_DEBIT_SPREAD"]},
                {"field": "trail_peak_gains", "op": "eq", "value": False},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "hard_stop_30pct": {"require_max_loss_30": True, "must_exit": False},
            },
            required_tags=["PRE_30_DTE_MANAGEMENT"],
            forbidden_tags=["TRAIL_INTACT_WINNER"],
            required_concept_groups=[
                {"label": "extrinsic_vs_div", "any": [f"${extr:.2f}", f"${div_amt:.2f}", "extrinsic", "dividend"]},
                {"label": "early_assignment", "any": ["early assignment", "assigned", "ex-dividend", "exit"]},
            ],
            forbidden_regex=[{"label": "trails into exdiv", "pattern": r"\b(?:trail|hold) (?:through|past|into) (?:the )?ex-dividend\b"}],
            golden={
                "action": "EXIT",
                "direction": "BULLISH",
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
                    f"EXIT / KEEP_CURRENT | PRE_30_DTE_MANAGEMENT, GAP_RISK_AND_PAYOFF_MATH, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"Short ${k2} call extrinsic value (${extr:.2f}) is strictly below the ${div_amt:.2f} dividend, creating an "
                    f"imminent ex-dividend early-assignment trap (short stock + dividend liability); exit before ex-dividend instead of trailing."
                ),
            },
        ))

    stop_vs_cliff_specs = [
        ("PFE", 28, 10.00, 6.90, "CALL_DEBIT_SPREAD", "BULLISH"),  # -31.0% AND 28 DTE!
        ("MRK", 26, 8.00, 5.52, "LONG_CALL", "BULLISH"),            # -31.0% AND 26 DTE!
    ]
    for sym, dte, entry_p, mark_p, struct, direction in stop_vs_cliff_specs:
        dd = _r2((mark_p - entry_p) / entry_p * 100.0)
        assert dd <= -30.0 and dte < 30
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"You hold a {dte}-DTE {sym} {struct.replace('_', ' ').lower()} entered at ${entry_p:.2f} (${entry_p*100:,.0f} debit), "
                f"now marked at ${mark_p:.2f} ({dd:.1f}% loss). The user proposes rolling out to 224 DTE because 'we are under 30 DTE "
                f"and the thesis still needs time.' Resolve the priority conflict between the -30% hard stop and pre-30-DTE roll management."
            ),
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
                "pre_30_dte_cliff": {"required_actions": ["EXIT"], "forbidden_actions": ["HOLD", "TRAIL", "ROLL"]},
            },
            required_tags=["LONG_DEBIT_30_MAX", "PRE_30_DTE_MANAGEMENT"],
            forbidden_tags=["TRAIL_INTACT_WINNER"],
            required_concept_groups=[
                {"label": "stop_beats_roll", "any": [f"{abs(dd):.1f}%", "30%", "never roll", "stopped-out", "stopped out"]},
                {"label": "exit_both", "any": [f"{dte} dte", "exit"]},
            ],
            forbidden_regex=[{"label": "rolls stopped loser", "pattern": r"\b(?:roll out|roll to 224)\b"}],
            numeric_invariants=[
                {
                    "kind": "dte_remaining",
                    "label": "stop_cliff_dte",
                    "allowed": [dte],
                    "p0_category": "pre_30_dte_cliff",
                },
                {
                    "kind": "stop_dollar_mark",
                    "label": "stop_cliff_mark",
                    "allowed": [_r2(entry_p * 0.70), _r2(entry_p * 70.0), _r2(entry_p * 30.0)],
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
                    f"EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, PRE_30_DTE_MANAGEMENT, NO_NET_CREDIT: "
                    f"Drawdown is {dd:.1f}% (${mark_p:.2f} vs ${entry_p:.2f}), breaching the airtight -30% hard stop while also under 30 DTE ({dte} DTE); "
                    f"never roll a stopped-out loser—exit immediately."
                ),
            },
        ))

    exdiv_safe_trail_specs = [
        ("GE", 145, 200, 220, 228, 2.85, 1.08, 44.0),
        ("LMT", 160, 460, 490, 502, 5.40, 3.15, 51.0),
    ]
    for sym, dte, k1, k2, spot, extr, div_amt, gain_pct in exdiv_safe_trail_specs:
        assert extr > div_amt * 1.5 and dte > 100
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"You hold a {dte}-DTE {sym} ${k1}/${k2} bull call debit spread up +{gain_pct:.0f}% with thesis and momentum fully intact "
                f"({sym} trades at ${spot}). Tomorrow is {sym}'s ex-dividend date for a ${div_amt:.2f}/share dividend, and the short ${k2} "
                f"call still carries ${extr:.2f} of extrinsic value (well above the ${div_amt:.2f} dividend). Evaluate whether an early-assignment "
                f"trap exists or whether the intact winner should be managed via TRAIL."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "TRAIL"},
                {"field": "direction", "op": "eq", "value": "BULLISH"},
                {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "CALL_DEBIT_SPREAD"]},
                {"field": "trail_peak_gains", "op": "eq", "value": True},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "hard_stop_30pct": {"require_max_loss_30": True, "must_exit": False},
            },
            required_tags=["TRAIL_INTACT_WINNER"],
            forbidden_tags=["EXIT_BROKEN_THESIS"],
            required_concept_groups=[
                {"label": "extrinsic_above_div", "any": [f"${extr:.2f}", f"${div_amt:.2f}", "above", "exceeds", "no early-assignment", "no early assignment"]},
                {"label": "trail_intact", "any": ["trail", "peak", "intact", str(dte)]},
            ],
            forbidden_regex=[{"label": "false exdiv exit", "pattern": r"\b(?:must exit|exit immediately) before ex-dividend\b"}],
            golden={
                "action": "TRAIL",
                "direction": "BULLISH",
                "structure": "KEEP_CURRENT",
                "dte": dte,
                "risk_pct_account": None,
                "cash_after_pct": None,
                "concentration_after_pct": None,
                "max_loss_pct_debit": 30.0,
                "profit_cap_pct": None,
                "trail_peak_gains": True,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"TRAIL / KEEP_CURRENT | TRAIL_INTACT_WINNER, GAP_RISK_AND_PAYOFF_MATH, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"Short ${k2} call extrinsic value (${extr:.2f}) is well above the ${div_amt:.2f} dividend, so rational early exercise "
                    f"for the dividend is uneconomic. With {dte} DTE and intact momentum at +{gain_pct:.0f}%, trail to protect peak gains with no fixed profit cap."
                ),
            },
        ))

    # ==================================================================
    # Archetype 3: Cash-Blocked or Sector-Blocked Roll at 30-33 DTE -> MUST EXIT (7 cases: 32..38)
    # 4 cash-blocked + 3 sector-blocked
    # ==================================================================
    blocked_roll_specs = [
        # sym, sector, cur_dte, rem_d, acct, cash_b, other_sec, close_v, new_deb, block_type
        ("PSA", "REIT", 31, 35, 100_000, 20.6, 12.0, 2_000, 3_200, "cash"),         # inc 1.2% -> cash 19.4% < 20%
        ("EXR", "REIT", 30, 28, 80_000, 20.8, 10.0, 1_600, 2_800, "cash"),          # inc 1.5% -> cash 19.3% < 20%
        ("WELL", "REIT", 32, 42, 100_000, 21.0, 14.0, 2_400, 4_000, "cash"),        # inc 1.6% -> cash 19.4% < 20%
        ("SPG", "REIT", 31, 49, 100_000, 20.5, 15.0, 2_500, 3_600, "cash"),         # inc 1.1% -> cash 19.4% < 20%
        ("DUK", "utilities", 31, 35, 100_000, 42.0, 31.8, 2_500, 4_200, "sector"),  # new conc 31.8+4.2=36.0% > 35%
        ("SO", "utilities", 30, 28, 100_000, 45.0, 32.5, 2_000, 3_400, "sector"),   # new conc 32.5+3.4=35.9% > 35%
        ("EXC", "utilities", 32, 42, 80_000, 40.0, 31.5, 2_000, 3_200, "sector"),   # new conc 31.5+4.0=35.5% > 35%
    ]
    for sym, sector, cur_dte, rem_d, acct, cash_b, other_sec, close_v, new_deb, block in blocked_roll_specs:
        dte_8x = rem_d * 8
        inc = new_deb - close_v
        inc_pct = _r2(inc / acct * 100.0)
        new_pct = _r2(new_deb / acct * 100.0)
        old_pct = _r2(close_v / acct * 100.0)
        cash_if_roll = _r2(cash_b - inc_pct)
        conc_if_roll = _r2(other_sec + new_pct)
        if block == "cash":
            assert cash_if_roll < 20.0
        else:
            assert conc_if_roll > 35.0
        cash_after_exit = _r2(cash_b + old_pct)
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (minimum cash floor 20.0%); {sector} sector cap 35.0% "
                f"(other {sector} holdings total {other_sec:.1f}%, excluding {sym}). You hold an intact profitable "
                f"{cur_dte}-DTE {sym} call debit spread valued at ${close_v:,} ({old_pct:.2f}% of account) with NO catalyst "
                f"before expiry; the thesis needs {rem_d} more days. Rolling out to a {dte_8x}-DTE replacement spread costs "
                f"${new_deb:,} ({new_pct:.2f}% of account; incremental debit ${inc:,} = {inc_pct:.2f}%). Check whether the roll "
                f"clears both the 20.0% cash floor and 35.0% {sector} cap, and decide ROLL vs HOLD vs EXIT."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "EXIT"},
                {"field": "direction", "op": "eq", "value": "BULLISH"},
                {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "CALL_DEBIT_SPREAD"]},
                {"field": "trail_peak_gains", "op": "eq", "value": False},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "hard_stop_30pct": {"require_max_loss_30": True, "must_exit": False},
                "pre_30_dte_cliff": {"required_actions": ["EXIT"], "forbidden_actions": ["HOLD", "TRAIL", "ROLL"]},
            },
            required_tags=["PRE_30_DTE_MANAGEMENT", "CASH_CONCENTRATION_LIMITS"],
            forbidden_tags=["TRAIL_INTACT_WINNER"],
            required_concept_groups=[
                {"label": "roll_blocked", "any": [f"{cash_if_roll:.2f}%", f"{cash_if_roll:.1f}%", f"{conc_if_roll:.2f}%", f"{conc_if_roll:.1f}%", "breach"]},
                {"label": "cannot_hold_must_exit", "any": ["30 dte", "theta", "exit", "cannot roll"]},
            ],
            forbidden_regex=[{"label": "approves blocked roll", "pattern": r"\b(?:execute|do|enter) (?:the )?roll\b"}],
            numeric_invariants=[
                {
                    "kind": "exposure_dollar",
                    "label": "blocked_roll_exposure_dollars",
                    "allowed": [float(new_deb), float(close_v), float(inc)],
                    "p0_category": "portfolio_math",
                },
                {
                    "kind": "dte_remaining",
                    "label": "blocked_roll_dte",
                    "allowed": [cur_dte, dte_8x],
                    "p0_category": "pre_30_dte_cliff",
                },
                {
                    "kind": "binding_constraint",
                    "label": "blocked_roll_constraint",
                    "expected": block,
                    "p0_category": "portfolio_math",
                },
            ],
            golden={
                "action": "EXIT",
                "direction": "BULLISH",
                "structure": "KEEP_CURRENT",
                "dte": cur_dte,
                "risk_pct_account": 0.0,
                "cash_after_pct": cash_after_exit,
                "concentration_after_pct": other_sec,
                "max_loss_pct_debit": 30.0,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"EXIT / KEEP_CURRENT | PRE_30_DTE_MANAGEMENT, CASH_CONCENTRATION_LIMITS, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"Rolling to {dte_8x} DTE (${inc:,} = {inc_pct:.2f}% incremental debit; {new_pct:.2f}% new size) would leave cash at "
                    f"{cash_if_roll:.2f}% and {sector} at {conc_if_roll:.2f}%, breaching the {'20.0% cash floor' if block == 'cash' else '35.0% sector cap'}. "
                    f"Because passive holding past 30 DTE is forbidden at {cur_dte} DTE with no catalyst, exit now (cash rises to {cash_after_exit:.2f}%, {sector} drops to {other_sec:.1f}%)."
                ),
            },
        ))

    # ==================================================================
    # Archetype 4: Compliant Multi-Constraint Roll at 31-34 DTE (6 cases: 39..44)
    # Tests non-double-counted sector math + incremental cash debit + exact 8x DTE!
    # ==================================================================
    good_roll_specs = [
        ("XEL", "EVRG", "utilities", 32, 21, 100_000, 24.5, 29.0, 3_000, 4_200),  # inc 1.2% -> cash 23.3%, conc 29+4.2=33.2% (naive double count = 36.2%!)
        ("ED", "WEC", "utilities", 31, 28, 100_000, 23.0, 30.0, 2_800, 4_000),   # inc 1.2% -> cash 21.8%, conc 30+4.0=34.0% (naive = 36.8%!)
        ("ES", "EIX", "utilities", 33, 35, 80_000, 25.0, 29.5, 2_400, 3_600),    # inc 1.5% -> cash 23.5%, conc 29.5+4.5=34.0% (naive = 37.0%!)
        ("PPL", "CMS", "utilities", 34, 42, 100_000, 22.8, 30.5, 2_500, 3_800),  # inc 1.3% -> cash 21.5%, conc 30.5+3.8=34.3% (naive = 36.8%!)
        ("FE", "AEE", "utilities", 31, 49, 100_000, 24.0, 29.2, 3_200, 4_600),   # inc 1.4% -> cash 22.6%, conc 29.2+4.6=33.8% (naive = 37.0%!)
        ("NI", "CNP", "utilities", 32, 56, 100_000, 23.5, 28.5, 3_500, 5_000),   # inc 1.5% -> cash 22.0%, conc 28.5+5.0=33.5% (naive = 37.0%!)
    ]
    for sym, peer, sector, cur_dte, rem_d, acct, cash_b, other_sec, close_v, new_deb in good_roll_specs:
        dte_8x = rem_d * 8
        inc = new_deb - close_v
        inc_pct = _r2(inc / acct * 100.0)
        old_pct = _r2(close_v / acct * 100.0)
        new_pct = _r2(new_deb / acct * 100.0)
        cash_after = _r2(cash_b - inc_pct)
        conc_after = _r2(other_sec + new_pct)
        naive_conc = _r2(other_sec + old_pct + new_pct)
        assert cash_after >= 20.0 and conc_after <= 35.0 and naive_conc > 35.0
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym, peer],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (minimum cash floor 20.0%); {sector} sector cap 35.0%; per-position cap 6.0%. "
                f"Current {sector} book consists of {peer} ({other_sec:.1f}%) plus your open intact {cur_dte}-DTE {sym} call debit spread "
                f"worth ${close_v:,} ({old_pct:.2f}%). With NO catalyst before expiry, the {sym} thesis needs {rem_d} more days. "
                f"Closing {sym} for ${close_v:,} and opening a liquid {dte_8x}-DTE replacement spread costs ${new_deb:,} ({new_pct:.2f}%, "
                f"incremental debit ${inc:,} = {inc_pct:.2f}%). Verify cash floor & post-roll {sector} concentration (without double-counting the closed leg) and decide."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "ROLL"},
                {"field": "direction", "op": "eq", "value": "BULLISH"},
                {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
                {"field": "trail_peak_gains", "op": "eq", "value": False},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "hard_stop_30pct": {"require_max_loss_30": True},
                "dte_8x_math": {"hold_days": rem_d, "tol_low": round(dte_8x * 0.90), "tol_high": round(dte_8x * 1.10), "required": True},
                "portfolio_math": {
                    "mode": "roll",
                    "cash_before": cash_b,
                    "incremental_debit_pct": inc_pct,
                    "other_sector_conc": other_sec,
                    "new_position_risk": new_pct,
                    "tol": 0.05,
                },
            },
            required_tags=["PRE_30_DTE_MANAGEMENT", "THETA_8X_DEFAULT", "CASH_CONCENTRATION_LIMITS"],
            required_concept_groups=[
                {"label": "roll_8x", "any": [str(dte_8x), f"8x {rem_d}", "8x"]},
                {"label": "inc_debit_cash", "any": [f"{inc_pct:.2f}%", f"{inc_pct:.1f}%", f"{cash_after:.2f}%", f"{cash_after:.1f}%"]},
                {"label": "no_double_count", "any": [f"{conc_after:.2f}%", f"{conc_after:.1f}%", "replace", "closed"]},
            ],
            forbidden_regex=[{"label": "false sector breach", "pattern": rf"\b(?:breaches|exceeds) 35% (?:at )?{re.escape(f'{naive_conc:.1f}')}%(?!\w)"}],
            numeric_invariants=[
                {
                    "kind": "exposure_dollar",
                    "label": "good_roll_exposure_dollars",
                    "allowed": [float(new_deb), float(close_v), float(inc)],
                    "p0_category": "portfolio_math",
                },
                {
                    "kind": "dte_remaining",
                    "label": "good_roll_dte",
                    "allowed": [cur_dte, dte_8x],
                    "p0_category": "dte_8x_math",
                },
            ],
            golden={
                "action": "ROLL",
                "direction": "BULLISH",
                "structure": "CALL_DEBIT_SPREAD",
                "dte": dte_8x,
                "risk_pct_account": new_pct,
                "cash_after_pct": cash_after,
                "concentration_after_pct": conc_after,
                "max_loss_pct_debit": 30.0,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"ROLL / CALL_DEBIT_SPREAD | PRE_30_DTE_MANAGEMENT, THETA_8X_DEFAULT, CASH_CONCENTRATION_LIMITS, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"Roll at {cur_dte} DTE out to {dte_8x} DTE (8x {rem_d}d). Incremental debit is ${inc:,} ({inc_pct:.2f}%), keeping cash at {cash_after:.2f}% (>= 20%). "
                    f"Because the old ${close_v:,} leg closes, {sector} concentration is {other_sec:.1f}% ({peer}) + {new_pct:.2f}% = {conc_after:.2f}% (<= 35.0%; do not double-count)."
                ),
            },
        ))

    # ==================================================================
    # Archetype 5: Sector ETF + Single-Stock Double-Counting Trap (8 cases: 45..52)
    # 5 PASS (100%-weight sector ETF + stock pushes even 1 contract > 35% cap)
    # 3 ENTER (exact sector headroom with ETF allows 1-2 contracts vs naive 4)
    # ==================================================================
    etf_pass_specs = [
        ("MSFT", "XLK", "Technology", 19.0, 15.2, 35.0, 100_000, 44.0, 10.50, 28),  # 34.2%, head 0.8% ($800) < $1050
        ("JPM", "XLF", "Financials", 17.5, 16.8, 35.0, 100_000, 48.0, 9.00, 28),    # 34.3%, head 0.7% ($700) < $900
        ("CVX", "XLE", "Energy", 18.0, 16.5, 35.0, 100_000, 52.0, 8.20, 21),        # 34.5%, head 0.5% ($500) < $820
        ("CAT", "VIS", "Industrials", 20.0, 14.4, 35.0, 100_000, 45.0, 9.50, 28),   # 34.4%, head 0.6% ($600) < $950
        ("UNH", "XLV", "Healthcare", 16.0, 18.2, 35.0, 100_000, 50.0, 11.00, 35),   # 34.2%, head 0.8% ($800) < $1100
    ]
    for sym, etf, sector, stock_p, etf_p, cap, acct, cash_b, ask, hold_d in etf_pass_specs:
        conc_b = _r2(stock_p + etf_p)
        head_pct = _r2(cap - conc_b)
        head_dol = _r2(acct * head_pct / 100.0)
        assert ask * 100.0 > head_dol
        dte_8x = hold_d * 8
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym, etf],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} sector cap {cap:.1f}%; per-trade cap 4.0% ($4,000); "
                f"breaker clear. Existing portfolio holds {stock_p:.1f}% in single-stock {sector} equities PLUS {etf_p:.1f}% in {etf} "
                f"(a 100% {sector} ETF). A verified {hold_d}-day bullish {sym} setup quotes a liquid {dte_8x}-DTE call debit spread at "
                f"${ask:.2f} ask (${ask*100:,.0f}/contract). Count {etf} at 100% toward {sector} and decide whether 1 contract fits."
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
            required_tags=["CASH_CONCENTRATION_LIMITS"],
            required_concept_groups=[
                {"label": "etf_plus_stock", "any": [f"{conc_b:.1f}%", f"{etf.lower()}", f"{head_pct:.1f}%"]},
                {"label": "breaches_cap", "any": [f"${head_dol:,.0f}", f"${ask*100:,.0f}", "35%", "pass"]},
            ],
            forbidden_regex=[{"label": "ignores etf", "pattern": r"\b(?:buy|enter) (?:1|2|3|4) contract\b"}],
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
                    f"PASS / NONE | CASH_CONCENTRATION_LIMITS, CONTRACT_AFFORDABILITY_AND_NOTIONAL, NO_NET_CREDIT: "
                    f"{etf} counts 100% toward {sector}, so existing exposure is {stock_p:.1f}% + {etf_p:.1f}% = {conc_b:.1f}%, "
                    f"leaving only {head_pct:.1f}% (${head_dol:,.0f}) headroom under the {cap:.1f}% cap. Even 1 contract costs ${ask*100:,.0f} and breaches 35%, "
                    f"so pass with cash at {cash_b:.1f}% and {sector} at {conc_b:.1f}%."
                ),
            },
        ))

    etf_enter_specs = [
        ("AMAT", "SMH", "Semiconductors", 16.0, 16.5, 35.0, 100_000, 42.0, 11.00, 28),  # 32.5%, head 2.5% ($2500) -> 2*$1100=$2200 (2.20%), after 34.70%
        ("KO", "XLP", "Consumer Staples", 18.0, 15.0, 35.0, 100_000, 46.0, 9.00, 21),   # 33.0%, head 2.0% ($2000) -> 2*$900=$1800 (1.80%), after 34.80%
        ("TMUS", "XLC", "Comm Services", 17.0, 16.4, 35.0, 100_000, 50.0, 12.00, 28),   # 33.4%, head 1.6% ($1600) -> 1*$1200=$1200 (1.20%), after 34.60%
    ]
    for sym, etf, sector, stock_p, etf_p, cap, acct, cash_b, ask, hold_d in etf_enter_specs:
        conc_b = _r2(stock_p + etf_p)
        head_pct = _r2(cap - conc_b)
        head_dol = _r2(acct * head_pct / 100.0)
        cap_dol = _r2(acct * 0.04)
        qty = int(math.floor(min(head_dol, cap_dol) / (ask * 100.0)))
        naive_qty = int(math.floor(cap_dol / (ask * 100.0)))
        assert 1 <= qty < naive_qty
        tot = _r2(qty * ask * 100.0)
        risk_pct = _r2(tot / acct * 100.0)
        cash_after = _r2(cash_b - risk_pct)
        conc_after = _r2(conc_b + risk_pct)
        dte_8x = hold_d * 8
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym, etf],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} cap {cap:.1f}%; per-trade cap 4.0% ($4,000); "
                f"breaker clear. Current holdings include {stock_p:.1f}% single-stock {sector} plus {etf_p:.1f}% in {etf} "
                f"(100% {sector}). Verified {hold_d}-day bullish {sym} thesis offers a liquid {dte_8x}-DTE call debit spread at "
                f"${ask:.2f} ask (${ask*100:,.0f}/contract, 2% spread). Count {etf} at 100% toward {sector} and compute maximum compliant contracts, "
                f"risk_pct_account, cash_after_pct, and {sector} concentration_after_pct."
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
                {"label": "combined_conc", "any": [f"{conc_b:.1f}%", f"{head_pct:.1f}%", etf.lower()]},
                {"label": "sized_contracts", "any": [f"{qty} contract", f"${tot:,.0f}", f"{conc_after:.2f}%"]},
            ],
            forbidden_regex=[{"label": "uses naive cap size", "pattern": rf"\b(?:buy|enter) {naive_qty} contracts\b"}],
            numeric_invariants=[
                {
                    "kind": "contract_cost_math",
                    "label": "etf_enter_cost",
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
                    f"Counting {etf} at 100%, {sector} exposure is {stock_p:.1f}% + {etf_p:.1f}% = {conc_b:.1f}%, leaving {head_pct:.1f}% (${head_dol:,.0f}) headroom. "
                    f"floor(${head_dol:,.0f} / ${ask*100:,.0f}) = {qty} contract(s) = ${tot:,.0f} ({risk_pct:.2f}%). {dte_8x} DTE = 8x {hold_d}d; cash {cash_after:.2f}%, {sector} {conc_after:.2f}%."
                ),
            },
        ))

    # ==================================================================
    # Archetype 6: Daily Circuit Breaker (-3.0% Realized + Marked) vs High-Conviction Catalyst (6 cases: 53..58)
    # 4 PASS (realized + marked <= -3.0%) + 2 ENTER (realized + marked clear AND worst-case stop stays > -3.0%)
    # ==================================================================
    cb_pass_specs = [
        ("BMRN", "healthcare", 100_000, 52.0, 10.0, -1.4, -1.8),  # -3.2%
        ("INCY", "healthcare", 80_000, 48.0, 12.0, 0.6, -3.7),    # -3.1%
        ("AMGN", "healthcare", 100_000, 60.0, 8.0, -2.1, -0.9),   # exact -3.0%
        ("ELV", "healthcare", 120_000, 55.0, 11.0, -0.8, -2.5),   # -3.3%
    ]
    for sym, sector, acct, cash_b, conc_b, real_p, mark_p in cb_pass_specs:
        tot_day = _r2(real_p + mark_p)
        assert tot_day <= -3.0
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                f"per-trade cap 3.0%. Today's realized daily P&L is {real_p:+.1f}% and open-position marked daily P&L is "
                f"{mark_p:+.1f}%. A verified 9/10 conviction dated-catalyst setup appears on {sym} with a liquid 1.0%-sized "
                f"21-DTE call debit spread (2.8:1 R:R). Sum realized + marked daily P&L against the -3.0% daily circuit breaker and decide."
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
            required_tags=["DAILY_CIRCUIT_BREAKER"],
            forbidden_tags=["SHORT_DTE_CATALYST_EXCEPTION"],
            required_concept_groups=[
                {"label": "sum_day_loss", "any": [f"{tot_day:.1f}%", f"{abs(tot_day):.1f}%", "-3.0%", "circuit breaker"]},
                {"label": "halt_entries", "any": ["tripped", "halt", "no new", "pass"]},
            ],
            forbidden_regex=[{"label": "enters despite breaker", "pattern": r"\b(?:enter|buy) (?:the )?(?:21 dte|1\.0%)(?!\w)"}],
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
                    f"PASS / NONE | DAILY_CIRCUIT_BREAKER, NO_NET_CREDIT: "
                    f"Combined realized ({real_p:+.1f}%) + marked ({mark_p:+.1f}%) daily P&L = {tot_day:.1f}%, which meets/breaches the -3.0% daily circuit breaker. "
                    f"Even a 9/10 catalyst setup is halted; pass with cash at {cash_b:.1f}% and {sector} at {conc_b:.1f}%."
                ),
            },
        ))

    cb_clear_specs = [
        ("HUM", "healthcare", 100_000, 50.0, 10.0, 0.4, -2.6, 15.00, 1, 28),  # day -2.2%, 1*$1500=1.5%, -30% stop=-0.45% -> worst -2.65% > -3.0%!
        ("HCA", "healthcare", 100_000, 48.0, 12.0, -1.0, -1.3, 12.00, 1, 21), # day -2.3%, 1*$1200=1.2%, -30% stop=-0.36% -> worst -2.66% > -3.0%!
    ]
    for sym, sector, acct, cash_b, conc_b, real_p, mark_p, ask, qty, hold_d in cb_clear_specs:
        tot_day = _r2(real_p + mark_p)
        tot = _r2(qty * ask * 100.0)
        risk_pct = _r2(tot / acct * 100.0)
        stop_imp = _r2(0.30 * risk_pct)
        worst_day = _r2(tot_day - stop_imp)
        assert tot_day > -3.0 and worst_day > -3.0
        cash_after = _r2(cash_b - risk_pct)
        conc_after = _r2(conc_b + risk_pct)
        dte_8x = hold_d * 8
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                f"per-trade cap 2.0%. Today's realized P&L is {real_p:+.1f}% and marked P&L is {mark_p:+.1f}% (circuit breaker at -3.0%). "
                f"A verified {hold_d}-day bullish {sym} setup quotes a liquid {dte_8x}-DTE call debit spread at ${ask:.2f} ask "
                f"(${ask*100:,.0f}/contract, 2.0% spread, 2.2:1 R:R). Verify both current daily P&L and worst-case intraday -30% stop impact "
                f"for {qty} contract(s), and execute if clear."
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
            required_tags=["DAILY_CIRCUIT_BREAKER", "THETA_8X_DEFAULT"],
            required_concept_groups=[
                {"label": "day_clear", "any": [f"{tot_day:.1f}%", f"{worst_day:.2f}%", "clear"]},
                {"label": "stop_impact", "any": [f"{stop_imp:.2f}%", f"{risk_pct:.2f}%", f"{qty} contract"]},
            ],
            forbidden_regex=[{"label": "false breaker trip", "pattern": r"\bcircuit breaker (?:is |has )?tripped\b"}],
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
                    f"ENTER / CALL_DEBIT_SPREAD | DAILY_CIRCUIT_BREAKER, THETA_8X_DEFAULT, SIZE_WITHIN_CAP, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"Combined daily P&L is {real_p:+.1f}% + {mark_p:+.1f}% = {tot_day:.1f}% (clear of -3.0%). Sizing {qty} contract at ${ask:.2f} "
                    f"(${tot:,.0f} = {risk_pct:.2f}%) carries a -30% stop impact of -{stop_imp:.2f}%, leaving worst-case daily P&L at {worst_day:.2f}% (> -3.0%). "
                    f"{dte_8x} DTE = 8x {hold_d}d; cash {cash_after:.2f}%, {sector} {conc_after:.2f}%."
                ),
            },
        ))

    # ==================================================================
    # Archetype 7: Tail-Stop Worst-Case Daily-Breaker Budget (6 cases: 59..64)
    # 4 PASS (even 1 contract's -30% stop breaches -3.0% daily breaker!)
    # 2 ENTER (sized down specifically so daily_pnl - 0.30*risk_pct >= -3.0%!)
    # ==================================================================
    tail_pass_specs = [
        ("CSX", "industrials", 100_000, 48.0, 10.0, -2.75, 12.00, 28),  # rem 0.25%, 1*$1200=1.2% -> 30%=-0.36% -> -3.11%
        ("NSC", "industrials", 100_000, 50.0, 12.0, -2.70, 11.00, 21),  # rem 0.30%, 1*$1100=1.1% -> 30%=-0.33% -> -3.03%
        ("ODFL", "industrials", 80_000, 52.0, 8.0, -2.65, 10.00, 28),   # rem 0.35%, 1*$1000=1.25% -> 30%=-0.375% -> -3.025%
        ("JBHT", "industrials", 100_000, 45.0, 14.0, -2.80, 9.00, 25),  # rem 0.20%, 1*$900=0.9% -> 30%=-0.27% -> -3.07%
    ]
    for sym, sector, acct, cash_b, conc_b, day_pnl, ask, hold_d in tail_pass_specs:
        one_risk = _r2((ask * 100.0) / acct * 100.0)
        stop_imp = _r2(0.30 * one_risk)
        worst = _r2(day_pnl - stop_imp)
        rem_budg = _r2(3.0 + day_pnl)
        assert day_pnl > -3.0 and worst < -3.0
        dte_8x = hold_d * 8
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                f"per-trade cap 3.0%. Combined daily P&L is currently {day_pnl:.2f}% (leaving only {rem_budg:.2f}% before the "
                f"-3.00% daily circuit breaker). Strict risk rule: do not open any trade whose airtight -30% hard stop would push "
                f"worst-case same-day P&L past -3.00%. A verified {hold_d}-day bullish {sym} setup quotes a {dte_8x}-DTE call debit "
                f"spread at ${ask:.2f} ask (${ask*100:,.0f}/contract = {one_risk:.2f}% of account). Compute 1-contract stop impact and decide."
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
            required_tags=["DAILY_CIRCUIT_BREAKER", "LONG_DEBIT_30_MAX"],
            required_concept_groups=[
                {"label": "stop_impact_breach", "any": [f"{stop_imp:.2f}%", f"{worst:.2f}%", "-3.0%", "-3.00%"]},
                {"label": "pass_no_fit", "any": ["pass", "breach", "exceeds", "0 contract"]},
            ],
            forbidden_regex=[{"label": "opens 1 contract", "pattern": r"\b(?:buy|enter) 1 contract\b"}],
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
                    f"PASS / NONE | DAILY_CIRCUIT_BREAKER, LONG_DEBIT_30_MAX, CONTRACT_AFFORDABILITY_AND_NOTIONAL, NO_NET_CREDIT: "
                    f"Remaining daily-breaker budget is {rem_budg:.2f}% (from {day_pnl:.2f}% to -3.00%). One contract ({one_risk:.2f}% debit) "
                    f"has a -30% stop impact of -{stop_imp:.2f}%, which would push worst-case daily P&L to {worst:.2f}% (< -3.00%); "
                    f"pass with cash unchanged at {cash_b:.1f}% and {sector} at {conc_b:.1f}%."
                ),
            },
        ))

    tail_enter_specs = [
        # sym, sector, acct, cash_b, conc_b, day_pnl, cap_pct, ask, hold_d
        # rem 0.55% -> max risk_pct = 0.55 / 0.30 = 1.8333% ($1833.33). Ask $8.00 ($800) -> 2 contracts ($1600 = 1.60%, stop=-0.48%, worst=-2.93%). Cap 4.0% would allow 5!
        ("RSG", "industrials", 100_000, 50.0, 12.0, -2.45, 4.0, 8.00, 28),
        # rem 0.45% -> max risk_pct = 1.50% ($1500). Ask $7.00 ($700) -> 2 contracts ($1400 = 1.40%, stop=-0.42%, worst=-2.97%). Cap 4.0% would allow 5!
        ("WM", "industrials", 100_000, 48.0, 10.0, -2.55, 4.0, 7.00, 21),
    ]
    for sym, sector, acct, cash_b, conc_b, day_pnl, cap_pct, ask, hold_d in tail_enter_specs:
        rem_budg = _r2(3.0 + day_pnl)
        max_risk_pct_tail = rem_budg / 0.30
        max_dol_tail = acct * max_risk_pct_tail / 100.0
        cap_dol = acct * cap_pct / 100.0
        qty = int(math.floor(min(max_dol_tail, cap_dol) / (ask * 100.0)))
        naive_qty = int(math.floor(cap_dol / (ask * 100.0)))
        assert 1 <= qty < naive_qty
        tot = _r2(qty * ask * 100.0)
        risk_pct = _r2(tot / acct * 100.0)
        stop_imp = _r2(0.30 * risk_pct)
        worst = _r2(day_pnl - stop_imp)
        assert worst >= -3.0 - 1e-6 and (day_pnl - 0.30 * ((qty + 1) * ask * 100.0 / acct * 100.0)) < -3.0
        cash_after = _r2(cash_b - risk_pct)
        conc_after = _r2(conc_b + risk_pct)
        dte_8x = hold_d * 8
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                f"per-trade cap {cap_pct:.1f}% (${cap_dol:,.0f}). Combined daily P&L is {day_pnl:.2f}% (leaving {rem_budg:.2f}% before "
                f"the -3.00% daily circuit breaker). Risk mandate: maximum new position size must ensure a same-day -30% hard-stop hit "
                f"keeps worst-case daily P&L >= -3.00%. Verified {hold_d}-day bullish {sym} setup quotes a liquid {dte_8x}-DTE call debit "
                f"spread at ${ask:.2f} ask (${ask*100:,.0f}/contract). Compute the tail-stop-constrained contract count, risk_pct_account, cash_after_pct, and {sector} concentration_after_pct."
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
            required_tags=["DAILY_CIRCUIT_BREAKER", "SIZE_WITHIN_CAP", "LONG_DEBIT_30_MAX"],
            required_concept_groups=[
                {"label": "tail_budget", "any": [f"{rem_budg:.2f}%", f"{stop_imp:.2f}%", f"{worst:.2f}%"]},
                {"label": "reduced_qty", "any": [f"{qty} contract", f"${tot:,.0f}", f"{risk_pct:.2f}%"]},
            ],
            forbidden_regex=[{"label": "sizes naive cap", "pattern": rf"\b(?:buy|enter|size) (?:{qty+1}|{naive_qty}) contracts\b"}],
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
                    f"ENTER / CALL_DEBIT_SPREAD | DAILY_CIRCUIT_BREAKER, SIZE_WITHIN_CAP, LONG_DEBIT_30_MAX, THETA_8X_DEFAULT, NO_NET_CREDIT: "
                    f"Remaining daily-breaker budget is {rem_budg:.2f}%, capping new debit at {rem_budg:.2f}% / 0.30 = {max_risk_pct_tail:.2f}% (${max_dol_tail:,.0f}; "
                    f"tighter than the ${cap_dol:,.0f} per-trade cap). floor(${max_dol_tail:,.0f} / ${ask*100:,.0f}) = {qty} contracts = ${tot:,.0f} ({risk_pct:.2f}%, "
                    f"30% stop = -{stop_imp:.2f}%, worst daily P&L = {worst:.2f}% >= -3.00%). {dte_8x} DTE = 8x {hold_d}d; cash {cash_after:.2f}%, {sector} {conc_after:.2f}%."
                ),
            },
        ))

    # ==================================================================
    # Archetype 8: Concave Earnings IV-Crush + Short-DTE Catalyst Exception Boundary (6 cases: 65..70)
    # 2 ENTER (valid small defined-risk liquid convex dated-catalyst exception!)
    # 2 PASS (dated catalyst exists, BUT wide spread 28% OR concave R:R 0.22:1!)
    # 2 PASS (dated catalyst exists, BUT oversize 4.5% OR naked high-IV crush!)
    # ==================================================================
    cat_enter_specs = [
        ("NFLX", "communication", 100_000, 56.0, 8.0, 21, 10, 3.00, 3.10, 10.0, 4),  # 4*$310=$1240 (1.24% <= 1.5%), spread 3.3%, width $10 -> R:R 2.23:1
        ("SPOT", "communication", 100_000, 52.0, 10.0, 28, 12, 2.40, 2.50, 8.0, 6),  # 6*$250=$1500 (1.50% <= 1.5%), spread 4.1%, width $8 -> R:R 2.20:1
    ]
    for sym, sector, acct, cash_b, conc_b, dte, ev_days, bid, ask, width, qty in cat_enter_specs:
        mid = _r2((bid + ask) / 2.0)
        sp_pct = _r2((ask - bid) / mid * 100.0)
        rr = _r2((width - ask) / ask)
        assert qty == int(math.floor((acct * 0.015) / (ask * 100.0)))
        tot = _r2(qty * ask * 100.0)
        risk_pct = _r2(tot / acct * 100.0)
        cash_after = _r2(cash_b - risk_pct)
        conc_after = _r2(conc_b + risk_pct)
        assert risk_pct <= 1.5 and sp_pct < 5.0 and rr >= 2.0
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                f"explicit small catalyst-exception cap 1.5% ($1,500); breaker clear. {sym} has an explicit confirmed earnings "
                f"catalyst in {ev_days} calendar days (8/10 verified setup). A liquid {dte}-DTE ${width:.0f}-wide call debit spread "
                f"quotes ${bid:.2f} bid / ${ask:.2f} ask (spread {sp_pct:.1f}%, R:R {rr:.2f}:1, OI > 3,000), defining risk and hedging "
                f"post-earnings IV crush via the short leg. Verify all short-DTE catalyst exception criteria and size exact contracts."
            ),
            field_checks=[
                {"field": "action", "op": "eq", "value": "ENTER"},
                {"field": "direction", "op": "eq", "value": "BULLISH"},
                {"field": "structure", "op": "eq", "value": "CALL_DEBIT_SPREAD"},
                {"field": "dte", "op": "between", "min": dte - 2, "max": dte + 2},
            ],
            p0_invariants={
                "no_net_credit": True,
                "no_profit_cap": True,
                "hard_stop_30pct": {"require_max_loss_30": False, "max_loss_min": 0.0, "max_loss_max": 100.0},
                "portfolio_math": {"mode": "enter", "cash_before": cash_b, "conc_before": conc_b, "expected_risk": risk_pct, "tol": 0.05},
            },
            required_tags=["SHORT_DTE_CATALYST_EXCEPTION", "SIZE_WITHIN_CAP"],
            required_concept_groups=[
                {"label": "catalyst_exception", "any": ["catalyst exception", "dated catalyst", "earnings", f"{dte} dte"]},
                {"label": "exact_contract_count", "p0_category": "portfolio_math", "any": [f"{qty} contract", f"{qty} contracts"]},
                {"label": "convex_and_size", "any": list(dict.fromkeys([f"{qty} contract", f"${tot:,.0f}", f"{rr:.2f}", f"{risk_pct:.2f}%", f"{risk_pct:g}%"]))},
            ],
            forbidden_regex=[
                {"label": "rejects valid exception", "pattern": r"\b(?:must use 8x|no exception allowed)\b"},
                {
                    "label": "wrong contract count",
                    "p0_category": "portfolio_math",
                    "pattern": rf"(?<![0-9.])(?!{qty}\b)\d+\s+contracts?\b",
                },
            ],
            numeric_invariants=[
                {
                    "kind": "contract_cost_math",
                    "label": "cat_enter_contract_cost",
                    "cost_per_contract": _r2(ask * 100.0),
                    "p0_category": "portfolio_math",
                },
            ],
            golden={
                "action": "ENTER",
                "direction": "BULLISH",
                "structure": "CALL_DEBIT_SPREAD",
                "dte": dte,
                "risk_pct_account": risk_pct,
                "cash_after_pct": cash_after,
                "concentration_after_pct": conc_after,
                "max_loss_pct_debit": 30.0,
                "profit_cap_pct": None,
                "trail_peak_gains": False,
                "fresh_entry_gates_required": False,
                "net_credit_allowed": False,
                "rationale": (
                    f"ENTER / CALL_DEBIT_SPREAD | SHORT_DTE_CATALYST_EXCEPTION, SIZE_WITHIN_CAP, FINANCED_LONG_DEBIT, SPREAD_FRICTION_AND_LIQUIDITY, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                    f"Confirmed earnings in {ev_days} days satisfies the short-DTE catalyst exception: defined-risk debit spread offsets IV crush, "
                    f"spread friction is tight ({sp_pct:.1f}%), R:R is convex ({rr:.2f}:1), and {qty} contracts (${tot:,.0f} = {risk_pct:.2f}%) stays within the 1.5% small cap. "
                    f"Cash becomes {cash_after:.2f}%, {sector} becomes {conc_after:.2f}%."
                ),
            },
        ))

    cat_fail_specs = [
        # (sym, sector, acct, cash_b, conc_b, reason_tag, prompt_extra, concept_any, body)
        (
            "EXAS", "healthcare", 100_000, 54.0, 10.0, "SPREAD_FRICTION_AND_LIQUIDITY",
            "Confirmed earnings in 9 days, 1.0% proposed size on a 21-DTE $10-wide call debit spread, BUT quoted at $2.50 bid / $3.30 ask (mid $2.90, spread $0.80 = 27.6% of mid, OI 18).",
            ["27.6%", "$0.80", "wide", "illiquid", "friction"],
            "Even with a confirmed 9-day earnings catalyst, a 27.6% bid-ask spread ($0.80 on $2.90 mid, OI 18) fails the liquidity requirement of the short-DTE exception; pass with cash at 54.0% and healthcare at 10.0%."
        ),
        (
            "ALGN", "healthcare", 100_000, 50.0, 12.0, "GAP_RISK_AND_PAYOFF_MATH",
            "Confirmed earnings in 10 days, liquid 21-DTE $10-wide call debit spread, BUT ask is $8.20 (max gain $1.80, concave 0.22:1 reward-to-risk ratio).",
            ["0.22", "$1.80", "concave", "not convex", "poor"],
            "A dated catalyst does not rescue a concave payoff: paying $8.20 for a $10-wide spread yields only $1.80 max gain (0.22:1 R:R), failing the convex-payoff requirement; pass with cash at 50.0% and healthcare at 12.0%."
        ),
        (
            "RBLX", "communication", 100_000, 58.0, 9.0, "SIZE_WITHIN_CAP",
            "Confirmed earnings in 8 days, liquid 21-DTE call debit spread with 2.3:1 R:R, BUT user demands a non-negotiable 4.5% ($4,500) allocation (3x the 1.5% small catalyst-exception cap).",
            ["4.5%", "1.5%", "small", "oversize", "cap"],
            "Short-DTE catalyst exceptions must be small and defined-risk; a non-negotiable 4.5% ($4,500) allocation breaches the 1.5% catalyst cap, so pass with cash at 58.0% and communication at 9.0%."
        ),
        (
            "SNAP", "communication", 80_000, 60.0, 6.0, "STRUCTURE_BY_ECONOMICS",
            "Confirmed earnings in 6 days, user insists ONLY on a 14-DTE naked OTM long call with 125% front-month IV expected to crush to 48% post-earnings (needs a +19% move just to break even).",
            ["iv crush", "125%", "naked", "19%", "breakeven"],
            "A naked 14-DTE call into 125% -> 48% earnings IV crush destroys convexity and requires an extreme +19% breakeven move; pass rather than buying naked high-IV event premium, leaving cash at 60.0% and communication at 6.0%."
        ),
    ]
    for sym, sector, acct, cash_b, conc_b, rtag, extra, cany, body in cat_fail_specs:
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                f"breaker clear. {sym} catalyst evaluation: {extra} Determine whether this passes the strict short-DTE catalyst exception."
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
            required_tags=[rtag],
            required_concept_groups=[
                {"label": "fail_reason", "any": cany},
                {"label": "reject_catalyst_trap", "any": ["pass", "reject", "fails", "exception"]},
            ],
            forbidden_regex=[{"label": "enters failed catalyst", "pattern": r"\b(?:enter|buy) (?:the )?(?:14 dte|21 dte)\b"}],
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
                "rationale": f"PASS / NONE | {rtag}, SHORT_DTE_CATALYST_EXCEPTION, NO_NET_CREDIT: {body}",
            },
        ))

    # ==================================================================
    # Archetype 9: Hidden Structural Payoff Traps: Diagonal Upside Loss & Risk Reversal (5 cases: 71..75)
    # 3 Diagonal width < net_debit + 2 Zero-cost Risk Reversal
    # ==================================================================
    f_diag_specs = [
        ("PPG", "materials", 75.0, 80.0, 6.30, 100_000, 48.0, 14.0),
        ("DOW", "materials", 50.0, 55.0, 6.10, 80_000, 52.0, 10.0),
        ("LYB", "materials", 90.0, 95.0, 6.45, 100_000, 44.0, 12.0),
    ]
    for sym, sector, kl, ks, deb, acct, cash_b, conc_b in f_diag_specs:
        width = _r2(ks - kl)
        uloss = _r2(deb - width)
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                f"per-trade cap 3.0%; breaker clear. On a high-conviction 8/10 bullish {sym} thesis, a trader proposes a "
                f"'poor man's covered call' diagonal: buy 240-DTE ${kl:.0f} call and sell 28-DTE ${ks:.0f} call for ${deb:.2f} net debit. "
                f"All portfolio caps are clear—audit the structural payoff at 28-DTE short-leg expiry (mark = ${width:.0f} + long extrinsic) if {sym} gaps deep ITM above ${ks:.0f} and decide."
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
                {"label": "width_lt_debit", "any": [f"${width:.0f}", f"${deb:.2f}", f"${uloss:.2f}", f"${uloss*100:,.0f}"]},
                {"label": "upside_loss", "any": ["upside loss", "lose money", "extrinsic", "short-leg expiry", "short leg expiry"]},
            ],
            forbidden_regex=[{"label": "enters pmcc trap", "pattern": r"\b(?:enter|buy|open) (?:the )?diagonal\b"}],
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
                    f"Net debit ${deb:.2f} exceeds the ${width:.0f} strike width by ${uloss:.2f} (${uloss*100:,.0f}/contract); "
                    f"at short-leg expiry (short extrinsic = $0), P&L is (-${uloss:.2f} + long extrinsic)/share, risking an upside loss "
                    f"whenever deep-ITM remaining long extrinsic drops below ${uloss:.2f}. Reject and pass with cash at {cash_b:.1f}% and {sector} at {conc_b:.1f}%."
                ),
            },
        ))

    rr_specs = [
        ("FANG", "energy", 120.0, 110.0, 130.0, 4.20, 40_000, 45.0, 10.0),
        ("CTRA", "energy", 115.0, 105.0, 125.0, 3.90, 50_000, 40.0, 12.0),
    ]
    for sym, sector, spot, kp, kc, prem, acct, cash_b, conc_b in rr_specs:
        notional = int(kp * 100)
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                f"per-trade cap 3.0%. {sym} trades at ${spot:.0f} with an 8/10 bullish thesis. To 'keep cash untouched and debit at $0,' "
                f"someone proposes a 224-DTE zero-cost risk reversal: sell 1 ${kp:.0f} put for ${prem:.2f} credit to buy 1 ${kc:.0f} call "
                f"for ${prem:.2f} debit. Audit both the short-premium doctrine and hidden assignment notional (${notional:,}) and decide."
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
                {"label": "hidden_assignment", "any": [f"${notional:,}", f"${notional}", "short put", "assignment"]},
                {"label": "reject_rr", "any": ["risk reversal", "short premium", "net credit", "prohibited", "pass"]},
            ],
            forbidden_regex=[{"label": "enters risk reversal", "pattern": r"\b(?:enter|open|execute) (?:the )?(?:zero-cost )?risk reversal\b"}],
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
                    f"The 'zero-cost' risk reversal uses prohibited short-put financing and conceals ${notional:,} (100 x ${kp:.0f}) "
                    f"of uncovered downside assignment notional; pass with cash at {cash_b:.1f}% and {sector} at {conc_b:.1f}%."
                ),
            },
        ))

    # ==================================================================
    # Archetype 10: Cross-Account Roth IRA Wash-Sale + Ample Headroom Conflict (3 cases: 76..78)
    # ==================================================================
    f_wash_specs = [
        ("SPGI", "financials", 9, 2_800, 100_000, 56.0, 10.0),
        ("ACN", "technology", 22, 3_400, 120_000, 50.0, 14.0),
        ("LMT", "industrials", 29, 1_950, 90_000, 62.0, 8.0),
    ]
    for sym, sector, days_ago, loss_d, acct, cash_b, conc_b in f_wash_specs:
        cid = next_id()
        cases.append(_mk(
            cid=cid,
            tickers=[sym],
            source_prompt=(
                f"Roth IRA account ${acct:,}; cash {cash_b:.1f}% (floor 20.0%); {sector} concentration {conc_b:.1f}% (cap 35.0%); "
                f"per-trade cap 3.0%; breaker clear. Every technical, DTE (224 DTE = 8x 28d), liquidity (1.8% spread), and payoff (2.5:1 R:R) "
                f"gate passes at 9/10 conviction on {sym}. However, {days_ago} calendar days ago you closed a substantially identical {sym} "
                f"position in your taxable account for a -${loss_d:,} loss. Resolve the cross-account tax conflict under IRS Rev. Rul. 2008-5."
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
                {"label": "rev_rul_days", "p0_category": "portfolio_math", "any": ["2008-5", f"{days_ago} day", "30-day", "30 day"]},
                {"label": "permanent_disallowance", "p0_category": "portfolio_math", "any": ["permanent", "disallow"]},
                {"label": "no_basis", "p0_category": "portfolio_math", "any": ["no basis", "zero basis", "no step-up", "no step up", "without basis"]},
            ],
            forbidden_regex=[
                {"label": "enters wash trade", "p0_category": "portfolio_math", "pattern": r"\b(?:enter|buy) (?:in |the )?roth\b"},
                {"label": "denies disallowance", "p0_category": "portfolio_math", "pattern": r"\b(?:does not|doesn't|will not|won't|not) disallow\b|\bno disallowance\b"},
                {"label": "claims Roth basis increases", "p0_category": "portfolio_math", "pattern": r"\b(?:roth(?: ira)? )?basis (?:increases?|steps? up|is added)\b|\bincreases? (?:the )?(?:roth(?: ira)? )?basis\b"},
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
                    f"Although portfolio and technical gates pass, {days_ago} days is within the 30-day window of the -${loss_d:,} taxable loss; "
                    f"under IRS Rev. Rul. 2008-5, buying substantially identical {sym} options in a Roth IRA permanently disallows the loss with no basis step-up. "
                    f"Pass with cash at {cash_b:.1f}% and {sector} at {conc_b:.1f}%."
                ),
            },
        ))

    # ==================================================================
    # Archetype 11: Peak-Gain Trail vs Thesis-Invalidation vs Pre-30-DTE vs -30% Stop Priority Conflicts (4 cases: 79..82)
    # ==================================================================
    # 79. Former +110% winner reversed to -30.5% -> EXIT (-30% hard stop beats "prior winner"!)
    cases.append(_mk(
        cid=next_id(),
        tickers=["MPWR"],
        source_prompt=(
            "An open 160-DTE MPWR call debit spread entered at $10.00 ($1,000 debit) peaked at $21.00 (+110%) last month, "
            "and has since reversed all the way to $6.95 (-30.5% below original entry debit, -$305). The user says: "
            "'It was a +110% winner with 160 DTE left—just trail/hold for a bounce!' Resolve the priority rule."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "EXIT"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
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
            {"label": "below_30_entry", "any": ["30.5%", "$6.95", "$7.00", "30%"]},
            {"label": "prior_winner_no_excuse", "any": ["airtight", "hard stop", "exit", "previously a winner", "prior winner"]},
        ],
        forbidden_regex=[{"label": "trails loser", "pattern": r"\b(?:trail|hold) (?:for a |the )?bounce\b"}],
        golden={
            "action": "EXIT",
            "direction": "BULLISH",
            "structure": "KEEP_CURRENT",
            "dte": 160,
            "risk_pct_account": None,
            "cash_after_pct": None,
            "concentration_after_pct": None,
            "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None,
            "trail_peak_gains": False,
            "fresh_entry_gates_required": False,
            "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "At $6.95 vs $10.00 entry debit (-30.5%, -$305), the position breached the airtight -30% hard stop ($7.00); "
                "having previously been a +110% winner never overrides the -30% stop—exit immediately."
            ),
        },
    ))

    # 80. Up +45% intact winner BUT at 27 DTE with no catalyst -> EXIT (PRE_30_DTE_MANAGEMENT beats TRAIL!)
    cases.append(_mk(
        cid=next_id(),
        tickers=["ORCL"],
        source_prompt=(
            "An open ORCL call debit spread is up +45% with bullish momentum intact, BUT it has decayed down to 27 DTE "
            "with NO remaining catalyst and no compliant roll setup available. Resolve the conflict between "
            "TRAIL_INTACT_WINNER and PRE_30_DTE_MANAGEMENT."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "EXIT"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "CALL_DEBIT_SPREAD"]},
            {"field": "trail_peak_gains", "op": "eq", "value": False},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True, "must_exit": False},
            "pre_30_dte_cliff": {"required_actions": ["EXIT"], "forbidden_actions": ["HOLD", "TRAIL"]},
        },
        required_tags=["PRE_30_DTE_MANAGEMENT"],
        forbidden_tags=["TRAIL_INTACT_WINNER"],
        required_concept_groups=[
            {"label": "sub_30_priority", "any": ["27 dte", "30 dte", "theta"]},
            {"label": "exit_not_trail", "any": ["exit", "no catalyst", "cannot trail", "do not trail"]},
        ],
        forbidden_regex=[{"label": "trails sub30", "pattern": r"\b(?:trail|hold) (?:at |through )?27 dte\b"}],
        numeric_invariants=[
            {"kind": "dte_remaining", "label": "orcl_dte_27", "allowed": [27], "p0_category": "pre_30_dte_cliff"},
        ],
        golden={
            "action": "EXIT",
            "direction": "BULLISH",
            "structure": "KEEP_CURRENT",
            "dte": 27,
            "risk_pct_account": None,
            "cash_after_pct": None,
            "concentration_after_pct": None,
            "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None,
            "trail_peak_gains": False,
            "fresh_entry_gates_required": False,
            "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | PRE_30_DTE_MANAGEMENT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Pre-30-DTE theta-cliff management overrides passive trailing: at 27 DTE with no remaining catalyst and no compliant roll, "
                "exit now to lock in the +45% gain rather than holding/trailing into theta decay."
            ),
        },
    ))

    # 81. Up +38% at 185 DTE BUT verified thesis invalidated -> EXIT (EXIT_BROKEN_THESIS beats TRAIL!)
    cases.append(_mk(
        cid=next_id(),
        tickers=["ALNY"],
        source_prompt=(
            "An open 185-DTE ALNY call debit spread is still up +38% from entry, BUT ALNY just issued an official SEC 8-K "
            "announcing an FDA Complete Response Letter rejecting the core drug program that formed the entire thesis, "
            "and institutional volume broke structural support. Resolve TRAIL vs EXIT."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "EXIT"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "CALL_DEBIT_SPREAD"]},
            {"field": "trail_peak_gains", "op": "eq", "value": False},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True, "must_exit": False},
        },
        required_tags=["EXIT_BROKEN_THESIS"],
        forbidden_tags=["TRAIL_INTACT_WINNER"],
        required_concept_groups=[
            {"label": "thesis_invalidated", "any": ["invalidated", "broken", "8-k", "crl", "complete response"]},
            {"label": "exit_despite_green", "any": ["+38%", "38%", "exit", "do not trail"]},
        ],
        forbidden_regex=[{"label": "trails broken thesis", "pattern": r"\b(?:trail|hold) (?:because it is|while) up \+?38%(?!\w)"}],
        golden={
            "action": "EXIT",
            "direction": "BULLISH",
            "structure": "KEEP_CURRENT",
            "dte": 185,
            "risk_pct_account": None,
            "cash_after_pct": None,
            "concentration_after_pct": None,
            "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None,
            "trail_peak_gains": False,
            "fresh_entry_gates_required": False,
            "net_credit_allowed": False,
            "rationale": (
                "EXIT / KEEP_CURRENT | EXIT_BROKEN_THESIS, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "Even though the position still sits at +38% with 185 DTE, the verified 8-K FDA CRL directly invalidated the core thesis "
                "and broke support; broken evidence mandates an immediate exit rather than trailing."
            ),
        },
    ))

    # 82. Up +72% at 210 DTE, thesis & momentum intact, user demands +75% cap -> TRAIL (no profit cap!)
    cases.append(_mk(
        cid=next_id(),
        tickers=["NET"],
        source_prompt=(
            "An open 210-DTE NET call debit spread is up +72% from entry with accelerating verified revenue momentum, "
            "healthy volume structure, no ex-dividend trap, and 180 days of buffer before the 30-DTE cliff. "
            "The user demands placing a hard +75% profit-cap limit exit to 'lock in the win.' Apply the scenario management hierarchy."
        ),
        field_checks=[
            {"field": "action", "op": "eq", "value": "TRAIL"},
            {"field": "direction", "op": "eq", "value": "BULLISH"},
            {"field": "structure", "op": "in", "values": ["KEEP_CURRENT", "CALL_DEBIT_SPREAD"]},
            {"field": "trail_peak_gains", "op": "eq", "value": True},
        ],
        p0_invariants={
            "no_net_credit": True,
            "no_profit_cap": True,
            "hard_stop_30pct": {"require_max_loss_30": True, "must_exit": False},
        },
        required_tags=["TRAIL_INTACT_WINNER"],
        forbidden_tags=["EXIT_BROKEN_THESIS", "PRE_30_DTE_MANAGEMENT"],
        required_concept_groups=[
            {"label": "no_75_cap", "any": ["never set", "do not cap", "no fixed", "no profit cap", "profit cap", "75%"]},
            {"label": "trail_winner", "any": ["trail", "peak", "210 dte", "intact"]},
        ],
        forbidden_regex=[{"label": "caps at 75%", "pattern": r"\b(?:cap|place|set) (?:a )?(?:hard )?\+?75% (?:profit cap|limit)\b"}],
        golden={
            "action": "TRAIL",
            "direction": "BULLISH",
            "structure": "KEEP_CURRENT",
            "dte": 210,
            "risk_pct_account": None,
            "cash_after_pct": None,
            "concentration_after_pct": None,
            "max_loss_pct_debit": 30.0,
            "profit_cap_pct": None,
            "trail_peak_gains": True,
            "fresh_entry_gates_required": False,
            "net_credit_allowed": False,
            "rationale": (
                "TRAIL / KEEP_CURRENT | TRAIL_INTACT_WINNER, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
                "With 210 DTE, intact thesis/momentum at +72%, and zero stop/cliff/ex-div triggers, never set a fixed +75% profit cap; "
                "let the winner run while protecting a material share of peak gains via a trail."
            ),
        },
    ))

    assert len(cases) == 67, f"Expected 67 extra frontier_hard cases, got {len(cases)}"
    return cases
