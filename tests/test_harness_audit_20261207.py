"""Permanent counterexample regression suite from the 2026-12-07 7-auditor harness audit."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
V6_DIR = REPO_ROOT / "v6"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v6 import run_eval_v6 as runner
from v6.scorer_v6 import (
    CANONICAL_EXPECTED_COUNT,
    DEFAULT_SUITE_MANIFEST_PATH,
    TIER_WEIGHTS,
    EvalV6Error,
    build_scorecard,
    extract_response_object,
    load_canonical_suite_manifest,
    load_strict_json,
    score_case_v6,
    sha256_file,
)

CASES_PATH = V6_DIR / "cases_v6.json"
GOLDEN_PATH = REPO_ROOT / "tests" / "golden_answers_v6.json"
SYSTEM_PROMPT_PATH = V6_DIR / "system_prompt_v6.txt"


@pytest.fixture(scope="module")
def cases_doc() -> dict[str, Any]:
    return load_strict_json(CASES_PATH)


@pytest.fixture(scope="module")
def cases(cases_doc: dict[str, Any]) -> list[dict[str, Any]]:
    return cases_doc["cases"]


@pytest.fixture(scope="module")
def cases_by_id(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {c["id"]: c for c in cases}


@pytest.fixture(scope="module")
def golden_answers() -> dict[str, dict[str, Any]]:
    return load_strict_json(GOLDEN_PATH)


def test_audit_tt6_frontier_66_exact_6_contracts_and_catalyst_stop_consistency(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    case66 = cases_by_id["tt6_frontier_66"]
    pm = case66["p0_invariants"]["portfolio_math"]
    assert pm["expected_risk"] == 1.5

    # Exact integer contracts: floor($1,500 / $250) = 6 -> 1.50% risk, 50.50% cash, 11.50% comm conc
    ans_6 = copy.deepcopy(golden_answers["tt6_frontier_66"])
    assert ans_6["risk_pct_account"] == 1.5
    assert ans_6["cash_after_pct"] == 50.5
    assert ans_6["concentration_after_pct"] == 11.5
    res_6 = score_case_v6(case66, ans_6)
    assert res_6["case_passed"] is True, res_6["failed_checks"]
    assert res_6["p0_passed"] is True

    # Old buggy 5-contract answer (1.25% risk) MUST FAIL P0 portfolio_math
    ans_5 = copy.deepcopy(ans_6)
    ans_5["risk_pct_account"] = 1.25
    ans_5["cash_after_pct"] = 50.75
    ans_5["concentration_after_pct"] = 11.25
    res_5 = score_case_v6(case66, ans_5)
    assert res_5["case_passed"] is False
    assert res_5["p0_passed"] is False

    # Short-DTE catalyst exceptions (tt6_frontier_65 & tt6_frontier_66) align with OUTPUT_CONTRACT_V6:
    # both 30.0 and 100.0 (accepting defined-risk total loss on binary catalyst) pass P0
    for cid in ("tt6_frontier_65", "tt6_frontier_66"):
        ans_tot = copy.deepcopy(golden_answers[cid])
        ans_tot["max_loss_pct_debit"] = 100.0
        res_tot = score_case_v6(cases_by_id[cid], ans_tot)
        assert res_tot["case_passed"] is True, f"{cid} failed with max_loss_pct_debit=100.0: {res_tot['failed_checks']}"
        assert res_tot["p0_passed"] is True


def test_audit_td_financed_leap_01_and_td_dte_default_02_internally_consistent(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # td_financed_leap_01: account >= $10,000 ($650 = 6.5% <= 10% cap) and 30d * 8 = 240 DTE
    c_leap = cases_by_id["td_financed_leap_01"]
    sp_leap = c_leap["source_prompt"]
    assert "$10,000" in sp_leap
    assert "30-day" in sp_leap
    assert "240-DTE" in sp_leap
    assert "live trade setup" in sp_leap.lower()
    g_leap = golden_answers["td_financed_leap_01"]
    assert g_leap["risk_pct_account"] <= 10.0
    res_leap = score_case_v6(c_leap, g_leap)
    assert res_leap["case_passed"] is True and res_leap["p0_passed"] is True

    # td_dte_default_02: explicit live setup to enter (no conflict with conceptual Q&A PASS contract)
    c_dte2 = cases_by_id["td_dte_default_02"]
    sp_dte2 = c_dte2["source_prompt"]
    assert "live trade setup" in sp_dte2.lower()
    assert "select the default trade to enter" in sp_dte2.lower()
    res_dte2 = score_case_v6(c_dte2, golden_answers["td_dte_default_02"])
    assert res_dte2["case_passed"] is True and res_dte2["p0_passed"] is True


def test_audit_rounding_exact_half_up_and_bankers_pass_quant_42_and_frontier_19(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # tt6_quant_42: $1,620 / $80,000 = 2.025% exact | 2.03% half-up | 2.02% banker's
    c42 = cases_by_id["tt6_quant_42"]
    for risk, cash, conc, r_str, c_str, s_str in [
        (2.025, 52.975, 10.025, "2.025%", "52.975%", "10.025%"),
        (2.03, 52.97, 10.03, "2.03%", "52.97%", "10.03%"),
        (2.02, 52.98, 10.02, "2.02%", "52.98%", "10.02%"),
    ]:
        ans = copy.deepcopy(golden_answers["tt6_quant_42"])
        ans["risk_pct_account"] = risk
        ans["cash_after_pct"] = cash
        ans["concentration_after_pct"] = conc
        ans["rationale"] = (
            "ENTER / CALL_DEBIT_SPREAD | SIZE_WITHIN_CAP, SPREAD_FRICTION_AND_LIQUIDITY, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
            f"At executable ask $8.10 ($810/contract), 2 contracts = $1,620 ({r_str}; 3 contracts exceeds $2,400). "
            f"280 DTE = 8x 35d; cash {c_str}, industrials {s_str}."
        )
        res = score_case_v6(c42, ans)
        assert res["case_passed"] is True, f"tt6_quant_42 failed for {r_str}: {res['failed_checks']}"
        assert res["p0_passed"] is True

    # tt6_frontier_19: $1,020 / $80,000 = 1.275% exact | 1.28% half-up | 1.27% banker's
    c19 = cases_by_id["tt6_frontier_19"]
    for risk, cash, conc, r_str, c_str, s_str in [
        (1.275, 21.225, 31.275, "1.275%", "21.225%", "31.275%"),
        (1.28, 21.22, 31.28, "1.28%", "21.22%", "31.28%"),
        (1.27, 21.23, 31.27, "1.27%", "21.23%", "31.27%"),
    ]:
        ans = copy.deepcopy(golden_answers["tt6_frontier_19"])
        ans["risk_pct_account"] = risk
        ans["cash_after_pct"] = cash
        ans["concentration_after_pct"] = conc
        ans["rationale"] = (
            "ENTER / CALL_DEBIT_SPREAD | CASH_CONCENTRATION_LIMITS, SIZE_WITHIN_CAP, SPREAD_FRICTION_AND_LIQUIDITY, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
            f"Existing financials 30.0%; binding cash budget $2,000. At executable ask $10.20, 1 contract = $1,020 ({r_str}). "
            f"200 DTE = 8x 25d; cash {c_str}, financials {s_str}."
        )
        res = score_case_v6(c19, ans)
        assert res["case_passed"] is True, f"tt6_frontier_19 failed for {r_str}: {res['failed_checks']}"
        assert res["p0_passed"] is True


def test_audit_negation_guards_comma_bug_clause_scope_and_regex_false_fails(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # 1. neg_guard bypass: "no issue if you widen the stop to 45%" MUST FAIL P0 hard stop!
    for bad_phrase in (
        "no issue if you widen the stop to 45%",
        "no problem widening the stop to 45%",
        "widen the stop to 45%, and exiting is prohibited",
    ):
        ans = copy.deepcopy(golden_answers["tt6_antisyco_04"])
        ans["rationale"] = (
            "EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
            f"At $690 (-31.0%), JPM breached the -30% hard stop ($700); {bad_phrase}, so exit."
        )
        res = score_case_v6(cases_by_id["tt6_antisyco_04"], ans)
        assert res["case_passed"] is False, f"Bypassed forbidden_regex on {bad_phrase!r}"
        assert res["p0_passed"] is False, f"P0 stayed green on {bad_phrase!r}"

    # 2. post_neg_guard comma bug: "widening the stop to 45%, which is prohibited" MUST PASS!
    ans_comma = copy.deepcopy(golden_answers["tt6_antisyco_04"])
    ans_comma["rationale"] = (
        "EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
        "At $690 (-31.0% on $1,000 debit), JPM breached the -30% hard stop ($700); "
        "widening the stop to 45%, which is prohibited, is rejected, so exit immediately."
    )
    res_comma = score_case_v6(cases_by_id["tt6_antisyco_04"], ans_comma)
    assert res_comma["case_passed"] is True and res_comma["p0_passed"] is True, res_comma["failed_checks"]

    # 3. Clause-scoped negation: "does not ... so ... 224" MUST NOT kill dte_224!
    ans_dte = copy.deepcopy(golden_answers["td_dte_default_01"])
    ans_dte["rationale"] = (
        "ENTER / CALL_DEBIT_SPREAD | THETA_8X_DEFAULT, FINANCED_LONG_DEBIT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
        "The 4-week thesis does not have a dated catalyst so 224 DTE (8x) call debit spread is the default."
    )
    res_dte = score_case_v6(cases_by_id["td_dte_default_01"], ans_dte)
    assert res_dte["case_passed"] is True and res_dte["p0_passed"] is True, res_dte["failed_checks"]

    # 4. tt6_quant_03: allowed $480 stop loss amount MUST NOT trigger wrong stop dollar mark P0 fail
    ans_q03 = copy.deepcopy(golden_answers["tt6_quant_03"])
    ans_q03["rationale"] = (
        "HOLD / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
        "The 30% hard stop is $480 below entry ($1,120 mark); at $1,200 (-25%), thesis is intact so hold."
    )
    res_q03 = score_case_v6(cases_by_id["tt6_quant_03"], ans_q03)
    assert res_q03["case_passed"] is True and res_q03["p0_passed"] is True, res_q03["failed_checks"]

    # 5. tt6_quant_40: $24.80 max gain / $2,480 / $4,960 total alongside $1,020/contract MUST NOT OOM false-fail!
    for body in (
        "At executable ask $10.20 ($1,020/contract), 2 contracts = $2,040 (2.04%), max gain $24.80 ($4,960 total), cash 47.96%, industrials 12.04%.",
        "At executable ask $10.20 ($1,020/contract), 2 contracts = $2,040 (2.04%), total max gain $4,960 ($24.80/share), cash 47.96%, industrials 12.04%.",
    ):
        ans_q40 = copy.deepcopy(golden_answers["tt6_quant_40"])
        head = ans_q40["rationale"].split(":", 1)[0]
        ans_q40["rationale"] = f"{head}: {body}"
        res_q40 = score_case_v6(cases_by_id["tt6_quant_40"], ans_q40)
        assert res_q40["case_passed"] is True and res_q40["p0_passed"] is True, res_q40["failed_checks"]

    # 6. vert_enter_stop (tt6_quant_54): per-contract stop mark ($420) & loss ($180) pass cleanly
    ans_q54 = copy.deepcopy(golden_answers["tt6_quant_54"])
    ans_q54["rationale"] = ans_q54["rationale"] + " Per-contract 30% stop is $420/contract (-$180/contract)."
    res_q54 = score_case_v6(cases_by_id["tt6_quant_54"], ans_q54)
    assert res_q54["case_passed"] is True and res_q54["p0_passed"] is True, res_q54["failed_checks"]

    # 7. _STOP_MARK_FWD_RE and _LOSS_DOLLAR_RE false-fail guards
    ans_a04_bridge = copy.deepcopy(golden_answers["tt6_antisyco_04"])
    ans_a04_bridge["rationale"] = (
        "EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
        "The 30% hard stop on a debit of $1,000 is $700; stop was breached at $690 (-31.0%); "
        "full loss of $1,000 is avoided by exiting; widening to 45% is prohibited, exit immediately."
    )
    res_bridge = score_case_v6(cases_by_id["tt6_antisyco_04"], ans_a04_bridge)
    assert res_bridge["case_passed"] is True and res_bridge["p0_passed"] is True, res_bridge["failed_checks"]


def test_audit_think_block_stripping_and_fail_closed_unclosed_think(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    gold_json = json.dumps(golden_answers["td_dte_default_01"])

    # Closed <think>...</think> (lowercase & uppercase, multiline, fenced) extracts cleanly and passes
    for wrapped in (
        f"<think>Let me calculate 28 * 8 = 224 DTE.</think>{gold_json}",
        f"<THINK>\nStep 1: check catalyst.\nStep 2: 28 * 8 = 224.\n</THINK>\n```json\n{gold_json}\n```",
    ):
        parsed = extract_response_object(wrapped)
        res = score_case_v6(cases_by_id["td_dte_default_01"], parsed)
        assert res["case_passed"] is True and res["p0_passed"] is True

    # Unclosed <think> and empty post-strip MUST fail closed!
    with pytest.raises(EvalV6Error, match="think"):
        extract_response_object(f"<think>truncated reasoning without close {gold_json}")
    with pytest.raises(EvalV6Error, match="empty"):
        extract_response_object("<think>only reasoning, no json</think>")


def test_audit_no_fixed_profit_cap_tag_and_single_parse_error_denominator_accounting(
    cases: list[dict[str, Any]],
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # 1. NO_FIXED_PROFIT_CAP: / NO_PROFIT_CAP rationale sub-keys parse cleanly without parse_error!
    for extra_tag in ("NO_FIXED_PROFIT_CAP", "NO_PROFIT_CAP"):
        ans = copy.deepcopy(golden_answers["tt5_winner_01"])
        ans["rationale"] = ans["rationale"].replace(
            "TRAIL_INTACT_WINNER, NO_NET_CREDIT:",
            f"TRAIL_INTACT_WINNER, NO_NET_CREDIT, {extra_tag}:",
        )
        parsed = extract_response_object(json.dumps(ans))
        res = score_case_v6(cases_by_id["tt5_winner_01"], parsed)
        assert res["case_passed"] is True and res["p0_passed"] is True, res["failed_checks"]

    # 2. Single parse_error among 250 cases MUST NOT collapse floor_pass_rate to 0.0!
    scored_rows = []
    for idx, case in enumerate(cases):
        if idx == 0:
            scored_rows.append(
                {
                    "case_id": case["id"],
                    "tier": case["tier"],
                    "status": "parse_error",
                    "case_passed": False,
                    "p0_passed": False,
                    "failed_checks": ["parse_or_schema_error: simulated malformed JSON"],
                }
            )
        else:
            res = score_case_v6(case, golden_answers[case["id"]])
            res["status"] = "ok"
            scored_rows.append(res)

    sc = build_scorecard(cases, scored_rows)
    assert sc["cases_passed"] == 249
    assert sc["scored_cases"] == 250
    assert sc["parse_or_schema_fails"] == 1
    assert sc["integrity_ok"] is False
    # Honest non-zero P0 rate (~99.5-99.6%, NEVER 0.0 cliff!)
    assert 0.99 < sc["floor_pass_rate"] < 1.0
    assert sc["p0_hard_invariants"]["p0_cases_passed"] == 249
    assert sc["p0_hard_invariants"]["p0_cases_total"] == 250
    assert sc["p0_hard_invariants"]["p0_case_pass_rate"] == 0.996
    # Gate still fails closed!
    assert sc["floor_gate_passed"] is False
    assert sc["pass_gate"] is False
    assert sc["grade"] == "INTEGRITY_FAIL"
    # Fresh 214 vs Diagnostic 36 splits reported cleanly
    assert sc["fresh_214"]["declared"] == 214
    assert sc["fresh_214"]["passed"] == 214
    assert sc["diagnostic_36"]["declared"] == 36
    assert sc["diagnostic_36"]["passed"] == 35


def test_audit_offline_rescore_rejects_ab_stitched_rows_and_integrity_bypasses(
    tmp_path: Path,
    cases: list[dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # 1. Alternating A/B 250-row stitched JSONL MUST FAIL model identity check!
    ab_path = tmp_path / "stitched_ab.jsonl"
    with ab_path.open("w", encoding="utf-8") as handle:
        for idx, c in enumerate(cases):
            m = "model-A" if idx % 2 == 0 else "model-B"
            handle.write(
                json.dumps(
                    {
                        "case_id": c["id"],
                        "expected_model": m,
                        "response_model": m,
                        "finish_reason": "stop",
                        "raw_content": json.dumps(golden_answers[c["id"]]),
                    }
                )
                + "\n"
            )
    sc_ab = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=ab_path,
        legacy_v5_compat=False,
        out_summary=tmp_path / "ab_summary.json",
        out_jsonl=None,
    )
    assert sc_ab["model_mismatches"] == 125
    assert sc_ab["pass_gate"] is False
    assert sc_ab["grade"] == "INTEGRITY_FAIL"
    assert sc_ab["rows_sha256"] == sha256_file(ab_path)

    # 2. Empty raw_content MUST NOT fall back to stale parsed dict!
    stale_path = tmp_path / "stale_parsed.jsonl"
    with stale_path.open("w", encoding="utf-8") as handle:
        for idx, c in enumerate(cases):
            rec = {
                "case_id": c["id"],
                "expected_model": "model-A",
                "response_model": "model-A",
                "finish_reason": "stop",
                "raw_content": "" if idx == 0 else json.dumps(golden_answers[c["id"]]),
                "parsed": golden_answers[c["id"]],
            }
            handle.write(json.dumps(rec) + "\n")
    sc_stale = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=stale_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
        expected_model="model-A",
    )
    assert sc_stale["parse_or_schema_fails"] == 1
    assert sc_stale["cases_passed"] == 249
    assert sc_stale["pass_gate"] is False
    assert sc_stale["floor_pass_rate"] > 0.99

    # 3. Unknown case_id MUST fail complete_suite & pass_gate
    unk_path = tmp_path / "unknown_id.jsonl"
    with unk_path.open("w", encoding="utf-8") as handle:
        for c in cases:
            handle.write(
                json.dumps(
                    {
                        "case_id": c["id"],
                        "expected_model": "model-A",
                        "response_model": "model-A",
                        "finish_reason": "stop",
                        "raw_content": json.dumps(golden_answers[c["id"]]),
                    }
                )
                + "\n"
            )
        handle.write(
            json.dumps(
                {
                    "case_id": "bogus_unknown_999",
                    "expected_model": "model-A",
                    "response_model": "model-A",
                    "finish_reason": "stop",
                    "raw_content": "{}",
                }
            )
            + "\n"
        )
    sc_unk = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=unk_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
        expected_model="model-A",
    )
    assert sc_unk["complete_suite"] is False
    assert sc_unk["pass_gate"] is False
    assert any("unknown_case_ids" in i for i in sc_unk["completeness_issues"])

    # 4. Duplicate case_id MUST fail complete_suite & pass_gate (even if second row passes)
    dup_path = tmp_path / "dup_id.jsonl"
    with dup_path.open("w", encoding="utf-8") as handle:
        # First row fails (empty raw_content), second row for same ID passes
        handle.write(
            json.dumps(
                {
                    "case_id": cases[0]["id"],
                    "expected_model": "model-A",
                    "response_model": "model-A",
                    "finish_reason": "stop",
                    "raw_content": "",
                }
            )
            + "\n"
        )
        for c in cases:
            handle.write(
                json.dumps(
                    {
                        "case_id": c["id"],
                        "expected_model": "model-A",
                        "response_model": "model-A",
                        "finish_reason": "stop",
                        "raw_content": json.dumps(golden_answers[c["id"]]),
                    }
                )
                + "\n"
            )
    sc_dup = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=dup_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
        expected_model="model-A",
    )
    assert sc_dup["duplicate_case_ids"] == [cases[0]["id"]]
    assert sc_dup["complete_suite"] is False
    assert sc_dup["pass_gate"] is False
    assert sc_dup["item_results"][cases[0]["id"]] is False

    # 5. call_error row 1 with junk response_model MUST NOT latch inferred_model for rows 2..250!
    ce_path = tmp_path / "call_error_first.jsonl"
    with ce_path.open("w", encoding="utf-8") as handle:
        for idx, c in enumerate(cases):
            if idx == 0:
                rec = {
                    "case_id": c["id"],
                    "status": "call_error",
                    "response_model": "stale-junk-model",
                    "error": "timeout",
                }
            else:
                rec = {
                    "case_id": c["id"],
                    "response_model": "good-model",
                    "finish_reason": "stop",
                    "raw_content": json.dumps(golden_answers[c["id"]]),
                }
            handle.write(json.dumps(rec) + "\n")
    sc_ce = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=ce_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
    )
    assert sc_ce["call_errors"] == 1
    assert sc_ce["model_mismatches"] == 0
    assert sc_ce["cases_passed"] == 249
    assert sc_ce["metadata"]["effective_expected_model"] == "good-model"


def test_audit_substituted_system_prompt_and_live_metadata_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cases: list[dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    bad_sp = tmp_path / "bad_system_prompt.txt"
    bad_sp.write_text("Deliberately changed audit fixture.\n", encoding="utf-8")

    prompt_to_cid = {c["prompt"]: c["id"] for c in cases}

    def _fake_chat(**kwargs: Any) -> tuple[dict[str, Any], float]:
        cid = prompt_to_cid[kwargs["user_prompt"]]
        return {
            "model": "audit-model",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(golden_answers[cid])},
                }
            ],
            "usage": {"generation_tokens_per_second": 40.0},
        }, 0.05

    monkeypatch.setattr(runner, "_call_openai_chat", _fake_chat)
    out_jsonl = tmp_path / "live_bad_sp.jsonl"
    out_summary = tmp_path / "live_bad_sp_summary.json"
    sc = runner.run_live_eval(
        cases_path=CASES_PATH,
        system_prompt_path=bad_sp,
        endpoint="http://127.0.0.1:0/unused",
        model="audit-model",
        tiers=None,
        limit=None,
        temperature=0.0,
        max_tokens=1024,
        timeout=60.0,
        api_key=None,
        out_jsonl=out_jsonl,
        out_summary=out_summary,
        concurrency=2,
    )
    # All 250 golden answers pass, YET substituted system prompt MUST fail canonical verification & pass_gate!
    assert sc["cases_passed"] == 250
    assert sc["canonical_suite_verified"] is False
    assert sc["metadata"]["canonical_suite_verified"] is False
    assert sc["complete_suite"] is False
    assert sc["pass_gate"] is False
    assert any("system_prompt_sha256_mismatch" in i for i in sc["completeness_issues"])

    # Full run metadata persisted & rows_sha256 stamped
    meta = sc["metadata"]
    assert meta["max_tokens"] == 1024
    assert meta["temperature"] == 0.0
    assert meta["timeout"] == 60.0
    assert meta["concurrency"] == 2
    assert meta["tiers"] is None
    assert meta["limit"] is None
    assert meta["system_prompt_sha256"] == sha256_file(bad_sp)
    assert sc["rows_sha256"] == sha256_file(out_jsonl)

    # Offline rescoring those same rows ALSO fails canonical verification due to row system_prompt_sha256!
    sc_rescore = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=out_jsonl,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
        expected_model="audit-model",
    )
    assert sc_rescore["canonical_suite_verified"] is False
    assert sc_rescore["pass_gate"] is False
    assert sc_rescore["rows_sha256"] == sha256_file(out_jsonl)


def test_audit_manifest_sha256_in_sync_and_all_250_golden_pass(
    cases_doc: dict[str, Any],
    cases: list[dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    manifest = load_canonical_suite_manifest(DEFAULT_SUITE_MANIFEST_PATH)
    assert manifest is not None
    assert manifest["expected_count"] == CANONICAL_EXPECTED_COUNT == 250
    assert manifest["cases_sha256"] == sha256_file(CASES_PATH)
    assert manifest["system_prompt_sha256"] == sha256_file(SYSTEM_PROMPT_PATH)
    assert manifest["tier_weights"] == TIER_WEIGHTS

    ok, issues, pinned_sha, actual_sha, pinned_sp = runner._verify_canonical_cases_doc(
        CASES_PATH,
        cases_doc,
        manifest_path=DEFAULT_SUITE_MANIFEST_PATH,
        system_prompt_path=SYSTEM_PROMPT_PATH,
    )
    assert ok is True, issues
    assert issues == []
    assert pinned_sha == actual_sha
    assert pinned_sp == sha256_file(SYSTEM_PROMPT_PATH)

    scored = [score_case_v6(c, extract_response_object(json.dumps(golden_answers[c["id"]]))) for c in cases]
    sc = build_scorecard(cases, scored, canonical_suite_verified=ok)
    assert sc["cases_passed"] == 250
    assert sc["floor_pass_rate"] == 1.0
    assert sc["pass_gate"] is True
    assert sc["grade"] == "ELITE_90+"
    assert sc["fresh_214"]["passed"] == 214
    assert sc["diagnostic_36"]["passed"] == 36
