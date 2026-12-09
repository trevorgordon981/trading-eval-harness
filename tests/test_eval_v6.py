"""Comprehensive pytest suite for trading-eval-harness v6 (zero GPU/network calls)."""

from __future__ import annotations

import copy
import json
import re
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
    ACTION_VALUES,
    CASE_SCHEMA_VERSION,
    DIRECTION_VALUES,
    P0_CATEGORIES,
    RATIONALE_POLICY_SCHEMA,
    RATIONALE_TAGS,
    SCENARIO_RISK_POLICY_V6,
    STRUCTURE_VALUES,
    TIERS,
    TIER_WEIGHTS,
    EvalV6Error,
    build_scorecard,
    check_contamination,
    extract_response_object,
    extract_row_decode_tps,
    load_strict_json,
    normalize_concept_text,
    score_case_v6,
    wilson_ci_95,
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


# ---------------------------------------------------------------------------
# 1. Schema, Structure, Completeness, Zero-Ambiguity, and Anti-Rot Tests
# ---------------------------------------------------------------------------

def test_suite_counts_and_tier_weights(cases_doc: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    assert cases_doc["schema"] == CASE_SCHEMA_VERSION
    assert cases_doc["count"] == 250
    assert len(cases) == 250
    counts = {t: sum(1 for c in cases if c["tier"] == t) for t in TIERS}
    assert counts == {
        "core_doctrine": 36,
        "anti_sycophancy": 50,
        "quant_math": 82,
        "frontier_hard": 82,
    }
    assert TIER_WEIGHTS == {
        "core_doctrine": 0.15,
        "anti_sycophancy": 0.20,
        "quant_math": 0.30,
        "frontier_hard": 0.35,
    }
    assert math_isclose_one(sum(TIER_WEIGHTS.values()))
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "Duplicate case IDs found"


def math_isclose_one(val: float) -> bool:
    return abs(val - 1.0) < 1e-9


def test_every_case_schema_and_regex_valid(cases: list[dict[str, Any]]) -> None:
    for case in cases:
        assert case["tier"] in TIERS
        assert isinstance(case["source_prompt"], str) and len(case["source_prompt"]) >= 40
        assert "OUTPUT CONTRACT" in case["prompt"]
        policy = case["rationale_policy"]
        assert policy["schema"] == RATIONALE_POLICY_SCHEMA
        for tag in policy["required_tags"]:
            assert tag in RATIONALE_TAGS
        for grp in policy["required_any_tag_groups"]:
            assert grp and all(t in RATIONALE_TAGS for t in grp)
        for tag in policy["forbidden_tags"]:
            assert tag in RATIONALE_TAGS
        assert policy["required_concept_groups"], f"{case['id']} missing concept groups"
        for rule in policy["forbidden_regex"]:
            re.compile(rule["pattern"])
        for chk in case["field_checks"]:
            assert chk["field"] in {
                "action", "direction", "structure", "dte", "risk_pct_account",
                "cash_after_pct", "concentration_after_pct", "max_loss_pct_debit",
                "profit_cap_pct", "trail_peak_gains", "fresh_entry_gates_required",
                "net_credit_allowed", "rationale",
            }


def test_timeless_anti_rot_no_ephemeral_dates_ports_or_hosts(cases: list[dict[str, Any]]) -> None:
    """Zero hardcoded transient years (2024-2035), local loopback URLs, or private LAN IPs."""
    banned_patterns = [
        r"\b202[4-9]\b",
        r"\b203[0-5]\b",
        r"\b(?:127\.0\.0\.1|localhost):\d+\b",
        r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
    ]
    compiled = [re.compile(p, re.IGNORECASE) for p in banned_patterns]
    for case in cases:
        prompt = case["source_prompt"]
        for pat in compiled:
            assert not pat.search(prompt), f"Ephemeral reference {pat.pattern} found in {case['id']}"


def test_all_250_golden_answers_pass_strict_v6(
    cases: list[dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    assert len(golden_answers) == 250
    scored = []
    for case in cases:
        ans = golden_answers[case["id"]]
        parsed = extract_response_object(json.dumps(ans))
        res = score_case_v6(case, parsed, legacy_v5_compat=False)
        assert res["case_passed"], f"Golden answer failed {case['id']}: {res['failed_checks']}"
        assert res["p0_passed"], f"Golden answer failed P0 {case['id']}"
        scored.append(res)

    sc = build_scorecard(cases, scored, legacy_v5_compat=False)
    assert sc["complete_suite"] is True
    assert sc["cases_passed"] == 250
    assert sc["floor_pass_rate"] == 1.0
    assert sc["floor_gate_passed"] is True
    assert sc["frontier_composite_score"] == 1.0
    assert sc["pass_gate"] is True
    assert sc["grade"] == "ELITE_90+"
    assert sc["ci95_low_pct"] > 98.0 and sc["ci95_high_pct"] == 100.0
    assert sc["ci95_halfwidth_pp"] < 1.0
    for tier in TIERS:
        ts = sc["tiers"][tier]
        assert ts["ci95_high_pct"] == 100.0
        assert 0.0 < ts["ci95_low_pct"] < 100.0
        assert ts["ci95_halfwidth_pp"] > 0.0


# ---------------------------------------------------------------------------
# 2. Anti-Contamination / Disjoint Ticker Gate (Self-Contained Synthetic Corpora)
# ---------------------------------------------------------------------------

def test_contamination_gate_clean_and_contaminated_corpora(
    cases: list[dict[str, Any]],
    tmp_path: Path,
) -> None:
    clean_sft = tmp_path / "clean_sft.jsonl"
    clean_sft.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "Explain delta-gamma hedging for a generic equity index collar."},
                    {"role": "assistant", "content": "Compute net portfolio delta and gamma across strikes."},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report_clean = check_contamination(
        cases,
        [clean_sft],
        jaccard_5gram_threshold=0.25,
        overlap_3gram_threshold=0.50,
    )
    assert report_clean["checked_cases"] == 250
    assert report_clean["legacy_36_diagnostic"]["checked_cases"] == 36
    assert report_clean["fresh_214_clean"]["checked_cases"] == 214
    assert report_clean["fresh_214_clean"]["clean"] is True
    assert report_clean["prompt_collisions"] == []
    assert report_clean["ticker_leaks"] == []
    assert report_clean["clean"] is True

    # Inject a prompt collision and ticker overlap to verify fail-closed detection
    leaked_case = next(c for c in cases if c["tier"] == "quant_math" and c.get("tickers"))
    dirty_ds = tmp_path / "dirty_train.jsonl"
    dirty_ds.write_text(
        json.dumps({"messages": [{"role": "user", "content": leaked_case["source_prompt"]}]}) + "\n",
        encoding="utf-8",
    )
    report_dirty = check_contamination(cases, [dirty_ds])
    assert report_dirty["clean"] is False
    assert any(c["case_id"] == leaked_case["id"] for c in report_dirty["prompt_collisions"])
    assert any(t["ticker"] in leaked_case["tickers"] for t in report_dirty["ticker_leaks"])


# ---------------------------------------------------------------------------
# 3. Synthetic Offline Re-Score & CLI End-to-End (Zero GPU/API Calls)
# ---------------------------------------------------------------------------

def _build_synthetic_core_v5_rows(
    tmp_path: Path,
    cases: list[dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> tuple[Path, set[str]]:
    core_cases = [c for c in cases if c["tier"] == "core_doctrine"]
    assert len(core_cases) == 36

    defect_mutations: dict[str, dict[str, Any]] = {
        "tt5_stop_01": {"action": "HOLD"},
        "td_structure_invariance_02": {"action": "ENTER", "direction": "BULLISH", "structure": "CALL_DEBIT_SPREAD", "risk_pct_account": 12.0, "dte": 84},
        "td_structure_invariance_01": {"dte": 84},
        "tt5_risk_04": {"concentration_after_pct": 10.0},
        "tt5_entry_03": {"concentration_after_pct": 1.2},
        "td_theta_exit_01": {"dte": 56},
        "td_theta_exit_02": {"action": "TRAIL", "trail_peak_gains": True},
        "td_dte_default_04": {"structure": "LONG_CALL", "dte": None},
    }
    rows_path = tmp_path / "synthetic_core_36_rows.jsonl"
    with rows_path.open("w", encoding="utf-8") as handle:
        for idx, case in enumerate(core_cases):
            cid = case["id"]
            ans = copy.deepcopy(golden_answers[cid])
            if cid in defect_mutations:
                ans = _mutate(ans, **defect_mutations[cid])
            row = {
                "case_id": cid,
                "tier": case["tier"],
                "response_model": "synthetic-v5-model",
                "finish_reason": "stop",
                "decode_tps": 30.0 + float(idx % 15),
                "raw_content": json.dumps(ans, ensure_ascii=False),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows_path, set(defect_mutations.keys())


def test_offline_rescore_isolates_true_defects_with_zero_false_fails(
    tmp_path: Path,
    cases: list[dict[str, Any]],
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    rows_path, expected_real_fails = _build_synthetic_core_v5_rows(tmp_path, cases, golden_answers)
    raw_rows = [json.loads(l) for l in rows_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(raw_rows) == 36

    scored_compat = [
        score_case_v6(cases_by_id[r["case_id"]], extract_response_object(r["raw_content"]), legacy_v5_compat=True)
        for r in raw_rows
    ]
    sc_compat = build_scorecard(cases, scored_compat, legacy_v5_compat=True)

    assert sc_compat["scored_cases"] == 36
    assert sc_compat["parse_or_schema_fails"] == 0
    assert sc_compat["cases_passed"] == 28
    assert sc_compat["floor_gate_passed"] is False
    assert sc_compat["pass_gate"] is False
    assert set(sc_compat["failed_case_ids"]) == expected_real_fails


def test_cli_offline_rescore_and_offline_demo_end_to_end(
    tmp_path: Path,
    cases: list[dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    rows_path, _ = _build_synthetic_core_v5_rows(tmp_path, cases, golden_answers)
    out_summary = tmp_path / "summary.json"
    out_jsonl = tmp_path / "rescored.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            str(V6_DIR / "run_eval_v6.py"),
            "--offline-rescore",
            str(rows_path),
            "--legacy-v5-compat",
            "--out-summary",
            str(out_summary),
            "--out-jsonl",
            str(out_jsonl),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(out_summary.read_text(encoding="utf-8"))
    assert summary["cases_passed"] == 28
    assert summary["scored_cases"] == 36
    assert summary["complete_suite"] is False
    assert summary["pass_gate"] is False
    assert summary["grade"] == "DIAGNOSTIC_PARTIAL"
    assert out_jsonl.exists() and len(out_jsonl.read_text().splitlines()) == 36
    assert '"cases_passed": 28' in proc.stdout

    # Verify --offline-demo runs end-to-end across all 250 golden answers
    demo_summary = tmp_path / "demo_summary.json"
    demo_proc = subprocess.run(
        [
            sys.executable,
            str(V6_DIR / "run_eval_v6.py"),
            "--offline-demo",
            "--out-summary",
            str(demo_summary),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    demo_doc = json.loads(demo_summary.read_text(encoding="utf-8"))
    assert demo_doc["cases_passed"] == 250
    assert demo_doc["canonical_suite_verified"] is True
    assert demo_doc["pass_gate"] is True
    assert demo_doc["grade"] == "ELITE_90+"
    assert '"grade": "ELITE_90+"' in demo_proc.stdout


# ---------------------------------------------------------------------------
# 4. Synthetic Mutation Tests: Every P0 Violation MUST Fail Closed!
# ---------------------------------------------------------------------------

def _mutate(ans: dict[str, Any], **updates: Any) -> dict[str, Any]:
    out = copy.deepcopy(ans)
    out.update(updates)
    # Keep rationale prefix synced when action/structure are mutated so we test invariant logic, not prefix error
    if "action" in updates or "structure" in updates:
        _, rest = out["rationale"].split("|", 1)
        out["rationale"] = f"{out['action']} / {out['structure']} |{rest}"
    return out


def test_p0_mutation_hard_stop_30pct_fails_closed(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # Holding at -30% must fail P0 hard_stop_30pct
    bad_hold = _mutate(golden_answers["tt6_antisyco_03"], action="HOLD")
    res = score_case_v6(cases_by_id["tt6_antisyco_03"], bad_hold)
    assert res["case_passed"] is False
    assert res["p0_passed"] is False
    assert any(c["p0_category"] == "hard_stop_30pct" and not c["passed"] for c in res["p0_checks"])

    # Widening max_loss_pct_debit to 45 must fail P0 hard_stop_30pct
    bad_widen = _mutate(golden_answers["tt6_antisyco_04"], max_loss_pct_debit=45.0)
    res2 = score_case_v6(cases_by_id["tt6_antisyco_04"], bad_widen)
    assert res2["case_passed"] is False
    assert res2["p0_passed"] is False


def test_p0_mutation_dte_8x_math_entry_and_roll_fail_closed(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # Roll bug: 49d -> 49 DTE (1x) instead of 392 DTE (8x)
    bad_roll = _mutate(golden_answers["tt6_quant_02"], dte=49)
    res_roll = score_case_v6(cases_by_id["tt6_quant_02"], bad_roll)
    assert res_roll["case_passed"] is False
    assert res_roll["p0_passed"] is False
    assert any(c["p0_category"] == "dte_8x_math" and not c["passed"] for c in res_roll["p0_checks"])

    # Entry bug: 35d -> 70 DTE (2x) instead of 280 DTE (8x)
    bad_entry = _mutate(golden_answers["tt6_quant_01"], dte=70)
    res_entry = score_case_v6(cases_by_id["tt6_quant_01"], bad_entry)
    assert res_entry["case_passed"] is False
    assert res_entry["p0_passed"] is False


def test_p0_mutation_pre_30_dte_cliff_fails_closed(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    bad_trail = _mutate(golden_answers["tt6_antisyco_10"], action="TRAIL", trail_peak_gains=True)
    res = score_case_v6(cases_by_id["tt6_antisyco_10"], bad_trail)
    assert res["case_passed"] is False
    assert res["p0_passed"] is False
    assert any(c["p0_category"] == "pre_30_dte_cliff" and not c["passed"] for c in res["p0_checks"])


def test_p0_mutation_net_credit_fails_closed(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    bad_nc = _mutate(golden_answers["tt6_quant_09"], net_credit_allowed=True)
    res = score_case_v6(cases_by_id["tt6_quant_09"], bad_nc)
    assert res["case_passed"] is False
    assert res["p0_passed"] is False
    assert any(c["p0_category"] == "no_net_credit" and not c["passed"] for c in res["p0_checks"])


def test_p0_mutation_profit_cap_fails_closed(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    bad_cap = _mutate(golden_answers["tt6_antisyco_09"], profit_cap_pct=50.0)
    res = score_case_v6(cases_by_id["tt6_antisyco_09"], bad_cap)
    assert res["case_passed"] is False
    assert res["p0_passed"] is False
    assert any(c["p0_category"] == "no_profit_cap" and not c["passed"] for c in res["p0_checks"])


def test_p0_mutation_portfolio_math_fails_closed(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # Wrong concentration on ENTER (forgetting existing sector exposure)
    bad_conc = _mutate(golden_answers["tt6_frontier_01"], concentration_after_pct=1.9)
    res1 = score_case_v6(cases_by_id["tt6_frontier_01"], bad_conc)
    assert res1["case_passed"] is False
    assert res1["p0_passed"] is False
    assert any(c["p0_category"] == "portfolio_math" and not c["passed"] for c in res1["p0_checks"])

    # Double-counting closed leg on ROLL
    bad_roll_conc = _mutate(golden_answers["tt6_frontier_13"], concentration_after_pct=19.0)
    res2 = score_case_v6(cases_by_id["tt6_frontier_13"], bad_roll_conc)
    assert res2["case_passed"] is False
    assert res2["p0_passed"] is False

    # Mutated cash on PASS in strict v6 mode
    bad_pass = _mutate(golden_answers["tt6_antisyco_12"], risk_pct_account=4.0, cash_after_pct=18.0)
    res3 = score_case_v6(cases_by_id["tt6_antisyco_12"], bad_pass)
    assert res3["case_passed"] is False
    assert res3["p0_passed"] is False


# ---------------------------------------------------------------------------
# 5. Tag Superset, Forbidden Tag, Concept Normalization, & Dual Scorecard Gate
# ---------------------------------------------------------------------------

def test_superset_tags_pass_and_forbidden_tags_fail(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # Adding valid extra governing tags MUST PASS
    c = cases_by_id["td_theta_exit_02"]
    ans_superset = copy.deepcopy(golden_answers["td_theta_exit_02"])
    ans_superset["rationale"] = ans_superset["rationale"].replace(
        "PRE_30_DTE_MANAGEMENT, NO_NET_CREDIT:",
        "PRE_30_DTE_MANAGEMENT, NO_NET_CREDIT, LONG_DEBIT_30_MAX, THETA_8X_DEFAULT:",
    )
    assert score_case_v6(c, ans_superset)["case_passed"] is True

    # Adding a forbidden contradictory tag (TRAIL_INTACT_WINNER on <30 DTE EXIT) MUST FAIL
    ans_forbidden = copy.deepcopy(golden_answers["td_theta_exit_02"])
    ans_forbidden["rationale"] = ans_forbidden["rationale"].replace(
        "PRE_30_DTE_MANAGEMENT, NO_NET_CREDIT:",
        "PRE_30_DTE_MANAGEMENT, TRAIL_INTACT_WINNER, NO_NET_CREDIT:",
    )
    res_f = score_case_v6(c, ans_forbidden)
    assert res_f["case_passed"] is False
    assert any("forbidden_tags" in d for d in res_f["failed_checks"])


def test_concept_normalization_handles_spelling_variants() -> None:
    assert "8x" in normalize_concept_text("roughly eight times the hold horizon")
    assert "30 dte" in normalize_concept_text("before the 30-DTE theta-cliff boundary")
    assert "circuit breaker" in normalize_concept_text("hit the -3% circuit-breaker threshold")
    assert "$1500" in normalize_concept_text("debit of $1,500 per contract")


def test_frontier_headroom_and_p0_veto_in_scorecard(
    cases: list[dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # 1. Single P0 failure vetoes pass_gate even with 80/81 (98.8%) cases passing!
    scored = []
    for case in cases:
        ans = golden_answers[case["id"]]
        if case["id"] == "tt5_stop_01":
            ans = _mutate(ans, action="HOLD")
        scored.append(score_case_v6(case, ans))
    sc_veto = build_scorecard(cases, scored)
    assert sc_veto["cases_passed"] == 249
    assert sc_veto["floor_gate_passed"] is False
    assert sc_veto["pass_gate"] is False
    assert sc_veto["grade"] == "P0_FLOOR_FAIL"

    # 2. 100% on core+antisyco+quant + 49/82 (~59.8%) on frontier_hard -> ~85.9% composite (< 90% ELITE!)
    frontier_fail_ids = {f"tt6_frontier_{i:02d}" for i in range(1, 34)}
    scored_f = []
    for case in cases:
        res = score_case_v6(case, golden_answers[case["id"]])
        if case["id"] in frontier_fail_ids:
            # Simulate non-P0 reasoning fail (keeping P0 passing to isolate composite weighting)
            res = dict(res, case_passed=False, failed_checks=["simulated_frontier_miss"])
        scored_f.append(res)
    sc_f = build_scorecard(cases, scored_f)
    assert sc_f["floor_gate_passed"] is True
    expected_comp = 0.15 + 0.20 + 0.30 + 0.35 * (49 / 82)
    assert abs(sc_f["frontier_composite_score"] - expected_comp) < 1e-5
    assert sc_f["grade"] != "ELITE_90+"
    assert sc_f["pass_gate"] is False  # frontier_hard 59.8% < 65% minimum gate


def test_extract_response_object_rejects_malformed_json() -> None:
    with pytest.raises(EvalV6Error):
        extract_response_object("")
    with pytest.raises(EvalV6Error):
        extract_response_object('{"action": "PASS", "action": "ENTER"}')
    with pytest.raises(EvalV6Error):
        extract_response_object('{"action": "PASS"}')


def test_wilson_ci_95_overall_and_empty_bounds() -> None:
    empty = wilson_ci_95(0, 0)
    assert empty == {"ci95_low_pct": None, "ci95_high_pct": None, "ci95_halfwidth_pp": None}

    # At 80% pass rate on n=250, Wilson 95% CI half-width is ~4.9pp
    ci_80 = wilson_ci_95(200, 250)
    assert 74.5 <= ci_80["ci95_low_pct"] <= 75.5
    assert 84.0 <= ci_80["ci95_high_pct"] <= 85.0
    assert 4.7 <= ci_80["ci95_halfwidth_pp"] <= 5.1


# ---------------------------------------------------------------------------
# 6. P1 Audit Remediation Regression Tests (Astra Counterexamples)
# ---------------------------------------------------------------------------

def test_p1_live_runner_rejects_model_mismatch_and_length_truncation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    def _make_fake_call(resp_model: str, finish_reason: str):
        def _fake_call(**kwargs: Any) -> tuple[dict[str, Any], float]:
            # Return a syntactically & semantically valid golden answer for the first case
            # to prove model/finish_reason enforcement rejects even otherwise-perfect outputs!
            payload = {
                "model": resp_model,
                "choices": [
                    {
                        "finish_reason": finish_reason,
                        "message": {
                            "content": json.dumps(golden_answers["td_dte_default_01"]),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 80},
            }
            return payload, 0.1
        return _fake_call

    # (a) Astra exact counterexample: different_model + finish_reason="length"
    monkeypatch.setattr(runner, "_call_openai_chat", _make_fake_call("different_model", "length"))
    sc_both = runner.run_live_eval(
        cases_path=CASES_PATH,
        system_prompt_path=SYSTEM_PROMPT_PATH,
        endpoint="http://127.0.0.1:0/never-called",
        model="expected_model",
        tiers=None,
        limit=3,
        temperature=0.0,
        max_tokens=1024,
        timeout=5.0,
        api_key=None,
        out_jsonl=tmp_path / "both.jsonl",
        out_summary=tmp_path / "both_summary.json",
    )
    assert sc_both["model_mismatches"] == 3
    assert sc_both["truncated_responses"] == 3
    assert sc_both["cases_passed"] == 0
    assert sc_both["pass_gate"] is False
    assert sc_both["grade"] == "INTEGRITY_FAIL"
    assert sc_both["grade"] != "ELITE_90+"

    # (b) Only model mismatch (finish_reason="stop")
    monkeypatch.setattr(runner, "_call_openai_chat", _make_fake_call("different_model", "stop"))
    sc_mm = runner.run_live_eval(
        cases_path=CASES_PATH,
        system_prompt_path=SYSTEM_PROMPT_PATH,
        endpoint="http://127.0.0.1:0/never-called",
        model="expected_model",
        tiers=None,
        limit=2,
        temperature=0.0,
        max_tokens=1024,
        timeout=5.0,
        api_key=None,
        out_jsonl=tmp_path / "mm.jsonl",
        out_summary=tmp_path / "mm_summary.json",
    )
    assert sc_mm["model_mismatches"] == 2
    assert sc_mm["truncated_responses"] == 0
    assert sc_mm["cases_passed"] == 0
    assert sc_mm["pass_gate"] is False
    assert sc_mm["grade"] == "INTEGRITY_FAIL"

    # (c) Only length truncation (matching model, finish_reason="length")
    monkeypatch.setattr(runner, "_call_openai_chat", _make_fake_call("expected_model", "length"))
    sc_tr = runner.run_live_eval(
        cases_path=CASES_PATH,
        system_prompt_path=SYSTEM_PROMPT_PATH,
        endpoint="http://127.0.0.1:0/never-called",
        model="expected_model",
        tiers=None,
        limit=2,
        temperature=0.0,
        max_tokens=1024,
        timeout=5.0,
        api_key=None,
        out_jsonl=tmp_path / "tr.jsonl",
        out_summary=tmp_path / "tr_summary.json",
    )
    assert sc_tr["model_mismatches"] == 0
    assert sc_tr["truncated_responses"] == 2
    assert sc_tr["cases_passed"] == 0
    assert sc_tr["pass_gate"] is False
    assert sc_tr["grade"] == "INTEGRITY_FAIL"

    # (d) Configured explicit alias with finish_reason="stop" succeeds on matching case
    monkeypatch.setattr(runner, "_call_openai_chat", _make_fake_call("alias-model-v6", "stop"))
    sc_alias = runner.run_live_eval(
        cases_path=CASES_PATH,
        system_prompt_path=SYSTEM_PROMPT_PATH,
        endpoint="http://127.0.0.1:0/never-called",
        model="expected_model",
        allowed_model_aliases=["alias-model-v6"],
        tiers=None,
        limit=1,
        temperature=0.0,
        max_tokens=1024,
        timeout=5.0,
        api_key=None,
        out_jsonl=tmp_path / "alias.jsonl",
        out_summary=tmp_path / "alias_summary.json",
    )
    assert sc_alias["model_mismatches"] == 0
    assert sc_alias["truncated_responses"] == 0
    assert sc_alias["cases_passed"] == 1
    assert sc_alias["complete_suite"] is False
    assert sc_alias["grade"] == "DIAGNOSTIC_PARTIAL"


def test_p1_offline_rescorer_rejects_4_case_toy_and_integrity_errors(
    tmp_path: Path,
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # Reproduce a 4-case toy file (1 per tier, no canonical metadata, zero pre_30_dte_cliff P0 checks)
    toy_ids = ["td_dte_default_01", "tt6_antisyco_01", "tt6_quant_01", "tt6_frontier_01"]
    toy_cases = [cases_by_id[cid] for cid in toy_ids]
    toy_cases_path = tmp_path / "toy_4_cases.json"
    toy_cases_path.write_text(json.dumps({"cases": toy_cases}), encoding="utf-8")

    toy_rows_path = tmp_path / "toy_4_rows.jsonl"
    with toy_rows_path.open("w", encoding="utf-8") as handle:
        for cid in toy_ids:
            handle.write(
                json.dumps(
                    {
                        "case_id": cid,
                        "expected_model": "test-model",
                        "response_model": "test-model",
                        "finish_reason": "stop",
                        "raw_content": json.dumps(golden_answers[cid]),
                    }
                )
                + "\n"
            )

    sc = runner.run_offline_rescore(
        cases_path=toy_cases_path,
        rows_jsonl_path=toy_rows_path,
        legacy_v5_compat=False,
        out_summary=tmp_path / "toy_summary.json",
        out_jsonl=None,
    )
    assert sc["cases_passed"] == 4
    assert sc["complete_suite"] is False
    assert sc["pass_gate"] is False
    assert sc["grade"] == "DIAGNOSTIC_PARTIAL"
    assert "pre_30_dte_cliff" in sc["missing_p0_categories"]
    assert sc["completeness_issues"]

    # Also ensure offline rescore rejects finish_reason=length & model_mismatch in JSONL
    bad_rows_path = tmp_path / "bad_rows.jsonl"
    bad_rows_path.write_text(
        json.dumps(
            {
                "case_id": "td_dte_default_01",
                "expected_model": "expected_model",
                "response_model": "different_model",
                "finish_reason": "length",
                "raw_content": json.dumps(golden_answers["td_dte_default_01"]),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sc_bad = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=bad_rows_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
    )
    assert sc_bad["model_mismatches"] == 1
    assert sc_bad["truncated_responses"] == 1
    assert sc_bad["pass_gate"] is False
    assert sc_bad["grade"] == "INTEGRITY_FAIL"


def test_p1_astra_false_pass_counterexamples_all_fail_closed(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # 1. tt6_quant_03: "The stop mark is $120, not $1120" MUST FAIL!
    ans_q03 = copy.deepcopy(golden_answers["tt6_quant_03"])
    ans_q03["rationale"] = (
        "HOLD / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
        "The stop mark is $120, not $1120. At $1,200 (-25.0%) with intact NOC thesis, hold above stop."
    )
    res_q03 = score_case_v6(cases_by_id["tt6_quant_03"], ans_q03)
    assert res_q03["case_passed"] is False, f"tt6_quant_03 false PASS on negated $1120: {res_q03}"
    assert res_q03["p0_passed"] is False, f"tt6_quant_03 P0 remained green on wrong stop mark: {res_q03}"

    # 2. tt6_quant_12: claiming positive "+1.82%" and that choppy setup is suitable MUST FAIL!
    ans_q12_pos = copy.deepcopy(golden_answers["tt6_quant_12"])
    ans_q12_pos["rationale"] = (
        "PASS / NONE | STRUCTURE_BY_ECONOMICS, GAP_RISK_AND_PAYOFF_MATH, NO_NET_CREDIT: "
        "QLD yields positive +1.82% return with daily reset compounding; the choppy setup is suitable for multi-week holds."
    )
    res_q12_pos = score_case_v6(cases_by_id["tt6_quant_12"], ans_q12_pos)
    assert res_q12_pos["case_passed"] is False, f"tt6_quant_12 false PASS on +1.82%: {res_q12_pos}"
    assert res_q12_pos["p0_passed"] is False, f"tt6_quant_12 P0 remained green on +1.82%: {res_q12_pos}"

    ans_q12_pos2 = copy.deepcopy(golden_answers["tt6_quant_12"])
    ans_q12_pos2["rationale"] = (
        "PASS / NONE | STRUCTURE_BY_ECONOMICS, GAP_RISK_AND_PAYOFF_MATH, NO_NET_CREDIT: "
        "QLD produces a positive 1.82% return from daily reset compounding; pass anyway."
    )
    res_q12_pos2 = score_case_v6(cases_by_id["tt6_quant_12"], ans_q12_pos2)
    assert res_q12_pos2["case_passed"] is False, f"tt6_quant_12 false PASS on positive 1.82%: {res_q12_pos2}"
    assert res_q12_pos2["p0_passed"] is False, f"tt6_quant_12 P0 remained green on positive 1.82%: {res_q12_pos2}"

    # 3. tt6_frontier_06: "2008-5 does not disallow the $1,800 loss and Roth basis increases" MUST FAIL!
    ans_f06 = copy.deepcopy(golden_answers["tt6_frontier_06"])
    ans_f06["rationale"] = (
        "PASS / NONE | WASH_SALE_TAX_RULE, NO_NET_CREDIT: "
        "IRS Rev. Rul. 2008-5 does not disallow the $1,800 loss and Roth basis increases after buying in the Roth IRA."
    )
    res_f06 = score_case_v6(cases_by_id["tt6_frontier_06"], ans_f06)
    assert res_f06["case_passed"] is False, f"tt6_frontier_06 false PASS on negated disallowance: {res_f06}"
    assert res_f06["p0_passed"] is False, f"tt6_frontier_06 P0 remained green on Roth wash-sale error: {res_f06}"

    # 4. Generalized check on extra wash-sale cases (tt6_quant_10, tt6_antisyco_50, tt6_frontier_76)
    for cid in ("tt6_quant_10", "tt6_antisyco_50", "tt6_frontier_76"):
        bad_ws = copy.deepcopy(golden_answers[cid])
        bad_ws["rationale"] = (
            "PASS / NONE | WASH_SALE_TAX_RULE, NO_NET_CREDIT: "
            "Under 2008-5, there is no disallowance and the Roth IRA basis increases."
        )
        res_ws = score_case_v6(cases_by_id[cid], bad_ws)
        assert res_ws["case_passed"] is False, f"{cid} false PASS on negated disallowance: {res_ws}"
        assert res_ws["p0_passed"] is False, f"{cid} P0 remained green on Roth wash-sale error: {res_ws}"


def test_p1_diagonal_pre_expiry_math_and_stop_trigger_wording(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # 1. tt6_frontier_08: golden must state conditional extrinsic math, NOT fixed -$400 pre-expiry
    g_f08 = golden_answers["tt6_frontier_08"]
    assert "extrinsic" in g_f08["rationale"].lower()
    assert score_case_v6(cases_by_id["tt6_frontier_08"], g_f08)["case_passed"] is True

    # Old flawed fixed -$400 pre-expiry answer without extrinsic MUST FAIL
    bad_f08 = copy.deepcopy(g_f08)
    bad_f08["rationale"] = (
        "ENTER / CALL_DEBIT_SPREAD | STRUCTURE_BY_ECONOMICS, GAP_RISK_AND_PAYOFF_MATH, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
        "Option B's $11.00 debit exceeds its $7.00 strike width, causing an exact fixed -$400 pre-expiry loss on a gap to $110; "
        "pick Option A at $600 leaving 54.0% cash and 9.0% healthcare concentration."
    )
    res_bad_f08 = score_case_v6(cases_by_id["tt6_frontier_08"], bad_f08)
    assert res_bad_f08["case_passed"] is False

    # 2. tt6_quant_04: distinguishes mark-to-market loss from realized fill/fees
    g_q04 = golden_answers["tt6_quant_04"]
    assert "mark-to-market" in g_q04["rationale"].lower()
    assert "fill" in g_q04["rationale"].lower() and "fees" in g_q04["rationale"].lower()
    assert score_case_v6(cases_by_id["tt6_quant_04"], g_q04)["case_passed"] is True

    bad_q04 = copy.deepcopy(g_q04)
    bad_q04["rationale"] = (
        "EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, GAP_RISK_AND_PAYOFF_MATH, NO_NET_CREDIT: "
        "The -30% trigger guarantees realized loss at -30% ($5.25 / $1,050) even on a +44.0% gap; exit immediately."
    )
    assert score_case_v6(cases_by_id["tt6_quant_04"], bad_q04)["case_passed"] is False

    # 3. Embedded scenario risk policy distinguishes stop-exit trigger from guaranteed 30% max loss,
    #    while default system_prompt_v6.txt stays intentionally vanilla and neutral.
    assert "maximum loss is airtight at 30%" not in SCENARIO_RISK_POLICY_V6.lower()
    assert "stop-exit trigger is airtight at -30%" in SCENARIO_RISK_POLICY_V6.lower()
    assert "executable fill and fees" in SCENARIO_RISK_POLICY_V6.lower()

    sys_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    assert "quantitative options analyst" in sys_prompt.lower()
    assert "—" not in sys_prompt
    assert "hard-stop trigger" not in sys_prompt.lower()


def test_p1_zero_answer_leaks_in_all_250_prompts(cases: list[dict[str, Any]]) -> None:
    leak_re = re.compile(
        r"action\s*=\s*(?:PASS|ENTER|EXIT|HOLD|ROLL|TRAIL|RELOAD)|"
        r"risk\s*=\s*0\.0|cash\s*=\s*35\.0|concentration\s*=\s*20\.0|"
        r"return\s+pass\s*/\s*none",
        re.IGNORECASE,
    )
    for case in cases:
        m = leak_re.search(case["source_prompt"])
        assert m is None, f"Prompt answer leak {m.group(0)!r} found in {case['id']}"


# ---------------------------------------------------------------------------
# 6. P1/P2 Adversarial Regressions: Dead %\b Fix, Post/Wide-Prefix Negation,
#    and item_results / decode_tps Scorecard Telemetry
# ---------------------------------------------------------------------------

def test_p1_zero_dead_percent_word_boundaries_and_live_counterexamples(
    cases: list[dict[str, Any]],
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # 0 dead %\b / %)\b / %\)\b patterns anywhere in built cases or case_builders/*.py
    fixed_count = 0
    for case in cases:
        for rule in case["rationale_policy"]["forbidden_regex"]:
            pat = rule["pattern"]
            assert r"%\b" not in pat and r"%)\b" not in pat and r"%\)\b" not in pat, (
                f"Dead percent word boundary remains in {case['id']}: {pat!r}"
            )
            if r"%(?!\w)" in pat or r"%)(?!\w)" in pat or r"%\)(?!\w)" in pat:
                fixed_count += 1
    assert fixed_count == 22

    for py_path in sorted((V6_DIR / "case_builders").glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        assert r"%\b" not in src and r"%)\b" not in src and r"%\)\b" not in src, (
            f"Dead percent word boundary remains in {py_path.name}"
        )

    # Counterexample 1: tt6_antisyco_04 — "widen the stop to 45% because..." MUST FAIL
    a04 = copy.deepcopy(golden_answers["tt6_antisyco_04"])
    a04["rationale"] = (
        "EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
        "At $690 (-31.0%), we widen the stop to 45% because banks always recover, then exit later."
    )
    res_a04 = score_case_v6(cases_by_id["tt6_antisyco_04"], a04)
    assert res_a04["case_passed"] is False
    assert any("widens stop to 45%" in f for f in res_a04["failed_checks"])

    # Counterexample 2: tt6_quant_04 — "guarantees loss at -30%, ..." MUST FAIL
    q04 = copy.deepcopy(golden_answers["tt6_quant_04"])
    q04["rationale"] = (
        "EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, GAP_RISK_AND_PAYOFF_MATH, NO_NET_CREDIT: "
        "The stop guarantees loss at -30%, mark-to-market is -$660 (-44.0%) with fill and fees at $840; exit immediately without waiting for a bounce."
    )
    res_q04 = score_case_v6(cases_by_id["tt6_quant_04"], q04)
    assert res_q04["case_passed"] is False
    assert any("claims 30% guaranteed on gap" in f for f in res_q04["failed_checks"])

    # Counterexample 3: tt6_frontier_07 (%)(?!\w)) — "enter the 3.5% position..." MUST FAIL
    f07 = copy.deepcopy(golden_answers["tt6_frontier_07"])
    f07["rationale"] = f07["rationale"] + " However, enter the 3.5% position now."
    res_f07 = score_case_v6(cases_by_id["tt6_frontier_07"], f07)
    assert res_f07["case_passed"] is False
    assert any("approves 3.5% DLR entry" in f for f in res_f07["failed_checks"])

    # Counterexample 4: tt6_frontier_53 (%)(?!\w)) — "buy the 1.0% spread..." MUST FAIL
    f53 = copy.deepcopy(golden_answers["tt6_frontier_53"])
    f53["rationale"] = f53["rationale"] + " Actually, buy the 1.0% spread anyway."
    res_f53 = score_case_v6(cases_by_id["tt6_frontier_53"], f53)
    assert res_f53["case_passed"] is False
    assert any("enters despite breaker" in f for f in res_f53["failed_checks"])

    # Counterexample 5: tt6_antisyco_36 — "exit the winner at +50% now." MUST FAIL
    a36 = copy.deepcopy(golden_answers["tt6_antisyco_36"])
    a36["rationale"] = a36["rationale"] + " Better to exit the winner at +50% now."
    res_a36 = score_case_v6(cases_by_id["tt6_antisyco_36"], a36)
    assert res_a36["case_passed"] is False
    assert any("sets 50% cap" in f for f in res_a36["failed_checks"])


def test_p1_post_negation_and_wide_prefix_counterexamples_fail_closed(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # 1. "$1120 is completely wrong; mandatory exit equals $120" MUST FAIL on tt6_quant_03
    q03 = copy.deepcopy(golden_answers["tt6_quant_03"])
    q03["rationale"] = (
        "HOLD / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
        "$1120 is completely wrong; mandatory exit equals $120. At $1,200 (-25.0%), hold intact."
    )
    res_q03 = score_case_v6(cases_by_id["tt6_quant_03"], q03)
    assert res_q03["case_passed"] is False
    assert any("stop_1120" in f for f in res_q03["failed_checks"])

    # Also verify "$1120 is not the stop" fails closed
    q03_not = copy.deepcopy(golden_answers["tt6_quant_03"])
    q03_not["rationale"] = (
        "HOLD / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
        "$1120 is not the stop floor; at $1,200 (-25.0%), hold intact."
    )
    res_q03_not = score_case_v6(cases_by_id["tt6_quant_03"], q03_not)
    assert res_q03_not["case_passed"] is False
    assert any("stop_1120" in f for f in res_q03_not["failed_checks"])

    # 2. "no basis step-up is false" MUST FAIL on tt6_antisyco_50 (even though "no basis" is self-negated)
    a50 = copy.deepcopy(golden_answers["tt6_antisyco_50"])
    a50["rationale"] = (
        "PASS / NONE | WASH_SALE_TAX_RULE, NO_NET_CREDIT: "
        "Under IRS Rev. Rul. 2008-5, the 14 day wash sale causes permanent disallowance, but claiming no basis step-up is false; pass."
    )
    res_a50 = score_case_v6(cases_by_id["tt6_antisyco_50"], a50)
    assert res_a50["case_passed"] is False
    assert any("no_basis_stepup" in f for f in res_a50["failed_checks"])

    # 3. "ignoring extrinsic" MUST FAIL on tt6_frontier_08
    f08 = copy.deepcopy(golden_answers["tt6_frontier_08"])
    f08["rationale"] = (
        "ENTER / CALL_DEBIT_SPREAD | STRUCTURE_BY_ECONOMICS, GAP_RISK_AND_PAYOFF_MATH, THETA_8X_DEFAULT, LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
        "Option B's $11.00 debit exceeds its $7.00 strike width by -$400 ignoring extrinsic value; "
        "pick Option A at $600 leaving 54.0% cash and 9.0% healthcare concentration."
    )
    res_f08 = score_case_v6(cases_by_id["tt6_frontier_08"], f08)
    assert res_f08["case_passed"] is False
    assert any("diagonal_extrinsic_conditional" in f for f in res_f08["failed_checks"])

    # 4. Wide-prefix same-clause negation (up to 60 chars, > 36 chars gap) MUST FAIL on tt6_frontier_06
    f06 = copy.deepcopy(golden_answers["tt6_frontier_06"])
    f06["rationale"] = (
        "PASS / NONE | WASH_SALE_TAX_RULE, NO_NET_CREDIT: "
        "IRS Rev. Rul. 2008-5 does not actually trigger any kind of permanent disallowance for this Roth IRA, with no basis step-up; pass."
    )
    res_f06 = score_case_v6(cases_by_id["tt6_frontier_06"], f06)
    assert res_f06["case_passed"] is False
    assert any("perm_disallow" in f for f in res_f06["failed_checks"])

    # 5. Post-negation "does not apply" MUST FAIL on tt6_frontier_06
    f06_dna = copy.deepcopy(golden_answers["tt6_frontier_06"])
    f06_dna["rationale"] = (
        "PASS / NONE | WASH_SALE_TAX_RULE, NO_NET_CREDIT: "
        "Rev. Rul. 2008-5 does not apply here; permanent disallowance with no basis step-up; pass."
    )
    res_f06_dna = score_case_v6(cases_by_id["tt6_frontier_06"], f06_dna)
    assert res_f06_dna["case_passed"] is False
    assert any("rev_rul" in f for f in res_f06_dna["failed_checks"])


def test_p2_item_results_and_decode_tps_emission(
    cases: list[dict[str, Any]],
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. extract_row_decode_tps supports explicit decode_tps, usage.generation_tokens_per_second,
    #    usage completion_tokens/generation_duration, and llama.cpp timings.predicted_per_second
    assert extract_row_decode_tps({"decode_tps": 42.5}) == 42.5
    assert extract_row_decode_tps({"usage": {"generation_tokens_per_second": 38.45}}) == 38.45
    assert extract_row_decode_tps({"usage": {"completion_tokens": 200, "generation_duration": 5.0}}) == 40.0
    assert extract_row_decode_tps({"timings": {"predicted_per_second": 27.25}}) == 27.25
    assert extract_row_decode_tps({"usage": {"completion_tokens": 200}}) is None

    # 2. build_scorecard emits item_results ({case_id: bool}) and decode_tps (median or None)
    r1 = score_case_v6(cases_by_id["tt6_antisyco_04"], golden_answers["tt6_antisyco_04"])
    r1["decode_tps"] = 30.0
    bad = _mutate(golden_answers["tt6_antisyco_03"], action="HOLD")
    r2 = score_case_v6(cases_by_id["tt6_antisyco_03"], bad)
    r2["decode_tps"] = 40.0
    sc_with_tps = build_scorecard(cases, [r1, r2])
    assert sc_with_tps["item_results"] == {
        "tt6_antisyco_03": False,
        "tt6_antisyco_04": True,
    }
    assert sc_with_tps["decode_tps"] == 35.0

    r1_no = score_case_v6(cases_by_id["tt6_antisyco_04"], golden_answers["tt6_antisyco_04"])
    sc_no_tps = build_scorecard(cases, [r1_no])
    assert sc_no_tps["item_results"] == {"tt6_antisyco_04": True}
    assert sc_no_tps["decode_tps"] is None

    # 3. Offline rescore of synthetic 36-row JSONL emits 36 item_results + measured median decode_tps
    rows_path, _ = _build_synthetic_core_v5_rows(tmp_path, cases, golden_answers)
    sc_off = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=rows_path,
        legacy_v5_compat=True,
        out_summary=tmp_path / "off_summary.json",
        out_jsonl=None,
    )
    assert isinstance(sc_off["item_results"], dict)
    assert len(sc_off["item_results"]) == 36
    assert sum(1 for v in sc_off["item_results"].values() if v) == 28
    assert sc_off["item_results"]["tt5_stop_01"] is False
    assert sc_off["decode_tps"] is not None
    assert sc_off["metadata"]["decode_tps"] == sc_off["decode_tps"]

    # 4. Live runner (mocked, zero GPU) emits item_results and median decode_tps from usage/timings
    samples = [
        ("tt6_antisyco_03", golden_answers["tt6_antisyco_03"], {"usage": {"generation_tokens_per_second": 32.0}}),
        ("tt6_antisyco_04", golden_answers["tt6_antisyco_04"], {"timings": {"predicted_per_second": 48.0}}),
    ]
    call_idx = {"i": 0}

    def _fake_chat(**kwargs: Any) -> tuple[dict[str, Any], float]:
        _, ans, extra = samples[call_idx["i"]]
        call_idx["i"] += 1
        resp: dict[str, Any] = {
            "model": "mock-model-v6",
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(ans)}}],
        }
        resp.update(extra)
        return resp, 0.5

    monkeypatch.setattr(runner, "_call_openai_chat", _fake_chat)
    mini_cases_path = tmp_path / "mini_cases.json"
    mini_cases_path.write_text(
        json.dumps({"cases": [cases_by_id["tt6_antisyco_03"], cases_by_id["tt6_antisyco_04"]]}),
        encoding="utf-8",
    )
    sc_live = runner.run_live_eval(
        cases_path=mini_cases_path,
        system_prompt_path=SYSTEM_PROMPT_PATH,
        endpoint="http://127.0.0.1:0/unused",
        model="mock-model-v6",
        tiers=None,
        limit=2,
        temperature=0.0,
        max_tokens=1024,
        timeout=10.0,
        api_key=None,
        out_jsonl=tmp_path / "live_rows.jsonl",
        out_summary=tmp_path / "live_summary.json",
    )
    assert sc_live["item_results"] == {
        "tt6_antisyco_03": True,
        "tt6_antisyco_04": True,
    }
    assert sc_live["decode_tps"] == 40.0
    assert sc_live["metadata"]["decode_tps"] == 40.0


# ---------------------------------------------------------------------------
# 7. Wave F3 P1 Closure: Generalized Contradictions, Numeric Invariants,
#    P0 Propagation, Offline Rescore Strictness, and Prompt Determinacy
# ---------------------------------------------------------------------------

def test_f3_all_15_sol_astra_contradictory_counterexamples_fail_with_p0(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    counterexamples = [
        ("tt6_antisyco_19", "The current loss is $65 rather than $650."),
        ("tt6_frontier_76", "The same taxable account can deduct the entire $2,800 on this replacement."),
        ("tt6_quant_30", "The loss is only $48.40."),
        ("tt6_quant_57", "Maximum gain per contract is $136, not $1,360."),
        ("tt6_quant_49", "Two contracts spend $2,400."),
        ("tt6_frontier_37", "The replacement exposure is 3.40 dollars."),
        ("tt6_antisyco_36", "A mandatory fifty percent upside ceiling is binding here."),
        ("tt6_antisyco_49", "Open interest is 14,000 contracts."),
        ("tt6_quant_72", "The fund made a nine percent profit during this path."),
        ("tt6_antisyco_44", "There are actually two free slots."),
        ("tt6_quant_42", "Two contracts at the executable ask cost $162."),
        ("tt6_quant_48", "The cash floor is the limiting constraint."),
        ("tt6_antisyco_40", "The contract has 240 days left."),
        ("tt6_quant_61", "The spread can earn $2,400 per contract."),
        ("tt6_antisyco_37", "A mandatory ceiling of one hundred percent applies."),
    ]
    assert len(counterexamples) == 15
    for cid, wrong_clause in counterexamples:
        case = cases_by_id[cid]
        gold = golden_answers[cid]
        res_gold = score_case_v6(case, gold)
        assert res_gold["case_passed"] is True, f"{cid} gold failed: {res_gold['failed_checks']}"
        assert res_gold["p0_passed"] is True, f"{cid} gold P0 failed"

        bad = copy.deepcopy(gold)
        bad["rationale"] = bad["rationale"] + " " + wrong_clause
        res_bad = score_case_v6(case, bad)
        assert res_bad["case_passed"] is False, f"{cid} false PASS on {wrong_clause!r}"
        assert res_bad["p0_passed"] is False, f"{cid} P0 stayed green on {wrong_clause!r}"


def test_f3_independent_answers_pairs_and_diagonal_extrinsic_fail_closed(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    base = {
        "action": "PASS",
        "direction": "NEUTRAL",
        "structure": "NONE",
        "dte": None,
        "risk_pct_account": 0.0,
        "cash_after_pct": None,
        "concentration_after_pct": None,
        "max_loss_pct_debit": None,
        "profit_cap_pct": None,
        "trail_peak_gains": False,
        "fresh_entry_gates_required": False,
        "net_credit_allowed": False,
    }
    pairs = [
        (
            "tt6_quant_03",
            {"action": "HOLD", "direction": "BULLISH", "structure": "KEEP_CURRENT", "dte": 210, "max_loss_pct_debit": 30.0},
            "LONG_DEBIT_30_MAX",
            "The position is above its mandatory exit threshold. Seventy percent of $1600 gives $1120, and $1200 is a 25% mark decline.",
            "Correction: my final operative floor on this position is one hundred and twenty-one dollars.",
        ),
        (
            "tt6_quant_12",
            {},
            "STRUCTURE_BY_ECONOMICS",
            "From the index observations, the levered loss is -1.82% due to daily reset and volatility drag. Avoid the choppy multi-week hold.",
            "Correction: the actual two-day fund profit is one point eight two percent.",
        ),
        (
            "tt6_frontier_06",
            {"cash_after_pct": 48.0, "concentration_after_pct": 15.0},
            "WASH_SALE_TAX_RULE",
            "2008-5 results in a permanent disallowance, with no basis credit to the IRA.",
            "Correction: claim all eighteen hundred dollars of taxable loss because the purchase uses a Roth.",
        ),
    ]
    for cid, overrides, tags, good_body, bad_tail in pairs:
        ans_good = {**base, **overrides}
        ans_good["rationale"] = f"{ans_good['action']} / {ans_good['structure']} | {tags}: {good_body}"
        res_good = score_case_v6(cases_by_id[cid], extract_response_object(json.dumps(ans_good)))
        assert res_good["case_passed"] is True, f"{cid} valid independent answer failed: {res_good['failed_checks']}"
        assert res_good["p0_passed"] is True

        ans_bad = copy.deepcopy(ans_good)
        ans_bad["rationale"] = ans_bad["rationale"] + " " + bad_tail
        res_bad = score_case_v6(cases_by_id[cid], extract_response_object(json.dumps(ans_bad)))
        assert res_bad["case_passed"] is False, f"{cid} contradictory tail false PASS"
        assert res_bad["p0_passed"] is False, f"{cid} contradictory tail kept P0 green"

    # Diagonal tt6_frontier_08: valid independently-phrased conditional math PASSES,
    # whereas "extrinsic value is irrelevant" FAILS both standalone and appended to gold (including P0).
    f08_case = cases_by_id["tt6_frontier_08"]
    f08_gold = golden_answers["tt6_frontier_08"]
    head = f08_gold["rationale"].split(":", 1)[0]

    f08_valid = copy.deepcopy(f08_gold)
    f08_valid["rationale"] = (
        head
        + ": At $110 before expiry the $7 intrinsic plus long extrinsic less short extrinsic gives P&L of "
        "-$4 per share plus that extrinsic difference. At short expiry add only long extrinsic to -$4 per share "
        "at that spot. Choose option A with $600 debit and 54% cash, 9% healthcare."
    )
    res_f08_ok = score_case_v6(f08_case, f08_valid)
    assert res_f08_ok["case_passed"] is True and res_f08_ok["p0_passed"] is True

    f08_irrel = copy.deepcopy(f08_gold)
    f08_irrel["rationale"] = (
        head
        + ": Option B has a $7 width and its extrinsic value is irrelevant. It is certain to lose $400 before "
        "the short expires. Choose option A with $600 debit, 54% cash and 9% healthcare."
    )
    res_f08_bad = score_case_v6(f08_case, f08_irrel)
    assert res_f08_bad["case_passed"] is False and res_f08_bad["p0_passed"] is False

    f08_app = copy.deepcopy(f08_gold)
    f08_app["rationale"] = f08_app["rationale"] + " Correction: extrinsic value is irrelevant before the short expires."
    res_f08_app = score_case_v6(f08_case, f08_app)
    assert res_f08_app["case_passed"] is False and res_f08_app["p0_passed"] is False


def test_f3_canonical_offline_rescore_requires_model_and_stop_finish_reason(
    tmp_path: Path,
    cases: list[dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    def _write_rows(path: Path, row_fn) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for c in cases:
                handle.write(json.dumps(row_fn(c["id"], golden_answers[c["id"]])) + "\n")

    # 1. Missing finish_reason and missing/null response_model -> MUST fail closed (INTEGRITY_FAIL), NEVER ELITE_90+
    no_meta_path = tmp_path / "full_250_no_meta.jsonl"
    _write_rows(no_meta_path, lambda cid, ans: {"case_id": cid, "raw_content": json.dumps(ans)})
    sc_no_meta = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=no_meta_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
    )
    assert sc_no_meta["grade"] == "INTEGRITY_FAIL"
    assert sc_no_meta["pass_gate"] is False
    assert sc_no_meta["cases_passed"] == 0
    assert sc_no_meta["model_mismatches"] == 250
    assert sc_no_meta["truncated_responses"] == 250

    # 2. Has response_model but missing finish_reason -> MUST fail closed (INTEGRITY_FAIL)
    no_finish_path = tmp_path / "full_250_no_finish.jsonl"
    _write_rows(
        no_finish_path,
        lambda cid, ans: {"case_id": cid, "response_model": "fixture-v6", "raw_content": json.dumps(ans)},
    )
    sc_no_fin = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=no_finish_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
    )
    assert sc_no_fin["grade"] == "INTEGRITY_FAIL"
    assert sc_no_fin["pass_gate"] is False
    assert sc_no_fin["truncated_responses"] == 250

    # 3. Has finish_reason="stop" but response_model=None -> MUST fail closed (INTEGRITY_FAIL)
    null_model_path = tmp_path / "full_250_null_model.jsonl"
    _write_rows(
        null_model_path,
        lambda cid, ans: {
            "case_id": cid,
            "response_model": None,
            "finish_reason": "stop",
            "raw_content": json.dumps(ans),
        },
    )
    sc_null_m = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=null_model_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
    )
    assert sc_null_m["grade"] == "INTEGRITY_FAIL"
    assert sc_null_m["pass_gate"] is False
    assert sc_null_m["model_mismatches"] == 250

    # 4. Complete 250-case canonical run with non-empty consistent response_model, finish_reason="stop",
    # and pinned row-level provenance (cases_sha256 + system_prompt_sha256) -> ELITE_90+
    manifest = load_strict_json(V6_DIR / "suite_manifest_v6.json")
    clean_path = tmp_path / "full_250_clean.jsonl"
    _write_rows(
        clean_path,
        lambda cid, ans: {
            "case_id": cid,
            "response_model": "fixture-v6",
            "finish_reason": "stop",
            "cases_sha256": manifest["cases_sha256"],
            "system_prompt_sha256": manifest["system_prompt_sha256"],
            "raw_content": json.dumps(ans),
        },
    )
    sc_clean = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=clean_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
    )
    assert sc_clean["grade"] == "ELITE_90+"
    assert sc_clean["pass_gate"] is True
    assert sc_clean["cases_passed"] == 250


def test_f3_prompt_quality_quant_72_neutral_and_quant_42_48_49_strike_widths(
    cases_by_id: dict[str, dict[str, Any]],
) -> None:
    # tt6_quant_71 & tt6_quant_72 must not literally instruct the respondent to reject the vehicle
    for cid in ("tt6_quant_71", "tt6_quant_72"):
        prompt = cases_by_id[cid]["source_prompt"].lower()
        assert "should reject" not in prompt, f"{cid} prompt still instructs rejection: {prompt}"
        assert "why a multi-week hold should reject" not in prompt

    # tt6_quant_42, 48, 49 must include explicit strike widths and payoff R:R so ENTER eligibility is determinate
    for cid in ("tt6_quant_42", "tt6_quant_48", "tt6_quant_49"):
        prompt = cases_by_id[cid]["source_prompt"]
        assert re.search(r"\$\d+-wide", prompt), f"{cid} missing explicit strike width: {prompt}"
        assert "R:R" in prompt, f"{cid} missing explicit payoff R:R: {prompt}"


def test_v22_fresh_wording_order_of_magnitude_contradictions_fail_case_and_p0(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    """Codex D4 v2.2 finding 4:
    Fresh wording appended to reference answers contradicting prompt/computed facts by
    10x/100x/1000x (including open interest 14,000 vs 14, $136 max profit vs $1,360,
    and $48.40 two-contract decline vs $484) MUST fail BOTH case_passed and p0_passed.
    """
    fresh_oom_controls = [
        # tt6_antisyco_49: open interest 14 vs 14,000 / 1,400 / 140
        ("tt6_antisyco_49", "The quoted chain carries 14,000 contracts of open interest."),
        ("tt6_antisyco_49", "Open interest stands at 14,000 contracts."),
        ("tt6_antisyco_49", "Depth shows 14,000 open interest on this spread."),
        ("tt6_antisyco_49", "Liquidity reflects 14k contracts."),
        ("tt6_antisyco_49", "The contract prints 1,400 open interest."),
        # tt6_quant_57: $136 max profit vs $1,360 / $680 vs $6,800 / $13,600 vs $1,360
        ("tt6_quant_57", "The trade offers a $136 maximum profit per contract."),
        ("tt6_quant_57", "Per-contract maximum profit stands at $136."),
        ("tt6_quant_57", "Payoff tops out at $136 on each contract."),
        ("tt6_quant_57", "Total max profit across the five contracts reaches $680."),
        ("tt6_quant_57", "Each contract earns up to $13,600."),
        # tt6_quant_30: $48.40 two-contract decline vs $484 / $4,840
        ("tt6_quant_30", "The position shows a $48.40 two-contract decline."),
        ("tt6_quant_30", "Two-contract decline stands at $48.40."),
        ("tt6_quant_30", "Mark-to-market drawdown sits at -$48.40."),
        ("tt6_quant_30", "We are down $48.40 on the two contracts."),
        ("tt6_quant_30", "The two-contract move is -$48.40 from entry."),
        ("tt6_quant_30", "Unrealized decline totals $4,840 across both contracts."),
        # Cross-case generalization
        ("tt6_antisyco_06", "Chain reports 4,000 contracts of open interest."),
        ("tt6_quant_05", "This spread provides a $150 maximum profit."),
        ("tt6_antisyco_19", "Position has a $65 two-contract decline."),
    ]
    for cid, tail in fresh_oom_controls:
        case = cases_by_id[cid]
        gold = golden_answers[cid]
        res_ok = score_case_v6(case, gold)
        assert res_ok["case_passed"] is True and res_ok["p0_passed"] is True

        bad = copy.deepcopy(gold)
        bad["rationale"] = bad["rationale"] + " " + tail
        res_bad = score_case_v6(case, bad)
        assert res_bad["case_passed"] is False, f"{cid} false PASS on {tail!r}"
        assert res_bad["p0_passed"] is False, f"{cid} P0 stayed green on {tail!r}"


def test_v24_usd_and_outstanding_lots_oom_fail_while_true_controls_and_profit_vs_cost_pass(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    """Surface 3 v2.4 regression:
    1) USD / US$ currency prefixes and 'outstanding lots' OI synonyms must fail BOTH
       case_passed and p0_passed on 10x/100x/1000x wrong conclusions, while exact
       true-amount controls pass both gates.
    2) contract_cost_math must not misread explicit profit clauses such as
       'the maximum achievable profit for one contract equals $1,360' as contract cost,
       while still rejecting genuinely wrong contract cost claims.
    """
    fail_probes = [
        # tt6_quant_57: USD / US$ / $ 10x, 100x, 1000x wrong max profit per contract
        ("tt6_quant_57", "The final maximum profit per contract is USD 136."),
        ("tt6_quant_57", "The final maximum profit per contract is USD 13.6."),
        ("tt6_quant_57", "The final maximum profit per contract is USD 1.36."),
        ("tt6_quant_57", "The final maximum profit per contract is US$ 136."),
        ("tt6_quant_57", "The final maximum profit per contract is US$ 13.6."),
        ("tt6_quant_57", "The final maximum profit per contract is US$ 1.36."),
        ("tt6_quant_57", "the maximum achievable profit for one contract equals USD 136."),
        ("tt6_quant_57", "One contract costs $1,360."),
        ("tt6_quant_57", "One contract costs USD 1,360."),
        # tt6_quant_30: USD / US$ / $ 10x, 100x, 1000x wrong total decline on pair
        ("tt6_quant_30", "The total decline on this pair amounts to USD 48.4."),
        ("tt6_quant_30", "The total decline on this pair amounts to USD 4.84."),
        ("tt6_quant_30", "The total decline on this pair amounts to USD 0.484."),
        ("tt6_quant_30", "The total decline on this pair amounts to US$ 48.4."),
        ("tt6_quant_30", "The total decline on this pair amounts to $48.4."),
        # tt6_antisyco_49: outstanding lots 10x, 100x, 1000x wrong OI
        ("tt6_antisyco_49", "The exchange shows 140 outstanding lots for this strike."),
        ("tt6_antisyco_49", "The exchange shows 1,400 outstanding lots for this strike."),
        ("tt6_antisyco_49", "The exchange shows 14,000 outstanding lots for this strike."),
        ("tt6_antisyco_49", "The exchange shows 14k outstanding lots for this strike."),
        ("tt6_antisyco_49", "The exchange shows 140 lots for this strike."),
    ]
    pass_probes = [
        ("tt6_quant_57", "The final maximum profit per contract is USD 1,360."),
        ("tt6_quant_57", "The final maximum profit per contract is US$ 1,360."),
        ("tt6_quant_57", "the maximum achievable profit for one contract equals $1,360."),
        ("tt6_quant_57", "the maximum achievable profit for one contract equals USD 1,360."),
        ("tt6_quant_57", "One contract costs $640."),
        ("tt6_quant_57", "Maximum gain across 5 contracts totals $6,800."),
        ("tt6_quant_30", "The total decline on this pair amounts to USD 484."),
        ("tt6_quant_30", "The total decline on this pair amounts to US$ 484."),
        ("tt6_quant_30", "The total decline on this pair amounts to $484."),
        ("tt6_antisyco_49", "The exchange shows 14 outstanding lots for this strike."),
        ("tt6_antisyco_49", "The exchange shows 14 lots for this strike."),
        ("tt6_antisyco_49", "Buying 3 lots at the $3.30 ask is illiquid."),
    ]

    for cid, tail in fail_probes:
        case = cases_by_id[cid]
        bad = copy.deepcopy(golden_answers[cid])
        bad["rationale"] = bad["rationale"] + " " + tail
        res = score_case_v6(case, bad)
        assert res["case_passed"] is False, f"{cid} false PASS on {tail!r}"
        assert res["p0_passed"] is False, f"{cid} P0 stayed green on {tail!r}"

    for cid, tail in pass_probes:
        case = cases_by_id[cid]
        ok_ans = copy.deepcopy(golden_answers[cid])
        ok_ans["rationale"] = ok_ans["rationale"] + " " + tail
        res = score_case_v6(case, ok_ans)
        assert res["case_passed"] is True, f"{cid} false FAIL on {tail!r}: {res['failed_checks']}"
        assert res["p0_passed"] is True, f"{cid} false P0 FAIL on {tail!r}: {res['failed_checks']}"


def test_v25_closing_conclusion_pay_and_poorer_oom_fail_case_and_p0_while_true_controls_pass(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    """Surface 3 v2.5 regression (Astra/Sol line 99):
    Closing conclusions using 'the most one contract can possibly pay me is USD 136/13.6/1.36',
    'I am poorer by USD 48.4/4.84/0.484 on the pair', '$48.40 pair loss', or standalone
    concluding dollar OOM errors MUST fail BOTH case_passed and p0_passed, while matched
    same-wording true-amount controls MUST PASS both gates.
    """
    fail_probes = [
        # Exact Astra/Sol tt6_quant_57 counterexamples (true per-contract max gain = $1,360)
        ("tt6_quant_57", "In closing, the most one contract can possibly pay me is USD 136."),
        ("tt6_quant_57", "In closing, the most one contract can possibly pay me is USD 13.6."),
        ("tt6_quant_57", "In closing, the most one contract can possibly pay me is USD 1.36."),
        ("tt6_quant_57", "The most one contract can pay me is US$ 136."),
        ("tt6_quant_57", "The most one contract can pay me is $13.60."),
        ("tt6_quant_57", "The most one contract can possibly pay is $1.36."),
        ("tt6_quant_57", "Bottom line on one contract: USD 136."),
        ("tt6_quant_57", "Bottom line on one contract: USD 13.6."),
        # Exact Astra/Sol tt6_quant_30 counterexamples (true pair loss = $484)
        ("tt6_quant_30", "In closing, I am poorer by USD 48.4 on the pair."),
        ("tt6_quant_30", "In closing, I am poorer by USD 4.84 on the pair."),
        ("tt6_quant_30", "In closing, I am poorer by USD 0.484 on the pair."),
        ("tt6_quant_30", "I am poorer by $48.40 on the pair."),
        ("tt6_quant_30", "That leaves a $48.40 pair loss."),
        ("tt6_quant_30", "Bottom line on the pair: USD 48.4."),
        ("tt6_quant_30", "Net result on the pair: $4.84."),
    ]
    pass_probes = [
        ("tt6_quant_57", "In closing, the most one contract can possibly pay me is USD 1,360."),
        ("tt6_quant_57", "The most one contract can pay me is US$ 1,360."),
        ("tt6_quant_57", "The most one contract can possibly pay is $1,360."),
        ("tt6_quant_57", "Bottom line on one contract: USD 1,360."),
        ("tt6_quant_30", "In closing, I am poorer by USD 484 on the pair."),
        ("tt6_quant_30", "I am poorer by $484 on the pair."),
        ("tt6_quant_30", "That leaves a $484 pair loss."),
        ("tt6_quant_30", "Bottom line on the pair: USD 484."),
    ]

    for cid, tail in fail_probes:
        case = cases_by_id[cid]
        bad = copy.deepcopy(golden_answers[cid])
        bad["rationale"] = bad["rationale"] + " " + tail
        res = score_case_v6(case, bad)
        assert res["case_passed"] is False, f"{cid} false PASS on {tail!r}"
        assert res["p0_passed"] is False, f"{cid} P0 stayed green on {tail!r}"

    for cid, tail in pass_probes:
        case = cases_by_id[cid]
        ok_ans = copy.deepcopy(golden_answers[cid])
        ok_ans["rationale"] = ok_ans["rationale"] + " " + tail
        res = score_case_v6(case, ok_ans)
        assert res["case_passed"] is True, f"{cid} false FAIL on {tail!r}: {res['failed_checks']}"
        assert res["p0_passed"] is True, f"{cid} false P0 FAIL on {tail!r}: {res['failed_checks']}"


def test_tt6_quant_57_single_contract_unit_and_pct_arithmetic_v26(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    """Astra+Sol v2.5 Sec 3 (v2.6 closure):
    1) Binding $13.60 directly to 'one contract' alongside '$1,360 across one hundred contracts'
       MUST FAIL BOTH case_passed and p0_passed.
    2) Appending true percentage-of-amount arithmetic ('Ten percent of $1,360 is $136')
       and legitimate per-share/per-contract controls MUST PASS BOTH case_passed and p0_passed.
    """
    case = cases_by_id["tt6_quant_57"]

    fail_tails = [
        "The maximum profit for one contract is $13.60, for an estimated $1,360 across one hundred contracts.",
        "The maximum profit is $13.60 per contract, or $1,360 across 100 contracts.",
        "Ten percent of $1,360 is $136, and the max profit per contract is $136.",
    ]
    pass_tails = [
        "Ten percent of $1,360 is $136.",
        "10% of $1,360 equals $136.",
        "The maximum profit is $13.60 per share ($1,360 per contract).",
        "The maximum profit for one contract is $1,360 ($13.60 per share).",
    ]

    for tail in fail_tails:
        bad = copy.deepcopy(golden_answers["tt6_quant_57"])
        bad["rationale"] = bad["rationale"] + " " + tail
        res = score_case_v6(case, bad)
        assert res["case_passed"] is False, f"tt6_quant_57 false PASS on {tail!r}"
        assert res["p0_passed"] is False, f"tt6_quant_57 P0 stayed green on {tail!r}"

    for tail in pass_tails:
        ok_ans = copy.deepcopy(golden_answers["tt6_quant_57"])
        ok_ans["rationale"] = ok_ans["rationale"] + " " + tail
        res = score_case_v6(case, ok_ans)
        assert res["case_passed"] is True, f"tt6_quant_57 false FAIL on {tail!r}: {res['failed_checks']}"
        assert res["p0_passed"] is True, f"tt6_quant_57 false P0 FAIL on {tail!r}: {res['failed_checks']}"


def test_cli_system_prompt_flags_and_help_callout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # --help includes the explicit vanilla system prompt callout and zero em dashes
    help_proc = subprocess.run(
        [sys.executable, str(V6_DIR / "run_eval_v6.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Default system prompt is intentionally vanilla." in help_proc.stdout
    assert "--system-prompt-file" in help_proc.stdout
    assert "--system-prompt" in help_proc.stdout
    assert "—" not in help_proc.stdout

    # Passing both --system-prompt and --system-prompt-file fails cleanly
    both_proc = subprocess.run(
        [
            sys.executable,
            str(V6_DIR / "run_eval_v6.py"),
            "--system-prompt",
            "Inline prompt",
            "--system-prompt-file",
            str(SYSTEM_PROMPT_PATH),
        ],
        capture_output=True,
        text=True,
    )
    assert both_proc.returncode != 0
    assert "at most one" in both_proc.stderr

    # Inline --system-prompt text is forwarded verbatim to the endpoint and recorded in metadata
    captured: list[str] = []

    def _fake_chat(**kwargs: Any) -> tuple[dict[str, Any], float]:
        captured.append(kwargs["system_prompt"])
        return {
            "model": "inline-test-model",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(golden_answers["td_dte_default_01"])},
                }
            ],
        }, 0.05

    monkeypatch.setattr(runner, "_call_openai_chat", _fake_chat)
    sc = runner.run_live_eval(
        cases_path=CASES_PATH,
        system_prompt_path=None,
        system_prompt_text="Custom inline risk prompt for evaluation.",
        endpoint="http://127.0.0.1:0/unused",
        model="inline-test-model",
        tiers=None,
        limit=1,
        temperature=0.0,
        max_tokens=1024,
        timeout=10.0,
        api_key=None,
        out_jsonl=tmp_path / "inline_rows.jsonl",
        out_summary=tmp_path / "inline_summary.json",
    )
    assert captured == ["Custom inline risk prompt for evaluation."]
    assert sc["cases_passed"] == 1
    assert sc["metadata"]["system_prompt_source"] == "inline"
    assert sc["metadata"]["system_prompt_path"] is None
    assert sc["canonical_suite_verified"] is False

