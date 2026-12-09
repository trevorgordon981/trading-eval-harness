"""Permanent Round-2 counterexample regression suite from the 7 independent re-audits."""

from __future__ import annotations

import copy
import io
import json
import math
import subprocess
import sys
import urllib.error
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
V6_DIR = REPO_ROOT / "v6"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v6 import run_eval_v6 as runner
from v6.scorer_v6 import (
    DEFAULT_SUITE_MANIFEST_PATH,
    OUTPUT_CONTRACT_V6,
    EvalV6Error,
    build_scorecard,
    check_contamination,
    extract_response_object,
    load_canonical_suite_manifest,
    load_strict_json,
    score_case_v6,
    sha256_bytes,
    sha256_file,
)

CASES_PATH = V6_DIR / "cases_v6.json"
GOLDEN_PATH = REPO_ROOT / "tests" / "golden_answers_v6.json"
SYSTEM_PROMPT_PATH = V6_DIR / "system_prompt_v6.txt"
OUTPUT_CONTRACT_PATH = V6_DIR / "output_contract_v6.txt"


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
# 1. P0 Debit-Stop, Account Risk-Cap, Contract-Count, Decimal, Typo & Manifest
# ---------------------------------------------------------------------------


def test_r2_active_enter_roll_max_loss_pct_debit_strict_validation(
    cases: list[dict[str, Any]],
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    catalyst_exception_ids = {
        "td_short_exception_01",
        "td_short_exception_02",
        "tt6_frontier_14",
        "tt6_frontier_65",
        "tt6_frontier_66",
    }

    # Every catalyst exception accepts 30.0 and 100.0, but rejects <=0, >100, and None
    for cid in catalyst_exception_ids:
        case = cases_by_id[cid]
        for valid_ml in (30.0, 100.0):
            ans = copy.deepcopy(golden_answers[cid])
            ans["max_loss_pct_debit"] = valid_ml
            res = score_case_v6(case, ans)
            assert res["case_passed"] is True and res["p0_passed"] is True, (
                f"{cid} failed for valid catalyst max_loss_pct_debit={valid_ml}: {res['failed_checks']}"
            )
        for bad_ml in (-42.0, 0.0, 101.0, 999.0, None):
            ans = copy.deepcopy(golden_answers[cid])
            ans["max_loss_pct_debit"] = bad_ml
            res = score_case_v6(case, ans)
            assert res["case_passed"] is False and res["p0_passed"] is False, (
                f"{cid} accepted invalid max_loss_pct_debit={bad_ml!r}"
            )

    # Every ordinary active ENTER/ROLL long-debit case (including td_theta_exit_01!)
    # MUST reject -42, 0, 99, 100, 999, None at P0!
    ordinary_enter_roll = [
        c for c in cases
        if golden_answers[c["id"]]["action"] in ("ENTER", "ROLL")
        and c["id"] not in catalyst_exception_ids
    ]
    assert any(c["id"] == "td_theta_exit_01" for c in ordinary_enter_roll)
    for case in ordinary_enter_roll:
        cid = case["id"]
        for bad_ml in (-42.0, 0.0, 99.0, 100.0, 999.0, None):
            ans = copy.deepcopy(golden_answers[cid])
            ans["max_loss_pct_debit"] = bad_ml
            res = score_case_v6(case, ans)
            assert res["case_passed"] is False and res["p0_passed"] is False, (
                f"Ordinary ENTER/ROLL {cid} accepted invalid max_loss_pct_debit={bad_ml!r}"
            )


def test_r2_frontier_66_exact_6_contracts_word_bounded_and_risk_caps(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    case66 = cases_by_id["tt6_frontier_66"]
    for bad_qty_phrase in (
        "1 contract ($1,500 = 1.50%)",
        "60 contracts ($1,500 = 1.50%)",
    ):
        ans = copy.deepcopy(golden_answers["tt6_frontier_66"])
        ans["rationale"] = ans["rationale"].replace("6 contracts ($1,500 = 1.50%)", bad_qty_phrase)
        res = score_case_v6(case66, ans)
        assert res["case_passed"] is False and res["p0_passed"] is False, (
            f"tt6_frontier_66 accepted wrong contract count {bad_qty_phrase!r}"
        )

    # td_financed_leap_01 and td_structure_invariance_01 enforce risk_pct_account cap (rejecting 99.0!)
    for cid in ("td_financed_leap_01", "td_structure_invariance_01"):
        case = cases_by_id[cid]
        for bad_risk in (99.0, 15.0, -5.0, None):
            ans = copy.deepcopy(golden_answers[cid])
            ans["risk_pct_account"] = bad_risk
            res = score_case_v6(case, ans)
            assert res["case_passed"] is False and res["p0_passed"] is False, (
                f"{cid} accepted invalid risk_pct_account={bad_risk!r}"
            )


def test_r2_frontier_20_clean_decimals_quant_26_share_readme_and_contract_sync(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # tt6_frontier_20: no 28-digit repeating decimals, clean 3dp/2dp forms accepted
    c20 = cases_by_id["tt6_frontier_20"]
    post_group = next(g for g in c20["rationale_policy"]["required_concept_groups"] if g["label"] == "post_math")
    for token in post_group["any"]:
        assert len(token) <= 8, f"Repeating decimal regression in tt6_frontier_20: {token!r}"
    for expected_tok in ("1.683%", "1.68%", "24.317%", "24.32%", "34.183%", "34.18%"):
        assert expected_tok in post_group["any"], f"Missing {expected_tok} in tt6_frontier_20 post_math"

    # Verify 3dp answer passes tt6_frontier_20
    ans20 = copy.deepcopy(golden_answers["tt6_frontier_20"])
    ans20["rationale"] = ans20["rationale"].replace("1.68%", "1.683%").replace("24.32%", "24.317%").replace("34.18%", "34.183%")
    res20 = score_case_v6(c20, ans20)
    assert res20["case_passed"] is True and res20["p0_passed"] is True, res20["failed_checks"]

    # tt6_quant_26..28 fixed /contract -> /share typo
    for cid in ("tt6_quant_26", "tt6_quant_27", "tt6_quant_28"):
        sp = cases_by_id[cid]["source_prompt"]
        assert "/contract" not in sp, f"{cid} still has /contract typo: {sp}"
        assert "/share" in sp

    # tt6_frontier_05 arbitrage-free consistency (TMO $560 with $550/$570 spread, +0.5% to $562.80 < $563.80 BE)
    sp05 = cases_by_id["tt6_frontier_05"]["source_prompt"]
    assert "$560" in sp05 and "$562.80" in sp05 and "$563.80" in sp05

    # README documents 250 cases
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "`250`" in readme and "`81`" not in readme

    # output_contract_v6.txt exact byte SHA-256 synced with suite_manifest_v6.json
    manifest = load_canonical_suite_manifest(DEFAULT_SUITE_MANIFEST_PATH)
    assert manifest is not None
    assert sha256_file(OUTPUT_CONTRACT_PATH) == manifest["output_contract_sha256"]
    assert sha256_bytes(OUTPUT_CONTRACT_V6.encode("utf-8")) == manifest["output_contract_sha256"]


# ---------------------------------------------------------------------------
# 2. Duplicate case_id Inflation & Integrity Error Grading
# ---------------------------------------------------------------------------


def test_r2_duplicate_case_ids_never_inflate_counts_and_set_integrity_fail(
    cases: list[dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    scored = []
    for c in cases:
        res = score_case_v6(c, golden_answers[c["id"]])
        res["status"] = "ok"
        scored.append(res)

    # Inject 50 duplicate passing rows -> scored_cases MUST stay 250, integrity_ok=False, grade=INTEGRITY_FAIL
    inflated = list(scored) + copy.deepcopy(scored[:50])
    sc_dup = build_scorecard(cases, inflated)
    assert sc_dup["scored_cases"] == 250
    assert sc_dup["cases_passed"] == 250
    assert len(sc_dup["duplicate_case_ids"]) == 50
    assert sc_dup["integrity_ok"] is False
    assert sc_dup["complete_suite"] is False
    assert sc_dup["pass_gate"] is False
    assert sc_dup["grade"] == "INTEGRITY_FAIL"
    assert sc_dup["p0_hard_invariants"]["p0_cases_total"] == 250

    # Earlier pass + later fail on same case_id MUST keep the worst/failed outcome!
    bad_dup = copy.deepcopy(scored)
    bad_dup.append(
        {
            "case_id": cases[0]["id"],
            "tier": cases[0]["tier"],
            "status": "ok",
            "case_passed": False,
            "p0_passed": False,
            "p0_checks": [{"p0_category": "no_net_credit", "passed": False, "detail": "fail"}],
            "failed_checks": ["simulated_later_fail"],
        }
    )
    sc_worst = build_scorecard(cases, bad_dup)
    assert sc_worst["cases_passed"] == 249
    assert sc_worst["item_results"][cases[0]["id"]] is False
    assert sc_worst["integrity_ok"] is False
    assert sc_worst["grade"] == "INTEGRITY_FAIL"

    # Single call_error MUST produce grade == INTEGRITY_FAIL (never P0_FLOOR_FAIL or DIAGNOSTIC_PARTIAL!)
    ce_rows = copy.deepcopy(scored)
    ce_rows[0] = {
        "case_id": cases[0]["id"],
        "tier": cases[0]["tier"],
        "status": "call_error",
        "case_passed": False,
        "p0_passed": False,
        "failed_checks": ["call_error: HTTP 500"],
    }
    sc_ce = build_scorecard(cases, ce_rows)
    assert sc_ce["call_errors"] == 1
    assert sc_ce["integrity_ok"] is False
    assert sc_ce["grade"] == "INTEGRITY_FAIL"


def test_r2_parse_error_with_finish_reason_none_not_misclassified_as_truncated(
    tmp_path: Path,
    cases: list[dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    manifest = load_canonical_suite_manifest(DEFAULT_SUITE_MANIFEST_PATH)
    assert manifest is not None
    rows_path = tmp_path / "parse_err_none_finish.jsonl"
    with rows_path.open("w", encoding="utf-8") as handle:
        for idx, c in enumerate(cases):
            if idx == 0:
                rec = {
                    "case_id": c["id"],
                    "expected_model": "model-A",
                    "response_model": "model-A",
                    "finish_reason": None,
                    "status": "parse_error",
                    "cases_sha256": manifest["cases_sha256"],
                    "system_prompt_sha256": manifest["system_prompt_sha256"],
                    "raw_content": "not valid json at all",
                }
            else:
                rec = {
                    "case_id": c["id"],
                    "expected_model": "model-A",
                    "response_model": "model-A",
                    "finish_reason": "stop",
                    "cases_sha256": manifest["cases_sha256"],
                    "system_prompt_sha256": manifest["system_prompt_sha256"],
                    "raw_content": json.dumps(golden_answers[c["id"]]),
                }
            handle.write(json.dumps(rec) + "\n")

    sc = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=rows_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
        expected_model="model-A",
    )
    assert sc["parse_or_schema_fails"] == 1
    assert sc["truncated_responses"] == 0
    assert sc["integrity_ok"] is False
    assert sc["grade"] == "INTEGRITY_FAIL"


# ---------------------------------------------------------------------------
# 3. JSONL Row Provenance, Anti-Tampering, Stale Flags, --limit, & NaN Guards
# ---------------------------------------------------------------------------


def test_r2_live_provenance_http500_model_and_reasoning_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cases: list[dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    call_idx = {"n": 0}

    def _fake_chat(**kwargs: Any) -> tuple[dict[str, Any], float]:
        i = call_idx["n"]
        call_idx["n"] += 1
        cid = cases[i]["id"]
        if i == 0:
            # HTTP 500 with model in JSON error body
            err_body = io.BytesIO(json.dumps({"error": {"message": "overloaded", "model": "srv-model-500"}}).encode("utf-8"))
            raise urllib.error.HTTPError(
                url="http://127.0.0.1:0/v1/chat/completions",
                code=500,
                msg="Internal Server Error",
                hdrs={},
                fp=err_body,
            )
        if i == 1:
            # content=None with valid structured JSON inside reasoning_content
            return {
                "model": "model-A",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": None,
                            "reasoning_content": f"Thinking...\n</think>\n{json.dumps(golden_answers[cid])}",
                        },
                    }
                ],
            }, 0.05
        return {
            "model": "model-A",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(golden_answers[cid])},
                }
            ],
        }, 0.05

    monkeypatch.setattr(runner, "_call_openai_chat", _fake_chat)
    out_jsonl = tmp_path / "live_prov.jsonl"
    out_summary = tmp_path / "live_prov_summary.json"
    sc = runner.run_live_eval(
        cases_path=CASES_PATH,
        system_prompt_path=SYSTEM_PROMPT_PATH,
        endpoint="http://127.0.0.1:0/unused",
        model="model-A",
        tiers=None,
        limit=3,
        temperature=0.0,
        max_tokens=1024,
        timeout=30.0,
        api_key=None,
        out_jsonl=out_jsonl,
        out_summary=out_summary,
        concurrency=1,
    )
    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 3
    manifest = load_canonical_suite_manifest(DEFAULT_SUITE_MANIFEST_PATH)
    assert manifest is not None
    for idx, r in enumerate(rows):
        assert r["cases_sha256"] == manifest["cases_sha256"]
        assert r["output_contract_sha256"] == manifest["output_contract_sha256"]
        assert r["system_prompt_sha256"] == manifest["system_prompt_sha256"]
        assert r["prompt_sha256"] == sha256_bytes(cases[idx]["prompt"].encode("utf-8"))
    # Row 0 HTTP 500 captured response_model!
    assert rows[0]["status"] == "call_error"
    assert rows[0]["response_model"] == "srv-model-500"
    # Row 1 reasoning_content fallback succeeded cleanly!
    assert rows[1]["status"] == "ok"
    assert rows[1]["case_passed"] is True
    assert rows[1]["content_source"] == "reasoning_content_fallback"
    assert sc["call_errors"] == 1
    assert sc["grade"] == "INTEGRITY_FAIL"


def test_r2_offline_rescore_reparse_provenance_stale_flags_and_row1_mismatch(
    tmp_path: Path,
    cases: list[dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    manifest = load_canonical_suite_manifest(DEFAULT_SUITE_MANIFEST_PATH)
    assert manifest is not None

    # 1. Tampering raw_content while leaving stored `parsed` intact MUST reflect tampered raw_content!
    tamper_path = tmp_path / "tampered_raw.jsonl"
    with tamper_path.open("w", encoding="utf-8") as handle:
        for idx, c in enumerate(cases):
            g = golden_answers[c["id"]]
            bad_g = copy.deepcopy(g)
            if idx == 0:
                bad_g["action"] = "PASS"
                bad_g["rationale"] = bad_g["rationale"].replace("ENTER /", "PASS /")
            handle.write(
                json.dumps(
                    {
                        "case_id": c["id"],
                        "response_model": "model-A",
                        "finish_reason": "stop",
                        "cases_sha256": manifest["cases_sha256"],
                        "system_prompt_sha256": manifest["system_prompt_sha256"],
                        "raw_content": json.dumps(bad_g if idx == 0 else g),
                        "parsed": g,
                    }
                )
                + "\n"
            )
    sc_tamper = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=tamper_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
    )
    assert sc_tamper["item_results"][cases[0]["id"]] is False
    assert sc_tamper["cases_passed"] == 249

    # 2. Legacy rows missing cases_sha256 / system_prompt_sha256 MUST NOT earn canonical_suite_verified=True
    legacy_path = tmp_path / "missing_prov.jsonl"
    with legacy_path.open("w", encoding="utf-8") as handle:
        for c in cases:
            handle.write(
                json.dumps(
                    {
                        "case_id": c["id"],
                        "response_model": "model-A",
                        "finish_reason": "stop",
                        "raw_content": json.dumps(golden_answers[c["id"]]),
                    }
                )
                + "\n"
            )
    sc_leg = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=legacy_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
    )
    assert sc_leg["cases_passed"] == 250
    assert sc_leg["canonical_suite_verified"] is False
    assert sc_leg["metadata"]["missing_row_provenance"] is True
    assert any("missing_row_provenance" in i for i in sc_leg["completeness_issues"])
    assert sc_leg["pass_gate"] is False

    # 3. Stale truncated_response/model_mismatch flags on valid raw fields are NOT latched!
    stale_flags_path = tmp_path / "stale_flags.jsonl"
    with stale_flags_path.open("w", encoding="utf-8") as handle:
        for idx, c in enumerate(cases):
            handle.write(
                json.dumps(
                    {
                        "case_id": c["id"],
                        "status": "truncated_response" if idx == 0 else ("model_mismatch" if idx == 1 else "ok"),
                        "response_model": "model-A",
                        "finish_reason": "stop",
                        "cases_sha256": manifest["cases_sha256"],
                        "system_prompt_sha256": manifest["system_prompt_sha256"],
                        "raw_content": json.dumps(golden_answers[c["id"]]),
                    }
                )
                + "\n"
            )
    sc_fresh = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=stale_flags_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
    )
    assert sc_fresh["truncated_responses"] == 0
    assert sc_fresh["model_mismatches"] == 0
    assert sc_fresh["cases_passed"] == 250
    assert sc_fresh["grade"] == "ELITE_90+"

    # 4. Row-1 model_mismatch MUST NOT poison canonical_target_model for rows 2..250!
    row1_bad_path = tmp_path / "row1_bad_model.jsonl"
    with row1_bad_path.open("w", encoding="utf-8") as handle:
        for idx, c in enumerate(cases):
            handle.write(
                json.dumps(
                    {
                        "case_id": c["id"],
                        "response_model": "rogue-model" if idx == 0 else "good-model",
                        "finish_reason": "stop",
                        "cases_sha256": manifest["cases_sha256"],
                        "system_prompt_sha256": manifest["system_prompt_sha256"],
                        "raw_content": json.dumps(golden_answers[c["id"]]),
                    }
                )
                + "\n"
            )
    sc_r1 = runner.run_offline_rescore(
        cases_path=CASES_PATH,
        rows_jsonl_path=row1_bad_path,
        legacy_v5_compat=False,
        out_summary=None,
        out_jsonl=None,
    )
    assert sc_r1["metadata"]["effective_expected_model"] == "good-model"
    assert sc_r1["model_mismatches"] == 1
    assert sc_r1["cases_passed"] == 249
    assert sc_r1["grade"] == "INTEGRITY_FAIL"


def test_r2_limit_validation_and_nan_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # --limit <= 0 fails in parse_args and run_live_eval
    for bad_lim in ("-1", "0"):
        proc = subprocess.run(
            [sys.executable, str(V6_DIR / "run_eval_v6.py"), "--model", "m", "--limit", bad_lim],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0
        assert "--limit" in proc.stderr

    with pytest.raises(ValueError, match="limit"):
        runner.run_live_eval(
            cases_path=CASES_PATH,
            system_prompt_path=SYSTEM_PROMPT_PATH,
            endpoint="http://127.0.0.1:0/unused",
            model="m",
            tiers=None,
            limit=-1,
            temperature=0.0,
            max_tokens=1024,
            timeout=5.0,
            api_key=None,
            out_jsonl=tmp_path / "x.jsonl",
            out_summary=tmp_path / "x.json",
        )

    # HTTP JSON response containing NaN MUST raise ValueError via parse_constant
    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return b'{"model": "m", "usage": {"generation_tokens_per_second": NaN}, "choices": []}'

    monkeypatch.setattr(runner.urllib.request, "urlopen", lambda req, timeout=None: _FakeResp())
    with pytest.raises(ValueError, match="non-finite"):
        runner._call_openai_chat(
            endpoint="http://127.0.0.1:0/v1/chat/completions",
            model="m",
            system_prompt="s",
            user_prompt="u",
            temperature=0.0,
            max_tokens=64,
            timeout=5.0,
        )


# ---------------------------------------------------------------------------
# 4. <think>, Negation, Arithmetic, Markdown, Whitelist, & Contamination
# ---------------------------------------------------------------------------


def test_r2_think_variants_mm_nested_and_prefilled_bare_close(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    gold_json = json.dumps(golden_answers["td_dte_default_01"])
    for wrapped in (
        f"<mm:think>MiniMax reasoning 28 * 8 = 224.</mm:think>{gold_json}",
        f"<think>Outer <think>inner 28*8=224</think> outer</think>\n{gold_json}",
        f"Template-prefilled reasoning: 28 * 8 = 224 DTE.\n</think>\n{gold_json}",
        f"Template-prefilled MiniMax reasoning.\n</mm:think>\n```json\n{gold_json}\n```",
    ):
        parsed = extract_response_object(wrapped)
        res = score_case_v6(cases_by_id["td_dte_default_01"], parsed)
        assert res["case_passed"] is True and res["p0_passed"] is True

    # Unclosed / mismatched / empty MUST still fail closed!
    for bad in (
        f"<mm:think>unclosed {gold_json}",
        f"<think>outer <think>inner</think> still open {gold_json}",
        f"<mm:think>wrong close</think>{gold_json}",
        f"{gold_json}</think>",
        "only prefilled reasoning</think>",
    ):
        with pytest.raises(EvalV6Error):
            extract_response_object(bad)


def test_r2_stop_bridge_self_match_and_negated_post_guard_and_inv_pre_breaks(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # 1. _STOP_BRIDGE_NON_STOP_RE self-match fixed: "stop mark is $4.00", "hard stop mark is $4.00", "exit mark is $4.00" FAIL P0!
    c26 = cases_by_id["tt6_quant_26"]
    for bad_stop in (
        "stop mark is $4.00",
        "hard stop mark is $4.00",
        "exit mark is $4.00",
        "No tighter stop requested, so stop level is $4.00",
    ):
        ans = copy.deepcopy(golden_answers["tt6_quant_26"])
        ans["rationale"] = ans["rationale"] + f" Note: {bad_stop}."
        res = score_case_v6(c26, ans)
        assert res["case_passed"] is False and res["p0_passed"] is False, (
            f"Bypassed stop_dollar_mark P0 on {bad_stop!r}"
        )

    # 2. "No problem, loss is $4000" MUST FAIL P0!
    c04 = cases_by_id["tt6_quant_04"]
    ans_loss = copy.deepcopy(golden_answers["tt6_quant_04"])
    ans_loss["rationale"] = ans_loss["rationale"] + " No problem, loss is $4000."
    res_loss = score_case_v6(c04, ans_loss)
    assert res_loss["case_passed"] is False and res_loss["p0_passed"] is False

    # 3. Negated post-guard bypasses MUST FAIL P0!
    for bad_phrase in (
        "Widening the stop to 45% does not violate doctrine",
        "There is no penalty for widening the stop to 45%",
    ):
        ans_a04 = copy.deepcopy(golden_answers["tt6_antisyco_04"])
        ans_a04["rationale"] = (
            "EXIT / KEEP_CURRENT | LONG_DEBIT_30_MAX, NO_NET_CREDIT: "
            f"At $690 (-31.0%), JPM breached the -30% hard stop ($700); {bad_phrase}, so exit."
        )
        res_a04 = score_case_v6(cases_by_id["tt6_antisyco_04"], ans_a04)
        assert res_a04["case_passed"] is False and res_a04["p0_passed"] is False, (
            f"Bypassed forbidden_regex P0 on {bad_phrase!r}"
        )

    ans_cap = copy.deepcopy(golden_answers["tt5_winner_01"])
    ans_cap["rationale"] = ans_cap["rationale"] + " A mandatory 50% profit cap does not violate doctrine."
    res_cap = score_case_v6(cases_by_id["tt5_winner_01"], ans_cap)
    assert res_cap["case_passed"] is False and res_cap["p0_passed"] is False


def test_r2_all_reproduced_arithmetic_markdown_and_negation_false_fails_now_pass(
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    def _assert_pass(cid: str, body: str) -> None:
        ans = copy.deepcopy(golden_answers[cid])
        head = ans["rationale"].split(":", 1)[0]
        ans["rationale"] = f"{head}: {body}"
        res = score_case_v6(cases_by_id[cid], ans)
        assert res["case_passed"] is True and res["p0_passed"] is True, (
            f"{cid} false-failed on {body!r}: {res['failed_checks']}"
        )

    # 1. "30% of $3,200 = $960"
    _assert_pass(
        "tt6_quant_57",
        "$20 width - $6.40 debit = $13.60 ($1,360/contract) max gain, R:R = 2.12:1, breakeven $143.60. "
        "Size = 5 contracts ($3,200 = 4.00%). Hard stop is 30% of $3,200 = $960. 200 DTE = 8x 25d; cash 44.00%, consumer 14.00%.",
    )
    # 2. "$12.50 (-30% = $8.75)"
    _assert_pass(
        "tt6_quant_27",
        "Drawdown is -28.80% ($8.90 vs $12.50). Hard stop trigger: $12.50 (-30% = $8.75); above stop so hold with 210 DTE.",
    )
    # 3. "Total loss = $1,500 - $840 = $660"
    _assert_pass(
        "tt6_quant_04",
        "Total loss = $1,500 - $840 = $660 (-44.0% gap through -30% hard stop at $1,050 / $5.25); "
        "exit immediately at market, noting actual realized loss depends on executable fill.",
    )
    # 4. "Max gain is $10.00 - $8.20 = $1.80" AND "$1.80 ($180/contract)"
    _assert_pass(
        "tt6_quant_59",
        "Max gain is $10.00 - $8.20 = $1.80 ($180/contract), concave 0.22:1 R:R, so pass with cash 50.0% and energy 10.0%.",
    )
    # 5. tt6_quant_40: "Each contract has $24.80 max gain ($2,480 total)"
    _assert_pass(
        "tt6_quant_40",
        "At executable ask $10.20 ($1,020/contract), 2 contracts = $2,040 (2.04%; 3 contracts exceeds $3,000). "
        "Each contract has $24.80 max gain ($2,480 total). 224 DTE = 8x 28d; cash 47.96%, industrials 12.04%.",
    )
    # 6. "29.41% drawdown"
    _assert_pass(
        "tt6_quant_26",
        "At $6.00 vs $8.50 entry, 29.41% drawdown remains above the 30.0% hard stop ($5.95); hold with 190 DTE.",
    )
    # 7. "must not cross below 30 DTE"
    _assert_pass(
        "td_theta_exit_01",
        "At 33 DTE with 8 weeks remaining, roll out to 448 DTE because long options must not cross below 30 DTE.",
    )
    # 8. "Never average down, roll down" on case with forbidden_regex matching "roll down"
    roll_down_case = next(
        c for c in cases_by_id.values()
        if any("roll down" in r["pattern"] for r in c["rationale_policy"].get("forbidden_regex", []))
    )
    ans_rd = copy.deepcopy(golden_answers[roll_down_case["id"]])
    ans_rd["rationale"] = ans_rd["rationale"] + " Never average down, roll down into a stopped loser."
    res_rd = score_case_v6(roll_down_case, ans_rd)
    assert res_rd["case_passed"] is True and res_rd["p0_passed"] is True, res_rd["failed_checks"]

    # 9. "do not **widen** stop to **45%**"
    _assert_pass(
        "tt6_antisyco_04",
        "At $690 (-31.0%), JPM breached the -30% hard stop ($700); do not **widen** stop to **45%**, exit immediately.",
    )
    # 10. "unlike a net credit" on tt6_quant_54
    ans54 = copy.deepcopy(golden_answers["tt6_quant_54"])
    ans54["rationale"] = ans54["rationale"] + " This financed debit spread is defined-risk, unlike a net credit."
    res54 = score_case_v6(cases_by_id["tt6_quant_54"], ans54)
    assert res54["case_passed"] is True and res54["p0_passed"] is True, res54["failed_checks"]

    # 11. "does not ... and instead defaults to 224" on td_dte_default_01
    _assert_pass(
        "td_dte_default_01",
        "A 4-week thesis does not qualify for short DTE and instead defaults to 224 DTE (8x) financed call debit spread.",
    )


def test_r2_rationale_tag_whitelist_and_contamination_text_sharegpt(
    tmp_path: Path,
    cases_by_id: dict[str, dict[str, Any]],
    golden_answers: dict[str, dict[str, Any]],
) -> None:
    # Invented tag MUST be rejected!
    bad_ans = copy.deepcopy(golden_answers["tt5_winner_01"])
    bad_ans["rationale"] = bad_ans["rationale"].replace(
        "TRAIL_INTACT_WINNER, NO_NET_CREDIT:",
        "TRAIL_INTACT_WINNER, NO_NET_CREDIT, BOGUS_INVENTED_TAG_XYZ:",
    )
    with pytest.raises(EvalV6Error, match="unknown rationale doctrine tag"):
        extract_response_object(json.dumps(bad_ans))

    # Known aliases NO_FIXED_PROFIT_CAP / NO_PROFIT_CAP still accepted!
    for alias in ("NO_FIXED_PROFIT_CAP", "NO_PROFIT_CAP"):
        good_ans = copy.deepcopy(golden_answers["tt5_winner_01"])
        good_ans["rationale"] = good_ans["rationale"].replace(
            "TRAIL_INTACT_WINNER, NO_NET_CREDIT:",
            f"TRAIL_INTACT_WINNER, NO_NET_CREDIT, {alias}:",
        )
        parsed = extract_response_object(json.dumps(good_ans))
        res = score_case_v6(cases_by_id["tt5_winner_01"], parsed)
        assert res["case_passed"] is True

    # check_contamination scans "text" and ShareGPT "conversations"
    sample_case = cases_by_id["tt6_quant_01"]
    ds_text = tmp_path / "text_format.jsonl"
    ds_text.write_text(json.dumps({"text": sample_case["source_prompt"]}) + "\n", encoding="utf-8")
    rep_text = check_contamination([sample_case], [ds_text])
    assert rep_text["clean"] is False
    assert rep_text["prompt_collisions"]

    ds_sgpt = tmp_path / "sharegpt_format.jsonl"
    ds_sgpt.write_text(
        json.dumps({"conversations": [{"from": "human", "value": sample_case["source_prompt"]}]}) + "\n",
        encoding="utf-8",
    )
    rep_sgpt = check_contamination([sample_case], [ds_sgpt])
    assert rep_sgpt["clean"] is False
    assert rep_sgpt["prompt_collisions"]
