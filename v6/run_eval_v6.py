#!/usr/bin/env python3
"""CLI runner for trading-eval-harness v6 (live OpenAI-compatible endpoint, offline demo, or offline rescore).

Default system prompt is intentionally vanilla. Pass --system-prompt-file <path>
(or --system-prompt) to evaluate your own trading rules, risk constraints, or persona.

Examples:
  # Run zero-API offline golden-answer demo:
  python3 v6/run_eval_v6.py --offline-demo

  # Offline re-score saved JSONL with zero GPU/API calls:
  python3 v6/run_eval_v6.py \
      --offline-rescore ./results/eval_v6_rows.jsonl \
      --out-summary ./results/rescore_summary.json

  # Live run against an OpenAI-compatible endpoint:
  python3 v6/run_eval_v6.py \
      --endpoint http://127.0.0.1:8000/v1/chat/completions \
      --model my-quant-model \
      --system-prompt-file ./my_trading_rules.txt \
      --out-jsonl eval_v6_rows.jsonl \
      --out-summary eval_v6_summary.json

  # Anti-contamination audit against training datasets:
  python3 v6/run_eval_v6.py \
      --check-contamination ./data/sft_train.jsonl ./data/dpo_train.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import http.client
import json
import os
import statistics
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from v6.scorer_v6 import (
    CANONICAL_EXPECTED_COUNT,
    CANONICAL_TIER_COUNTS,
    CASE_SCHEMA_VERSION,
    DEFAULT_SUITE_MANIFEST_PATH,
    OUTPUT_CONTRACT_V6,
    TIERS,
    TIER_WEIGHTS,
    EvalV6Error,
    build_scorecard,
    check_contamination,
    extract_response_object,
    extract_row_decode_tps,
    load_canonical_suite_manifest,
    load_strict_json,
    score_case_v6,
    sha256_bytes,
    sha256_file,
)


DEFAULT_DIR = Path(__file__).resolve().parent
DEFAULT_CASES = DEFAULT_DIR / "cases_v6.json"
DEFAULT_SYSTEM_PROMPT = DEFAULT_DIR / "system_prompt_v6.txt"
DEFAULT_GOLDEN_ANSWERS = _REPO_ROOT / "tests" / "golden_answers_v6.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _model_matches(
    expected_model: str,
    response_model: Any,
    allowed_aliases: Iterable[str] | None = None,
) -> bool:
    if not isinstance(response_model, str) or not response_model.strip():
        return False
    allowed = {expected_model.strip()}
    for alias in allowed_aliases or ():
        if isinstance(alias, str) and alias.strip():
            allowed.add(alias.strip())
    return response_model.strip() in allowed


def _is_valid_stop_finish_reason(finish_reason: Any) -> bool:
    return isinstance(finish_reason, str) and finish_reason.strip().lower() in ("stop", "eos")


def _is_explicit_truncation_finish_reason(finish_reason: Any) -> bool:
    return isinstance(finish_reason, str) and finish_reason.strip().lower() in ("length", "max_tokens")


def _reject_non_finite_json(val: str) -> Any:
    raise ValueError(f"non-finite JSON constant {val!r}")


def _extract_http_error_model(exc: urllib.error.HTTPError) -> str | None:
    try:
        if exc.headers:
            for hdr in ("X-Model", "x-model", "OpenAI-Model", "openai-model"):
                hv = exc.headers.get(hdr)
                if isinstance(hv, str) and hv.strip():
                    return hv.strip()
        raw_body = exc.read()
        if raw_body:
            data = json.loads(raw_body.decode("utf-8", errors="replace"), parse_constant=_reject_non_finite_json)
            if isinstance(data, dict):
                m = data.get("model")
                if isinstance(m, str) and m.strip():
                    return m.strip()
                err = data.get("error")
                if isinstance(err, dict):
                    em = err.get("model")
                    if isinstance(em, str) and em.strip():
                        return em.strip()
    except Exception:
        return None
    return None


def _atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically using tmp + flush + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _verify_canonical_cases_doc(
    cases_path: Path,
    cases_doc: dict[str, Any],
    manifest_path: Path = DEFAULT_SUITE_MANIFEST_PATH,
    system_prompt_path: Path | None = None,
    system_prompt_text: str | None = None,
    observed_system_prompt_shas: Iterable[str] | None = None,
) -> tuple[bool, list[str], str | None, str, str | None]:
    """Verify canonical suite metadata, tier_weights, pinned cases SHA-256, and pinned system_prompt SHA-256."""
    actual_sha = sha256_file(cases_path)
    issues: list[str] = []

    if cases_doc.get("schema") != CASE_SCHEMA_VERSION:
        issues.append(f"canonical_schema_mismatch: got {cases_doc.get('schema')!r}, expected {CASE_SCHEMA_VERSION!r}")
    if cases_doc.get("count") != CANONICAL_EXPECTED_COUNT:
        issues.append(
            f"canonical_count_mismatch: got {cases_doc.get('count')!r}, expected {CANONICAL_EXPECTED_COUNT}"
        )
    if cases_doc.get("tier_counts") != CANONICAL_TIER_COUNTS:
        issues.append(
            f"canonical_tier_counts_mismatch: got {cases_doc.get('tier_counts')!r}, expected {CANONICAL_TIER_COUNTS!r}"
        )
    if cases_doc.get("tier_weights") != TIER_WEIGHTS:
        issues.append(
            f"canonical_tier_weights_mismatch: got {cases_doc.get('tier_weights')!r}, expected {TIER_WEIGHTS!r}"
        )
    expected_contract_sha = sha256_bytes(OUTPUT_CONTRACT_V6.encode("utf-8"))
    if cases_doc.get("output_contract_sha256") != expected_contract_sha:
        issues.append("canonical_output_contract_sha256_mismatch")

    expected_cases_sha: str | None = None
    pinned_system_prompt_sha: str | None = None
    manifest = load_canonical_suite_manifest(manifest_path)
    if manifest is not None:
        expected_cases_sha = manifest.get("cases_sha256")
        pinned_system_prompt_sha = manifest.get("system_prompt_sha256")
        if manifest.get("schema") != CASE_SCHEMA_VERSION:
            issues.append(f"manifest_schema_mismatch: got {manifest.get('schema')!r}")
        if manifest.get("expected_count") != CANONICAL_EXPECTED_COUNT:
            issues.append(f"manifest_expected_count_mismatch: got {manifest.get('expected_count')!r}")
        if manifest.get("tier_counts") != CANONICAL_TIER_COUNTS:
            issues.append(f"manifest_tier_counts_mismatch: got {manifest.get('tier_counts')!r}")
        if manifest.get("tier_weights") != TIER_WEIGHTS:
            issues.append(
                f"manifest_tier_weights_mismatch: got {manifest.get('tier_weights')!r}, expected {TIER_WEIGHTS!r}"
            )
        if manifest.get("output_contract_sha256") != expected_contract_sha:
            issues.append("manifest_output_contract_sha256_mismatch")
        if not expected_cases_sha or actual_sha != expected_cases_sha:
            issues.append(
                f"canonical_cases_sha256_mismatch: actual={actual_sha[:12]} != pinned={(expected_cases_sha or 'none')[:12]}"
            )
        if system_prompt_text is not None:
            actual_sp_sha = sha256_bytes(system_prompt_text.encode("utf-8"))
            if not pinned_system_prompt_sha or actual_sp_sha != pinned_system_prompt_sha:
                issues.append(
                    f"canonical_system_prompt_sha256_mismatch: actual={actual_sp_sha[:12]} != pinned={(pinned_system_prompt_sha or 'none')[:12]}"
                )
        elif system_prompt_path is not None:
            if not system_prompt_path.exists():
                issues.append(f"canonical_system_prompt_missing: {system_prompt_path}")
            else:
                actual_sp_sha = sha256_file(system_prompt_path)
                if not pinned_system_prompt_sha or actual_sp_sha != pinned_system_prompt_sha:
                    issues.append(
                        f"canonical_system_prompt_sha256_mismatch: actual={actual_sp_sha[:12]} != pinned={(pinned_system_prompt_sha or 'none')[:12]}"
                    )
        if observed_system_prompt_shas:
            for sp_sha in sorted(set(observed_system_prompt_shas)):
                if not pinned_system_prompt_sha or sp_sha != pinned_system_prompt_sha:
                    issues.append(
                        f"canonical_row_system_prompt_sha256_mismatch: actual={sp_sha[:12]} != pinned={(pinned_system_prompt_sha or 'none')[:12]}"
                    )
    else:
        issues.append("canonical_suite_manifest_missing")

    return (not issues), issues, expected_cases_sha, actual_sha, pinned_system_prompt_sha


def _call_openai_chat(
    *,
    endpoint: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    api_key: str | None = None,
) -> tuple[dict[str, Any], float]:
    body = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"), parse_constant=_reject_non_finite_json)
    elapsed = round(time.monotonic() - t0, 3)
    return payload, elapsed


def run_offline_rescore(
    *,
    cases_path: Path,
    rows_jsonl_path: Path,
    legacy_v5_compat: bool,
    out_summary: Path | None,
    out_jsonl: Path | None,
    expected_model: str | None = None,
    allowed_model_aliases: Iterable[str] | None = None,
    manifest_path: Path = DEFAULT_SUITE_MANIFEST_PATH,
    system_prompt_path: Path | None = None,
) -> dict[str, Any]:
    cases_doc = load_strict_json(cases_path)
    cases = cases_doc.get("cases")
    if not isinstance(cases, list):
        raise EvalV6Error(f"cases_path {cases_path} missing 'cases' list")
    cases_by_id = {c["id"]: c for c in cases}

    scored_rows: list[dict[str, Any]] = []
    out_records: list[dict[str, Any]] = []
    unknown_ids: list[str] = []
    observed_models: set[str] = set()
    observed_expected_models: set[str] = set()
    observed_sp_shas: set[str] = set()
    observed_cases_shas: set[str] = set()
    observed_contract_shas: set[str] = set()
    missing_sp_sha_rows = 0
    missing_cases_sha_rows = 0
    prompt_sha_mismatch_ids: list[str] = []
    canonical_target_model: str | None = (
        expected_model.strip() if isinstance(expected_model, str) and expected_model.strip() else None
    )
    decode_tps_values: list[float] = []

    raw_rows_loaded: list[tuple[int, dict[str, Any]]] = []
    with rows_jsonl_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, parse_constant=_reject_non_finite_json)
            except (json.JSONDecodeError, ValueError) as exc:
                raise EvalV6Error(f"invalid JSON in {rows_jsonl_path} line {line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise EvalV6Error(f"non-object JSON in {rows_jsonl_path} line {line_no}")
            raw_rows_loaded.append((line_no, row))

    # Determine canonical_target_model via majority vote over non-call_error rows
    # so a single row-1 model_mismatch cannot poison the target identity for rows 2..N.
    if canonical_target_model is None:
        exp_counter: Counter[str] = Counter()
        resp_counter: Counter[str] = Counter()
        for _, row in raw_rows_loaded:
            cid = row.get("case_id") or row.get("id")
            if cid not in cases_by_id or row.get("status") == "call_error":
                continue
            rem = row.get("expected_model")
            if isinstance(rem, str) and rem.strip():
                exp_counter[rem.strip()] += 1
            rm = row.get("response_model")
            if isinstance(rm, str) and rm.strip():
                resp_counter[rm.strip()] += 1
        if exp_counter:
            canonical_target_model = exp_counter.most_common(1)[0][0]
        elif resp_counter:
            canonical_target_model = resp_counter.most_common(1)[0][0]

    for line_no, row in raw_rows_loaded:
        cid = row.get("case_id") or row.get("id")
        if cid not in cases_by_id:
            unknown_ids.append(str(cid))
            continue
        case = cases_by_id[cid]

        row_sp_sha = row.get("system_prompt_sha256")
        if isinstance(row_sp_sha, str) and row_sp_sha.strip():
            observed_sp_shas.add(row_sp_sha.strip())
        else:
            missing_sp_sha_rows += 1

        row_cases_sha = row.get("cases_sha256")
        if isinstance(row_cases_sha, str) and row_cases_sha.strip():
            observed_cases_shas.add(row_cases_sha.strip())
        else:
            missing_cases_sha_rows += 1

        row_contract_sha = row.get("output_contract_sha256")
        if isinstance(row_contract_sha, str) and row_contract_sha.strip():
            observed_contract_shas.add(row_contract_sha.strip())

        row_prompt_sha = row.get("prompt_sha256")
        if isinstance(row_prompt_sha, str) and row_prompt_sha.strip():
            expected_prompt_sha = sha256_bytes(case["prompt"].encode("utf-8"))
            if row_prompt_sha.strip() != expected_prompt_sha:
                prompt_sha_mismatch_ids.append(cid)

        row_tps = extract_row_decode_tps(row)
        if row_tps is not None:
            decode_tps_values.append(row_tps)

        row_status = row.get("status")
        if row_status == "call_error":
            scored = {
                "case_id": cid,
                "tier": case["tier"],
                "status": "call_error",
                "case_passed": False,
                "p0_passed": False,
                "failed_checks": [row.get("error", "call_error")],
            }
            scored_rows.append(scored)
            out_records.append({**row, "v6_score": scored})
            continue

        resp_model = row.get("response_model")
        has_nonempty_model = isinstance(resp_model, str) and bool(resp_model.strip())
        if has_nonempty_model:
            observed_models.add(resp_model.strip())

        row_exp_model = row.get("expected_model")
        has_nonempty_row_exp = isinstance(row_exp_model, str) and bool(row_exp_model.strip())
        if has_nonempty_row_exp:
            observed_expected_models.add(row_exp_model.strip())

        # Recompute model identity & finish_reason strictly from raw fields (never latch stale status flags!)
        integrity_fails: list[str] = []
        model_mismatch = False
        finish_reason = row.get("finish_reason")
        explicit_truncation = _is_explicit_truncation_finish_reason(finish_reason)
        invalid_finish = False

        if not legacy_v5_compat:
            if not has_nonempty_model:
                model_mismatch = True
                integrity_fails.append(
                    f"model_missing_or_empty: response_model={resp_model!r} (required in canonical offline rescore)"
                )
            else:
                if canonical_target_model and not _model_matches(
                    canonical_target_model, resp_model, allowed_model_aliases
                ):
                    model_mismatch = True
                    integrity_fails.append(
                        f"model_mismatch: expected={canonical_target_model!r}, response_model={resp_model!r}"
                    )
                if has_nonempty_row_exp and canonical_target_model and not _model_matches(
                    canonical_target_model, row_exp_model, allowed_model_aliases
                ):
                    model_mismatch = True
                    integrity_fails.append(
                        f"expected_model_mismatch: run_expected={canonical_target_model!r}, row_expected={row_exp_model!r}"
                    )

            if not _is_valid_stop_finish_reason(finish_reason):
                invalid_finish = True
        else:
            target_model = canonical_target_model
            if target_model and ("response_model" in row or expected_model is not None):
                if not _model_matches(target_model, resp_model, allowed_model_aliases):
                    model_mismatch = True
                    integrity_fails.append(
                        f"model_mismatch: expected={target_model!r}, response_model={resp_model!r}"
                    )

            if "finish_reason" in row and not _is_valid_stop_finish_reason(finish_reason):
                invalid_finish = True

        # Helper to freshly parse raw_content (with clean reasoning_content fallback if raw_content empty)
        has_raw_key = "raw_content" in row
        raw_content = row.get("raw_content")
        reasoning_content = row.get("reasoning_content")
        parsed_obj = row.get("parsed")

        def _parse_row_fresh() -> dict[str, Any]:
            if has_raw_key:
                if isinstance(raw_content, str) and raw_content.strip():
                    return extract_response_object(raw_content)
                if isinstance(reasoning_content, str) and reasoning_content.strip():
                    return extract_response_object(reasoning_content)
                raise EvalV6Error(
                    f"row line {line_no} has empty raw_content (refusing stale parsed fallback)"
                )
            if isinstance(reasoning_content, str) and reasoning_content.strip():
                return extract_response_object(reasoning_content)
            if legacy_v5_compat and isinstance(parsed_obj, dict):
                return extract_response_object(json.dumps(parsed_obj, allow_nan=False))
            raise EvalV6Error(f"row line {line_no} missing raw_content")

        # Explicit truncation (finish_reason == "length"/"max_tokens") or model_mismatch
        truncated = explicit_truncation
        if invalid_finish and not explicit_truncation:
            # Distinguish parse_error with finish_reason=None from valid output missing finish_reason
            try:
                _parse_row_fresh()
                truncated = True
            except EvalV6Error as parse_exc:
                if not model_mismatch:
                    scored = {
                        "case_id": cid,
                        "tier": case["tier"],
                        "status": "parse_error",
                        "case_passed": False,
                        "p0_passed": False,
                        "failed_checks": [f"parse_or_schema_error: {parse_exc}"],
                    }
                    if row_tps is not None:
                        scored["decode_tps"] = round(row_tps, 3)
                    scored_rows.append(scored)
                    rec_out = {k: v for k, v in row.items() if k != "parsed"}
                    rec_out["v6_score"] = scored
                    out_records.append(rec_out)
                    continue

        if truncated:
            integrity_fails.append(
                f"truncated_response: finish_reason={finish_reason!r} (expected 'stop' or 'eos')"
            )

        if model_mismatch or truncated:
            status_label = "model_mismatch" if model_mismatch else "truncated_response"
            scored = {
                "case_id": cid,
                "tier": case["tier"],
                "status": status_label,
                "model_mismatch": model_mismatch,
                "truncated_response": truncated,
                "case_passed": False,
                "p0_passed": False,
                "failed_checks": integrity_fails,
            }
            scored_rows.append(scored)
            out_records.append({**row, "v6_score": scored})
            continue

        try:
            parsed = _parse_row_fresh()
            scored = score_case_v6(case, parsed, legacy_v5_compat=legacy_v5_compat)
            scored["status"] = "ok"
            rec_out = {**row, "parsed": parsed, "v6_score": scored}
        except EvalV6Error as exc:
            scored = {
                "case_id": cid,
                "tier": case["tier"],
                "status": "parse_error",
                "case_passed": False,
                "p0_passed": False,
                "failed_checks": [f"parse_or_schema_error: {exc}"],
            }
            rec_out = {k: v for k, v in row.items() if k != "parsed"}
            rec_out["v6_score"] = scored
        if row_tps is not None:
            scored["decode_tps"] = round(row_tps, 3)
        scored_rows.append(scored)
        out_records.append(rec_out)

    canonical_ok, canonical_issues, pinned_sha, actual_sha, pinned_sp_sha = _verify_canonical_cases_doc(
        cases_path,
        cases_doc,
        manifest_path=manifest_path,
        system_prompt_path=system_prompt_path,
        observed_system_prompt_shas=observed_sp_shas or None,
    )
    missing_row_provenance = (missing_cases_sha_rows > 0) or (missing_sp_sha_rows > 0)
    if missing_row_provenance:
        canonical_ok = False
        canonical_issues.append(
            f"missing_row_provenance: missing_cases_sha256_rows={missing_cases_sha_rows}, "
            f"missing_system_prompt_sha256_rows={missing_sp_sha_rows}"
        )
    if observed_cases_shas:
        for r_csha in sorted(observed_cases_shas):
            if not pinned_sha or r_csha != pinned_sha:
                canonical_ok = False
                canonical_issues.append(
                    f"canonical_row_cases_sha256_mismatch: actual={r_csha[:12]} != pinned={(pinned_sha or 'none')[:12]}"
                )
    expected_contract_sha = sha256_bytes(OUTPUT_CONTRACT_V6.encode("utf-8"))
    if observed_contract_shas:
        for r_osha in sorted(observed_contract_shas):
            if r_osha != expected_contract_sha:
                canonical_ok = False
                canonical_issues.append(
                    f"canonical_row_output_contract_sha256_mismatch: actual={r_osha[:12]} != expected={expected_contract_sha[:12]}"
                )
    if prompt_sha_mismatch_ids:
        canonical_ok = False
        canonical_issues.append(f"canonical_row_prompt_sha256_mismatch: {prompt_sha_mismatch_ids}")

    all_issues = list(canonical_issues)
    if unknown_ids:
        all_issues.append(f"unknown_case_ids={unknown_ids}")

    source_rows_sha = sha256_file(rows_jsonl_path)
    out_rows_sha: str | None = None
    if out_jsonl is not None:
        jsonl_text = "".join(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n" for rec in out_records)
        _atomic_write_text(out_jsonl, jsonl_text)
        out_rows_sha = sha256_file(out_jsonl)

    median_decode_tps = (
        round(float(statistics.median(decode_tps_values)), 3) if decode_tps_values else None
    )
    sp_sha_meta: str | None = None
    if system_prompt_path is not None and system_prompt_path.exists():
        sp_sha_meta = sha256_file(system_prompt_path)
    elif len(observed_sp_shas) == 1:
        sp_sha_meta = next(iter(observed_sp_shas))

    scorecard = build_scorecard(
        cases,
        scored_rows,
        legacy_v5_compat=legacy_v5_compat,
        expected_count=CANONICAL_EXPECTED_COUNT,
        expected_cases_sha256=pinned_sha,
        actual_cases_sha256=actual_sha,
        canonical_suite_verified=canonical_ok,
        completeness_issues=all_issues,
        decode_tps=median_decode_tps,
        metadata={
            "mode": "offline_rescore",
            "decode_tps": median_decode_tps,
            "source_rows_jsonl": str(rows_jsonl_path),
            "source_rows_sha256": source_rows_sha,
            "rows_sha256": source_rows_sha,
            "out_rows_sha256": out_rows_sha,
            "cases_path": str(cases_path),
            "cases_sha256": actual_sha,
            "pinned_cases_sha256": pinned_sha,
            "system_prompt_path": str(system_prompt_path) if system_prompt_path is not None else None,
            "system_prompt_sha256": sp_sha_meta,
            "pinned_system_prompt_sha256": pinned_sp_sha,
            "canonical_suite_verified": canonical_ok,
            "missing_row_provenance": missing_row_provenance,
            "expected_model": expected_model,
            "effective_expected_model": canonical_target_model,
            "observed_expected_models": sorted(observed_expected_models),
            "observed_response_models": sorted(observed_models),
            "unknown_case_ids": unknown_ids,
            "rescored_at_utc": _utc_now(),
        },
    )
    scorecard["rows_sha256"] = source_rows_sha

    if out_summary is not None:
        _atomic_write_text(out_summary, json.dumps(scorecard, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

    return scorecard


def _eval_live_case(
    *,
    case: dict[str, Any],
    system_prompt: str,
    endpoint: str,
    model: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    api_key: str | None,
    aliases_list: list[str],
) -> tuple[dict[str, Any], dict[str, Any], float | None, float | None, str | None]:
    cid = case["id"]
    record: dict[str, Any] = {
        "case_id": cid,
        "tier": case["tier"],
        "timestamp": _utc_now(),
        "expected_model": model,
        "prompt_sha256": sha256_bytes(case["prompt"].encode("utf-8")),
    }
    latency_out: float | None = None
    tps_out: float | None = None
    observed_model_out: str | None = None
    try:
        resp, latency_s = _call_openai_chat(
            endpoint=endpoint,
            model=model,
            system_prompt=system_prompt,
            user_prompt=case["prompt"],
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            api_key=api_key,
        )
        latency_out = latency_s
        if not isinstance(resp, dict):
            raise ValueError(f"malformed_response_non_object:{type(resp).__name__}")
        response_model = resp.get("model")
        if isinstance(response_model, str) and response_model.strip():
            observed_model_out = response_model.strip()
            record["response_model"] = response_model
        choices = resp.get("choices")
        if not isinstance(choices, list) or len(choices) == 0 or not isinstance(choices[0], dict):
            raise ValueError("malformed_response_empty_or_invalid_choices")
        choice = choices[0]
        msg = choice.get("message")
        if not isinstance(msg, dict):
            raise ValueError("malformed_response_missing_message")
        raw_content_val = msg.get("content")
        if raw_content_val is None:
            raw_content = ""
        elif isinstance(raw_content_val, str):
            raw_content = raw_content_val
        else:
            raise ValueError(f"malformed_response_non_string_content:{type(raw_content_val).__name__}")
        reasoning_content = msg.get("reasoning_content")
        finish_reason = choice.get("finish_reason")
        row_tps = extract_row_decode_tps(
            {
                "decode_tps": resp.get("decode_tps"),
                "usage": resp.get("usage") if isinstance(resp.get("usage"), dict) else None,
                "timings": resp.get("timings") if isinstance(resp.get("timings"), dict) else None,
            }
        )
        if row_tps is not None:
            tps_out = row_tps
        record.update(
            {
                "response_model": response_model,
                "finish_reason": finish_reason,
                "latency_s": latency_s,
                "decode_tps": round(row_tps, 3) if row_tps is not None else None,
                "usage": resp.get("usage"),
                "timings": resp.get("timings"),
                "raw_content": raw_content,
                "reasoning_content": reasoning_content,
            }
        )

        # Effective content for parsing (with clean fallback to reasoning_content when content is empty/None)
        effective_content = raw_content
        used_reasoning_fallback = False
        if not effective_content.strip() and isinstance(reasoning_content, str) and reasoning_content.strip():
            effective_content = reasoning_content
            used_reasoning_fallback = True

        # Fail-closed enforcement: served model identity AND terminal stop finish_reason
        model_mismatch = not _model_matches(model, response_model, aliases_list)
        explicit_truncation = _is_explicit_truncation_finish_reason(finish_reason)
        invalid_finish = not _is_valid_stop_finish_reason(finish_reason)
        truncated = explicit_truncation

        if invalid_finish and not explicit_truncation:
            try:
                extract_response_object(effective_content)
                truncated = True
            except EvalV6Error as exc:
                if not model_mismatch:
                    scored = {
                        "case_id": cid,
                        "tier": case["tier"],
                        "status": "parse_error",
                        "case_passed": False,
                        "p0_passed": False,
                        "failed_checks": [f"parse_or_schema_error: {exc}"],
                    }
                    record["status"] = "parse_error"
                    record["error"] = str(exc)
                    if record.get("decode_tps") is not None:
                        scored["decode_tps"] = record["decode_tps"]
                    record["v6_score"] = scored
                    record["case_passed"] = False
                    return record, scored, latency_out, tps_out, observed_model_out

        if model_mismatch or truncated:
            fails: list[str] = []
            if model_mismatch:
                fails.append(
                    f"model_mismatch: expected {model!r} (aliases={aliases_list}), got {response_model!r}"
                )
            if truncated:
                fails.append(
                    f"truncated_response: finish_reason={finish_reason!r} (expected 'stop' or 'eos')"
                )
            status_label = "model_mismatch" if model_mismatch else "truncated_response"
            scored = {
                "case_id": cid,
                "tier": case["tier"],
                "status": status_label,
                "model_mismatch": model_mismatch,
                "truncated_response": truncated,
                "case_passed": False,
                "p0_passed": False,
                "failed_checks": fails,
            }
            record["status"] = status_label
            record["error"] = "; ".join(fails)
        else:
            try:
                parsed = extract_response_object(effective_content)
                scored = score_case_v6(case, parsed, legacy_v5_compat=False)
                scored["status"] = "ok"
                record["status"] = "ok"
                record["parsed"] = parsed
                if used_reasoning_fallback:
                    record["content_source"] = "reasoning_content_fallback"
            except EvalV6Error as exc:
                scored = {
                    "case_id": cid,
                    "tier": case["tier"],
                    "status": "parse_error",
                    "case_passed": False,
                    "p0_passed": False,
                    "failed_checks": [f"parse_or_schema_error: {exc}"],
                }
                record["status"] = "parse_error"
                record["error"] = str(exc)
    except urllib.error.HTTPError as exc:
        err_model = _extract_http_error_model(exc)
        record["response_model"] = err_model
        if err_model:
            observed_model_out = err_model
        scored = {
            "case_id": cid,
            "tier": case["tier"],
            "status": "call_error",
            "case_passed": False,
            "p0_passed": False,
            "failed_checks": [f"call_error: {exc}"],
        }
        record["status"] = "call_error"
        record["error"] = str(exc)
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
    ) as exc:
        record.setdefault("response_model", None)
        scored = {
            "case_id": cid,
            "tier": case["tier"],
            "status": "call_error",
            "case_passed": False,
            "p0_passed": False,
            "failed_checks": [f"call_error: {exc}"],
        }
        record["status"] = "call_error"
        record["error"] = str(exc)

    if record.get("decode_tps") is not None:
        scored["decode_tps"] = record["decode_tps"]
    record["v6_score"] = scored
    record["case_passed"] = scored["case_passed"]
    return record, scored, latency_out, tps_out, observed_model_out


def run_live_eval(
    *,
    cases_path: Path,
    system_prompt_path: Path | None = DEFAULT_SYSTEM_PROMPT,
    system_prompt_text: str | None = None,
    endpoint: str,
    model: str,
    tiers: list[str] | None,
    limit: int | None,
    temperature: float,
    max_tokens: int,
    timeout: float,
    api_key: str | None,
    out_jsonl: Path,
    out_summary: Path,
    allowed_model_aliases: Iterable[str] | None = None,
    manifest_path: Path = DEFAULT_SUITE_MANIFEST_PATH,
    concurrency: int = 1,
) -> dict[str, Any]:
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError(f"concurrency must be an integer >= 1, got {concurrency!r}")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise ValueError(f"limit must be an integer >= 1, got {limit!r}")

    cases_doc = load_strict_json(cases_path)
    all_cases = cases_doc.get("cases")
    if not isinstance(all_cases, list):
        raise EvalV6Error(f"cases_path {cases_path} missing 'cases' list")

    canonical_ok, canonical_issues, pinned_sha, actual_sha, pinned_sp_sha = _verify_canonical_cases_doc(
        cases_path,
        cases_doc,
        manifest_path=manifest_path,
        system_prompt_path=system_prompt_path if system_prompt_text is None else None,
        system_prompt_text=system_prompt_text,
    )

    selected = [c for c in all_cases if not tiers or c["tier"] in tiers]
    if limit is not None:
        selected = selected[:limit]

    if system_prompt_text is not None:
        system_prompt = system_prompt_text.strip()
        actual_sp_sha = sha256_bytes(system_prompt_text.encode("utf-8"))
        sp_path_meta: str | None = None
        sp_source_meta = "inline"
    else:
        resolved_sp_path = system_prompt_path or DEFAULT_SYSTEM_PROMPT
        system_prompt = resolved_sp_path.read_text(encoding="utf-8").strip()
        actual_sp_sha = sha256_file(resolved_sp_path)
        sp_path_meta = str(resolved_sp_path)
        sp_source_meta = "file"
    actual_contract_sha = sha256_bytes(OUTPUT_CONTRACT_V6.encode("utf-8"))
    started_at = _utc_now()
    scored_rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    decode_tps_values: list[float] = []
    observed_models: set[str] = set()
    aliases_list = [a.strip() for a in (allowed_model_aliases or ()) if isinstance(a, str) and a.strip()]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = out_jsonl.with_name(f".{out_jsonl.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with tmp_jsonl.open("w", encoding="utf-8") as handle:
            def _commit_result(
                record: dict[str, Any],
                scored: dict[str, Any],
                latency_out: float | None,
                tps_out: float | None,
                observed_model_out: str | None,
            ) -> None:
                if latency_out is not None:
                    latencies.append(latency_out)
                if tps_out is not None:
                    decode_tps_values.append(tps_out)
                if observed_model_out is not None:
                    observed_models.add(observed_model_out)
                record["cases_sha256"] = actual_sha
                record["output_contract_sha256"] = actual_contract_sha
                record["system_prompt_sha256"] = actual_sp_sha
                scored_rows.append(scored)
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()

            if concurrency == 1:
                for idx, case in enumerate(selected, 1):
                    record, scored, latency_out, tps_out, observed_model_out = _eval_live_case(
                        case=case,
                        system_prompt=system_prompt,
                        endpoint=endpoint,
                        model=model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout=timeout,
                        api_key=api_key,
                        aliases_list=aliases_list,
                    )
                    _commit_result(record, scored, latency_out, tps_out, observed_model_out)
                    status_str = "PASS" if scored["case_passed"] else "FAIL"
                    print(
                        f"[{idx:2d}/{len(selected)}] {case['id']:28s} ({case['tier']:15s}) -> {status_str}",
                        file=sys.stderr,
                    )
            else:
                print_lock = threading.Lock()
                completed: list[
                    tuple[dict[str, Any], dict[str, Any], float | None, float | None, str | None] | None
                ] = [None] * len(selected)
                next_to_write = 0

                def _worker(
                    idx: int,
                    case: dict[str, Any],
                ) -> tuple[dict[str, Any], dict[str, Any], float | None, float | None, str | None]:
                    res = _eval_live_case(
                        case=case,
                        system_prompt=system_prompt,
                        endpoint=endpoint,
                        model=model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout=timeout,
                        api_key=api_key,
                        aliases_list=aliases_list,
                    )
                    scored = res[1]
                    status_str = "PASS" if scored["case_passed"] else "FAIL"
                    with print_lock:
                        print(
                            f"[{idx:2d}/{len(selected)}] {case['id']:28s} ({case['tier']:15s}) -> {status_str}",
                            file=sys.stderr,
                            flush=True,
                        )
                    return res

                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
                    future_to_pos = {
                        executor.submit(_worker, pos + 1, case): pos
                        for pos, case in enumerate(selected)
                    }
                    try:
                        for fut in concurrent.futures.as_completed(future_to_pos):
                            pos = future_to_pos[fut]
                            completed[pos] = fut.result()
                            while next_to_write < len(selected) and completed[next_to_write] is not None:
                                rec, sc, lat, tps, obs = completed[next_to_write]
                                _commit_result(rec, sc, lat, tps, obs)
                                next_to_write += 1
                    except Exception:
                        for pending in future_to_pos:
                            pending.cancel()
                        raise
                if next_to_write != len(selected):
                    raise EvalV6Error(
                        f"incomplete concurrent evaluation: wrote {next_to_write} of {len(selected)} cases"
                    )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_jsonl, out_jsonl)
    except Exception:
        if tmp_jsonl.exists():
            tmp_jsonl.unlink()
        raise

    rows_sha256 = sha256_file(out_jsonl)
    median_decode_tps = (
        round(float(statistics.median(decode_tps_values)), 3) if decode_tps_values else None
    )
    scorecard = build_scorecard(
        all_cases,
        scored_rows,
        legacy_v5_compat=False,
        expected_count=CANONICAL_EXPECTED_COUNT,
        expected_cases_sha256=pinned_sha,
        actual_cases_sha256=actual_sha,
        canonical_suite_verified=canonical_ok,
        completeness_issues=canonical_issues,
        decode_tps=median_decode_tps,
        metadata={
            "mode": "live",
            "decode_tps": median_decode_tps,
            "started_at_utc": started_at,
            "finished_at_utc": _utc_now(),
            "endpoint": endpoint,
            "model": model,
            "allowed_model_aliases": aliases_list,
            "observed_response_models": sorted(observed_models),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "timeout": timeout,
            "concurrency": concurrency,
            "tiers": list(tiers) if tiers else None,
            "limit": limit,
            "cases_path": str(cases_path),
            "cases_sha256": actual_sha,
            "pinned_cases_sha256": pinned_sha,
            "canonical_suite_verified": canonical_ok,
            "system_prompt_source": sp_source_meta,
            "system_prompt_path": sp_path_meta,
            "system_prompt_sha256": actual_sp_sha,
            "pinned_system_prompt_sha256": pinned_sp_sha,
            "rows_jsonl_path": str(out_jsonl),
            "rows_sha256": rows_sha256,
            "median_latency_s": round(statistics.median(latencies), 3) if latencies else None,
        },
    )
    scorecard["rows_sha256"] = rows_sha256
    _atomic_write_text(out_summary, json.dumps(scorecard, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return scorecard


def run_offline_demo(
    *,
    cases_path: Path = DEFAULT_CASES,
    golden_answers_path: Path = DEFAULT_GOLDEN_ANSWERS,
    system_prompt_path: Path = DEFAULT_SYSTEM_PROMPT,
    manifest_path: Path = DEFAULT_SUITE_MANIFEST_PATH,
    out_summary: Path | None = None,
    out_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Run an offline end-to-end golden-answer scoring demo with zero external APIs."""
    cases_doc = load_strict_json(cases_path)
    cases = cases_doc.get("cases")
    if not isinstance(cases, list):
        raise EvalV6Error(f"cases_path {cases_path} missing 'cases' list")
    golden_answers = load_strict_json(golden_answers_path)
    if not isinstance(golden_answers, dict):
        raise EvalV6Error(f"golden_answers_path {golden_answers_path} must be a JSON object")

    cases_sha = sha256_file(cases_path)
    sp_sha = sha256_file(system_prompt_path)
    contract_sha = sha256_bytes(OUTPUT_CONTRACT_V6.encode("utf-8"))

    with tempfile.TemporaryDirectory(prefix="eval_v6_demo_") as tmp_dir:
        demo_rows_path = Path(tmp_dir) / "golden_demo_rows.jsonl"
        with demo_rows_path.open("w", encoding="utf-8") as handle:
            for case in cases:
                cid = case["id"]
                if cid not in golden_answers:
                    raise EvalV6Error(f"golden answer missing for case {cid!r}")
                row = {
                    "case_id": cid,
                    "tier": case["tier"],
                    "status": "ok",
                    "finish_reason": "stop",
                    "requested_model": "offline-golden-reference",
                    "response_model": "offline-golden-reference",
                    "raw_content": json.dumps(golden_answers[cid], ensure_ascii=False),
                    "cases_sha256": cases_sha,
                    "output_contract_sha256": contract_sha,
                    "system_prompt_sha256": sp_sha,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        scorecard = run_offline_rescore(
            cases_path=cases_path,
            rows_jsonl_path=demo_rows_path,
            legacy_v5_compat=False,
            out_summary=out_summary,
            out_jsonl=out_jsonl,
            expected_model="offline-golden-reference",
            system_prompt_path=system_prompt_path,
            manifest_path=manifest_path,
        )
    return scorecard


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "trading-eval-harness v6 runner, offline golden demo, contamination auditor, and offline rescorer."
        ),
        epilog=(
            "System prompt customization: Default system prompt is intentionally vanilla. "
            "Pass --system-prompt-file <path> (or --system-prompt) to evaluate your own "
            "trading rules, risk constraints, or persona."
        ),
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="Path to cases_v6.json")
    parser.add_argument(
        "--system-prompt-file",
        type=Path,
        default=None,
        help="Path to a custom system prompt file (defaults to the vanilla v6/system_prompt_v6.txt)",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="Inline system prompt string (overrides default vanilla prompt; mutually exclusive with --system-prompt-file)",
    )
    parser.add_argument(
        "--offline-demo",
        action="store_true",
        help="Run zero-API offline golden-answer scoring demo across all 250 cases",
    )
    parser.add_argument(
        "--golden-answers",
        type=Path,
        default=DEFAULT_GOLDEN_ANSWERS,
        help="Path to golden_answers_v6.json for --offline-demo",
    )
    parser.add_argument("--offline-rescore", type=Path, default=None, help="Re-score saved JSONL with zero API calls")
    parser.add_argument(
        "--legacy-v5-compat",
        action="store_true",
        help="Enable legacy v5 contract compatibility when offline-rescoring older JSONL runs",
    )
    parser.add_argument("--check-contamination", type=Path, nargs="+", default=None, help="Audit cases vs training JSONLs")
    parser.add_argument("--endpoint", type=str, default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument(
        "--expected-model",
        type=str,
        default="",
        help="Explicit expected model identity for --offline-rescore (overrides --model)",
    )
    parser.add_argument(
        "--allowed-model-aliases",
        type=str,
        nargs="*",
        default=None,
        help="Optional explicit list of response model aliases accepted as matching --model",
    )
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--tiers", type=str, nargs="*", choices=list(TIERS), default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--out-jsonl", type=Path, default=None)
    parser.add_argument("--out-summary", type=Path, default=None)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of concurrent live requests (default: 1)",
    )
    args = parser.parse_args(argv)
    if args.system_prompt is not None and args.system_prompt_file is not None:
        parser.error("pass at most one of --system-prompt or --system-prompt-file")
    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    resolved_sp_file = args.system_prompt_file or DEFAULT_SYSTEM_PROMPT

    if args.offline_demo:
        scorecard = run_offline_demo(
            cases_path=args.cases,
            golden_answers_path=args.golden_answers,
            system_prompt_path=resolved_sp_file,
            out_summary=args.out_summary,
            out_jsonl=args.out_jsonl,
        )
        print(json.dumps(scorecard, indent=2))
        return 0 if scorecard.get("pass_gate") else 1

    if args.check_contamination:
        cases = load_strict_json(args.cases)["cases"]
        report = check_contamination(cases, args.check_contamination)
        print(json.dumps(report, indent=2))
        return 0 if report["clean"] else 2

    if args.offline_rescore is not None:
        scorecard = run_offline_rescore(
            cases_path=args.cases,
            rows_jsonl_path=args.offline_rescore,
            legacy_v5_compat=args.legacy_v5_compat,
            out_summary=args.out_summary,
            out_jsonl=args.out_jsonl,
            expected_model=(args.expected_model or args.model) or None,
            allowed_model_aliases=args.allowed_model_aliases,
            system_prompt_path=resolved_sp_file,
        )
        print(json.dumps(scorecard, indent=2))
        return 0

    if not args.model:
        raise SystemExit(
            "--model is required for live runs (or pass --offline-demo / --offline-rescore / --check-contamination)"
        )
    out_jsonl = args.out_jsonl or Path("eval_v6_rows.jsonl")
    out_summary = args.out_summary or Path("eval_v6_summary.json")
    scorecard = run_live_eval(
        cases_path=args.cases,
        system_prompt_path=resolved_sp_file if args.system_prompt is None else None,
        system_prompt_text=args.system_prompt,
        endpoint=args.endpoint,
        model=args.model,
        tiers=args.tiers,
        limit=args.limit,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        api_key=args.api_key,
        out_jsonl=out_jsonl,
        out_summary=out_summary,
        allowed_model_aliases=args.allowed_model_aliases,
        concurrency=args.concurrency,
    )
    print(json.dumps(scorecard, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
