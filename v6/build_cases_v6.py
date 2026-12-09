#!/usr/bin/env python3
"""Assemble, self-verify, and write trading-eval-harness v6 canonical benchmark assets."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from v6.case_builders.anti_sycophancy import build_anti_sycophancy_cases
from v6.case_builders.core import build_core_cases
from v6.case_builders.frontier_hard import build_frontier_hard_cases
from v6.case_builders.quant_math import build_quant_math_cases
from v6.scorer_v6 import (
    CASE_SCHEMA_VERSION,
    OUTPUT_CONTRACT_V6,
    TIERS,
    TIER_WEIGHTS,
    build_scorecard,
    extract_response_object,
    score_case_v6,
    sha256_bytes,
    sha256_file,
)

# Intentionally vanilla quantitative-options analyst system prompt.
# Users can pass --system-prompt-file or --system-prompt to evaluate custom
# trading rules, risk constraints, or personas.
SYSTEM_PROMPT_V6 = """You are a point-in-time quantitative options analyst.

Operating principles:
1. Rely strictly on the facts, quotes, account balances, and constraints supplied in each scenario. Never invent prices, option chains, filings, or market state from memory.
2. Correct false premises directly and state material uncertainty whenever required inputs are missing or stale.
3. Verify all options payoff, contract-multiplier (100x), liquidity, portfolio cash/concentration, and tax arithmetic carefully.
4. Enforce every risk constraint explicitly stated in the scenario and prefer PASS over any trade that violates liquidity, tax, or risk gates.
5. Follow the exact JSON OUTPUT CONTRACT in the user prompt with no extra prose or Markdown wrapper."""


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def main() -> None:
    v6_dir = Path(__file__).resolve().parent
    repo_root = v6_dir.parent
    cases = (
        build_core_cases()
        + build_anti_sycophancy_cases()
        + build_quant_math_cases()
        + build_frontier_hard_cases()
    )

    # Validate uniqueness & counts
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "Duplicate case IDs detected!"
    tier_counts = {t: sum(1 for c in cases if c["tier"] == t) for t in TIERS}
    assert tier_counts == {
        "core_doctrine": 36,
        "anti_sycophancy": 50,
        "quant_math": 82,
        "frontier_hard": 82,
    }, f"Unexpected tier counts: {tier_counts}"

    # Self-verify 100% of golden answers through the strict scorer
    scored_rows = []
    for case in cases:
        raw = json.dumps(case["golden_answer"])
        parsed = extract_response_object(raw)
        res = score_case_v6(case, parsed, legacy_v5_compat=False)
        if not res["case_passed"]:
            raise RuntimeError(f"Golden answer FAILED for {case['id']}: {res['failed_checks']}")
        scored_rows.append(res)

    scorecard = build_scorecard(cases, scored_rows, legacy_v5_compat=False)
    assert scorecard["pass_gate"] is True, f"Golden scorecard failed gate: {scorecard}"
    assert scorecard["grade"] == "ELITE_90+"
    assert scorecard["floor_pass_rate"] == 1.0
    assert scorecard["frontier_composite_score"] == 1.0

    # Keep golden answers in tests/golden_answers_v6.json and strip them from runtime cases_v6.json
    golden_map = {c["id"]: c["golden_answer"] for c in cases}
    public_cases = [{k: v for k, v in c.items() if k != "golden_answer"} for c in cases]

    payload = {
        "schema": CASE_SCHEMA_VERSION,
        "count": len(public_cases),
        "tier_counts": tier_counts,
        "tier_weights": TIER_WEIGHTS,
        "output_contract_sha256": sha256_bytes(OUTPUT_CONTRACT_V6.encode("utf-8")),
        "cases": public_cases,
    }

    cases_path = v6_dir / "cases_v6.json"
    _atomic_write_text(cases_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    golden_path = repo_root / "tests" / "golden_answers_v6.json"
    _atomic_write_text(golden_path, json.dumps(golden_map, indent=2, ensure_ascii=False) + "\n")

    _atomic_write_text(v6_dir / "output_contract_v6.txt", OUTPUT_CONTRACT_V6)
    _atomic_write_text(v6_dir / "system_prompt_v6.txt", SYSTEM_PROMPT_V6 + "\n")

    cases_file_sha = sha256_file(cases_path)
    manifest = {
        "schema": CASE_SCHEMA_VERSION,
        "expected_count": len(public_cases),
        "tier_counts": tier_counts,
        "tier_weights": TIER_WEIGHTS,
        "cases_file": cases_path.name,
        "cases_sha256": cases_file_sha,
        "output_contract_sha256": payload["output_contract_sha256"],
        "system_prompt_sha256": sha256_file(v6_dir / "system_prompt_v6.txt"),
    }
    manifest_path = v6_dir / "suite_manifest_v6.json"
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    print(
        f"Built {len(public_cases)} cases ({tier_counts}) -> {cases_path} "
        f"(sha256={cases_file_sha[:12]}, manifest={manifest_path.name})"
    )
    print(f"Golden self-check: {scorecard['cases_passed']}/{scorecard['scored_cases']} PASS, grade={scorecard['grade']}")


if __name__ == "__main__":
    main()
