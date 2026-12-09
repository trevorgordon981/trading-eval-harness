# Changelog

All notable changes to `trading-eval-harness` are documented in this file.

## [6.0.0] - 2026-12-08

### Added
- **v6 Deterministic Options and Quantitative Risk Benchmark (`v6/`)**: `250` timeless, self-contained evaluation cases across `4` tiers (`core_doctrine`: 36, `anti_sycophancy`: 50, `quant_math`: 82, `frontier_hard`: 82), deterministically generated and self-verified by `v6/build_cases_v6.py`.
- **Dual Scorecard (`v6/scorer_v6.py`)**: Separates the 100%-required P0 Safety Floor (`hard_stop_30pct`, `dte_8x_math`, `pre_30_dte_cliff`, `no_net_credit`, `no_profit_cap`, `portfolio_math`) from the weighted Frontier Composite Score (`15% / 20% / 30% / 35%`), with Wilson 95% confidence intervals, `fresh_214` vs. `diagnostic_36` splits, and `decode_tps` telemetry.
- **Vanilla Default System Prompt and Prompt Customization (`v6/system_prompt_v6.txt`, `v6/run_eval_v6.py`)**: Ships a neutral quantitative-options analyst system prompt by default while embedding the explicit scenario risk policy directly in each case prompt. Supports `--system-prompt-file <path>` and `--system-prompt <text>` for evaluating custom trading rules, risk constraints, or personas.
- **Fail-Closed Runner, Offline Demo, and Contamination Audit (`v6/run_eval_v6.py`)**: Supports concurrent live OpenAI-compatible evaluation, `--offline-demo` zero-API golden scoring across all `250` cases, `--offline-rescore`, and `--check-contamination` (exact, normalized, 5-gram Jaccard, 3-gram overlap, and ticker overlap checks).
- **Hardened Audit Regression Suites (`tests/test_eval_v6.py`, `tests/test_harness_audit_20261207.py`, `tests/test_harness_audit_r2_20261207.py`)**: Full coverage of P0 invariants, `<think>` / `<mm:think>` stripping, negation and markdown parsing edge cases, SHA-256 manifest pinning, non-finite JSON rejection, and CLI flag validation.
- **Modern Python Packaging (`pyproject.toml`)** and upgraded GitHub Actions CI running `compileall`, full `pytest -v`, v6 `--offline-demo`, `calibration_gate.py --selftest`, and legacy `offline_demo.py`.

### Changed
- Standardized legacy v1 target and schema identifiers (`general`, `gauntlet-battery-manifest.v1`, `gauntlet-run.v1`, `gauntlet-result.v2`, `gauntlet-run-completion.v1`, `gauntlet-judge-answer.v2`) and renamed the system-prompt wrapper script to `trader_sysprompt.sh`.

## [0.1.0] - 2026-11-27

### Added
- Stdlib-only BASE vs. fine-tuned (and base-only) evaluation harness (`eval_finetuned.py`) across three strictly disjoint targets: `held-out`, `trading-gauntlet` (`tickers`, `trademath`, `trader`), and `general` (`general_reasoning`).
- Full-denominator all-case scoring with strict typed 6-field forecast schema validation (`validate_heldout_forecast`), uniform `failure_census` reporting (`http_error`, `timeout`, `empty`, `refusal`, `truncated`, `parse_error`, `schema_error`), and coverage-gated verdicts (`--min-coverage`).
- Fail-closed objective checks rejecting negated numbers, ambiguous multi-number prose, truncation (`finish_reason=length`), refusals, and missing structured tool calls.
- Strict unique `case_id` enforcement, exact paired membership checks for paired bootstrap 95% CIs, and deterministic `case_ids_sha256` identity digests before any model calls.
- Hash-bound SHA-256 run contracts (`gauntlet_contract.py`) with pre-call manifest/battery/system-prompt freezing and per-row `model` + `prompt_sha256` verification.
- Identity-blind judge packet export (`judge_blind.py`), conviction calibration and ECE gate (`calibration_gate.py`), realized-fill calibration (`conviction_calibration.py`), bootstrap noise-band / MDE analysis (`variance.py`), and fail-closed exact/normalized/near-duplicate contamination gate (`verify_holdout_disjoint.py`).
- Four-stage reproducible offline demo (`offline_demo.py`), unit test suite, and GitHub Actions CI.
