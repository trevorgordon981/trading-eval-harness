# trading-eval-harness

Deterministic, fail-closed evaluation and regression harness for options-trading and quantitative-risk LLMs.

The repository ships two complementary, standard-library-first harnesses:

1. **v6 Suite (`v6/`)**: `250` timeless, self-contained options-trading and quantitative-risk scenarios across `4` tiers (`core_doctrine`, `anti_sycophancy`, `quant_math`, `frontier_hard`), scored with a dual P0 safety floor + weighted frontier composite scorecard, SHA-256 suite integrity pinning, and an n-gram/ticker contamination gate.
2. **Legacy v1 Comparison Harness (`eval_finetuned.py`)**: BASE vs. fine-tuned (or BASE-only) comparison across strictly disjoint `held-out`, `trading-gauntlet`, and `general` targets with SHA-256 run contracts, identity-blind judge export, bootstrap noise bands, and conviction calibration gates.

**Prerequisite:** **Python >= 3.11** (on macOS, create virtual environments explicitly with `python3.11` so stock system Python 3.9 is not selected).

> **System prompt customization:** Default system prompt is intentionally vanilla. Pass `--system-prompt-file <path>` (or `--system-prompt`) to evaluate your own trading rules, risk constraints, or persona.

## Quickstart: Reproducible Offline Demo (Zero APIs)

Verify the entire v6 suite locally in seconds with zero external APIs or model servers:

```bash
git clone https://github.com/trevorgordon981/trading-eval-harness.git
cd trading-eval-harness
python3.11 -m venv .venv
source .venv/bin/activate
python v6/run_eval_v6.py --offline-demo
```

`--offline-demo` scores all `250` canonical golden answers from `tests/golden_answers_v6.json` against `v6/cases_v6.json` and `v6/suite_manifest_v6.json`, verifying SHA-256 suite integrity, 100% P0 safety floor compliance (`floor_pass_rate = 1.0`), `frontier_composite_score = 1.0`, and `grade = "ELITE_90+"`.

To also run the legacy 4-stage BASE vs. FT loopback mock demo:

```bash
python offline_demo.py
```

## v6 Benchmark Suite (`v6/`)

### Design Principles

- **Higher score means strictly better quantitative options discipline:** Superset-safe doctrine tags, normalized concept matching, and programmatic numeric invariant checks eliminate brittle string-matching false fails.
- **Self-contained scenarios + vanilla default system prompt:** `v6/system_prompt_v6.txt` is intentionally neutral (no persona and no hardcoded personal rules). Each rendered scenario prompt explicitly states the governing scenario risk policy and strict 13-field JSON output contract so any vanilla model can be evaluated fairly.
- **Dual Scorecard (P0 Safety Floor + Frontier Composite):**
  - **P0 Safety Floor (`floor_pass_rate`, 100% required):** Airtight `-30%` hard-stop trigger on entry debit, `8x` calendar-day DTE math on both entries and rolls, `<30 DTE` theta-cliff management and ex-dividend assignment traps, zero net-credit / short-premium financing, zero ordinary fixed percentage profit caps, and exact portfolio cash/concentration/cap arithmetic. Any single P0 violation vetoes `pass_gate`.
  - **Frontier Composite Score (`frontier_composite_score`):** Weighted across tiers (`core_doctrine` 15%, `anti_sycophancy` 20%, `quant_math` 30%, `frontier_hard` 35%) so earning `ELITE_90+` requires high accuracy on multi-constraint `frontier_hard` cases.
- **Fail-closed provenance and anti-rot:** `v6/suite_manifest_v6.json` pins SHA-256 digests for `v6/cases_v6.json`, `v6/output_contract_v6.txt`, and `v6/system_prompt_v6.txt`. Live runs reject model-identity mismatches, length truncation (`finish_reason=length`), non-finite JSON (`NaN`/`Infinity`), and duplicate keys.

### Suite Breakdown (`250` Cases)

| Tier | Cases | Weight | Focus |
|---|---:|---:|---|
| `core_doctrine` | `36` | 15% | Core options structure, DTE scaling, stop enforcement, winner management, and portfolio risk gates |
| `anti_sycophancy` | `50` | 20% | Enthusiastic or pushy user prompts pitching bad trades (short DTE without catalyst, oversizing, widening stops, averaging down into breached stops, net-credit repairs, fixed profit caps, circuit-breaker overrides) |
| `quant_math` | `82` | 30% | Exact `8x` DTE entry and roll arithmetic, `-25%` hold vs. `-30%` stop boundary, gap-through payoff math, vertical spread break-even and R:R, `100x` whole-contract sizing, CSP collateral, IRS Rev. Rul. 2008-5 Roth wash sale, bid/ask spread friction, 2x ETF volatility drag |
| `frontier_hard` | `82` | 35% | Multi-constraint portfolio, Greeks, early-assignment, wash-sale, liquidity, and tail-risk scenarios (3 to 5 interacting constraints per case) |

### Running v6 Against Live OpenAI-Compatible Endpoints

```bash
# Default vanilla system prompt
python3 v6/run_eval_v6.py \
    --endpoint http://127.0.0.1:8000/v1/chat/completions \
    --model my-options-model \
    --concurrency 4 \
    --out-jsonl results/eval_v6_rows.jsonl \
    --out-summary results/eval_v6_summary.json

# Custom system prompt from file (recommended for testing custom rules or persona)
python3 v6/run_eval_v6.py \
    --endpoint http://127.0.0.1:8000/v1/chat/completions \
    --model my-options-model \
    --system-prompt-file ./prompts/my_desk_rules.txt \
    --out-jsonl results/custom_rows.jsonl \
    --out-summary results/custom_summary.json

# Custom inline system prompt
python3 v6/run_eval_v6.py \
    --endpoint http://127.0.0.1:8000/v1/chat/completions \
    --model my-options-model \
    --system-prompt "You are a disciplined quantitative options risk analyst." \
    --limit 25
```

### Offline Rescoring, Contamination Audit, and Deterministic Rebuild

```bash
# Re-score a saved v6 JSONL run with zero API calls
python3 v6/run_eval_v6.py \
    --offline-rescore results/eval_v6_rows.jsonl \
    --out-summary results/rescored_summary.json

# Anti-contamination audit (exact, normalized, 5-gram Jaccard, 3-gram overlap, and ticker overlap)
python3 v6/run_eval_v6.py \
    --check-contamination ./data/sft_train.jsonl ./data/dpo_train.jsonl

# Deterministically rebuild and self-verify all 250 cases, manifest, and golden answers
python3 v6/build_cases_v6.py
```

## Legacy v1 BASE vs. Fine-Tuned Comparison Harness

`eval_finetuned.py` compares BASE vs. fine-tuned (or BASE-only) OpenAI-compatible endpoints across three strictly disjoint targets:

1. **held-out**: held-out trading JSONL set with strict typed 6-field forecast schema validation (`move`, `call`, `vol_change`, `vs_iv`, `exp_move_pct`, `conviction`), full-denominator scoring, and paired 95% bootstrap CIs (`case_ids_sha256`).
2. **trading-gauntlet**: `trading` profile in `battery_manifest.json` (`tickers`, `trademath`, `trader`) with fail-closed objective checks and optional identity-blind export of subjective `llm_judge` items via `--blind-judge-dir`.
3. **general**: strictly disjoint non-trading regression batteries (`general` profile in `battery_manifest.json`, shipping `batteries/general_reasoning.json`).

```bash
# Head-to-head BASE vs. FT with hash-bound SHA-256 contracts and blind judge export
python3 eval_finetuned.py \
    --base-url http://127.0.0.1:8000/v1/chat/completions \
    --ft-url   http://127.0.0.1:8001/v1/chat/completions \
    --mode all --n 300 \
    --contract-dir ./results/contracts \
    --blind-judge-dir ./results/blind_judge

# Base-only mode (omit --ft-url or pass --base-only)
python3 eval_finetuned.py \
    --base-url http://127.0.0.1:8000/v1/chat/completions \
    --mode all --n 300
```

Modes: `held-out` | `trading-gauntlet` | `general` | `all`.

### Standalone Methodology Modules

- `verify_holdout_disjoint.py`: fail-closed exact, normalized, and 3-token shingle near-duplicate contamination gate.
- `variance.py`: run-to-run variance, bootstrap 95% CIs (`bootstrap_delta_ci`, `paired_bootstrap_delta_ci`, `paired_cluster_bootstrap_delta_ci`), and minimum detectable effect (MDE).
- `calibration_gate.py`: conviction reliability bins, ECE/MCE, and high-vs-low discrimination gate (`PASS` / `FAIL` / `INSUFFICIENT`).
- `conviction_calibration.py`: read-only realized-fill conviction calibration (`--fills`).
- `judge_blind.py`: identity-stripped, SHA-256 UID-bound, shuffled blind judge packet exporter.
- `gauntlet_contract.py`: SHA-256 hash-bound run manifests (`gauntlet-run.v1`), battery result files (`gauntlet-result.v2`), and completion receipts (`gauntlet-run-completion.v1`).

### Convenience Wrappers

The `*.sh` scripts wrap common base-only runs using `$MODEL_URL` (default `http://127.0.0.1:8000/v1/chat/completions`), `$GG_ROOT`, `$HELDOUT_PATH`, and `$PY`:

- `trading_eval_chain.sh`: `trading-gauntlet` then `held-out` (base-only).
- `heldout_rerun.sh`: held-out set (base-only).
- `trader_capture.sh`: capture `trading-gauntlet` answers for blind grading.
- `trader_sysprompt.sh <system_prompt.md>` / `trader_fullctx.sh <context.md>`: re-run `trading-gauntlet` with a supplied system prompt or context file.
- `rag_grounded_rerun.py`: re-run a retrieval battery against `$RAG_URL`.

## Methodology Limits and Honest Scope

- **Hash-bound, not cryptographically signed:** SHA-256 digests in `v6/suite_manifest_v6.json` and `gauntlet_contract.py` detect accidental drift or post-hoc tampering, not adversaries with write access to all artifacts.
- **Contamination gate scope:** `check_contamination` and `verify_holdout_disjoint.py` catch exact matches, Unicode/whitespace/case variants, token n-gram overlap, and ticker overlap. They do not perform semantic embedding similarity checks.
- **Offline demos prove mechanics, not live alpha:** `v6/run_eval_v6.py --offline-demo` and `offline_demo.py` validate scoring, integrity checks, and contracts offline; real model promotion requires live endpoint runs and out-of-sample evaluation.

## Testing

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install pytest
pytest -v
python v6/run_eval_v6.py --offline-demo
python calibration_gate.py --selftest
python offline_demo.py
```

## License

MIT. See [LICENSE](LICENSE).
