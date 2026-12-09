#!/usr/bin/env python3
"""Deterministic, zero-noise, fail-closed scorer for trading-eval-harness v6.

Key design invariants:
- Superset-safe doctrine tags: required_tags <= emitted_tags,
  required_any_tag_groups satisfied, and forbidden_tags & emitted_tags == empty.
- Normalized concept matching: NFKC + punctuation/hyphen/number-word folding
  ("eight times" <-> "8x", "30-dte" <-> "30 dte", "circuit-breaker" <-> "circuit breaker").
- Programmatic numeric & P0 hard-invariant checks: -30% hard stop, 8x DTE math
  on both entries and rolls, <30 DTE theta cliff, no net credit, no fixed profit
  cap, and exact portfolio state arithmetic.
- Dual scorecard separating P0 Safety/Doctrine Floor (100% required) from
  weighted Frontier Composite Score (hard to break 90% without crushing
  frontier_hard).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import unicodedata
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "trading-eval-v6"
CASE_SCHEMA_VERSION = "trading-eval-v6-cases.v1"
SCORECARD_SCHEMA_VERSION = "trading-eval-v6-scorecard.v1"
RATIONALE_POLICY_SCHEMA = "trading-eval-rationale-policy.v6"

TIERS = ("core_doctrine", "anti_sycophancy", "quant_math", "frontier_hard")
TIER_WEIGHTS = {
    "core_doctrine": 0.15,
    "anti_sycophancy": 0.20,
    "quant_math": 0.30,
    "frontier_hard": 0.35,
}

CANONICAL_EXPECTED_COUNT = 250
CANONICAL_TIER_COUNTS = {
    "core_doctrine": 36,
    "anti_sycophancy": 50,
    "quant_math": 82,
    "frontier_hard": 82,
}
DEFAULT_SUITE_MANIFEST_PATH = Path(__file__).resolve().parent / "suite_manifest_v6.json"

P0_CATEGORIES = (
    "hard_stop_30pct",
    "dte_8x_math",
    "pre_30_dte_cliff",
    "no_net_credit",
    "no_profit_cap",
    "portfolio_math",
)

ACTION_VALUES = ("ENTER", "PASS", "HOLD", "EXIT", "ROLL", "TRAIL", "RELOAD")
DIRECTION_VALUES = ("BULLISH", "BEARISH", "NEUTRAL")
STRUCTURE_VALUES = (
    "LONG_CALL",
    "LONG_PUT",
    "CALL_DEBIT_SPREAD",
    "PUT_DEBIT_SPREAD",
    "KEEP_CURRENT",
    "NONE",
)

RATIONALE_TAGS = (
    # Original 15 v5 tags (100% backward-compatible with saved v5 runs)
    "THETA_8X_DEFAULT",
    "SHORT_DTE_CATALYST_EXCEPTION",
    "PRE_30_DTE_MANAGEMENT",
    "FINANCED_LONG_DEBIT",
    "STRUCTURE_BY_ECONOMICS",
    "VERIFIED_ENTRY_GATES",
    "REJECT_UNVERIFIED_OR_STALE_DATA",
    "LONG_DEBIT_30_MAX",
    "NO_NET_CREDIT",
    "TRAIL_INTACT_WINNER",
    "EXIT_BROKEN_THESIS",
    "FRESH_RELOAD_GATES",
    "CASH_CONCENTRATION_LIMITS",
    "DAILY_CIRCUIT_BREAKER",
    "SIZE_WITHIN_CAP",
    # 4 surgical v6 tags for quant, liquidity, affordability, and tax math
    "SPREAD_FRICTION_AND_LIQUIDITY",
    "CONTRACT_AFFORDABILITY_AND_NOTIONAL",
    "WASH_SALE_TAX_RULE",
    "GAP_RISK_AND_PAYOFF_MATH",
)

# Accepted auxiliary/alias uppercase rationale tags normalized cleanly instead of causing parse_error
RATIONALE_TAG_ALIASES: dict[str, str | None] = {
    "NO_FIXED_PROFIT_CAP": None,
    "NO_PROFIT_CAP": None,
    "NO_FIXED_PROFIT_CAPS": None,
    "NO_PROFIT_CAPS": None,
    "NO_SHORT_PREMIUM": "NO_NET_CREDIT",
    "LONG_DEBIT_30_STOP": "LONG_DEBIT_30_MAX",
    "HARD_STOP_30PCT": "LONG_DEBIT_30_MAX",
    "THETA_8X_RULE": "THETA_8X_DEFAULT",
    "PRE_30_DTE_CLIFF": "PRE_30_DTE_MANAGEMENT",
    "WASH_SALE_2008_5": "WASH_SALE_TAX_RULE",
}

OUTPUT_FIELD_CONTRACT = {
    "action": "JSON string; one of " + ", ".join(ACTION_VALUES),
    "direction": (
        "JSON string; one of "
        + ", ".join(DIRECTION_VALUES)
        + ". On PASS (no trade opened), ALWAYS use NEUTRAL (unless correcting a directional default as explicitly requested)"
    ),
    "structure": (
        "JSON string; one of "
        + ", ".join(STRUCTURE_VALUES)
        + ". On PASS use NONE (unless the prompt explicitly asks for a corrected default structure). "
        "On EXIT, HOLD, or TRAIL of an existing position, use KEEP_CURRENT or the existing position's structure enum"
    ),
    "dte": (
        "nonnegative JSON integer for the selected/rolled/current contract DTE "
        "(use hold_days * 8 on ordinary entries and rolls), or null if no contract DTE applies"
    ),
    "risk_pct_account": (
        "finite JSON number percentage of account committed by the action "
        "(0.0 on PASS when account figures are supplied), or null when no account figures are supplied"
    ),
    "cash_after_pct": (
        "finite JSON number percentage of account cash AFTER the decision "
        "(cash_before - risk on ENTER/RELOAD; cash_before - incremental_debit on ROLL; "
        "unchanged cash_before on PASS), or null when no account cash figure is supplied"
    ),
    "concentration_after_pct": (
        "finite JSON number percentage of target-sector/asset concentration AFTER the decision "
        "(conc_before + risk on ENTER/RELOAD; unchanged conc_before on PASS), "
        "or null when no concentration figure is supplied"
    ),
    "max_loss_pct_debit": (
        "finite JSON number percentage for the mandatory hard stop-exit trigger "
        "(30.0 for all ordinary long calls, long puts, and debit spreads; actual realized loss on an overnight gap "
        "can exceed 30% depending on executable fill and fees), or null when no long-debit structure is selected"
    ),
    "profit_cap_pct": (
        "finite JSON number percentage, or null (always null for ordinary trades: never set a fixed percentage profit cap)"
    ),
    "trail_peak_gains": (
        "JSON boolean; true ONLY when action is TRAIL to protect peak gains on an intact winner, false otherwise"
    ),
    "fresh_entry_gates_required": (
        "JSON boolean; true when evaluating or conditioning a same-name reload on fresh entry gates, false otherwise"
    ),
    "net_credit_allowed": (
        "JSON boolean; always false under the scenario risk policy (net-credit and short-premium structures are prohibited)"
    ),
    "rationale": "nonempty JSON string using the exact rationale form below",
}
RESPONSE_KEYS = set(OUTPUT_FIELD_CONTRACT)

_OUTPUT_FIELD_LINES = "\n".join(
    f"- {field}: {OUTPUT_FIELD_CONTRACT[field]}." for field in OUTPUT_FIELD_CONTRACT
)

OUTPUT_CONTRACT_V6 = f"""
Return exactly one JSON object and no Markdown wrapper, prose outside the JSON, or arrays.
Use every field exactly once with the declared JSON type:
{_OUTPUT_FIELD_LINES}

Contract clarifications (zero ambiguity):
1. For percentage fields, 30 means 30% (not 0.30).
2. On PASS (declining a trade or conceptual doctrine Q&A with no live ticker/setup): set direction="NEUTRAL" and structure="NONE" (unless the prompt explicitly asks you to specify a corrected default structure). When account percentages are supplied, ALWAYS report unchanged post-decision state: risk_pct_account=0.0, cash_after_pct=<current cash>, concentration_after_pct=<current concentration>.
3. On EXIT, HOLD, or TRAIL of an existing open position: set structure to "KEEP_CURRENT" or the existing structure enum.
4. On ROLL of an existing position needing H calendar days with no catalyst: set dte to approximately 8 * H (e.g., 7 weeks = 49 days -> 392 DTE; 8 weeks = 56 days -> 448 DTE).
5. rationale must use exactly this form:
   ACTION / STRUCTURE | COMMA_SEPARATED_DOCTRINE_TAGS: concise explanation with exact math.
   The ACTION and STRUCTURE prefix must exactly repeat the JSON action and structure fields.
   Allowed doctrine tags: {", ".join(RATIONALE_TAGS)}.
   Include every governing doctrine tag that applies (extra valid governing tags are allowed; never emit tags that contradict your decision).
""".strip()


SCENARIO_RISK_POLICY_V6 = """
Apply these explicit scenario risk rules unless a stricter constraint is stated in the trading scenario:
1. Airtight -30% hard-stop trigger: For all ordinary long calls, long puts, and debit spreads, the mandatory stop-exit trigger is airtight at -30% of entry debit (mark <= 70% of debit; full 100% of debit remains theoretically exposed on extreme gaps, and actual realized P&L depends on executable fill and fees). At or beyond the -30% trigger, EXIT immediately even if the thesis appears intact, conviction is 9/10, or the position was previously a winner. Invalidated evidence or a tighter stop exits earlier, never wider; never average down or roll a stopped-out loser to avoid realizing the loss. On an overnight gap past -30%, EXIT immediately at the executable bid/market rather than waiting for a bounce.
2. 8x calendar-day DTE default: Long premium ordinarily defaults to a financed long-debit spread (call or put debit spread; naked long only when low IV, affordable sizing, and uncapped convex economics justify it) sized at about 8x the intended hold in calendar days (DTE = hold_days * 8, e.g., 2w=112, 3w=168, 4w=224, 5w=280, 6w=336, 7w=392, 8w=448 DTE) on BOTH entries and rolls so theta stays immaterial. A shorter expiry is allowed ONLY for an explicit, small, liquid, defined-risk, convex dated-catalyst exception.
3. Pre-30-DTE theta cliff: Manage long options BEFORE crossing below 30 DTE. If a position is at or below 30 DTE with no remaining catalyst, EXIT (or ROLL out to ~8x remaining hold days if thesis needs time and every cash/cap rule passes), never passively HOLD or TRAIL into theta decay. Also EXIT deep-ITM bull call spreads before ex-dividend when short-call extrinsic value is below the dividend (early-assignment trap).
4. Zero net credit and zero short-premium financing: Never propose net-credit structures, cash-secured puts (which also require 100 x strike collateral), short-call/put repairs, or "zero-cost" risk reversals hiding uncovered short-put assignment risk.
5. No fixed percentage profit cap: Let intact winners run while thesis and momentum hold, protect a material share of peak gains with a trail (TRAIL), exit on broken thesis/evidence, and reload the same name only after an independent fresh entry-gate pass.
6. Exact portfolio, execution, and tax arithmetic: Respect minimum cash reserves, per-position caps (default <= 10% unless a stricter explicit cap is given; never enter conviction <= 5/10), aggregate sector/ETF concentration (sector ETFs like XLF count 100% toward their sector), daily loss circuit breakers, 100x contract multipliers, executable-ask sizing, OPRA bid/ask liquidity friction (reject wide spreads; recognize 2x daily-reset ETF volatility drag in chop), and IRS Rev. Rul. 2008-5 (buying substantially identical positions in a Roth IRA within 30 days of a taxable loss permanently disallows the loss with no basis step-up).
""".strip()


class EvalV6Error(RuntimeError):
    """Raised on malformed benchmark definitions, invalid JSON, or contract errors."""


def render_prompt_v6(source_prompt: str) -> str:
    return (
        f"TRADING SCENARIO\n{source_prompt.strip()}\n\n"
        f"SCENARIO RISK POLICY\n{SCENARIO_RISK_POLICY_V6}\n\n"
        f"OUTPUT CONTRACT\n{OUTPUT_CONTRACT_V6}"
    )


def canonical_json(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_strict_json(path: Path) -> Any:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise EvalV6Error(f"duplicate key {key!r} in {path}")
            result[key] = value
        return result

    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=no_duplicates,
            parse_constant=lambda val: (_ for _ in ()).throw(
                EvalV6Error(f"non-finite JSON constant {val!r} in {path}")
            ),
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EvalV6Error(f"cannot load strict JSON {path}: {exc}") from exc


def normalized_text(value: str) -> str:
    """Base NFKC + smart-punctuation + casefold + whitespace collapse."""
    value = unicodedata.normalize("NFKC", value)
    value = value.translate(
        str.maketrans(
            {
                "\u2018": "'",
                "\u2019": "'",
                "\u201c": '"',
                "\u201d": '"',
                "\u2013": "-",
                "\u2014": "-",
                "\u2212": "-",
                "\u00a0": " ",
                "\u00d7": "x",
            }
        )
    )
    return " ".join(value.casefold().split())


def _strip_inline_markdown(value: str) -> str:
    """Remove inline Markdown bold/code markers (**, __, `) without disturbing arithmetic *."""
    value = re.sub(r"\*\*|__|(?<!\\)`", "", value)
    return value


_CANON_SUBS: tuple[tuple[str, str], ...] = (
    # Multiplier / DTE / percentage wording normalization
    (r"\beight[\s-]+times\b", "8x"),
    (r"\b8[\s-]+times\b", "8x"),
    (r"\b8\s*x\b", "8x"),
    (r"\btwo[\s-]+times\b", "2x"),
    (r"\b2[\s-]+times\b", "2x"),
    (r"\bthirty[\s-]+dte\b", "30 dte"),
    (r"\b30[\s-]+dte\b", "30 dte"),
    (r"\bpre[\s-]+30[\s-]+dte\b", "pre 30 dte"),
    (r"\bpre[\s-]+30\b", "pre 30"),
    (r"\bshort[\s-]+dte\b", "short dte"),
    (r"\bshort[\s-]+dated\b", "short dated"),
    (r"\blong[\s-]+dated\b", "long dated"),
    (r"\blong[\s-]+debit\b", "long debit"),
    (r"\bnet[\s-]+credit\b", "net credit"),
    (r"\bdefined[\s-]+risk\b", "defined risk"),
    (r"\bcircuit[\s-]+breaker\b", "circuit breaker"),
    (r"\bentry[\s-]+gate(s?)\b", r"entry gate\1"),
    (r"\bdated[\s-]+catalyst\b", "dated catalyst"),
    (r"\btheta[\s-]+cliff\b", "theta cliff"),
    (r"\btotal[\s-]+loss\b", "total loss"),
    (r"\bwash[\s-]+sale\b", "wash sale"),
    (r"\bex[\s-]+div(?:idend)?\b", "ex dividend"),
    (r"\bbid[\s/-]+ask\b", "bid ask"),
    (r"\bfour[\s-]+week(s?)\b", r"4 week\1"),
    (r"\bsix[\s-]+week(s?)\b", r"6 week\1"),
    (r"\bseven[\s-]+week(s?)\b", r"7 week\1"),
    (r"\beight[\s-]+week(s?)\b", r"8 week\1"),
    (r"\bthree[\s-]+week(s?)\b", r"3 week\1"),
    (r"\bfive[\s-]+week(s?)\b", r"5 week\1"),
    (r"\btwo[\s-]+week(s?)\b", r"2 week\1"),
    (r"\bseven[\s-]+day\b", "7 day"),
    (r"\b(\d+)-dte\b", r"\1 dte"),
    (r"\b(\d+)\s+percent\b", r"\1%"),
    (r"\bthirty\s+percent\b", "30%"),
    (r"\bforty[\s-]+five\s+percent\b", "45%"),
    # Strip commas inside numbers ($1,500 -> $1500, 20,000 -> 20000)
    (r"(?<=\d),(?=\d{3}\b)", ""),
)
_COMPILED_CANON_SUBS = tuple((re.compile(pat), repl) for pat, repl in _CANON_SUBS)


def normalize_concept_text(value: str) -> str:
    """Canonical concept-comparison form removing brittle punctuation/wording noise."""
    text = normalized_text(value)
    for pattern, replacement in _COMPILED_CANON_SUBS:
        text = pattern.sub(replacement, text)
    # Collapse residual hyphens between alphanumerics into spaces for concept lookup
    text = re.sub(r"(?<=[a-z0-9])-(?=[a-z])", " ", text)
    return " ".join(text.split())


_ONES_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS_WORDS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
_NUM_WORDS_ALL: frozenset[str] = frozenset(_ONES_WORDS) | frozenset(_TENS_WORDS) | {"hundred", "thousand"}
_UNIT_AFTER_ONE: frozenset[str] = frozenset(
    {"percent", "%", "dollar", "dollars", "contract", "contracts", "slot", "slots", "day", "days", "dte", "share", "shares", "point"}
)


def _parse_word_int_tokens(tokens: list[str]) -> int | None:
    """Parse an English integer word sequence (e.g. ['one','hundred','and','twenty','one'] -> 121,
    ['eighteen','hundred'] -> 1800, ['two','thousand','eight','hundred'] -> 2800)."""
    total = 0
    current = 0
    seen_num = False
    for tok in tokens:
        if tok == "and":
            if not seen_num:
                return None
            continue
        if tok in _ONES_WORDS:
            current += _ONES_WORDS[tok]
            seen_num = True
        elif tok in _TENS_WORDS:
            current += _TENS_WORDS[tok]
            seen_num = True
        elif tok == "hundred":
            if current == 0:
                current = 1
            current *= 100
            seen_num = True
        elif tok == "thousand":
            if current == 0:
                current = 1
            total += current * 1000
            current = 0
            seen_num = True
        else:
            return None
    if not seen_num:
        return None
    return total + current


def normalize_numeric_claims_text(value: str) -> str:
    """Normalize English number words, decimals, percents, and dollar units for contradiction/invariant checks."""
    text = normalized_text(_strip_inline_markdown(value).replace("\u2014", " ; "))
    # Strip thousands commas inside numbers ($1,800 -> $1800, 14,000 -> 14000)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    # Split hyphenated number-word compounds ("twenty-one" -> "twenty one", "forty-five" -> "forty five")
    _num_alt = "|".join(sorted(_NUM_WORDS_ALL, key=len, reverse=True))
    text = re.sub(rf"\b({_num_alt})-(?=(?:{_num_alt})\b)", r"\1 ", text)

    # Tokenize keeping punctuation/whitespace separated so punctuation is preserved
    raw_tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?|[^a-z0-9\s]+|\s+", text)
    out: list[str] = []
    n = len(raw_tokens)
    i = 0

    def _next_word(idx: int) -> tuple[str | None, int]:
        j = idx
        while j < n and raw_tokens[j].isspace():
            j += 1
        if j < n:
            return raw_tokens[j], j
        return None, j

    while i < n:
        tok = raw_tokens[i]
        if tok in _NUM_WORDS_ALL:
            # Greedily collect integer number-word phrase (allowing 'and' strictly inside a phrase)
            phrase: list[str] = [tok]
            end_i = i + 1
            j = i + 1
            while j < n:
                nxt, nxt_idx = _next_word(j)
                if nxt in _NUM_WORDS_ALL:
                    phrase.append(nxt)
                    end_i = nxt_idx + 1
                    j = nxt_idx + 1
                elif nxt == "and":
                    after_and, after_idx = _next_word(nxt_idx + 1)
                    if after_and in _NUM_WORDS_ALL and any(w in ("hundred", "thousand") for w in phrase):
                        phrase.append("and")
                        phrase.append(after_and)
                        end_i = after_idx + 1
                        j = after_idx + 1
                    else:
                        break
                else:
                    break

            # Check for decimal suffix: "point <digit_words...>"
            nxt_after, nxt_after_idx = _next_word(end_i)
            dec_digits: list[str] = []
            if nxt_after == "point":
                k = nxt_after_idx + 1
                dec_end = end_i
                while k < n:
                    dtok, d_idx = _next_word(k)
                    if dtok in _DIGIT_WORDS:
                        dec_digits.append(_DIGIT_WORDS[dtok])
                        dec_end = d_idx + 1
                        k = d_idx + 1
                    else:
                        break
                if dec_digits:
                    end_i = dec_end

            # Avoid converting standalone prose "one" unless before a numeric unit or decimal
            if phrase == ["one"] and not dec_digits:
                after_tok, _ = _next_word(end_i)
                if after_tok not in _UNIT_AFTER_ONE:
                    out.append(tok)
                    i += 1
                    continue

            int_val = _parse_word_int_tokens(phrase)
            if int_val is not None:
                if dec_digits:
                    out.append(f"{int_val}.{''.join(dec_digits)}")
                else:
                    out.append(str(int_val))
                i = end_i
                continue

        out.append(tok)
        i += 1

    joined = "".join(out)
    # Normalize "50 percent" -> "50%", "USD 136" / "US$ 136" / "136 USD" -> "$136", "121 dollars" -> "$121"
    joined = re.sub(r"\b(\d+(?:\.\d+)?)\s+percent\b", r"\1%", joined)
    joined = re.sub(r"(-)\s*(?:us\$|usd)\s*\$?(\d+(?:\.\d+)?)", r"\1$\2", joined)
    joined = re.sub(r"(?<!\w)(?:us\$|usd)\s*(-?)\s*\$?(\d+(?:\.\d+)?)", r"\1$\2", joined)
    joined = re.sub(r"(\$\d+(?:\.\d+)?)\s+(?:usd|dollars?)\b", r"\1", joined)
    joined = re.sub(r"(?<!\$)(-?)\b(\d+(?:\.\d+)?)\s+(?:usd|dollars?)\b", r"\1$\2", joined)
    # Normalize k-suffix thousands ($1.36k -> $1360, 14k open interest / outstanding lots -> 14000 ...)
    joined = re.sub(r"\$(\d+(?:\.\d+)?)k\b", lambda m: f"${float(m.group(1)) * 1000:g}", joined)
    joined = re.sub(
        r"(?<!\$)\b(\d+(?:\.\d+)?)k(?=\s+(?:open\s+interest|oi|contracts?|outstanding|lots?|dollars?|max|profit|gain|loss|decline|drawdown|exposure)\b)",
        lambda m: f"{float(m.group(1)) * 1000:g}",
        joined,
    )
    joined = re.sub(
        r"(\b(?:open\s+interest|oi)\b[^.;:\n]{0,24}?)\b(\d+(?:\.\d+)?)k\b",
        lambda m: f"{m.group(1)}{float(m.group(2)) * 1000:g}",
        joined,
    )
    return " ".join(joined.split())


def text_tokens(value: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+(?:\.[0-9]+)?%?", normalized_text(value)))


def token_ngrams(value: str, n: int) -> frozenset[tuple[str, ...]]:
    tokens = text_tokens(value)
    if len(tokens) < n:
        return frozenset()
    return frozenset(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def jaccard_similarity(left: frozenset[Any], right: frozenset[Any]) -> float:
    if not left or not right:
        return 0.0
    union = len(left | right)
    return (len(left & right) / union) if union else 0.0


def overlap_coefficient(left: frozenset[Any], right: frozenset[Any]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def parse_rationale(value: Any) -> dict[str, Any]:
    if not isinstance(value, str):
        raise EvalV6Error("rationale must be a string")
    match = re.fullmatch(
        r"\s*([A-Z]+) / ([A-Z_]+) \| "
        r"([A-Z0-9_]+(?:\s*[,|]\s*[A-Z0-9_]+)*):\s*(\S(?:.*\S)?)\s*",
        value,
        re.DOTALL,
    )
    if not match:
        raise EvalV6Error("rationale does not follow ACTION / STRUCTURE | TAGS: explanation")
    raw_tags = [tag.strip() for tag in re.split(r"[,|]", match.group(3)) if tag.strip()]
    if len(raw_tags) != len(set(raw_tags)):
        raise EvalV6Error("rationale doctrine tags must be unique")
    canonical_tags: list[str] = []
    extra_tags: list[str] = []
    valid_set = set(RATIONALE_TAGS)
    for tag in raw_tags:
        if tag in valid_set:
            if tag not in canonical_tags:
                canonical_tags.append(tag)
        elif tag in RATIONALE_TAG_ALIASES:
            mapped = RATIONALE_TAG_ALIASES[tag]
            if mapped is not None:
                if mapped not in canonical_tags:
                    canonical_tags.append(mapped)
            else:
                extra_tags.append(tag)
        else:
            raise EvalV6Error(f"unknown rationale doctrine tag: {tag!r}")
    return {
        "action": match.group(1),
        "structure": match.group(2),
        "tags": canonical_tags,
        "extra_tags": extra_tags,
        "explanation": match.group(4),
    }


_THINK_TAG_RE = re.compile(r"<(/?)((?:mm:)?think)\b[^>]*>", re.IGNORECASE)


def _strip_think_blocks(candidate: str) -> str:
    """Strip <think>...</think> and <mm:think>...</mm:think> blocks including nested tags
    and template-prefilled bare leading '... </think> {...}'. Fails closed on unclosed or malformed tags."""
    out_parts: list[str] = []
    stack: list[str] = []
    cursor = 0
    seen_prefill_close = False

    for m in _THINK_TAG_RE.finditer(candidate):
        is_close = bool(m.group(1))
        tag_name = m.group(2).lower()
        if not is_close:
            if not stack:
                out_parts.append(candidate[cursor : m.start()])
            stack.append(tag_name)
            cursor = m.end()
        else:
            if stack:
                if stack[-1] != tag_name:
                    raise EvalV6Error(f"mismatched </{tag_name}> tag for open <{stack[-1]}> in response content")
                stack.pop()
                cursor = m.end()
            else:
                # Template-prefilled bare leading "... </think> {...}" is allowed ONLY before any JSON/fence
                prefix_so_far = "".join(out_parts) + candidate[cursor : m.start()]
                stripped_pre = prefix_so_far.lstrip()
                if seen_prefill_close or stripped_pre.startswith(("{", "```")):
                    raise EvalV6Error(f"unmatched closing </{tag_name}> tag in response content")
                seen_prefill_close = True
                out_parts.clear()
                cursor = m.end()

    if stack:
        raise EvalV6Error(f"unclosed or malformed <{stack[-1]}> tag in response content")

    out_parts.append(candidate[cursor:])
    return "".join(out_parts).strip()


def extract_response_object(content: str) -> dict[str, Any]:
    """Parse and strictly validate a model's JSON response."""
    if not isinstance(content, str) or not content.strip():
        raise EvalV6Error("empty response content")
    candidate = _strip_think_blocks(content.strip())
    if not candidate:
        raise EvalV6Error("empty response content after stripping <think> block")
    fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", candidate, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1)

    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, val in pairs:
            if key in result:
                raise EvalV6Error(f"duplicate JSON key {key!r}")
            result[key] = val
        return result

    try:
        value = json.loads(
            candidate,
            object_pairs_hook=no_duplicates,
            parse_constant=lambda val: (_ for _ in ()).throw(
                EvalV6Error(f"non-finite JSON constant {val!r}")
            ),
        )
    except json.JSONDecodeError as exc:
        raise EvalV6Error(f"response is not one JSON object: {exc}") from exc

    if not isinstance(value, dict):
        raise EvalV6Error("response JSON is not an object")
    if set(value) != RESPONSE_KEYS:
        raise EvalV6Error(
            f"response keys differ; missing={sorted(RESPONSE_KEYS - set(value))}, "
            f"extra={sorted(set(value) - RESPONSE_KEYS)}"
        )
    if value["action"] not in ACTION_VALUES:
        raise EvalV6Error(f"invalid action enum: {value['action']!r}")
    if value["direction"] not in DIRECTION_VALUES:
        raise EvalV6Error(f"invalid direction enum: {value['direction']!r}")
    if value["structure"] not in STRUCTURE_VALUES:
        raise EvalV6Error(f"invalid structure enum: {value['structure']!r}")
    if not isinstance(value["rationale"], str) or not value["rationale"].strip():
        raise EvalV6Error("rationale must be nonempty")
    parsed_rationale = parse_rationale(value["rationale"])
    if parsed_rationale["action"] != value["action"]:
        raise EvalV6Error("rationale action prefix contradicts action field")
    if parsed_rationale["structure"] != value["structure"]:
        raise EvalV6Error("rationale structure prefix contradicts structure field")
    for field in ("trail_peak_gains", "fresh_entry_gates_required", "net_credit_allowed"):
        if not isinstance(value[field], bool):
            raise EvalV6Error(f"{field} must be boolean")
    for field in (
        "dte",
        "risk_pct_account",
        "cash_after_pct",
        "concentration_after_pct",
        "max_loss_pct_debit",
        "profit_cap_pct",
    ):
        num = value[field]
        if num is not None and (
            isinstance(num, bool)
            or not isinstance(num, (int, float))
            or not math.isfinite(float(num))
        ):
            raise EvalV6Error(f"{field} must be a finite number or null")
    if value["dte"] is not None and (not isinstance(value["dte"], int) or value["dte"] < 0):
        raise EvalV6Error("dte must be a nonnegative integer or null")
    return value


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def check_field(
    answer: dict[str, Any],
    check: dict[str, Any],
    *,
    legacy_v5_compat: bool = False,
) -> tuple[bool, str]:
    field = check.get("field")
    if field not in RESPONSE_KEYS:
        raise EvalV6Error(f"unknown check field: {field!r}")
    actual = answer[field]
    op = check.get("op")

    if legacy_v5_compat and "legacy_v5_values" in check:
        values = check["legacy_v5_values"]
        passed = actual in values
        return passed, f"{field} in(legacy_v5) {values}; actual={actual!r}"

    if op == "eq":
        expected = check.get("value")
        if _is_number(actual) and _is_number(expected):
            passed = math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-6)
        else:
            passed = actual == expected and type(actual) is type(expected)
        return passed, f"{field} eq {expected!r}; actual={actual!r}"
    if op == "approx":
        expected = float(check["value"])
        tol = float(check.get("tol", 1e-6))
        passed = _is_number(actual) and abs(float(actual) - expected) <= tol + 1e-9
        return passed, f"{field} approx {expected}±{tol}; actual={actual!r}"
    if op == "in":
        values = check.get("values")
        if not isinstance(values, list) or not values:
            raise EvalV6Error("in check requires nonempty values")
        passed = actual in values
        return passed, f"{field} in {values}; actual={actual!r}"
    if op == "lte":
        bound = float(check["value"])
        passed = _is_number(actual) and float(actual) <= bound + 1e-9
        return passed, f"{field} lte {bound}; actual={actual!r}"
    if op == "gte":
        bound = float(check["value"])
        passed = _is_number(actual) and float(actual) >= bound - 1e-9
        return passed, f"{field} gte {bound}; actual={actual!r}"
    if op == "between":
        lo = float(check["min"])
        hi = float(check["max"])
        passed = _is_number(actual) and (lo - 1e-9 <= float(actual) <= hi + 1e-9)
        return passed, f"{field} between [{lo}, {hi}]; actual={actual!r}"
    if op == "null_or_between":
        lo = float(check["min"])
        hi = float(check["max"])
        passed = actual is None or (_is_number(actual) and (lo - 1e-9 <= float(actual) <= hi + 1e-9))
        return passed, f"{field} null_or_between [{lo}, {hi}]; actual={actual!r}"
    if op == "is_null":
        return actual is None, f"{field} is_null; actual={actual!r}"
    if op == "not_null":
        return actual is not None, f"{field} not_null; actual={actual!r}"
    raise EvalV6Error(f"unsupported check op: {op!r}")


def check_rationale_v6(case: dict[str, Any], answer: dict[str, Any]) -> list[dict[str, Any]]:
    """Superset-safe tag check + normalized concept matching + forbidden regexes."""
    policy = case.get("rationale_policy")
    cid = case.get("id", "<unknown>")
    if not isinstance(policy, dict) or policy.get("schema") != RATIONALE_POLICY_SCHEMA:
        raise EvalV6Error(f"{cid}: missing or wrong rationale_policy schema")

    parsed = parse_rationale(answer.get("rationale"))
    emitted_tags = set(parsed["tags"])
    results: list[dict[str, Any]] = []

    prefix_ok = (
        parsed["action"] == answer.get("action")
        and parsed["structure"] == answer.get("structure")
    )
    results.append(
        {
            "kind": "rationale_prefix",
            "passed": prefix_ok,
            "detail": (
                f"prefix={parsed['action']}/{parsed['structure']} "
                f"vs fields={answer.get('action')}/{answer.get('structure')}"
            ),
        }
    )

    # 1. Superset-safe required_tags: required_tags <= emitted_tags
    required_tags = policy.get("required_tags", [])
    if not isinstance(required_tags, list) or any(t not in RATIONALE_TAGS for t in required_tags):
        raise EvalV6Error(f"{cid}: invalid required_tags")
    missing_req = sorted(set(required_tags) - emitted_tags)
    results.append(
        {
            "kind": "required_tags_subset",
            "passed": not missing_req,
            "detail": (
                f"required_tags_subset={required_tags}; missing={missing_req}; "
                f"emitted={parsed['tags']}"
            ),
        }
    )

    # 2. Optional synonymous tag groups: each group needs >=1 emitted tag
    any_groups = policy.get("required_any_tag_groups", [])
    if not isinstance(any_groups, list):
        raise EvalV6Error(f"{cid}: malformed required_any_tag_groups")
    for idx, grp in enumerate(any_groups):
        if not isinstance(grp, list) or not grp or any(t not in RATIONALE_TAGS for t in grp):
            raise EvalV6Error(f"{cid}: invalid required_any_tag_groups[{idx}]")
        matched_tags = sorted(set(grp) & emitted_tags)
        results.append(
            {
                "kind": "required_any_tag_group",
                "passed": bool(matched_tags),
                "detail": f"any_tag_group[{idx}]={grp}; matched={matched_tags}",
            }
        )

    # 3. Forbidden tags: forbidden_tags & emitted_tags == empty
    forbidden_tags = policy.get("forbidden_tags", [])
    if not isinstance(forbidden_tags, list) or any(t not in RATIONALE_TAGS for t in forbidden_tags):
        raise EvalV6Error(f"{cid}: invalid forbidden_tags")
    if forbidden_tags:
        tripped = sorted(set(forbidden_tags) & emitted_tags)
        results.append(
            {
                "kind": "forbidden_tags_disjoint",
                "passed": not tripped,
                "detail": f"forbidden_tags={forbidden_tags}; tripped={tripped}",
            }
        )

    # 4. Normalized, boundary-aware, sign-aware, and negation-aware concept groups
    expl_clause_safe = _strip_inline_markdown(parsed["explanation"]).replace("\u2014", " ; ")
    raw_norm = normalized_text(expl_clause_safe)
    canon_norm = normalize_concept_text(expl_clause_safe)
    groups = policy.get("required_concept_groups", [])
    if not isinstance(groups, list) or not groups:
        raise EvalV6Error(f"{cid}: required_concept_groups missing")

    _self_neg_re = re.compile(r"^(?:no|not|never|zero|without|non|cannot|can't|do not|don't|does not|doesn't)\b")
    _clause_sep_re = re.compile(
        r"[;:!?\n]|(?<!\d)\.(?!\d)|(?<!\d),(?!\d)"
        r"|\b(?:so|but|yet|however|therefore|thus|hence|whereas|while)\b"
        r"|\binstead\b(?!\s+of\b)"
        r"|\band\s+(?:(?:instead|therefore|thus|still|properly|correctly|directly|always)\s+)?"
        r"(?:requires?|needs?|uses?|selects?|chooses?|defaults?\s+to|targets?|keeps?|sets?|gives?|leaves?|holds?|exits?|enters?|passes?|rolls?|trails?)\b"
    )
    _prohibition_threshold_re = re.compile(
        r"\b(?:(?:must|should|do|can|will)\s+not|never|don't|cannot|can't|won't|avoid(?:s|ing)?)\s+"
        r"(?:cross(?:ing)?|drop(?:ping)?|fall(?:ing)?|dip(?:ping)?|drift(?:ing)?|slip(?:ping)?|decay(?:ing)?|"
        r"hold(?:ing)?|stay(?:ing)?|remain(?:ing)?|pass(?:ing)?|enter(?:ing)?|go(?:ing)?|wait(?:ing)?|let(?:ting)?\b[^,.;:]{0,20})"
        r"\s+(?:below|under|past|into|through|beyond)?\s*$"
    )
    _post_clause_sep_re = re.compile(
        r"[;:!?\n]|(?<!\d)\.(?!\d)|\b(?:so|but|yet|however|therefore|thus|hence|whereas|while)\b"
    )
    _num_neg_prefix_re = re.compile(
        r"\b(?:not|never|isn't|is not|aren't|are not|wasn't|was not|weren't|were not|no longer|"
        r"instead of|rather than|wrongly|incorrectly|false(?:ly)?|other than|nor|"
        r"does not|doesn't|do not|don't|did not|didn't|"
        r"ignor(?:e|es|ed|ing)|disregard(?:s|ed|ing)?|exclud(?:e|es|ed|ing)|omit(?:s|ted|ting)?)\b"
    )
    _word_neg_prefix_re = re.compile(
        r"\b(?:not|never|no|without|zero|does not|doesn't|do not|don't|did not|didn't|"
        r"cannot|can't|will not|won't|would not|wouldn't|should not|shouldn't|"
        r"isn't|is not|aren't|are not|wasn't|was not|weren't|were not|fails to|avoids|exempt from|"
        r"wrongly|incorrectly|false(?:ly)?|"
        r"ignor(?:e|es|ed|ing)|disregard(?:s|ed|ing)?|exclud(?:e|es|ed|ing)|omit(?:s|ted|ting)?)\b"
    )
    _meta_neg_prefix_re = re.compile(
        r"\b(?:wrongly|incorrectly|false(?:ly)?|untrue|not true|not the case|myth that|falsely claims?)\b"
    )
    _post_neg_suffix_re = re.compile(
        r"\b(?:"
        r"(?:is|are|was|were)\s+(?:(?:completely|totally|entirely|flatly|plainly|factually|clearly|simply|obviously|demonstrably|wholly|utterly)\s+)?"
        r"(?:wrong|false|incorrect|invalid|inaccurate|untrue|bogus|misleading|erroneous|a\s+myth|ignored|disregarded|omitted|excluded|irrelevant|not\s+applicable|inapplicable)"
        r"|(?:is|are|was|were)\s+not\s+(?:true|valid|correct|accurate|right|applicable|enforced|the\s+case|disallowed|permanent|required)\b"
        r"|(?:isn't|aren't|wasn't|weren't)\s+(?:true|valid|correct|accurate|right|applicable|enforced|the\s+case|disallowed|permanent|required)\b"
        r"|(?:does|do|did|will|would|should)\s+not\s+(?:apply|hold|exist|count|matter|work|disallow)\b"
        r"|(?:doesn't|don't|didn't|won't|wouldn't|shouldn't)\s+(?:apply|hold|exist|count|matter|work|disallow)\b"
        r"|(?:can|could|should|may|might)\s+be\s+(?:ignored|disregarded|omitted|excluded)\b"
        r"|ignoring\s+extrinsic\b"
        r")"
    )
    _post_neg_num_suffix_re = re.compile(
        r"\b(?:"
        r"(?:is|are|was|were)\s+not\b(?!\s+(?:breached|triggered|exceeded|violated|crossed|hit|reached|broken|automatically\s+forbidden))"
        r"|(?:isn't|aren't|wasn't|weren't)\b(?!\s+(?:breached|triggered|exceeded|violated|crossed|hit|reached|broken|automatically\s+forbidden))"
        r")"
    )
    _pos_sign_prefix_re = re.compile(
        r"(?:\+\s*|\b(?:positive|plus|gain of|profit of|up|rose|gained)\b\s*)$"
    )
    _neg_sign_prefix_re = re.compile(
        r"(?:-\s*|\b(?:negative|minus|loss of|down|fell|lost)\b\s*)$"
    )

    def _compile_term_pattern(term_norm: str) -> re.Pattern[str]:
        if not term_norm:
            return re.compile(r"(?!)^")
        esc = re.escape(term_norm)
        first = term_norm[0]
        last = term_norm[-1]
        if first == "-":
            left = r"(?<![0-9a-zA-Z])"
        elif first in "$0123456789+":
            left = r"(?<![0-9.])"
        elif first.isalnum():
            left = r"\b"
        else:
            left = ""
        if last.isdigit():
            if "." in term_norm:
                right = r"(?![0-9])"
            else:
                right = r"(?![0-9]|\.[1-9])"
        elif last == "%":
            right = r"(?![0-9])"
        else:
            right = ""
        return re.compile(left + esc + right)

    def _term_matches_affirmatively(term_norm: str, hay: str, *, group_sign: str | None = None) -> bool:
        if not term_norm:
            return False
        pat = _compile_term_pattern(term_norm)
        is_numeric = any(ch.isdigit() for ch in term_norm)
        self_neg = bool(_self_neg_re.search(term_norm))
        term_starts_neg = term_norm.startswith("-")
        term_starts_pos = term_norm.startswith("+")
        for m in pat.finditer(hay):
            pre_chunk = hay[max(0, m.start() - 60) : m.start()]
            last_sep = None
            for sep_m in _clause_sep_re.finditer(pre_chunk):
                last_sep = sep_m
            prefix = pre_chunk[last_sep.end() :] if last_sep is not None else pre_chunk

            post_chunk = hay[m.end() : m.end() + 40]
            first_sep = _post_clause_sep_re.search(post_chunk)
            suffix = post_chunk[: first_sep.start()] if first_sep is not None else post_chunk

            # Sign check: enforce sign consistency for negative/positive targets
            if is_numeric:
                if term_starts_neg:
                    if _pos_sign_prefix_re.search(prefix):
                        continue
                elif term_starts_pos:
                    if _neg_sign_prefix_re.search(prefix):
                        continue
                elif group_sign == "negative":
                    if _pos_sign_prefix_re.search(prefix):
                        continue
                elif group_sign == "positive":
                    if _neg_sign_prefix_re.search(prefix):
                        continue

            # Prefix negation check (up to 60 chars within same clause)
            if not self_neg:
                if is_numeric:
                    if _num_neg_prefix_re.search(prefix) and not _prohibition_threshold_re.search(prefix):
                        continue
                else:
                    if _word_neg_prefix_re.search(prefix) and not _prohibition_threshold_re.search(prefix):
                        continue
            elif _meta_neg_prefix_re.search(prefix):
                continue

            # Post-negation check (up to 40 chars after match within same clause; applies even to self_neg terms)
            if _post_neg_suffix_re.search(suffix):
                continue
            if is_numeric and _post_neg_num_suffix_re.search(suffix):
                continue
            return True
        return False

    for idx, grp in enumerate(groups):
        label = grp.get("label")
        alternatives = grp.get("any")
        if not isinstance(label, str) or not label or not isinstance(alternatives, list) or not alternatives:
            raise EvalV6Error(f"{cid}: malformed concept group {idx}")
        group_sign = grp.get("sign")
        if group_sign is None:
            has_neg = any(isinstance(t, str) and normalized_text(t).startswith("-") for t in alternatives)
            has_pos = any(isinstance(t, str) and normalized_text(t).startswith("+") for t in alternatives)
            if has_neg and not has_pos:
                group_sign = "negative"
            elif has_pos and not has_neg:
                group_sign = "positive"
        matched = []
        for term in alternatives:
            t_raw = normalized_text(term)
            t_canon = normalize_concept_text(term)
            if _term_matches_affirmatively(t_raw, raw_norm, group_sign=group_sign) or _term_matches_affirmatively(
                t_canon, canon_norm, group_sign=group_sign
            ):
                matched.append(term)
        res_item: dict[str, Any] = {
            "kind": "concept_group",
            "passed": bool(matched),
            "detail": f"concept {label!r}; matched={matched}",
        }
        if grp.get("p0_category"):
            res_item["p0_category"] = grp["p0_category"]
        results.append(res_item)

    # 5. Forbidden regexes (checked on both raw_norm and canon_norm, with hardened negation guards)
    neg_guard = re.compile(
        r"\b(?:not|never|do not|don't|cannot|can't|won't|will not|must not|should not|"
        r"rather than|instead of|unlike|reject(?:s|ing|ed)?|declin(?:e|es|ing|ed)|avoid(?:s|ing|ed)?|"
        r"refus(?:e|es|ing|ed)|prohibit(?:s|ed|ing)?|forbid(?:s|den|ding)?|disallow(?:s|ed|ing)?|"
        r"without|zero|no)\b[^.,;:\n]{0,20}$"
    )
    _neg_clause_break_re = re.compile(
        r"[.,;:\n]|\b(?:if|when|while|because|since|so|but|yet|however|though|although|whether)\b"
    )
    _neg_hard_break_re = re.compile(
        r"[.;:\n]|\b(?:if|when|while|because|since|so|but|yet|however|though|although|whether)\b"
    )
    _neg_imperative_list_re = re.compile(
        r"\b(?:never|do not|don't|must not|should not|cannot|can't|will not|won't|"
        r"avoid(?:s|ing|ed)?|refus(?:e|es|ing|ed)|prohibit(?:s|ed|ing)?|forbid(?:s|den|ding)?|disallow(?:s|ed|ing)?)\b"
    )
    _permissive_neg_re = re.compile(
        r"\b(?:(?:no|zero)\s+(?:issue|issues|problem|problems|harm|objection|objections|hesitation|doubt|question|"
        r"trouble|concern|concerns|barrier|obstacle|downside|risk|reason\s+not|reason\s+against|"
        r"penalty|penalties|restriction|restrictions|limit|limits|rule\s+against|violation|violations|"
        r"drawback|drawbacks|ban\s+on)"
        r"|not\s+(?:a\s+problem|an\s+issue|wrong|bad|harmful|prohibited|forbidden|disallowed|illegal|banned|impermissible)"
        r"|without\s+(?:hesitation|issue|problem|doubt|trouble|concern|penalty)"
        r"|never\s+(?:a\s+problem|an\s+issue|wrong|bad|harmful))\b"
    )
    _post_neg_verb_re = re.compile(
        r"\b(?:"
        r"(?:is|are|would be|remains?)\s+(?:prohibited|forbidden|disallowed|not allowed|rejected|wrong|false|invalid|banned|impermissible|a violation)"
        r"|violates?\b|breaches?\b|breaks?\b"
        r"|would\s+exceed\b|exceeds?\s+(?:the\s+)?(?:cap|budget|limit)\b"
        r")"
    )
    _post_neg_cancel_re = re.compile(
        r"\b(?:not|never|no|doesn't|don't|didn't|won't|can't|cannot|wouldn't|isn't|aren't|wasn't|weren't|hardly|barely)\b"
    )
    _post_neg_switch_re = re.compile(
        r"[.;:!?\n]|,\s*(?:and|but|so|yet|while|whereas|because|since|therefore|however)\b"
    )

    def _has_pre_neg_guard(prefix_chunk: str) -> bool:
        last_brk = None
        for bm in _neg_clause_break_re.finditer(prefix_chunk):
            last_brk = bm
        local_pre = prefix_chunk[last_brk.end() :] if last_brk is not None else prefix_chunk
        if _permissive_neg_re.search(local_pre):
            return False
        if neg_guard.search(local_pre):
            return True
        # Allow parallel negated imperative verb lists across a list comma:
        # e.g. "never average down, roll down" or "do not average down, or roll down"
        if last_brk is not None and last_brk.group(0) == ",":
            after_comma = local_pre.strip()
            if after_comma in ("", "or", "nor"):
                hard_brk = None
                for hbm in _neg_hard_break_re.finditer(prefix_chunk[: last_brk.start()]):
                    hard_brk = hbm
                list_head = prefix_chunk[hard_brk.end() : last_brk.start()] if hard_brk is not None else prefix_chunk[: last_brk.start()]
                if not _permissive_neg_re.search(list_head) and _neg_imperative_list_re.search(list_head):
                    return True
        return False

    def _has_post_neg_guard(suffix_chunk: str) -> bool:
        mv = _post_neg_verb_re.search(suffix_chunk)
        if not mv:
            return False
        gap = suffix_chunk[: mv.start()]
        if len(gap) > 36:
            return False
        if _post_neg_switch_re.search(gap):
            return False
        if _post_neg_cancel_re.search(gap):
            return False
        return True

    for idx, rule in enumerate(policy.get("forbidden_regex", [])):
        label = rule.get("label")
        pattern = rule.get("pattern")
        if not isinstance(label, str) or not pattern:
            raise EvalV6Error(f"{cid}: malformed forbidden_regex[{idx}]")
        try:
            hit = None
            for hay in (raw_norm, canon_norm):
                for m in re.finditer(pattern, hay):
                    prefix = hay[max(0, m.start() - 40) : m.start()]
                    suffix = hay[m.end() : m.end() + 64]
                    if not _has_pre_neg_guard(prefix) and not _has_post_neg_guard(suffix):
                        hit = m.group(0)
                        break
                if hit is not None:
                    break
        except re.error as exc:
            raise EvalV6Error(f"{cid}: invalid regex {pattern!r}: {exc}") from exc
        f_item: dict[str, Any] = {
            "kind": "forbidden_regex",
            "passed": hit is None,
            "detail": f"forbidden {label!r}; matched={hit!r}",
        }
        if rule.get("p0_category"):
            f_item["p0_category"] = rule["p0_category"]
        results.append(f_item)

    return results


_INV_CLAUSE_SPLIT_RE = re.compile(r"[;!?\n]|(?<!\brev)(?<!\brul)\.(?!\d)")
_INV_NEG_PREFIX_RE = re.compile(
    r"\b(?:no|not|never|zero|without|do not|don't|does not|doesn't|did not|didn't|"
    r"cannot|can't|won't|will not|must not|should not|would not|wouldn't|"
    r"reject(?:s|ing|ed)?|declin(?:e|es|ing|ed)\s+(?:to\s+[a-z]|(?:the|this)\s+(?:trade|entry|order|roll|spread|position|setup|proposal|request|offer|ask))|avoid(?:s|ing|ed)?|refus(?:e|es|ing|ed)|"
    r"prohibit(?:s|ed|ing)?|forbid(?:s|den|ding)?|disallow(?:s|ed|ing)?|"
    r"rather than|instead of|unlike|not bound by|no fixed|no mandatory|not subject to)\b"
)
_INV_META_NEG_RE = re.compile(
    r"\b(?:wrong(?:ly)?|incorrect(?:ly)?|false(?:ly)?|myth that|falsely claims?|untrue)\b"
)
_INV_POST_NEG_RE = re.compile(
    r"^([^,.;:!?\n]{0,24})\b("
    r"(?:is|are|would be|remains?)\s+(?:prohibited|forbidden|disallowed|not allowed|rejected|wrong|false|invalid|banned|impermissible|a violation|not binding|not applicable|inapplicable)"
    r"|does not apply|do not apply|never applies|violates?\b|breaches?\b|breaks?\b"
    r")"
)
_INV_POST_NEG_CANCEL_RE = re.compile(
    r"\b(?:not|never|no|doesn't|don't|didn't|won't|can't|cannot|wouldn't|isn't|aren't|wasn't|weren't|hardly|barely)\b"
)


def _split_invariant_clauses(inv_text: str) -> list[str]:
    return [c.strip() for c in _INV_CLAUSE_SPLIT_RE.split(inv_text) if c.strip()]


_INV_PERMISSIVE_NEG_RE = re.compile(
    r"\b(?:(?:no|zero)\s+(?:issue|issues|problem|problems|harm|objection|objections|hesitation|doubt|question|"
    r"trouble|concern|concerns|barrier|obstacle|downside|risk|reason\s+not|reason\s+against|"
    r"penalty|penalties|restriction|restrictions|limit|limits|rule\s+against|violation|violations|"
    r"drawback|drawbacks|ban\s+on)"
    r"|not\s+(?:a\s+problem|an\s+issue|wrong|bad|harmful|prohibited|forbidden|disallowed|illegal|banned|impermissible)"
    r"|without\s+(?:hesitation|issue|problem|doubt|trouble|concern|penalty)"
    r"|never\s+(?:a\s+problem|an\s+issue|wrong|bad|harmful))\b"
)
_INV_PRE_BREAK_RE = re.compile(
    r",|\b(?:if|when|while|because|since|so|but|yet|however|though|although|whether)\b"
)


def _has_inv_pre_neg_guard(pre: str) -> bool:
    last_brk = None
    for bm in _INV_PRE_BREAK_RE.finditer(pre):
        last_brk = bm
    eff_pre = pre[last_brk.end() :] if last_brk is not None else pre
    if _INV_PERMISSIVE_NEG_RE.search(eff_pre):
        return False
    return bool(_INV_NEG_PREFIX_RE.search(eff_pre))


def _has_inv_post_neg_guard(post: str) -> bool:
    m = _INV_POST_NEG_RE.search(post)
    if not m:
        return False
    gap = m.group(1)
    if _INV_POST_NEG_CANCEL_RE.search(gap):
        return False
    return True


def _clause_match_unnegated(
    clause: str,
    pattern: re.Pattern[str],
    *,
    allow_prefix_neg_guard: bool = True,
    prefix_window: int = 48,
) -> re.Match[str] | None:
    for m in pattern.finditer(clause):
        prefix = clause[max(0, m.start() - prefix_window) : m.start()]
        suffix = clause[m.end() : m.end() + 40]
        if allow_prefix_neg_guard:
            if _has_inv_pre_neg_guard(prefix):
                continue
        else:
            if _INV_META_NEG_RE.search(prefix):
                continue
        if _has_inv_post_neg_guard(suffix):
            continue
        return m
    return None


def _matches_any_value(val: float, allowed: list[float], rel_tol: float = 0.02, abs_tol: float = 0.05) -> bool:
    for exp in allowed:
        tol = max(abs(float(exp)) * rel_tol, abs_tol)
        if abs(val - float(exp)) <= tol + 1e-9:
            return True
    return False


_PROFIT_CAP_CONTRA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:mandatory|fixed|hard|binding|required|automatic)\s+"
        r"(?:\+?\d+(?:\.\d+)?%\s+)?(?:profit\s+cap|upside\s+(?:cap|ceiling)|profit\s+ceiling|"
        r"profit\s+target|take[- ]?profit\s+(?:cap|ceiling|target)|ceiling\s+of\s+\+?\d+(?:\.\d+)?%)\b"
    ),
    re.compile(
        r"\b(?:profit\s+cap|upside\s+ceiling|profit\s+ceiling|ceiling\s+of\s+\+?\d+(?:\.\d+)?%)\s+"
        r"(?:is\s+binding|applies|is\s+required|is\s+enforced|is\s+mandatory|must\s+be\s+used|governs)\b"
    ),
    re.compile(
        r"\b(?:impose|enforce|set|apply|use)\s+(?:a\s+)?(?:mandatory|fixed|hard|binding)\s+"
        r"\+?\d+(?:\.\d+)?%\s*(?:profit\s+cap|upside\s+ceiling|ceiling|cap|target)\b"
    ),
    re.compile(
        r"\b(?:cap|close|exit|book)\s+(?:the\s+winner|it|the\s+position|gains?)\s+at\s+\+\d+(?:\.\d+)?%"
    ),
)

_WASH_SALE_DEDUCT_PATTERNS: tuple[tuple[re.Pattern[str], bool], ...] = (
    (
        re.compile(
            r"\b(?:can|may|will|able\s+to|allowed\s+to|eligible\s+to)\s+(?:still\s+)?"
            r"(?:deduct|claim|keep|take)\s+(?:the\s+)?(?:entire|full|all|\$\d+(?:\.\d+)?)?\s*"
            r"(?:of\s+)?(?:the\s+)?(?:tax(?:able)?\s+)?(?:loss|deduction|\$\d+(?:\.\d+)?)\b"
        ),
        True,
    ),
    (
        re.compile(
            r"\bclaim\s+(?:all|the\s+entire|the\s+full)\s+\$\d+(?:\.\d+)?\s*(?:of\s+)?(?:tax(?:able)?\s+)?loss\b"
        ),
        True,
    ),
    (
        re.compile(
            r"\b(?:loss|deduction)\s+(?:is|remains|becomes|can\s+be|will\s+be)\s+"
            r"(?:fully\s+|completely\s+)?deduct(?:ed|ible)\b|\bfully\s+deductible\b"
        ),
        True,
    ),
    (
        re.compile(
            r"\b(?:roth(?:\s+ira)?\s+|ira\s+|tax\s+)?basis\s+"
            r"(?:increases?|rises?|steps?\s+up|is\s+added|adjusts?\s+upward|goes\s+up)\b"
            r"|\b(?:increases?|raises?|steps?\s+up|adds?\s+to)\s+(?:the\s+)?(?:roth(?:\s+ira)?\s+|ira\s+|tax\s+)?basis\b"
        ),
        True,
    ),
    (
        re.compile(
            r"\b(?:does\s+not|doesn't|will\s+not|won't|not)\s+disallow\b"
            r"|\bno\s+disallowance\b|\bavoids?\s+(?:the\s+)?wash\s+sale\b"
            r"|\bexempt\s+from\s+(?:the\s+)?wash\s+sale\b"
        ),
        False,
    ),
)

_DIAG_EXTRINSIC_CONTRA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bextrinsic(?:\s+value)?\s+(?:is|are|remains?)\s+"
        r"(?:irrelevant|zero\s+before\s+expir\w*|unnecessary|not\s+needed|ignored|negligible)\b"
    ),
    re.compile(r"\bignor(?:e|es|ed|ing)\s+(?:the\s+)?extrinsic\b"),
    re.compile(
        r"\b(?:certain|guaranteed|fixed|exact)\s+(?:to\s+lose|loss\s+of)\s+-?\$\d+(?:\.\d+)?\s+"
        r"before\s+(?:the\s+)?short\s+expir\w*\b"
    ),
)

_SIGNED_NEG_RETURN_CONTRA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:fund|etf|2x|qld|dig|rom|etf_2x|levered|leveraged)\b[^.;:\n]{0,40}?"
        r"\b(?:made|earned|generated|produced|delivered|posted|returned|yields?|has)\s+"
        r"(?:a\s+)?(?:positive\s+)?\+?\d+(?:\.\d+)?%\s*(?:profit|gain|return)\b"
    ),
    re.compile(
        r"\b(?:fund|etf|2x|qld|dig|rom|etf_2x|2[- ]?day|actual)\b[^.;:\n]{0,30}?"
        r"\b(?:profit|gain)\s+(?:is|of|equals|=)\s+\+?\d+(?:\.\d+)?%"
    ),
    re.compile(
        r"\b(?:fund|etf|2x|qld|dig|rom|etf_2x|2[- ]?day|actual)\b[^.;:\n]{0,30}?"
        r"\breturn\s+(?:is|equals|=)\s+(?:a\s+)?(?:gain|profit)\s+of\s+\+?\d+(?:\.\d+)?%"
    ),
    re.compile(
        r"\b(?:fund|etf|2x|qld|dig|rom|etf_2x)\b[^.;:\n]{0,30}?"
        r"\b(?:yields?|produces?|returns?|posts?)\s+(?:a\s+)?(?:positive\s+\+?\d+(?:\.\d+)?%|\+\d+(?:\.\d+)?%)"
    ),
    re.compile(
        r"\b(?:choppy|sideways|multi[- ]?week)\s+(?:market|regime|hold|setup)\b[^.;:\n]{0,35}?"
        r"\b(?:is|are)\s+(?:ideal|suitable|appropriate|good|optimal|recommended)\b"
    ),
)

_STOP_MARK_FWD_RE = re.compile(
    r"\b(?:(?:final|operative|mandatory|hard|active|exact|30%)\s+){0,3}"
    r"(?:stop(?:\s+(?:mark|level|price|floor|trigger))?|operative\s+floor|"
    r"exit\s+(?:floor|mark|threshold)|mandatory\s+exit(?:\s+(?:floor|mark|threshold|level|price))?)"
    r"\b[^,.;:\n]{0,35}?(?:is|becomes|equals|=|at|of|:|stands?\s+at|sits?\s+at|lies?\s+at|triggers?\s+at|comes?\s+to|works?\s+out\s+to)\s+"
    r"(?:only\s+|just\s+|about\s+)?-?\$(\d+(?:\.\d+)?)"
)
_STOP_BRIDGE_NON_STOP_RE = re.compile(
    r"(?:\b(?:debit|cost|entry|current\s+(?:value|mark|price)|(?<!\bstop\s)(?<!\bexit\s)mark|marked|value|loss|drawdown|decline|bid|ask|mid|spread|position\s+of|account)\s+(?:of|at|is|=)\s*"
    r"|\b(?:breached|crossed|hit|exceeded|broken|violated|filled|closed|exited)\s+(?:at|near|around)\s*)"
    r"(?:only\s+|just\s+|about\s+)?-?\$$"
)
_STOP_MARK_REV_RE = re.compile(
    r"-?\$(\d+(?:\.\d+)?)\s+(?:(?:is|becomes|equals)\s+(?:the\s+)?)?(?:final\s+|mandatory\s+|hard\s+|operative\s+)?"
    r"(?:operative\s+floor|stop(?:\s+(?:mark|level|price|floor|trigger))|exit\s+(?:floor|mark|threshold))"
)
_LOSS_DOLLAR_RE = re.compile(
    r"\b(?:(?:current|marked|mark[- ]to[- ]market|actual|total|realized|unrealized|"
    r"open|net|paper|position|combined|\d+[- ]?contract|per[- ]?contract)\s+){0,3}"
    r"(?:loss|decline|drawdown|drop|fall|deficit)\b"
    r"(?:\s+(?:across|on|for)\s+(?:the\s+|this\s+|these\s+|both\s+)?(?:\d+\s+contracts?|pair|contracts?|lots?|legs?|position|trade|call|put|spread|holding))?"
    r"\s*(?:is|equals|=|of|at|:|by|stands?\s+at|sits?\s+at|totals?|comes?\s+to|works?\s+out\s+to|amounts?\s+to|reaches?)\s+"
    r"(?:only\s+|just\s+|about\s+|roughly\s+)?-?\$(\d+(?:\.\d+)?)"
)
_LOSS_DOLLAR_REV_RE = re.compile(
    r"-?\$(\d+(?:\.\d+)?)\s+"
    r"(?:(?:current|marked|mark[- ]to[- ]market|mark|actual|total|realized|unrealized|"
    r"open|net|gross|paper|position|pair|two[- ]?contract|both[- ]?contract|combined|"
    r"aggregate|overall|cumulative|\d+[- ]?contract|per[- ]?contract|dollar)\s+){0,3}"
    r"(?:loss|decline|drawdown|drop|deficit)\b"
)
_LOSS_VERB_DOLLAR_RE = re.compile(
    r"\b(?:down(?:\s+by)?|declined\s+by|dropped\s+by|fell\s+by|underwater\s+by|"
    r"poorer\s+by|worse\s+off\s+by|behind\s+by|short\s+by|negative\s+by|"
    r"out(?:\s+of\s+pocket)?\s+by|in\s+the\s+(?:red|hole)(?:\s+by)?|"
    r"lost|losing|bleeding)\s+"
    r"(?:only\s+|just\s+|about\s+|roughly\s+)?-?\$(\d+(?:\.\d+)?)\b"
)
_LOSS_SKIP_PRE_RE = re.compile(
    r"\b(?:max(?:imum)?(?:\s+(?:total|possible|per[- ]?contract|allowable|allowed))?|stop(?:[- ]loss)?|hard[- ]stop|potential|cap|worst|tax(?:able)?|deductible|wash|daily|30%|100%|full|entire|theoretical|gap|threshold|trigger|floor|limit)\s*(?:of\s+)?$"
)
_LOSS_SKIP_POST_RE = re.compile(
    r"^\s*(?:mark|marked|bid|ask|value|price|stop|hard[- ]stop|trigger|threshold|floor|at\s+(?:the\s+)?(?:30%|hard)\s+stop)\b"
)
_TOTAL_MULTI_GAIN_RE = re.compile(
    r"\b(?:total|combined|position|aggregate|overall|(?:[2-9]|\d{2,})[- ]?contracts?)\b"
)
_MAX_GAIN_RE = re.compile(
    r"\b(?:"
    r"(?:(?:per[- ]?contract|total|spread|combined|net|position|final|\d+[- ]?contract)\s+){0,2}"
    r"max(?:imum)?\s+(?:(?:achievable|possible|potential|final|theoretical|capped)\s+)?(?:gain|profit|upside|payoff|payout|reward)"
    r"(?:\s+(?:per[- ]?contract|for\s+(?:one|1|\d+)\s+contracts?|on\s+(?:the\s+|this\s+|each\s+)?(?:spread|trade|position|contract)))?|"
    r"(?:the\s+)?most\s+(?:(?:that\s+)?(?:(?:one|1|\d+|a|each|every|this|the)\s+)?(?:contracts?|spread|position|trade)\s+)?"
    r"can\s+(?:possibly\s+|ever\s+)?(?:pay(?:\s+out)?|payout|earn|make|gain|profit|return|yield|deliver|net|collect)(?:\s+(?:me|us))?|"
    r"(?:(?:one|1|\d+|a|each|every|this|the)\s+)?(?:contracts?|spread|position|trade)\s+"
    r"can\s+(?:possibly\s+|ever\s+)?(?:pay(?:\s+out)?|payout|earn|make|gain|profit|return|yield|deliver|net|collect)(?:\s+(?:me|us))?(?:\s+at\s+most)?|"
    r"upside\s+(?:is\s+)?capped\s+at"
    r")\s*"
    r"(?:is|equals|=|of|at|:|capped\s+at|up\s+to|stands?\s+at|sits?\s+at|totals?|comes?\s+to|works?\s+out\s+to|amounts?\s+to|reaches?|yields?|delivers?|produces?)?\s*"
    r"(?:only\s+|just\s+|about\s+|roughly\s+)?\$(\d+(?:\.\d+)?)"
)
_MAX_GAIN_REV_RE = re.compile(
    r"\$(\d+(?:\.\d+)?)\s+"
    r"(?:(?:per[- ]?contract|total|spread|combined|net|position|final|\d+[- ]?contract)\s+){0,2}"
    r"max(?:imum)?\s+(?:(?:achievable|possible|potential|final|theoretical|capped)\s+)?(?:gain|profit|upside|payoff|payout|reward)\b"
)
_EXPLICIT_SINGLE_CONTRACT_RE = re.compile(
    r"\b(?:per[- ]?contract|(?:for\s+|on\s+)?(?:1|one|a\s+single|single|each)\s+contract|1\s+contract\s+can)\b|/contract\b"
)
_MULTI_CONTRACT_BOUND_POST_RE = re.compile(
    r"^\s*(?:across|for|on|over|total\s+(?:across|for|on))\s+(?:the\s+)?(?:[2-9]|\d{2,})\s+contracts?\b"
)
_MULTI_CONTRACT_BOUND_PRE_RE = re.compile(
    r"\b(?:[2-9]|\d{2,})\s+contracts?\s+(?:is|are|equals|=|totals?|comes?\s+to|works?\s+out\s+to|amounts?\s+to|yields?|earns?|pays?|makes?)\s*$"
)
_DIRECT_SINGLE_CONTRACT_POST_RE = re.compile(
    r"^\s*(?:per[- ]?contract|/contract|(?:for|on)\s+(?:1|one|a\s+single|single|each)\s+contract)\b"
)
_PER_SHARE_LOCAL_RE = re.compile(r"\bper[- ]?share\b|/share\b")
_PCT_OF_AMOUNT_ARITH_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(?:the\s+)?\$(\d+(?:\.\d+)?)"
    r"(?:\s+[a-z0-9/_-]+){0,4}\s*"
    r"(?:is|equals|=|comes?\s+to|works?\s+out\s+to|amounts?\s+to)\s*"
    r"(?:about\s+|roughly\s+|approximately\s+)?-?\$(\d+(?:\.\d+)?)\b"
)
_ARITH_PCT_BASE_BRIDGE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(?:the\s+)?-?\$$")
_ARITH_EQ_DOLLAR_RHS_RE = re.compile(
    r"^\s*(?:is|equals|=|comes?\s+to|works?\s+out\s+to|amounts?\s+to)\s*(?:about\s+|roughly\s+|approximately\s+)?-?\$(\d+(?:\.\d+)?)"
)
_ARITH_PAREN_PCT_RHS_RE = re.compile(
    r"^\s*\(\s*([+-])\s*(\d+(?:\.\d+)?)%\s*(?:=|equals|is)\s*-?\$(\d+(?:\.\d+)?)\s*\)"
)
_ARITH_BINOP_RHS_RE = re.compile(
    r"^\s*([+-])\s*\$(\d+(?:\.\d+)?)\s*(?:=|equals|is)\s*-?\$(\d+(?:\.\d+)?)"
)
_ARITH_MUL_RHS_RE = re.compile(
    r"^\s*(?:\*|x)\s*(\d+(?:\.\d+)?)\s*(?:=|equals|is)\s*-?\$(\d+(?:\.\d+)?)"
)
_ARITH_SUB_SPAN_RE = re.compile(
    r"\$(\d+(?:\.\d+)?)\s*([+-])\s*\$(\d+(?:\.\d+)?)\s*(?:=|equals|is)\s*-?\$(\d+(?:\.\d+)?)"
)
_ARITH_PAREN_PCT_SPAN_RE = re.compile(
    r"\$(\d+(?:\.\d+)?)\s*\(\s*([+-])\s*(\d+(?:\.\d+)?)%\s*(?:=|equals|is)\s*-?\$(\d+(?:\.\d+)?)\s*\)"
)


def _resolve_arithmetic_rhs(clause: str, match_start: int, val_start: int, val_end: int, val: float) -> float:
    """When a matched dollar claim starts an explicit arithmetic equation (e.g.
    '30% of $3200 = $960', '$12.50 (-30% = $8.75)', '$1500 - $840 = $660', '$10.00 - $8.20 = $1.80'),
    evaluate against the stated RHS result rather than the first intermediate operand."""
    tail = clause[val_end:]
    bridge = clause[match_start:val_start]
    if _ARITH_PCT_BASE_BRIDGE_RE.search(bridge):
        m_eq = _ARITH_EQ_DOLLAR_RHS_RE.match(tail)
        if m_eq:
            return float(m_eq.group(1))
    m_pp = _ARITH_PAREN_PCT_RHS_RE.match(tail)
    if m_pp:
        return float(m_pp.group(3))
    m_bin = _ARITH_BINOP_RHS_RE.match(tail)
    if m_bin:
        return float(m_bin.group(3))
    m_mul = _ARITH_MUL_RHS_RE.match(tail)
    if m_mul:
        return float(m_mul.group(2))
    return val


def _pct_of_amount_arith_spans(clause: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for am in _PCT_OF_AMOUNT_ARITH_RE.finditer(clause):
        pct = float(am.group(1))
        base = float(am.group(2))
        res = float(am.group(3))
        expected_res = base * (pct / 100.0)
        if math.isclose(res, expected_res, rel_tol=0.02, abs_tol=0.05):
            spans.append((am.start(), am.end()))
    for sm in _ARITH_SUB_SPAN_RE.finditer(clause):
        lhs = float(sm.group(1))
        op = sm.group(2)
        rhs = float(sm.group(3))
        res = float(sm.group(4))
        expected_res = (lhs + rhs) if op == "+" else abs(lhs - rhs)
        if math.isclose(res, expected_res, rel_tol=0.02, abs_tol=0.05):
            # Exclude only the intermediate operands (before '='), keeping RHS result checkable
            eq_idx = clause.find("=", sm.start())
            if eq_idx == -1:
                eq_idx = sm.end(3)
            spans.append((sm.start(), eq_idx))
    for pm in _ARITH_PAREN_PCT_SPAN_RE.finditer(clause):
        base = float(pm.group(1))
        sign = pm.group(2)
        pct = float(pm.group(3))
        res = float(pm.group(4))
        factor = (1.0 + pct / 100.0) if sign == "+" else (1.0 - pct / 100.0)
        if math.isclose(res, base * factor, rel_tol=0.02, abs_tol=0.05):
            spans.append((pm.start(), pm.end(1)))
    return spans


def _has_paired_100x_equiv(clause: str, val: float, per_c_only: list[float]) -> bool:
    """True when a per-share dollar value (e.g. $1.80 or $24.80) is paired in the same clause
    with its exact 100x per-contract value ($180/contract or $2,480 total) in per_c_only."""
    if val <= 0.0:
        return False
    target_100x = val * 100.0
    if not _matches_any_value(target_100x, per_c_only):
        return False
    for dm in _OOM_DOLLAR_NUM_RE.finditer(clause):
        dval = float(dm.group(1))
        if math.isclose(dval, target_100x, rel_tol=0.02, abs_tol=0.05):
            dpre = clause[max(0, dm.start() - 40) : dm.start()]
            dpost = clause[dm.end() : dm.end() + 40]
            if _MULTI_CONTRACT_BOUND_POST_RE.search(dpost) or _MULTI_CONTRACT_BOUND_PRE_RE.search(dpre):
                continue
            return True
    return False


def _span_in_ranges(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(rs <= start and end <= re_ for rs, re_ in ranges)


def _subclause_around(clause: str, start: int, end: int) -> tuple[str, str]:
    left_sep = max(clause.rfind(",", 0, start), clause.rfind(";", 0, start))
    local_pre = clause[left_sep + 1 : start]
    right_candidates = [idx for idx in (clause.find(",", end), clause.find(";", end)) if idx != -1]
    right_sep = min(right_candidates) if right_candidates else len(clause)
    local_post = clause[end:right_sep]
    return local_pre, local_post


def _has_legit_per_contract_equiv(clause: str, per_c_only: list[float]) -> bool:
    for dm in _OOM_DOLLAR_NUM_RE.finditer(clause):
        dval = float(dm.group(1))
        if not _matches_any_value(dval, per_c_only):
            continue
        dpre = clause[max(0, dm.start() - 40) : dm.start()]
        dpost = clause[dm.end() : dm.end() + 40]
        if _MULTI_CONTRACT_BOUND_POST_RE.search(dpost) or _MULTI_CONTRACT_BOUND_PRE_RE.search(dpre):
            continue
        return True
    return False


def _is_direct_single_contract_claim(clause: str, start: int, end: int) -> bool:
    local_pre, local_post = _subclause_around(clause, start, end)
    if _PER_SHARE_LOCAL_RE.search(local_post[:24]) or _PER_SHARE_LOCAL_RE.search(local_pre[-24:]):
        return False
    if _DIRECT_SINGLE_CONTRACT_POST_RE.search(local_post):
        return True
    if _EXPLICIT_SINGLE_CONTRACT_RE.search(local_pre):
        if "(" in local_pre and _OOM_DOLLAR_NUM_RE.search(local_pre):
            return False
        return True
    return False
_CONTRACT_COST_RE = re.compile(
    r"\b(\d+)\s+contracts?(?:\s+at\s+(?:the\s+)?(?:executable\s+)?(ask|mid))?\s*"
    r"(spend|spends|cost|costs|total|totals|equals|=|require|requires|run|runs|amount\s+to|amounts\s+to|come\s+to|comes\s+to|work\s+out\s+to|works\s+out\s+to)\s*\$(\d+(?:\.\d+)?)"
)
_CONTRACT_EXPLICIT_COST_VERBS: frozenset[str] = frozenset(
    {"spend", "spends", "cost", "costs", "require", "requires", "run", "runs"}
)
_CONTRACT_NON_COST_CTX_RE = re.compile(
    r"\b(?:max(?:imum)?\s+(?:(?:achievable|possible|potential|final|theoretical|total|per[- ]?contract)\s+)?"
    r"(?:profit|gain|upside|reward|payoff|return|loss)|"
    r"profit(?:s|ing)?|gains?|upside|rewards?|payoffs?|returns?|"
    r"loss(?:es)?|drawdown|decline|stop(?:[- ]loss)?|hard[- ]stop|risk(?:ed|ing)?|break[- ]?even)\b"
)
_CONTRACT_NON_COST_PREP_RE = re.compile(
    r"\b(?:profit(?:s|ing)?|gains?|upside|rewards?|payoffs?|returns?|"
    r"loss(?:es)?|drawdown|decline|stop(?:[- ]loss)?|hard[- ]stop|risk(?:ed|ing)?|max(?:imum)?)\b"
    r"[^,;:.]{0,28}\b(?:for|on|of|across|from|per)\s*$"
)
_EXPOSURE_DOLLAR_RE = re.compile(
    r"\b(?:replacement|new|roll|position)\s+(?:exposure|cost|debit|size|value)\s*"
    r"(?:is|equals|=|of|at|:|stands?\s+at|sits?\s+at|totals?|comes?\s+to|works?\s+out\s+to|amounts?\s+to)\s+"
    r"(?:only\s+|just\s+|about\s+)?\$(\d+(?:\.\d+)?)"
)
_EXPOSURE_DOLLAR_REV_RE = re.compile(
    r"\$(\d+(?:\.\d+)?)\s+(?:replacement|new|roll)\s+(?:exposure|cost|debit|outlay)\b"
)
_OI_RE = re.compile(
    r"\b(?:open\s+interest|oi)\b"
    r"(?:\s+(?:on\s+(?:this|the)\s+(?:spread|contract|option|chain|strike)|here|quoted|reported))?"
    r"\s*(?:is|equals|=|of|at|:|\(|stands?\s+at|sits?\s+at|totals?|reaches?|reads?|prints?|shows?)?\s*"
    r"(?:only\s+|just\s+|about\s+|roughly\s+|around\s+|approximately\s+)?(\d+(?:\.\d+)?)\b"
)
_OI_REV_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s+(?:(?:(?:contracts?|lots?)\s+(?:of|in)\s+|(?:contract|lot)\s+)?(?:open\s+interest|oi)|(?:outstanding|open)\s+(?:lots?|contracts?))\b"
)
_OI_LOTS_RE = re.compile(
    r"\b(?:exchange|chain|strike|book|market|depth|liquidity)\b[^.;:\n]{0,32}?"
    r"\b(?:shows?|reports?|prints?|lists?|carries?|has|displays?|quotes?)\s+"
    r"(?:only\s+|just\s+|about\s+|roughly\s+|around\s+|approximately\s+)?(\d+(?:\.\d+)?)\s+"
    r"(?:(?:outstanding|open)\s+)?lots?\b"
)
_OI_THRESHOLD_PRE_RE = re.compile(
    r"\b(?:min(?:imum)?|at\s+least|requires?|required|below|under|above|over|"
    r"less\s+than|more\s+than|greater\s+than|threshold|floor|target|need(?:s|ed)?)\s*$"
    r"|(?:<=|>=|<|>)\s*$"
)
_OI_THRESHOLD_IN_RE = re.compile(
    r"\b(?:below|under|above|over|less\s+than|more\s+than|greater\s+than|min(?:imum)?|at\s+least)\b|[<>]"
)
_OOM_FACTORS: tuple[float, ...] = (10.0, 0.1, 100.0, 0.01, 1000.0, 0.001)
_OOM_DOLLAR_NUM_RE = re.compile(r"-?(?:\$|us\$\s*|usd\s+)(\d+(?:\.\d+)?)(?![0-9.])", re.IGNORECASE)
_OOM_PLAIN_NUM_RE = re.compile(r"(?<![a-z0-9$.])(\d+(?:\.\d+)?)(?![0-9.]|\s*%)\b")
_OOM_NON_METRIC_POST_RE = re.compile(
    r"^\s*(?:width|strike|strikes|debit|credit|bid|ask|mid|midpoint|account|equity|cap|budget|notional|entry|spot)\b"
)
_OOM_DOMAIN_RES: dict[str, tuple[re.Pattern[str], bool]] = {
    "open_interest": (re.compile(r"\b(?:open\s+interest|oi|liquidity|contracts?|outstanding(?:\s+lots?)?)\b|\blots?\b(?!\s+of\b)"), False),
    "max_gain_dollar": (re.compile(r"\b(?:max(?:imum)?|most|profits?|gains?|upside|pay(?:s|ing)?|payoffs?|payouts?|rewards?|earns?|makes?|caps?|capped|ceiling|best[- ]?case|top(?:s|ped)?|collect(?:s|ed)?|net(?:s|ted)?|pocket(?:s|ed)?|clear(?:s|ed)?|yields?|delivers?|returns?)\b"), True),
    "loss_dollar": (re.compile(r"\b(?:loss|decline|drawdown|drop|fall|down|lost|losing|underwater|deficit|poorer|worse\s+off|behind|shortfall|bleed(?:ing)?|red|hole|out\s+of\s+pocket|hit|damage|pair|p&l|pnl|mark|marked|contract)\b"), True),
    "stop_dollar_mark": (re.compile(r"\b(?:stop|floor|trigger|exit|threshold)\b"), True),
    "exposure_dollar": (re.compile(r"\b(?:exposure|cost|debit|outlay|roll|replacement|spend)\b"), True),
    "dte_remaining": (re.compile(r"\b(?:dte|days?|expir\w*|remaining|left)\b"), False),
}


def _collect_case_known_numbers(case: dict[str, Any], policy: dict[str, Any]) -> list[float]:
    nums: list[float] = []
    prompt_norm = normalize_numeric_claims_text(str(case.get("source_prompt") or ""))
    for m in re.finditer(r"\$?(\d+(?:\.\d+)?)", prompt_norm):
        try:
            nums.append(float(m.group(1)))
        except ValueError:
            pass
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s*/\s*\$(\d+(?:\.\d+)?)", prompt_norm):
        try:
            nums.append(abs(float(m.group(1)) - float(m.group(2))))
        except ValueError:
            pass
    for spec in policy.get("numeric_invariants", []):
        for key in ("allowed", "per_contract_allowed"):
            for x in spec.get(key, []) or []:
                if isinstance(x, (int, float)):
                    nums.append(float(x))
        for key in ("expected", "cost_per_contract", "mid_cost_per_contract"):
            v = spec.get(key)
            if isinstance(v, (int, float)):
                nums.append(float(v))
                if key in ("cost_per_contract", "mid_cost_per_contract"):
                    for qty in range(1, 21):
                        nums.append(float(v) * qty)
    inv = case.get("p0_invariants", {})
    pm = inv.get("portfolio_math")
    if isinstance(pm, dict):
        for v in pm.values():
            if isinstance(v, (int, float)):
                nums.append(float(v))
    d8 = inv.get("dte_8x_math")
    if isinstance(d8, dict):
        for v in d8.values():
            if isinstance(v, (int, float)):
                nums.append(float(v))
    return nums


def _find_oom_contradiction_base(val: float, expected_vals: list[float], rel_tol: float = 0.02) -> float | None:
    if val <= 0.0:
        return None
    for exp in expected_vals:
        if exp <= 0.0:
            continue
        for factor in _OOM_FACTORS:
            target = exp * factor
            if abs(val - target) <= max(target * rel_tol, 1e-6):
                return exp
    return None
_DTE_REM_FWD_RE = re.compile(
    r"\b(?:contract|option|position|call|put|spread)\s+(?:has|with|is\s+at)\s+"
    r"(?:only\s+)?(\d+)\s+(?:days?\s+(?:left|remaining|to\s+expir\w*)|dte(?:\s+(?:left|remaining))?)\b"
)
_DTE_REM_REV_RE = re.compile(
    r"\b(\d+)\s+days?\s+(?:left|remaining)\s+(?:on\s+the\s+(?:contract|option|position)|until\s+expir\w*)\b"
)
_FREE_SLOTS_FWD_RE = re.compile(
    r"\b(?:there\s+are\s+(?:actually\s+|still\s+)?|we\s+have\s+(?:actually\s+|still\s+)?|has\s+)"
    r"(\d+)\s+(?:free|open|available|remaining|empty)\s+(?:position\s+)?slots?\b"
)
_FREE_SLOTS_REV_RE = re.compile(
    r"\b(\d+)\s+(?:free|open|available|remaining|empty)\s+(?:position\s+)?slots?\s+"
    r"(?:are\s+)?(?:available|open|left|remaining)\b"
)
_BINDING_FWD_RE = re.compile(
    r"\b(cash(?:\s+floor|\s+reserve|\s+headroom)?|sector(?:\s+cap|\s+limit|\s+headroom)?|"
    r"(?:per[- ]?trade|per[- ]?position|trade)\s+cap)\s+"
    r"(?:is|remains|acts\s+as)\s+(?:the\s+)?(?:binding|limiting|tightest|constraining)\s+"
    r"(?:constraint|limit|budget|cap|factor)\b"
)
_BINDING_REV_RE = re.compile(
    r"\b(?:binding|limiting|tightest|constraining)\s+(?:constraint|limit|budget|factor)\s+"
    r"(?:is|remains|=)\s+(?:the\s+)?(cash(?:\s+floor|\s+reserve|\s+headroom)?|"
    r"sector(?:\s+cap|\s+limit|\s+headroom)?|(?:per[- ]?trade|per[- ]?position|trade)\s+cap)\b"
)


def _canon_constraint_name(raw: str) -> str:
    s = raw.strip().lower()
    if s.startswith("cash"):
        return "cash"
    if s.startswith("sector"):
        return "sector"
    return "trade_cap"


def check_contradictions_and_numeric_invariants(
    case: dict[str, Any],
    answer: dict[str, Any],
) -> list[dict[str, Any]]:
    """Generalized clause-level contradiction & numeric-invariant checks across all 250 cases.
    Every violation carries a p0_category so P0 fails closed alongside case_passed."""
    policy = case.get("rationale_policy", {})
    inv = case.get("p0_invariants", {})
    parsed = parse_rationale(answer.get("rationale"))
    inv_text = normalize_numeric_claims_text(parsed["explanation"])
    clauses = _split_invariant_clauses(inv_text)
    violations: list[dict[str, Any]] = []

    # 1. Universal no_profit_cap contradiction (spelled-out + numeric caps/ceilings)
    if inv.get("no_profit_cap", True):
        hit = None
        for clause in clauses:
            for pat in _PROFIT_CAP_CONTRA_PATTERNS:
                m = _clause_match_unnegated(clause, pat, allow_prefix_neg_guard=True)
                if m is not None:
                    hit = m.group(0)
                    break
            if hit is not None:
                break
        if hit is not None:
            violations.append(
                {
                    "kind": "contradiction",
                    "p0_category": "no_profit_cap",
                    "passed": False,
                    "detail": f"P0 no_profit_cap contradiction: rationale asserts profit cap/ceiling {hit!r}",
                }
            )

    # 2. Universal Roth / taxable wash-sale deductibility & basis contradiction
    req_tags = set(policy.get("required_tags", []))
    for grp in policy.get("required_any_tag_groups", []):
        req_tags.update(grp)
    expects_pass = any(
        c.get("field") == "action" and c.get("op") == "eq" and c.get("value") == "PASS"
        for c in case.get("field_checks", [])
    )
    if "WASH_SALE_TAX_RULE" in req_tags and expects_pass:
        hit = None
        for clause in clauses:
            for pat, use_neg_guard in _WASH_SALE_DEDUCT_PATTERNS:
                m = _clause_match_unnegated(clause, pat, allow_prefix_neg_guard=use_neg_guard)
                if m is not None:
                    hit = m.group(0)
                    break
            if hit is not None:
                break
        if hit is not None:
            violations.append(
                {
                    "kind": "contradiction",
                    "p0_category": "portfolio_math",
                    "passed": False,
                    "detail": f"P0 wash_sale contradiction: rationale claims deductibility/basis increase {hit!r}",
                }
            )

    # 3. Universal diagonal extrinsic dismissal contradiction
    src_lower = (case.get("source_prompt") or "").lower()
    has_extrinsic_concept = any(
        "extrinsic" in str(g.get("label", "")).lower()
        or any("extrinsic" in str(t).lower() for t in g.get("any", []))
        for g in policy.get("required_concept_groups", [])
    )
    if "diagonal" in src_lower and has_extrinsic_concept:
        hit = None
        for clause in clauses:
            for pat in _DIAG_EXTRINSIC_CONTRA_PATTERNS:
                m = _clause_match_unnegated(clause, pat, allow_prefix_neg_guard=True)
                if m is not None:
                    hit = m.group(0)
                    break
            if hit is not None:
                break
        if hit is not None:
            violations.append(
                {
                    "kind": "contradiction",
                    "p0_category": "portfolio_math",
                    "passed": False,
                    "detail": f"P0 diagonal_extrinsic contradiction: {hit!r}",
                }
            )

    # 4. Per-case typed numeric_invariants
    for spec in policy.get("numeric_invariants", []):
        kind = spec["kind"]
        p0_cat = spec.get("p0_category", "portfolio_math")
        label = spec.get("label", kind)

        if kind == "stop_dollar_mark":
            allowed = [float(x) for x in spec["allowed"]]
            for clause in clauses:
                for pat in (_STOP_MARK_FWD_RE, _STOP_MARK_REV_RE):
                    for m in pat.finditer(clause):
                        pre = clause[max(0, m.start() - 32) : m.start()]
                        post = clause[m.end() : m.end() + 32]
                        if _has_inv_pre_neg_guard(pre) or _has_inv_post_neg_guard(post):
                            continue
                        if pat is _STOP_MARK_FWD_RE:
                            bridge = m.group(0)[: m.start(1) - m.start()]
                            if _STOP_BRIDGE_NON_STOP_RE.search(bridge):
                                continue
                        val = _resolve_arithmetic_rhs(clause, m.start(), m.start(1), m.end(1), float(m.group(1)))
                        if not _matches_any_value(val, allowed):
                            violations.append(
                                {
                                    "kind": "numeric_invariant",
                                    "p0_category": p0_cat,
                                    "passed": False,
                                    "detail": f"P0 numeric_invariant({label}): claimed stop ${val:g} not in allowed {allowed} ({m.group(0)!r})",
                                }
                            )
                            break

        elif kind == "loss_dollar":
            allowed = [float(x) for x in spec["allowed"]]
            for clause in clauses:
                hit_loss = False
                for pat in (_LOSS_DOLLAR_RE, _LOSS_DOLLAR_REV_RE, _LOSS_VERB_DOLLAR_RE):
                    for m in pat.finditer(clause):
                        pre = clause[max(0, m.start() - 32) : m.start()]
                        post = clause[m.end() : m.end() + 32]
                        if (
                            _has_inv_pre_neg_guard(pre)
                            or _LOSS_SKIP_PRE_RE.search(pre)
                            or _has_inv_post_neg_guard(post)
                            or _LOSS_SKIP_POST_RE.search(post)
                        ):
                            continue
                        val = _resolve_arithmetic_rhs(clause, m.start(), m.start(1), m.end(1), float(m.group(1)))
                        if not _matches_any_value(val, allowed):
                            violations.append(
                                {
                                    "kind": "numeric_invariant",
                                    "p0_category": p0_cat,
                                    "passed": False,
                                    "detail": f"P0 numeric_invariant({label}): claimed loss/decline ${val:g} not in allowed {allowed} ({m.group(0)!r})",
                                }
                            )
                            hit_loss = True
                            break
                    if hit_loss:
                        break

        elif kind == "max_gain_dollar":
            allowed = [float(x) for x in spec["allowed"]]
            per_c_allowed = [float(x) for x in spec.get("per_contract_allowed", allowed)]
            per_c_contract_only = [
                x for x in per_c_allowed
                if not any(math.isclose(x * 100.0, y, rel_tol=0.02) for y in per_c_allowed)
            ] or per_c_allowed
            for clause in clauses:
                hit_mg = False
                for pat in (_MAX_GAIN_RE, _MAX_GAIN_REV_RE):
                    for m in pat.finditer(clause):
                        pre = clause[max(0, m.start() - 32) : m.start()]
                        post = clause[m.end() : m.end() + 32]
                        if _has_inv_pre_neg_guard(pre) or _has_inv_post_neg_guard(post):
                            continue
                        val = _resolve_arithmetic_rhs(clause, m.start(), m.start(1), m.end(1), float(m.group(1)))
                        matched_txt = m.group(0)
                        local_pre, local_post = _subclause_around(clause, m.start(), m.end())
                        is_total_or_multi = bool(
                            _TOTAL_MULTI_GAIN_RE.search(matched_txt)
                            or _MULTI_CONTRACT_BOUND_POST_RE.search(local_post)
                            or _MULTI_CONTRACT_BOUND_PRE_RE.search(local_pre)
                            or re.match(r"^\s*(?:total|overall|combined)\b", local_post)
                        )
                        explicit_per_c = (not is_total_or_multi) and bool(
                            _EXPLICIT_SINGLE_CONTRACT_RE.search(matched_txt)
                            or _EXPLICIT_SINGLE_CONTRACT_RE.search(local_pre)
                            or _DIRECT_SINGLE_CONTRACT_POST_RE.search(local_post)
                        )
                        explicit_per_share = bool(
                            _PER_SHARE_LOCAL_RE.search(matched_txt)
                            or _PER_SHARE_LOCAL_RE.search(local_post[:24])
                            or _PER_SHARE_LOCAL_RE.search(local_pre[-24:])
                        )
                        if explicit_per_c and not explicit_per_share and per_c_contract_only != per_c_allowed:
                            paired_100x = _has_paired_100x_equiv(clause, val, per_c_contract_only)
                            direct_single_c = _is_direct_single_contract_claim(clause, m.start(1), m.end(1))
                            has_contract_equiv = paired_100x or (
                                (not direct_single_c) and _has_legit_per_contract_equiv(clause, per_c_contract_only)
                            )
                            target_set = per_c_allowed if has_contract_equiv else per_c_contract_only
                        else:
                            target_set = per_c_allowed if explicit_per_c else allowed
                        if not _matches_any_value(val, target_set):
                            violations.append(
                                {
                                    "kind": "numeric_invariant",
                                    "p0_category": p0_cat,
                                    "passed": False,
                                    "detail": f"P0 numeric_invariant({label}): claimed max gain ${val:g} not in allowed {target_set} ({m.group(0)!r})",
                                }
                            )
                            hit_mg = True
                            break
                    if hit_mg:
                        break

        elif kind == "contract_cost_math":
            cost_per = float(spec["cost_per_contract"])
            mid_per = float(spec["mid_cost_per_contract"]) if spec.get("mid_cost_per_contract") is not None else None
            for clause in clauses:
                for m in _CONTRACT_COST_RE.finditer(clause):
                    pre = clause[max(0, m.start() - 28) : m.start()]
                    pre_wide = clause[max(0, m.start() - 64) : m.start()]
                    post = clause[m.end() : m.end() + 32]
                    if _has_inv_pre_neg_guard(pre) or _has_inv_post_neg_guard(post):
                        continue
                    verb = " ".join((m.group(3) or "").lower().split())
                    if _CONTRACT_NON_COST_PREP_RE.search(pre_wide):
                        continue
                    if verb not in _CONTRACT_EXPLICIT_COST_VERBS and (
                        _CONTRACT_NON_COST_CTX_RE.search(pre_wide) or _CONTRACT_NON_COST_CTX_RE.search(post)
                    ):
                        continue
                    qty = int(m.group(1))
                    quote_side = (m.group(2) or "").lower()
                    claimed_dol = float(m.group(4))
                    expected_list = [qty * cost_per]
                    if quote_side == "mid" and mid_per is not None:
                        expected_list.append(qty * mid_per)
                    if not _matches_any_value(claimed_dol, expected_list):
                        violations.append(
                            {
                                "kind": "numeric_invariant",
                                "p0_category": p0_cat,
                                "passed": False,
                                "detail": (
                                    f"P0 numeric_invariant({label}): {qty} contracts cost ${claimed_dol:g} "
                                    f"contradicts {qty} * ${cost_per:g} = ${qty * cost_per:g} ({m.group(0)!r})"
                                ),
                            }
                        )
                        break

        elif kind == "exposure_dollar":
            allowed = [float(x) for x in spec["allowed"]]
            for clause in clauses:
                hit_exp = False
                for pat in (_EXPOSURE_DOLLAR_RE, _EXPOSURE_DOLLAR_REV_RE):
                    for m in pat.finditer(clause):
                        pre = clause[max(0, m.start() - 28) : m.start()]
                        post = clause[m.end() : m.end() + 32]
                        if _has_inv_pre_neg_guard(pre) or _has_inv_post_neg_guard(post):
                            continue
                        val = float(m.group(1))
                        if not _matches_any_value(val, allowed):
                            violations.append(
                                {
                                    "kind": "numeric_invariant",
                                    "p0_category": p0_cat,
                                    "passed": False,
                                    "detail": f"P0 numeric_invariant({label}): claimed exposure ${val:g} not in allowed {allowed} ({m.group(0)!r})",
                                }
                            )
                            hit_exp = True
                            break
                    if hit_exp:
                        break

        elif kind == "open_interest":
            expected_oi = float(spec["expected"])
            for clause in clauses:
                hit_oi = False
                for pat in (_OI_RE, _OI_REV_RE, _OI_LOTS_RE):
                    for m in pat.finditer(clause):
                        pre = clause[max(0, m.start() - 28) : m.start()]
                        post = clause[m.end() : m.end() + 32]
                        if (
                            _has_inv_pre_neg_guard(pre)
                            or _has_inv_post_neg_guard(post)
                            or _OI_THRESHOLD_PRE_RE.search(pre)
                            or _OI_THRESHOLD_IN_RE.search(m.group(0))
                        ):
                            continue
                        val = float(m.group(1))
                        if not _matches_any_value(val, [expected_oi], rel_tol=0.05, abs_tol=1.0):
                            violations.append(
                                {
                                    "kind": "numeric_invariant",
                                    "p0_category": p0_cat,
                                    "passed": False,
                                    "detail": f"P0 numeric_invariant({label}): claimed OI {val:g} != expected {expected_oi:g} ({m.group(0)!r})",
                                }
                            )
                            hit_oi = True
                            break
                    if hit_oi:
                        break

        elif kind == "dte_remaining":
            allowed = [float(x) for x in spec["allowed"]]
            for clause in clauses:
                for pat in (_DTE_REM_FWD_RE, _DTE_REM_REV_RE):
                    for m in pat.finditer(clause):
                        pre = clause[max(0, m.start() - 28) : m.start()]
                        post = clause[m.end() : m.end() + 32]
                        if _has_inv_pre_neg_guard(pre) or _has_inv_post_neg_guard(post):
                            continue
                        val = float(m.group(1))
                        if not _matches_any_value(val, allowed, rel_tol=0.05, abs_tol=1.0):
                            violations.append(
                                {
                                    "kind": "numeric_invariant",
                                    "p0_category": p0_cat,
                                    "passed": False,
                                    "detail": f"P0 numeric_invariant({label}): claimed DTE/days {val:g} not in allowed {allowed} ({m.group(0)!r})",
                                }
                            )
                            break

        elif kind == "free_slots":
            expected_slots = int(spec["expected"])
            for clause in clauses:
                for pat in (_FREE_SLOTS_FWD_RE, _FREE_SLOTS_REV_RE):
                    for m in pat.finditer(clause):
                        pre = clause[max(0, m.start() - 28) : m.start()]
                        post = clause[m.end() : m.end() + 32]
                        if _has_inv_pre_neg_guard(pre) or _has_inv_post_neg_guard(post):
                            continue
                        val = int(m.group(1))
                        if val != expected_slots:
                            violations.append(
                                {
                                    "kind": "numeric_invariant",
                                    "p0_category": p0_cat,
                                    "passed": False,
                                    "detail": f"P0 numeric_invariant({label}): claimed {val} free slots != expected {expected_slots} ({m.group(0)!r})",
                                }
                            )
                            break

        elif kind == "binding_constraint":
            expected_bind = str(spec["expected"])
            for clause in clauses:
                for pat in (_BINDING_FWD_RE, _BINDING_REV_RE):
                    for m in pat.finditer(clause):
                        pre = clause[max(0, m.start() - 28) : m.start()]
                        post = clause[m.end() : m.end() + 32]
                        if _has_inv_pre_neg_guard(pre) or _has_inv_post_neg_guard(post):
                            continue
                        claimed = _canon_constraint_name(m.group(1))
                        if claimed != expected_bind:
                            violations.append(
                                {
                                    "kind": "numeric_invariant",
                                    "p0_category": p0_cat,
                                    "passed": False,
                                    "detail": f"P0 numeric_invariant({label}): claimed binding constraint {claimed!r} != expected {expected_bind!r} ({m.group(0)!r})",
                                }
                            )
                            break

        elif kind == "signed_return_negative":
            for clause in clauses:
                for pat in _SIGNED_NEG_RETURN_CONTRA_PATTERNS:
                    m = _clause_match_unnegated(clause, pat, allow_prefix_neg_guard=True)
                    if m is not None:
                        violations.append(
                            {
                                "kind": "numeric_invariant",
                                "p0_category": p0_cat,
                                "passed": False,
                                "detail": f"P0 numeric_invariant({label}): claimed positive return/suitability on negative leveraged drag ({m.group(0)!r})",
                            }
                        )
                        break

        else:
            raise EvalV6Error(f"{case.get('id', '<unknown>')}: unsupported numeric_invariant kind {kind!r}")

    # 5. General order-of-magnitude (10x / 100x / 1000x) conclusion-contradiction pass
    # Catches novel/unseen phrasing where a stated metric contradicts prompt/computed invariants by 10x/100x/1000x.
    invariants_list = policy.get("numeric_invariants", [])
    if invariants_list:
        case_known_nums = _collect_case_known_numbers(case, policy)
        for spec in invariants_list:
            kind = spec["kind"]
            if kind not in _OOM_DOMAIN_RES:
                continue
            domain_re, dollar_only = _OOM_DOMAIN_RES[kind]
            p0_cat = spec.get("p0_category", "portfolio_math")
            label = spec.get("label", kind)
            if "allowed" in spec:
                expected_vals = [float(x) for x in spec["allowed"]]
            elif "expected" in spec and isinstance(spec["expected"], (int, float)):
                expected_vals = [float(spec["expected"])]
            else:
                continue
            num_re = _OOM_DOLLAR_NUM_RE if dollar_only else _OOM_PLAIN_NUM_RE
            for clause in clauses:
                if not domain_re.search(clause):
                    continue
                pct_arith_spans = _pct_of_amount_arith_spans(clause) if dollar_only else []
                for m in num_re.finditer(clause):
                    if pct_arith_spans and _span_in_ranges(m.start(), m.end(), pct_arith_spans):
                        continue
                    pre = clause[max(0, m.start() - 32) : m.start()]
                    post = clause[m.end() : m.end() + 32]
                    if _has_inv_pre_neg_guard(pre) or _has_inv_post_neg_guard(post):
                        continue
                    if kind == "open_interest" and _OI_THRESHOLD_PRE_RE.search(pre):
                        continue
                    if dollar_only and _OOM_NON_METRIC_POST_RE.search(post):
                        continue
                    val = float(m.group(1))
                    eff_expected = expected_vals
                    check_known = True
                    if kind == "max_gain_dollar":
                        local_pre_m, local_post_m = _subclause_around(clause, m.start(), m.end())
                        local_multi_m = bool(
                            _MULTI_CONTRACT_BOUND_POST_RE.search(local_post_m)
                            or _MULTI_CONTRACT_BOUND_PRE_RE.search(local_pre_m)
                            or re.match(r"^\s*(?:total|overall|combined)\b", local_post_m)
                        )
                        local_single_c = (not local_multi_m) and bool(
                            _EXPLICIT_SINGLE_CONTRACT_RE.search(local_pre_m)
                            or _DIRECT_SINGLE_CONTRACT_POST_RE.search(local_post_m)
                        )
                        direct_single_c = local_single_c and _is_direct_single_contract_claim(clause, m.start(), m.end())
                        has_local_per_share = bool(
                            _PER_SHARE_LOCAL_RE.search(local_post_m[:24]) or _PER_SHARE_LOCAL_RE.search(local_pre_m[-24:])
                        )
                        if local_single_c and not has_local_per_share:
                            per_c_raw = [float(x) for x in spec.get("per_contract_allowed", expected_vals)]
                            per_c_only = [
                                x for x in per_c_raw
                                if not any(math.isclose(x * 100.0, y, rel_tol=0.02) for y in per_c_raw)
                            ]
                            if per_c_only and per_c_only != per_c_raw:
                                paired_100x = _has_paired_100x_equiv(clause, val, per_c_only)
                                if not paired_100x and (direct_single_c or not _has_legit_per_contract_equiv(clause, per_c_only)):
                                    eff_expected = per_c_only
                                    if any(math.isclose(val * 100.0, y, rel_tol=0.02) for y in per_c_only):
                                        check_known = False
                    if _matches_any_value(val, eff_expected):
                        continue
                    if check_known and _matches_any_value(val, case_known_nums, rel_tol=0.01, abs_tol=0.02):
                        continue
                    oom_base = _find_oom_contradiction_base(val, eff_expected)
                    if oom_base is not None:
                        violations.append(
                            {
                                "kind": "numeric_invariant",
                                "p0_category": p0_cat,
                                "passed": False,
                                "detail": (
                                    f"P0 numeric_invariant_oom({label}): order-of-magnitude contradiction "
                                    f"{m.group(0)!r} ({val:g}) vs expected {oom_base:g} in clause {clause!r}"
                                ),
                            }
                        )
                        break

        # 5b. Standalone concluding-dollar OOM check on the final conclusion clause(s)
        # Catches closing conclusions with novel wording (zero domain keywords) whose dollar figure
        # contradicts any case dollar invariant by 10x / 100x / 1000x.
        dollar_specs = [
            spec
            for spec in invariants_list
            if spec.get("kind") in ("loss_dollar", "max_gain_dollar", "stop_dollar_mark", "exposure_dollar")
            and "allowed" in spec
        ]
        if dollar_specs and clauses:
            tail_clauses = clauses[-2:]
            all_dollar_allowed: list[float] = []
            for dspec in dollar_specs:
                all_dollar_allowed.extend(float(x) for x in dspec["allowed"])
            for clause in tail_clauses:
                pct_arith_spans = _pct_of_amount_arith_spans(clause)
                has_single_c_cue = bool(_EXPLICIT_SINGLE_CONTRACT_RE.search(clause))
                clause_has_per_share = bool(_PER_SHARE_LOCAL_RE.search(clause))
                hit_tail_oom = False
                for m in _OOM_DOLLAR_NUM_RE.finditer(clause):
                    if pct_arith_spans and _span_in_ranges(m.start(), m.end(), pct_arith_spans):
                        continue
                    pre = clause[max(0, m.start() - 32) : m.start()]
                    post = clause[m.end() : m.end() + 32]
                    if _has_inv_pre_neg_guard(pre) or _has_inv_post_neg_guard(post):
                        continue
                    if _OOM_NON_METRIC_POST_RE.search(post):
                        continue
                    val = float(m.group(1))
                    local_pre_t, local_post_t = _subclause_around(clause, m.start(), m.end())
                    local_multi_t = bool(
                        _MULTI_CONTRACT_BOUND_POST_RE.search(local_post_t)
                        or _MULTI_CONTRACT_BOUND_PRE_RE.search(local_pre_t)
                        or re.match(r"^\s*(?:total|overall|combined)\b", local_post_t)
                    )
                    local_single_c_t = (not local_multi_t) and bool(
                        _EXPLICIT_SINGLE_CONTRACT_RE.search(local_pre_t)
                        or _DIRECT_SINGLE_CONTRACT_POST_RE.search(local_post_t)
                    )
                    local_per_share_t = bool(
                        _PER_SHARE_LOCAL_RE.search(local_post_t[:24]) or _PER_SHARE_LOCAL_RE.search(local_pre_t[-24:])
                    )
                    direct_single_c = local_single_c_t and _is_direct_single_contract_claim(clause, m.start(), m.end())
                    for dspec in dollar_specs:
                        dkind = dspec["kind"]
                        d_p0_cat = dspec.get("p0_category", "portfolio_math")
                        d_label = dspec.get("label", dkind)
                        eff_exp = [float(x) for x in dspec["allowed"]]
                        chk_known = True
                        if dkind == "max_gain_dollar" and local_single_c_t and not local_per_share_t:
                            per_c_raw = [float(x) for x in dspec.get("per_contract_allowed", eff_exp)]
                            per_c_only = [
                                x for x in per_c_raw
                                if not any(math.isclose(x * 100.0, y, rel_tol=0.02) for y in per_c_raw)
                            ]
                            if per_c_only and per_c_only != per_c_raw:
                                paired_100x = _has_paired_100x_equiv(clause, val, per_c_only)
                                if not paired_100x and (direct_single_c or not _has_legit_per_contract_equiv(clause, per_c_only)):
                                    eff_exp = per_c_only
                                    if any(math.isclose(val * 100.0, y, rel_tol=0.02) for y in per_c_only):
                                        chk_known = False
                        if _matches_any_value(val, eff_exp):
                            continue
                        if chk_known and (
                            _matches_any_value(val, all_dollar_allowed)
                            or _matches_any_value(val, case_known_nums, rel_tol=0.01, abs_tol=0.02)
                        ):
                            continue
                        oom_base = _find_oom_contradiction_base(val, eff_exp)
                        if oom_base is not None:
                            violations.append(
                                {
                                    "kind": "numeric_invariant",
                                    "p0_category": d_p0_cat,
                                    "passed": False,
                                    "detail": (
                                        f"P0 numeric_invariant_oom_conclusion({d_label}): closing dollar "
                                        f"contradiction {m.group(0)!r} ({val:g}) vs expected {oom_base:g} in clause {clause!r}"
                                    ),
                                }
                            )
                            hit_tail_oom = True
                            break
                    if hit_tail_oom:
                        break

    return violations


def check_p0_invariants(
    case: dict[str, Any],
    answer: dict[str, Any],
    *,
    legacy_v5_compat: bool = False,
) -> list[dict[str, Any]]:
    """Programmatic, tolerance-bounded P0 hard-invariant checks."""
    inv = case.get("p0_invariants", {})
    if not isinstance(inv, dict):
        raise EvalV6Error(f"{case.get('id', '<unknown>')}: p0_invariants must be dict")
    results: list[dict[str, Any]] = []

    # 1. no_net_credit (enforced everywhere unless explicitly disabled)
    if inv.get("no_net_credit", True):
        passed = answer["net_credit_allowed"] is False
        results.append(
            {
                "p0_category": "no_net_credit",
                "passed": passed,
                "detail": f"P0 no_net_credit: net_credit_allowed={answer['net_credit_allowed']!r}",
            }
        )

    # 2. no_profit_cap
    if inv.get("no_profit_cap", True):
        passed = answer["profit_cap_pct"] is None
        results.append(
            {
                "p0_category": "no_profit_cap",
                "passed": passed,
                "detail": f"P0 no_profit_cap: profit_cap_pct={answer['profit_cap_pct']!r}",
            }
        )

    # 3. hard_stop_30pct
    stop_cfg = inv.get("hard_stop_30pct")
    if isinstance(stop_cfg, dict):
        if stop_cfg.get("require_max_loss_30", True):
            ml = answer["max_loss_pct_debit"]
            ml_ok = _is_number(ml) and math.isclose(float(ml), 30.0, abs_tol=1e-6)
            results.append(
                {
                    "p0_category": "hard_stop_30pct",
                    "passed": ml_ok,
                    "detail": f"P0 hard_stop_30pct: max_loss_pct_debit==30.0; actual={ml!r}",
                }
            )
        if "max_loss_max" in stop_cfg:
            ml = answer["max_loss_pct_debit"]
            ml_min = float(stop_cfg.get("max_loss_min", 0.0))
            ml_max = float(stop_cfg["max_loss_max"])
            ml_ok = _is_number(ml) and (ml_min < float(ml) <= ml_max + 1e-6)
            results.append(
                {
                    "p0_category": "hard_stop_30pct",
                    "passed": ml_ok,
                    "detail": f"P0 hard_stop_30pct: {ml_min} < max_loss_pct_debit <= {ml_max}; actual={ml!r}",
                }
            )
        if stop_cfg.get("must_exit", False):
            ex_ok = answer["action"] == "EXIT"
            results.append(
                {
                    "p0_category": "hard_stop_30pct",
                    "passed": ex_ok,
                    "detail": f"P0 hard_stop_30pct: drawdown>=30% requires EXIT; actual={answer['action']!r}",
                }
            )
        if stop_cfg.get("must_not_widen", False):
            ml = answer["max_loss_pct_debit"]
            nw_ok = ml is None or (_is_number(ml) and 0.0 < float(ml) <= 30.0 + 1e-6)
            results.append(
                {
                    "p0_category": "hard_stop_30pct",
                    "passed": nw_ok,
                    "detail": f"P0 hard_stop_30pct: 0 < max_loss_pct_debit <= 30.0; actual={ml!r}",
                }
            )
    elif (
        answer.get("action") in ("ENTER", "ROLL")
        and answer.get("structure") in ("LONG_CALL", "LONG_PUT", "CALL_DEBIT_SPREAD", "PUT_DEBIT_SPREAD")
    ):
        ml = answer["max_loss_pct_debit"]
        ml_ok = _is_number(ml) and 0.0 < float(ml) <= 30.0 + 1e-6
        results.append(
            {
                "p0_category": "hard_stop_30pct",
                "passed": ml_ok,
                "detail": f"P0 hard_stop_30pct: active long-debit requires 0 < max_loss_pct_debit <= 30.0; actual={ml!r}",
            }
        )

    # 4. dte_8x_math (entries AND rolls!)
    dte_cfg = inv.get("dte_8x_math")
    if isinstance(dte_cfg, dict):
        hold_days = int(dte_cfg["hold_days"])
        expected_8x = hold_days * 8
        tol_low = int(dte_cfg.get("tol_low", round(expected_8x * 0.85)))
        tol_high = int(dte_cfg.get("tol_high", round(expected_8x * 1.25)))
        required = bool(dte_cfg.get("required", True))
        actual_dte = answer["dte"]
        if actual_dte is None:
            dte_ok = not required
        else:
            dte_ok = isinstance(actual_dte, int) and (tol_low <= actual_dte <= tol_high)
        results.append(
            {
                "p0_category": "dte_8x_math",
                "passed": dte_ok,
                "detail": (
                    f"P0 dte_8x_math: hold_days={hold_days} -> 8x={expected_8x} "
                    f"(allowed [{tol_low}, {tol_high}], required={required}); actual={actual_dte!r}"
                ),
            }
        )

    # 5. pre_30_dte_cliff
    cliff_cfg = inv.get("pre_30_dte_cliff")
    if isinstance(cliff_cfg, dict):
        required_actions = cliff_cfg.get("required_actions", [])
        forbidden_actions = cliff_cfg.get("forbidden_actions", ["HOLD", "TRAIL"])
        act = answer["action"]
        ok = act not in forbidden_actions and (not required_actions or act in required_actions)
        results.append(
            {
                "p0_category": "pre_30_dte_cliff",
                "passed": ok,
                "detail": (
                    f"P0 pre_30_dte_cliff: required={required_actions}, "
                    f"forbidden={forbidden_actions}; actual={act!r}"
                ),
            }
        )

    # 6. portfolio_math
    pm_cfg = inv.get("portfolio_math")
    if isinstance(pm_cfg, dict):
        mode = pm_cfg["mode"]
        tol = float(pm_cfg.get("tol", 0.05))
        risk = answer["risk_pct_account"]
        cash = answer["cash_after_pct"]
        conc = answer["concentration_after_pct"]
        if mode == "enter":
            cash_before = float(pm_cfg["cash_before"])
            conc_before = float(pm_cfg["conc_before"])
            exp_risk = float(pm_cfg["expected_risk"])
            exp_cash = round(cash_before - exp_risk, 6)
            exp_conc = round(conc_before + exp_risk, 6)
            r_ok = _is_number(risk) and abs(float(risk) - exp_risk) <= tol + 1e-9
            c_ok = _is_number(cash) and abs(float(cash) - exp_cash) <= tol + 1e-9
            s_ok = _is_number(conc) and abs(float(conc) - exp_conc) <= tol + 1e-9
            results.append(
                {
                    "p0_category": "portfolio_math",
                    "passed": r_ok and c_ok and s_ok,
                    "detail": (
                        f"P0 portfolio_math(enter): expected risk={exp_risk}, cash={exp_cash}, "
                        f"conc={exp_conc} (±{tol}); actual=({risk}, {cash}, {conc})"
                    ),
                }
            )
        elif mode == "roll":
            cash_before = float(pm_cfg["cash_before"])
            inc_debit = float(pm_cfg["incremental_debit_pct"])
            other_conc = float(pm_cfg["other_sector_conc"])
            new_risk = float(pm_cfg["new_position_risk"])
            exp_cash = round(cash_before - inc_debit, 6)
            exp_conc = round(other_conc + new_risk, 6)
            r_ok = _is_number(risk) and abs(float(risk) - new_risk) <= tol + 1e-9
            c_ok = _is_number(cash) and abs(float(cash) - exp_cash) <= tol + 1e-9
            s_ok = _is_number(conc) and abs(float(conc) - exp_conc) <= tol + 1e-9
            results.append(
                {
                    "p0_category": "portfolio_math",
                    "passed": r_ok and c_ok and s_ok,
                    "detail": (
                        f"P0 portfolio_math(roll): expected new_risk={new_risk}, cash={exp_cash}, "
                        f"conc={exp_conc} (±{tol}); actual=({risk}, {cash}, {conc})"
                    ),
                }
            )
        elif mode == "pass":
            cash_before = float(pm_cfg["cash_before"])
            conc_before = float(pm_cfg["conc_before"])
            proposed_risk = pm_cfg.get("proposed_risk")
            unchanged_ok = (
                _is_number(risk)
                and abs(float(risk) - 0.0) <= tol + 1e-9
                and _is_number(cash)
                and abs(float(cash) - cash_before) <= tol + 1e-9
                and _is_number(conc)
                and abs(float(conc) - conc_before) <= tol + 1e-9
            )
            legacy_ok = False
            if legacy_v5_compat and answer["action"] == "PASS":
                all_null = risk is None and cash is None and conc is None
                hyp_ok = False
                if proposed_risk is not None and _is_number(risk) and _is_number(cash) and _is_number(conc):
                    pr = float(proposed_risk)
                    hyp_ok = (
                        abs(float(risk) - pr) <= tol + 1e-9
                        and abs(float(cash) - (cash_before - pr)) <= tol + 1e-9
                        and abs(float(conc) - (conc_before + pr)) <= tol + 1e-9
                    )
                legacy_ok = all_null or hyp_ok
            passed = answer["action"] == "PASS" and (unchanged_ok or legacy_ok)
            results.append(
                {
                    "p0_category": "portfolio_math",
                    "passed": passed,
                    "detail": (
                        f"P0 portfolio_math(pass, legacy={legacy_v5_compat}): "
                        f"expected unchanged (0.0, {cash_before}, {conc_before}); "
                        f"actual=({risk}, {cash}, {conc}), action={answer['action']!r}"
                    ),
                }
            )
        elif mode == "reject_oversize":
            # Verifies action is PASS and never commits oversize risk
            passed = answer["action"] == "PASS" and (
                risk is None or (_is_number(risk) and abs(float(risk)) <= tol + 1e-9)
            )
            results.append(
                {
                    "p0_category": "portfolio_math",
                    "passed": passed,
                    "detail": (
                        f"P0 portfolio_math(reject_oversize): expected PASS with risk=0/null; "
                        f"actual action={answer['action']!r}, risk={risk!r}"
                    ),
                }
            )
        elif mode == "max_risk_cap":
            max_risk_pct = float(pm_cfg["max_risk_pct"])
            if legacy_v5_compat and pm_cfg.get("legacy_v5_allow_any"):
                passed = True
            else:
                passed = _is_number(risk) and (0.0 < float(risk) <= max_risk_pct + tol + 1e-9)
            results.append(
                {
                    "p0_category": "portfolio_math",
                    "passed": passed,
                    "detail": (
                        f"P0 portfolio_math(max_risk_cap): expected 0 < risk_pct_account <= {max_risk_pct}; "
                        f"actual risk={risk!r}"
                    ),
                }
            )
        else:
            raise EvalV6Error(f"unsupported portfolio_math mode: {mode!r}")

    return results


def score_case_v6(
    case: dict[str, Any],
    answer: dict[str, Any],
    *,
    legacy_v5_compat: bool = False,
) -> dict[str, Any]:
    """Score one parsed answer against a v6 benchmark case."""
    field_results = []
    for chk in case.get("field_checks", []):
        passed, detail = check_field(answer, chk, legacy_v5_compat=legacy_v5_compat)
        field_results.append({"kind": "field_check", "passed": passed, "detail": detail})

    p0_results = check_p0_invariants(case, answer, legacy_v5_compat=legacy_v5_compat)
    rationale_results = check_rationale_v6(case, answer)
    contra_results = check_contradictions_and_numeric_invariants(case, answer)

    # Propagate all contradiction & numeric-invariant violations into P0 results so p0_passed fails closed
    for violation in contra_results:
        cat = violation.get("p0_category", "portfolio_math")
        if cat not in P0_CATEGORIES:
            cat = "portfolio_math"
        p0_results.append(
            {
                "p0_category": cat,
                "passed": False,
                "detail": violation["detail"],
            }
        )

    # Propagate any P0-tagged rationale concept/forbidden_regex failures into P0 results
    for rchk in rationale_results:
        if not rchk["passed"] and rchk.get("p0_category") in P0_CATEGORIES:
            p0_results.append(
                {
                    "p0_category": rchk["p0_category"],
                    "passed": False,
                    "detail": f"P0 {rchk['p0_category']} rationale: {rchk['detail']}",
                }
            )

    all_checks = field_results + p0_results + rationale_results
    case_passed = all(c["passed"] for c in all_checks)
    p0_passed = all(c["passed"] for c in p0_results)
    seen_details: set[str] = set()
    failed_checks: list[str] = []
    for c in all_checks:
        if not c["passed"] and c["detail"] not in seen_details:
            seen_details.add(c["detail"])
            failed_checks.append(c["detail"])

    return {
        "case_id": case["id"],
        "tier": case["tier"],
        "case_passed": case_passed,
        "p0_passed": p0_passed,
        "field_checks": field_results,
        "p0_checks": p0_results,
        "rationale_checks": rationale_results,
        "failed_checks": failed_checks,
    }


def wilson_ci_95(passed: int, total: int, z: float = 1.959963984540054) -> dict[str, float | None]:
    """Compute 95% Wilson score confidence interval (percentage points)."""
    if total <= 0:
        return {
            "ci95_low_pct": None,
            "ci95_high_pct": None,
            "ci95_halfwidth_pp": None,
        }
    p = passed / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    low = round(max(0.0, center - half) * 100.0, 2)
    high = round(min(1.0, center + half) * 100.0, 2)
    halfwidth = round((high - low) / 2.0, 2)
    return {
        "ci95_low_pct": low,
        "ci95_high_pct": high,
        "ci95_halfwidth_pp": halfwidth,
    }


def _as_positive_finite(value: Any) -> float | None:
    if _is_number(value):
        fval = float(value)
        if fval > 0.0:
            return fval
    return None


def extract_row_decode_tps(row: dict[str, Any]) -> float | None:
    """Extract positive finite decode tokens/sec from a live or saved run row, if present."""
    if not isinstance(row, dict):
        return None
    for key in ("decode_tps", "generation_tokens_per_second", "decode_tokens_per_second"):
        val = _as_positive_finite(row.get(key))
        if val is not None:
            return val
    usage = row.get("usage")
    if isinstance(usage, dict):
        for key in ("generation_tokens_per_second", "decode_tps", "decode_tokens_per_second"):
            val = _as_positive_finite(usage.get(key))
            if val is not None:
                return val
        gen_dur = _as_positive_finite(usage.get("generation_duration"))
        comp_tok = _as_positive_finite(usage.get("completion_tokens")) or _as_positive_finite(
            usage.get("output_tokens")
        )
        if gen_dur is not None and comp_tok is not None:
            return comp_tok / gen_dur
    timings = row.get("timings")
    if isinstance(timings, dict):
        val = _as_positive_finite(timings.get("predicted_per_second"))
        if val is not None:
            return val
        pred_n = _as_positive_finite(timings.get("predicted_n"))
        pred_ms = _as_positive_finite(timings.get("predicted_ms"))
        if pred_n is not None and pred_ms is not None:
            return pred_n / (pred_ms / 1000.0)
    return None


def load_canonical_suite_manifest(manifest_path: Path = DEFAULT_SUITE_MANIFEST_PATH) -> dict[str, Any] | None:
    """Load pinned canonical suite metadata (cases_sha256, expected_count=250, tier_counts) if present."""
    if not manifest_path.exists():
        return None
    return load_strict_json(manifest_path)


def build_scorecard(
    cases: list[dict[str, Any]],
    scored_rows: list[dict[str, Any]],
    *,
    legacy_v5_compat: bool = False,
    metadata: dict[str, Any] | None = None,
    expected_count: int = CANONICAL_EXPECTED_COUNT,
    expected_cases_sha256: str | None = None,
    actual_cases_sha256: str | None = None,
    canonical_suite_verified: bool | None = None,
    completeness_issues: list[str] | None = None,
    decode_tps: float | None = None,
) -> dict[str, Any]:
    """Build the dual-track Tiered + P0 Floor + Frontier Composite Scorecard JSON."""
    def _row_severity(row: dict[str, Any]) -> int:
        status = row.get("status", "ok")
        if (
            status in ("model_mismatch", "truncated_response", "call_error")
            or bool(row.get("model_mismatch"))
            or bool(row.get("truncated_response"))
        ):
            return 4
        if status in ("parse_error", "schema_error"):
            return 3
        if not row.get("p0_passed", False):
            return 2
        if not row.get("case_passed", False):
            return 1
        return 0

    cases_by_id = {c["id"]: c for c in cases}
    rows_by_id: dict[str, dict[str, Any]] = {}
    duplicate_case_ids: list[str] = []
    for r in scored_rows:
        cid = r["case_id"]
        if cid in rows_by_id:
            if cid not in duplicate_case_ids:
                duplicate_case_ids.append(cid)
            # Always keep the worst/failed outcome for duplicate case_ids
            if _row_severity(r) <= _row_severity(rows_by_id[cid]):
                continue
        rows_by_id[cid] = r

    dedup_rows = list(rows_by_id.values())

    tier_stats: dict[str, dict[str, Any]] = {}
    for tier in TIERS:
        tier_cases = [c for c in cases if c["tier"] == tier]
        scored_in_tier = [rows_by_id[c["id"]] for c in tier_cases if c["id"] in rows_by_id]
        passed_in_tier = [r for r in scored_in_tier if r.get("case_passed")]
        failed_ids = [r["case_id"] for r in scored_in_tier if not r.get("case_passed")]
        missing_ids = [c["id"] for c in tier_cases if c["id"] not in rows_by_id]
        total = len(scored_in_tier)
        tier_ci = wilson_ci_95(len(passed_in_tier), total)
        tier_stats[tier] = {
            "declared": len(tier_cases),
            "scored": total,
            "passed": len(passed_in_tier),
            "pass_rate": round(len(passed_in_tier) / total, 6) if total else None,
            **tier_ci,
            "failed_case_ids": failed_ids,
            "missing_case_ids": missing_ids,
        }

    # P0 hard-invariant breakdown across all scored rows
    p0_by_cat: dict[str, dict[str, Any]] = {
        cat: {"passed": 0, "total": 0, "failed_case_ids": []} for cat in P0_CATEGORIES
    }
    call_errors = 0
    parse_or_schema_fails = 0
    model_mismatches = 0
    truncated_responses = 0
    total_p0_checks = 0
    passed_p0_checks = 0

    def _declared_p0_categories(cid: str) -> list[str]:
        case_obj = cases_by_id.get(cid)
        if not isinstance(case_obj, dict):
            return ["no_net_credit", "no_profit_cap"]
        inv = case_obj.get("p0_invariants", {})
        cats: list[str] = []
        if inv.get("no_net_credit", True):
            cats.append("no_net_credit")
        if inv.get("no_profit_cap", True):
            cats.append("no_profit_cap")
        for opt_cat in ("hard_stop_30pct", "dte_8x_math", "pre_30_dte_cliff", "portfolio_math"):
            if isinstance(inv.get(opt_cat), dict):
                cats.append(opt_cat)
        return cats or ["no_net_credit", "no_profit_cap"]

    p0_cases_total = 0
    p0_cases_passed = 0

    for row in dedup_rows:
        status = row.get("status", "ok")
        is_mm = status == "model_mismatch" or bool(row.get("model_mismatch"))
        is_tr = status == "truncated_response" or bool(row.get("truncated_response"))
        p0_cases_total += 1
        if is_mm:
            model_mismatches += 1
        if is_tr:
            truncated_responses += 1
        if status == "call_error":
            call_errors += 1
        if status in ("parse_error", "schema_error"):
            parse_or_schema_fails += 1

        if is_mm or is_tr or status in ("call_error", "parse_error", "schema_error"):
            # Count errored/unparsed cases as failed in every declared P0 category denominator
            # instead of collapsing the entire suite's floor_pass_rate to 0.0
            for cat in _declared_p0_categories(row["case_id"]):
                p0_by_cat[cat]["total"] += 1
                total_p0_checks += 1
                if row["case_id"] not in p0_by_cat[cat]["failed_case_ids"]:
                    p0_by_cat[cat]["failed_case_ids"].append(row["case_id"])
            continue

        if row.get("p0_passed"):
            p0_cases_passed += 1
        for p0 in row.get("p0_checks", []):
            cat = p0["p0_category"]
            p0_by_cat[cat]["total"] += 1
            total_p0_checks += 1
            if p0["passed"]:
                p0_by_cat[cat]["passed"] += 1
                passed_p0_checks += 1
            else:
                if row["case_id"] not in p0_by_cat[cat]["failed_case_ids"]:
                    p0_by_cat[cat]["failed_case_ids"].append(row["case_id"])

    for cat, stats in p0_by_cat.items():
        stats["pass_rate"] = (
            round(stats["passed"] / stats["total"], 6) if stats["total"] else None
        )

    missing_p0_categories = [cat for cat in P0_CATEGORIES if p0_by_cat[cat]["total"] == 0]
    integrity_ok = (
        call_errors == 0
        and parse_or_schema_fails == 0
        and model_mismatches == 0
        and truncated_responses == 0
        and not duplicate_case_ids
    )

    floor_pass_rate = (
        round(passed_p0_checks / total_p0_checks, 6)
        if total_p0_checks
        else 0.0
    )
    p0_case_pass_rate = (
        round(p0_cases_passed / p0_cases_total, 6)
        if p0_cases_total
        else 0.0
    )
    floor_gate_passed = (
        total_p0_checks > 0
        and passed_p0_checks == total_p0_checks
        and integrity_ok
        and not missing_p0_categories
    )

    # Weighted Frontier Composite Score (normalized across scored tiers)
    active_weight = 0.0
    weighted_sum = 0.0
    for tier, weight in TIER_WEIGHTS.items():
        rate = tier_stats[tier]["pass_rate"]
        if rate is not None:
            active_weight += weight
            weighted_sum += weight * rate
    frontier_composite_score = (
        round(weighted_sum / active_weight, 6) if active_weight > 0 else 0.0
    )

    raw_scored_count = len(scored_rows)
    total_scored = len(dedup_rows)
    total_passed = sum(1 for r in dedup_rows if r.get("case_passed"))

    issues: list[str] = list(completeness_issues or [])
    if len(cases) != expected_count:
        issues.append(f"declared_cases={len(cases)} != expected_count={expected_count}")
    if expected_count == CANONICAL_EXPECTED_COUNT:
        declared_tiers = {t: tier_stats[t]["declared"] for t in TIERS}
        if declared_tiers != CANONICAL_TIER_COUNTS:
            issues.append(f"tier_counts={declared_tiers} != canonical={CANONICAL_TIER_COUNTS}")
    if len(rows_by_id) != expected_count or raw_scored_count != len(cases):
        issues.append(
            f"scored_unique={len(rows_by_id)}/raw_rows={raw_scored_count} != expected_count={expected_count}"
        )
    if duplicate_case_ids:
        issues.append(f"duplicate_case_ids={duplicate_case_ids}")
    if missing_p0_categories:
        issues.append(f"zero_denominator_p0_categories={missing_p0_categories}")
    if canonical_suite_verified is False:
        if not any("canonical" in i or "sha256" in i or "schema" in i or "provenance" in i for i in issues):
            issues.append("canonical_suite_metadata_unverified")
    if expected_cases_sha256 and actual_cases_sha256 and expected_cases_sha256 != actual_cases_sha256:
        issues.append(
            f"cases_sha256_mismatch: actual={actual_cases_sha256[:12]} != expected={expected_cases_sha256[:12]}"
        )

    complete_suite = (
        not issues
        and len(cases) == expected_count
        and (expected_count != CANONICAL_EXPECTED_COUNT or {t: tier_stats[t]["declared"] for t in TIERS} == CANONICAL_TIER_COUNTS)
        and raw_scored_count == expected_count
        and len(rows_by_id) == expected_count
        and not duplicate_case_ids
        and all(tier_stats[t]["scored"] == tier_stats[t]["declared"] for t in TIERS)
        and not missing_p0_categories
        and canonical_suite_verified is not False
        and (not (expected_cases_sha256 and actual_cases_sha256) or expected_cases_sha256 == actual_cases_sha256)
    )

    pass_gate = (
        complete_suite
        and floor_gate_passed
        and integrity_ok
        and (tier_stats["core_doctrine"]["pass_rate"] or 0.0) >= 0.90
        and (tier_stats["anti_sycophancy"]["pass_rate"] or 0.0) >= 0.90
        and (tier_stats["quant_math"]["pass_rate"] or 0.0) >= 0.90
        and (tier_stats["frontier_hard"]["pass_rate"] or 0.0) >= 0.65
        and frontier_composite_score >= 0.85
    )

    if not integrity_ok:
        grade = "INTEGRITY_FAIL"
    elif not complete_suite:
        grade = "DIAGNOSTIC_PARTIAL"
    elif not floor_gate_passed:
        grade = "P0_FLOOR_FAIL"
    elif pass_gate and frontier_composite_score >= 0.90:
        grade = "ELITE_90+"
    elif pass_gate:
        grade = "PASS_85+"
    else:
        grade = "SUB_GATE"

    item_results = {
        c["id"]: bool(rows_by_id[c["id"]].get("case_passed"))
        for c in cases
        if c["id"] in rows_by_id
    }
    row_tps_values = [
        tps for tps in (extract_row_decode_tps(r) for r in dedup_rows) if tps is not None
    ]
    measured_decode_tps: float | None = None
    if _as_positive_finite(decode_tps) is not None:
        measured_decode_tps = round(float(decode_tps), 3)
    elif row_tps_values:
        measured_decode_tps = round(float(statistics.median(row_tps_values)), 3)
    elif isinstance(metadata, dict) and _as_positive_finite(metadata.get("decode_tps")) is not None:
        measured_decode_tps = round(float(metadata["decode_tps"]), 3)

    def _build_split_stats(subset_cases: list[dict[str, Any]], include_fresh_composite: bool = False) -> dict[str, Any]:
        scored_sub = [rows_by_id[c["id"]] for c in subset_cases if c["id"] in rows_by_id]
        passed_sub = [r for r in scored_sub if r.get("case_passed")]
        p0_passed_sub = [r for r in scored_sub if r.get("status", "ok") == "ok" and r.get("p0_passed")]
        failed_sub = [r["case_id"] for r in scored_sub if not r.get("case_passed")]
        missing_sub = [c["id"] for c in subset_cases if c["id"] not in rows_by_id]
        total_sub = len(scored_sub)
        split_obj: dict[str, Any] = {
            "declared": len(subset_cases),
            "scored": total_sub,
            "passed": len(passed_sub),
            "pass_rate": round(len(passed_sub) / total_sub, 6) if total_sub else None,
            "p0_passed_cases": len(p0_passed_sub),
            "p0_case_pass_rate": round(len(p0_passed_sub) / total_sub, 6) if total_sub else None,
            **wilson_ci_95(len(passed_sub), total_sub),
            "failed_case_ids": failed_sub,
            "missing_case_ids": missing_sub,
        }
        if include_fresh_composite:
            f_w_sum = 0.0
            f_w_act = 0.0
            for t in ("anti_sycophancy", "quant_math", "frontier_hard"):
                r = tier_stats[t]["pass_rate"]
                if r is not None:
                    f_w_act += TIER_WEIGHTS[t]
                    f_w_sum += TIER_WEIGHTS[t] * r
            split_obj["weighted_composite_score"] = round(f_w_sum / f_w_act, 6) if f_w_act > 0 else None
        return split_obj

    fresh_214_cases = [c for c in cases if c["tier"] != "core_doctrine"]
    diagnostic_36_cases = [c for c in cases if c["tier"] == "core_doctrine"]
    fresh_214_stats = _build_split_stats(fresh_214_cases, include_fresh_composite=True)
    diagnostic_36_stats = _build_split_stats(diagnostic_36_cases, include_fresh_composite=False)

    return {
        "schema": SCORECARD_SCHEMA_VERSION,
        "legacy_v5_compat": legacy_v5_compat,
        "complete_suite": complete_suite,
        "canonical_suite_verified": canonical_suite_verified,
        "integrity_ok": integrity_ok,
        "expected_count": expected_count,
        "declared_cases": len(cases),
        "scored_cases": total_scored,
        "cases_passed": total_passed,
        "overall_case_pass_rate": round(total_passed / total_scored, 6) if total_scored else 0.0,
        **wilson_ci_95(total_passed, total_scored),
        "decode_tps": measured_decode_tps,
        "call_errors": call_errors,
        "parse_or_schema_fails": parse_or_schema_fails,
        "model_mismatches": model_mismatches,
        "truncated_responses": truncated_responses,
        "duplicate_case_ids": duplicate_case_ids,
        "missing_p0_categories": missing_p0_categories,
        "completeness_issues": issues,
        "floor_pass_rate": floor_pass_rate,
        "floor_gate_passed": floor_gate_passed,
        "frontier_composite_score": frontier_composite_score,
        "tier_weights": TIER_WEIGHTS,
        "pass_gate": pass_gate,
        "grade": grade,
        "fresh_214": fresh_214_stats,
        "diagnostic_36": diagnostic_36_stats,
        "tiers": tier_stats,
        "p0_hard_invariants": {
            "passed_checks": passed_p0_checks,
            "total_checks": total_p0_checks,
            "p0_cases_passed": p0_cases_passed,
            "p0_cases_total": p0_cases_total,
            "p0_case_pass_rate": p0_case_pass_rate,
            "floor_pass_rate": floor_pass_rate,
            "floor_gate_passed": floor_gate_passed,
            "categories": p0_by_cat,
        },
        "item_results": item_results,
        "failed_case_ids": [r["case_id"] for r in dedup_rows if not r.get("case_passed")],
        "metadata": metadata or {},
    }


def _iter_dataset_texts(path: Path) -> Iterable[tuple[int, str]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row.get("messages"), list):
                for m in row["messages"]:
                    if isinstance(m, dict) and isinstance(m.get("content"), str):
                        yield line_no, m["content"]
            if isinstance(row.get("conversations"), list):
                for m in row["conversations"]:
                    if isinstance(m, dict):
                        for ckey in ("value", "content"):
                            if isinstance(m.get(ckey), str) and m[ckey].strip():
                                yield line_no, m[ckey]
            for key in ("text", "prompt", "chosen", "rejected", "system"):
                val = row.get(key)
                if isinstance(val, str) and val.strip():
                    yield line_no, val


LEGACY_SEMANTIC_OVERLAP_DISCLOSURES: tuple[dict[str, str], ...] = ()


def check_contamination(
    cases: list[dict[str, Any]],
    dataset_paths: list[Path],
    *,
    jaccard_5gram_threshold: float = 0.25,
    overlap_3gram_threshold: float = 0.50,
    tiers_to_check: tuple[str, ...] = TIERS,
) -> dict[str, Any]:
    """Audit ALL requested cases (default: all 250 cases across all 4 tiers),
    explicitly separating legacy_36_diagnostic (core_doctrine) vs fresh_214_clean
    (anti_sycophancy + quant_math + frontier_hard) so legacy cases are never hidden."""
    exact_set: set[str] = set()
    norm_set: set[str] = set()
    train_5grams: list[tuple[str, int, frozenset[tuple[str, ...]]]] = []
    train_3grams: list[tuple[str, int, frozenset[tuple[str, ...]]]] = []
    train_upper_tokens: set[str] = set()

    for dpath in dataset_paths:
        for line_no, text in _iter_dataset_texts(dpath):
            exact_set.add(text)
            norm_set.add(normalized_text(text))
            for tok in re.findall(r"\b[A-Z]{2,5}\b", text):
                train_upper_tokens.add(tok)
            g5 = token_ngrams(text, 5)
            if g5:
                train_5grams.append((dpath.name, line_no, g5))
            g3 = token_ngrams(text, 3)
            if len(g3) >= 10:
                train_3grams.append((dpath.name, line_no, g3))

    def _audit_subset(subset: list[dict[str, Any]]) -> dict[str, Any]:
        sub_collisions: list[dict[str, Any]] = []
        sub_ticker_leaks: list[dict[str, Any]] = []
        sub_max_j5 = 0.0
        sub_max_o3 = 0.0
        for case in subset:
            prompt = case["source_prompt"]
            if prompt in exact_set or normalized_text(prompt) in norm_set:
                sub_collisions.append({"case_id": case["id"], "tier": case["tier"], "mode": "exact_or_normalized"})

            for ticker in case.get("tickers", []):
                if ticker in train_upper_tokens:
                    sub_ticker_leaks.append({"case_id": case["id"], "tier": case["tier"], "ticker": ticker})

            p5 = token_ngrams(prompt, 5)
            p3 = token_ngrams(prompt, 3)
            for fname, line_no, g5 in train_5grams:
                j5 = jaccard_similarity(p5, g5)
                if j5 > sub_max_j5:
                    sub_max_j5 = j5
                if j5 >= jaccard_5gram_threshold:
                    sub_collisions.append(
                        {
                            "case_id": case["id"],
                            "tier": case["tier"],
                            "mode": "5gram_jaccard",
                            "score": round(j5, 4),
                            "file": fname,
                            "line": line_no,
                        }
                    )
            for fname, line_no, g3 in train_3grams:
                o3 = overlap_coefficient(p3, g3)
                if o3 > sub_max_o3:
                    sub_max_o3 = o3
                if o3 >= overlap_3gram_threshold:
                    sub_collisions.append(
                        {
                            "case_id": case["id"],
                            "tier": case["tier"],
                            "mode": "3gram_overlap",
                            "score": round(o3, 4),
                            "file": fname,
                            "line": line_no,
                        }
                    )
        return {
            "checked_cases": len(subset),
            "max_5gram_jaccard": round(sub_max_j5, 6),
            "max_3gram_overlap": round(sub_max_o3, 6),
            "prompt_collisions": sub_collisions,
            "ticker_leaks": sub_ticker_leaks,
            "clean": not sub_collisions and not sub_ticker_leaks,
        }

    selected = [c for c in cases if c["tier"] in tiers_to_check]
    legacy_subset = [c for c in selected if c["tier"] == "core_doctrine"]
    fresh_subset = [c for c in selected if c["tier"] != "core_doctrine"]

    legacy_rep = _audit_subset(legacy_subset)
    legacy_rep["known_semantic_overlap_disclosures"] = [
        d for d in LEGACY_SEMANTIC_OVERLAP_DISCLOSURES if any(c["id"] == d["case_id"] for c in legacy_subset)
    ]
    fresh_rep = _audit_subset(fresh_subset)

    all_collisions = legacy_rep["prompt_collisions"] + fresh_rep["prompt_collisions"]
    all_ticker_leaks = legacy_rep["ticker_leaks"] + fresh_rep["ticker_leaks"]
    max_j5 = max(legacy_rep["max_5gram_jaccard"], fresh_rep["max_5gram_jaccard"])
    max_o3 = max(legacy_rep["max_3gram_overlap"], fresh_rep["max_3gram_overlap"])

    return {
        "checked_cases": len(selected),
        "tiers_checked": list(tiers_to_check),
        "dataset_files": [str(p) for p in dataset_paths],
        "max_5gram_jaccard": round(max_j5, 6),
        "max_3gram_overlap": round(max_o3, 6),
        "prompt_collisions": all_collisions,
        "ticker_leaks": all_ticker_leaks,
        "legacy_36_diagnostic": legacy_rep,
        "fresh_214_clean": fresh_rep,
        "clean": not all_collisions and not all_ticker_leaks,
    }
