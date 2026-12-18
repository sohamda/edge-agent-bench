"""Evaluators and the stability report. Pure Python, so they are testable offline.

Evaluators check the outcome (does the answer name the right equipment and facts),
not the tool path. The stability report addresses the fact that averages hide
failures: it reports pass^k (an example passes in every repetition) next to pass@1.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from statistics import mean, median


_NEGATIONS = frozenset({
    "not", "no", "never", "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't",
    "hadn't", "doesn't", "don't", "didn't", "won't", "wouldn't", "cannot", "can't",
    "without", "neither", "nor",
})

# "B-3-01 to B-3-06" (also "through", en/em dash, bare hyphen, "B-3-01 to 06").
_RANGE = re.compile(r"([a-z]+(?:-\d+)+-)(\d+)\s*(?:to|through|thru|–|—|-)\s*(?:([a-z]+(?:-\d+)+-))?(\d+)")


def _expand_ranges(text: str) -> str:
    """Append the individual IDs of ranges like 'B-3-01 to B-3-06', so a correct answer
    given as a range is not scored as missing the rooms in the middle."""
    parts = [text]
    for m in _RANGE.finditer(text):
        p1, a, p2, b = m.groups()
        if (p2 and p2 != p1) or not a.isdigit() or not b.isdigit():
            continue
        lo, hi = int(a), int(b)
        if 0 < hi - lo <= 50:
            parts.extend(f"{p1}{i:0{len(a)}d}" for i in range(lo, hi + 1))
    return " ".join(parts)


def _term_regex(term: str) -> re.Pattern | None:
    """The term's alphanumeric runs in order, separated by any punctuation/spacing, with
    hard boundaries at both ends: 'AHU-B2' matches 'AHU B2' but '1' does not match 'CH-A1'."""
    runs = re.findall(r"[a-z0-9]+", term.lower())
    if not runs:
        return None
    return re.compile(r"(?<![a-z0-9])" + r"[^a-z0-9\n]*".join(map(re.escape, runs)) + r"(?![a-z0-9])")


def _negated(text: str, start: int) -> bool:
    """A negation word within the three words before the match, with no punctuation between
    ('Not the chiller CH-B1' is negated; 'If not addressed, CH-B1 ...' is not)."""
    words: list[str] = []
    for tok in reversed(re.findall(r"[a-z0-9']+|[.,;:!?()\n]", text[:start])):
        if tok in {".", ",", ";", ":", "!", "?", "(", ")", "\n"} or len(words) == 3:
            break
        words.append(tok)
    return any(w in _NEGATIONS for w in words)


def check_answer(answer: str, reference: dict) -> dict:
    must = reference.get("must_mention", [])
    must_not = reference.get("must_not_mention", []) or []
    groups = reference.get("must_mention_any", [])
    text = _expand_ranges((answer or "").lower())

    def present(term: str) -> bool:
        """At least one occurrence that is not preceded by a negation. A term that itself
        starts with a negation word ('not active') is taken as written."""
        rx = _term_regex(term)
        if rx is None:
            return False
        self_negated = (term.lower().split() or [""])[0] in _NEGATIONS
        return any(self_negated or not _negated(text, m.start()) for m in rx.finditer(text))

    missing = [m for m in must if not present(m)]
    forbidden = [t for t in must_not if present(t)]
    failed_groups = [g for g in groups if not any(present(term) for term in g)]
    found = 1.0 if not must else (len(must) - len(missing)) / len(must)
    return {
        "correct": bool((answer or "").strip()) and not missing and not failed_groups and not forbidden,
        "required_found": round(found, 3),
        "missing": missing,
        "forbidden": forbidden,
        "failed_groups": failed_groups,
    }


# LangSmith evaluators: named arguments are matched by name (inputs, outputs, reference_outputs).

def correct(outputs: dict, reference_outputs: dict) -> dict:
    r = check_answer(outputs.get("answer", ""), reference_outputs)
    notes = []
    if outputs.get("error"):
        notes.append(f"run error: {outputs['error']}")
    if r["missing"]:
        notes.append(f"missing: {', '.join(r['missing'])}")
    if r["forbidden"]:
        notes.append(f"forbidden: {', '.join(r['forbidden'])}")
    if r["failed_groups"]:
        notes.append("expected one of: " + " | ".join("/".join(g) for g in r["failed_groups"]))
    return {"key": "correct", "score": int(r["correct"]), "comment": "; ".join(notes) or None}


def required_found(outputs: dict, reference_outputs: dict) -> dict:
    r = check_answer(outputs.get("answer", ""), reference_outputs)
    return {"key": "required_found", "score": r["required_found"]}


def tool_calls(outputs: dict) -> dict:
    return {"key": "tool_calls", "score": outputs.get("n_tool_calls", 0)}


def run_error(outputs: dict) -> dict:
    return {"key": "run_error", "score": int(bool(outputs.get("error"))), "comment": outputs.get("error")}


# ------------------------------------------------- response contract and trajectory checks
# Deterministic counterparts of the checks a production facility-agent eval runs: the answer
# contract (no invented equipment), and the expected trajectory recorded per example
# (forbidden tools, required calls with arguments, specialist order). Each returns
# score None when the example or the run does not carry what it needs, so the same
# evaluator list works on every dataset.

_EQUIPMENT_ID = re.compile(r"\b(?:CH|AHU|VAV|TS|PNL|MTR)-[A-Z0-9][A-Z0-9-]*\b")


def _known_ids() -> tuple[set, set]:
    from ..site_data import build_site
    from ..tools_impl import _MODELS

    return set(build_site().equipment), set(_MODELS.values())


def _names_known_id(token: str, known: set, models: set) -> bool:
    """True when the token, or a hyphen-boundary prefix of it, is a real ID.
    Prose compounds like "CH-B1-related" match the regex but name CH-B1."""
    parts = token.rstrip("-").split("-")
    return any("-".join(parts[:i]) in known or "-".join(parts[:i]) in models
               for i in range(len(parts), 0, -1))


def response_contract(outputs: dict) -> dict:
    """The answer exists, is bounded, and names only equipment that exists on the site.
    Invented IDs are the SLM failure mode a keyword check cannot see: the answer looks
    grounded and is not."""
    answer = (outputs.get("answer") or "").strip()
    if not answer:
        return {"key": "response_contract", "score": 0, "comment": "empty answer"}
    if len(answer) > 8000:
        return {"key": "response_contract", "score": 0, "comment": f"answer too long ({len(answer)} chars)"}
    known, models = _known_ids()
    invented = sorted({
        t for t in _EQUIPMENT_ID.findall(answer.upper())
        if not _names_known_id(t, known, models)
    })
    if invented:
        return {"key": "response_contract", "score": 0,
                "comment": "invented equipment IDs: " + ", ".join(invented[:10])}
    return {"key": "response_contract", "score": 1}


def _trajectory(reference_outputs: dict) -> dict | None:
    t = reference_outputs.get("expected_trajectory")
    return t if isinstance(t, dict) else None


def _recorded_calls(outputs: dict) -> list[dict]:
    details = outputs.get("tool_call_details")
    if isinstance(details, list) and details:
        return [c for c in details if isinstance(c, dict)]
    return [{"name": n, "args": None} for n in outputs.get("tool_calls") or []]


def _not_assessed(key: str, why: str) -> dict:
    return {"key": key, "score": None, "comment": f"not assessed: {why}"}


def _is_subsequence(needle: list, hay: list) -> bool:
    it = iter(hay)
    return all(any(x == y for y in it) for x in needle)


def trajectory_forbidden_tools_absent(outputs: dict, reference_outputs: dict) -> dict:
    t = _trajectory(reference_outputs)
    if t is None:
        return _not_assessed("trajectory_forbidden_tools_absent", "no expected_trajectory")
    forbidden = set(t.get("forbidden_tools") or [])
    used = sorted({c["name"] for c in _recorded_calls(outputs)} & forbidden)
    return {"key": "trajectory_forbidden_tools_absent", "score": int(not used),
            "comment": ("forbidden tools called: " + ", ".join(used)) if used else None}


def trajectory_required_tools_called(outputs: dict, reference_outputs: dict) -> dict:
    t = _trajectory(reference_outputs)
    if t is None:
        return _not_assessed("trajectory_required_tools_called", "no expected_trajectory")
    required = [r.get("tool_name") for r in t.get("required_tool_calls") or []]
    called = {c["name"] for c in _recorded_calls(outputs)}
    missing = [r for r in required if r not in called]
    return {"key": "trajectory_required_tools_called", "score": int(not missing),
            "comment": ("missing: " + ", ".join(missing)) if missing else None}


def trajectory_required_call_order(outputs: dict, reference_outputs: dict) -> dict:
    t = _trajectory(reference_outputs)
    if t is None:
        return _not_assessed("trajectory_required_call_order", "no expected_trajectory")
    required = [r.get("tool_name") for r in t.get("required_tool_calls") or []]
    names = [c["name"] for c in _recorded_calls(outputs)]
    ok = _is_subsequence(required, names)
    return {"key": "trajectory_required_call_order", "score": int(ok),
            "comment": None if ok else f"expected order {required}, calls were {names[:20]}"}


def trajectory_required_arguments_match(outputs: dict, reference_outputs: dict) -> dict:
    t = _trajectory(reference_outputs)
    if t is None:
        return _not_assessed("trajectory_required_arguments_match", "no expected_trajectory")
    with_args = [r for r in t.get("required_tool_calls") or [] if r.get("required_arguments")]
    if not with_args:
        return {"key": "trajectory_required_arguments_match", "score": 1}
    calls = _recorded_calls(outputs)
    if any(c["args"] is None for c in calls):
        return _not_assessed("trajectory_required_arguments_match", "run recorded no arguments")
    failures = []
    for req in with_args:
        name, wanted = req.get("tool_name"), req["required_arguments"]
        if not any(c["name"] == name
                   and all(str(c["args"].get(k)) == str(v) for k, v in wanted.items())
                   for c in calls):
            failures.append(f"{name}{wanted}")
    return {"key": "trajectory_required_arguments_match", "score": int(not failures),
            "comment": ("no call matched: " + "; ".join(failures)) if failures else None}


def trajectory_subagent_order(outputs: dict, reference_outputs: dict) -> dict:
    t = _trajectory(reference_outputs)
    if t is None:
        return _not_assessed("trajectory_subagent_order", "no expected_trajectory")
    expected = list(t.get("subagent_sequence") or [])
    if outputs.get("architecture") == "flat" and expected:
        return _not_assessed("trajectory_subagent_order", "flat architecture")
    actual = list(outputs.get("subagents") or [])
    ok = _is_subsequence(expected, actual)
    return {"key": "trajectory_subagent_order", "score": int(ok),
            "comment": None if ok else f"expected {expected}, delegated to {actual}"}


TRAJECTORY_EVALUATORS = [
    trajectory_forbidden_tools_absent,
    trajectory_required_tools_called,
    trajectory_required_call_order,
    trajectory_required_arguments_match,
    trajectory_subagent_order,
]

EVALUATORS = [correct, required_found, tool_calls, run_error, response_contract, *TRAJECTORY_EVALUATORS]


# ---------------------------------------------------------------- stability report

def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def stability_report(records: list[dict]) -> dict:
    """records: one dict per (example, repetition) with question, correct, tool_calls, latency_s, error."""
    by_example: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_example[r["example_id"]].append(r)
    per_question = []
    for runs in by_example.values():
        passes = [bool(r.get("correct")) for r in runs]
        toks = [r["total_tokens"] for r in runs if r.get("total_tokens")]
        per_question.append({
            "question": runs[0].get("question"),
            "runs": len(runs),
            "pass_rate": round(mean(passes), 3),
            "pass_all": all(passes),
            "pass_any": any(passes),
            "mean_tool_calls": round(mean(r.get("tool_calls") or 0 for r in runs), 1),
            "mean_latency_s": round(mean(r.get("latency_s") or 0 for r in runs), 1),
            "mean_ttft_s": round(mean(ts), 2) if (ts := [r["ttft_s"] for r in runs if r.get("ttft_s")]) else None,
            "mean_tokens": round(mean(toks)) if toks else None,
            # Largest over smallest rep: 2.0 means one repetition cost twice another, the
            # instability signature (same question, same model) the report is meant to surface.
            "token_spread": round(max(toks) / min(toks), 2) if len(toks) >= 2 else None,
            "errors": sum(1 for r in runs if r.get("error")),
            "truncated": sum(1 for r in runs if r.get("truncated")),
        })
    per_question.sort(key=lambda q: (q["pass_rate"], q["question"] or ""))
    latencies = [r["latency_s"] for r in records if r.get("latency_s") is not None]
    ttfts = [r["ttft_s"] for r in records if r.get("ttft_s") is not None]
    tokens = [r["total_tokens"] for r in records if r.get("total_tokens")]
    calls = [r.get("tool_calls") or 0 for r in records]
    n = len(per_question)
    overall = {
        "examples": n,
        "runs": len(records),
        "pass_at_1": round(mean(bool(r.get("correct")) for r in records), 3) if records else None,
        "pass_all_k": round(sum(q["pass_all"] for q in per_question) / n, 3) if n else None,
        "pass_any_k": round(sum(q["pass_any"] for q in per_question) / n, 3) if n else None,
        "error_rate": round(sum(1 for r in records if r.get("error")) / len(records), 3) if records else None,
        "truncated_runs": sum(1 for r in records if r.get("truncated")),
        "peak_input_tokens": max((r.get("peak_input_tokens") or 0 for r in records), default=0) or None,
        "median_tool_calls": median(calls) if calls else None,
        "median_latency_s": median(latencies) if latencies else None,
        "p95_latency_s": _p95(latencies),
        "median_ttft_s": round(median(ttfts), 2) if ttfts else None,
        "p95_ttft_s": _p95(ttfts),
        "median_tokens": round(median(tokens)) if tokens else None,
        "p95_tokens": _p95(tokens),
        "max_token_spread": max((q["token_spread"] for q in per_question
                                 if q.get("token_spread") is not None), default=None),
    }
    return {"overall": overall, "per_question": per_question}


def format_report(report: dict) -> str:
    o = report["overall"]
    lines = [
        f"examples={o['examples']} runs={o['runs']}",
        f"pass@1={o['pass_at_1']}  pass^k (every repetition)={o['pass_all_k']}  pass_any={o['pass_any_k']}  "
        f"error_rate={o['error_rate']}",
        f"median tool calls={o['median_tool_calls']}  latency median={o['median_latency_s']}s "
        f"p95={o['p95_latency_s']}s  ttft median={o.get('median_ttft_s')}s p95={o.get('p95_ttft_s')}s",
        f"tokens per run median={o.get('median_tokens')} p95={o.get('p95_tokens')}  "
        f"worst rep-to-rep spread={o.get('max_token_spread')}x",
        f"truncated runs={o.get('truncated_runs', 0)}  peak input tokens={o.get('peak_input_tokens')}",
        "",
        f"{'pass':>6} {'all':>4} {'calls':>6} {'lat_s':>6} {'tokx':>5}  question",
    ]
    for q in report["per_question"]:
        spread = q.get("token_spread")
        lines.append(f"{q['pass_rate']:>6} {'Y' if q['pass_all'] else 'n':>4} {q['mean_tool_calls']:>6} "
                     f"{q['mean_latency_s']:>6} {spread if spread is not None else '-':>5}  "
                     f"{(q['question'] or '')[:80]}")
    return "\n".join(lines)
