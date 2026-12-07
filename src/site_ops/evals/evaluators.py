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


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def check_answer(answer: str, reference: dict) -> dict:
    must = reference.get("must_mention", [])
    groups = reference.get("must_mention_any", [])
    answer_compact, answer_lower = _compact(answer), (answer or "").lower()
    missing = [m for m in must if _compact(m) not in answer_compact]
    failed_groups = [
        g for g in groups
        if not any(re.search(rf"\b{re.escape(term.lower())}\b", answer_lower) for term in g)
    ]
    found = 1.0 if not must else (len(must) - len(missing)) / len(must)
    return {
        "correct": bool((answer or "").strip()) and not missing and not failed_groups,
        "required_found": round(found, 3),
        "missing": missing,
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


EVALUATORS = [correct, required_found, tool_calls, run_error]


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
        per_question.append({
            "question": runs[0].get("question"),
            "runs": len(runs),
            "pass_rate": round(mean(passes), 3),
            "pass_all": all(passes),
            "pass_any": any(passes),
            "mean_tool_calls": round(mean(r.get("tool_calls") or 0 for r in runs), 1),
            "mean_latency_s": round(mean(r.get("latency_s") or 0 for r in runs), 1),
            "errors": sum(1 for r in runs if r.get("error")),
        })
    per_question.sort(key=lambda q: (q["pass_rate"], q["question"] or ""))
    latencies = [r["latency_s"] for r in records if r.get("latency_s") is not None]
    calls = [r.get("tool_calls") or 0 for r in records]
    n = len(per_question)
    overall = {
        "examples": n,
        "runs": len(records),
        "pass_at_1": round(mean(bool(r.get("correct")) for r in records), 3) if records else None,
        "pass_all_k": round(sum(q["pass_all"] for q in per_question) / n, 3) if n else None,
        "pass_any_k": round(sum(q["pass_any"] for q in per_question) / n, 3) if n else None,
        "error_rate": round(sum(1 for r in records if r.get("error")) / len(records), 3) if records else None,
        "median_tool_calls": median(calls) if calls else None,
        "median_latency_s": median(latencies) if latencies else None,
        "p95_latency_s": _p95(latencies),
    }
    return {"overall": overall, "per_question": per_question}


def format_report(report: dict) -> str:
    o = report["overall"]
    lines = [
        f"examples={o['examples']} runs={o['runs']}",
        f"pass@1={o['pass_at_1']}  pass^k (every repetition)={o['pass_all_k']}  pass_any={o['pass_any_k']}  "
        f"error_rate={o['error_rate']}",
        f"median tool calls={o['median_tool_calls']}  latency median={o['median_latency_s']}s "
        f"p95={o['p95_latency_s']}s",
        "",
        f"{'pass':>6} {'all':>4} {'calls':>6} {'lat_s':>6}  question",
    ]
    for q in report["per_question"]:
        lines.append(f"{q['pass_rate']:>6} {'Y' if q['pass_all'] else 'n':>4} {q['mean_tool_calls']:>6} "
                     f"{q['mean_latency_s']:>6}  {(q['question'] or '')[:80]}")
    return "\n".join(lines)
