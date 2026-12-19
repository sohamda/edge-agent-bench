"""Optional LLM-as-judge evaluator (set JUDGE_MODEL). Catches correct answers phrased in ways the
deterministic check misses, such as room ranges ("B-3-01 to B-3-06")."""

from __future__ import annotations

from typing import TypedDict

_INSTRUCTIONS = """You grade answers from a building operations assistant.
Mark correct only if the answer matches the reference on the facts that matter: the right equipment,
whether alarms are active or cleared, and the right root cause or count. Ignore wording and extra detail
unless it is wrong."""


class Grade(TypedDict):
    """Grade for one answer."""

    correct: bool
    reason: str


def _grader_kwargs(model: str) -> dict:
    # Greedy decoding keeps grading repeatable on local judges, but current
    # frontier models (Anthropic, OpenAI reasoning tiers) reject a pinned
    # temperature outright; for those, leave the model's default.
    return {"temperature": 0} if model.startswith("ollama:") else {}


def make_judge(model: str):
    from langchain.chat_models import init_chat_model

    grader = init_chat_model(model, **_grader_kwargs(model)).with_structured_output(Grade)

    async def llm_judge(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        prompt = (
            f"QUESTION: {inputs['question']}\n"
            f"REFERENCE: {reference_outputs.get('reference', '')}\n"
            f"MUST MENTION: {', '.join(reference_outputs.get('must_mention', [])) or '-'}\n"
            f"ANSWER: {outputs.get('answer') or '(empty)'}"
        )
        grade = await grader.ainvoke([{"role": "system", "content": _INSTRUCTIONS},
                                      {"role": "user", "content": prompt}])
        return {"key": "llm_judge", "score": int(bool(grade["correct"])), "comment": grade.get("reason")}

    return llm_judge


# ---------------------------------------------------------------- aspect judge
# For datasets whose examples carry named aspects with full / partial / incorrect rubric
# text (the mirror suite). Scores the mean over aspects: full 1, partial 0.5, incorrect 0,
# so one weak aspect does not zero an otherwise correct answer, and the per-aspect verdicts
# land in the comment.

_ASPECT_INSTRUCTIONS = """You grade one answer from a building operations assistant against named aspects.
For every aspect, choose exactly one verdict using its rubric text:
- full: the answer meets the "full" description.
- partial: the answer meets the "partial" description.
- incorrect: the answer meets the "incorrect" description, or the aspect is simply absent.
Judge only what the rubric asks. Extra correct detail neither helps nor hurts."""

_VERDICT_SCORE = {"full": 1.0, "partial": 0.5, "incorrect": 0.0}


class AspectGrade(TypedDict):
    """Verdict for one named aspect."""

    aspect: str
    verdict: str  # full | partial | incorrect
    reason: str


class AspectGrades(TypedDict):
    """One verdict per aspect, in the order given."""

    grades: list[AspectGrade]


def make_aspect_judge(model: str):
    from langchain.chat_models import init_chat_model

    grader = init_chat_model(model, **_grader_kwargs(model)).with_structured_output(AspectGrades)

    async def aspect_judge(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        aspects = reference_outputs.get("aspects")
        if not isinstance(aspects, dict) or not aspects:
            return {"key": "aspect_judge", "score": None, "comment": "not assessed: no aspects"}
        rubric = "\n".join(
            f"- {name}:\n    full: {a.get('full', '')}\n    partial: {a.get('partial', '')}\n"
            f"    incorrect: {a.get('incorrect', '')}"
            for name, a in aspects.items()
        )
        prompt = (
            f"QUESTION: {inputs['question']}\n"
            f"REFERENCE SUMMARY: {reference_outputs.get('reference', '')}\n"
            f"ASPECTS:\n{rubric}\n"
            f"ANSWER: {outputs.get('answer') or '(empty)'}"
        )
        grade = await grader.ainvoke([{"role": "system", "content": _ASPECT_INSTRUCTIONS},
                                      {"role": "user", "content": prompt}])
        # Join on normalized names and verdicts: graders title-case freely.
        norm = lambda s: str(s or "").strip().lower()  # noqa: E731
        canon = {norm(n): n for n in aspects}
        by_name = {}
        for g in grade["grades"]:
            matched = canon.get(norm(g.get("aspect")))
            if matched:
                by_name[matched] = g
        scores = [_VERDICT_SCORE.get(norm((by_name.get(n) or {}).get("verdict", "incorrect")), 0.0)
                  for n in aspects]
        comment = "; ".join(
            f"{n}={(by_name.get(n) or {}).get('verdict', 'missing')}"
            f" ({(by_name.get(n) or {}).get('reason', '')[:120]})"
            for n in aspects
        )
        return {"key": "aspect_judge", "score": round(sum(scores) / len(scores), 3), "comment": comment}

    return aspect_judge
