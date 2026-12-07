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


def make_judge(model: str):
    from langchain.chat_models import init_chat_model

    grader = init_chat_model(model, temperature=0).with_structured_output(Grade)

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
