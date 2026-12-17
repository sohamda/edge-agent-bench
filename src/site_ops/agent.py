"""Build the site operations Deep Agent and run one question against it."""

from __future__ import annotations

import time
from typing import Any

from .site_data import SITE_NAME
from .toolsets import TOOLSETS

SYSTEM_PROMPT = f"""You are the operations assistant for the building management system of {SITE_NAME}.
Operators ask about equipment, alarms and how equipment is connected. Answer from tool results only.

Rules:
- Use exact equipment IDs from tool results, such as AHU-B2. Never invent IDs.
- Say whether each alarm you mention is active or cleared.
- Cleared alarms are history, not current problems.
- End with a short, direct answer to the question."""


def make_tools(toolset: str) -> list:
    from langchain_core.tools import tool

    if toolset not in TOOLSETS:
        raise ValueError(f"Unknown toolset '{toolset}'. Choose from {list(TOOLSETS)}.")
    return [tool(fn) for fn in TOOLSETS[toolset]]


def build_agent(model: str, toolset: str = "compact", tools: list | None = None):
    """The default backend (StateBackend) keeps the agent's files in graph state, not on the host disk,
    so threads and users don't see each other's files. Call profiles.setup_profiles first."""
    from deepagents import create_deep_agent

    return create_deep_agent(
        model=model,
        tools=tools if tools is not None else make_tools(toolset),
        system_prompt=SYSTEM_PROMPT,
    )


def message_text(msg: Any) -> str:
    text = getattr(msg, "text", None)
    if callable(text) and not isinstance(text, str):  # legacy .text() method, not the property
        text = text()
    if isinstance(text, str):
        return text
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def summarize_run(messages: list) -> dict:
    """Final answer = last AI message without tool calls. Tool calls are counted on the main thread.
    peak_input_tokens is the largest prompt the model saw: a value at or near num_ctx means
    Ollama truncated the prompt silently, so the run's failure cause is overflow, not the model.
    total_tokens is what the whole run consumed across every model call (inputs are resent each
    step, so they dominate): the per-run cost whose rep-to-rep spread measures instability."""
    tool_calls = [
        tc.get("name") for m in messages if getattr(m, "type", None) == "ai"
        for tc in (getattr(m, "tool_calls", None) or [])
    ]
    usage = [
        getattr(m, "usage_metadata", None) or {}
        for m in messages if getattr(m, "type", None) == "ai"
    ]
    input_tokens = [u.get("input_tokens", 0) for u in usage]
    answer = ""
    for m in reversed(messages):
        if getattr(m, "type", None) == "ai" and not getattr(m, "tool_calls", None):
            answer = message_text(m)
            break
    return {
        "answer": answer.strip(),
        "tool_calls": tool_calls,
        "n_tool_calls": len(tool_calls),
        "peak_input_tokens": max(input_tokens, default=0),
        "total_tokens": sum(u.get("input_tokens", 0) + u.get("output_tokens", 0) for u in usage),
    }


async def run_question(agent, question: str, recursion_limit: int = 60, timeout_s: float | None = 600) -> dict:
    """Never raises: SLM failure modes (recursion limit, malformed tool calls, server errors) are
    returned as an error so an experiment scores them as failures instead of stopping.
    timeout_s bounds the whole run: an LLM HTTP call that never returns (a dead connection after
    the machine sleeps, a wedged server) would otherwise block the experiment forever.
    ttft_s is the time to the first token the model streams (text or tool call): the
    operator-perceived responsiveness of an integrated chat, as opposed to latency_s, the full
    run. None when the provider does not stream."""
    import asyncio

    start = time.perf_counter()
    ttft: float | None = None
    state: dict | None = None

    async def _run() -> None:
        nonlocal ttft, state
        async for mode, chunk in agent.astream(
            {"messages": [{"role": "user", "content": question}]},
            config={"recursion_limit": recursion_limit},
            stream_mode=["messages", "values"],
        ):
            if mode == "messages" and ttft is None:
                msg = chunk[0] if isinstance(chunk, tuple) else chunk
                if getattr(msg, "content", None) or getattr(msg, "tool_call_chunks", None):
                    ttft = round(time.perf_counter() - start, 3)
            elif mode == "values":
                state = chunk

    try:
        await (asyncio.wait_for(_run(), timeout_s) if timeout_s else _run())
        if state is None:
            raise RuntimeError("stream ended without a final state")
        out = summarize_run(state["messages"])
        out["error"] = None
    except TimeoutError:
        out = {"answer": "", "tool_calls": [], "n_tool_calls": 0,
               "error": f"Timeout: run exceeded {timeout_s}s"}
    except Exception as exc:  # noqa: BLE001
        out = {"answer": "", "tool_calls": [], "n_tool_calls": 0, "error": f"{type(exc).__name__}: {exc}"[:500]}
    out["latency_s"] = round(time.perf_counter() - start, 2)
    out["ttft_s"] = ttft
    return out
