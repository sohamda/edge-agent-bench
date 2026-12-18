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

ARCHITECTURES = ("flat", "subagents")

ORCHESTRATOR_PROMPT = f"""You are the operations assistant for the building management system of {SITE_NAME}.
Operators ask about equipment, alarms and how equipment is connected.

You have no data tools yourself. Delegate each piece of work to a specialist with the task tool:
- alarm-triage: what alarms are active, where, how severe.
- root-cause: why a room or piece of equipment has a problem (traces the supply chain).
- site-lookup: find equipment by location or type and how it is connected.

Rules:
- Send one clear question per task call. Several task calls are fine.
- Answer from the specialists' reports only. Use exact equipment IDs from the reports. Never invent IDs.
- Say whether each alarm you mention is active or cleared. Cleared alarms are history, not current problems.
- End with a short, direct answer to the question."""

_GROUNDING = ("Answer only the question you are given, from tool results only. Use exact equipment IDs "
              "from tool results, such as AHU-B2, and say whether each alarm you mention is active or "
              "cleared. Reply with a short factual report.")

# Mirrors the customer pattern under study: one deep agent with task-specific sub-agents, each
# with its own prompt and its own subset of the full tool set. tool_names are intersected with
# the active toolset, so the analytics service joins the specialists when the toolset has it.
SUBAGENT_SPECS = (
    {
        "name": "alarm-triage",
        "description": ("Reports alarms: counts, severity and the most severe items for the site, a "
                        "building, a floor or one piece of equipment, active or cleared. Give it one "
                        "specific question about alarms."),
        "system_prompt": f"You are the alarm-triage specialist for {SITE_NAME}. Prefer search_alarms "
                         f"with filters and alarm_summary over listing everything. {_GROUNDING}",
        "tool_names": ("search_alarms", "alarm_summary", "analyze_alarms"),
    },
    {
        "name": "root-cause",
        "description": ("Explains why a room or piece of equipment has a problem by tracing the supply "
                        "chain and its alarms. Give it one target, such as: why is room B-3-04 warm."),
        "system_prompt": f"You are the root-cause specialist for {SITE_NAME}. Call get_equipment_context "
                         f"on the affected equipment and follow upstream_active_alarms up the supply chain "
                         f"(sensor -> VAV -> air handling unit -> chiller). Name the probable root cause "
                         f"and the evidence. {_GROUNDING}",
        "tool_names": ("get_equipment_context", "search_alarms", "analyze_alarms"),
    },
    {
        "name": "site-lookup",
        "description": ("Finds equipment by building, floor, room or type, and reports how it is "
                        "connected (what serves what). Give it one lookup, such as: which rooms does "
                        "AHU-B2 serve."),
        "system_prompt": f"You are the site-lookup specialist for {SITE_NAME}. Find equipment with "
                         f"find_equipment and use get_equipment_context for how something is connected. "
                         f"{_GROUNDING}",
        "tool_names": ("find_equipment", "get_equipment_context"),
    },
)


MIRROR_ORCHESTRATOR_PROMPT = f"""You are the operations assistant for the building management system of {SITE_NAME}.
Operators ask about equipment, alarms, rooms and derived insights.

You have no data tools yourself. Delegate each piece of work to a specialist with the task tool:
- building-topology: where equipment and rooms are, what feeds what, point values and units.
- fault-investigation: alarms and their event history (what fired, when, how often).
- maintenance-advisory: the derived insights (maintenance items, comfort issues, advisories).

Rules:
- Send one clear question per task call. Several task calls are fine.
- Answer from the specialists' reports only. Use exact IDs from the reports. Never invent IDs.
- Say whether each alarm you mention is active or cleared. Cleared alarms are history, not current problems.
- The data covers facility topology, alarms, points and insights only. Say so when a question
  needs anything else (bookings, work orders), and answer the part the data supports.
- If the data shows no record of what the operator describes, say that and ask what to look at;
  do not guess a cause.
- End with a short, direct answer to the question."""

# The customer's production design: topology, fault investigation and advisory specialists
# over the vendor-API-shaped (mirror) toolset.
MIRROR_SUBAGENT_SPECS = (
    {
        "name": "building-topology",
        "description": ("Finds equipment and rooms, what feeds what, and point values with "
                        "units. Give it one lookup, such as: where is TS-B-3-04 and what "
                        "feeds it, or what is MTR-A1 reading now."),
        "system_prompt": f"You are the building-topology specialist for {SITE_NAME}. Resolve "
                         f"equipment with BMS_GetEquipment and rooms with BMS_GetRooms; read "
                         f"values and units with BMS_GetPoints. {_GROUNDING}",
        "tool_names": ("BMS_GetEquipment", "BMS_GetRooms", "BMS_GetPoints", "BMS_GetOutdoorSpaces"),
    },
    {
        "name": "fault-investigation",
        "description": ("Investigates alarms: what is active or cleared, where, how severe, and "
                        "the event history of one alarm (how often it fired in a period). Give "
                        "it one specific question about alarms."),
        "system_prompt": f"You are the fault-investigation specialist for {SITE_NAME}. Find "
                         f"alarms with GetAlarms; for counts over a period, pass the alarm's "
                         f"unique_alarm_id to GetEvents with a start and end, and use "
                         f"events_in_window, not total_recorded_events. {_GROUNDING}",
        "tool_names": ("GetAlarms", "GetEvents"),
    },
    {
        "name": "maintenance-advisory",
        "description": ("Reports the derived insights: open maintenance items with recommended "
                        "actions, comfort issues, advisories, and how the counts are defined."),
        "system_prompt": f"You are the maintenance-advisory specialist for {SITE_NAME}. Use "
                         f"GetInsights; when counts are compared, quote its counting_rule. "
                         f"{_GROUNDING}",
        "tool_names": ("GetInsights",),
    },
)


def make_tools(toolset: str) -> list:
    from langchain_core.tools import tool

    if toolset not in TOOLSETS:
        raise ValueError(f"Unknown toolset '{toolset}'. Choose from {list(TOOLSETS)}.")
    return [tool(fn) for fn in TOOLSETS[toolset]]


def subagent_specs_for(toolset: str) -> tuple:
    return MIRROR_SUBAGENT_SPECS if toolset == "mirror" else SUBAGENT_SPECS


def make_subagents(tools: list, specs: tuple = SUBAGENT_SPECS) -> list[dict]:
    """Partition the toolset into the specialists' subsets by tool name. Tools the toolset does
    not have are skipped; a specialist that would end up with no tools is an error, because the
    orchestrator's prompt promises it exists."""
    by_name = {(getattr(t, "name", None) or getattr(t, "__name__", "")): t for t in tools}
    subagents, empty = [], []
    for spec in specs:
        present = [by_name[n] for n in spec["tool_names"] if n in by_name]
        if not present:
            empty.append(spec["name"])
        subagents.append({"name": spec["name"], "description": spec["description"],
                          "system_prompt": spec["system_prompt"], "tools": present})
    if empty:
        raise ValueError(f"The toolset has no tools for sub-agent(s) {empty}: "
                         f"the subagents architecture needs the compact, analytics or mirror toolset.")
    return subagents


def build_agent(model: str, toolset: str = "compact", tools: list | None = None,
                architecture: str = "flat"):
    """The default backend (StateBackend) keeps the agent's files in graph state, not on the host disk,
    so threads and users don't see each other's files. Call profiles.setup_profiles first.
    architecture "flat" is one agent with every tool; "subagents" mirrors the customer design:
    an orchestrator with no data tools that delegates to task-specific specialists. The mirror
    toolset gets the customer's own three specialist roles."""
    from deepagents import create_deep_agent

    tools = tools if tools is not None else make_tools(toolset)
    if architecture == "flat":
        return create_deep_agent(model=model, tools=tools, system_prompt=SYSTEM_PROMPT)
    if architecture != "subagents":
        raise ValueError(f"Unknown architecture '{architecture}'. Choose from {ARCHITECTURES}.")
    return create_deep_agent(
        model=model,
        tools=[],
        subagents=make_subagents(tools, subagent_specs_for(toolset)),
        system_prompt=MIRROR_ORCHESTRATOR_PROMPT if toolset == "mirror" else ORCHESTRATOR_PROMPT,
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


def make_tool_recorder():
    """Callback that records every tool call in order, across the main thread and sub-agent
    threads (callbacks propagate to child runs, which message inspection does not cover).
    The trajectory evaluators need the call names, their arguments, and which specialists
    the orchestrator delegated to (task calls carry subagent_type)."""
    import json as _json

    from langchain_core.callbacks import BaseCallbackHandler

    class ToolCallRecorder(BaseCallbackHandler):
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def on_tool_start(self, serialized, input_str, *, inputs=None, **kwargs) -> None:
            args = inputs if isinstance(inputs, dict) else None
            if args is None:
                try:
                    parsed = _json.loads(input_str)
                    args = parsed if isinstance(parsed, dict) else {}
                except (TypeError, ValueError):
                    args = {}
            self.calls.append({"name": (serialized or {}).get("name") or "", "args": args})

    return ToolCallRecorder()


def subagent_sequence(calls: list[dict]) -> list[str]:
    """The specialists delegated to, in order, from the recorded task calls."""
    return [
        str(c["args"].get("subagent_type") or c["args"].get("name") or "")
        for c in calls if c.get("name") == "task"
    ]


async def run_question(agent, question: str, recursion_limit: int = 60, timeout_s: float | None = 600) -> dict:
    """Never raises: SLM failure modes (recursion limit, malformed tool calls, server errors) are
    returned as an error so an experiment scores them as failures instead of stopping.
    timeout_s bounds the whole run: an LLM HTTP call that never returns (a dead connection after
    the machine sleeps, a wedged server) would otherwise block the experiment forever.
    ttft_s is the time to the first token the model streams (text or tool call): the
    operator-perceived responsiveness of an integrated chat, as opposed to latency_s, the full
    run. None when the provider does not stream.
    total_tokens from summarize_run covers the main thread only; the usage callback sees every
    model call including sub-agents, so its total replaces it whenever the provider reports usage."""
    import asyncio

    from langchain_core.callbacks import UsageMetadataCallbackHandler

    start = time.perf_counter()
    ttft: float | None = None
    state: dict | None = None
    usage_cb = UsageMetadataCallbackHandler()
    recorder = make_tool_recorder()

    async def _run() -> None:
        nonlocal ttft, state
        async for mode, chunk in agent.astream(
            {"messages": [{"role": "user", "content": question}]},
            config={"recursion_limit": recursion_limit, "callbacks": [usage_cb, recorder]},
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
    # All threads, in order, with arguments: what the trajectory evaluators check. The task
    # tool's own calls are included; the names list keeps main-thread continuity.
    out["tool_call_details"] = recorder.calls
    out["subagents"] = subagent_sequence(recorder.calls)
    all_calls = sum(
        u.get("total_tokens") or (u.get("input_tokens", 0) + u.get("output_tokens", 0))
        for u in usage_cb.usage_metadata.values()
    )
    if all_calls:
        out["total_tokens"] = all_calls
    return out
