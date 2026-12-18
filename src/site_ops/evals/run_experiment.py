"""Run one experiment: one model, one toolset, one harness variant, k repetitions.

Change one thing per experiment. Examples:
  uv run python -m site_ops.evals.run_experiment --frontier --toolset raw --variant default
  uv run python -m site_ops.evals.run_experiment --toolset raw --variant default
  uv run python -m site_ops.evals.run_experiment --toolset compact --variant slm --reps 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path

from site_ops.agent import ARCHITECTURES, build_agent, make_tools, run_question
from site_ops.config import load_settings
from site_ops.evals.dataset import DATASET_NAME
from site_ops.evals.evaluators import EVALUATORS, format_report, stability_report
from site_ops.profiles import VARIANTS, setup_profiles
from site_ops.toolsets import TOOLSETS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="provider:model; defaults to MODEL (or FRONTIER_MODEL with --frontier)")
    p.add_argument("--frontier", action="store_true", help="use FRONTIER_MODEL")
    p.add_argument("--toolset", choices=list(TOOLSETS))
    p.add_argument("--variant", choices=VARIANTS)
    p.add_argument("--architecture", choices=ARCHITECTURES, default="flat",
                   help="flat: one agent with every tool; subagents: an orchestrator delegating "
                        "to task specialists (the customer design)")
    p.add_argument("--reps", type=int, default=4, help="repetitions per example")
    p.add_argument("--concurrency", type=int, default=1, help="parallel runs; keep 1 for quality runs on one GPU")
    p.add_argument("--transport", choices=["inprocess", "mcp"], default="inprocess",
                   help="mcp starts the mock MCP server over stdio")
    p.add_argument("--dataset", default=DATASET_NAME)
    p.add_argument("--limit", type=int, help="only the first N examples (quick checks)")
    p.add_argument("--prefix", help="experiment name prefix")
    return p.parse_args()


def _gpu_name() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


async def _mcp_tools(toolset: str, stack: AsyncExitStack) -> list:
    from langchain.mcp import MCPAdapter

    config = {"mcpServers": {"site": {
        "command": sys.executable,
        "args": ["-m", "site_ops.mcp_server"],
        "env": {"TOOLSET": toolset, "PATH": os.environ.get("PATH", "")},
    }}}
    adapter = await stack.enter_async_context(MCPAdapter(config))
    return await adapter.list_tools()


async def _warm_up(model: str, base_url: str, num_ctx: int, num_predict: int) -> None:
    """Load the model into GPU memory with the same num_ctx, so the first example isn't slow."""
    from langchain.chat_models import init_chat_model

    from site_ops.profiles import ollama_client_headers

    kwargs: dict = {"base_url": base_url, "num_ctx": num_ctx, "num_predict": num_predict}
    headers = ollama_client_headers()
    if headers:
        kwargs["client_kwargs"] = {"headers": headers}
    llm = init_chat_model(model, **kwargs)
    await llm.ainvoke("Reply with OK.")


async def main() -> None:
    args = parse_args()
    s = load_settings(toolset=args.toolset, variant=args.variant)
    model = args.model or (s.frontier_model if args.frontier else s.model)
    if not model:
        sys.exit("Set MODEL / FRONTIER_MODEL in .env, or pass --model provider:model")
    setup_profiles(model, s.variant, s.ollama_base_url, s.num_ctx, s.num_predict)

    from langsmith import Client

    client = Client()
    data = list(client.list_examples(dataset_name=args.dataset, limit=args.limit)) if args.limit else args.dataset
    evaluators = list(EVALUATORS)
    if s.judge_model:
        from site_ops.evals.judge import make_aspect_judge, make_judge

        evaluators.append(make_judge(s.judge_model))
        evaluators.append(make_aspect_judge(s.judge_model))
    short = model.split(":", 1)[-1].replace("/", "-").replace(":", "-")
    arch_tag = "" if args.architecture == "flat" else f"-{args.architecture}"
    prefix = args.prefix or f"{short}-{s.toolset}-{s.variant}{arch_tag}"
    metadata = {k: v for k, v in {
        "model": model, "toolset": s.toolset, "harness_variant": s.variant,
        "architecture": args.architecture, "transport": args.transport,
        "repetitions": args.reps, "concurrency": args.concurrency, "dataset": args.dataset,
        "num_ctx": s.num_ctx if model.startswith("ollama:") else None, "gpu": _gpu_name(),
    }.items() if v is not None}

    records = []
    async with AsyncExitStack() as stack:
        tools = await _mcp_tools(s.toolset, stack) if args.transport == "mcp" else make_tools(s.toolset)
        agent = build_agent(model, s.toolset, tools=tools, architecture=args.architecture)
        if model.startswith("ollama:"):
            print("Warming up the model ...")
            await _warm_up(model, s.ollama_base_url, s.num_ctx, s.num_predict)

        async def target(inputs: dict) -> dict:
            out = await run_question(agent, inputs["question"], s.recursion_limit, s.run_timeout_s)
            # The subagent-order evaluator must know a flat run cannot delegate.
            out["architecture"] = args.architecture
            return out

        results = await client.aevaluate(
            target, data=data, evaluators=evaluators, experiment_prefix=prefix,
            num_repetitions=args.reps, max_concurrency=args.concurrency, metadata=metadata,
        )
        # A prompt within 10% of num_ctx almost certainly overflowed: Ollama truncates
        # silently, so the flag separates "model got the full context and failed" from
        # "model never saw the whole prompt".
        ctx_limit = int(0.9 * s.num_ctx) if model.startswith("ollama:") else None
        async for row in results:
            scores = {r.key: r.score for r in row["evaluation_results"]["results"]}
            out = row["run"].outputs or {}
            peak = out.get("peak_input_tokens")
            records.append({
                "example_id": str(row["example"].id),
                "question": row["example"].inputs.get("question"),
                "correct": scores.get("correct", 0),
                "tool_calls": out.get("n_tool_calls"),
                "latency_s": out.get("latency_s"),
                "ttft_s": out.get("ttft_s"),
                "total_tokens": out.get("total_tokens"),
                "error": out.get("error"),
                "peak_input_tokens": peak,
                "truncated": bool(ctx_limit and peak and peak >= ctx_limit),
            })

    report = stability_report(records)
    print(f"\nExperiment: {getattr(results, 'experiment_name', prefix)}  ({json.dumps(metadata)})\n")
    print(format_report(report))
    Path("results").mkdir(exist_ok=True)
    path = Path("results") / f"{prefix}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps({"metadata": metadata, **report}, indent=2))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    asyncio.run(main())
