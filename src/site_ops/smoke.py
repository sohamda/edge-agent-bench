"""Ask one question and print the answer, tool calls and latency.

uv run python -m site_ops.smoke [--frontier] [--model provider:model] [--toolset compact] [--variant slm]
                                [--architecture subagents]
"""

import argparse
import asyncio
import json
import sys

from site_ops.agent import ARCHITECTURES, build_agent, run_question
from site_ops.config import load_settings
from site_ops.profiles import VARIANTS, setup_profiles
from site_ops.toolsets import TOOLSETS

DEFAULT_QUESTION = "Room B-3-04 is too warm. Trace the equipment that supplies it and tell me where the fault is."


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model")
    p.add_argument("--frontier", action="store_true", help="use FRONTIER_MODEL instead of MODEL")
    p.add_argument("--toolset", choices=list(TOOLSETS))
    p.add_argument("--variant", choices=VARIANTS)
    p.add_argument("--architecture", choices=ARCHITECTURES, default="flat")
    p.add_argument("--question", default=DEFAULT_QUESTION)
    args = p.parse_args()
    s = load_settings(toolset=args.toolset, variant=args.variant)
    model = args.model or (s.frontier_model if args.frontier else s.model)
    if not model:
        sys.exit("Set MODEL or FRONTIER_MODEL in .env, or pass --model provider:model")
    setup_profiles(model, s.variant, s.ollama_base_url, s.num_ctx, s.num_predict)
    agent = build_agent(model, s.toolset, architecture=args.architecture)
    out = await run_question(agent, args.question, s.recursion_limit, s.run_timeout_s)
    print(json.dumps({"model": model, "toolset": s.toolset, "variant": s.variant,
                      "architecture": args.architecture, **out}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
