"""Latency under concurrency, for hardware sizing (model size x context x concurrent users).

uv run python -m site_ops.evals.load_test --levels 1,2,4,8 --per-level 8
Set OLLAMA_NUM_PARALLEL on the Ollama server to at least the highest level, or requests queue.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from statistics import median

from site_ops.agent import build_agent, run_question
from site_ops.config import load_settings
from site_ops.evals.dataset import build_examples
from site_ops.evals.evaluators import _p95
from site_ops.profiles import VARIANTS, setup_profiles


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model")
    p.add_argument("--frontier", action="store_true")
    p.add_argument("--toolset", choices=["raw", "compact"])
    p.add_argument("--variant", choices=VARIANTS)
    p.add_argument("--levels", default="1,2,4,8", help="comma-separated concurrency levels")
    p.add_argument("--per-level", type=int, default=8, help="runs per level")
    args = p.parse_args()
    s = load_settings(toolset=args.toolset, variant=args.variant)
    model = args.model or (s.frontier_model if args.frontier else s.model)
    if not model:
        sys.exit("Set MODEL / FRONTIER_MODEL in .env, or pass --model provider:model")
    setup_profiles(model, s.variant, s.ollama_base_url, s.num_ctx, s.num_predict)
    agent = build_agent(model, s.toolset)
    questions = [ex["inputs"]["question"] for ex in build_examples()]

    print(f"model={model} toolset={s.toolset} variant={s.variant}")
    print(f"{'conc':>5} {'runs':>5} {'p50_s':>7} {'p95_s':>7} {'runs/min':>9} {'errors':>7}")
    for level in [int(x) for x in args.levels.split(",")]:
        sem = asyncio.Semaphore(level)
        outs: list[dict] = []

        async def one(q: str) -> None:
            async with sem:
                outs.append(await run_question(agent, q, s.recursion_limit, s.run_timeout_s))

        t0 = time.perf_counter()
        await asyncio.gather(*(one(questions[i % len(questions)]) for i in range(args.per_level)))
        wall = time.perf_counter() - t0
        lat = [o["latency_s"] for o in outs]
        errors = sum(1 for o in outs if o["error"])
        print(f"{level:>5} {len(outs):>5} {median(lat):>7.1f} {_p95(lat):>7.1f} {len(outs) / wall * 60:>9.1f} "
              f"{errors:>7}")


if __name__ == "__main__":
    asyncio.run(main())
