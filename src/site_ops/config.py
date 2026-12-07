"""Settings from the environment (.env). Command-line flags override them."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    model: str
    frontier_model: str
    toolset: str
    variant: str
    ollama_base_url: str
    num_ctx: int
    num_predict: int
    recursion_limit: int
    run_timeout_s: float
    judge_model: str | None


def load_settings(**overrides) -> Settings:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    env = os.environ.get
    values = {
        "model": env("MODEL", ""),
        "frontier_model": env("FRONTIER_MODEL", ""),
        "toolset": env("TOOLSET", "compact"),
        "variant": env("HARNESS_VARIANT", "default"),
        "ollama_base_url": env("OLLAMA_BASE_URL", "http://localhost:11434"),
        "num_ctx": int(env("OLLAMA_NUM_CTX", "32768")),
        "num_predict": int(env("OLLAMA_NUM_PREDICT", "8192")),
        "recursion_limit": int(env("RECURSION_LIMIT", "60")),
        "run_timeout_s": float(env("RUN_TIMEOUT_S", "600")),
        "judge_model": env("JUDGE_MODEL") or None,
    }
    values.update({k: v for k, v in overrides.items() if v is not None})
    return Settings(**values)
