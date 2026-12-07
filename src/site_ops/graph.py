"""Graph entry point for Agent Server (see langgraph.json). Configured from the environment.

Absolute imports on purpose: Agent Server loads this file by path, not as part of the package.
"""

from site_ops.agent import build_agent
from site_ops.config import load_settings
from site_ops.profiles import setup_profiles

_settings = load_settings()
if not _settings.model:
    raise RuntimeError("Set MODEL (provider:model) in the environment, for example an ollama: model.")
setup_profiles(_settings.model, _settings.variant, _settings.ollama_base_url, _settings.num_ctx, _settings.num_predict)

graph = build_agent(_settings.model, _settings.toolset)
