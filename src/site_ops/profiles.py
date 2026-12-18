"""Harness and provider profiles: one agent codebase, tuned per model.

create_deep_agent resolves a harness profile from the model string when the graph is
built. Variants here register a profile under the exact "provider:model" key, so the
same variant can be tried on the SLM and on the frontier model (does the SLM tuning
also help the frontier model, or hurt it?).

Profiles are process-global. Run one variant per process (run_experiment does).
"""

from __future__ import annotations

import json
import os

VARIANTS = ("default", "slm")

SLM_SUFFIX = """\
How to work:
- Call one tool at a time and read the result before the next call.
- Prefer search_alarms with filters, find_equipment and get_equipment_context over listing everything.
- For "why" questions, call get_equipment_context and check upstream_active_alarms.
- Answer in at most 6 lines. Use exact equipment IDs from tool results. Say if an alarm is active or cleared."""

# Built-in filesystem tools the SLM variant hides. read_file, ls, grep and glob stay, so
# large tool results that the harness offloads to the virtual filesystem stay readable.
_SLM_EXCLUDED = frozenset({"execute", "write_file", "edit_file", "delete"})


def register_ollama_provider(
    base_url: str, num_ctx: int, temperature: float | None = None, num_predict: int = 8192
) -> None:
    """Ollama defaults to a small context window and silently truncates prompts beyond it.
    Set num_ctx explicitly for every Ollama model the agent builds. num_predict caps one
    response: a thinking SLM can spiral into endless generation, and the cap turns that into
    a bounded bad step instead of a run that lives until the timeout.
    temperature is left to the model's own defaults unless given: greedy decoding (0.0) makes
    thinking models loop (Qwen explicitly warns against it), and it did on CUDA."""
    from deepagents import ProviderProfile, register_provider_profile

    # Without a model profile, Deep Agents sizes context management for 200k-token frontier
    # models (summarization at 170k) while Ollama truncates silently at num_ctx. The profile
    # makes summarization fire at 85% of the window the model actually has.
    kwargs: dict = {
        "base_url": base_url, "num_ctx": num_ctx, "num_predict": num_predict,
        "profile": {"max_input_tokens": num_ctx},
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    headers = ollama_client_headers()
    if headers:
        kwargs["client_kwargs"] = {"headers": headers}
    register_provider_profile("ollama", ProviderProfile(init_kwargs=kwargs))


def ollama_client_headers() -> dict:
    """Extra HTTP headers a remote Ollama endpoint needs (e.g. Modal proxy auth):
    either OLLAMA_CLIENT_HEADERS as a JSON object, or MODAL_KEY/MODAL_SECRET directly.
    Every client that talks to the endpoint must send them, warm-up calls included."""
    headers: dict = {}
    headers_json = os.environ.get("OLLAMA_CLIENT_HEADERS")
    if headers_json:
        headers.update(json.loads(headers_json))
    if os.environ.get("MODAL_KEY") and os.environ.get("MODAL_SECRET"):
        headers.setdefault("Modal-Key", os.environ["MODAL_KEY"])
        headers.setdefault("Modal-Secret", os.environ["MODAL_SECRET"])
    return headers


def apply_variant(variant: str, model: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown harness variant '{variant}'. Choose from {VARIANTS}.")
    if variant == "default":
        return  # keep Deep Agents' built-in profile for this model
    from deepagents import GeneralPurposeSubagentProfile, HarnessProfile, register_harness_profile

    register_harness_profile(
        model,
        HarnessProfile(
            system_prompt_suffix=SLM_SUFFIX,
            excluded_tools=_SLM_EXCLUDED,
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )


def setup_profiles(
    model: str, variant: str, ollama_base_url: str, num_ctx: int, num_predict: int = 8192
) -> None:
    if model.startswith("ollama:"):
        register_ollama_provider(ollama_base_url, num_ctx, num_predict=num_predict)
    apply_variant(variant, model)
