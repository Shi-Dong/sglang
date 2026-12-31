"""Config-time override declarations for River-1."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view


@_register_for("River1ForCausalLM")
def _river1_overrides(server_args: Any, hf_config: Any) -> dict:
    """River-1 shares Inkling's cache layout, so it needs the same extra-buffer
    conv-state strategy; an explicit server argument still wins."""
    cfg = resolving_view(server_args)
    overrides: dict[str, Any] = {}
    if cfg.swa_full_tokens_ratio is None:
        overrides["swa_full_tokens_ratio"] = 0.1
    if cfg.mamba_full_memory_ratio is None:
        overrides["mamba_full_memory_ratio"] = 0.3
    if cfg.mamba_radix_cache_strategy == "auto":
        overrides["mamba_radix_cache_strategy"] = "extra_buffer"
    if not cfg.disable_radix_cache:
        overrides["uses_mamba_radix_cache"] = True
    return overrides
