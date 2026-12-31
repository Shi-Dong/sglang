"""River-1 (``river_1``): Inkling-shaped hybrid cache geometry, own field names.

Every layer keeps short-conv state next to its KV, and layers alternate between a
sliding window and global attention with different KV head counts. That is the cache
layout the Inkling stack already serves, so this config derives from it and only
translates the checkpoint's field names.
"""

from typing import Any, Optional

import torch
from transformers import CONFIG_MAPPING

from sglang.srt.configs.inkling import (
    InklingConvCacheParams,
    InklingConvStateShape,
    InklingModelConfig,
    InklingStateDType,
)
from sglang.srt.runtime_context import get_parallel


class River1Config(InklingModelConfig):
    model_type = "river_1"

    def __init__(
        self,
        *,
        vocab_size: int = 128256,
        hidden_size: int = 8192,
        num_hidden_layers: int = 62,
        num_attention_heads: int = 64,
        head_dim: int = 128,
        local_kv_heads: int = 16,
        global_every: int = 4,
        final_layer_global: bool = True,
        global_mla_projected: bool = True,
        global_mla_latent_dim: int = 512,
        global_mla_kv_heads: int = 32,
        global_mla_head_dim: int = 128,
        global_ssmax: bool = True,
        global_ssmax_clipped: bool = True,
        sliding_window: int = 2048,
        rope_theta: float = 10000.0,
        rotary_dim: int = 64,
        rope_on_global_layers: bool = False,
        qk_norm_eps: float = 1e-6,
        qk_mult: float = 1.3,
        exclusive_self_attention_eps: float = 1e-6,
        short_conv_kernel: int = 4,
        layer_norm_eps: float = 1e-5,
        gated_norm_rank: int = 128,
        mhc_streams: int = 4,
        mhc_sinkhorn_iters: int = 20,
        mhc_eps: float = 1e-6,
        mhc_pre_simplex: bool = True,
        mhc_post_softcap: Optional[float] = 3.0,
        mhc_pre_softcap: Optional[float] = None,
        num_experts: int = 1536,
        num_experts_per_token: int = 16,
        expert_intermediate_size: int = 2048,
        latent_dim: int = 4096,
        num_shared_experts: int = 2,
        shared_expert_intermediate_size: int = 4096,
        dense_layers: int = 0,
        router_fp32_first_layers: int = 1,
        router_combine_sum: float = 2.5,
        router_combine_eps: float = 1e-9,
        max_position_embeddings: int = 1048576,
        engram_config: Optional[dict[str, Any]] = None,
        engram_file: str = "engram.json",
        **kwargs: Any,
    ) -> None:
        unsupported = {
            "dense_layers": dense_layers != 0,
            "global_mla_projected": not global_mla_projected,
            "global_mla_head_dim": global_mla_head_dim != head_dim,
            "mhc_pre_simplex": not mhc_pre_simplex,
            "mhc_streams": mhc_streams != 4,
            "mhc_post_softcap": mhc_post_softcap is None,
            "mhc_pre_softcap": mhc_pre_softcap is not None,
            "rope_on_global_layers": rope_on_global_layers,
            "global_ssmax": not (global_ssmax and global_ssmax_clipped),
        }
        if bad := [name for name, is_bad in unsupported.items() if is_bad]:
            raise ValueError(f"River-1: unsupported config values for {bad}")
        local_layer_ids = [
            i
            for i in range(num_hidden_layers)
            if (i + 1) % global_every != 0
            and not (final_layer_global and i + 1 == num_hidden_layers)
        ]
        self.local_kv_heads = local_kv_heads
        self.global_every = global_every
        self.final_layer_global = final_layer_global
        self.global_mla_latent_dim = global_mla_latent_dim
        self.global_mla_kv_heads = global_mla_kv_heads
        self.sliding_window = sliding_window
        self.rope_theta = rope_theta
        self.rotary_dim = rotary_dim
        self.qk_norm_eps = qk_norm_eps
        self.qk_mult = qk_mult
        self.exclusive_self_attention_eps = exclusive_self_attention_eps
        self.short_conv_kernel = short_conv_kernel
        self.layer_norm_eps = layer_norm_eps
        self.gated_norm_rank = gated_norm_rank
        self.mhc_streams = mhc_streams
        self.mhc_sinkhorn_iters = mhc_sinkhorn_iters
        self.mhc_eps = mhc_eps
        self.mhc_post_softcap = mhc_post_softcap
        self.num_experts_per_token = num_experts_per_token
        self.expert_intermediate_size = expert_intermediate_size
        self.latent_dim = latent_dim
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.router_fp32_first_layers = router_fp32_first_layers
        self.router_combine_sum = router_combine_sum
        self.router_combine_eps = router_combine_eps
        self.max_position_embeddings = max_position_embeddings
        self.engram_config = engram_config
        self.engram_file = engram_file
        # Read by ModelConfig: turns on the per-request n-gram history.
        self.engram_layer_ids = (
            tuple(int(i) for i in engram_config["layers"]) if engram_config else ()
        )
        # Fields the base class derives; a config round-trip passes them back in.
        for name in (
            "num_key_value_heads",
            "swa_num_key_value_heads",
            "local_layer_ids",
            "sliding_window_size",
            "rms_norm_eps",
            "use_sconv",
            "sconv_kernel_size",
            "n_routed_experts",
            "n_shared_experts",
            "num_experts_per_tok",
            "intermediate_size",
            "num_nextn_predict_layers",
            "global_kv_heads",
            "engram_layer_ids",
        ):
            kwargs.pop(name, None)
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=expert_intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=global_mla_kv_heads,
            head_dim=head_dim,
            local_layer_ids=local_layer_ids,
            sliding_window_size=sliding_window,
            swa_num_key_value_heads=local_kv_heads,
            rms_norm_eps=layer_norm_eps,
            use_sconv=True,
            sconv_kernel_size=short_conv_kernel,
            n_routed_experts=num_experts,
            n_shared_experts=num_shared_experts,
            num_experts_per_tok=num_experts_per_token,
            num_nextn_predict_layers=0,
            **kwargs,
        )

    def is_global_layer(self, layer_id: int) -> bool:
        return layer_id not in self.local_layer_ids

    @property
    def mamba2_cache_params(self) -> InklingConvCacheParams:
        """Conv streams, in River1ConvStream order. The global layers convolve the
        MLA latent, which every attention-TP rank holds in full."""
        try:
            tp_size = get_parallel().attn_tp_size
        except (AssertionError, RuntimeError):
            tp_size = 1
        conv_len = self.short_conv_kernel - 1
        return InklingConvCacheParams(
            shape=InklingConvStateShape(
                conv=[
                    (conv_len, self.local_kv_heads // tp_size * self.head_dim),
                    (conv_len, self.global_mla_latent_dim),
                    (conv_len, self.hidden_size),
                    (conv_len, self.hidden_size),
                ],
                temporal=(0, 0, 0),
            ),
            layers=self.conv_layer_ids,
            dtype=InklingStateDType(conv=torch.bfloat16, temporal=torch.bfloat16),
        )


CONFIG_MAPPING.register("river_1", River1Config, exist_ok=True)
