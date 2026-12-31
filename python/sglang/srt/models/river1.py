"""River-1 (https://huggingface.co/riverai-org/River-1-Base).

Parameters keep the checkpoint's ``[in, out]`` orientation and are applied as
``x @ w``. Attention and the shared experts are sharded over the attention-TP group;
the router and the latent projections are replicated and split by token rows
instead. Routed experts are sharded over the full TP group, one block per rank.

Projections run in BF16. The checkpoint authors' evaluation contract (NVFP4 / MXFP8
fake quantization of the projections) is not applied.
"""

import enum
import functools
import json
import logging
import math
import os
from collections.abc import Iterable
from typing import Optional

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from sglang.srt.configs.river1 import River1Config
from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
from sglang.srt.layers.engram import EngramHasher, _HostTable
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.inkling_common.sconv import ShortConvolution
from sglang.srt.models.river1_kernels import gather_bf16_rows, mhc_coefficients
from sglang.srt.runtime_context import get_model, get_parallel

logger = logging.getLogger(__name__)

# NCCL gathers and reduce-scatters around a ring, whose latency grows with the rank
# count, while all-reduce has a tree. Up to this many rows the tree wins.
SMALL_EXCHANGE_ROWS = int(os.environ.get("RIVER_SMALL_ROWS", 1024))
EXPERT_ROWS = 4096
SSMAX_LENGTH = 2048.0
SSMAX_CLIP_DIVISOR = 3.0
SSMAX_EXPONENT = 0.1


class River1ConvStream(enum.IntEnum):
    """Index into River1Config.mamba2_cache_params.shape.conv."""

    LOCAL_KEY = 0
    GLOBAL_LATENT = 1
    ATTN = 2
    MLP = 3


def _param(*shape: int, dtype: torch.dtype = torch.bfloat16) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)


def _short_conv(
    dim: int, stream: River1ConvStream, layer_id: int, config: River1Config
):
    return ShortConvolution(
        dim,
        config.short_conv_kernel,
        sconv_type=stream,
        use_residual=False,
        layer_id=layer_id,
    )


def _rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float):
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


class River1GatedNorm(nn.Module):
    """RMSNorm scaled by a low-rank sigmoid gate of its own output."""

    def __init__(self, config: River1Config):
        super().__init__()
        self.eps = config.layer_norm_eps
        self.weight = _param(config.hidden_size)
        self.gate_down = _param(config.hidden_size, config.gated_norm_rank)
        self.gate_up = _param(config.gated_norm_rank, config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = _rms_norm(x, self.weight, self.eps)
        return y * torch.sigmoid(F.silu(y @ self.gate_down) @ self.gate_up)


class River1MHC(nn.Module):
    """FP32 controller of the 4 residual streams around one sublayer."""

    def __init__(self, config: River1Config):
        super().__init__()
        self.config = config
        s = config.mhc_streams
        fp32 = torch.float32
        self.projection = _param(2 * s + s * s, s * config.hidden_size, dtype=fp32)
        self.scale = _param(3, dtype=fp32)
        self.pre_bias = _param(s, dtype=fp32)
        self.post_bias = _param(s, dtype=fp32)
        self.residual_bias = _param(s, s, dtype=fp32)

    def read(self, x: torch.Tensor):
        """[T, 4, H] -> (sublayer input [T, H], write gains, mixing matrix)."""
        c = self.config
        xf = x.float()
        flat = xf.flatten(1)
        inverse = torch.rsqrt(flat.square().mean(-1, keepdim=True) + c.layer_norm_eps)
        mixes = (flat @ self.projection.T) * inverse
        pre, post, comb = mhc_coefficients(
            mixes,
            self.scale,
            self.pre_bias,
            self.post_bias,
            self.residual_bias,
            c.mhc_post_softcap,
            c.mhc_eps,
            c.mhc_sinkhorn_iters,
        )
        return torch.bmm(pre[:, None, :], xf)[:, 0].to(x.dtype), post, comb

    @staticmethod
    def write(x, branch, post, comb) -> torch.Tensor:
        return torch.baddbmm(
            post[:, :, None] * branch.float()[:, None, :],
            comb.transpose(1, 2),
            x.float(),
        ).to(x.dtype)


class River1FinalRead(nn.Module):
    def __init__(self, config: River1Config):
        super().__init__()
        self.eps = config.layer_norm_eps
        s = config.mhc_streams
        self.projection = _param(s, s * config.hidden_size, dtype=torch.float32)
        self.scale = _param(1, dtype=torch.float32)
        self.bias = _param(s, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        flat = xf.flatten(1)
        inverse = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.eps)
        logits = (flat @ self.projection.T) * inverse * self.scale + self.bias
        pre = torch.softmax(logits, dim=-1)
        return torch.bmm(pre[:, None, :], xf)[:, 0].to(x.dtype)


class River1EngramHasher(EngramHasher):
    """The Engram hash with its token map, multipliers and primes read from the
    checkpoint's engram.json instead of derived from the tokenizer."""

    def __init__(self, asset: dict):
        nn.Module.__init__(self)
        algorithm = asset["hash_algorithm"]
        if algorithm != "splitmix64-multiplicative-xor-v1":
            raise ValueError(f"unsupported Engram hash {algorithm!r}")
        layers, heads = asset["layers"], asset["heads"]
        self.max_ngram_size = asset["max_ngram"]
        self.pad_id = asset["pad_compressed_id"]
        primes = torch.tensor([layer["primes"] for layer in layers])
        for name, value in {
            "token_map": torch.tensor(asset["token_map"]),
            "multipliers": torch.tensor([layer["multipliers"] for layer in layers]),
            "primes": primes.view(len(layers), self.max_ngram_size - 1, heads),
            "offsets": torch.tensor([layer["offsets"] for layer in layers]),
        }.items():
            self.register_buffer(name, value, persistent=False)
        self.image_token_id = None
        self.history = None
        self.pad_row = 0
        self._cpu_hash_params = None


def _engram_gate(dot: torch.Tensor) -> torch.Tensor:
    """sigmoid(dot / (dot^2 + 1e-6)^(1/4)), evaluated without overflowing dot^2."""
    m = dot.abs().clamp_min(1e-3)
    sd, se = dot / m, 1e-3 / m
    return torch.sigmoid(dot / torch.sqrt(m * torch.sqrt(sd * sd + se * se)))


class River1Engram(nn.Module):
    """N-gram memory read into every residual stream.

    The BF16 table stays in pinned host memory. Each attention-TP rank holds the
    rows of its own hash columns and the group all-gathers the looked-up rows.
    """

    def __init__(self, config: River1Config, layer_id: int, asset: dict):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.hash_index = config.engram_layer_ids.index(layer_id)
        self.dim = config.engram_config["dim"]
        offsets = asset["layers"][self.hash_index]["offsets"]
        rows = asset["layers"][self.hash_index]["rows"]
        self.columns = len(offsets)
        parallel = get_parallel()
        self.tp_size, rank = parallel.attn_tp_size, parallel.attn_tp_rank
        if self.columns % self.tp_size:
            raise ValueError(
                f"River-1 needs an attention TP size that divides {self.columns}"
            )
        self.local_columns = self.columns // self.tp_size
        self.first_column = rank * self.local_columns
        bounds = [*offsets, rows]
        self.row_lo = bounds[self.first_column]
        self.num_rows = bounds[self.first_column + self.local_columns] - self.row_lo
        self.table = _HostTable(
            "per_rank",
            self.num_rows * self.dim * 2,
            f"river1_engram_{layer_id}",
            parallel.attn_tp_group,
        )
        h, s = config.hidden_size, config.mhc_streams
        self.wkv = _param(self.columns * self.dim, (s + 1) * h)
        self.q = _param(s, h)
        self.k = _param(s, h)

    def load_table(self, source) -> None:
        dst = self.table.bytes.view(torch.bfloat16).view(self.num_rows, self.dim)
        step = 1 << 22
        for lo in range(0, self.num_rows, step):
            hi = min(lo + step, self.num_rows)
            dst[lo:hi].copy_(source[self.row_lo + lo : self.row_lo + hi])
        self.table.dirty = True
        self.table.finish_load(f"layer {self.layer_id}")

    def forward(self, x: torch.Tensor, hash_ids: torch.Tensor) -> torch.Tensor:
        t, s, h = x.shape
        first = self.first_column
        ids = hash_ids[:, self.hash_index, first : first + self.local_columns]
        rows = gather_bf16_rows(
            self.table.device_ptr, ids, self.dim, self.row_lo, self.num_rows
        )
        if self.tp_size > 1:
            gathered = rows.new_empty(self.tp_size * t, self.local_columns, self.dim)
            get_parallel().attn_tp_group.all_gather_into_tensor(gathered, rows)
            rows = gathered.view(self.tp_size, t, -1).transpose(0, 1)
        kv = (rows.reshape(t, -1) @ self.wkv).float().view(t, s + 1, h)
        key, value = kv[:, :s], kv[:, s:]
        xf = x.float()
        eps = self.config.qk_norm_eps
        scale = torch.rsqrt(xf.square().mean(-1) + eps) * torch.rsqrt(
            key.square().mean(-1) + eps
        )
        gains = self.q.float() * self.k.float()
        dot = (xf * gains * key).sum(-1) * scale * h**-0.5
        return (xf + _engram_gate(dot)[..., None] * value).to(x.dtype)


class River1Attention(nn.Module):
    """Sliding-window GQA with partial RoPE, or global projected MLA without
    positions and with length-scaled queries (clipped SSMax).

    The global layers cache the projected K/V, not the latent.
    """

    def __init__(self, config: River1Config, layer_id: int, prefix: str = ""):
        super().__init__()
        self.config = config
        self.is_global = config.is_global_layer(layer_id)
        parallel = get_parallel()
        self.tp_size = parallel.attn_tp_size
        kv_heads = (
            config.global_mla_kv_heads if self.is_global else config.local_kv_heads
        )
        if config.num_attention_heads % self.tp_size or kv_heads % self.tp_size:
            raise ValueError(
                f"attention TP size {self.tp_size} must divide the "
                f"{config.num_attention_heads} query and {kv_heads} KV heads"
            )
        self.head_dim = config.head_dim
        self.heads = config.num_attention_heads // self.tp_size
        self.kv_heads = kv_heads // self.tp_size
        h = config.hidden_size
        kv_dim = self.kv_heads * self.head_dim
        self.norm = River1GatedNorm(config)
        self.w_q = _param(h, self.heads * self.head_dim)
        self.w_o = _param(self.heads * self.head_dim, h)
        self.attn_gate = _param(h, self.heads)
        if self.is_global:
            latent = config.global_mla_latent_dim
            self.w_c = _param(h, latent)
            self.w_k = _param(latent, kv_dim)
            self.w_v = _param(latent, kv_dim)
            self.sconv = _short_conv(
                latent, River1ConvStream.GLOBAL_LATENT, layer_id, config
            )
        else:
            self.w_k = _param(h, kv_dim)
            self.w_v = _param(h, kv_dim)
            self.sconv = _short_conv(
                kv_dim, River1ConvStream.LOCAL_KEY, layer_id, config
            )
        self.attn = RadixAttention(
            self.heads,
            self.head_dim,
            1.0 / math.sqrt(self.head_dim),
            num_kv_heads=self.kv_heads,
            layer_id=layer_id,
            sliding_window_size=-1 if self.is_global else config.sliding_window - 1,
            prefix=add_prefix("attn", prefix),
        )

    def _rotate(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]):
        """RoPE on the first rotary_dim channels, paired as (2i, 2i + 1)."""
        cos, sin = rope
        r = self.config.rotary_dim
        xf = x.float()
        even, odd = xf[..., 0:r:2], xf[..., 1:r:2]
        rotated = torch.stack([even * cos - odd * sin, odd * cos + even * sin], dim=-1)
        return torch.cat([rotated.flatten(-2), xf[..., r:]], dim=-1).to(x.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        rope: tuple[torch.Tensor, torch.Tensor],
        ssmax: torch.Tensor,
    ) -> torch.Tensor:
        c = self.config
        x = self.norm(hidden_states)
        t = x.shape[0]
        q = (x @ self.w_q).view(t, self.heads, self.head_dim)
        if self.is_global:
            latent = self.sconv((x @ self.w_c).contiguous(), positions, forward_batch)
            k, v = latent @ self.w_k, latent @ self.w_v
        else:
            k = self.sconv((x @ self.w_k).contiguous(), positions, forward_batch)
            v = x @ self.w_v
        k = k.view(t, self.kv_heads, self.head_dim)
        q, k = _rms_norm(q, None, c.qk_norm_eps), _rms_norm(k, None, c.qk_norm_eps)
        if not self.is_global:
            q, k = self._rotate(q, rope), self._rotate(k, rope)
        q = q * c.qk_mult
        if self.is_global:
            q = (q.float() * ssmax).to(q.dtype)
        y = self.attn(q.flatten(1), k.flatten(1), v, forward_batch)
        y = y.view(t, self.heads, self.head_dim)

        # Exclusive self-attention: drop the component along the token's own value.
        own = v.view(t, self.kv_heads, self.head_dim).repeat_interleave(
            self.heads // self.kv_heads, dim=1
        )
        coef = (y * own).sum(-1, keepdim=True) / (
            (own * own).sum(-1, keepdim=True) + c.exclusive_self_attention_eps
        )
        gate = torch.sigmoid((x @ self.attn_gate).unsqueeze(-1)) * 2.0
        y = ((y - coef * own) * gate).reshape(t, -1) @ self.w_o
        if self.tp_size > 1:
            y = get_parallel().attn_tp_group.all_reduce(y)
        return y


@functools.cache
def _cross_dp_group() -> Optional[torch.distributed.ProcessGroup]:
    """The ranks holding this rank's attention-TP position in every DP group.
    Collective over the TP group on first use."""
    parallel = get_parallel()
    tp = parallel.attn_tp_size
    if parallel.attn_dp_size == 1 or tp == 1:
        return None
    ranks = parallel.tp_group.ranks
    group, _ = torch.distributed.new_subgroups_by_enumeration(
        [ranks[i::tp] for i in range(tp)], backend="nccl"
    )
    return group


class River1MoE(nn.Module):
    """Latent MoE plus TP-sharded shared experts.

    Every rank of the full TP group routes an equal slice of its DP group's rows.
    The slices (latents, expert ids, weights) are all-gathered, each rank runs its
    own experts on all rows, and a reduce-scatter returns the slices.
    """

    def __init__(self, config: River1Config, layer_id: int, prefix: str = ""):
        super().__init__()
        self.config = config
        self.fp32_router = layer_id < config.router_fp32_first_layers
        parallel = get_parallel()
        self.tp_size = parallel.tp_size
        self.attn_tp_size = parallel.attn_tp_size
        self.attn_tp_rank = parallel.attn_tp_rank
        if parallel.moe_ep_size != self.tp_size:
            raise ValueError(
                f"River-1 needs --ep-size equal to --tp-size, got "
                f"{parallel.moe_ep_size} and {self.tp_size}"
            )
        self.cross_dp_group = _cross_dp_group()
        h, latent = config.hidden_size, config.latent_dim
        self.norm = River1GatedNorm(config)
        self.router = _param(
            h,
            config.num_experts,
            dtype=torch.float32 if self.fp32_router else torch.bfloat16,
        )
        self.router_bias = _param(config.num_experts, dtype=torch.float32)
        self.w_latent_down = _param(h, latent)
        self.w_latent_up = _param(latent, h)
        self.latent_norm = _param(latent)
        shared = config.num_shared_experts * (
            config.shared_expert_intermediate_size // self.attn_tp_size
        )
        self.shared_gate = _param(h, shared)
        self.shared_up = _param(h, shared)
        self.shared_down = _param(shared, h)
        self.experts = FusedMoE(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_token,
            hidden_size=latent,
            intermediate_size=config.expert_intermediate_size,
            layer_id=layer_id,
            params_dtype=torch.bfloat16,
            reduce_results=False,
            prefix=add_prefix("experts", prefix),
            inplace=False,
        )

    def _route(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        if self.fp32_router:
            logits, bias = h.float() @ self.router, self.router_bias
        else:
            logits = (h @ self.router).float()
            bias = self.router_bias.to(torch.bfloat16).float()
        # BF16 logits tie often. The reference breaks ties toward the lower id.
        order = torch.arange(c.num_experts, device=h.device, dtype=torch.float64)
        ranked = (logits + bias).double() - order * 1e-11
        ids = torch.topk(ranked, c.num_experts_per_token, dim=-1).indices
        weights = torch.sigmoid(logits.gather(1, ids))
        total = weights.sum(-1, keepdim=True) + c.router_combine_eps
        return ids.to(torch.int32), (weights * (c.router_combine_sum / total)).to(
            torch.bfloat16
        )

    def _slice_rows(self, num_tokens: int) -> int:
        """Rows each rank contributes: equal on all ranks, set by the largest DP group."""
        if get_parallel().attn_dp_size > 1:
            counts = get_dp_global_num_tokens()
            assert counts is not None and max(counts) >= num_tokens, (
                f"{num_tokens} local rows exceed the published DP counts {counts}"
            )
            num_tokens = max(counts)
        return -(-num_tokens // self.attn_tp_size)

    def _all_gather_rows(self, local: torch.Tensor) -> torch.Tensor:
        group, rows = get_parallel().tp_group, local.shape[0]
        if self.tp_size * rows > SMALL_EXCHANGE_ROWS:
            out = local.new_empty(self.tp_size * rows, local.shape[1])
            if self.cross_dp_group is None:
                group.all_gather_into_tensor(out, local)
                return out
            # Across DP groups first, then inside this one. A DP group normally sits
            # in one node, so each row crosses the network once and fans out on NVLink.
            tp, dp = self.attn_tp_size, self.tp_size // self.attn_tp_size
            peers = local.new_empty(dp * rows, local.shape[1])
            torch.distributed.all_gather_into_tensor(
                peers, local, group=self.cross_dp_group
            )
            get_parallel().attn_tp_group.all_gather_into_tensor(out, peers)
            # [tp, dp, rows] back to the rank-major [dp, tp, rows].
            return out.view(tp, dp, rows, -1).transpose(0, 1).flatten(0, 2)
        # Summed as integers over a zero buffer, which copies the bits exactly.
        out = local.new_zeros(self.tp_size * rows, local.shape[1])
        start = group.rank_in_group * rows
        out[start : start + rows] = local
        return group.all_reduce(out.view(torch.int32)).view(local.dtype)

    def _reduce_scatter_rows(self, partial: torch.Tensor) -> torch.Tensor:
        group, rows = get_parallel().tp_group, partial.shape[0] // self.tp_size
        if partial.shape[0] > SMALL_EXCHANGE_ROWS:
            out = partial.new_empty(rows, partial.shape[1])
            group.reduce_scatter_tensor(out, partial)
            return out
        start = group.rank_in_group * rows
        return group.all_reduce(partial)[start : start + rows]

    def _local_experts(
        self, latent: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        """This rank's experts applied to all gathered rows; other routes add zero."""

        def run(latent, weights, ids):
            return self.experts(latent, StandardTopKOutput(weights, ids, None))

        if (
            latent.shape[0] <= SMALL_EXCHANGE_ROWS
            or torch.cuda.is_current_stream_capturing()
        ):
            return run(latent, weights, ids)
        # The MoE kernel's scratch holds every route of every row it is given, so
        # hand it only the rows that reach a local expert, a bounded number at a time.
        n = self.experts.num_local_experts
        lo = self.experts.moe_ep_rank * n
        out = torch.zeros_like(latent)
        for rows in (
            ((ids >= lo) & (ids < lo + n)).any(-1).nonzero()[:, 0].split(EXPERT_ROWS)
        ):
            if rows.numel():
                out[rows] = run(latent[rows], weights[rows], ids[rows])
        return out

    def _routed_experts(self, h: torch.Tensor, rows: int) -> torch.Tensor:
        """Expert output for this rank's valid rows ``h``, in hidden space."""
        c, k = self.config, self.config.num_experts_per_token
        n = h.shape[0]
        # One BF16 buffer per row: [latent | weights | ids as 2x16 bits].
        packed = torch.zeros(
            rows, c.latent_dim + 3 * k, dtype=torch.bfloat16, device=h.device
        )
        # -1 is the MoE kernels' "no expert": padding rows cost no expert work.
        ids = torch.full((rows, k), -1, device=h.device, dtype=torch.int32)
        if n:
            ids[:n], packed[:n, c.latent_dim : c.latent_dim + k] = self._route(h)
            packed[:n, : c.latent_dim] = _rms_norm(
                h @ self.w_latent_down, self.latent_norm, c.layer_norm_eps
            )
        packed[:, c.latent_dim + k :] = ids.view(torch.bfloat16)
        if self.tp_size > 1:
            packed = self._all_gather_rows(packed)
        latent, weights, ids = packed.split([c.latent_dim, k, 2 * k], dim=-1)
        out = self._local_experts(
            latent.contiguous(),
            weights.float().contiguous(),
            ids.contiguous().view(torch.int32),
        )
        if self.tp_size > 1:
            out = self._reduce_scatter_rows(out)
        return out[:n] @ self.w_latent_up

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        t = hidden_states.shape[0]
        rows = self._slice_rows(t)
        if rows == 0:
            return hidden_states
        start = min(self.attn_tp_rank * rows, t)
        end = min(start + rows, t)
        if t == 0:
            # An idle DP group still serves its experts to the others.
            self._routed_experts(hidden_states, rows)
            return hidden_states
        h = self.norm(hidden_states)
        out = (F.silu(h @ self.shared_gate) * (h @ self.shared_up)) @ self.shared_down
        out[start:end] += self._routed_experts(h[start:end], rows)
        if self.attn_tp_size > 1:
            out = get_parallel().attn_tp_group.all_reduce(out)
        return out


class River1DecoderLayer(nn.Module):
    def __init__(
        self, config: River1Config, layer_id: int, asset: Optional[dict], prefix: str
    ):
        super().__init__()
        self.layer_id = layer_id
        self.engram = (
            River1Engram(config, layer_id, asset)
            if layer_id in config.engram_layer_ids
            else None
        )
        h = config.hidden_size
        self.attn_mhc = River1MHC(config)
        self.self_attn = River1Attention(config, layer_id, add_prefix("attn", prefix))
        self.sconv_attn = _short_conv(h, River1ConvStream.ATTN, layer_id, config)
        self.mlp_mhc = River1MHC(config)
        self.mlp = River1MoE(config, layer_id, add_prefix("mlp", prefix))
        self.sconv_mlp = _short_conv(h, River1ConvStream.MLP, layer_id, config)

    def forward(self, x, positions, forward_batch, rope, ssmax, hash_ids):
        if self.engram is not None:
            x = self.engram(x, hash_ids)
        read, post, comb = self.attn_mhc.read(x)
        branch = self.self_attn(read, positions, forward_batch, rope, ssmax)
        branch = self.sconv_attn(branch, positions, forward_batch)
        x = self.attn_mhc.write(x, branch, post, comb)
        read, post, comb = self.mlp_mhc.read(x)
        branch = self.sconv_mlp(self.mlp(read), positions, forward_batch)
        return self.mlp_mhc.write(x, branch, post, comb)


class River1Model(nn.Module):
    def __init__(self, config: River1Config, prefix: str = ""):
        super().__init__()
        self.config = config
        asset = None
        if config.engram_layer_ids:
            path = os.path.join(get_model().model_path, config.engram_file)
            with open(path) as f:
                asset = json.load(f)
            if tuple(e["layer"] for e in asset["layers"]) != config.engram_layer_ids:
                raise ValueError(f"{path} does not match the config's Engram layers")
        self.engram_hasher = River1EngramHasher(asset) if asset else None
        self.token_embed = _param(config.vocab_size, config.hidden_size)
        self.embed_norm = River1GatedNorm(config)
        self.layers = nn.ModuleList(
            River1DecoderLayer(config, i, asset, add_prefix(f"layers.{i}", prefix))
            for i in range(config.num_hidden_layers)
        )
        self.final_read = River1FinalRead(config)
        self.final_norm = River1GatedNorm(config)
        half = config.rotary_dim // 2
        self.register_buffer(
            "rope_freqs",
            config.rope_theta ** (-torch.arange(half, dtype=torch.float64) / half),
            persistent=False,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_idle() or input_ids.shape[0] == 0:
            hidden = self.token_embed.new_empty(0, self.config.hidden_size)
            for layer in self.layers:
                layer.mlp(hidden)
            return self.token_embed.new_zeros(
                input_ids.shape[0], self.config.hidden_size
            )
        embeds = (
            F.embedding(input_ids, self.token_embed)
            if input_embeds is None
            else input_embeds
        )
        x = self.embed_norm(embeds)
        x = x[:, None, :].repeat(1, self.config.mhc_streams, 1)
        hash_ids = (
            self.engram_hasher(input_ids, forward_batch) if self.engram_hasher else None
        )
        angles = positions.to(torch.float64)[:, None] * self.rope_freqs
        rope = angles.cos().float()[:, None], angles.sin().float()[:, None]
        base = 1.0 + (positions.float() + 1.0) / SSMAX_LENGTH
        ssmax = (base / SSMAX_CLIP_DIVISOR).pow(SSMAX_EXPONENT).clamp_min(1.0)
        for layer in self.layers:
            x = layer(x, positions, forward_batch, rope, ssmax[:, None, None], hash_ids)
        return self.final_norm(self.final_read(x))


class River1ForCausalLM(nn.Module):
    def __init__(
        self,
        config: River1Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        if quant_config is not None:
            raise ValueError("River-1 is served in BF16 only")
        self.config = config
        self.model = River1Model(config, add_prefix("model", prefix))
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("lm_head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)

    def get_attention_sliding_window_size(self) -> int:
        return self.config.sliding_window - 1

    def get_num_kv_cache_layers(self) -> int:
        return self.config.num_hidden_layers

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Read this rank's slices straight from the safetensors files.

        ``weights`` is left unread: it yields whole tensors, and a layer's expert
        projection alone is 26 GB.
        """
        del weights
        River1Loader(self, get_model().model_path).load()


class River1Loader:
    def __init__(self, model: River1ForCausalLM, path: str):
        self.model = model
        self.path = path
        self.device = model.lm_head.weight.device
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        self.files: dict = {}
        self.used: set[str] = set()
        self.filled: set[int] = set()
        self.tp_rank = get_parallel().attn_tp_rank
        # A node may hold only its own experts' bytes ({tensor: [first, end)}).
        partial = os.path.join(path, "partial_experts.json")
        self.partial: dict[str, list[int]] = {}
        if os.path.exists(partial):
            with open(partial) as f:
                self.partial = json.load(f)

    def source(self, name: str):
        self.used.add(name)
        file = self.weight_map[name]
        if file not in self.files:
            self.files[file] = safe_open(os.path.join(self.path, file), "pt")
        return self.files[file].get_slice(name)

    def fill(self, param: torch.Tensor, value: torch.Tensor) -> None:
        if param.shape != value.shape or param.dtype != value.dtype:
            raise ValueError(
                f"shape mismatch: {param.shape} {param.dtype} vs "
                f"{value.shape} {value.dtype}"
            )
        param.data.copy_(value)
        self.filled.add(id(param))

    def full(self, param: torch.Tensor, name: str) -> None:
        self.fill(param, self.source(name)[:])

    def shard(self, param: torch.Tensor, name: str, dim: int) -> None:
        source, n = self.source(name), param.shape[dim]
        lo = self.tp_rank * n
        self.fill(param, source[lo : lo + n] if dim == 0 else source[:, lo : lo + n])

    def gated_norm(self, norm: River1GatedNorm, prefix: str) -> None:
        self.full(norm.weight, f"{prefix}.norm.weight")
        self.full(norm.gate_down, f"{prefix}.gated_norm.w_down")
        self.full(norm.gate_up, f"{prefix}.gated_norm.w_up")

    def mhc(self, mhc: River1MHC, prefix: str) -> None:
        for name in ("projection", "scale", "pre_bias", "post_bias", "residual_bias"):
            self.full(getattr(mhc, name), f"{prefix}.mhc.{name}")

    def conv(self, conv: ShortConvolution, prefix: str) -> None:
        # Checkpoint tap i is lag i; the kernel wants the current token last.
        taps = range(conv.weight.shape[-1])
        weight = torch.stack(
            [self.source(f"{prefix}.weight.{i}")[:] for i in reversed(taps)], dim=-1
        )
        n = conv.weight.shape[0]
        if n != weight.shape[0]:
            weight = weight[self.tp_rank * n : (self.tp_rank + 1) * n]
        self.fill(conv.weight, weight[:, None, :])

    def experts(self, moe: River1MoE, prefix: str) -> None:
        experts = moe.experts
        n = experts.num_local_experts
        lo = experts.moe_ep_rank * n
        width = moe.config.expert_intermediate_size
        w13, w2 = experts.w13_weight, experts.w2_weight
        targets = {
            "w_gate": w13.data[:, :width],
            "w_up": w13.data[:, width:],
            "w_down": w2.data,
        }
        for name, target in targets.items():
            full_name = f"{prefix}.expert_mlp.{name}"
            have = self.partial.get(full_name, [0, moe.config.num_experts])
            if lo < have[0] or lo + n > have[1]:
                raise ValueError(
                    f"{full_name}: this node holds experts {have}, rank needs "
                    f"[{lo}, {lo + n})"
                )
            value = self.source(full_name)[lo : lo + n].to(self.device)
            self.fill(target, value.transpose(1, 2))
        self.filled.update((id(w13), id(w2)))

    def layer(self, layer: River1DecoderLayer) -> None:
        p = f"layers.{layer.layer_id}"
        attn, moe = layer.self_attn, layer.mlp
        self.mhc(layer.attn_mhc, f"{p}.attn")
        self.gated_norm(attn.norm, f"{p}.attn")
        for name in ("w_q", "w_k", "w_v", "attn_gate"):
            self.shard(getattr(attn, name), f"{p}.attn.{name}", 1)
        self.shard(attn.w_o, f"{p}.attn.w_o", 0)
        if attn.is_global:
            self.full(attn.w_c, f"{p}.attn.w_c")
        self.conv(attn.sconv, f"{p}.attn.sconv_{'c' if attn.is_global else 'k'}")
        self.conv(layer.sconv_attn, f"{p}.sconv_attn")

        self.mhc(layer.mlp_mhc, f"{p}.mlp")
        self.gated_norm(moe.norm, f"{p}.mlp")
        for name in ("router", "router_bias", "w_latent_down", "w_latent_up"):
            self.full(getattr(moe, name), f"{p}.mlp.{name}")
        self.full(moe.latent_norm, f"{p}.mlp.latent_norm.weight")
        self.shared(moe, p)
        self.experts(moe, f"{p}.mlp")
        self.conv(layer.sconv_mlp, f"{p}.sconv_mlp")
        if layer.engram is not None:
            for name in ("wkv", "q", "k"):
                self.full(getattr(layer.engram, name), f"{p}.engram.{name}")
            layer.engram.load_table(self.source(f"{p}.engram.table"))

    def shared(self, moe: River1MoE, prefix: str) -> None:
        """The shared experts are summed, so they run as one MLP of joint width."""
        count = moe.config.num_shared_experts
        n = moe.shared_down.shape[0] // count
        lo = self.tp_rank * n
        for name in ("gate", "up", "down"):
            sources = [
                self.source(f"{prefix}.shared.{j}.w_{name}") for j in range(count)
            ]
            if name == "down":
                value = torch.cat([s[lo : lo + n] for s in sources], dim=0)
            else:
                value = torch.cat([s[:, lo : lo + n] for s in sources], dim=1)
            self.fill(getattr(moe, f"shared_{name}"), value)

    def load(self) -> None:
        model = self.model.model
        self.full(model.token_embed, "token_embed")
        self.gated_norm(model.embed_norm, "embed")
        for layer in model.layers:
            self.layer(layer)
            logger.info("River-1: loaded layer %d", layer.layer_id)
        for name in ("projection", "scale", "bias"):
            self.full(getattr(model.final_read, name), f"final.mhc.{name}")
        self.gated_norm(model.final_norm, "final")
        head = self.model.lm_head
        n = head.weight.shape[0]
        rank = self.tp_rank if head.use_attn_tp_group else get_parallel().tp_rank
        lo = rank * n
        self.fill(head.weight, self.source("output_proj")[:, lo : lo + n].T)

        unused = set(self.weight_map) - self.used
        missing = [
            n for n, p in self.model.named_parameters() if id(p) not in self.filled
        ]
        if unused or missing:
            raise ValueError(
                f"River-1 load mismatch: unused {sorted(unused)[:5]}, "
                f"unfilled {missing[:5]}"
            )


EntryClass = River1ForCausalLM
