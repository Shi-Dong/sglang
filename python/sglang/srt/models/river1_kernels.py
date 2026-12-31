"""Triton kernels of River-1: the DS-mHC controller epilogue and the BF16 Engram gather."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mhc_coefficients_kernel(
    mixes_ptr,  # [T, 24] fp32
    scale_ptr,  # [3]
    pre_bias_ptr,  # [4]
    post_bias_ptr,  # [4]
    comb_bias_ptr,  # [4, 4]
    pre_ptr,  # [T, 4] out
    post_ptr,  # [T, 4] out
    comb_ptr,  # [T, 4, 4] out
    softcap,
    eps,
    ITERS: tl.constexpr,
):
    t = tl.program_id(0)
    n = tl.arange(0, 4)
    row = mixes_ptr + t * 24

    pre = tl.load(row + n) * tl.load(scale_ptr) + tl.load(pre_bias_ptr + n)
    pre = tl.exp(pre - tl.max(pre, axis=0))
    tl.store(pre_ptr + t * 4 + n, pre / tl.sum(pre, axis=0))

    post = tl.load(row + 4 + n) * tl.load(scale_ptr + 1) + tl.load(post_bias_ptr + n)
    u = post / softcap
    post = post / tl.sqrt(u * u + 1.0)
    tl.store(post_ptr + t * 4 + n, 2.0 / (1.0 + tl.exp(-post)))

    ij = n[:, None] * 4 + n[None, :]
    comb = tl.load(row + 8 + ij) * tl.load(scale_ptr + 2) + tl.load(comb_bias_ptr + ij)
    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + eps
    comb = comb / (tl.sum(comb, axis=0)[None, :] + eps)
    for _ in range(ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + eps)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + eps)
    tl.store(comb_ptr + t * 16 + ij, comb)


def mhc_coefficients(
    mixes: torch.Tensor,
    scale: torch.Tensor,
    pre_bias: torch.Tensor,
    post_bias: torch.Tensor,
    comb_bias: torch.Tensor,
    softcap: float,
    eps: float,
    iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simplex read weights [T, 4], softcapped write gains [T, 4], and the
    Sinkhorn-normalized stream mixing matrix [T, 4, 4] from the raw projections."""
    t = mixes.shape[0]
    pre, post = mixes.new_empty(t, 4), mixes.new_empty(t, 4)
    comb = mixes.new_empty(t, 4, 4)
    if t:
        _mhc_coefficients_kernel[(t,)](
            mixes.contiguous(),
            scale,
            pre_bias,
            post_bias,
            comb_bias,
            pre,
            post,
            comb,
            softcap,
            eps,
            ITERS=iters,
        )
    return pre, post, comb


@triton.jit
def _gather_bf16_rows_kernel(
    table_ptr,
    ids_ptr,
    out_ptr,
    row_lo,
    num_rows,
    n,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    local = tl.load(ids_ptr + i).to(tl.int64) - row_lo
    offs = tl.arange(0, BLOCK)
    owned = (local >= 0) & (local < num_rows)
    base = table_ptr.to(tl.int64).to(tl.pointer_type(tl.int16))
    # Raw 16-bit copies: BF16 payloads pass through untouched.
    vals = tl.load(base + local * DIM + offs, mask=(offs < DIM) & owned, other=0)
    tl.store(out_ptr + i * DIM + offs, vals, mask=offs < DIM)


def gather_bf16_rows(
    table_ptr: int, ids: torch.Tensor, dim: int, row_lo: int, num_rows: int
) -> torch.Tensor:
    """Rows ``ids`` of a [num_rows, dim] BF16 table at a raw device-visible address
    (pinned host memory included). The table's first row is global row ``row_lo``."""
    flat = ids.reshape(-1).contiguous()
    out = torch.empty(flat.numel(), dim, dtype=torch.int16, device=ids.device)
    if flat.numel():
        _gather_bf16_rows_kernel[(flat.numel(),)](
            table_ptr,
            flat,
            out,
            row_lo,
            num_rows,
            flat.numel(),
            DIM=dim,
            BLOCK=triton.next_power_of_2(dim),
        )
    return out.view(torch.bfloat16).view(*ids.shape, dim)
