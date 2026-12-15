import triton
import triton.language as tl
import torch

from zipage.kernel.utils import _strides
from zipage.kernel.key_norm import key_norm


@triton.jit
def lightning_redudancy_score_kernel(
    key_cache_ptr,
    redudancy_ptr,
    key_norm_ptr,
    zero_out_ptr,
    block_table_ptr,
    stride_ky: tl.int64,
    stride_kb,
    stride_kl,
    stride_kh,
    stride_kd,
    stride_sy: tl.int64,
    stride_sz,
    stride_sh,
    stride_sb,
    stride_sl,
    stride_ny: tl.int64,
    stride_nz,
    stride_nh,
    stride_nb,
    stride_nl,
    stride_zy: tl.int64,
    stride_zz,
    stride_zh,
    stride_zb,
    stride_zl,
    stride_tz,
    stride_tb,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    max_num_blocks_per_seq: tl.int32,
    block_size: tl.constexpr,
    batch_size: tl.int32,
    head_dim: tl.constexpr,
    threshold: tl.float32,
):
    pid = tl.program_id(0)
    layer_id = tl.program_id(1)
    head_idx = pid // (batch_size * max_num_blocks_per_seq)
    rem = pid % (batch_size * max_num_blocks_per_seq)
    batch_idx = rem // (max_num_blocks_per_seq)
    m_block_idx = rem % (max_num_blocks_per_seq)

    m_block_id = tl.load(
        block_table_ptr + batch_idx * stride_tz + m_block_idx * stride_tb
    )

    if not m_block_id == -1:
        if m_block_id < 0:
            m_block_id = -m_block_id - 2
        offs_d = tl.arange(0, head_dim)
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        m_key_base = (
            key_cache_ptr
            + m_block_id * stride_kb
            + head_idx * stride_kh
            + layer_id * stride_ky
        )
        m_norm_base = (
            key_norm_ptr
            + batch_idx * stride_nz
            + head_idx * stride_nh
            + m_block_idx * stride_nb
            + layer_id * stride_ny
        )
        zo_base = (
            zero_out_ptr
            + batch_idx * stride_zz
            + head_idx * stride_zh
            + m_block_idx * stride_zb
            + layer_id * stride_zy
        )
        s_base = (
            redudancy_ptr
            + batch_idx * stride_sz
            + head_idx * stride_sh
            + m_block_idx * stride_sb
            + layer_id * stride_sy
        )
        for m_block_offset in range(block_size - BLOCK_M, -1, -BLOCK_M):
            m_rows = m_block_offset + offs_m
            m_mask = m_rows < block_size
            m_key = tl.load(
                m_key_base
                + m_rows[:, None] * stride_kl
                + offs_d[None, :] * stride_kd,
                mask=m_mask[:, None],
                other=0.0,
            )
            raw_dtype = m_key.dtype
            m_norm = tl.load(
                m_norm_base + m_rows * stride_nl, mask=m_mask, other=1.0
            )
            m_key = m_key / m_norm[:, None]
            s_val = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for n_block_offset in range(0, block_size, BLOCK_N):
                n_cols = n_block_offset + offs_n
                n_mask = n_cols < block_size
                n_key = tl.load(
                    key_cache_ptr
                    + m_block_id * stride_kb
                    + head_idx * stride_kh
                    + layer_id * stride_ky
                    + offs_d[:, None] * stride_kd
                    + n_cols[None, :] * stride_kl,
                    mask=n_mask[None, :],
                    other=0.0,
                )
                n_norm = tl.load(
                    m_norm_base + n_cols * stride_nl, mask=n_mask, other=1.0
                )
                n_key = n_key / n_norm[None, :]
                similarity = tl.dot(m_key, n_key)
                same_key_mask = m_rows[:, None] == n_cols[None, :]
                similarity = tl.where(same_key_mask, 0.0, similarity)
                zo = tl.load(
                    zo_base + n_cols * stride_zl, mask=n_mask, other=0
                )
                threshold_mask = (
                    (similarity > threshold) & (~zo[None, :])
                ).to(tl.int1)
                row_indices = offs_m[:, None]
                max_idx_per_col = tl.max(
                    tl.where(threshold_mask, row_indices, -1), axis=0
                )
                last_threshold_mask = row_indices == max_idx_per_col[None, :]
                similarity = tl.where(last_threshold_mask, 0.0, similarity)
                last_any = tl.max(last_threshold_mask.to(tl.int32), axis=0) > 0
                new_zo = last_any | zo
                tl.store(
                    zo_base + n_cols * stride_zl,
                    new_zo.to(zo.dtype),
                    mask=n_mask,
                )
                similarity = tl.sum(similarity, axis=1)
                s_val = similarity + s_val
            tl.store(
                s_base + m_rows * stride_sl,
                s_val.to(raw_dtype),
                mask=m_mask,
            )

def lightning_redudancy_score(
    key_cache: torch.Tensor,
    block_table: torch.Tensor,
    threshold: float = 0.5,
    temperature: float = 1.0,
    return_logits: bool = False,
):
    """
    Calculate redudancy score between key cache.
    Args:
        key_cache: (num_layers, num_kvcache_blocks, block_size, num_kv_heads, head_dim)
        block_table: (batch_size, max_num_blocks_per_seq)
        last_block: (batch_size)
        retain_ratio: float
        threshold: float
    Returns:
        redudancy_score: (batch_size, num_kv_heads, max_num_blocks_per_seq, block_size)
    """
    BLOCK_M = 16
    BLOCK_N = 64

    num_layers, _, block_size, num_kv_heads, head_dim = key_cache.shape
    batch_size, max_num_blocks_per_seq = block_table.shape

    norm = key_norm(key_cache, block_table)

    redudancy = torch.full(
        (
            num_layers,
            batch_size,
            num_kv_heads,
            max_num_blocks_per_seq,
            block_size,
        ),
        -float("inf"),
        device=key_cache.device,
        dtype=key_cache.dtype,
    )
    zero_out = torch.full(
        (num_layers, batch_size, num_kv_heads, max_num_blocks_per_seq, block_size),
        False,
        device=key_cache.device,
        dtype=torch.bool,
    )

    grid = (
        batch_size * num_kv_heads * max_num_blocks_per_seq,
        num_layers,
    )

    lightning_redudancy_score_kernel[grid](
        key_cache,
        redudancy,
        norm,
        zero_out,
        block_table,
        **_strides(key_cache, "ky", "kb", "kl", "kh", "kd"),
        **_strides(redudancy, "sy", "sz", "sh", "sb", "sl"),
        **_strides(norm, "ny", "nz", "nh", "nb", "nl"),
        **_strides(zero_out, "zy", "zz", "zh", "zb", "zl"),
        **_strides(block_table, "tz", "tb"),
        max_num_blocks_per_seq=max_num_blocks_per_seq,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        block_size=block_size,
        batch_size=batch_size,
        head_dim=head_dim,
        threshold=threshold,
        num_warps=2,
    )
    del norm
    del zero_out

    if return_logits:
        logits = redudancy.clone()

    redudancy = redudancy.view(num_layers, batch_size, num_kv_heads, -1)

    redudancy = redudancy.div_(temperature * block_size)
    redudancy = redudancy - redudancy.max(dim=-1, keepdim=True).values
    redudancy = redudancy.softmax(dim=-1)

    redudancy = redudancy.reshape(
        num_layers, batch_size, num_kv_heads, max_num_blocks_per_seq, block_size
    )

    if return_logits:
        return logits, redudancy

    return redudancy
