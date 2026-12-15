"""Pure PyTorch gated delta rule used by Qwen3.5 / MiniCPM-V text backbone.

Adapted from the reference implementation in transformers'
``Qwen3NextGatedDeltaNet`` (MIT/Apache-2.0) so Zipage does not require FLA
or flash-linear-attention at runtime.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    chunk_size: int = 64,
):
    """Packed single-sequence gated delta rule.

    Shapes: query/key ``[L, Hk, K]``, value ``[L, Hv, V]``, g/beta ``[L, Hv]``.
    Returns ``(out [L, Hv, V], final_state [Hv, K, V] | None)``.
    """
    initial_dtype = query.dtype
    sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    if num_k_heads != num_v_heads:
        repeat = num_v_heads // num_k_heads
        query = query.repeat_interleave(repeat, dim=1)
        key = key.repeat_interleave(repeat, dim=1)

    decay = g
    query, key, value, beta, decay = [
        x.unsqueeze(0).transpose(1, 2)
        .to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    query = l2norm(query, dim=-1, eps=1e-6)
    key = l2norm(key, dim=-1, eps=1e-6)
    query = query * (query.shape[-1] ** -0.5)

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))
    total_length = sequence_length + pad_size
    num_chunks = total_length // chunk_size

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)

    strictly_upper_mask = torch.ones(
        chunk_size, chunk_size, dtype=torch.bool, device=query.device
    ).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf"))
    pairwise_decay = pairwise_decay.exp()

    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    new_values = torch.linalg.solve_triangular(
        ut_system, v_beta, upper=False, unitriangular=True
    )
    k_cumdecay = torch.linalg.solve_triangular(
        ut_system, decayed_k_beta, upper=False, unitriangular=True
    )
    if initial_state is None:
        last_state = torch.zeros(
            (1, num_v_heads, k_head_dim, v_head_dim),
            dtype=new_values.dtype,
            device=new_values.device,
        )
    else:
        last_state = initial_state.to(new_values).unsqueeze(0) if initial_state.dim() == 3 else initial_state.to(new_values)
    core_attn_out = torch.zeros_like(new_values)

    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]
    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_state
        inter_chunk_attn = query[:, :, i] @ last_state
        core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new
        last_state = last_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new

    core_attn_out = core_attn_out.reshape(
        (1, num_v_heads, -1, v_head_dim)
    )[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(
        initial_dtype, memory_format=torch.contiguous_format
    )[0]
    if not output_final_state:
        last_state = None
    elif last_state is not None:
        last_state = last_state[0]
    return core_attn_out, last_state


def recurrent_gated_delta_rule_step(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
):
    """One decode step for a batch of sequences.

    query/key ``[B, H, K]``, value ``[B, H, V]``, g/beta ``[B, H]``,
    state ``[B, H, K, V]`` (float32). Returns ``(out [B, H, V], new_state)``.
    """
    initial_dtype = query.dtype
    query, key, value, beta, decay = [
        x.to(torch.float32) for x in (query, key, value, beta, g)
    ]
    query = l2norm(query, dim=-1, eps=1e-6)
    key = l2norm(key, dim=-1, eps=1e-6)
    query = query / (query.shape[-1] ** 0.5)
    decay_t = decay.exp().unsqueeze(-1).unsqueeze(-1)
    state = state * decay_t
    beta_t = beta.unsqueeze(-1)
    kv_mem = (state * key.unsqueeze(-1)).sum(dim=-2)
    delta = (value - kv_mem) * beta_t
    state = state + key.unsqueeze(-1) * delta.unsqueeze(-2)
    out = (state * query.unsqueeze(-1)).sum(dim=-2).to(initial_dtype)
    return out, state
