"""Qwen3.5 / MiniCPM-V-4.7 text backbone (qwen3_5_text) for Zipage.

These multimodal checkpoints share the same text decoder: a 24-layer hybrid
of GatedDeltaNet linear-attention layers and full-attention layers with
output gating and partial mRoPE. Zipage here implements the language model
part for text generation; vision towers / MTP weights are skipped at load.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from zipage.layers.attention import Attention
from zipage.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from zipage.utils.context import get_context
from .gated_delta import chunk_gated_delta_rule, recurrent_gated_delta_rule_step


class Qwen3_5RMSNorm(nn.Module):
    """Zero-centred RMSNorm: output = norm(x) * (1 + weight)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def _norm_weight(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        xf = xf * (1.0 + self.weight.float())
        return xf.to(orig_dtype)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            return self._norm_weight(x)
        orig_dtype = x.dtype
        summed = x.float().add_(residual.float())
        residual_out = summed.to(orig_dtype)
        normed = summed * torch.rsqrt(summed.pow(2).mean(-1, keepdim=True) + self.eps)
        normed = normed * (1.0 + self.weight.float())
        return normed.to(orig_dtype), residual_out


class Qwen3_5RMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        h = hidden_states.to(torch.float32)
        variance = h.pow(2).mean(-1, keepdim=True)
        h = h * torch.rsqrt(variance + self.variance_epsilon)
        h = self.weight * h.to(input_dtype)
        h = h * F.silu(gate.to(torch.float32))
        return h.to(input_dtype)


class Qwen3_5RotaryEmbedding(nn.Module):
    """Partial mRoPE for text-only inputs (all T/H/W positions equal)."""

    def __init__(self, config):
        super().__init__()
        rope = getattr(config, "rope_parameters", None) or {}
        base = rope.get("rope_theta", getattr(config, "rope_theta", 10000000.0))
        partial = rope.get("partial_rotary_factor", getattr(config, "partial_rotary_factor", 1.0))
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        self.head_dim = int(head_dim)
        self.rotary_dim = int(head_dim * partial)
        inv_freq = 1.0 / (
            base ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float) / self.rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        freqs = positions.to(torch.float32)[:, None] * self.inv_freq.to(positions.device)
        cos = freqs.cos()
        sin = freqs.sin()
        # Text-only mRoPE recomposition is equivalent to duplicating each frequency.
        cos = torch.cat([cos, cos], dim=-1).to(dtype)
        sin = torch.cat([sin, sin], dim=-1).to(dtype)
        return cos, sin


def apply_rotary_pos_emb(q, k, cos, sin):
    rot_dim = cos.shape[-1]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    def _apply(x):
        x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
        x1 = x_rot[..., : rot_dim // 2]
        x2 = x_rot[..., rot_dim // 2 :]
        rotated = torch.cat((-x2, x1), dim=-1)
        out_rot = x_rot * cos + rotated * sin
        return torch.cat([out_rot, x_pass], dim=-1)

    return _apply(q), _apply(k)


class Qwen3_5Attention(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        bias = bool(getattr(config, "attention_bias", False))

        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim * 2, bias=bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=bias
        )
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn = Attention(
            self.num_heads, self.head_dim, self.scaling, self.num_kv_heads
        )

    def forward_attention(self, positions, hidden_states, rotary):
        n_tokens = hidden_states.shape[0]
        q_gate = self.q_proj(hidden_states).view(
            n_tokens, self.num_heads, 2 * self.head_dim
        )
        q, gate = q_gate[:, :, : self.head_dim], q_gate[:, :, self.head_dim :]
        k = self.k_proj(hidden_states).view(
            n_tokens, self.num_kv_heads, self.head_dim
        )
        v = self.v_proj(hidden_states).view(
            n_tokens, self.num_kv_heads, self.head_dim
        )
        q = self.q_norm(q)
        k = self.k_norm(k)
        cos, sin = rotary(positions, q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        o = self.attn(q, k, v)
        o = o.reshape(n_tokens, self.num_heads * self.head_dim)
        o = o * torch.sigmoid(gate.reshape(n_tokens, -1))
        return self.o_proj(o)


class Qwen3_5GatedDeltaNet(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.activation = config.hidden_act
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = Qwen3_5RMSNormGated(
            self.head_v_dim, eps=config.rms_norm_eps
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(
            self.hidden_size, self.conv_dim, bias=False
        )
        self.in_proj_z = nn.Linear(
            self.hidden_size, self.value_dim, bias=False
        )
        self.in_proj_b = nn.Linear(
            self.hidden_size, self.num_v_heads, bias=False
        )
        self.in_proj_a = nn.Linear(
            self.hidden_size, self.num_v_heads, bias=False
        )
        self._states: dict[int, dict] = {}

    def _init_state(self, request_id: int, device, dtype):
        state = self._states.get(request_id)
        if state is None:
            state = {
                "conv": torch.zeros(
                    self.conv_dim,
                    max(self.conv_kernel_size - 1, 0),
                    device=device,
                    dtype=dtype,
                ),
                "recurrent": torch.zeros(
                    self.num_v_heads,
                    self.head_k_dim,
                    self.head_v_dim,
                    device=device,
                    dtype=torch.float32,
                ),
            }
            self._states[request_id] = state
        return state

    def clear_request_states(self, request_ids):
        for rid in request_ids:
            self._states.pop(rid, None)

    def _linear_attn_prefill_seq(self, hidden_states, request_id):
        state = self._init_state(request_id, hidden_states.device, hidden_states.dtype)
        mixed_qkv = self.in_proj_qkv(hidden_states)      # [L, conv_dim]
        z = self.in_proj_z(hidden_states).reshape(
            -1, self.num_v_heads, self.head_v_dim
        )
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        k_state = self.conv_kernel_size - 1
        conv_state_t = state["conv"].transpose(0, 1)     # [k-1, conv_dim]
        x_in = torch.cat([conv_state_t, mixed_qkv], dim=0)  # [k-1+L, conv_dim]
        conv_out = F.conv1d(
            x_in.transpose(0, 1).unsqueeze(0).to(self.conv1d.weight.dtype),
            self.conv1d.weight,
            bias=None,
            groups=self.conv_dim,
        )[:, :, : mixed_qkv.shape[0]]
        if k_state > 0:
            state["conv"] = x_in[-k_state:].transpose(0, 1).to(
                state["conv"].dtype
            )
        conv_out = conv_out.squeeze(0).transpose(0, 1)
        conv_out = F.silu(conv_out.to(mixed_qkv.dtype))

        query, key, value = torch.split(
            conv_out,
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1,
        )
        query = query.reshape(-1, self.num_k_heads, self.head_k_dim)
        key = key.reshape(-1, self.num_k_heads, self.head_k_dim)
        value = value.reshape(-1, self.num_v_heads, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
        core_attn_out, new_state = chunk_gated_delta_rule(
            query,
            key,
            value,
            g,
            beta,
            initial_state=state["recurrent"],
            output_final_state=True,
        )
        state["recurrent"] = new_state
        core = core_attn_out.reshape(-1, self.head_v_dim)
        z_flat = z.reshape(-1, self.head_v_dim)
        core = self.norm(core, z_flat).reshape(-1, self.value_dim)
        return self.out_proj(core)

    def _linear_attn_decode(self, hidden_states, seq_ids):
        batch = hidden_states.shape[0]
        mixed_qkv = self.in_proj_qkv(hidden_states)      # [B, conv_dim]
        z = self.in_proj_z(hidden_states).reshape(
            batch, self.num_v_heads, self.head_v_dim
        )
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        states = [
            self._init_state(rid, hidden_states.device, hidden_states.dtype)
            for rid in seq_ids
        ]
        k_state = self.conv_kernel_size - 1
        if k_state > 0:
            conv_stack = torch.stack(
                [s["conv"] for s in states], dim=0
            )                                           # [B, conv_dim, k-1]
            window = torch.cat(
                [conv_stack, mixed_qkv.unsqueeze(-1)], dim=-1
            ).to(self.conv1d.weight.dtype)              # [B, conv_dim, k]
            conv_out = F.conv1d(
                window, self.conv1d.weight, bias=None, groups=self.conv_dim
            ).squeeze(-1)
            new_conv = window[:, :, -k_state:]
            for i, s in enumerate(states):
                s["conv"] = new_conv[i].to(s["conv"].dtype)
        else:
            conv_out = F.conv1d(
                mixed_qkv.unsqueeze(-1).to(self.conv1d.weight.dtype),
                self.conv1d.weight,
                bias=None,
                groups=self.conv_dim,
            ).squeeze(-1)
        conv_out = F.silu(conv_out.to(mixed_qkv.dtype))
        query, key, value = torch.split(
            conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(batch, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch, self.num_v_heads, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
        rec_stack = torch.stack([s["recurrent"] for s in states], dim=0)
        out, new_rec = recurrent_gated_delta_rule_step(
            query, key, value, g, beta, rec_stack
        )
        for i, s in enumerate(states):
            s["recurrent"] = new_rec[i]
        core = self.norm(
            out.reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
        ).reshape(batch, self.value_dim)
        return self.out_proj(core)

    def forward(self, positions, hidden_states):
        context = get_context()
        if context.is_prefill:
            cu = context.cu_seqlens_q
            seq_ids = getattr(context, "seq_ids", None)
            if cu is None:
                return self._linear_attn_prefill_seq(hidden_states, 0)
            cu_list = cu.tolist()
            if seq_ids is None:
                seq_ids = list(range(len(cu_list) - 1))
            outputs = []
            for i in range(len(cu_list) - 1):
                s, e = cu_list[i], cu_list[i + 1]
                if e <= s:
                    continue
                outputs.append(
                    self._linear_attn_prefill_seq(
                        hidden_states[s:e], seq_ids[i]
                    )
                )
            return torch.cat(outputs, dim=0)
        seq_ids = getattr(context, "seq_ids", None)
        if seq_ids is None:
            seq_ids = list(range(hidden_states.shape[0]))
        return self._linear_attn_decode(hidden_states, seq_ids)


class Qwen3_5MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )
        self.act_fn = F.silu

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        layer_types = getattr(config, "layer_types", None)
        block_type = layer_types[layer_idx] if layer_types else "full_attention"
        self.block_type = block_type
        if block_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Qwen3_5Attention(config, layer_idx)
        self.mlp = Qwen3_5MLP(config)
        self.input_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(self, positions, hidden_states, residual, rotary):
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        if self.block_type == "linear_attention":
            hidden_states = self.linear_attn(positions, hidden_states)
        else:
            hidden_states = self.self_attn.forward_attention(
                positions, hidden_states, rotary
            )
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3_5Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        self.layers = nn.ModuleList(
            [
                Qwen3_5DecoderLayer(config, i)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5RotaryEmbedding(config)

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                positions, hidden_states, residual, self.rotary_emb
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def clear_request_states(self, request_ids):
        for module in self.modules():
            if module is not self and hasattr(module, "clear_request_states"):
                module.clear_request_states(request_ids)


class Qwen3_5ForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = Qwen3_5Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", True):
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)
