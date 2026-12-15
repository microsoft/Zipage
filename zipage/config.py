import os
from dataclasses import dataclass
import torch
from transformers import AutoConfig


@dataclass
class Config:
    model: str
    max_num_batched_tokens: int = 32768
    max_num_seqs: int = 512
    max_concurrency:int = -1
    max_compress_blocks:int = 600
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = True
    hf_config: AutoConfig | None = None
    eos: int = -1
    pad: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    # compress config
    max_cache_blocks_per_seq: int = 8
    # query cache config
    query_cache_len: int = 16
    # global score config
    use_global_score: bool = False
    decay_factor: float = 0.8
    max_norm: bool = False
    # redudancy score config
    use_redudancy: bool = False
    lightning_redudancy: bool = False
    redudancy_lambda: float = 0.2
    redudancy_temperature: float = 0.4
    # pooling config
    enable_pooling: bool = False
    continues_pooling: bool = False
    pooling_size: int = 5
    # engine config
    enable_async_compress: bool = False
    enable_hybrid_engine: bool = False
    strict_max_blocks: bool = False
    enable_prefix_cache: bool = False
    # others
    layer_stride: int = 8
    use_attention_sink: bool = False
    sink_len: int = 4
    repetition_penalty: float = 1.0

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        hf_config = AutoConfig.from_pretrained(self.model)
        # Multimodal wrappers (Qwen3.5, MiniCPM-V-4.7) keep the language
        # decoder under text_config; Zipage runs the text backbone here.
        text_config = getattr(hf_config, "text_config", None)
        if text_config is not None:
            if getattr(text_config, "torch_dtype", None) is None:
                dtype = getattr(hf_config, "torch_dtype", None) or getattr(
                    text_config, "dtype", None
                ) or torch.bfloat16
                if isinstance(dtype, str):
                    dtype = getattr(torch, dtype)
                text_config.torch_dtype = dtype
            for attr in ("eos_token_id", "pad_token_id", "bos_token_id"):
                if getattr(text_config, attr, None) is None and getattr(
                    hf_config, attr, None
                ) is not None:
                    setattr(text_config, attr, getattr(hf_config, attr))
            hf_config = text_config
        elif getattr(hf_config, "torch_dtype", None) is None:
            hf_config.torch_dtype = getattr(hf_config, "dtype", None) or torch.bfloat16
        self.hf_config = hf_config
        layer_types = getattr(hf_config, "layer_types", None) or []
        self.is_hybrid = "linear_attention" in layer_types
        if self.is_hybrid:
            if self.tensor_parallel_size > 1:
                raise ValueError(
                    "hybrid linear/full attention models currently require "
                    "tensor_parallel_size=1"
                )
            if self.enable_prefix_cache:
                print(
                    "[zipage] disabling prefix cache for hybrid "
                    "linear-attention model (recurrent state is per-sequence)"
                )
                self.enable_prefix_cache = False
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        assert self.max_num_batched_tokens >= self.max_model_len
        assert self.max_cache_blocks_per_seq >= 1
        assert self.pooling_size % 2 == 1