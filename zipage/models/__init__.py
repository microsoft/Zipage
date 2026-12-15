def AutoModelForCausalLM(config):
    if config.model_type == "qwen2":
        from .qwen2 import Qwen2ForCausalLM

        config.attention_bias = True
        if getattr(config, "head_dim", None) is None:
            config.head_dim = config.hidden_size // config.num_attention_heads

        return Qwen2ForCausalLM(config)
    elif config.model_type == "qwen3":
        from .qwen3 import Qwen3ForCausalLM

        return Qwen3ForCausalLM(config)
    elif config.model_type == "llama":
        from .llama import LlamaForCausalLM

        return LlamaForCausalLM(config)
    elif config.model_type in ("qwen3_5_text", "qwen3_5"):
        from .qwen3_5 import Qwen3_5ForCausalLM

        return Qwen3_5ForCausalLM(config)
    else:
        raise ValueError(f"Unsupported model_type: {config.model_type}")

__all__ = ["AutoModelForCausalLM"]