"""GPT-Neo with a shared stack of blocks and no KV cache."""

from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, GPTNeoConfig, GPTNeoForCausalLM


class LoopedGPTNeoConfig(GPTNeoConfig):
    model_type = "looped-gpt-neo"
    n_loops: int = 2
    use_cache: bool = False


class _LoopedBlocks(nn.ModuleList):
    """Register each block once, yielding the stack repeatedly in GPT-Neo's forward."""

    def __init__(self, blocks, n_loops):
        super().__init__(blocks)
        self.n_loops = n_loops

    def __iter__(self):
        for _ in range(self.n_loops):
            yield from super().__iter__()


def _disable_cache(module, args, kwargs):
    if kwargs.get("past_key_values") is not None:
        raise ValueError("looped-gpt-neo does not support past_key_values")
    kwargs["use_cache"] = False
    return args, kwargs


class LoopedGPTNeoForCausalLM(GPTNeoForCausalLM):
    config_class = LoopedGPTNeoConfig

    def __init__(self, config):
        config.use_cache = False
        super().__init__(config)
        self.transformer.h = _LoopedBlocks(self.transformer.h, config.n_loops)
        self.transformer.register_forward_pre_hook(_disable_cache, with_kwargs=True)


AutoConfig.register(LoopedGPTNeoConfig.model_type, LoopedGPTNeoConfig)
AutoModelForCausalLM.register(LoopedGPTNeoConfig, LoopedGPTNeoForCausalLM)
