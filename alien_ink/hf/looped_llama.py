"""Llama with a shared stack of blocks and no KV cache."""


from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from .looping import LoopedBlocks, disable_cache


class _DecoderLayers(LoopedBlocks):
    def __getitem__(self, key):
        # Transformers slices the physical stack before executing it.
        if isinstance(key, slice):
            return tuple(self) if key == slice(None, len(self)) else tuple(self)[key]
        return super().__getitem__(key)


class LoopedLlamaConfig(LlamaConfig):
    model_type = "looped-llama"
    n_loops: int = 2
    loop_edge_layers: int = 0
    use_cache: bool = False


class LoopedLlamaForCausalLM(LlamaForCausalLM):
    config_class = LoopedLlamaConfig

    def __init__(self, config):
        config.use_cache = False
        super().__init__(config)
        self.model.layers = _DecoderLayers(self.model.layers, config)
        self.model.register_forward_pre_hook(disable_cache, with_kwargs=True)


AutoConfig.register(LoopedLlamaConfig.model_type, LoopedLlamaConfig)
AutoModelForCausalLM.register(LoopedLlamaConfig, LoopedLlamaForCausalLM)
