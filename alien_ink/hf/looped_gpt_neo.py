"""GPT-Neo with a shared stack of blocks and no KV cache."""

from transformers import AutoConfig, AutoModelForCausalLM, GPTNeoConfig, GPTNeoForCausalLM

from .looping import LoopedBlocks, disable_cache


class LoopedGPTNeoConfig(GPTNeoConfig):
    model_type = "looped-gpt-neo"
    n_loops: int = 2
    loop_edge_layers: int = 0
    use_cache: bool = False


class LoopedGPTNeoForCausalLM(GPTNeoForCausalLM):
    config_class = LoopedGPTNeoConfig

    def __init__(self, config):
        config.use_cache = False
        super().__init__(config)
        self.transformer.h = LoopedBlocks(self.transformer.h, config)
        self.transformer.register_forward_pre_hook(disable_cache, with_kwargs=True)


AutoConfig.register(LoopedGPTNeoConfig.model_type, LoopedGPTNeoConfig)
AutoModelForCausalLM.register(LoopedGPTNeoConfig, LoopedGPTNeoForCausalLM)
