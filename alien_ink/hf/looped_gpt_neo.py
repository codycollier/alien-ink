"""GPT-Neo with a shared stack of blocks and no KV cache."""

from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, GPTNeoConfig, GPTNeoForCausalLM


class LoopedGPTNeoConfig(GPTNeoConfig):
    model_type = "looped-gpt-neo"
    n_loops: int = 2
    loop_edge_layers: int = 0
    use_cache: bool = False


def block_order(layers, loops, edge):
    """Run each edge once and repeat the interior, or repeat everything at edge=0."""
    if type(loops) is not int or loops < 1:
        raise ValueError("n_loops must be a positive integer")
    if type(edge) is not int or edge < 0 or 2 * edge >= layers or (edge and loops == 1):
        raise ValueError("loop_edge_layers requires a nonempty repeated interior")
    ids = tuple(range(layers))
    end = layers - edge
    return ids[:edge] + ids[edge:end] * loops + ids[end:]


class _LoopedBlocks(nn.ModuleList):
    """Register physical blocks once and iterate in execution order."""

    def __init__(self, blocks, config):
        super().__init__(blocks)
        self.order = block_order(len(blocks), config.n_loops, config.loop_edge_layers)

    def __iter__(self):
        for i in self.order:
            yield self[i]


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
        self.transformer.h = _LoopedBlocks(self.transformer.h, config)
        self.transformer.register_forward_pre_hook(_disable_cache, with_kwargs=True)


AutoConfig.register(LoopedGPTNeoConfig.model_type, LoopedGPTNeoConfig)
AutoModelForCausalLM.register(LoopedGPTNeoConfig, LoopedGPTNeoForCausalLM)
