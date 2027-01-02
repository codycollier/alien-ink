from torch import nn


def block_order(layers, loops, edge):
    """Run each edge once and repeat the interior, or repeat everything at edge=0."""
    if type(loops) is not int or loops < 1:
        raise ValueError("n_loops must be a positive integer")
    if type(edge) is not int or edge < 0 or 2 * edge >= layers or (edge and loops == 1):
        raise ValueError("loop_edge_layers requires a nonempty repeated interior")
    ids = tuple(range(layers))
    end = layers - edge
    return ids[:edge] + ids[edge:end] * loops + ids[end:]


class LoopedBlocks(nn.ModuleList):
    """Register physical blocks once and iterate in execution order."""

    def __init__(self, blocks, config):
        super().__init__(blocks)
        self.order = block_order(len(blocks), config.n_loops, config.loop_edge_layers)

    def __iter__(self):
        for i in self.order:
            yield self[i]


def disable_cache(module, args, kwargs):
    # Transformers may normalize past_key_values to cache before this hook.
    if any(kwargs.get(key) is not None for key in ("cache", "past_key_values")):
        raise ValueError("looped attention does not support a KV cache")
    kwargs["use_cache"] = False
    return args, kwargs
