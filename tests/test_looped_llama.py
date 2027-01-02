from types import SimpleNamespace

import pytest
import torch
from transformers import AutoModelForCausalLM, DynamicCache

from alien_ink.hf.metrics import count_model_params
from alien_ink.hf.model import build_model_from_scratch
from alien_ink.zdeck.pre_tinystories_looped_731k_1ep_mist import MANIFEST as NEO
from alien_ink.zdeck.pre_tinystories_looped_llama_3ep_mist import MANIFEST


@pytest.mark.parametrize("arch", [MANIFEST.model, NEO.model])
@pytest.mark.parametrize("keyword", ["cache", "past_key_values"])
def test_shared_layers_reject_external_cache(arch, keyword):
    tokenizer = SimpleNamespace(vocab_size=64, bos_token_id=0, eos_token_id=1, pad_token_id=2)
    model = build_model_from_scratch(tokenizer, arch).eval()
    cache = DynamicCache()
    with pytest.raises(ValueError, match="KV cache"):
        model(torch.tensor([[3, 4]]), **{keyword: cache})
    assert cache.get_seq_length() == 0


def test_looped_stack(tmp_path):
    tokenizer = SimpleNamespace(vocab_size=6144, bos_token_id=0, eos_token_id=1, pad_token_id=2)
    model = build_model_from_scratch(tokenizer, MANIFEST.model).eval()
    size = count_model_params(model)
    assert size.trainable_params == size.total_params == 1_475_712
    assert size.repeated_block_params == (size.non_embedding_params - 128) * 7
    assert model.lm_head.weight is model.model.embed_tokens.weight
    blocks = model.model.layers
    assert len(blocks) == 4
    calls = []
    for i in range(4):
        blocks[i].register_forward_hook(lambda block, args, output: calls.append(block))

    ids = torch.tensor([[3, 4, 5, 6]])
    result = model(ids, labels=ids)
    assert calls == [blocks[i] for i in range(4)] * 8
    assert result.past_key_values is None
    result.loss.backward()
    for param in blocks.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.any()

    model.save_pretrained(tmp_path)
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path)
    assert loaded.config.n_loops == 8
    assert not loaded.config.use_cache
    torch.testing.assert_close(loaded(ids).logits, result.logits)
    assert loaded.generate(ids, max_new_tokens=1).shape == (1, 5)
