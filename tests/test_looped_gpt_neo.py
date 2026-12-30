from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM

from alien_ink.hf.metrics import count_model_params
from alien_ink.hf.model import build_model_from_scratch
from alien_ink.zdeck.pre_tinystories_looped_731k_1ep_mist import MANIFEST


def test_looped_stack(tmp_path):
    tokenizer = SimpleNamespace(vocab_size=6144, bos_token_id=0, eos_token_id=1, pad_token_id=2)
    model = build_model_from_scratch(tokenizer, MANIFEST.model).eval()
    size = count_model_params(model)
    assert size.trainable_params == size.total_params == 731_088
    assert size.repeated_block_params == size.non_embedding_params - 144
    assert model.lm_head.weight is model.transformer.wte.weight
    blocks = model.transformer.h
    assert len(blocks) == 4
    calls = []
    for i in range(4):
        blocks[i].register_forward_hook(lambda block, args, output: calls.append(block))

    ids = torch.tensor([[3, 4, 5, 6]])
    result = model(ids, labels=ids)
    assert calls == [blocks[i] for i in range(4)] * 2
    assert result.past_key_values is None
    result.loss.backward()
    for param in blocks.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.any()

    model.save_pretrained(tmp_path)
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path)
    assert loaded.config.n_loops == 2
    assert not loaded.config.use_cache
    torch.testing.assert_close(loaded(ids).logits, result.logits)
    assert loaded.generate(ids, max_new_tokens=1).shape == (1, 5)


def test_middle_loop(tmp_path):
    from dataclasses import replace

    import pytest

    arch = replace(MANIFEST.model, n_loops=3, loop_edge_layers=1)
    arch.validate()
    for edge in (-1, 2, True):
        with pytest.raises(ValueError, match="loop_edge_layers"):
            replace(arch, loop_edge_layers=edge).validate()
    tokenizer = SimpleNamespace(vocab_size=6144, bos_token_id=0, eos_token_id=1, pad_token_id=2)
    model = build_model_from_scratch(tokenizer, arch).eval()
    size = count_model_params(model)
    assert size.trainable_params == 731_088
    assert size.repeated_block_params == 251_712
    calls = []
    for i, block in enumerate(model.transformer.h.children()):
        block.register_forward_hook(lambda module, args, out, index=i: calls.append(index))
    ids = torch.tensor([[3, 4, 5, 6]])
    result = model(ids, labels=ids)
    assert calls == [0, 1, 2, 1, 2, 1, 2, 3]
    result.loss.backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.any() for p in model.parameters())
    model.save_pretrained(tmp_path)
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path)
    assert loaded.config.loop_edge_layers == 1
    torch.testing.assert_close(loaded(ids).logits, result.logits)
