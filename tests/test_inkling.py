import os
from dataclasses import replace

import pytest
import torch

from alien_ink.hf.inkling import attach_adapter, place_model
from alien_ink.hf.model import LoraConfig, PretrainedLmConfig
from alien_ink.zdeck import load_manifest


def test_inkling_recipe():
    manifest, _ = load_manifest("sft_inkling-2-mini-base_geo_fact_memorize_mist")
    manifest = manifest.with_data(
        train_path="tests/fixtures/inkling-geo.json", eval_path=None
    )
    manifest.validate()
    with pytest.raises(ValueError, match="completion-only"):
        manifest.with_data(loss_on_prompt=True).validate()
    assert not manifest.data.loss_on_prompt
    assert not manifest.wandb.enabled
    assert PretrainedLmConfig("other").lora is None
    for change in (
        {"use_cache": True},
        {"attention_implementation": "sdpa"},
        {"model_name": "other"},
        {"lora": LoraConfig(rank=0)},
        {"lora": LoraConfig(alpha=-1)},
        {"lora": LoraConfig(dropout=1)},
    ):
        with pytest.raises(ValueError):
            replace(manifest.model, **change).validate()
    for flag in ("gradient_checkpointing", "torch_compile"):
        with pytest.raises(ValueError):
            manifest.with_hardware(**{flag: True}).validate()


def tiny_base():
    pytest.importorskip("peft")
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

    config = Inkling2LoopConfig(
        text_config={
            "vocab_size": 64,
            "unpadded_vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "swa_head_dim": 8,
            "d_rel": 4,
            "rel_extent": 8,
            "moe_intermediate_size": 16,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "n_layers_per_attn_res_block": 1,
            "loop_layer_index_start": 1,
            "loop_layer_index_end": 2,
            "loop_gate_rank": 4,
            "layer_types": ["hybrid_sliding", "hybrid", "hybrid"],
            "eos_token_id": 63,
        },
        vision_config={
            "text_hidden_size": 32,
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "projection_hidden_dim": 32,
        },
        attn_implementation="eager",
    )
    torch.manual_seed(101)
    return Inkling2LoopForConditionalGeneration(config)


def test_inkling_optimizer_and_round_trip(tmp_path):
    base = tiny_base()
    model = attach_adapter(base, LoraConfig())
    expected = {
        f"model.language_model.layers.2.self_attn.{proj}_proj.linear.lora_{matrix}.default.weight"
        for proj in ("q", "v")
        for matrix in ("A", "B")
    }
    before = {n: p.detach().clone() for n, p in base.named_parameters()}
    assert {n for n, p in base.named_parameters() if p.requires_grad} == expected
    from alien_ink.hf.completion import tokenize_prompt_completion

    def tokenize(text, **kwargs):
        return {"input_ids": [int(token) for token in text.split()]}

    row = tokenize_prompt_completion(tokenize, "2 7 5", "9 4", add_special_tokens=False)
    ids = torch.tensor([row["input_ids"]])
    labels = torch.tensor([row["labels"]])
    assert row["labels"] == [-100, -100, -100, 9, 4]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    for _ in range(2):
        opt.zero_grad()
        loss = model(input_ids=ids, labels=labels).loss
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    assert {n for n, p in base.named_parameters() if not p.equal(before[n])} == expected
    logits = model.eval()(input_ids=ids).logits
    model.save_pretrained(tmp_path, save_embedding_layers=False)
    restored = attach_adapter(tiny_base(), LoraConfig(), tmp_path)
    place_model(restored, torch.device("cpu"))
    torch.testing.assert_close(restored(input_ids=ids).logits, logits)
    assert restored.generate(
        input_ids=ids, max_new_tokens=1, do_sample=False
    ).shape == (1, 6)


@pytest.mark.skipif(
    os.environ.get("INKLING_MIST_SMOKE") != "1",
    reason="Requires the published checkpoint, Mist-class host RAM and CUDA",
)
def test_mist_optimizer_and_greedy_eval(monkeypatch, tmp_path):
    import gc
    from pathlib import Path

    from alien_ink.hf import eval as evaluation

    fixture = Path(__file__).resolve().parent / "fixtures" / "inkling-geo.json"
    monkeypatch.chdir(tmp_path)
    recipe, _ = load_manifest("sft_inkling-2-mini-base_geo_fact_memorize_mist")
    manifest = recipe.variant(run_name="inkling-mist-smoke").with_data(
        train_path=str(fixture),
        eval_path=None,
    )

    @torch.inference_mode()
    def logits(model, tokenizer):
        inputs = tokenizer("Alabama has a population of", return_tensors="pt").to(
            "cuda"
        )
        return model.eval()(**inputs).logits.cpu()

    trainer, _ = manifest.train()
    assert trainer.state.global_step == 1
    for name, param in trainer.model.named_parameters():
        if ".lora_B." in name:
            assert torch.isfinite(param).all() and torch.count_nonzero(param)
    expected = logits(
        trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False),
        trainer.processing_class,
    )
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    load = evaluation.load_model_for_eval

    def verify_reload(manifest, device):
        model, tokenizer, path = load(manifest, device)
        torch.testing.assert_close(logits(model, tokenizer), expected)
        return model, tokenizer, path

    monkeypatch.setattr(evaluation, "load_model_for_eval", verify_reload)
    evaluation.run_completion_eval(
        manifest=manifest,
        evals_path=fixture,
        device="cuda",
        max_new_tokens=2,
    )
