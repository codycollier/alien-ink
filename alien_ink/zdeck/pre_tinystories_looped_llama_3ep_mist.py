#!/usr/bin/env python
"""TinyStories with four shared Llama blocks over eight passes."""

from __future__ import annotations

from dataclasses import replace

from alien_ink.hf.ds import tinystories
from alien_ink.hf.model import CausalLmArchConfig
from alien_ink.hf.manifest import (
    HardwareConfig,
    Manifest,
    ScheduleConfig,
    WandbConfig,
)

MANIFEST = Manifest(
    run_name="pre-tinystories-looped-llama-3ep-mist",
    title="TinyStories Looped Llama (ABCD)x8 (3 epochs)",
    stage="pre",
    data=replace(tinystories(), mode="subset", max_train_samples=1_900_000),
    model=CausalLmArchConfig(
        family="looped-llama",
        tokenizer_name="output/tokenizers/tinystories-bpe-6144",
        n_positions=512,
        n_embd=128,
        n_layer=4,
        n_loops=8,
        loop_edge_layers=0,
        n_head=4,
        head_dim=32,
        intermediate_size=320,
        hidden_act="silu",
        hidden_dropout=0.0,
        attention_dropout=0.0,
        norm_epsilon=1e-5,
        initializer_range=0.02,
        rope_theta=10000.0,
        rotary_pct=None,
        tie_word_embeddings=True,
        num_key_value_heads=2,
        attention_implementation="sdpa",
        use_cache=False,
        local_attention_window=None,
    ),
    hardware=HardwareConfig(
        label="mist-rtx-3070",
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,
        dataloader_num_workers=0,
        dataloader_prefetch_factor=None,
        dataloader_persistent_workers=False,
        prefer_bf16=True,
        prefer_fp16=True,
        gradient_checkpointing=False,
        tf32=True,
        torch_compile=False,
        optim="adamw_torch",
    ),
    wandb=WandbConfig(
        entity="logbook",
        project="ink-explore",
        name="pre-tinystories-looped-llama-3ep-mist",
        enabled=True,
    ),
    schedule=ScheduleConfig(
        max_steps=-1,
        num_train_epochs=3.0,
        learning_rate=4e-4,
        warmup_steps=200,
        warmup_ratio=None,
        weight_decay=0.1,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        seed=101,
        logging_steps=None,
        eval_steps=None,
        save_steps=None,
        save_total_limit=2,
        early_stopping_patience=0,
    ),
    trainer_overrides={"eval_perplexity": True, "record_cuda_peak": True},
)


def main() -> None:
    MANIFEST.train()


if __name__ == "__main__":
    main()
