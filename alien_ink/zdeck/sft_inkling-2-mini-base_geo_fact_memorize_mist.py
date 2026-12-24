"""Experimental local Inkling LoRA training on synthetic geo facts."""

from __future__ import annotations

from alien_ink.hf.completion import CompletionDataConfig
from alien_ink.hf.manifest import (
    HardwareConfig,
    Manifest,
    ScheduleConfig,
    WandbConfig,
)
from alien_ink.hf.model import INKLING_BASE, LoraConfig, PretrainedLmConfig

MANIFEST = Manifest(
    run_name="sft-inkling-2-mini-base-geo-fact-memorize-mist",
    title="Inkling LoRA memorization of completion-trained geo facts",
    stage="sft",
    data=CompletionDataConfig(
        train_path="/tmp/population-basic/geo-us-states.json",
        eval_path="/tmp/population-basic/geo-us-states.json",
        max_eval_samples=None,
        max_train_samples=None,
        loss_on_prompt=False,
        eval_train_dataset=False,
        max_length=128,
        seed=101,
    ),
    model=PretrainedLmConfig(
        model_name=INKLING_BASE,
        lora=LoraConfig(rank=8, alpha=16, dropout=0.0),
        tokenizer_name=None,
        attention_implementation="eager",
        use_cache=False,
        trust_remote_code=False,
    ),
    hardware=HardwareConfig(
        label="mist-rtx-3070",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        dataloader_num_workers=0,
        dataloader_prefetch_factor=None,
        dataloader_persistent_workers=False,
        prefer_bf16=True,
        prefer_fp16=False,
        gradient_checkpointing=False,
        tf32=True,
        torch_compile=False,
        optim="adamw_torch_fused",
    ),
    wandb=WandbConfig(
        entity="logbook",
        project="ink-explore",
        name="sft-inkling-2-mini-base-geo-fact-memorize-mist",
        enabled=False,
    ),
    schedule=ScheduleConfig(
        max_steps=-1,
        num_train_epochs=1.0,
        learning_rate=1e-4,
        warmup_steps=None,
        warmup_ratio=None,
        weight_decay=0.0,
        max_grad_norm=1.0,
        lr_scheduler_type="constant",
        seed=101,
        logging_steps=None,
        eval_steps=None,
        save_steps=None,
        save_total_limit=2,
        early_stopping_patience=0,
        stop_loss_metric=None,
        stop_loss_threshold=None,
        stop_loss_patience=0,
    ),
    trainer_overrides={
        "adam_beta2": 0.999,
        "resume_from_checkpoint": False,
    },
)


def main() -> None:
    MANIFEST.train()


if __name__ == "__main__":
    main()
