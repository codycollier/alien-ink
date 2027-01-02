"""Hugging Face Trainer helpers for causal language modeling."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import Any

import torch
from transformers import (
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from alien_ink.com.device import (
    AcceleratorInfo,
    device_info,
    distributed_world_size,
)
from alien_ink.hf.lm_metrics import bpb, causal_lm_batch_stats, perplexity
from alien_ink.hf.metrics import (
    ModelSize,
    RunSummary,
    build_run_summary,
    log_run_summary,
    push_summary_to_wandb,
    save_run_summary,
)
from alien_ink.com.log import blank, detail, get_logger, step

from alien_ink.hf.validation import validate_cadence, validate_hardware, validate_schedule

log = get_logger("hf.trainer")

__all__ = [
    "CausalLmTrainerConfig",
    "ConsecutiveLossThresholdCallback",
    "DEFAULT_EPOCH_EVALS_PER_EPOCH",
    "apply_epoch_cadence",
    "best_model_metric",
    "build_causal_lm_trainer",
    "build_lm_data_collator",
    "build_trainer_callbacks",
    "build_training_arguments",
    "epoch_cadence_steps",
    "has_eval_examples",
    "ModuleKeyedTrainer",
    "optimizer_steps_per_epoch",
    "reporting_disabled",
    "save_model_and_tokenizer",
    "tokens_per_optimizer_step",
    "train_and_save",
]

# Subset / epoch runs: evaluate this many times per epoch (last tick = epoch end).
DEFAULT_EPOCH_EVALS_PER_EPOCH = 5
# Match the streamed reference ratio (50 log / 1000 eval ≈ 20 logs per eval).
_LOGS_PER_EVAL_INTERVAL = 20


@dataclass(frozen=True)
class CausalLmTrainerConfig:
    """Hyperparameters and bookkeeping for a causal-LM ``Trainer`` run.

    Length is either step-capped (``max_steps >= 1``) or epoch-based
    (``max_steps == -1`` and ``num_train_epochs > 0``). Positive ``max_steps``
    wins over epochs, matching Hugging Face ``TrainingArguments``.
    """

    output_dir: Path
    max_steps: int = 50_000
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 16
    learning_rate: float = 6e-4
    lr_scheduler_type: str = "cosine"
    warmup_steps: int | None = 2_000
    warmup_ratio: float | None = None
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    logging_steps: int = 50
    logging_nan_inf_filter: bool = True
    eval_steps: int = 1_000
    save_steps: int = 1_000
    save_total_limit: int = 2
    early_stopping_patience: int = 0
    stop_loss_metric: str | None = None
    stop_loss_threshold: float | None = None
    stop_loss_patience: int = 0
    seed: int = 101
    data_seed: int = 101
    prefer_fp16: bool = True
    prefer_bf16: bool = True
    gradient_checkpointing: bool = True
    dataloader_num_workers: int = 2
    dataloader_prefetch_factor: int | None = None
    dataloader_persistent_workers: bool = False
    tf32: bool | None = None
    torch_compile: bool = False
    optim: str = "adamw_torch"
    run_name: str = "causal-lm"
    report_to: str = "wandb"
    resume_from_checkpoint: str | Path | bool | None = None

    explicit_intervals: tuple[str, ...] = ()
    count_non_padding_tokens: bool = False
    eval_perplexity: bool = False
    record_cuda_peak: bool = False

    def uses_epochs(self) -> bool:
        """True when length is controlled by ``num_train_epochs``."""
        return self.max_steps < 0

    def validate(self) -> None:
        validate_hardware(self)
        validate_schedule(self)
        validate_cadence({
            "logging_steps": self.logging_steps,
            "eval_steps": self.eval_steps,
            "save_steps": self.save_steps,
        })
        if self.data_seed < 0:
            raise ValueError(f"data_seed must be >= 0, got {self.data_seed}")
        for name, value in (
            ("adam_beta1", self.adam_beta1),
            ("adam_beta2", self.adam_beta2),
        ):
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1), got {value}")


def tokens_per_optimizer_step(
    *,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    block_size: int,
    world_size: int | None = None,
) -> int:
    """Tokens consumed per optimizer step across the process group."""
    ws = distributed_world_size() if world_size is None else max(1, world_size)
    return (
        per_device_train_batch_size
        * gradient_accumulation_steps
        * block_size
        * ws
    )


def optimizer_steps_per_epoch(
    num_examples: int,
    *,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    world_size: int | None = None,
) -> int:
    """Optimizer steps in one epoch (matches HF ``Trainer`` dataloader math)."""
    if num_examples < 1:
        raise ValueError(f"num_examples must be >= 1, got {num_examples}")
    if per_device_train_batch_size < 1:
        raise ValueError(
            "per_device_train_batch_size must be >= 1, "
            f"got {per_device_train_batch_size}"
        )
    if gradient_accumulation_steps < 1:
        raise ValueError(
            "gradient_accumulation_steps must be >= 1, "
            f"got {gradient_accumulation_steps}"
        )
    ws = distributed_world_size() if world_size is None else max(1, world_size)
    len_dataloader = math.ceil(num_examples / (per_device_train_batch_size * ws))
    return max(
        len_dataloader // gradient_accumulation_steps
        + int(len_dataloader % gradient_accumulation_steps > 0),
        1,
    )


def epoch_cadence_steps(
    steps_per_epoch: int,
    *,
    evals_per_epoch: int = DEFAULT_EPOCH_EVALS_PER_EPOCH,
) -> dict[str, int]:
    """Log / eval / save cadence for epoch-based runs.

    Targets ``evals_per_epoch`` evenly spaced step evals (``steps // N``). The
    last scheduled eval lands on epoch end when ``steps`` divides evenly;
    otherwise :class:`_EpochEndEvalCallback` covers the epoch boundary.
    Checkpoints once per eval-group (≈ once per epoch); logging tracks the
    streamed reference density (~20 logs / eval).
    """
    if steps_per_epoch < 1:
        raise ValueError(f"steps_per_epoch must be >= 1, got {steps_per_epoch}")
    if evals_per_epoch < 1:
        raise ValueError(f"evals_per_epoch must be >= 1, got {evals_per_epoch}")
    n = min(evals_per_epoch, steps_per_epoch)
    eval_steps = max(1, steps_per_epoch // n)
    return {
        "logging_steps": max(1, eval_steps // _LOGS_PER_EVAL_INTERVAL),
        "eval_steps": eval_steps,
        "save_steps": eval_steps * n,
    }


def apply_epoch_cadence(
    config: CausalLmTrainerConfig,
    *,
    num_train_examples: int,
    world_size: int | None = None,
    evals_per_epoch: int = DEFAULT_EPOCH_EVALS_PER_EPOCH,
) -> CausalLmTrainerConfig:
    """Set step-based log/eval/save cadence for an epoch-length run."""
    if not config.uses_epochs():
        return config
    steps = optimizer_steps_per_epoch(
        num_train_examples,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        world_size=world_size,
    )
    cadence = epoch_cadence_steps(steps, evals_per_epoch=evals_per_epoch)
    explicit = config.explicit_intervals
    for key in explicit:
        cadence[key] = getattr(config, key)
    # Trainer requires saves to coincide with evaluations.
    if "eval_steps" in explicit and "save_steps" not in explicit:
        interval = cadence["eval_steps"]
        cadence["save_steps"] = interval * max(1, steps // interval)
    elif "save_steps" in explicit and "eval_steps" not in explicit:
        cadence["eval_steps"] = math.gcd(cadence["save_steps"], cadence["eval_steps"])
    detail(
        f"epoch cadence: {steps:,} steps/epoch → "
        f"log every {cadence['logging_steps']}, "
        f"eval every {cadence['eval_steps']} "
        f"save every {cadence['save_steps']}",
        logger=log,
    )
    return replace(config, **cadence)


class _EpochEndEvalCallback(TrainerCallback):
    """Ensure an eval runs at epoch end when step cadence misses the boundary."""

    def on_epoch_end(self, args, state, control, **kwargs):
        if args.eval_strategy != "steps" or args.eval_steps < 1:
            return control
        if state.global_step > 0 and state.global_step % args.eval_steps != 0:
            control.should_evaluate = True
        return control


def has_eval_examples(eval_dataset) -> bool:
    """True when eval has rows (accepts a single dataset or a named mapping)."""
    if eval_dataset is None:
        return False
    if isinstance(eval_dataset, Mapping):
        return len(eval_dataset) > 0 and all(
            len(dataset) > 0 for dataset in eval_dataset.values()
        )
    return len(eval_dataset) > 0


def reporting_disabled(report_to: str | list[str] | tuple[str, ...] | None) -> bool:
    """True when HF reporting should be off (no W&B / integrations)."""
    if report_to is None:
        return True
    if isinstance(report_to, str):
        return report_to.strip().lower() in {"", "none"}
    return len(report_to) == 0 or all(
        isinstance(item, str) and item.strip().lower() == "none" for item in report_to
    )


def _transformers_major_version() -> int:
    return int(version("transformers").split(".", maxsplit=1)[0])


def _warmup_training_args(config: CausalLmTrainerConfig) -> dict[str, int | float]:
    """Map alien-ink warmup fields onto HF ``TrainingArguments``.

    Transformers v5+ accepts a float ``warmup_steps`` (ratio) and deprecated
    ``warmup_ratio``. Passing both, or passing ``warmup_ratio=0`` alongside
    explicit step counts, overwrites ``warmup_steps`` in recent releases.
    """
    if config.warmup_ratio is not None:
        if _transformers_major_version() >= 5:
            return {"warmup_steps": config.warmup_ratio}
        return {"warmup_steps": 0, "warmup_ratio": config.warmup_ratio}
    steps = config.warmup_steps if config.warmup_steps is not None else 0
    if _transformers_major_version() >= 5:
        return {"warmup_steps": steps}
    return {"warmup_steps": steps, "warmup_ratio": 0.0}


def best_model_metric(eval_dataset) -> str:
    """Metric that drives best-model selection and early stopping.

    Named eval sets (a mapping) report per-set losses (``eval_<name>_loss``);
    the first named set is the reference. A single dataset keeps ``eval_loss``.
    """
    if isinstance(eval_dataset, Mapping) and len(eval_dataset) > 0:
        first = next(iter(eval_dataset))
        return f"eval_{first}_loss"
    return "eval_loss"


class OffloadTrainingArguments(TrainingArguments):
    @property
    def place_model_on_device(self) -> bool:
        return False


def resolve_loader_settings(
    config: CausalLmTrainerConfig, device: str, *, ordered: bool = False
) -> CausalLmTrainerConfig:
    if not config.dataloader_num_workers and config.dataloader_prefetch_factor is None:
        return config
    if device == "cuda" and not ordered and config.dataloader_num_workers:
        return config
    reason = "ordered stream" if ordered else f"{device} loader without workers"
    detail(f"Disabling loader workers and prefetch ({reason})", logger=log)
    return replace(
        config, dataloader_num_workers=0, dataloader_prefetch_factor=None,
        dataloader_persistent_workers=False,
    )


def build_training_arguments(
    config: CausalLmTrainerConfig,
    *,
    has_eval: bool,
    metric_for_best_model: str = "eval_loss",
    offloaded: bool = False,
) -> TrainingArguments:
    """Map ``CausalLmTrainerConfig`` onto HF ``TrainingArguments``."""
    config.validate()
    device, use_fp16, use_bf16 = device_info(
        prefer_bf16=config.prefer_bf16,
        prefer_fp16=config.prefer_fp16,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)

    report_to: str | list[str] = (
        "none" if reporting_disabled(config.report_to) else config.report_to
    )

    # Epoch-based subset runs use step cadence (N evals/epoch including epoch end)
    # rather than HF's once-per-epoch strategy.
    if not has_eval:
        eval_strategy = "no"
    else:
        eval_strategy = "steps"

    config = resolve_loader_settings(config, device)
    args: dict[str, Any] = dict(
        output_dir=str(config.output_dir),
        max_steps=config.max_steps,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        gradient_checkpointing=config.gradient_checkpointing,
        learning_rate=config.learning_rate,
        lr_scheduler_type=config.lr_scheduler_type,
        **_warmup_training_args(config),
        weight_decay=config.weight_decay,
        max_grad_norm=config.max_grad_norm,
        adam_beta1=config.adam_beta1,
        adam_beta2=config.adam_beta2,
        optim=config.optim,
        logging_steps=config.logging_steps,
        logging_nan_inf_filter=config.logging_nan_inf_filter,
        eval_strategy=eval_strategy,
        eval_steps=config.eval_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=has_eval,
        metric_for_best_model=metric_for_best_model if has_eval else None,
        greater_is_better=False,
        bf16=use_bf16,
        fp16=use_fp16,
        tf32=config.tf32,
        torch_compile=config.torch_compile,
        report_to=report_to,
        run_name=config.run_name,
        dataloader_pin_memory=device == "cuda",
        dataloader_num_workers=config.dataloader_num_workers,
        dataloader_persistent_workers=config.dataloader_persistent_workers,
        dataloader_prefetch_factor=config.dataloader_prefetch_factor,
        seed=config.seed,
        data_seed=config.data_seed,
        remove_unused_columns=False,
    )
    # Older Transformers versions expose a boolean that counts padding.
    counter = TrainingArguments.__dataclass_fields__.get("include_num_input_tokens_seen")
    if config.count_non_padding_tokens and counter and counter.default == "no":
        args["include_num_input_tokens_seen"] = "non_padding"
    if offloaded:
        args.update(save_only_model=True, load_best_model_at_end=False)
        return OffloadTrainingArguments(**args)
    return TrainingArguments(**args)


def build_lm_data_collator(tokenizer):
    """Pad causal-LM features while preserving precomputed ``labels``.

    Packed train blocks set ``labels = input_ids``; completion-eval rows mask
    the prompt with ``-100``. Hugging Face's
    ``DataCollatorForLanguageModeling(mlm=False)`` always overwrites labels
    from ``input_ids``, which would destroy that mask — so pad labels with
    ``-100`` when they are already present.
    """
    import torch

    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        if not features:
            raise ValueError("cannot collate an empty feature list")
        features = [dict(feature) for feature in features]
        has_labels = "labels" in features[0]
        labels_list = [feature.pop("labels") for feature in features] if has_labels else None
        batch = tokenizer.pad(features, return_tensors="pt")
        if labels_list is not None:
            max_len = int(batch["input_ids"].shape[1])
            padded = [
                (
                    [-100] * (max_len - len(labels)) + list(labels)
                    if getattr(tokenizer, "padding_side", "right") == "left"
                    else list(labels) + [-100] * (max_len - len(labels))
                ) for labels in labels_list
            ]
            batch["labels"] = torch.tensor(padded, dtype=torch.long)
        else:
            labels = batch["input_ids"].clone()
            if tokenizer.pad_token_id is not None:
                labels[labels == tokenizer.pad_token_id] = -100
            batch["labels"] = labels
        return batch

    return collate


class ModuleKeyedTrainer(Trainer):
    """``Trainer`` that saves weights under module names, not legacy Hub keys.

    transformers v5 re-saves legacy key names by default (e.g. GPT-NeoX
    ``lm_head`` back to ``embed_out``), but the Trainer's raw state-dict
    loads for ``load_best_model_at_end`` and ``resume_from_checkpoint`` skip
    the rename mapping — mismatched weights (like the LM head) are silently
    dropped. Saving module-named keys keeps both paths correct;
    ``from_pretrained`` loads either format.
    """

    eval_perplexity = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lm_train_stats = [0.0, 0.0, 0, 0, 0]
        self._lm_eval_stats = [0.0, 0.0, 0, 0, 0]
        self._lm_eval_pending = None
        self._lm_byte_length_cache: dict[int, int | None] = {}

    def _record_lm_stats(self, model, inputs, outputs):
        labels = inputs.get("labels")
        logits = getattr(outputs, "logits", None)
        if labels is None or logits is None or labels.ndim != 2:
            return
        stats = causal_lm_batch_stats(
            logits=logits,
            labels=labels,
            tokenizer=self.processing_class,
            byte_length_cache=self._lm_byte_length_cache,
        )
        per_row_nll, text_nll, token_counts, byte_counts = stats
        token_nll = float(per_row_nll.detach().sum().item())
        token_count = int(token_counts.sum().item())
        text_nll_sum = float(text_nll.detach().sum().item())
        invalid_rows = int(byte_counts.lt(0).sum().item())
        text_bytes = int(byte_counts.clamp_min(0).sum().item())
        if model.training:
            bucket = self._lm_train_stats
            bucket[0] += token_nll
            bucket[1] += text_nll_sum
            bucket[2] += token_count
            bucket[3] += text_bytes
            bucket[4] += invalid_rows
        else:
            # Per-example gathering trims duplicated rows from distributed eval.
            self._lm_eval_pending = (
                per_row_nll.detach(), text_nll.detach(),
                token_counts.detach(), byte_counts.clamp_min(0).detach(),
                byte_counts.lt(0).long().detach(),
            )

    def log(self, logs, *args, **kwargs):
        eval_loss_key = next(
            (key for key in logs if key.startswith("eval_") and key.endswith("_loss")),
            None,
        )
        if eval_loss_key is not None:
            prefix = eval_loss_key[:-5]
            token_nll, text_nll, token_count, byte_count, invalid_rows = self._lm_eval_stats
            likelihood_loss = token_nll / token_count if token_count > 0 else None
            if likelihood_loss is not None:
                logs[f"{prefix}_likelihood_loss"] = likelihood_loss
            if eval_loss_key in logs and not math.isfinite(float(logs[eval_loss_key])):
                raise ValueError(f"Non-finite validation loss: {logs[eval_loss_key]}")
            value = perplexity(token_nll, int(token_count))
            if value is not None:
                logs[f"{prefix}_perplexity"] = value
            bpb_value = None
            if invalid_rows == 0:
                value = bpb(text_nll, byte_count)
                if value is not None:
                    bpb_value = value
            logs[f"{prefix}_bpb_available"] = int(bpb_value is not None)
            if bpb_value is not None:
                logs[f"{prefix}_bpb"] = bpb_value
            self._lm_eval_stats = [0.0, 0.0, 0, 0, 0]
        elif "loss" in logs or (
            "train_loss" in logs and self._lm_train_stats[2] > 0
        ):
            import torch

            token_nll, text_nll, token_count, byte_count, invalid_rows = self._lm_train_stats
            reduced = self.accelerator.reduce(
                torch.tensor(
                    [token_nll, text_nll, token_count, byte_count, invalid_rows],
                    dtype=torch.float64,
                    device=self.args.device,
                ),
                reduction="sum",
            ).cpu().tolist()
            token_nll, text_nll, token_count, byte_count, invalid_rows = reduced
            mean_nll = token_nll / token_count if token_count > 0 else None
            value = perplexity(token_nll, int(token_count))
            if mean_nll is not None:
                logs["train_likelihood_loss"] = mean_nll
            if value is not None:
                logs["train_perplexity"] = value
            bpb_value = None
            if invalid_rows == 0:
                value = bpb(text_nll, int(byte_count))
                if value is not None:
                    bpb_value = value
            logs["train_bpb_available"] = int(bpb_value is not None)
            if bpb_value is not None:
                logs["train_bpb"] = bpb_value
            self._lm_train_stats = [0.0, 0.0, 0, 0, 0]
        super().log(logs, *args, **kwargs)
        if self.is_world_process_zero():
            path = Path(self.args.output_dir) / "metrics.jsonl"
            with path.open("a", encoding="utf-8") as handle:
                json.dump(
                    {"step": self.state.global_step, **logs},
                    handle,
                    ensure_ascii=False,
                    default=lambda value: float(value) if hasattr(value, "item") else str(value),
                )
                handle.write("\n")

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        loss, outputs = super().compute_loss(
            model, inputs, return_outputs=True, **kwargs
        )
        self._record_lm_stats(model, inputs, outputs)
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        self._lm_eval_pending = None
        result = super().prediction_step(
            model, inputs, prediction_loss_only, ignore_keys=ignore_keys
        )
        if self._lm_eval_pending is not None:
            gathered = self.accelerator.gather_for_metrics(self._lm_eval_pending)
            for index, values in enumerate(gathered):
                self._lm_eval_stats[index] += float(values.sum().item())
            self._lm_eval_pending = None
        return result

    def evaluate(self, *args, **kwargs):
        self._lm_eval_stats = [0.0, 0.0, 0, 0, 0]
        return super().evaluate(*args, **kwargs)

    def _save(self, output_dir=None, state_dict=None) -> None:
        if isinstance(self.args, OffloadTrainingArguments):
            from alien_ink.hf.inkling import save_adapter

            path = Path(output_dir or self.args.output_dir)
            save_adapter(self.model, path, self.state.global_step)
            self.processing_class.save_pretrained(path)
            return
        original = self.model.save_pretrained

        def save_pretrained(*args, **kwargs):
            kwargs["save_original_format"] = False
            return original(*args, **kwargs)

        self.model.save_pretrained = save_pretrained
        try:
            super()._save(output_dir, state_dict=state_dict)
        finally:
            del self.model.__dict__["save_pretrained"]


class MixtralTrainer(ModuleKeyedTrainer):
    """Train with the balancing penalty and evaluate with plain cross-entropy."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Average both CE and the balancing penalty across accumulation steps.
        self.model_accepts_loss_kwargs = False
        self._routes = None

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        cfg = self.model.config

        outputs = model(**inputs, output_router_logits=True)
        loss = outputs.loss
        likelihood_loss = loss - cfg.router_aux_loss_coef * outputs.aux_loss
        self._record_lm_stats(model, inputs, outputs)
        if not model.training:
            import torch

            # HF includes the balancing penalty whenever router logits are requested.
            loss = likelihood_loss
            logits = torch.stack(outputs.router_logits).reshape(cfg.num_hidden_layers, -1, cfg.num_local_experts)
            indices = logits.float().softmax(-1).topk(cfg.num_experts_per_tok).indices
            mask = inputs.get("attention_mask")
            weights = torch.ones_like(indices)
            if mask is not None:
                weights *= mask.reshape(1, -1, 1).long()
            counts = weights.new_zeros(cfg.num_hidden_layers, cfg.num_local_experts)
            counts.scatter_add_(1, indices.flatten(1), weights.flatten(1))
            self._routes = counts if self._routes is None else self._routes + counts
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        prefix = next((key[:-5] for key in logs if key.startswith("eval_") and key.endswith("_loss")), None)
        if self._routes is not None and prefix:
            counts = self.accelerator.reduce(self._routes, reduction="sum").float()
            shares = counts / counts.sum(1, keepdim=True).clamp_min(1)
            logs[f"{prefix}_expert_utilization"] = (counts > 0).float().mean().item()
            logs[f"{prefix}_expert_imbalance"] = (shares.max(1).values.mean() * counts.size(1)).item()
            self._routes = None
        super().log(logs, *args, **kwargs)


class SaveImprovementCallback(TrainerCallback):
    """Preserve improvements between scheduled checkpoint writes."""

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        metric = args.metric_for_best_model
        if not metric:
            return control
        metric = metric if metric.startswith("eval_") else f"eval_{metric}"
        value = (metrics or {}).get(metric)
        if value is not None and (
            state.best_metric is None
            or (value > state.best_metric if args.greater_is_better else value < state.best_metric)
        ):
            control.should_save = True
        return control


class SessionStartCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        self.started_at = monotonic()
        self.start_global_step = state.global_step
        self.start_tokens = getattr(state, "num_input_tokens_seen", None)

    def on_log(self, args, state, control, logs=None, **kwargs):
        # Trainer appends the history row before dispatching on_log.
        if "eval_perplexity" in (logs or {}):
            state.log_history[-1]["elapsed_sec"] = monotonic() - self.started_at


class ConsecutiveLossThresholdCallback(TrainerCallback):
    """Stop after a loss metric stays at/below a threshold for N eval steps."""

    def __init__(self, *, metric: str, threshold: float, patience: int) -> None:
        self.metric = metric
        self.threshold = threshold
        self.patience = patience
        self.count = 0
        self.last_step: int | None = None

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        del args, kwargs
        if state.global_step == self.last_step:
            return control
        value = (metrics or {}).get(self.metric)
        if value is None:
            return control
        self.last_step = state.global_step
        self.count = self.count + 1 if float(value) <= self.threshold else 0
        if self.count >= self.patience:
            control.should_training_stop = True
            log.info(
                "Stopping: %s <= %.6g for %d consecutive eval steps",
                self.metric,
                self.threshold,
                self.patience,
            )
        return control


def build_trainer_callbacks(
    config: CausalLmTrainerConfig,
    *,
    has_eval: bool,
) -> list:
    callbacks = [SaveImprovementCallback()] if has_eval else []
    if has_eval and config.uses_epochs():
        callbacks.append(_EpochEndEvalCallback())
    if has_eval and config.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=config.early_stopping_patience
            )
        )
    if has_eval and config.stop_loss_metric is not None:
        assert config.stop_loss_threshold is not None
        callbacks.append(
            ConsecutiveLossThresholdCallback(
                metric=config.stop_loss_metric,
                threshold=config.stop_loss_threshold,
                patience=config.stop_loss_patience,
            )
        )
    return callbacks


def build_causal_lm_trainer(
    *,
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    config: CausalLmTrainerConfig,
) -> Trainer:
    """Build a HF ``Trainer`` for causal LM with optional eval / early stopping.

    ``eval_dataset`` may be a single dataset or a mapping of named datasets
    (reported as ``eval_<name>_loss``; the first name drives best-model
    selection and early stopping).
    """
    has_eval = has_eval_examples(eval_dataset)
    callbacks = build_trainer_callbacks(config, has_eval=has_eval)
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    inkling = model_type == "inkling2_loop" and bool(getattr(model, "hf_device_map", None))
    if inkling:
        from alien_ink.hf.inkling import StepTimer

        callbacks.append(StepTimer())
    args = build_training_arguments(
        config,
        has_eval=has_eval,
        metric_for_best_model=best_model_metric(eval_dataset),
        offloaded=inkling,
    )
    if not has_eval:
        eval_arg = None
    elif isinstance(eval_dataset, Mapping):
        eval_arg = dict(eval_dataset)
    else:
        eval_arg = eval_dataset
    trainer_cls = MixtralTrainer if model_type == "mixtral" else ModuleKeyedTrainer
    trainer = trainer_cls(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_arg,
        processing_class=tokenizer,
        data_collator=build_lm_data_collator(tokenizer),
        callbacks=callbacks,
    )
    trainer.eval_perplexity = config.eval_perplexity
    return trainer


def save_model_and_tokenizer(trainer: Trainer, tokenizer, output_dir: Path) -> None:
    step("Saving model and tokenizer...", logger=log)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)
    detail(f"saved to {output_dir}", logger=log)


def _trainer_global_step(trainer: Trainer) -> int:
    state = getattr(trainer, "state", None)
    if state is None:
        return 0
    return int(getattr(state, "global_step", 0) or 0)


def summarize_training(
    *,
    trainer: Trainer,
    run_name: str,
    run_label: str,
    status: str,
    max_steps: int,
    tokens_per_step: int,
    model_size: ModelSize,
    accelerator: AcceleratorInfo,
    train_metrics: dict[str, Any] | None = None,
    train_loss: float | None = None,
    start_global_step: int = 0,
    start_tokens: int | None = None,
    want_wandb: bool = False,
) -> RunSummary:
    """Build, persist, log, and (if active) push an end-of-run summary."""
    trainer_metrics = dict(train_metrics or {})
    for log_row in getattr(getattr(trainer, "state", None), "log_history", ()):
        for key, value in log_row.items():
            if key.startswith(("train_", "eval_")) and key.endswith(
                ("_bpb", "_perplexity", "_likelihood_loss")
            ):
                trainer_metrics[key] = value
    summary = build_run_summary(
        run_name=run_name,
        run_label=run_label,
        status=status,
        global_step=_trainer_global_step(trainer),
        max_steps=max_steps,
        tokens_per_step=tokens_per_step,
        train_runtime_sec=None,
        start_global_step=start_global_step,
        train_loss=train_loss,
        model_size=model_size,
        accelerator=accelerator,
        trainer_metrics=trainer_metrics,
        start_tokens=start_tokens,
        input_tokens=(
            getattr(trainer.state, "num_input_tokens_seen", None)
            if getattr(trainer.args, "include_num_input_tokens_seen", None) == "non_padding"
            else None
        ),
    )
    blank(logger=log)
    log_run_summary(summary)
    save_run_summary(Path(trainer.args.output_dir), summary)
    if want_wandb:
        push_summary_to_wandb(summary)
    return summary


def train_and_save(
    *,
    trainer: Trainer,
    tokenizer,
    output_dir: Path,
    resume_from_checkpoint: str | Path | bool | None = None,
    run_name: str = "causal-lm",
    run_label: str = "regular",
    max_steps: int | None = None,
    tokens_per_step: int = 0,
    model_size: ModelSize | None = None,
    accelerator: AcceleratorInfo | None = None,
    want_wandb: bool = False,
    record_cuda_peak: bool = False,
) -> tuple[Trainer, RunSummary | None]:
    """Run ``trainer.train()``, save artifacts, and auto-summarize metrics.

    Always attempts an end-of-run summary (completed / interrupted / failed)
    when ``model_size`` and ``accelerator`` are provided so cross-GPU speed
    comparisons have a local ``run_summary.json`` even without W&B.
    """
    step("Starting training...", logger=log)
    if resume_from_checkpoint:
        detail(f"resume_from_checkpoint: {resume_from_checkpoint}", logger=log)

    status = "completed"
    train_metrics: dict[str, Any] = {}
    train_loss: float | None = None
    train_error: BaseException | None = None

    session = SessionStartCallback()
    if hasattr(trainer, "add_callback"):
        trainer.add_callback(session)
    measure_cuda = record_cuda_peak and accelerator is not None and accelerator.device == "cuda"
    try:
        if measure_cuda:
            torch.cuda.reset_peak_memory_stats(trainer.args.device)
        train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        train_metrics.update(getattr(train_result, "metrics", None) or {})
        train_loss = getattr(train_result, "training_loss", None)
        blank(logger=log)
        save_model_and_tokenizer(trainer, tokenizer, output_dir)
    except KeyboardInterrupt:
        status = "interrupted"
        step("Training interrupted; writing run summary...", logger=log)
    except Exception as exc:
        status = "failed"
        train_error = exc
        step(f"Training failed ({type(exc).__name__}); writing run summary...", logger=log)

    summary: RunSummary | None = None
    if model_size is not None and accelerator is not None:
        if measure_cuda:
            peak_mib = torch.cuda.max_memory_reserved(trainer.args.device) / 1024**2
            train_metrics["peak_cuda_reserved_mib"] = peak_mib
            detail(f"Peak CUDA reserved memory: {peak_mib:,.1f} MiB", logger=log)
        resolved_max = (
            max_steps if max_steps is not None else int(trainer.args.max_steps)
        )
        # Epoch mode leaves args.max_steps at -1; prefer the Trainer-computed plan.
        if resolved_max < 0:
            resolved_max = int(getattr(trainer.state, "max_steps", 0) or 0)
        summary = summarize_training(
            trainer=trainer,
            run_name=run_name,
            run_label=run_label,
            status=status,
            max_steps=resolved_max,
            tokens_per_step=tokens_per_step,
            model_size=model_size,
            accelerator=accelerator,
            train_metrics=train_metrics,
            train_loss=train_loss,
            want_wandb=want_wandb,
            start_tokens=getattr(session, "start_tokens", None),
            start_global_step=getattr(session, "start_global_step", 0),
        )

    if train_error is not None:
        raise train_error
    return trainer, summary
