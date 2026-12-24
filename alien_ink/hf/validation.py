"""Checks shared by manifest and runtime configurations."""


def validate_hardware(config) -> None:
    if config.per_device_train_batch_size < 1:
        raise ValueError(
            "per_device_train_batch_size must be >= 1, "
            f"got {config.per_device_train_batch_size}"
        )
    if config.per_device_eval_batch_size < 1:
        raise ValueError(
            "per_device_eval_batch_size must be >= 1, "
            f"got {config.per_device_eval_batch_size}"
        )
    if config.gradient_accumulation_steps < 1:
        raise ValueError(
            "gradient_accumulation_steps must be >= 1, "
            f"got {config.gradient_accumulation_steps}"
        )
    if config.dataloader_num_workers < 0:
        raise ValueError(
            f"dataloader_num_workers must be >= 0, got {config.dataloader_num_workers}"
        )
    if (
        config.dataloader_prefetch_factor is not None
        and config.dataloader_prefetch_factor < 1
    ):
        raise ValueError(
            "dataloader_prefetch_factor must be >= 1 when set, "
            f"got {config.dataloader_prefetch_factor}"
        )
    if config.dataloader_persistent_workers and config.dataloader_num_workers < 1:
        raise ValueError(
            "dataloader_persistent_workers requires dataloader_num_workers >= 1"
        )
    if not config.optim.strip():
        raise ValueError("optim must be a non-empty string")


def validate_schedule(config) -> None:
    if config.max_steps == 0 or config.max_steps < -1:
        raise ValueError(
            f"max_steps must be >= 1 or -1 (epoch mode), got {config.max_steps}"
        )
    if config.num_train_epochs <= 0:
        raise ValueError(
            f"num_train_epochs must be > 0, got {config.num_train_epochs}"
        )
    if config.learning_rate <= 0:
        raise ValueError(f"learning_rate must be > 0, got {config.learning_rate}")
    if config.warmup_steps is not None and config.warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {config.warmup_steps}")
    if config.warmup_ratio is not None and not 0.0 <= config.warmup_ratio < 1.0:
        raise ValueError(
            f"warmup_ratio must be in [0, 1), got {config.warmup_ratio}"
        )
    if config.warmup_steps is not None and config.warmup_ratio is not None:
        raise ValueError("set only one of warmup_steps and warmup_ratio")
    if (
        not config.uses_epochs()
        and config.warmup_steps is not None
        and config.warmup_steps > config.max_steps
    ):
        raise ValueError(
            f"warmup_steps ({config.warmup_steps}) cannot exceed "
            f"max_steps ({config.max_steps})"
        )
    if config.weight_decay < 0:
        raise ValueError(f"weight_decay must be >= 0, got {config.weight_decay}")
    if config.max_grad_norm <= 0:
        raise ValueError(f"max_grad_norm must be > 0, got {config.max_grad_norm}")
    if config.seed < 0:
        raise ValueError(f"seed must be >= 0, got {config.seed}")
    if config.save_total_limit < 1:
        raise ValueError(
            f"save_total_limit must be >= 1, got {config.save_total_limit}"
        )
    if config.early_stopping_patience < 0:
        raise ValueError(
            "early_stopping_patience must be >= 0, "
            f"got {config.early_stopping_patience}"
        )
    stop_fields = (
        config.stop_loss_metric,
        config.stop_loss_threshold,
        config.stop_loss_patience or None,
    )
    if any(value is not None for value in stop_fields) and not all(
        value is not None for value in stop_fields
    ):
        raise ValueError(
            "stop_loss_metric, stop_loss_threshold, and positive "
            "stop_loss_patience must be set together"
        )
    if config.stop_loss_metric is not None and not config.stop_loss_metric.strip():
        raise ValueError("stop_loss_metric must be a non-empty string")
    if config.stop_loss_threshold is not None and config.stop_loss_threshold < 0:
        raise ValueError(
            f"stop_loss_threshold must be >= 0, got {config.stop_loss_threshold}"
        )
    if config.stop_loss_patience < 0:
        raise ValueError(
            f"stop_loss_patience must be >= 0, got {config.stop_loss_patience}"
        )


def validate_cadence(cadence) -> None:
    for name, value in cadence.items():
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
    if cadence["save_steps"] % cadence["eval_steps"] != 0:
        raise ValueError("save_steps must be a multiple of eval_steps")
