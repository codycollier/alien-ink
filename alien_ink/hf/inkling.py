"""Single-GPU, text-only Inkling LoRA with a frozen, streamed prefix."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import psutil
import torch
from accelerate import cpu_offload
from transformers import AutoTokenizer, TrainerCallback

from alien_ink.hf.model import INKLING_BASE, LoraConfig

REVISION = "b733a3f3232b24bf3f8015d80ca16705d972d40a"


def adapter_targets(base) -> list[str]:
    try:
        text = base.model.language_model
    except AttributeError as exc:
        raise ValueError("Expected Inkling2LoopForConditionalGeneration") from exc
    last = len(text.layers) - 1
    if last < text.config.loop_layer_index_end or text.config.loop_num_passes != 3:
        raise ValueError(
            "Expected three Inkling passes followed by a final decoder block"
        )
    targets = [
        f"model.language_model.layers.{last}.self_attn.{projection}.linear"
        for projection in ("q_proj", "v_proj")
    ]
    modules = dict(base.named_modules())
    if not all(isinstance(modules.get(name), torch.nn.Linear) for name in targets):
        raise ValueError(f"Missing Inkling linear projections: {targets}")
    return targets


def attach_adapter(base, config: LoraConfig, checkpoint: Path | None = None):
    from peft import LoraConfig as PeftLoraConfig
    from peft import PeftModel, get_peft_model

    targets = adapter_targets(base)
    base.requires_grad_(False)
    base.config.use_cache = False
    base.config.text_config.use_cache = False
    base.generation_config.use_cache = False
    if checkpoint is None:
        adapter = PeftLoraConfig(
            r=config.rank,
            lora_alpha=config.alpha,
            lora_dropout=config.dropout,
            target_modules=targets,
            revision=REVISION,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, adapter)
    else:
        saved = PeftLoraConfig.from_pretrained(str(checkpoint))
        if set(saved.target_modules) != set(targets):
            raise ValueError("Expected only Inkling final-block Q/V adapters")
        model = PeftModel.from_pretrained(base, str(checkpoint), config=saved).eval()
    expected = {
        f"{name}.lora_{matrix}.default.weight"
        for name in targets
        for matrix in ("A", "B")
    }
    actual = {n for n, p in base.named_parameters() if p.requires_grad}
    if actual != (expected if checkpoint is None else set()):
        raise ValueError(f"Unexpected trainable Inkling parameters: {actual}")
    return model


def place_model(model, device: torch.device) -> None:
    base = model.get_base_model()
    text = base.model.language_model
    resident = [
        text.embed_tokens,
        text.message_input,
        text.layers[-1],
        text.final_input,
        text.norm,
        base.lm_head,
        base.logit_softcap,
    ]
    for module in resident:
        module.to(device)
    for layer in text.layers[:-1]:
        # Load the whole block, including expert tensors accessed directly.
        cpu_offload(
            layer,
            execution_device=device,
            offload_buffers=True,
            preload_module_classes=[type(layer).__name__],
        )
        if any(not p.is_meta for p in layer.parameters()):
            raise RuntimeError("Accelerate failed to offload a frozen Inkling block")
    if any(p.device != device for m in resident for p in m.parameters()):
        raise RuntimeError("Inkling output block and adapters must remain GPU-resident")
    # Accelerate uses the map to skip its own whole-model .to(device).
    model.hf_device_map = {
        "model.vision_tower": "cpu",
        "model.language_model": device,
        "lm_head": device,
        **{
            f"model.language_model.layers.{i}": "cpu"
            for i in range(len(text.layers) - 1)
        },
    }


def load_inkling(config: LoraConfig, checkpoint: Path | None = None):
    try:
        import peft
        from transformers import Inkling2LoopForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError(
            "Install native Inkling support with uv sync --extra inkling"
        ) from exc

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Inkling requires a BF16-capable CUDA GPU")
    if torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Run Inkling in a single process with one visible CUDA GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.mem_get_info(device)[0] < 6 * 2**30:
        raise RuntimeError("Free at least 6 GiB of GPU memory before loading Inkling")
    if psutil.virtual_memory().available < 50 * 2**30:
        raise RuntimeError(
            "Inkling needs at least 50 GiB free host RAM plus loading overhead"
        )
    if checkpoint is not None:
        saved = peft.PeftConfig.from_pretrained(str(checkpoint))
        if saved.base_model_name_or_path != INKLING_BASE or saved.revision != REVISION:
            raise ValueError(
                "Inkling adapter base or revision does not match this recipe"
            )
    torch.cuda.reset_peak_memory_stats(device)
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint or INKLING_BASE, revision=REVISION
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Bound peak RAM while Transformers dequantizes the published expert tensors.
    with patch.dict(os.environ, HF_DEACTIVATE_ASYNC_LOAD="1"):
        base = Inkling2LoopForConditionalGeneration.from_pretrained(
            INKLING_BASE,
            revision=REVISION,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            use_kernels=False,
        )
    model = attach_adapter(base, config, checkpoint)
    place_model(model, device)
    return model, tokenizer


class StepTimer(TrainerCallback):
    """Time the optimizer step separately from evaluation and saving."""

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.start = perf_counter()

    def on_step_end(self, args, state, control, model, **kwargs):
        torch.cuda.synchronize()
        model.last_step_seconds = perf_counter() - self.start


def save_adapter(model, path: Path, step: int) -> None:
    import resource

    model.save_pretrained(path, save_embedding_layers=False)
    metadata = {
        "revision": REVISION,
        "step": step,
        "last_step_seconds": getattr(model, "last_step_seconds", None),
        "trainable_params": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    (path / "inkling.json").write_text(json.dumps(metadata, indent=2) + "\n")
