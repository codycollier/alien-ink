"""Exercise both training entrypoints without Hub, GPU, or reporting services."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from alien_ink.com.device import AcceleratorInfo
from alien_ink.com.env import EnvConfig
from alien_ink.hf import pretrain, runtime, sft, trainer
from alien_ink.hf.completion import CompletionDataConfig
from alien_ink.hf.manifest import ScheduleConfig
from alien_ink.hf.ds import HubTextSource, PretrainDataConfig
from alien_ink.hf.metrics import ModelSize
from alien_ink.hf.model import PretrainedLmConfig
from alien_ink.hf.trainer import CausalLmTrainerConfig


def test_validation_elapsed_time(monkeypatch):
    clock = iter((11, 13.5, 20))
    monkeypatch.setattr(trainer, "monotonic", lambda: next(clock))
    state = SimpleNamespace(global_step=0, log_history=[])
    callback = trainer.SessionStartCallback()
    callback.on_train_begin(None, state, None)
    for logs in ({"loss": 3}, {"eval_perplexity": 10}, {"eval_perplexity": 8}):
        state.log_history.append(dict(logs))
        callback.on_log(None, state, None, logs=logs)
    assert [r.get("elapsed_sec") for r in state.log_history] == [None, 2.5, 9]


def test_cuda_peak_preserved_on_interrupt(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(trainer.torch.cuda, "reset_peak_memory_stats", events.append)
    monkeypatch.setattr(trainer.torch.cuda, "max_memory_reserved", lambda device: 3 * 1024**3)
    monkeypatch.setattr(trainer, "summarize_training", lambda **kw: kw["train_metrics"])

    def interrupt(**kwargs):
        events.append("train")
        raise KeyboardInterrupt

    _, metrics = trainer.train_and_save(
        trainer=SimpleNamespace(args=SimpleNamespace(device="cuda:1"), train=interrupt),
        tokenizer=None,
        output_dir=tmp_path,
        max_steps=2,
        model_size=ModelSize(10, 10, 8),
        accelerator=SimpleNamespace(device="cuda"),
        record_cuda_peak=True,
    )
    assert events == ["cuda:1", "train"]
    assert metrics["peak_cuda_reserved_mib"] == 3072


@pytest.mark.parametrize("stage", ["pre", "sft"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_training_entrypoint_artifacts_and_reporting(
    tmp_path, monkeypatch, stage, enabled, fails
):
    accel = AcceleratorInfo(
        device="cpu",
        use_fp16=False,
        use_bf16=False,
        precision="fp32",
        world_size=1,
        gpu_count=0,
        gpu_name=None,
        gpu_memory_total_gb=None,
        cuda_available=False,
        cuda_version=None,
        cudnn_version=None,
        torch_version="test",
        platform="test",
        python_version="test",
    )
    monkeypatch.setattr(runtime, "collect_accelerator_info", lambda **kw: accel)
    monkeypatch.setattr(runtime, "introspect", lambda **kw: "CPU")
    monkeypatch.setattr(
        runtime,
        "load_env",
        lambda *args, **kw: EnvConfig(
            None,
            None,
            kw["wandb_entity"],
            kw["wandb_project"],
        ),
    )
    seeds, reporting_dirs, events = [], [], []
    monkeypatch.setattr(runtime, "set_seed", seeds.append)
    monkeypatch.setattr(runtime, "set_wandb_dir", reporting_dirs.append)
    pushed = []
    monkeypatch.setattr(trainer, "push_summary_to_wandb", pushed.append)

    @contextmanager
    def reporting(**kw):
        events.append(("enter", kw))
        try:
            yield
        finally:
            events.append(("exit", None))

    monkeypatch.setattr(runtime, "wandb_run", reporting)
    error = RuntimeError("training failed")

    class FakeTrainer:
        def __init__(self, **kw):
            config = kw["config"]
            self.args = SimpleNamespace(
                output_dir=config.output_dir,
                include_num_input_tokens_seen="non_padding" if config.count_non_padding_tokens else "no",
            )
            self.state = SimpleNamespace(global_step=2, num_input_tokens_seen=30)

        def add_callback(self, callback):
            self.callback = callback

        def train(self, *, resume_from_checkpoint):
            assert resume_from_checkpoint == "checkpoint-2"
            self.callback.on_train_begin(self.args, self.state, None)
            self.state.global_step = 3
            self.state.num_input_tokens_seen = 42
            if fails:
                raise error
            return SimpleNamespace(metrics={"train_runtime": 1.0}, training_loss=0.5)

        def save_model(self, output_dir):
            (tmp_path / "model.saved").touch()

    tokenizer = SimpleNamespace(
        vocab_size=16, save_pretrained=lambda path: (path / "tokenizer.saved").touch()
    )
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=32))
    stage_module = pretrain if stage == "pre" else sft
    loader = (
        "build_model_and_tokenizer"
        if stage == "pre"
        else "load_hub_model_and_tokenizer"
    )
    monkeypatch.setattr(stage_module, loader, lambda config: (model, tokenizer))
    monkeypatch.setattr(
        stage_module, "count_model_params", lambda *args, **kw: ModelSize(10, 10, 8)
    )
    monkeypatch.setattr(stage_module, "prepare_lm_datasets", lambda *args: ([{}], [{}]))
    monkeypatch.setattr(
        runtime, "build_causal_lm_trainer", lambda **kw: FakeTrainer(**kw)
    )
    data = PretrainDataConfig(
        source=HubTextSource(dataset="fake/text"), block_size=8, mode="complete"
    )
    schedule = ScheduleConfig(max_steps=-1, logging_steps=7)
    trainer_config = CausalLmTrainerConfig(
        output_dir=tmp_path, max_steps=-1, logging_steps=7, explicit_intervals=("logging_steps",)
    )
    if stage == "pre":
        config = pretrain.PretrainConfig(data=data, trainer=trainer_config)
        entrypoint = pretrain.pretrain
    else:
        path = tmp_path / "completion.json"
        path.write_text("[]")
        data = CompletionDataConfig(train_path=str(path), max_length=32)
        monkeypatch.setattr(sft, "prepare_completion_datasets", lambda *args: ([{}], [{}]))
        config = sft.SftConfig(
            data=data,
            model=PretrainedLmConfig(model_name="fake/model"),
            trainer=trainer_config,
        )
        entrypoint = sft.finetune
    kwargs = dict(
        use_wandb=enabled,
        wandb_entity="test",
        wandb_project="test",
        wandb_name="resolved-name",
        resume_from_checkpoint="checkpoint-2",
        env_files=(),
        extra_configs={"schedule": schedule},
    )
    if fails:
        with pytest.raises(RuntimeError) as raised:
            entrypoint(config, **kwargs)
        assert raised.value is error
    else:
        result, summary = entrypoint(config, **kwargs)
        assert result.state.global_step == 3
        assert summary.status == "completed"
    payload = json.loads((tmp_path / "run_config.json").read_text())
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert payload["model_size"] == {
        "total_params": 10,
        "trainable_params": 10,
        "non_embedding_params": 8,
    }
    assert payload["schedule"]["eval_steps"] is None
    for key, value in (("logging_steps", 7), ("eval_steps", 1), ("save_steps", 1)):
        assert payload["trainer"][key] == events[0][1]["config"][f"trainer.{key}"] == value
    assert payload["trainer"]["run_name"] == "resolved-name"
    assert payload["trainer"]["report_to"] == ("wandb" if enabled else "none")
    assert summary["status"] == ("failed" if fails else "completed")
    if stage == "sft":
        assert summary["token_count_source"] == "non_padding"
        assert summary["tokens_trained"] == 42
        assert summary["session_tokens"] == 12
        assert payload["model"]["model_name"] == "fake/model"
    else:
        assert summary["token_count_source"] == "estimated"
        assert "arch" in payload
    assert (tmp_path / "model.saved").exists() is not fails
    assert (tmp_path / "tokenizer.saved").exists() is not fails
    assert seeds == [trainer_config.seed]
    assert reporting_dirs == ([tmp_path] if enabled else [])
    assert events[0][1]["enabled"] is enabled
    assert events[-1][0] == "exit"
    assert len(pushed) == int(enabled)


def test_moved_helpers_keep_compatibility_imports():
    from alien_ink.com import serialization, wb
    from alien_ink.hf import completion, ds, eval

    assert wb.serialize_config is serialization.serialize_config
    assert pretrain.prepare_lm_datasets is ds.prepare_lm_datasets
    for name in (
        "EvalItem",
        "load_eval_items",
        "tokenize_prompt_completion",
        "build_completion_eval_dataset",
    ):
        assert getattr(eval, name) is getattr(completion, name)


def test_loader_policy_with_simulated_cuda(tmp_path):
    from alien_ink.hf.curriculum import Curriculum, CurriculumPhase
    from alien_ink.hf.ds import c4_english, wikipedia_english, wikipedia_english_subset

    config = CausalLmTrainerConfig(
        output_dir=tmp_path, dataloader_num_workers=4,
        dataloader_prefetch_factor=2, dataloader_persistent_workers=True,
    )
    independent = c4_english()
    curriculum = Curriculum(phases=(CurriculumPhase(data=independent, steps=2),))
    for data in (wikipedia_english(), curriculum):
        effective = runtime.effective_loader_config(config, data, "cuda")
        assert effective.dataloader_num_workers == 0
        assert effective.dataloader_prefetch_factor is None
        assert not effective.dataloader_persistent_workers
    for data in (independent, wikipedia_english_subset()):
        assert runtime.effective_loader_config(config, data, "cuda") == config
