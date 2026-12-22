import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

from alien_ink.hf.metrics import count_model_params
from alien_ink.hf.model import build_model_from_scratch
from alien_ink.zdeck.pre_tinystories_1m_1ep_mist import MANIFEST

experiment = runpy.run_path(str(Path(__file__).parents[1] / "bin/xperiment-tinystories-looped-mist.py"))


def test_comparison_manifests():
    runs = experiment["manifests"]("test", 400_000, True)
    assert len({run.output_dir() for run in runs}) == 3
    tokenizer = SimpleNamespace(vocab_size=6144, bos_token_id=0, eos_token_id=1, pad_token_id=2)
    for run, loops, params in zip(runs, (1, 2, 4), (982800, 731088, 605232), strict=True):
        assert run.wandb.name == run.run_name and run.wandb.enabled
        assert run.hardware == MANIFEST.hardware
        assert run.schedule == MANIFEST.schedule
        assert run.data == MANIFEST.with_data(mode="subset", max_train_samples=400_000).data
        assert run.data.max_eval_samples == 1000
        assert run.model.n_loops == loops
        assert run.model.n_layer * loops == 8
        model = build_model_from_scratch(tokenizer, run.model)
        assert count_model_params(model).trainable_params == params


def test_incremental_report(tmp_path):
    path = tmp_path / "results.csv"
    trainer = SimpleNamespace(state=SimpleNamespace(log_history=[
        {"loss": 4}, {"eval_loss": 2}, {"eval_loss": 3},
    ]))
    summary = SimpleNamespace(
        status="completed", model={"trainable_params": 100}, global_step=5,
        tokens_trained=40960, train_loss=3.5, train_runtime_sec=10, tokens_per_sec=4096,
    )
    runs = experiment["manifests"]("test", 128, False)
    for run in runs[:2]:
        row = experiment["result"](run, trainer, summary, 15)
        experiment["report"](path, row)
        summary.model["trainable_params"] = 75
        summary.train_runtime_sec = 12
        trainer.state.log_history.append({"eval_loss": 3.25})
    summary.status = "interrupted"
    with pytest.raises(SystemExit) as exc:
        experiment["result"](runs[2], trainer, summary, 1)
    assert exc.value.code == 130
    with path.open() as stream:
        baseline, looped = csv.DictReader(stream)
    assert baseline["best_eval"] == "2"
    assert float(looped["eval_delta"]) == 0.25
    assert float(looped["time_ratio"]) == 1.2
    assert float(looped["reduction_pct"]) == 25
