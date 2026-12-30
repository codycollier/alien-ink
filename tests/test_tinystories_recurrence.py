from pathlib import Path
import runpy
import sys

import pytest


@pytest.fixture
def runner(monkeypatch):
    scripts = Path(__file__).parents[1] / "bin"
    monkeypatch.syspath_prepend(str(scripts))
    return runpy.run_path(str(scripts / "xperiment-tinystories-recurrence-mist.py"))


def test_matched_runs(runner):
    runs = [runner["manifest"](case, "test", 1_900_000, False) for case in ("4x1", "2x4", "2x1")]
    assert len({run.output_dir() for run in runs}) == 3
    assert [(r.model.n_layer, r.model.n_loops) for r in runs] == [(4, 1), (2, 4), (2, 1)]
    for run in runs:
        assert run.schedule == runs[0].schedule
        assert run.schedule.num_train_epochs == 5
        assert run.data == runs[0].data
        assert run.hardware == runs[0].hardware
        assert not run.wandb.enabled


def test_handoff(runner, tmp_path, monkeypatch):
    calls = []

    def record(command, **kwargs):
        assert kwargs["check"]
        calls.append((command[command.index("--case") + 1], kwargs["stdout"].name))

    monkeypatch.setattr(sys, "argv", ["runner"])
    monkeypatch.setitem(runner["main"].__globals__, "ROOT", tmp_path)
    monkeypatch.setattr(runner["subprocess"], "run", record)
    runner["main"]()
    assert [case for case, _ in calls] == ["4x1", "2x4"]
    assert calls[0][1] != calls[1][1]
