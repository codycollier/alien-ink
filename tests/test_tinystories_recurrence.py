from alien_ink.research import tinystories as worker
from alien_ink.research.cases import compose
from alien_ink.xdeck import load_cases, load_xperiment

SLUG = "20261228-tinystories-recurrence"


def test_matched_runs():
    x = load_xperiment(SLUG)
    cases = load_cases(x)
    runs = [compose(x, cases[case], "test", 1_900_000, False) for case in ("4x1", "2x4", "2x1")]
    assert len({run.output_dir() for run in runs}) == 3
    assert [(r.model.n_layer, r.model.n_loops) for r in runs] == [(4, 1), (2, 4), (2, 1)]
    for run in runs:
        assert run.schedule == runs[0].schedule
        assert run.schedule.num_train_epochs == 5
        assert run.data == runs[0].data
        assert run.hardware == runs[0].hardware
        assert not run.wandb.enabled


def test_handoff(tmp_path):
    calls = []

    def record(command, **kwargs):
        assert kwargs["check"]
        calls.append((command[command.index("--case") + 1], kwargs["stdout"].name))

    worker.execute(load_xperiment(SLUG), [], root=tmp_path, run_worker=record)
    assert [case for case, _ in calls] == ["4x1", "2x4"]
    assert calls[0][1] != calls[1][1]
