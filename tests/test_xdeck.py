import json
import shutil
import subprocess
import sys
from dataclasses import replace

import pytest

from alien_ink.research import capture_run, load_results, rank_results
from alien_ink.research.archive import ROOT, folder, new, recipe_folder
from alien_ink.research.report import build, wrap_prose
from alien_ink.research.results import LIMIT
from alien_ink.xdeck import available_xperiments, boards


@pytest.fixture
def archive(tmp_path):
    root = tmp_path / "research"
    slug = new("control", root)
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_config.json").write_text(
        json.dumps({"created_at_unix": 100, "trainer": {"output_dir": "/home/example"}})
    )
    (run / "run_summary.json").write_text(
        json.dumps({"status": "completed", "train_runtime_sec": 10, "global_step": 2})
    )
    csv = run / "test.csv"
    csv.write_text("step,eval_loss,eval_perplexity\n1,1,2.71828\n2,2,7.3890560989\n")
    return root, slug, run, csv


def test_capture(archive):
    root, slug, run, csv = archive
    gpu = run / "gpu.csv"
    gpu.write_text(
        "".join(
            f"1970/01/01 00:01:{sec}.000, 100, {power}, 1, 1\n"
            for sec, power in [(30, 500), (40, 50), (45, 100), (55, 500)]
        )
    )

    def capture():
        return capture_run(slug, "a", run, csv, gpu, root=root, timezone="UTC")

    result = capture()
    assert capture() == result
    assert result.metrics["best_perplexity"] == 2.71828
    assert result.metrics["final_perplexity"] == 7.3890560989
    assert result.metrics["gpu_mean_power_w"] == 75
    assert "output_dir" not in (folder(root, slug) / "runs/run/run_config.json").read_text()
    csv.write_text(csv.read_text().replace("2.71828", "2.718"))
    with pytest.raises(ValueError, match="Conflicting"):
        capture()
    other = new("other", root)
    with pytest.raises(ValueError, match="Duplicate"):
        capture_run(other, "b", run, csv, root=root)
    (folder(root, slug) / "runs/run/validation.csv").write_text("bad")
    with pytest.raises(ValueError, match="Invalid artifact"):
        load_results(root=root)


def test_offline(archive):
    root, slug, run, csv = archive
    samples = run / "samples.txt"
    samples.write_text("x" * (LIMIT + 1))
    r = capture_run(slug, "a", run, csv, root=root, samples=samples)
    assert not r.artifacts["samples.txt"]["retained"]
    (run / "run_summary.json").unlink()
    (run / "run_config.json").write_text('{"run_name":"repeat"}')
    capture_run(slug, "a", run, root=root, status="interrupted")
    shutil.rmtree(run)
    path = folder(root, slug)
    (path / "analysis.md").write_text("Keep these notes")
    build(root)
    build(root, check=True)
    assert (root / "README.md").exists()
    assert not (root / "INDEX.md").exists()
    assert f"[Control](xperiments/{slug}/report.md)" in (root / "README.md").read_text()
    assert "Keep these notes" in (path / "report.md").read_text()
    assert len(load_results(root=root)) == 2
    with (recipe_folder(root, slug) / "xperiment.py").open("a") as f:
        f.write(
            'from dataclasses import replace\nXPERIMENT=replace(XPERIMENT,references=("missing",))\n'
        )
    with pytest.raises(ValueError, match="Broken reference"):
        build(root)


@pytest.mark.parametrize(
    "bad", [{"env": {"PATH": "x"}}, {"nested": {"api_key": "xyz"}}, {"run_name": "../escape"}]
)
def test_sensitive(archive, bad):
    root, slug, run, csv = archive
    (run / "run_config.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        capture_run(slug, "a", run, csv, root=root)


def test_archive():
    build(check=True)
    stamps = ("212852-748936", "220030-000001", "182913-826516", "053923-996940", "220641-670215")
    results = [r for r in load_results() if r.run_name.endswith(stamps)]
    board = next(b for b in boards(ROOT) if b.slug == "tinystories-2b-perplexity")
    ranked = rank_results(board, results)
    assert [
        (r.case, r.metrics["trainable_params"], round(r.metrics["final_perplexity"], 6))
        for r in ranked
    ] == [
        ("8x1", 982800, 7.685019),
        ("middle-loop", 731088, 8.803765),
        ("4x2", 731088, 8.856954),
        ("4x1", 731088, 9.019238),
        ("2x4", 605232, 10.272277),
        ("2x1", 605232, 10.676363),
    ]
    r = ranked[0]
    for key in ("tokenizer_sha256", "seed", "max_eval_samples", "eval_source"):
        assert not rank_results(board, [replace(r, evaluation={**r.evaluation, key: None})])
    for key, value in [("tokens_trained", 1), ("final_perplexity", float("nan"))]:
        assert not rank_results(board, [replace(r, metrics={**r.metrics, key: value})])
    assert not rank_results(board, [replace(r, status="failed")])
    repeated = replace(r, run_name="a")
    assert rank_results(board, [r, repeated]) == [repeated, r]
    assert rank_results(replace(board, run_refs=("a",)), [r, repeated]) == [repeated]
    assert len(available_xperiments(series="tinystories-recurrence", tag="recurrence")) >= 4


def test_lightweight():
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import sys; from alien_ink.xdeck import available_xperiments; available_xperiments(); assert not set(sys.modules).intersection(('torch','transformers','datasets','wandb'))",
        ],
        check=True,
        cwd=ROOT.parent,
    )


def test_worker_capture(archive, monkeypatch):
    from functools import partial
    from types import SimpleNamespace

    import alien_ink.research as research
    import alien_ink.research.tinystories as worker

    root, slug, run, _ = archive
    monkeypatch.chdir(root.parent)
    monkeypatch.setattr(worker, "ROOT", root.parent)
    monkeypatch.setattr(worker.signal, "signal", lambda *args: None)
    monkeypatch.setattr(research, "capture_run", partial(capture_run, root=root))
    history = [dict(step=2, epoch=1, eval_loss=1, eval_perplexity=2.71828)]
    trainer = SimpleNamespace(state=SimpleNamespace(log_history=history))
    summary = SimpleNamespace(
        status="completed",
        global_step=2,
        tokens_per_step=1,
        tokens_trained=2,
        tokens_per_sec=1,
        train_loss=1,
    )
    manifest = SimpleNamespace(
        model=SimpleNamespace(family="test", n_layer=1, n_loops=1, loop_edge_layers=0),
        data=SimpleNamespace(max_train_samples=2, max_eval_samples=1),
        schedule=SimpleNamespace(num_train_epochs=1),
        wandb=SimpleNamespace(enabled=False),
        output_dir=lambda: run,
        train=lambda: (trainer, summary),
    )

    def launch(case, target):
        flags = ["--foreground", "--capture", target, "--stamp", case]
        monkeypatch.setattr(sys, "argv", ["test.py", *flags])
        args = SimpleNamespace(capture=target, dry_run=False)
        worker.train(manifest, case, args, root.parent / f"{case}.csv")

    launch("first", slug)
    with pytest.raises(SystemExit, match="Retry with python bin/xdeck.py capture"):
        launch("second", "unknown")
    (first,) = load_results(root=root)
    assert first.case == "first"
    assert first.provenance["runner_args"][-1] == "first"


def test_recipes_match_archived_runs():
    from alien_ink.research.cases import compose
    from alien_ink.xdeck import load_cases

    for x in available_xperiments(series="tinystories-recurrence"):
        if x.executor != "tinystories":
            continue
        cases = load_cases(x)
        for r in load_results(x.slug):
            if not r.run_name.endswith(
                (
                    "212852-748936",
                    "220030-000001",
                    "182913-826516",
                    "053923-996940",
                    "220641-670215",
                )
            ):
                continue
            base = folder(ROOT, x.slug) / "runs" / r.run_name
            config = json.loads((base / "run_config.json").read_text())
            stamp = r.run_name[-22:]
            case = cases[r.case]
            run = compose(x, case, stamp, wandb=False)
            assert run.run_name == r.run_name
            assert (
                r.artifacts["validation.csv"]["path"] == f"output/logs/{case.log_stem}-{stamp}.csv"
            )
            assert run.data.max_train_samples == config["data"]["max_train_samples"]
            assert run.schedule.num_train_epochs == config["schedule"]["num_train_epochs"]
            for key in ("family", "n_layer", "n_loops", "loop_edge_layers"):
                assert getattr(run.model, key) == config["arch"].get(key, 0)


def test_duplicate_case(archive):
    from alien_ink.xdeck import load_cases, load_xperiment

    root, slug, _, _ = archive
    x = replace(load_xperiment(slug, root), executor="tinystories", manifests=("example",))
    (recipe_folder(root, slug) / "cases.py").write_text(
        "from alien_ink.research import Case\n"
        'CASES = (Case(name="a",family="gpt-neo",n_layer=1,n_loops=1),)*2\n'
    )
    with pytest.raises(ValueError, match="Duplicate case"):
        load_cases(x, root)


def test_scaffold_separates_definition_and_research_records(archive):
    from alien_ink.research.xperiment import Xperiment
    from alien_ink.xdeck import load_xperiment

    root, slug, _, _ = archive
    recipe = root.parent / "alien_ink" / "xdeck" / "xperiments" / slug
    record = root / "xperiments" / slug
    assert {p.name for p in recipe.iterdir()} == {"xperiment.py"}
    assert {p.name for p in record.iterdir()} == {"analysis.md"}
    assert isinstance(load_xperiment(slug, root), Xperiment)
    build(root)
    assert (
        f"../../../alien_ink/xdeck/xperiments/{slug}/xperiment.py"
        in (record / "report.md").read_text()
    )
    assert "[Research index](../../README.md)" in (record / "report.md").read_text()
    recipe.rename(root.parent / "backup")
    with pytest.raises(ValueError, match="without definitions"):
        build(root)


def test_wrap_prose():
    prefix = "a" * 78
    prose = f"{prefix} [two words](file.md) `two words`"
    code = f"```sh\n{prose}\n```"
    table = f"| {prose} |"
    assert wrap_prose(f"{prose}\n{code}\n{table}") == (
        f"{prefix}\n[two words](file.md) `two words`\n{code}\n{table}"
    )


def test_wrap_bullet_with_long_link():
    path = "a" * 75
    assert wrap_prose(f"- [Details]({path})") == f"- [Details](\n  {path})"
    assert wrap_prose("- " + "a" * 81 + " more") == "- " + "a" * 81 + "\n  more"


def test_middle_loop_batch_pair():
    from alien_ink.research.cases import compose
    from alien_ink.xdeck import load_cases, load_xperiment

    x = load_xperiment("20261231-tinystories-batch")
    a, b = [compose(x, case, "test") for case in load_cases(x).values()]
    assert (a.hardware.effective_batch_size, b.hardware.effective_batch_size) == (16, 32)
    assert replace(a.hardware, gradient_accumulation_steps=8) == b.hardware
    assert a.schedule == b.schedule and a.schedule.num_train_epochs == 3
    assert a.model == b.model and a.data == b.data
