"""Exercise single-model commands without training or network access."""

import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alien_ink import launch
from alien_ink.zdeck import available_zdecks, load_manifest

CLI = Path(__file__).parents[1] / "bin/zdeck.py"
PRE = "pre_tinystories_1m_1ep_mist"
SFT = "sft_pythia-160m_geo_mist"


@pytest.fixture
def main():
    return runpy.run_path(str(CLI))["main"]


def test_list_without_training_dependencies():
    result = subprocess.run(
        [sys.executable, "-S", str(CLI), "list"], check=True, capture_output=True, text=True
    )
    assert result.stdout.splitlines() == available_zdecks()


def test_filters_and_show(main, capsys):
    main(["list", "--stage", "pre", "--family", "gpt-neo"])
    names = capsys.readouterr().out.splitlines()
    assert PRE in names and SFT not in names
    assert "pre_tinystories_looped_731k_1ep_mist" not in names
    main(["list", "--stage", "sft", "--family", "Pythia"])
    assert SFT in capsys.readouterr().out.splitlines()
    main(["show", SFT])
    config = capsys.readouterr().out
    assert "EleutherAI/pythia-160m" in config and "hardware" in config


def test_check_all_selected(main, capsys):
    assert main(["check", PRE, SFT]) == 0
    assert main(["check", "missing_manifest", PRE, "also_missing"]) == 1
    output = capsys.readouterr()
    assert "1 valid, 2 failed" in output.out
    assert "missing_manifest" in output.err and "also_missing" in output.err


def test_preview_and_stage_guard(main, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    main(["run", SFT, "--dry-run", "--no-wandb"])
    output = capsys.readouterr().out
    assert "stage sft" in output and "wandb False" in output and ".log" in output
    with pytest.raises(ValueError, match="requires stage sft"):
        launch.launch(SFT, stage="pre", dry_run=True)
    assert not (tmp_path / "output").exists()


def test_foreground_override(main, monkeypatch):
    original, _ = load_manifest(PRE)
    calls = []
    monkeypatch.setattr(type(original), "train", lambda self: calls.append(self))
    main(["run", PRE, "--foreground", "--no-wandb"])
    assert calls == [original.with_wandb(enabled=False)]
    assert original.wandb.enabled


def test_detached_worker(main, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    commands = []

    def spawn(command, **kwargs):
        assert kwargs["start_new_session"]
        assert kwargs["stderr"] == subprocess.STDOUT
        assert Path(kwargs["stdout"].name).parent == Path("output/train")
        commands.append(command)
        return SimpleNamespace(pid=123)

    monkeypatch.setattr(launch.subprocess, "Popen", spawn)
    main(["run", SFT, "--no-wandb"])
    assert commands == [
        [sys.executable, "-u", "-m", "alien_ink.launch", "sft", SFT, "--foreground", "--no-wandb"]
    ]
