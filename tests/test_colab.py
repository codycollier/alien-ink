"""Unit tests for Google Colab CLI driver, TPU/GPU profiles, and zdeck --colab."""

from __future__ import annotations

import tarfile
from pathlib import Path

import pytest

from alien_ink.colab.cli import (
    ColabCliError,
    build_colab_cmd,
    colab_session,
    exec_script,
)
from alien_ink.colab.config import (
    ColabJobConfig,
    ColabRuntimeSpec,
    build_remote_script,
    default_hardware_profile,
    parse_accelerator,
)
from alien_ink.colab.driver import run_manifest_on_colab
from alien_ink.com.device import lookup_peak_tflops, resolve_precision
from alien_ink.hf.manifest import colab_a100, colab_l4, colab_t4, colab_tpu_v5e


def test_parse_accelerator_cli_flags_and_profiles():
    t4 = parse_accelerator("t4")
    assert t4 == ColabRuntimeSpec("GPU", "T4")
    assert t4.to_cli_flags() == ["--gpu", "T4"]

    l4 = parse_accelerator("l4")
    assert l4 == ColabRuntimeSpec("GPU", "L4")
    assert ColabRuntimeSpec("GPU", "A100", high_ram=True).to_cli_flags() == [
        "--gpu",
        "A100",
        "--high-mem",
    ]

    tpu = parse_accelerator("tpu-v5e")
    assert tpu == ColabRuntimeSpec("TPU", "V5E1")
    assert tpu.to_cli_flags() == ["--tpu", "V5E1"]

    cpu = parse_accelerator("cpu")
    assert cpu == ColabRuntimeSpec("CPU", None)
    assert cpu.to_cli_flags() == []

    assert default_hardware_profile(l4) == "colab_l4"
    assert default_hardware_profile(parse_accelerator("G4")) == "colab_l4"
    assert default_hardware_profile(tpu) == "colab_tpu_v5e"

    with pytest.raises(ValueError, match="Unknown Colab accelerator"):
        parse_accelerator("quantum-9000")


def test_build_remote_script_gpu_and_tpu():
    gpu_job = ColabJobConfig(runtime=parse_accelerator("L4"), git_ref="v0.3.9")
    script = build_remote_script(
        "pre_tinystories_1m_1ep_mist",
        gpu_job,
        no_wandb=True,
    )
    assert "nvidia-smi" in script
    assert "alien-ink.git@v0.3.9" in script
    assert "torch_xla" not in script
    assert "colab_l4" in script
    assert "with_wandb(enabled=False)" in script
    assert "manifest.train()" in script

    tpu_job = ColabJobConfig(runtime=parse_accelerator("TPU_V5E"))
    tpu_script = build_remote_script("pre_tinystories_1m_1ep_mist", tpu_job)
    assert "COLAB_TPU_ADDR" in tpu_script
    assert "torch_xla" in tpu_script
    assert "colab_tpu_v5e" in tpu_script


def test_build_colab_cmd_and_session_lifecycle():
    assert build_colab_cmd(["new", "-s", "s1", "--gpu", "L4"]) == [
        "colab",
        "new",
        "-s",
        "s1",
        "--gpu",
        "L4",
    ]
    assert build_colab_cmd(["new", "-s", "s1"], auth="adc") == [
        "colab",
        "--auth=adc",
        "new",
        "-s",
        "s1",
    ]

    calls: list[list[str]] = []

    def _runner(cmd: list[str]) -> int:
        calls.append(cmd)
        return 0

    with pytest.raises(RuntimeError, match="boom"):
        with colab_session("demo-s", parse_accelerator("L4"), auth="adc", runner=_runner):
            raise RuntimeError("boom")

    assert calls == [
        ["colab", "--auth=adc", "new", "-s", "demo-s", "--gpu", "L4"],
        ["colab", "--auth=adc", "stop", "-s", "demo-s"],
    ]

    with pytest.raises(ColabCliError):
        exec_script("demo-s", Path("train.py"), runner=lambda _cmd: 2)


def test_run_manifest_on_colab_end_to_end_and_download(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_secret_123")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    calls: list[list[str]] = []

    def _fake_runner(cmd: list[str]) -> int:
        calls.append(cmd)
        if "exec" in cmd:
            script = Path(cmd[cmd.index("-f") + 1])
            if script.name == "archive.py":
                expected = "/content/output/train/pre-tinystories-1m-1ep-mist"
                assert f"src = {expected!r}" in script.read_text()
        if "download" in cmd:
            local_archive = Path(cmd[-1])
            src_dir = tmp_path / "_fake_remote_out"
            src_dir.mkdir(parents=True, exist_ok=True)
            (src_dir / "run_config.json").write_text('{"ok": true}', encoding="utf-8")
            (src_dir / ".metadata").write_text("ok")
            with tarfile.open(local_archive, "w:gz") as tf:
                tf.add(src_dir, arcname=".")
        return 0

    job = ColabJobConfig(
        runtime=parse_accelerator("L4"),
        session_name="test-session",
        auth="oauth2",
    )
    res = run_manifest_on_colab(
        "pre_tinystories_1m_1ep_mist",
        job=job,
        no_wandb=True,
        runner=_fake_runner,
    )
    assert res.dry_run is False
    assert res.session_name == "test-session"
    assert {p.name: p.read_text() for p in res.downloaded_files} == {
        ".metadata": "ok",
        "run_config.json": '{"ok": true}',
    }

    subcommands = [c[2] for c in calls]  # ['colab', '--auth=oauth2', <subcmd>, ...]
    assert subcommands == ["new", "exec", "exec", "download", "stop"]
    assert "--env" in calls[1]
    assert "HF_TOKEN=hf_secret_123" in calls[1]


def test_device_tpu_precision_and_colab_hardware_profiles():
    assert resolve_precision("xla", prefer_bf16=True, prefer_fp16=True) == (False, True)
    assert resolve_precision("xla", prefer_bf16=False, prefer_fp16=True) == (False, False)
    assert lookup_peak_tflops("NVIDIA L4", "bf16") == 121.0
    assert lookup_peak_tflops("Tesla T4", "fp16") == 65.0

    for factory in (colab_t4, colab_l4, colab_a100, colab_tpu_v5e):
        hw = factory()
        hw.validate()


def test_zdeck_colab_dry_run(capsys, monkeypatch):
    from alien_ink.launch import launch

    monkeypatch.setenv("HF_TOKEN", "hf_super_secret")
    result = launch(
        "pre_tinystories_1m_1ep_mist",
        colab=True,
        colab_accelerator="L4",
        colab_auth="adc",
        dry_run=True,
        no_wandb=True,
    )
    assert result.dry_run is True
    assert result.session_name is None
    out = capsys.readouterr().out
    assert "dry run  colab (GPU/L4)" in out
    assert "colab --auth=adc new -s" in out
    assert "--env HF_TOKEN=***REDACTED***" in out
    assert "hf_super_secret" not in out
    assert "colab_l4" in out


def test_upload_file_builds_expected_cmd(tmp_path):
    from alien_ink.colab import upload_file

    local = tmp_path / "tok.tar.gz"
    local.write_bytes(b"abc")
    seen: list[list[str]] = []
    upload_file(
        "sess-1",
        local,
        "/tmp/tokenizer.tar.gz",
        auth="oauth2",
        runner=lambda cmd: (seen.append(cmd), 0)[1],
    )
    assert seen == [
        ["colab", "--auth=oauth2", "upload", "-s", "sess-1", str(local), "/tmp/tokenizer.tar.gz"]
    ]


def test_missing_download_fails_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="tar.gz"):
        run_manifest_on_colab(
            "pre_tinystories_1m_1ep_mist",
            job=ColabJobConfig(runtime=parse_accelerator("L4")),
            no_wandb=True,
            runner=lambda cmd: 0,
        )
