"""Composable end-to-end driver for running Alien Ink manifests on Google Colab."""

from __future__ import annotations

import os
import tarfile
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from alien_ink.colab.cli import (
    CommandRunner,
    build_colab_cmd,
    colab_session,
    download_file,
    exec_script,
    require_colab_cli,
    upload_file,
)
from alien_ink.colab.config import ColabJobConfig, build_remote_script
from alien_ink.zdeck import load_manifest


@dataclass(frozen=True)
class ColabRunResult:
    """Summary of a remote Colab training run."""

    deck: str
    run_name: str
    session_name: str | None
    dry_run: bool
    downloaded_files: tuple[Path, ...] = ()


def _collect_forwarded_env(keys: tuple[str, ...]) -> dict[str, str]:
    return {k: v for k in keys if (v := os.getenv(k, "").strip())}


def _make_session_name(run_name: str, explicit: str | None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in run_name)[:32].strip("-")
    return f"alien-ink-{slug or 'run'}-{uuid.uuid4().hex[:6]}"


def _build_extract_tokenizer_script(remote_archive: str, remote_dir: str) -> str:
    return (
        "import os, tarfile\n"
        f"os.makedirs({remote_dir!r}, exist_ok=True)\n"
        f"with tarfile.open({remote_archive!r}, 'r:gz') as tf:\n"
        f"    tf.extractall({remote_dir!r}, filter='data')\n"
        f"print('Extracted tokenizer to', {remote_dir!r})\n"
    )


def _local_tokenizer_dir(manifest) -> Path | None:
    tok = getattr(manifest.model, "tokenizer_name", None)
    if not tok:
        return None
    path = Path(tok)
    return path if path.is_dir() else None


def _build_archive_script(remote_dir: str, archive_path: str) -> str:
    return (
        "import os, tarfile\n"
        f"src = {remote_dir!r}\n"
        f"dst = {archive_path!r}\n"
        "if not os.path.isdir(src):\n"
        "    raise FileNotFoundError(f'Remote output directory not found: {src}')\n"
        "with tarfile.open(dst, 'w:gz') as tf:\n"
        "    tf.add(src, arcname='.')\n"
        "print('Archived', src, '->', dst)\n"
    )


def _extract_archive(archive_path: Path, dest_dir: Path) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(archive_path, "r:gz") as tf:
        tf.extractall(dest_dir, filter="data")
        for member in tf.getmembers():
            if member.isfile():
                extracted.append(dest_dir / member.name.lstrip("./"))
    return extracted


def run_manifest_on_colab(
    deck: str,
    *,
    job: ColabJobConfig,
    stage: str | None = None,
    dry_run: bool = False,
    no_wandb: bool = False,
    log_path: Path | None = None,
    runner: CommandRunner | None = None,
) -> ColabRunResult:
    """Validate ``deck`` locally and drive its training via the ``colab`` CLI."""
    manifest, label = load_manifest(deck)
    if stage is not None and manifest.stage != stage:
        raise ValueError(f"{label} requires stage {manifest.stage}")
    if no_wandb:
        manifest = manifest.with_wandb(enabled=False)
    manifest.validate()
    job.validate()

    env_values = _collect_forwarded_env(job.forward_env_keys)
    script = build_remote_script(deck, job, no_wandb=no_wandb)
    session_name = _make_session_name(manifest.run_name, job.session_name)

    if dry_run:
        hw = job.resolved_hardware_profile() or manifest.hardware.label
        accel = job.runtime.accelerator_model or job.runtime.accelerator_type
        new_cmd = build_colab_cmd(
            ["new", "-s", session_name, *job.runtime.to_cli_flags()],
            auth=job.auth,
        )
        env_flags = [f"--env {k}=***REDACTED***" for k in sorted(env_values)]
        print(
            f"dry run  colab ({job.runtime.accelerator_type}/{accel})  "
            f"target {label}  stage {manifest.stage}  hardware {hw}  "
            f"output {manifest.output_dir()}  wandb {manifest.wandb.enabled}"
        )
        print(f"cmd: {' '.join(new_cmd)}")
        if env_flags:
            print(f"env: {' '.join(env_flags)}")
        print("--- remote script ---")
        print(script.rstrip())
        return ColabRunResult(
            deck=deck,
            run_name=manifest.run_name,
            session_name=None,
            dry_run=True,
        )

    binary = "colab" if runner is not None else require_colab_cli()
    downloaded: list[Path] = []

    with tempfile.TemporaryDirectory(prefix="alien-ink-colab-") as tmp:
        tmp_dir = Path(tmp)
        train_script = tmp_dir / "train.py"
        train_script.write_text(script, encoding="utf-8")

        with colab_session(
            session_name,
            job.runtime,
            teardown=job.teardown_on_exit,
            auth=job.auth,
            binary=binary,
            runner=runner,
        ):
            tok_dir = _local_tokenizer_dir(manifest)
            if tok_dir is not None:
                tok_archive = tmp_dir / "tokenizer.tar.gz"
                with tarfile.open(tok_archive, "w:gz") as tf:
                    tf.add(tok_dir, arcname=".")
                remote_tok_archive = "/tmp/tokenizer.tar.gz"
                remote_tok_dir = f"/content/{tok_dir.as_posix().lstrip('/')}"
                upload_file(
                    session_name,
                    tok_archive,
                    remote_tok_archive,
                    auth=job.auth,
                    binary=binary,
                    runner=runner,
                )
                extract_script = tmp_dir / "extract_tokenizer.py"
                extract_script.write_text(
                    _build_extract_tokenizer_script(remote_tok_archive, remote_tok_dir),
                    encoding="utf-8",
                )
                exec_script(
                    session_name,
                    extract_script,
                    timeout=0,
                    auth=job.auth,
                    binary=binary,
                    runner=runner,
                )
            exec_script(
                session_name,
                train_script,
                env=env_values,
                timeout=0,
                auth=job.auth,
                log_path=log_path,
                binary=binary,
                runner=runner,
            )
            if job.download_outputs:
                relative_dir = manifest.output_dir().relative_to(Path.cwd())
                remote_dir = (Path("/content") / relative_dir).as_posix()
                remote_archive = f"/tmp/{manifest.run_name}.tar.gz"
                archive_script = tmp_dir / "archive.py"
                archive_script.write_text(
                    _build_archive_script(remote_dir, remote_archive),
                    encoding="utf-8",
                )
                exec_script(
                    session_name,
                    archive_script,
                    timeout=0,
                    auth=job.auth,
                    binary=binary,
                    runner=runner,
                )
                local_archive = tmp_dir / f"{manifest.run_name}.tar.gz"
                download_file(
                    session_name,
                    remote_archive,
                    local_archive,
                    auth=job.auth,
                    binary=binary,
                    runner=runner,
                )
                if local_archive.exists():
                    downloaded = _extract_archive(local_archive, manifest.output_dir())

    return ColabRunResult(
        deck=deck,
        run_name=manifest.run_name,
        session_name=session_name,
        dry_run=False,
        downloaded_files=tuple(downloaded),
    )
