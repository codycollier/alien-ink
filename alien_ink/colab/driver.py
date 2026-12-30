"""Composable end-to-end driver for running Alien Ink manifests on Google Colab."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alien_ink.colab.auth import resolve_oauth_token
from alien_ink.colab.client import colab_runtime
from alien_ink.colab.config import ColabJobConfig, build_bootstrap_cells, redact_cells
from alien_ink.colab.kernel import (
    ExecutionResult,
    RemoteExecutionError,
    create_kernel,
    delete_kernel,
    download_directory,
    execute_code,
)
from alien_ink.zdeck import load_manifest


@dataclass(frozen=True)
class ColabRunResult:
    """Summary of a remote Colab training run."""

    deck: str
    run_name: str
    runtime_id: str | None
    dry_run: bool
    cell_results: tuple[ExecutionResult, ...] = ()
    downloaded_files: tuple[Path, ...] = ()


def _collect_forwarded_env(keys: tuple[str, ...]) -> dict[str, str]:
    return {k: v for k in keys if (v := os.getenv(k, "").strip())}


def run_manifest_on_colab(
    deck: str,
    *,
    job: ColabJobConfig,
    stage: str | None = None,
    dry_run: bool = False,
    no_wandb: bool = False,
    log_path: Path | None = None,
    token: str | None = None,
    http_client: Any = None,
    ws_connect: Any = None,
) -> ColabRunResult:
    """Validate ``deck`` locally and drive its training on a Google Colab runtime."""
    manifest, label = load_manifest(deck)
    if stage is not None and manifest.stage != stage:
        raise ValueError(f"{label} requires stage {manifest.stage}")
    if no_wandb:
        manifest = manifest.with_wandb(enabled=False)
    manifest.validate()
    job.validate()

    env_values = _collect_forwarded_env(job.forward_env_keys)
    cells = build_bootstrap_cells(
        deck,
        job,
        env_values=env_values,
        no_wandb=no_wandb,
    )

    if dry_run:
        hw = job.resolved_hardware_profile() or manifest.hardware.label
        accel = job.runtime.accelerator_model or job.runtime.accelerator_type
        print(
            f"dry run  colab ({job.runtime.accelerator_type}/{accel})  "
            f"target {label}  stage {manifest.stage}  hardware {hw}  "
            f"output {manifest.output_dir()}  wandb {manifest.wandb.enabled}"
        )
        for idx, cell in enumerate(redact_cells(cells, env_values.values()), start=1):
            print(f"--- cell {idx} ---")
            print(cell.rstrip())
        return ColabRunResult(
            deck=deck,
            run_name=manifest.run_name,
            runtime_id=None,
            dry_run=True,
        )

    oauth_token = resolve_oauth_token(token=token)
    log_stream = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_stream = log_path.open("w", encoding="utf-8")

    def _emit_stdout(chunk: str) -> None:
        sys.stdout.write(chunk)
        sys.stdout.flush()
        if log_stream is not None:
            log_stream.write(chunk)
            log_stream.flush()

    def _emit_stderr(chunk: str) -> None:
        sys.stderr.write(chunk)
        sys.stderr.flush()
        if log_stream is not None:
            log_stream.write(chunk)
            log_stream.flush()

    results: list[ExecutionResult] = []
    downloaded: list[Path] = []
    try:
        with colab_runtime(
            oauth_token,
            job.runtime,
            teardown=job.teardown_on_exit,
            http_client=http_client,
        ) as runtime:
            kernel_id = create_kernel(runtime.connection, http_client=http_client)
            try:
                for cell in cells:
                    res = execute_code(
                        runtime.connection,
                        kernel_id,
                        cell,
                        on_stdout=_emit_stdout,
                        on_stderr=_emit_stderr,
                        ws_connect=ws_connect,
                    )
                    results.append(res)
                    if res.status == "error":
                        raise RemoteExecutionError(res)
                if job.download_outputs:
                    remote_out = str(manifest.output_dir())
                    downloaded = download_directory(
                        runtime.connection,
                        remote_out,
                        manifest.output_dir(),
                        http_client=http_client,
                    )
            finally:
                try:
                    delete_kernel(runtime.connection, kernel_id, http_client=http_client)
                except Exception:
                    pass
            return ColabRunResult(
                deck=deck,
                run_name=manifest.run_name,
                runtime_id=runtime.runtime_id,
                dry_run=False,
                cell_results=tuple(results),
                downloaded_files=tuple(downloaded),
            )
    finally:
        if log_stream is not None:
            log_stream.close()
