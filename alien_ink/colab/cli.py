"""Thin imperative shell around the official Google Colab CLI (`colab`)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from alien_ink.colab.config import AuthStrategy, ColabRuntimeSpec

CommandRunner = Callable[[list[str]], int]


class ColabCliError(RuntimeError):
    """Raised when a ``colab`` CLI invocation exits non-zero."""

    def __init__(self, cmd: Sequence[str], returncode: int) -> None:
        self.cmd = tuple(cmd)
        self.returncode = returncode
        super().__init__(f"colab command failed (exit {returncode}): {' '.join(cmd)}")


def require_colab_cli(binary: str = "colab") -> str:
    """Ensure the ``colab`` CLI binary is available on ``PATH``."""
    resolved = shutil.which(binary)
    if not resolved:
        raise RuntimeError(
            "Google Colab CLI (`colab`) not found on PATH. "
            "Install with: uv tool install google-colab-cli"
        )
    return resolved


def build_colab_cmd(
    args: Sequence[str],
    *,
    auth: AuthStrategy | None = None,
    binary: str = "colab",
) -> list[str]:
    """Build a ``colab`` argv list with global flags placed before the subcommand."""
    cmd = [binary]
    if auth is not None:
        cmd.append(f"--auth={auth}")
    cmd.extend(args)
    return cmd


def _run_cmd(
    cmd: list[str],
    *,
    runner: CommandRunner | None = None,
    log_path: Path | None = None,
) -> None:
    if runner is not None:
        rc = runner(cmd)
        if rc != 0:
            raise ColabCliError(cmd, rc)
        return

    if log_path is None:
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise ColabCliError(cmd, proc.returncode)
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_stream:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_stream.write(line)
            log_stream.flush()
        rc = proc.wait()
    if rc != 0:
        raise ColabCliError(cmd, rc)


def new_session(
    session_name: str,
    spec: ColabRuntimeSpec,
    *,
    auth: AuthStrategy | None = None,
    binary: str = "colab",
    runner: CommandRunner | None = None,
) -> None:
    """Provision a new named Colab session."""
    cmd = build_colab_cmd(
        ["new", "-s", session_name, *spec.to_cli_flags()],
        auth=auth,
        binary=binary,
    )
    _run_cmd(cmd, runner=runner)


def exec_script(
    session_name: str,
    script_path: Path,
    *,
    env: Mapping[str, str] | None = None,
    timeout: float = 0,
    auth: AuthStrategy | None = None,
    log_path: Path | None = None,
    binary: str = "colab",
    runner: CommandRunner | None = None,
) -> None:
    """Execute a local Python script on an active Colab session."""
    args = ["exec", "-s", session_name, "-f", str(script_path), "--timeout", str(timeout)]
    for key, value in (env or {}).items():
        args.extend(["--env", f"{key}={value}"])
    cmd = build_colab_cmd(args, auth=auth, binary=binary)
    _run_cmd(cmd, runner=runner, log_path=log_path)


def upload_file(
    session_name: str,
    local_path: Path,
    remote_path: str,
    *,
    auth: AuthStrategy | None = None,
    binary: str = "colab",
    runner: CommandRunner | None = None,
) -> None:
    """Upload a single local file to a Colab session."""
    if not local_path.is_file():
        raise FileNotFoundError(f"Local file not found for Colab upload: {local_path}")
    cmd = build_colab_cmd(
        ["upload", "-s", session_name, str(local_path), remote_path],
        auth=auth,
        binary=binary,
    )
    _run_cmd(cmd, runner=runner)


def download_file(
    session_name: str,
    remote_path: str,
    local_path: Path,
    *,
    auth: AuthStrategy | None = None,
    binary: str = "colab",
    runner: CommandRunner | None = None,
) -> None:
    """Download a single file from a Colab session."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_colab_cmd(
        ["download", "-s", session_name, remote_path, str(local_path)],
        auth=auth,
        binary=binary,
    )
    _run_cmd(cmd, runner=runner)


def stop_session(
    session_name: str,
    *,
    auth: AuthStrategy | None = None,
    binary: str = "colab",
    runner: CommandRunner | None = None,
) -> None:
    """Stop and release a named Colab session."""
    cmd = build_colab_cmd(["stop", "-s", session_name], auth=auth, binary=binary)
    _run_cmd(cmd, runner=runner)


@contextmanager
def colab_session(
    session_name: str,
    spec: ColabRuntimeSpec,
    *,
    teardown: bool = True,
    auth: AuthStrategy | None = None,
    binary: str = "colab",
    runner: CommandRunner | None = None,
) -> Iterator[str]:
    """Provision a Colab session and guarantee ``colab stop`` on exit when ``teardown=True``."""
    new_session(session_name, spec, auth=auth, binary=binary, runner=runner)
    try:
        yield session_name
    finally:
        if teardown:
            stop_session(session_name, auth=auth, binary=binary, runner=runner)
