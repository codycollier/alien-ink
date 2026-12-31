"""Google Colab CLI integration for driving GPU and TPU training runs."""

from alien_ink.colab.cli import (
    ColabCliError,
    build_colab_cmd,
    colab_session,
    download_file,
    exec_script,
    new_session,
    require_colab_cli,
    stop_session,
    upload_file,
)
from alien_ink.colab.config import (
    ColabJobConfig,
    ColabRuntimeSpec,
    build_remote_script,
    default_hardware_profile,
    parse_accelerator,
)
from alien_ink.colab.driver import ColabRunResult, run_manifest_on_colab

__all__ = [
    "ColabCliError",
    "ColabJobConfig",
    "ColabRunResult",
    "ColabRuntimeSpec",
    "build_colab_cmd",
    "build_remote_script",
    "colab_session",
    "default_hardware_profile",
    "download_file",
    "exec_script",
    "new_session",
    "parse_accelerator",
    "require_colab_cli",
    "run_manifest_on_colab",
    "stop_session",
    "upload_file",
]
