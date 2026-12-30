"""Google Colab API integration for driving GPU and TPU training runs."""

from alien_ink.colab.auth import resolve_oauth_token
from alien_ink.colab.client import (
    COLAB_API_BASE,
    ColabRuntime,
    ConnectionInfo,
    RuntimeSpecInfo,
    colab_runtime,
    create_runtime,
    delete_runtime,
    get_runtime,
    list_runtime_specs,
)
from alien_ink.colab.config import (
    ColabJobConfig,
    ColabRuntimeSpec,
    build_bootstrap_cells,
    default_hardware_profile,
    parse_accelerator,
    redact_cells,
)
from alien_ink.colab.driver import ColabRunResult, run_manifest_on_colab
from alien_ink.colab.kernel import (
    ExecutionResult,
    RemoteExecutionError,
    create_kernel,
    delete_kernel,
    download_directory,
    execute_code,
)

__all__ = [
    "COLAB_API_BASE",
    "ColabJobConfig",
    "ColabRunResult",
    "ColabRuntime",
    "ColabRuntimeSpec",
    "ConnectionInfo",
    "ExecutionResult",
    "RemoteExecutionError",
    "RuntimeSpecInfo",
    "build_bootstrap_cells",
    "colab_runtime",
    "create_kernel",
    "create_runtime",
    "default_hardware_profile",
    "delete_kernel",
    "delete_runtime",
    "download_directory",
    "execute_code",
    "get_runtime",
    "list_runtime_specs",
    "parse_accelerator",
    "redact_cells",
    "resolve_oauth_token",
    "run_manifest_on_colab",
]
