"""Functional core for Google Colab runtime specs and remote cell generation."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

AcceleratorType = Literal["GPU", "TPU", "CPU"]

_VALID_ACCELERATOR_TYPES: frozenset[str] = frozenset({"GPU", "TPU", "CPU"})
_GPU_MODELS: frozenset[str] = frozenset({"T4", "L4", "A100", "H100", "V100"})
_TPU_ALIASES: dict[str, str] = {
    "TPU": "V5E1",
    "TPU_V2": "V2_8",
    "TPU_V5E": "V5E1",
    "V5E": "V5E1",
    "V5E1": "V5E1",
    "TPU_V6E": "V6E1",
    "V6E": "V6E1",
    "V6E1": "V6E1",
}
_DEFAULT_HARDWARE_PROFILES: dict[str, str] = {
    "T4": "colab_t4",
    "L4": "colab_l4",
    "A100": "colab_a100",
    "H100": "colab_a100",
    "V5E1": "colab_tpu_v5e",
    "V6E1": "colab_tpu_v5e",
}


@dataclass(frozen=True)
class ColabRuntimeSpec:
    """Desired Google Colab runtime hardware specification."""

    accelerator_type: AcceleratorType = "GPU"
    accelerator_model: str | None = "T4"
    high_ram: bool = False
    runtime_version: str | None = None

    def validate(self) -> None:
        if self.accelerator_type not in _VALID_ACCELERATOR_TYPES:
            raise ValueError(
                f"Invalid accelerator_type {self.accelerator_type!r}; "
                f"expected one of {sorted(_VALID_ACCELERATOR_TYPES)}"
            )
        if self.accelerator_type == "CPU" and self.accelerator_model:
            raise ValueError("CPU runtime cannot specify an accelerator_model")
        if self.accelerator_type in {"GPU", "TPU"} and not self.accelerator_model:
            raise ValueError(
                f"{self.accelerator_type} runtime requires an accelerator_model"
            )

    def to_api_payload(self) -> dict[str, object]:
        """Serialize to the ``colaboratory.googleapis.com/v1beta`` create payload."""
        self.validate()
        payload: dict[str, object] = {
            "acceleratorType": self.accelerator_type,
        }
        if self.accelerator_model:
            payload["acceleratorModel"] = self.accelerator_model
        if self.high_ram:
            payload["runtimeShape"] = "HIGH_MEMORY"
        if self.runtime_version:
            payload["runtimeVersion"] = self.runtime_version
        return payload


def parse_accelerator(spec: str) -> ColabRuntimeSpec:
    """Parse a shorthand accelerator string like ``T4``, ``L4``, ``A100``, ``TPU_V5E``, ``CPU``."""
    token = spec.strip().upper().replace("-", "_")
    if not token or token == "CPU":
        return ColabRuntimeSpec(accelerator_type="CPU", accelerator_model=None)
    if token in _GPU_MODELS:
        return ColabRuntimeSpec(accelerator_type="GPU", accelerator_model=token)
    if token in _TPU_ALIASES:
        return ColabRuntimeSpec(
            accelerator_type="TPU", accelerator_model=_TPU_ALIASES[token]
        )
    raise ValueError(
        f"Unknown Colab accelerator {spec!r}. "
        f"Expected one of: CPU, {', '.join(sorted(_GPU_MODELS))}, TPU_V5E, TPU_V6E"
    )


def default_hardware_profile(spec: ColabRuntimeSpec) -> str | None:
    """Return the recommended ``alien_ink.hf.manifest`` hardware preset name."""
    if spec.accelerator_model:
        return _DEFAULT_HARDWARE_PROFILES.get(spec.accelerator_model.upper())
    return None


@dataclass(frozen=True)
class ColabJobConfig:
    """Configuration for driving a single manifest training run on Google Colab."""

    runtime: ColabRuntimeSpec = ColabRuntimeSpec()
    repo_url: str = "https://github.com/codycollier/alien-ink.git"
    git_ref: str = "main"
    hardware_profile: str | None = None
    teardown_on_exit: bool = True
    download_outputs: bool = True
    forward_env_keys: tuple[str, ...] = ("HF_TOKEN", "WANDB_API_KEY")

    def resolved_hardware_profile(self) -> str | None:
        return self.hardware_profile or default_hardware_profile(self.runtime)

    def validate(self) -> None:
        self.runtime.validate()
        if not self.repo_url.strip():
            raise ValueError("repo_url must be a non-empty string")
        if not self.git_ref.strip():
            raise ValueError("git_ref must be a non-empty string")


def build_bootstrap_cells(
    deck: str,
    job: ColabJobConfig,
    *,
    env_values: Mapping[str, str] | None = None,
    no_wandb: bool = False,
) -> list[str]:
    """Generate the ordered Python cells executed on the remote Colab kernel."""
    job.validate()
    cells: list[str] = []

    # 1. Verify remote accelerator environment.
    if job.runtime.accelerator_type == "GPU":
        cells.append(
            "import subprocess, torch\n"
            "print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())\n"
            "if torch.cuda.is_available():\n"
            "    print('gpu:', torch.cuda.get_device_name(0))\n"
            "subprocess.run(['nvidia-smi', '-L'], check=False)\n"
        )
    elif job.runtime.accelerator_type == "TPU":
        cells.append(
            "import os, torch\n"
            "print('torch:', torch.__version__, 'COLAB_TPU_ADDR:', os.environ.get('COLAB_TPU_ADDR'))\n"
            "print('PJRT_DEVICE:', os.environ.get('PJRT_DEVICE'))\n"
        )
    else:
        cells.append("import torch\nprint('torch:', torch.__version__, 'device: cpu')\n")

    # 2. Install alien-ink from git (and torch_xla for TPU runtimes).
    install_target = f"git+{job.repo_url}@{job.git_ref}"
    pip_pkgs = [install_target]
    if job.runtime.accelerator_type == "TPU":
        pip_pkgs.append("torch_xla")
    cells.append(
        "import subprocess, sys\n"
        f"subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *{pip_pkgs!r}])\n"
    )

    # 3. Inject forwarded environment credentials without echoing values.
    filtered_env = {
        k: v
        for k, v in (env_values or {}).items()
        if k in job.forward_env_keys and v
    }
    if filtered_env:
        payload = json.dumps(filtered_env)
        cells.append(
            "import json, os\n"
            f"_env = json.loads({payload!r})\n"
            "os.environ.update(_env)\n"
            "print('Configured env keys:', sorted(_env))\n"
            "del _env\n"
        )

    # 4. Load manifest, apply hardware profile & flags, and train.
    hw_profile = job.resolved_hardware_profile()
    lines = [
        "from alien_ink.zdeck import load_manifest",
        f"manifest, label = load_manifest({deck!r})",
    ]
    if hw_profile:
        lines.extend(
            [
                f"from alien_ink.hf import manifest as _m",
                f"manifest = manifest.with_hardware(getattr(_m, {hw_profile!r})())",
            ]
        )
    if no_wandb:
        lines.append("manifest = manifest.with_wandb(enabled=False)")
    lines.extend(
        [
            "manifest.validate()",
            "print('Training:', label, 'hardware:', manifest.hardware.label, 'output:', manifest.output_dir())",
            "manifest.train()",
        ]
    )
    cells.append("\n".join(lines) + "\n")
    return cells


def redact_cells(cells: list[str], secret_values: Iterable[str]) -> list[str]:
    """Return a copy of ``cells`` with any non-empty secret values replaced."""
    secrets = [s for s in secret_values if s]
    if not secrets:
        return list(cells)
    redacted: list[str] = []
    for cell in cells:
        out = cell
        for secret in secrets:
            out = out.replace(secret, "***REDACTED***")
        redacted.append(out)
    return redacted
