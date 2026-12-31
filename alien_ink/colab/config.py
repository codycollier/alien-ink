"""Functional core for Google Colab runtime specs and remote script generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AcceleratorType = Literal["GPU", "TPU", "CPU"]
AuthStrategy = Literal["oauth2", "adc"]

_VALID_ACCELERATOR_TYPES: frozenset[str] = frozenset({"GPU", "TPU", "CPU"})
_VALID_AUTH_STRATEGIES: frozenset[str] = frozenset({"oauth2", "adc"})
_GPU_MODELS: frozenset[str] = frozenset({"T4", "L4", "G4", "A100", "H100"})
_TPU_ALIASES: dict[str, str] = {
    "TPU": "V5E1",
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
    "G4": "colab_l4",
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

    def to_cli_flags(self) -> list[str]:
        """Serialize to ``colab new`` CLI flags."""
        self.validate()
        flags: list[str] = []
        if self.accelerator_type == "GPU" and self.accelerator_model:
            flags.extend(["--gpu", self.accelerator_model])
        elif self.accelerator_type == "TPU" and self.accelerator_model:
            flags.extend(["--tpu", self.accelerator_model])
        if self.high_ram:
            flags.append("--high-mem")
        return flags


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
    auth: AuthStrategy | None = None
    session_name: str | None = None

    def resolved_hardware_profile(self) -> str | None:
        return self.hardware_profile or default_hardware_profile(self.runtime)

    def validate(self) -> None:
        self.runtime.validate()
        if not self.repo_url.strip():
            raise ValueError("repo_url must be a non-empty string")
        if not self.git_ref.strip():
            raise ValueError("git_ref must be a non-empty string")
        if self.auth is not None and self.auth not in _VALID_AUTH_STRATEGIES:
            raise ValueError(
                f"Invalid auth strategy {self.auth!r}; "
                f"expected one of {sorted(_VALID_AUTH_STRATEGIES)}"
            )


def build_remote_script(
    deck: str,
    job: ColabJobConfig,
    *,
    no_wandb: bool = False,
) -> str:
    """Generate the self-contained Python script executed on the remote Colab VM."""
    job.validate()
    lines: list[str] = [
        "import os",
        "import subprocess",
        "import sys",
        "import torch",
        "",
    ]

    if job.runtime.accelerator_type == "GPU":
        lines.extend(
            [
                "print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())",
                "if torch.cuda.is_available():",
                "    print('gpu:', torch.cuda.get_device_name(0))",
                "subprocess.run(['nvidia-smi', '-L'], check=False)",
            ]
        )
    elif job.runtime.accelerator_type == "TPU":
        lines.extend(
            [
                "print('torch:', torch.__version__, 'COLAB_TPU_ADDR:', os.environ.get('COLAB_TPU_ADDR'))",
                "print('PJRT_DEVICE:', os.environ.get('PJRT_DEVICE'))",
            ]
        )
    else:
        lines.append("print('torch:', torch.__version__, 'device: cpu')")

    install_target = f"git+{job.repo_url}@{job.git_ref}"
    pip_pkgs = [install_target]
    if job.runtime.accelerator_type == "TPU":
        pip_pkgs.append("torch_xla")
    lines.extend(
        [
            "",
            f"subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *{pip_pkgs!r}])",
            "",
            "from alien_ink.zdeck import load_manifest",
            f"manifest, label = load_manifest({deck!r})",
        ]
    )

    hw_profile = job.resolved_hardware_profile()
    if hw_profile:
        lines.extend(
            [
                "from dataclasses import asdict",
                "from alien_ink.hf import manifest as _m",
                f"manifest = manifest.with_hardware(**asdict(getattr(_m, {hw_profile!r})()))",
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
    return "\n".join(lines) + "\n"
