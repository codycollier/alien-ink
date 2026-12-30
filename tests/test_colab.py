"""Unit tests for Google Colab API driver, TPU/GPU profiles, and zdeck --colab."""

from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from alien_ink.colab.client import (
    ColabRuntime,
    ConnectionInfo,
    colab_runtime,
    create_runtime,
    delete_runtime,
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
from alien_ink.colab.driver import run_manifest_on_colab
from alien_ink.colab.kernel import (
    RemoteExecutionError,
    create_kernel,
    download_directory,
    execute_code,
)
from alien_ink.com.device import lookup_peak_tflops, resolve_precision
from alien_ink.hf.manifest import colab_a100, colab_l4, colab_t4, colab_tpu_v5e


class _FakeResponse:
    def __init__(self, payload: dict | None = None, status_code: int = 200) -> None:
        self._payload = payload or {}
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


class _FakeHttpClient:
    def __init__(self, routes: dict[tuple[str, str], _FakeResponse]) -> None:
        self.routes = routes
        self.calls: list[tuple[str, str]] = []

    def get(self, url: str, **kwargs) -> _FakeResponse:
        self.calls.append(("GET", url))
        return self.routes[("GET", url)]

    def post(self, url: str, **kwargs) -> _FakeResponse:
        self.calls.append(("POST", url))
        return self.routes[("POST", url)]

    def delete(self, url: str, **kwargs) -> _FakeResponse:
        self.calls.append(("DELETE", url))
        return self.routes[("DELETE", url)]


def test_parse_accelerator_and_profiles():
    assert parse_accelerator("t4") == ColabRuntimeSpec("GPU", "T4")
    assert parse_accelerator("l4") == ColabRuntimeSpec("GPU", "L4")
    assert parse_accelerator("tpu-v5e") == ColabRuntimeSpec("TPU", "V5E1")
    assert parse_accelerator("cpu") == ColabRuntimeSpec("CPU", None)
    assert default_hardware_profile(parse_accelerator("L4")) == "colab_l4"
    assert default_hardware_profile(parse_accelerator("TPU_V5E")) == "colab_tpu_v5e"

    with pytest.raises(ValueError, match="Unknown Colab accelerator"):
        parse_accelerator("quantum-9000")


def test_build_bootstrap_cells_gpu_and_tpu_and_redaction():
    gpu_job = ColabJobConfig(runtime=parse_accelerator("L4"), git_ref="v0.3.8")
    cells = build_bootstrap_cells(
        "pre_tinystories_1m_1ep_mist",
        gpu_job,
        env_values={"HF_TOKEN": "hf_secret_123", "UNRELATED": "ignored"},
        no_wandb=True,
    )
    assert len(cells) == 4
    assert "nvidia-smi" in cells[0]
    assert "alien-ink.git@v0.3.8" in cells[1]
    assert "torch_xla" not in cells[1]
    assert "hf_secret_123" in cells[2]
    assert "UNRELATED" not in cells[2]
    assert "colab_l4" in cells[3]
    assert "with_wandb(enabled=False)" in cells[3]

    redacted = redact_cells(cells, ["hf_secret_123"])
    assert all("hf_secret_123" not in c for c in redacted)
    assert "***REDACTED***" in redacted[2]

    tpu_job = ColabJobConfig(runtime=parse_accelerator("TPU_V5E"))
    tpu_cells = build_bootstrap_cells("pre_tinystories_1m_1ep_mist", tpu_job)
    assert "COLAB_TPU_ADDR" in tpu_cells[0]
    assert "torch_xla" in tpu_cells[1]
    assert "colab_tpu_v5e" in tpu_cells[2]


def test_client_lifecycle_and_guaranteed_teardown():
    base = "https://colab.test/v1beta"
    http = _FakeHttpClient(
        {
            ("GET", f"{base}/runtimespecs"): _FakeResponse(
                {"runtimeSpecs": [{"name": "specs/l4", "acceleratorType": "GPU", "acceleratorModel": "L4"}]}
            ),
            ("POST", f"{base}/runtimes"): _FakeResponse(
                {
                    "name": "runtimes/rt-42",
                    "state": "ACTIVE",
                    "connectionInfo": {"url": "https://rt-42.colab.test", "token": "tok-1"},
                }
            ),
            ("DELETE", f"{base}/runtimes/rt-42"): _FakeResponse({}),
        }
    )

    specs = list_runtime_specs("oauth-tok", api_base=base, http_client=http)
    assert len(specs) == 1 and specs[0].accelerator_model == "L4"

    rt = create_runtime("oauth-tok", parse_accelerator("L4"), api_base=base, http_client=http)
    assert rt.runtime_id == "runtimes/rt-42"
    assert rt.connection.base_url == "https://rt-42.colab.test"
    delete_runtime("oauth-tok", rt.runtime_id, api_base=base, http_client=http)

    with pytest.raises(RuntimeError, match="boom"):
        with colab_runtime("oauth-tok", parse_accelerator("L4"), api_base=base, http_client=http):
            raise RuntimeError("boom")

    assert http.calls.count(("DELETE", f"{base}/runtimes/rt-42")) == 2


def test_kernel_execute_and_download_directory(tmp_path: Path):
    conn = ConnectionInfo(base_url="https://rt.colab.test", token="tok")
    http = _FakeHttpClient(
        {
            ("POST", "https://rt.colab.test/api/kernels"): _FakeResponse({"id": "k-1"}),
            ("GET", "https://rt.colab.test/api/contents/output/train/demo"): _FakeResponse(
                {
                    "type": "directory",
                    "content": [
                        {"name": "run_config.json", "path": "output/train/demo/run_config.json"},
                        {"name": "weights.bin", "path": "output/train/demo/weights.bin"},
                    ],
                }
            ),
            ("GET", "https://rt.colab.test/api/contents/output/train/demo/run_config.json"): _FakeResponse(
                {"type": "file", "format": "text", "content": '{"ok": true}'}
            ),
            ("GET", "https://rt.colab.test/api/contents/output/train/demo/weights.bin"): _FakeResponse(
                {
                    "type": "file",
                    "format": "base64",
                    "content": base64.b64encode(b"\x00\x01\x02").decode("ascii"),
                }
            ),
        }
    )

    assert create_kernel(conn, http_client=http) == "k-1"

    class _FakeWS:
        def __init__(self, messages: list[dict]) -> None:
            self._messages = list(messages)
            self.msg_id: str | None = None

        async def send(self, raw: str) -> None:
            self.msg_id = json.loads(raw)["header"]["msg_id"]

        async def recv(self) -> str:
            msg = dict(self._messages.pop(0))
            msg["parent_header"] = {"msg_id": self.msg_id}
            return json.dumps(msg)

    @asynccontextmanager
    async def _fake_connect(url: str, **kwargs):
        yield _FakeWS(
            [
                {"msg_type": "stream", "content": {"name": "stdout", "text": "hello\n"}},
                {"msg_type": "status", "content": {"execution_state": "idle"}},
            ]
        )

    chunks: list[str] = []
    res = execute_code(conn, "k-1", "print('hello')", on_stdout=chunks.append, ws_connect=_fake_connect)
    assert res.status == "ok"
    assert res.stdout == "hello\n"
    assert chunks == ["hello\n"]

    downloaded = download_directory(conn, "output/train/demo", tmp_path / "demo", http_client=http)
    assert len(downloaded) == 2
    assert (tmp_path / "demo" / "run_config.json").read_text() == '{"ok": true}'
    assert (tmp_path / "demo" / "weights.bin").read_bytes() == b"\x00\x01\x02"


def test_device_tpu_precision_and_colab_hardware_profiles():
    assert resolve_precision("xla", prefer_bf16=True, prefer_fp16=True) == (False, True)
    assert resolve_precision("xla", prefer_bf16=False, prefer_fp16=True) == (False, False)
    assert lookup_peak_tflops("NVIDIA L4", "bf16") == 121.0
    assert lookup_peak_tflops("Tesla T4", "fp16") == 65.0

    for factory in (colab_t4, colab_l4, colab_a100, colab_tpu_v5e):
        hw = factory()
        hw.validate()


def test_zdeck_colab_dry_run(capsys):
    from alien_ink.launch import launch

    result = launch(
        "pre_tinystories_1m_1ep_mist",
        colab=True,
        colab_accelerator="L4",
        dry_run=True,
        no_wandb=True,
    )
    assert result.dry_run is True
    assert result.runtime_id is None
    out = capsys.readouterr().out
    assert "dry run  colab (GPU/L4)" in out
    assert "colab_l4" in out
