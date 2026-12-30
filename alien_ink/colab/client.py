"""REST client for the Google Colab API (colaboratory.googleapis.com/v1beta)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from alien_ink.colab.config import ColabRuntimeSpec

COLAB_API_BASE = "https://colaboratory.googleapis.com/v1beta"


@dataclass(frozen=True)
class RuntimeSpecInfo:
    """Hardware runtime spec returned by ``runtimespecs.list``."""

    name: str
    accelerator_type: str
    accelerator_model: str | None
    eligible: bool = True


@dataclass(frozen=True)
class ConnectionInfo:
    """Jupyter Server connection metadata for a provisioned Colab runtime."""

    base_url: str
    token: str | None = None
    headers: tuple[tuple[str, str], ...] = ()

    def header_dict(self) -> dict[str, str]:
        result = dict(self.headers)
        if self.token and "Authorization" not in result:
            result["Authorization"] = f"token {self.token}"
        return result


@dataclass(frozen=True)
class ColabRuntime:
    """Provisioned Google Colab runtime instance."""

    runtime_id: str
    state: str
    spec: ColabRuntimeSpec
    connection: ConnectionInfo


def _require_httpx():
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError(
            "Google Colab client requires `httpx`. Install with: pip install 'alien-ink[colab]'"
        ) from exc
    return httpx


def _auth_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def _parse_runtime(data: dict[str, Any], fallback_spec: ColabRuntimeSpec) -> ColabRuntime:
    runtime_id = str(data.get("name") or data.get("runtimeId") or data.get("id") or "")
    state = str(data.get("state") or "ACTIVE")
    conn_raw = data.get("connectionInfo") or data.get("connection") or {}
    base_url = str(conn_raw.get("url") or conn_raw.get("baseUrl") or "").rstrip("/")
    conn_token = conn_raw.get("token") or conn_raw.get("proxyToken")
    raw_headers = conn_raw.get("headers") or {}
    headers = tuple((str(k), str(v)) for k, v in raw_headers.items())
    return ColabRuntime(
        runtime_id=runtime_id,
        state=state,
        spec=fallback_spec,
        connection=ConnectionInfo(
            base_url=base_url,
            token=str(conn_token) if conn_token else None,
            headers=headers,
        ),
    )


def list_runtime_specs(
    token: str,
    *,
    api_base: str = COLAB_API_BASE,
    http_client: Any = None,
) -> list[RuntimeSpecInfo]:
    """List eligible GPU/TPU/CPU runtime specs for the authenticated account."""
    httpx = _require_httpx() if http_client is None else None
    client = http_client or httpx.Client(timeout=30.0)
    try:
        resp = client.get(f"{api_base}/runtimespecs", headers=_auth_headers(token))
        resp.raise_for_status()
        body = resp.json()
    finally:
        if http_client is None:
            client.close()

    specs: list[RuntimeSpecInfo] = []
    for item in body.get("runtimeSpecs", body.get("specs", [])):
        specs.append(
            RuntimeSpecInfo(
                name=str(item.get("name", "")),
                accelerator_type=str(item.get("acceleratorType", "CPU")),
                accelerator_model=item.get("acceleratorModel"),
                eligible=bool(item.get("eligible", True)),
            )
        )
    return specs


def create_runtime(
    token: str,
    spec: ColabRuntimeSpec,
    *,
    api_base: str = COLAB_API_BASE,
    http_client: Any = None,
) -> ColabRuntime:
    """Provision a new Colab runtime with the requested accelerator spec."""
    payload = spec.to_api_payload()
    httpx = _require_httpx() if http_client is None else None
    client = http_client or httpx.Client(timeout=60.0)
    try:
        resp = client.post(
            f"{api_base}/runtimes",
            headers=_auth_headers(token),
            json=payload,
        )
        resp.raise_for_status()
        body = resp.json()
    finally:
        if http_client is None:
            client.close()
    return _parse_runtime(body, spec)


def get_runtime(
    token: str,
    runtime_id: str,
    *,
    api_base: str = COLAB_API_BASE,
    http_client: Any = None,
) -> ColabRuntime:
    """Fetch current status and connection info for an existing runtime."""
    httpx = _require_httpx() if http_client is None else None
    client = http_client or httpx.Client(timeout=30.0)
    try:
        url = (
            f"{api_base}/{runtime_id}"
            if runtime_id.startswith("runtimes/")
            else f"{api_base}/runtimes/{runtime_id}"
        )
        resp = client.get(url, headers=_auth_headers(token))
        resp.raise_for_status()
        body = resp.json()
    finally:
        if http_client is None:
            client.close()
    return _parse_runtime(body, ColabRuntimeSpec())


def delete_runtime(
    token: str,
    runtime_id: str,
    *,
    api_base: str = COLAB_API_BASE,
    http_client: Any = None,
) -> None:
    """Deallocate a Colab runtime to stop compute unit consumption."""
    httpx = _require_httpx() if http_client is None else None
    client = http_client or httpx.Client(timeout=30.0)
    try:
        url = (
            f"{api_base}/{runtime_id}"
            if runtime_id.startswith("runtimes/")
            else f"{api_base}/runtimes/{runtime_id}"
        )
        resp = client.delete(url, headers=_auth_headers(token))
        resp.raise_for_status()
    finally:
        if http_client is None:
            client.close()


@contextmanager
def colab_runtime(
    token: str,
    spec: ColabRuntimeSpec,
    *,
    teardown: bool = True,
    api_base: str = COLAB_API_BASE,
    http_client: Any = None,
) -> Iterator[ColabRuntime]:
    """Provision a Colab runtime and guarantee teardown on exit when ``teardown=True``."""
    runtime = create_runtime(token, spec, api_base=api_base, http_client=http_client)
    try:
        yield runtime
    finally:
        if teardown and runtime.runtime_id:
            delete_runtime(
                token,
                runtime.runtime_id,
                api_base=api_base,
                http_client=http_client,
            )
