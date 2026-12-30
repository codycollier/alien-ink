"""Jupyter Server REST + Channels WebSocket driver for remote Colab kernels."""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlencode

from alien_ink.colab.client import ConnectionInfo


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of executing a single code cell on a remote Jupyter kernel."""

    status: Literal["ok", "error"]
    stdout: str
    stderr: str
    error_name: str | None = None
    error_value: str | None = None
    traceback: tuple[str, ...] = ()


class RemoteExecutionError(RuntimeError):
    """Raised when a remote Colab kernel cell fails with an exception."""

    def __init__(self, result: ExecutionResult) -> None:
        self.result = result
        summary = f"{result.error_name}: {result.error_value}" if result.error_name else "Remote execution failed"
        super().__init__(summary)


def _require_httpx():
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError(
            "Google Colab kernel driver requires `httpx`. Install with: pip install 'alien-ink[colab]'"
        ) from exc
    return httpx


def _require_websockets():
    try:
        import websockets
    except ImportError as exc:
        raise RuntimeError(
            "Google Colab kernel driver requires `websockets`. Install with: pip install 'alien-ink[colab]'"
        ) from exc
    return websockets


def create_kernel(
    conn: ConnectionInfo,
    *,
    kernel_name: str = "python3",
    http_client: Any = None,
) -> str:
    """Start a new Jupyter kernel on the remote runtime and return its ID."""
    httpx = _require_httpx() if http_client is None else None
    client = http_client or httpx.Client(timeout=30.0)
    try:
        resp = client.post(
            f"{conn.base_url}/api/kernels",
            headers=conn.header_dict(),
            json={"name": kernel_name},
        )
        resp.raise_for_status()
        return str(resp.json()["id"])
    finally:
        if http_client is None:
            client.close()


def delete_kernel(
    conn: ConnectionInfo,
    kernel_id: str,
    *,
    http_client: Any = None,
) -> None:
    """Shut down a remote Jupyter kernel."""
    httpx = _require_httpx() if http_client is None else None
    client = http_client or httpx.Client(timeout=30.0)
    try:
        resp = client.delete(
            f"{conn.base_url}/api/kernels/{kernel_id}",
            headers=conn.header_dict(),
        )
        resp.raise_for_status()
    finally:
        if http_client is None:
            client.close()


def _ws_channels_url(conn: ConnectionInfo, kernel_id: str) -> str:
    base = conn.base_url
    if base.startswith("https://"):
        ws_base = "wss://" + base[len("https://") :]
    elif base.startswith("http://"):
        ws_base = "ws://" + base[len("http://") :]
    else:
        ws_base = base
    url = f"{ws_base}/api/kernels/{kernel_id}/channels"
    if conn.token:
        url = f"{url}?{urlencode({'token': conn.token})}"
    return url


def _build_execute_request(code: str, *, msg_id: str, session_id: str) -> dict[str, Any]:
    return {
        "header": {
            "msg_id": msg_id,
            "username": "alien-ink",
            "session": session_id,
            "msg_type": "execute_request",
            "version": "5.3",
        },
        "parent_header": {},
        "metadata": {},
        "content": {
            "code": code,
            "silent": False,
            "store_history": False,
            "user_expressions": {},
            "allow_stdin": False,
            "stop_on_error": True,
        },
        "channel": "shell",
    }


async def _execute_code_async(
    conn: ConnectionInfo,
    kernel_id: str,
    code: str,
    *,
    on_stdout: Callable[[str], None] | None = None,
    on_stderr: Callable[[str], None] | None = None,
    ws_connect: Any = None,
) -> ExecutionResult:
    connect = ws_connect or _require_websockets().connect
    msg_id = uuid.uuid4().hex
    session_id = uuid.uuid4().hex
    url = _ws_channels_url(conn, kernel_id)
    headers = conn.header_dict()

    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    error_name: str | None = None
    error_value: str | None = None
    traceback_lines: list[str] = []

    async with connect(url, additional_headers=headers) as ws:
        await ws.send(json.dumps(_build_execute_request(code, msg_id=msg_id, session_id=session_id)))
        while True:
            raw = await ws.recv()
            msg = json.loads(raw)
            parent_id = (msg.get("parent_header") or {}).get("msg_id")
            if parent_id != msg_id:
                continue

            msg_type = msg.get("msg_type") or (msg.get("header") or {}).get("msg_type")
            content = msg.get("content") or {}

            if msg_type == "stream":
                text = str(content.get("text", ""))
                if content.get("name") == "stderr":
                    stderr_parts.append(text)
                    if on_stderr:
                        on_stderr(text)
                else:
                    stdout_parts.append(text)
                    if on_stdout:
                        on_stdout(text)
            elif msg_type == "error":
                error_name = content.get("ename")
                error_value = content.get("evalue")
                traceback_lines = [str(line) for line in content.get("traceback", [])]
            elif msg_type == "status" and content.get("execution_state") == "idle":
                break

    status: Literal["ok", "error"] = "error" if error_name is not None else "ok"
    return ExecutionResult(
        status=status,
        stdout="".join(stdout_parts),
        stderr="".join(stderr_parts),
        error_name=error_name,
        error_value=error_value,
        traceback=tuple(traceback_lines),
    )


def execute_code(
    conn: ConnectionInfo,
    kernel_id: str,
    code: str,
    *,
    on_stdout: Callable[[str], None] | None = None,
    on_stderr: Callable[[str], None] | None = None,
    ws_connect: Any = None,
) -> ExecutionResult:
    """Execute Python ``code`` on ``kernel_id`` and stream output live."""
    return asyncio.run(
        _execute_code_async(
            conn,
            kernel_id,
            code,
            on_stdout=on_stdout,
            on_stderr=on_stderr,
            ws_connect=ws_connect,
        )
    )


def download_directory(
    conn: ConnectionInfo,
    remote_dir: str,
    local_dir: Path,
    *,
    http_client: Any = None,
) -> list[Path]:
    """Recursively download a remote directory via the Jupyter Contents API."""
    httpx = _require_httpx() if http_client is None else None
    client = http_client or httpx.Client(timeout=60.0)
    downloaded: list[Path] = []
    remote_root = remote_dir.strip("/")

    def _fetch(remote_path: str, dest: Path) -> None:
        encoded = quote(remote_path, safe="/")
        resp = client.get(
            f"{conn.base_url}/api/contents/{encoded}",
            headers=conn.header_dict(),
            params={"content": "1"},
        )
        resp.raise_for_status()
        item = resp.json()
        item_type = item.get("type")
        if item_type == "directory":
            dest.mkdir(parents=True, exist_ok=True)
            for child in item.get("content") or []:
                child_remote = str(child.get("path", "")).strip("/")
                child_name = str(child.get("name", ""))
                if child_remote and child_name:
                    _fetch(child_remote, dest / child_name)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            fmt = item.get("format")
            content = item.get("content")
            if fmt == "base64" and isinstance(content, str):
                dest.write_bytes(base64.b64decode(content))
            elif isinstance(content, str):
                dest.write_text(content, encoding="utf-8")
            else:
                dest.write_text(json.dumps(content), encoding="utf-8")
            downloaded.append(dest)

    try:
        _fetch(remote_root, local_dir)
    finally:
        if http_client is None:
            client.close()
    return downloaded
