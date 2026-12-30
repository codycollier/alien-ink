"""OAuth 2.0 credential resolution for the Google Colab API."""

from __future__ import annotations

import os

COLAB_OAUTH_SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/colaboratory",
    "https://www.googleapis.com/auth/cloud-platform",
)


def resolve_oauth_token(*, token: str | None = None) -> str:
    """Resolve a Google OAuth 2.0 bearer token for ``colaboratory.googleapis.com``.

    Resolution order:
    1. Explicit ``token`` argument.
    2. ``COLAB_OAUTH_TOKEN`` environment variable.
    3. Google Application Default Credentials via ``google-auth``.
    """
    if token and token.strip():
        return token.strip()

    env_token = os.getenv("COLAB_OAUTH_TOKEN", "").strip()
    if env_token:
        return env_token

    try:
        import google.auth
        from google.auth.transport.requests import Request
    except ImportError as exc:
        raise RuntimeError(
            "Google Colab support requires optional dependencies. "
            "Install with: pip install 'alien-ink[colab]' "
            "(or set COLAB_OAUTH_TOKEN)."
        ) from exc

    creds, _ = google.auth.default(scopes=list(COLAB_OAUTH_SCOPES))
    if not creds.valid:
        creds.refresh(Request())
    if not creds.token:
        raise RuntimeError(
            "Failed to obtain an OAuth token from Application Default Credentials. "
            "Run `gcloud auth application-default login` or set COLAB_OAUTH_TOKEN."
        )
    return str(creds.token)
