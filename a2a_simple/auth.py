"""Bearer authentication boundary for the A2A service."""

from __future__ import annotations

import hashlib
import hmac
import os
from collections.abc import Mapping, Sequence

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


MIN_API_KEY_CHARS = 32
PUBLIC_PATHS = frozenset({"/.well-known/agent-card.json"})


def load_api_key(environ: Mapping[str, str] = os.environ) -> str:
    """Load a strong service key without silently disabling authentication."""
    api_key = environ.get("A2A_API_KEY", "")
    if len(api_key) < MIN_API_KEY_CHARS or any(char.isspace() for char in api_key):
        raise RuntimeError(
            f"A2A_API_KEY must be at least {MIN_API_KEY_CHARS} non-whitespace characters"
        )
    return api_key


def _valid_bearer_header(header_values: Sequence[bytes], api_key: str) -> bool:
    if len(header_values) != 1:
        return False
    try:
        authorization = header_values[0].decode("ascii")
    except UnicodeDecodeError:
        return False
    scheme, separator, token = authorization.partition(" ")
    if separator != " " or scheme.lower() != "bearer" or not token:
        return False
    expected_digest = hashlib.sha256(api_key.encode("utf-8")).digest()
    supplied_digest = hashlib.sha256(token.encode("utf-8")).digest()
    return hmac.compare_digest(supplied_digest, expected_digest)


class BearerAuthMiddleware:
    """Protect A2A operations and metrics while leaving discovery public."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        api_key: str,
        public_paths: frozenset[str] = PUBLIC_PATHS,
    ) -> None:
        self.app = app
        self.api_key = api_key
        self.public_paths = public_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] == "OPTIONS"
            or scope["path"] in self.public_paths
        ):
            await self.app(scope, receive, send)
            return

        authorization = [
            value for name, value in scope["headers"] if name.lower() == b"authorization"
        ]
        if not _valid_bearer_header(authorization, self.api_key):
            response = JSONResponse(
                {"detail": "Unauthorized"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)
