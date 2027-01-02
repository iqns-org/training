"""Bearer gate + unauthenticated /healthz (chassis invariant: nothing
unauthenticated reaches the tools). Token from MCP_TRAINER_TOKEN; unset =
open mode (local dev only) with a loud startup warning.

Exception: the /pod-stop/ prefix passes the gate and authenticates
PER-RUN inside the route handler (deadman kill capability —
sha256(run_id|MCP_TRAINER_TOKEN) minted by dispatch; the pod must never
hold the global token). The handler is fail-closed: unset
MCP_TRAINER_TOKEN means every pod-stop call 401s, so the pass-through
cannot open a hole."""

from __future__ import annotations

import hmac
import os

# ── OAuth admission (2026-12-27; role-aware 2027-01-02) ───────────────────
# The fleet doorway presents its mcp-auth client_credentials JWT to list
# MCP capabilities for /v1/mcps. Static service bearers keep full access.
# A valid IdP JWT whose roles include `admin` or `operator` is the signed-in
# operator driving the Train screens: it may call tools (trainer is an
# operator tool). Every other valid JWT stays CATALOG-ONLY: discovery
# methods (initialize / */list / ping / notifications) only, never
# tools/call or resource/prompt reads — least privilege for probes and
# ordinary users.
_OAUTH_ISSUER = os.environ.get("MCP_OAUTH_ISSUER", "https://idp.quadra.lan")
_OAUTH_AUDIENCE = os.environ.get("MCP_OAUTH_AUDIENCE", "https://quadra.lan")
_OAUTH_JWKS_URL = os.environ.get(
    "MCP_OAUTH_JWKS_URL",
    "http://mcp-auth.quadra.svc.cluster.local:3005/jwks")
_CATALOG_METHODS = {
    "initialize", "ping", "tools/list", "prompts/list", "resources/list",
    "resources/templates/list", "notifications/initialized",
    "notifications/cancelled",
}
_JWK_CLIENT = None
_JWK_LOCK = __import__("threading").Lock()


def _verify_oauth(token):
    """Return decoded claims iff `token` is a valid mcp-auth JWT for this audience."""
    global _JWK_CLIENT
    import jwt as _jwt
    with _JWK_LOCK:
        if _JWK_CLIENT is None:
            _JWK_CLIENT = _jwt.PyJWKClient(_OAUTH_JWKS_URL, cache_keys=True,
                                           lifespan=300, timeout=5)
        client = _JWK_CLIENT
    try:
        key = client.get_signing_key_from_jwt(token)
        return _jwt.decode(
            token, key.key, algorithms=["RS256"], issuer=_OAUTH_ISSUER,
            audience=_OAUTH_AUDIENCE, options={"require": ["exp"]})
    except Exception:
        return None


def _operator_claims(claims) -> bool:
    """True when a verified JWT carries an operator/admin role claim."""
    roles = (claims or {}).get("roles", [])
    if isinstance(roles, str):
        roles = [roles]
    if not isinstance(roles, list):
        return False
    return any(r in ("admin", "operator") for r in roles)


def _body_has_method(body, allowed):
    import json as _json
    try:
        doc = _json.loads(body or b"{}")
    except Exception:
        return False
    items = doc if isinstance(doc, list) else [doc]
    for item in items:
        if not isinstance(item, dict):
            return False
        method = item.get("method")
        if method is not None and method not in allowed:
            return False
    return True


class BearerGate:
    """Secure default: no token configured = deny everything (except
    /healthz). Open mode ONLY with MCP_TRAINER_ALLOW_OPEN=1 (local dev)."""

    def __init__(self, app, token: str | None = None):
        self.app = app
        self.token = token if token is not None else os.environ.get(
            "MCP_TRAINER_TOKEN", "")
        self.open = not self.token and os.environ.get(
            "MCP_TRAINER_ALLOW_OPEN") == "1"

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if path == "/healthz":
            return await self._reply(send, 200, b'{"ok":true}')
        if path.startswith("/pod-stop/"):
            # Per-run auth lives in the route handler (fail-closed): the
            # pod carries sha256(run_id|secret)[:32], never the global.
            return await self.app(scope, receive, send)
        hdrs = dict(scope.get("headers") or [])
        got = hdrs.get(b"authorization", b"").decode()
        static_ok = bool(self.token) and got == f"Bearer {self.token}"
        if not static_ok and got.startswith("Bearer "):
            supplied = got[len("Bearer "):].strip()
            claims = _verify_oauth(supplied) if supplied.count(".") == 2 else None
            if claims is not None:
                # Signed-in operators drive the full trainer surface under
                # their own IdP identity; every other verified JWT keeps the
                # catalog-only posture (discovery methods only).
                if _operator_claims(claims):
                    return await self.app(scope, receive, send)
                if path != "/mcp" and not path.startswith("/mcp/"):
                    return await self._reply(
                        send, 403, b'{"error":"catalog-only token"}')
                body = b""
                more = True
                while more:
                    msg = await receive()
                    if msg.get("type") != "http.request":
                        break
                    body += msg.get("body", b"")
                    more = msg.get("more_body", False)
                if not _body_has_method(body, _CATALOG_METHODS):
                    return await self._reply(
                        send, 403,
                        b'{"error":"catalog-only token: discovery methods only"}')

                replayed = False

                async def replay():
                    nonlocal replayed
                    if not replayed:
                        replayed = True
                        return {"type": "http.request", "body": body,
                                "more_body": False}
                    return await receive()
                return await self.app(scope, replay, send)
        if not static_ok:
            if self.token:
                return await self._reply(send, 401, b'{"error":"unauthorized"}')
            elif not self.open:
                return await self._reply(
                    send, 503, b'{"error":"auth not configured '
                               b'(MCP_TRAINER_TOKEN missing; refuse-all mode)"}')
        return await self.app(scope, receive, send)

    async def _reply(self, send, code: int, body: bytes) -> None:
        await send({"type": "http.response.start", "status": code,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})
