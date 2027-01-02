"""Bearer gate + unauthenticated /healthz (chassis invariant: nothing
unauthenticated reaches the tools). Token from MCP_TRAINER_TOKEN; unset =
refuse-all unless MCP_TRAINER_ALLOW_OPEN=1 (local dev only).

Roles (2027-01-02 hardening):
- static service bearer: full read+write (`write`), principal `static-token`.
- verified IdP JWT with admin/operator/trainer:write role: read+write.
- verified IdP JWT with viewer/trainer:read role: READ tools only (`read`);
  any tools/call for a write tool is refused 403 by the gate itself.
- every other verified JWT stays catalog-only (initialize/lists/ping).

Every tools/call is audited with the authenticated principal, role and
decision on the `qtrain-audit` stdout channel. The per-request caller is
also published through a ContextVar so tool handlers (e.g. the server-side
spend approval gate) know WHO is asking.

Exception: the /pod-stop/ prefix passes the gate and authenticates
PER-RUN inside the route handler (deadman kill capability —
sha256(run_id|MCP_TRAINER_TOKEN) minted by dispatch; the pod must never
hold the global token). The handler is fail-closed: unset
MCP_TRAINER_TOKEN means every pod-stop call 401s, so the pass-through
cannot open a hole."""

from __future__ import annotations

import contextvars
import hmac
import json
import os
import sys
from dataclasses import dataclass

# ── OAuth admission (2026-12-27; role split 2027-01-02) ───────────────────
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
# Tools whose annotations declare readOnlyHint != True. Kept explicit so the
# gate can decide BEFORE forwarding to FastMCP; tests pin parity with the
# server's own tool annotations.
WRITE_TOOLS = {
    "knob_set", "submit_training", "submit_stage", "convert_model",
    "terminate_pod", "refresh_corpora", "reconcile", "reap_pods",
    "janitor_pass", "lane_hygiene", "bench_models", "rebuild_run_index",
    "synth_derive", "synth_abstain", "synth_graph", "synth_bench",
    "synth_fuse", "synth_manifest", "synth_bundle", "synth_augment",
    "synth_sample", "synth_replay", "synth_mix", "synth_grade",
    "synth_distill", "synth_gbnf", "synth_merge", "synth_contrasts",
    "ingest_put", "ingest_pull",
}
_WRITE_ROLES = {
    "admin", "operator", "trainer:write", "trainer:admin", "trainer-admin",
}
_READ_ROLES = {
    "viewer", "reader", "trainer:read", "trainer-read", "read-only",
}
_JWK_CLIENT = None
_JWK_LOCK = __import__("threading").Lock()


@dataclass(frozen=True)
class Caller:
    """Authenticated principal for one HTTP request."""
    id: str
    role: str          # "write" | "read" | "catalog" | "open"
    via: str           # "static" | "oauth" | "open"
    roles: tuple[str, ...] = ()


CURRENT_CALLER: contextvars.ContextVar[Caller | None] = contextvars.ContextVar(
    "mcp_trainer_caller", default=None)


def current_caller() -> Caller | None:
    """The authenticated caller for the in-flight request (None off-request)."""
    return CURRENT_CALLER.get()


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


def _claim_roles(claims) -> list[str]:
    roles = (claims or {}).get("roles", [])
    if isinstance(roles, str):
        roles = [roles]
    out: list[str] = []
    if isinstance(roles, list):
        out.extend(str(r) for r in roles if r is not None)
    groups = (claims or {}).get("groups", [])
    if isinstance(groups, str):
        groups = [groups]
    if isinstance(groups, list):
        out.extend(str(g) for g in groups if g is not None)
    return out


def _role_for_claims(claims) -> str:
    roles = _claim_roles(claims)
    if any(r in _WRITE_ROLES for r in roles):
        return "write"
    if any(r in _READ_ROLES for r in roles):
        return "read"
    return "catalog"


def _operator_claims(claims) -> bool:
    """Backward-compatible helper: True when the JWT carries a write role."""
    return _role_for_claims(claims) == "write"


def _principal_id(claims) -> str:
    for key in ("sub", "preferred_username", "email", "client_id"):
        val = (claims or {}).get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "oidc-unknown"


def _body_has_method(body, allowed):
    items = _body_items(body)
    if items is None:
        return False
    for item in items:
        method = item.get("method")
        if method is not None and method not in allowed:
            return False
    return True


def _body_items(body):
    try:
        doc = json.loads(body or b"{}")
    except Exception:
        return None
    items = doc if isinstance(doc, list) else [doc]
    if not all(isinstance(item, dict) for item in items):
        return None
    return items


def _tool_calls(items):
    """Yield (tool_name, request_id) for every tools/call in the body."""
    for item in items or ():
        if item.get("method") != "tools/call":
            continue
        params = item.get("params") or {}
        name = params.get("name") if isinstance(params, dict) else None
        yield (str(name) if name is not None else "?"), item.get("id")


def audit_tool_call(caller: Caller, tool: str, decision: str,
                    request_id=None) -> None:
    """One machine-parseable audit line per tools/call (never logs args)."""
    row = {
        "ts": __import__("time").time(),
        "event": "trainer.tool_call",
        "principal": caller.id,
        "role": caller.role,
        "via": caller.via,
        "roles": list(caller.roles),
        "tool": tool,
        "decision": decision,
    }
    if request_id is not None:
        row["request_id"] = request_id
    print("qtrain-audit " + json.dumps(row, separators=(",", ":")),
          file=sys.stdout, flush=True)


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
        static_ok = bool(self.token) and hmac.compare_digest(
            got, f"Bearer {self.token}")
        caller: Caller | None = None
        if static_ok:
            caller = Caller(id="static-token", role="write", via="static")
        elif got.startswith("Bearer "):
            supplied = got[len("Bearer "):].strip()
            claims = _verify_oauth(supplied) if supplied.count(".") == 2 else None
            if claims is not None:
                roles = tuple(_claim_roles(claims))
                caller = Caller(
                    id=_principal_id(claims),
                    role=_role_for_claims(claims),
                    via="oauth",
                    roles=roles,
                )
        if caller is None:
            if self.token:
                return await self._reply(send, 401, b'{"error":"unauthorized"}')
            if not self.open:
                return await self._reply(
                    send, 503, b'{"error":"auth not configured '
                               b'(MCP_TRAINER_TOKEN missing; refuse-all mode)"}')
            caller = Caller(id="open-anon", role="open", via="open")

        if caller.role == "catalog" and path != "/mcp" and not path.startswith("/mcp/"):
            return await self._reply(
                send, 403, b'{"error":"catalog-only token"}')

        token = CURRENT_CALLER.set(caller)
        try:
            if scope.get("method", "GET").upper() == "POST" and (
                    path == "/mcp" or path.startswith("/mcp/")):
                body, replay = await self._buffer_body(receive)
                items = _body_items(body)
                if caller.role == "catalog":
                    if not _body_has_method(body, _CATALOG_METHODS):
                        for tool, req_id in _tool_calls(items):
                            audit_tool_call(caller, tool, "deny-catalog", req_id)
                        return await self._reply(
                            send, 403,
                            b'{"error":"catalog-only token: discovery methods only"}')
                elif caller.role == "read":
                    for tool, req_id in _tool_calls(items):
                        if tool in WRITE_TOOLS:
                            audit_tool_call(caller, tool, "deny-read-only", req_id)
                            return await self._reply(
                                send, 403,
                                json.dumps({
                                    "error": f"read-only role: write tool "
                                             f"'{tool}' is not permitted",
                                }).encode())
                if caller.role != "catalog" or items is not None:
                    for tool, req_id in _tool_calls(items):
                        audit_tool_call(caller, tool, "allow", req_id)
                return await self.app(scope, replay, send)
            return await self.app(scope, receive, send)
        finally:
            CURRENT_CALLER.reset(token)

    @staticmethod
    async def _buffer_body(receive):
        chunks: list[bytes] = []
        more = True
        while more:
            msg = await receive()
            if msg.get("type") != "http.request":
                break
            chunks.append(msg.get("body", b"") or b"")
            more = bool(msg.get("more_body", False))
        body = b"".join(chunks)
        replayed = False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body,
                        "more_body": False}
            return await receive()
        return body, replay

    async def _reply(self, send, code: int, body: bytes) -> None:
        await send({"type": "http.response.start", "status": code,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})
