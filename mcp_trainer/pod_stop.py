"""Per-run pod-stop kill route (deadman cost guard, SPEC 13an).

Extracted from server.py; the server injects its ledger reader so this
module has no circular import back into the server.
"""
from __future__ import annotations

import hmac
import json as _json

from starlette.responses import JSONResponse as _JSONResponse

from orchestrator import dispatch, notify

# SINGLE SOURCE: dispatch owns the per-run kill-token derivation.
pod_stop_token = dispatch.pod_stop_token


def make_pod_stop(led_fn, get_provider):
    async def _pod_stop(request):
        run_id = (request.path_params.get("run_id") or "").strip()
        if len(run_id) < 15:                     # 20261127-150613-d2886a shape
            return _JSONResponse({"error": "bad run id"}, status_code=400)
        got = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        want = pod_stop_token(run_id)
        if not want or not hmac.compare_digest(got or "", want):
            return _JSONResponse({"error": "unauthorized"}, status_code=401)
        # ledger is corroboration only (pod-local DB — a workstation-
        # launched row may not exist here at all; the TOKEN is the claim)
        row = next((r for r in led_fn().list() if r["run_id"] == run_id), None)
        if row is not None and row["state"] not in dispatch.OPEN_STATES \
                and not row.get("instance_id"):
            return _JSONResponse({"stopped": None,
                                  "note": f"already terminal ({row['state']})"})
        provider = (row or {}).get("provider") or "local"
        # _pod_name contract (SPEC 14b): names END with run_id[-8:].
        tail = run_id[-8:]
        killed = []
        try:
            insts = get_provider(provider).list_instances()
        except Exception as e:                   # noqa: BLE001
            return _JSONResponse({"error": f"list failed: {str(e)[:120]}"},
                                 status_code=502)
        for i in insts:
            if (i.name or "").endswith(tail):
                try:
                    if get_provider(provider).terminate(i.id):
                        killed.append(i.id)
                except Exception as e:           # noqa: BLE001
                    return _JSONResponse(
                        {"error": f"terminate {i.id}: {str(e)[:120]}"},
                        status_code=502)
        print(f"pod-stop: run {run_id} -> killed {killed or 'nothing live'}",
              flush=True)
        notify.emit("pod_stopped", run_id, killed=killed, source="pod-stop-route")
        # idempotent: no live pod is a SUCCESS for a pod that wants to die now
        return _JSONResponse({"stopped": bool(killed) or None,
                              "killed": killed,
                              "note": "" if killed else "no live pod matched"})
    return _pod_stop


def register_pod_stop(mcp, led_fn, get_provider):
    handler = make_pod_stop(led_fn, get_provider)
    mcp.custom_route("/pod-stop/{run_id}", methods=["POST"])(handler)
    return handler
