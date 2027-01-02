"""Server-side human approval gates for paid and destructive MCP tools.

The workflow's self:elicit prose is advisory; this module is the boundary.
Every non-dry paid launch and every destructive mutation calls
`require_approval`, which routes an MCP elicitation form to the connected
client and fails closed on decline/cancel/error/approve != true.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from fastmcp import Context
from pydantic import BaseModel, Field

from .auth import current_caller


class ActionApproval(BaseModel):
    """MCP elicitation form for one paid/destructive action."""
    approve: bool = Field(
        description="Explicit approval to perform this action")


@dataclass
class ApprovalEvidence:
    preflight: dict | None = None
    budget: dict | None = None
    extra: dict = field(default_factory=dict)


def _evidence_payload(evidence: ApprovalEvidence | None) -> dict:
    if evidence is None:
        return {}
    out: dict = dict(evidence.extra)
    if evidence.preflight is not None:
        out["preflight"] = evidence.preflight
    if evidence.budget is not None:
        out["budget"] = evidence.budget
    return out


async def require_approval(
    ctx: Context | None,
    *,
    tool: str,
    summary: dict,
    kind: str = "spend",
    evidence: ApprovalEvidence | None = None,
) -> str | None:
    """Return an error string when not approved, else None."""
    caller = current_caller()
    principal = caller.id if caller is not None else "unknown"
    payload = {**summary, "kind": kind, **_evidence_payload(evidence)}
    body = json.dumps(payload, default=str, separators=(",", ":"))
    label = "paid" if kind == "spend" else kind
    message = (
        f"Approve {label} action '{tool}'? principal={principal}. "
        f"Request: {body}. Nothing runs unless approve=true.")
    try:
        if ctx is None:
            raise RuntimeError("no MCP elicitation context")
        result = await ctx.elicit(message, response_type=ActionApproval)
    except Exception as e:                                # noqa: BLE001
        return (f"{kind} approval unavailable ({type(e).__name__}: "
                f"{str(e)[:160]}); nothing was launched")
    action = getattr(result, "action", "")
    if action != "accept":
        return f"{kind} approval {action or 'unavailable'}; nothing was launched"
    data = getattr(result, "data", None)
    approved = data.get("approve") if isinstance(data, dict) else getattr(data, "approve", None)
    if approved is not True:
        return f"{kind} approval not granted (approve is not true); nothing was launched"
    print("qtrain-audit " + json.dumps({
        "event": f"trainer.{kind}_approved",
        "principal": principal,
        "tool": tool,
        "summary": payload,
    }, default=str, separators=(",", ":")), flush=True)
    return None
