"""KB / ingest / evidence / quality / pod-diagnose MCP tools.

Extracted from server.py; all tools register on the shared FastMCP instance.
"""
from __future__ import annotations

import json

from .instance import mcp

# --------------------------------------------------------- KB lane (KB-LANE.md)


@mcp.tool(title="Ingest Put", annotations={"readOnlyHint": False})
def ingest_put(domain: str, path: str, name: str | None = None,
               hook: bool = False, flow: str = "unset") -> dict:
    """Drop a source document into the KB vault and return its receipt; poll ingest_status."""
    from orchestrator import ingest
    try:
        return ingest.put_file(path, domain, name=name, hook=hook, flow=flow)
    except ingest.IngestError as e:
        return {"error": str(e)}


@mcp.tool(title="Ingest Status", annotations={"readOnlyHint": True})
def ingest_status(source: str) -> dict:
    """Read funnel status and per-rule extraction verdicts for one vault source."""
    from orchestrator import ingest
    try:
        return ingest.status(source)
    except ingest.IngestError as e:
        return {"error": str(e)}


@mcp.tool(title="Ingest Pull", annotations={"readOnlyHint": False})
def ingest_pull(source: str, domain: str = "construction",
                include_prov: bool = False) -> dict:
    """Merge verified source TTLs into a canonical kernel graph for synth_graph."""
    from orchestrator import ingest
    try:
        return ingest.pull(source, domain, include_prov=include_prov)
    except ingest.IngestError as e:
        return {"error": str(e)}


@mcp.tool(title="Graphs Query", annotations={"readOnlyHint": True})
def graphs_query(ttl_h: str, ask: list[str]) -> dict:
    """Run closed-world ASK patterns against a kernel graph to check facts."""
    from orchestrator import ingest
    try:
        return ingest.query(ttl_h, ask)
    except (ingest.IngestError, OSError) as e:
        return {"error": str(e)}


@mcp.tool(title="Evidence Audit", annotations={"readOnlyHint": True})
def evidence_audit(domain: str | None = None) -> dict:
    """Check every artifact-claiming lane row for presence, local-mirror restore, or loss."""
    from orchestrator import evidence
    return evidence.audit(domain or None)


@mcp.tool(title="Trend", annotations={"readOnlyHint": True})
def trend(domain: str, limit: int = 24) -> dict:
    """Read holdout-NLL trends for a domain grouped by split hash, with train-curve shape."""
    from orchestrator import quality
    return quality.trend_report(domain, limit=limit)


@mcp.tool(title="Graphs List", annotations={"readOnlyHint": True})
def graphs_list(domain: str | None = None) -> dict:
    """List kernel graphs with lineage, rule verdicts, and triple counts per ttl@h."""
    from orchestrator import ingest
    return {"graphs": ingest.list_graphs(domain)}


@mcp.tool(title="Pod Diagnose", annotations={"readOnlyHint": True})
def pod_diagnose(pod: str = "", namespace: str = "quadra") -> dict:
    """Inspect stuck/Pending/ContainerCreating pods: waiting reasons, hostPath volumes, events if RBAC allows."""
    from urllib.parse import quote
    from orchestrator.providers.local import LocalProvider
    p = LocalProvider()
    p.namespace = namespace
    try:
        if pod:
            raw = p._api("GET", f"/api/v1/namespaces/{namespace}/pods/{pod}")
            items = [json.loads(raw)]
        else:
            raw = p._api("GET", f"/api/v1/namespaces/{namespace}/pods")
            items = json.loads(raw).get("items", [])
    except Exception as e:                                # noqa: BLE001
        return {"error": str(e)[:300], "namespace": namespace}
    out = []
    for it in items:
        meta, spec, st = (it.get("metadata") or {},
                          it.get("spec") or {}, it.get("status") or {})
        name, phase = meta.get("name", ""), st.get("phase", "")
        if not pod and phase in ("Running", "Succeeded"):
            continue
        waiting = []
        for group in ("initContainerStatuses", "containerStatuses"):
            for c in st.get(group) or []:
                state = c.get("state") or {}
                w = state.get("waiting") or state.get("terminated") or {}
                if w:
                    waiting.append({"container": c.get("name"),
                                    "state": list(state)[0] if state else "",
                                    "reason": w.get("reason", ""),
                                    "message": (w.get("message") or "")[:240]})
        vols = [{"name": v.get("name"),
                 "hostPath": (v.get("hostPath") or {}).get("path")}
                for v in spec.get("volumes") or [] if v.get("hostPath")]
        age_s = None
        if meta.get("creationTimestamp"):
            try:
                from datetime import datetime, timezone
                ts = datetime.strptime(meta["creationTimestamp"],
                                       "%Y-%m-%dT%H:%M:%SZ").replace(
                                           tzinfo=timezone.utc)
                age_s = int((datetime.now(timezone.utc) - ts).total_seconds())
            except ValueError:
                pass
        item = {"pod": name, "phase": phase, "node": spec.get("nodeName"),
                "age_s": age_s, "waiting": waiting,
                "hostPath_volumes": vols}
        try:
            ev = json.loads(p._api(
                "GET", f"/api/v1/namespaces/{namespace}/events?"
                       f"fieldSelector=involvedObject.name%3D{quote(name)}"
            ).decode())
            item["events"] = [
                {"reason": x.get("reason"), "message": (x.get("message") or "")[:240],
                 "count": x.get("count")} for x in ev.get("items", [])[-5:]]
        except Exception as e:                            # noqa: BLE001
            item["events_unavailable"] = str(e)[:160]
        hints = []
        reasons = {w.get("reason") for w in waiting}
        if "ContainerCreating" in reasons:
            hints.append("ContainerCreating >5m: read events; FailedMount means a hostPath/PVC is missing on the scheduled node; do not wait hours.")
        if "ImagePullBackOff" in reasons or "ErrImagePull" in reasons:
            hints.append("image pull failed — check registry auth/digest; do not wait.")
        if "CrashLoopBackOff" in reasons:
            hints.append("read previous logs (pod logs --previous) before restarting.")
        if hints:
            item["hints"] = hints
        out.append(item)
    return {"namespace": namespace, "pods": out,
            "note": "Pending/ContainerCreating pods older than a few minutes "
                    "are broken, not slow; inspect events/volumes and fix or "
                    "delete. Events may be RBAC-forbidden in this namespace."}


