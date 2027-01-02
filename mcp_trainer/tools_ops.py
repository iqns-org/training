"""Operations/tool router for mcp-trainer (runs, pods, budgets, hygiene).

Extracted from mcp_trainer/server.py. Functions lazily resolve the server
module so existing monkeypatch seams (ROOT/get_provider/dispatch/_led) keep
working unchanged.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

from fastmcp import Context

from orchestrator import dispatch, notify, progress

from .approval import require_approval
from .instance import mcp
from .rows import _ledger_run_row

def row_provider(run_id: str) -> str:
    from . import server as s
    row = next((r for r in s._led().list() if r["run_id"] == run_id), None)
    return (row or {}).get("provider") or "local"


@mcp.tool(title="Job Logs", annotations={"readOnlyHint": True})
def job_logs(run_id: str, tail: int = 100) -> dict:
    from . import server as s
    """Read the last N lines of a run's training log from local disk or the lane."""
    local = s.ROOT / "runs" / run_id / "run.log"
    raw = local.read_bytes() if local.is_file() else s._lane_get(
        f"runs/{run_id}/run.log", row_provider(run_id))
    if raw is None:
        return {"error": "no run.log on disk or lane (still running on an "
                         "older image? heartbeat has progress meanwhile)"}
    lines = raw.decode(errors="replace").splitlines()
    return {"run_id": run_id, "lines": lines[-tail:]}


@mcp.tool(title="List Runs", annotations={"readOnlyHint": True})
def list_runs(limit: int = 20) -> dict:
    from . import server as s
    """List recent runs from the lane index, falling back to the local ledger."""
    try:
        from orchestrator import progress as prog
        rows = prog.read_index("runpod", limit=limit)
        if rows:
            return {"source": "lane_index", "runs": list(reversed(rows))}
    except Exception:                              # noqa: BLE001
        pass
    rows = s._led().list()[-max(1, limit):]
    return {"source": "ledger", "runs": [_ledger_run_row(r) for r in rows]}


from .rows import _ledger_run_row  # noqa: E402,F401


@mcp.tool(title="List Pods", annotations={"readOnlyHint": True})
def list_pods(provider: str = "local") -> dict:
    from . import server as s
    """List live provider instances to audit capacity against list_runs."""
    return {"pods": [{"id": i.id, "status": i.status, "name": i.name,
                      "gpu": i.gpu_type, "price_hr": i.price_hr}
                     for i in s.get_provider(provider).list_instances()]}


@mcp.tool(title="Terminate Pod", annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
async def terminate_pod(instance_id: str, provider: str = "local",
                        ctx: Context = None) -> dict:
    from . import server as s
    """Force-terminate one provider instance for budget emergencies or orphan cleanup."""
    denied = await require_approval(
        ctx, tool="terminate_pod", kind="destructive",
        summary={"instance_id": instance_id, "provider": provider})
    if denied:
        return {"error": denied, "state": "approval_required"}
    return {"id": instance_id,
            "terminated": s.get_provider(provider).terminate(instance_id)}


@mcp.tool(title="Doctor", annotations={"readOnlyHint": True})
def doctor(provider: str = "local") -> dict:
    from . import server as s
    """Find orphan live pods with no ledger claim (billable leaks)."""
    live = {i.id: i for i in s.get_provider(provider).list_instances()}
    claimed = {r["instance_id"] for r in s._led().list()
               if r["instance_id"]}
    orphans = [{"id": i, "gpu": p.gpu_type, "price_hr": p.price_hr}
               for i, p in live.items() if i not in claimed]
    return {"live_pods": len(live), "orphans": orphans}


@mcp.tool(title="Refresh Corpora", annotations={"readOnlyHint": False})
def refresh_corpora() -> dict:
    from . import server as s
    """Run git pull on the corpora checkout so the next submit sees new data."""
    d = os.environ.get("CORPORA_DIR", "")
    if not d or not (Path(d) / ".git").is_dir():
        return {"error": f"CORPORA_DIR={d!r} is not a git checkout"}
    r = subprocess.run(["git", "-C", d, "pull", "--ff-only"],
                       capture_output=True, text=True, timeout=120)
    return {"rc": r.returncode, "out": (r.stdout or r.stderr).strip()[:300]}


@mcp.tool(title="Reconcile", annotations={"readOnlyHint": False}, meta={"async": True})
def reconcile(run_id: str | None = None) -> dict:
    from . import server as s
    """Re-attach a crashed controller's watch to an open run and finish harvest and termination."""
    holder: dict = {}
    gate = threading.Event()

    def _bg() -> None:
        try:
            holder["result"] = s.dispatch.resume(run_id=run_id)
        except Exception as e:                          # noqa: BLE001
            holder["error"] = f"{type(e).__name__}: {e}"
        finally:
            gate.set()

    threading.Thread(target=_bg, daemon=True, name="reconcile").start()
    gate.wait(15)
    if "result" in holder and holder["result"].get("resumed") is None:
        return holder["result"]                          # no open runs: fast
    if "error" in holder:
        return {"error": holder["error"]}
    return {"state": "reconciling",
            "note": "watch resumed in background; poll job_status()",
            "run_id": run_id or "most-recent-open"}


def resume_open_runs() -> int:
    from . import server as s
    """Boot hook: fleet restarts mid-job must not orphan runs. Any ledger
    row in an open state gets a watcher thread (harvest + terminate)."""
    try:
        rows = [r for r in s._led().list() if r["state"] in s.dispatch.OPEN_STATES]
    except Exception:                                    # noqa: BLE001
        return 0
    for row in rows:
        threading.Thread(target=s.dispatch.resume,
                         kwargs={"run_id": row["run_id"]}, daemon=True,
                         name=f"resume-{row['run_id'][-6:]}").start()
        print(f"mcp-trainer: resumed watch for open run {row['run_id']} "
              f"(state={row['state']})", flush=True)
    return len(rows)


@mcp.tool(title="Run Progress", annotations={"readOnlyHint": True})
def run_progress(run_id: str) -> dict:
    from . import server as s
    """Poll cheap progress: ledger state, heartbeat, history, and recent lifecycle events for a run."""
    snap = progress.snapshot(run_id)
    snap["events"] = notify.recent(limit=12, run_id=run_id)
    return snap


@mcp.tool(title="Verify", annotations={"readOnlyHint": True})
def verify(run_id: str | None = None, live: bool = False,
           recompute: bool = False) -> dict:
    """Verify a run's attested dataset, config, and image hashes against ledger, lane, and corpora."""
    from orchestrator import provenance
    return provenance.verify_run(run_id, live=live, recompute=recompute)


@mcp.tool(title="Families", annotations={"readOnlyHint": True})
def families(base_model: str | None = None) -> dict:
    from . import server as s
    """Read serving-target verdicts for one base-model family, or the whole registry."""
    from orchestrator import families as fam
    if base_model:
        f = fam.family_for(base_model)
        return {"base_model": base_model, "family": f[0] if f else None,
                "targets": f[1].get("targets") if f else None,
                "notes": f[1].get("notes") if f else None,
                "refusals": {k: v for k, v in (f[1].get("targets") or {}).items()
                             if str(v).lower() == "false"} if f else {}}
    return {"families": fam.registry()}


@mcp.tool(title="Eval History", annotations={"readOnlyHint": True})
def eval_history(model: str | None = None, limit: int = 20) -> dict:
    from . import server as s
    """List recorded bench scores, optionally filtered by model, newest first."""
    return {"evals": s._led().list_evals(model=model, limit=limit)}


@mcp.tool(title="Wait for Events", annotations={"readOnlyHint": True})
def wait_for_events(since: float = 0.0, timeout: int = 300,
                   run_id: str | None = None) -> dict:
    """Long-poll lifecycle events after a cursor until new events arrive or timeout."""
    deadline = time.time() + min(max(timeout, 0), 600)
    while True:
        fresh = [e for e in notify.recent(limit=100, run_id=run_id)
                 if e["ts"] > since]
        if fresh or time.time() >= deadline:
            return {"events": fresh,
                    "cursor": fresh[-1]["ts"] if fresh else since,
                    "timed_out": not fresh}
        time.sleep(2)


@mcp.resource("trainer://runs/{run_id}/progress", title="Run Progress", description="Progress snapshot for one run.")
def progress_resource(run_id: str) -> str:
    from . import server as s
    """Progress snapshot as a subscribable resource: clients may
    resources/subscribe and receive updated notifications when this
    server's watch loop emits them."""
    return json.dumps(progress.snapshot(run_id), default=str)


@mcp.tool(title="Reap Pods", annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
async def reap_pods(provider: str = "local", dry: bool = True,
                    ctx: Context = None) -> dict:
    from . import server as s
    """Terminate stray GPUs with no active task (dry-run by default; pass dry=False to reap)."""
    if not dry:
        denied = await require_approval(
            ctx, tool="reap_pods", kind="destructive",
            summary={"provider": provider, "dry": False})
        if denied:
            return {"error": denied, "state": "approval_required"}
    return s.dispatch.reap(provider, dry=dry)


@mcp.tool(title="Janitor Pass", annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
async def janitor_pass(provider: str = "local", dry: bool = True,
                       ctx: Context = None) -> dict:
    from . import server as s
    """Run one idempotent sweep to reap stray pods, relaunch stale runs, and heal open rows."""
    if not dry:
        denied = await require_approval(
            ctx, tool="janitor_pass", kind="destructive",
            summary={"provider": provider, "dry": False})
        if denied:
            return {"error": denied, "state": "approval_required"}
    return s.dispatch.janitor_once(provider, dry=dry)


@mcp.tool(title="Preflight Report", annotations={"readOnlyHint": True})
def preflight_report(kind: str = "train", provider: str = "local",
                     max_price_hr: float | None = None,
                     max_runtime: int = 3600,
                     pair: bool = False,
                     pair_mode: str = "concurrent") -> dict:
    from . import server as s
    """Estimate fit, cost, kill threshold, and budget verdicts without launching anything."""
    return s.dispatch.preflight(kind, provider=provider,
                              max_price_hr=max_price_hr,
                              max_runtime=max_runtime, pair=pair,
                              pair_mode=pair_mode)


@mcp.tool(title="Budget Report", annotations={"readOnlyHint": True})
def budget_report(provider: str = "local") -> dict:
    from . import server as s
    """Read live spend: balance, open projections, and observed per-kind runtimes."""
    from orchestrator import budget as bud
    led = s._led()
    bal = None
    if provider == "runpod":
        try:
            bal = s.get_provider(provider).balance()
        except Exception:                          # noqa: BLE001
            pass
    opens = [r for r in led.list() if r["state"] in bud.BILLED]
    import statistics
    return {"balance": bal, "reserve": bud.RESERVE, "budget_total": bud.TOTAL,
            "margin": bud.MARGIN, "est_version": bud.EST_VERSION,
            "open_runs": [{"run_id": r["run_id"], "kind": r["kind"],
                           "state": r["state"],
                           "est_cost": round(r.get("est_cost") or 0, 3)}
                          for r in opens],
            "open_projected": round(sum(r.get("est_cost") or 0
                                        for r in opens), 2),
            "observed_median_minutes":
                {k: round(statistics.median(v), 1)
                 for k in bud._obs() if (v := bud.obs_minutes(k))}}


@mcp.tool(title="Lane Hygiene", annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
async def lane_hygiene(bad_shas: list[str] | None = None,
                       apply: bool = False,
                       ctx: Context = None) -> dict:
    """Delete proven-junk lane objects (plan-only by default; pass apply=True to delete)."""
    if apply:
        denied = await require_approval(
            ctx, tool="lane_hygiene", kind="destructive",
            summary={"bad_shas": list(bad_shas or []), "apply": True})
        if denied:
            return {"error": denied, "state": "approval_required"}
    from orchestrator import hygiene
    return hygiene.sweep(bad_shas=set(bad_shas or ()), apply=apply)


@mcp.tool(title="Bench Models", annotations={"readOnlyHint": False, "openWorldHint": True})
def bench_models(urls: list[str], repeats: int = 2, timeout: int = 90,
                 max_tokens: int = 64, limit: int | None = None,
                 bench_file: str | None = None) -> dict:
    """Benchmark OpenAI-compatible endpoints on the question suite; limit caps questions to bound cost."""
    from orchestrator import bench
    cfg = {"urls": urls, "repeats": repeats, "timeout": timeout,
           "max_tokens": max_tokens}
    if bench_file:
        body = json.loads(Path(bench_file).read_text())
        cfg["questions"] = body.get("questions") or bench.DEFAULT_QUESTIONS
        if body.get("repeats"):
            cfg["repeats"] = body["repeats"]
    if limit is not None and int(limit) > 0:
        qs = cfg.get("questions") or bench.suite_questions() or bench.DEFAULT_QUESTIONS
        cfg["questions"] = qs[: int(limit)]
    qs = cfg.get("questions") or bench.DEFAULT_QUESTIONS
    rows = bench.run(cfg)
    qmap = {q.get("id"): q for q in qs}
    summary: dict = {}
    for r in rows:
        key = f"{r.get('model')}@{r.get('host')}"
        sm = summary.setdefault(key, {"model": r.get("model"),
                                      "host": r.get("host"),
                                      "passed": 0, "total": 0,
                                      "by_task": {}, "by_bucket": {},
                                      "by_check": {}})
        ok = r.get("pass") == "PASS"
        sm["total"] += 1
        sm["passed"] += int(ok)
        q = qmap.get(r.get("q")) or {}
        for field in ("bucket", "check"):
            val = str(q.get(field) or "unknown")
            if field == "check":
                val = val.split(":")[0]
            d = sm[f"by_{field}"].setdefault(val, {"passed": 0, "total": 0})
            d["total"] += 1
            d["passed"] += int(ok)
        task = str(q.get("task") or "unknown")
        d = sm["by_task"].setdefault(task, {"passed": 0, "total": 0})
        d["total"] += 1
        d["passed"] += int(ok)
    for sm in summary.values():
        sm["pass_rate"] = round(sm["passed"] / max(1, sm["total"]), 4)
    return {"table": bench.table(rows), "rows": rows,
            "summary": list(summary.values())}


@mcp.tool(title="Rebuild Run Index", annotations={"readOnlyHint": False})
def rebuild_run_index(provider: str = "local") -> dict:
    from . import server as s
    """Rebuild the lane's runs index from local manifests, logs, and ledger records."""
    return progress.reindex(provider)


# synthesis tools registered from mcp_trainer.synth_tools
from . import synth_tools as _synth_tools  # noqa: E402,F401
from .synth_tools import _synth  # noqa: E402,F401


# KB/ingest/evidence/quality/pod-diagnose tools registered from mcp_trainer.kb_tools
from . import kb_tools as _kb_tools  # noqa: E402,F401


@mcp.tool(title="Budget Trend", annotations={"readOnlyHint": True})
def budget_trend(limit: int = 50, provider: str = "local") -> dict:
    """Read the server's recorded-spend trend (ledger-backed run costs, chronological).

    Unlike a client-side page of `list_runs`, this is the full ledger
    projection: terminal runs with recorded cost, sorted by finish time,
    with the same normalization every other run surface uses. It reports
    recorded run costs — not invented balance snapshots."""
    from . import server as s
    from .rows import _ledger_run_row
    rows = s._led().list()
    points = []
    for r in rows:
        row = _ledger_run_row(r)
        if row.get("cost") is None:
            continue
        if provider and (row.get("provider") or "local") != provider:
            continue
        points.append(row)
    points.sort(key=lambda r: float(r.get("finished_at") or r.get("ts") or 0))
    points = points[-max(1, int(limit)):]
    return {
        "source": "ledger",
        "provider": provider,
        "points": points,
        "count": len(points),
        "total_recorded": round(sum(float(r.get("cost") or 0) for r in points), 4),
        "semantics": "recorded terminal run costs from the ledger; "
                     "not account balance history",
    }
