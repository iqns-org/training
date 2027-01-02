"""mcp-trainer — cluster MCP server exposing the qtrain capability set
(SPEC §4 mcp layer, v0.3.0). Fleet port 3022, bearer-gated.

Tools mirror `qtrain` 1:1 so any MCP client (desktop agents, the mcp-agent
fleet service) can drive training without shell access. submit_training is
NON-BLOCKING: it returns the run_id the moment the ledger registers it and
the full cycle proceeds on a worker thread; job_status reads truth from
the ledger + lane heartbeat.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import yaml

from fastmcp import Context, FastMCP
from pydantic import BaseModel, Field

from orchestrator import dispatch, notify, progress, storage
from orchestrator.config import ROOT, corpora_dir, load_dotenv, resolve_recipe
from orchestrator.ledger import Ledger
from orchestrator.providers import available_providers, get_provider

from . import __version__
from .approval import ApprovalEvidence, require_approval
from .auth import BearerGate, current_caller
from .jobs import run_registered

from .instance import mcp

LEDGER = "state/ledger.db"


def _led() -> Ledger:
    return Ledger(ROOT / LEDGER)


# ------------------------------------------------------ server-side approval
def _approval_evidence(kind: str, *, provider: str, max_runtime: int,
                       max_cost: float | None, pair: bool = False,
                       pair_mode: str = "concurrent") -> ApprovalEvidence:
    """Collect honest cost evidence for the human approval form (best-effort:
    evidence failure never hides the gate)."""
    preflight = None
    budget = None
    try:
        preflight = dispatch.preflight(
            kind, provider=provider, max_runtime=max_runtime,
            pair=pair, pair_mode=pair_mode)
    except Exception:                                   # noqa: BLE001
        preflight = None
    try:
        budget = budget_report(provider)
    except Exception:                                   # noqa: BLE001
        budget = None
    return ApprovalEvidence(preflight=preflight, budget=budget,
                            extra={"requested_max_cost": max_cost})


# ------------------------------------------------------------------- lore
# THE LAWS SURFACE: an agent driving this fleet must not need tribal
# knowledge (r2 died from a silent packaging law that lived only in a
# human's head; f831b7 from a deadman law that lived only in a README).
# Every law here has a run-id or commit citation — no vibes. Keep in
# sync with SPEC; the pinned tests (test_mcp_server) fail if a law
# leaves the surface.
from .lore import laws_resource  # noqa: E402,F401


KNOBS: dict[str, dict] = {
    # name -> {env, default, cast, clamp, note}. Whitelist IS the law:
    # set_knob knows ONLY these. Money ceilings are DOWNWARD-ONLY over
    # remote (raise requires the env/git path); floors are upward-only
    # (raising a safety floor is always allowed). Pins and holdout law
    # are absent by design — those move via commit+CI, never a socket.
    "QTRAIN_BUDGET": {"env": "QTRAIN_BUDGET", "default": 5.0, "cast": float,
                      "range": None, "dir": "down",
                      "note": "concurrent-estimate ceiling ($)"},
    "QTRAIN_BUDGET_MARGIN": {"env": "QTRAIN_BUDGET_MARGIN", "default": 1.5,
                             "cast": float, "range": (1.0, 3.0), "dir": "down",
                             "note": "estimate padding (lower = tighter caps)"},
    "QTRAIN_RESERVE": {"env": "QTRAIN_RESERVE", "default": 2.0, "cast": float,
                       "range": (0.0, None), "dir": "up",
                       "note": "balance floor left untouched ($)"},
    "QTRAIN_MAX_PRICE_HR": {"env": "QTRAIN_MAX_PRICE_HR", "default": 1.50,
                            "cast": float, "range": (0.0, None), "dir": "down",
                            "note": "rate ceiling $/hr (right-sizing, 13q)"},
    "QTRAIN_PAIR_MIN_VRAM": {"env": "QTRAIN_PAIR_MIN_VRAM", "default": 48,
                             "cast": int, "range": (8, None), "dir": "up",
                             "note": "concurrent-pair VRAM floor GB "
                                     "(2 legs full-CE + 2 ctx alive at "
                                     "once, d90d9a/c4f1ec measured)"},
    "QTRAIN_PAIR_SEQ_MIN_VRAM": {
        "env": "QTRAIN_PAIR_SEQ_MIN_VRAM", "default": 28, "cast": int,
        "range": (8, None), "dir": "up",
        "note": "sequential-pair VRAM floor GB (25.2/leg quiet-card "
                "measured c4f1ec + headroom; targets 32GB class)"},
    "QTRAIN_DEADMAN_GRACE_S": {"env": "QTRAIN_DEADMAN_GRACE_S", "default": 600,
                               "cast": int, "range": (60, None), "dir": "up",
                               "note": "watcher-silence grace before pod "
                                       "self-harm (13an)"},
}


def fleet_settings_impl() -> dict:
    """Current value + provenance of every remote-tunable knob: 'env'
    (something set it) vs 'default' (nobody overrode the code value).
    Read via MCP; writes go through set_knob (whitelisted + audited)."""
    out = {}
    for name, spec in KNOBS.items():
        raw = os.environ.get(spec["env"])
        out[name] = {"value": (spec["cast"](raw) if raw not in (None, "")
                               else spec["default"]),
                     "source": "env" if raw not in (None, "") else "default",
                     "direction": spec["dir"],
                     "range": spec.get("range"),
                     "note": spec["note"]}
    return {"knobs": out,
            "law": "whitelist is exhaustive; image pins & holdout law are "
                   "git-only (commit+CI), never remote-settable",
            "audit": "events.db knob rows carry old/new + ts + host user"}


def set_knob_impl(name: str, value) -> dict:
    """Audited runtime knob change (assumption-audit doctrine, 2026-11-28):
    enumerated whitelist, direction-biased clamps (money ceilings DOWN-only,
    safety floors UP-only), every write lands an 'knob' event row. The
    change applies to THIS orchestrator process for values read at call
    time (budget module reads os.environ live via module attrs — those
    are re-synced); launcher-spawned children inherit the new env."""
    spec = KNOBS.get(name)
    if spec is None:
        return {"error": f"knob not whitelisted (have: "
                         f"{', '.join(sorted(KNOBS))}); image pins and "
                         "holdout law are git-only by design"}
    cast = spec["cast"]
    try:
        v = cast(value)
    except (TypeError, ValueError):
        return {"error": f"value {value!r} is not a {cast.__name__}"}
    lo, hi = spec.get("range") or (None, None)
    if lo is not None and v < lo:
        return {"error": f"{name} >= {lo} ({spec['note']})"}
    if hi is not None and v > hi:
        return {"error": f"{name} <= {hi} ({spec['note']})"}
    old = os.environ.get(spec["env"])
    old_v = cast(old) if old not in (None, "") else spec["default"]
    if spec["dir"] == "down" and v > old_v:
        return {"error": f"{name} is DOWNWARD-only over the API "
                         f"(current {old_v:g}); raising it is an env/git "
                         "act, so a compromised surface cannot loosen "
                         "the purse"}
    if spec["dir"] == "up" and v < old_v:
        return {"error": f"{name} is UPWARD-only over the API: lowering a "
                         f"safety value (current {old_v:g}) is an env/git act"}
    os.environ[spec["env"]] = str(v)
    # budget.py read MARGIN/TOTAL/RESERVE at import — resync so a knob
    # set actually MOVES the gate, not just the string (drift here was a
    # real failure class: mint/check)
    _budget_resync()   # same-module function — `from . import` here would
                       # import from the PACKAGE and silently no-op via
                       # the except below (the drift class itself)
    notify.emit("knob", kind="knob", knob=name,
                old=None if old is None else str(old), new=str(v),
                source=str(os.environ.get("USER", "unknown")),
                law="runtime-set; restart does NOT persist (env is "
                    "ephemeral by design — persistence is git's job)")
    return {"knob": name, "old": old_v, "new": v, "persisted": False,
            "note": "process-lifetime change; durable tuning belongs in "
                    "the server's env file / infra, reviewed like code"}


def _budget_resync() -> None:
    from orchestrator import budget
    budget.MARGIN = float(os.environ.get("QTRAIN_BUDGET_MARGIN", "1.5"))
    budget.TOTAL = float(os.environ.get("QTRAIN_BUDGET", "5.0"))
    budget.RESERVE = float(os.environ.get("QTRAIN_RESERVE", "2.0"))


@mcp.tool(title="Fleet Settings", annotations={"readOnlyHint": True})
def fleet_settings() -> dict:
    """Read current values and provenance of all remote-tunable fleet knobs before set_knob."""
    return fleet_settings_impl()


@mcp.tool(title="Knob Set", annotations={"readOnlyHint": False})
def knob_set(name: str, value) -> dict:
    """Set a whitelisted runtime knob (audited, process-lifetime; money caps down-only, floors up-only)."""
    return set_knob_impl(name, value)


@mcp.tool(title="Pipeline Report", annotations={"readOnlyHint": True})
def pipeline_report(kind: str | None = None) -> dict:
    """Read declared pipeline defaults, stage gates, and estimate bases before tuning or costing a stage."""
    return dispatch.pipeline_report(kind)


@mcp.resource("trainer://versions", title="Surface Versions", description="Runtime truth of this MCP surface.")
def versions_resource() -> str:
    """Runtime truth of this surface: banner + pinned laws present."""
    return (f"mcp-trainer {__version__}; laws resource present; "
            "submit_training pair-mode present")


# ------------------------------------------------------------ bootstrap ---
# LIVE STATE SURFACES (2026-12-04): a capable toolset with no readable
# state is tribal knowledge with a socket on it — an agent (or a human)
# must be able to ask "what is true right now" in ONE cheap read: money,
# jobs, pods, lane, clocks. Every component DEGRADES ALONE (a flaky
# provider note never blanks the whole surface); nothing here writes or
# launches. The lifecycle PROMPTS at the bottom of this file are the
# naive-noob -> orchestrator on-ramp over the same data.

def _live_state(skip_network: bool = False) -> dict:
    """One-call snapshot. skip_network=True is the prompt-path variant:
    ledger/budget/lane math only, no provider round trips (prompts fetch
    often; the pod census lives in the resource path)."""
    led = _led()
    rows = led.list()
    open_rows = [r for r in rows if r["state"] in dispatch.OPEN_STATES]
    out: dict = {"now": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "runs": {"total": len(rows),
                          "open": [{"run_id": r["run_id"], "kind": r["kind"],
                                    "state": r["state"],
                                    "provider": r["provider"],
                                    "est_cost": r.get("est_cost")}
                                   for r in open_rows],
                          "recent": [{"run_id": r["run_id"],
                                      "kind": r["kind"], "state": r["state"]}
                                     for r in rows[-8:]]}}
    try:
        from orchestrator import budget as bud
        out["budget"] = {"cap_total": bud.TOTAL, "reserve": bud.RESERVE,
                         "margin": bud.MARGIN, "est_version": bud.EST_VERSION,
                         "open_projected": round(
                             sum(r.get("est_cost") or 0 for r in open_rows), 2)}
    except Exception as e:                                # noqa: BLE001
        out["budget"] = {"error": str(e)[:160]}
    if not skip_network:
        try:
            out["balance_runpod"] = get_provider("runpod").balance()
        except Exception as e:                            # noqa: BLE001
            out["balance_runpod"] = f"unreachable: {str(e)[:100]}"
        pods = {}
        for name in ("runpod", "local"):
            try:
                pods[name] = len(get_provider(name).list_instances())
            except Exception as e:                        # noqa: BLE001
                pods[name] = f"unreachable: {str(e)[:100]}"
        out["pods_live"] = pods
    try:
        from orchestrator import hygiene
        out["lane"] = hygiene.usage()
    except Exception as e:                                # noqa: BLE001
        out["lane"] = {"error": str(e)[:160]}
    try:
        out["events"] = notify.recent(limit=10)
    except Exception:                                     # noqa: BLE001
        out["events"] = []
    return out


@mcp.resource("trainer://state", title="Live Fleet State", description="Live snapshot of runs, budget, pods, lane, and events.")
def state_resource() -> str:
    """THE bootstrap read: live snapshot of money, open/recent runs,
    provider balance + pod counts, lane capacity pressure, last fleet
    events. Degrades per-component (unreachable provider = a note, not
    a blank). Start here after trainer://laws."""
    return json.dumps(_live_state(), indent=1, default=str)


@mcp.resource("trainer://budget", title="Budget State", description="Caps, balance, projections, and observed runtimes.")
def budget_resource() -> str:
    """Live money face: caps, knobs, balance, open projections, per-kind
    observed medians (same object as the budget_report tool)."""
    return json.dumps(budget_report(), indent=1, default=str)


@mcp.resource("trainer://capacity", title="GPU Capacity", description="Live GPU offers by VRAM class and provider roster.")
def capacity_resource() -> str:
    """Live compute census per VRAM class (cheapest/hr + count + secure
    flag) + the provider roster. GPU-agnostic by face: runpod offers are
    live; local/mock are declared, not priced."""
    out: dict = {"providers": available_providers(),
                 "notes": {"local": "$0 docker/K8s Jobs on owned hardware "
                                    "(cpu stages + small jobs)",
                           "mock": "test provider — zero side effects"}}
    try:
        offers = get_provider("runpod").catalog()
    except Exception as e:                                # noqa: BLE001
        out["runpod_offers"] = {"error": str(e)[:200]}
        return json.dumps(out, indent=1)
    def klass(v: float) -> str:
        v = v or 0
        return ("16GB" if v <= 17 else "24GB" if v <= 26 else
                "32GB" if v <= 34 else "48GB" if v <= 50 else "big")
    buckets: dict[str, dict] = {}
    for o in offers:
        b = buckets.setdefault(klass(o.vram_gb), {
            "n": 0, "cheapest_hr": None, "secure_available": False})
        b["n"] += 1
        if o.price_hr and (b["cheapest_hr"] is None
                           or o.price_hr < b["cheapest_hr"]):
            b["cheapest_hr"] = round(o.price_hr, 3)
        b["secure_available"] = b["secure_available"] or bool(o.secure)
    out["runpod_offers"] = dict(sorted(buckets.items()))
    return json.dumps(out, indent=1)


@mcp.resource("trainer://lane", title="Lane Report", description="Read-only storage usage, headroom, and cleanup plan.")
def lane_resource() -> str:
    """Live storage-lane report (read-only face of `qtrain space`):
    usage vs declared cap + source, headroom verdict, proven-junk plan,
    datasets/ stale verdicts. Deletions stay behind the lane_hygiene
    tool / the CLI's --apply — a resource never erases bytes."""
    from orchestrator import hygiene
    return json.dumps(hygiene.space(), indent=1, default=str)


@mcp.resource("trainer://runs/{run_id}/log", title="Run Log", description="Training log tail for one run.")
def log_resource(run_id: str) -> str:
    """Training log tail as a subscribable resource (mirrors the
    job_logs tool, 200 lines)."""
    r = job_logs(run_id, tail=200)
    return "\n".join(r.get("lines", [])) if r.get("lines") \
        else json.dumps(r, default=str)


# design docs are part of the bootstrap: laws tell an agent what not to
# break; the docs carry WHY (lane doctrine, bench law, framework phases).
# Allowlist = *.md under docs/, resolved-parent pinned, size-capped — a
# resource must not become an arbitrary-file-read primitive.
DOC_PURPOSE = {
    "SPEC.md": "system spec: lanes, ledger law, budget gates, providers",
    "KB-LANE.md": "construction-KB lane: IQIR-v2 dialect, stamps/floors, "
                  "cap-vs-ceiling audit, transfer twin result (sec 10-14)",
    "FRAMEWORK.md": "capability framework: synthesis phases, oracle plan",
    "BENCHMARK.md": "bench doctrine: closed-world golds, exec-tier scoring",
    "NANO0-LANE.md": "fleet serving lane on nano0 (arm64, models dir)",
    "ORACLES.md": "oracle inventory: what verifies what",
    "RUNTIMES.md": "runtime images: vLLM/axolotl status",
    "KB-ACCEPT-2026-12-01.md": "KB acceptance review + remediation list",
    "IQIR-V2-REMEDIATION.md": "IQIR-v2 grammar remediation",
}


@mcp.resource("trainer://docs", title="Design Docs", description="Index of readable design docs.")
def docs_index_resource() -> str:
    """Index of design docs an agent may read deeper through
    trainer://docs/<name>, each with its purpose."""
    d = ROOT / "docs"
    rows = []
    for f in sorted(d.glob("*.md")) if d.is_dir() else []:
        rows.append({"doc": f.name,
                     "purpose": DOC_PURPOSE.get(f.name, ""),
                     "size_kb": round(f.stat().st_size / 1024, 1)})
    return json.dumps({"docs": rows}, indent=1)


@mcp.resource("trainer://docs/{name}", title="Design Doc", description="One design doc by name.")
def doc_resource(name: str) -> str:
    """One design doc (markdown). Refuses traversal, non-md, and >256 KB."""
    p = (ROOT / "docs" / name).resolve()
    if p.parent != (ROOT / "docs").resolve() or p.suffix != ".md" \
            or not p.is_file():
        return json.dumps({"error": f"not a serveable doc: {name!r} "
                                    "(*.md under docs/ only)"})
    if p.stat().st_size > 256 * 1024:
        return json.dumps({"error": f"{name} exceeds the 256 KB cap"})
    return p.read_text()


def _lane_get(key: str, provider: str = "local") -> bytes | None:
    if provider == "local":
        return storage.host_get(key)
    vol = storage.vol_cfg()
    return storage.vol_get(key) if vol else storage.get_object(key)


# ------------------------------------------------------------------ tools

@mcp.tool(title="Gpu Catalog", annotations={"readOnlyHint": True})
def gpu_catalog(gpus: list[str] | None = None, tier: str | None = None,
                provider: str = "local") -> dict:
    """List live GPU offers, cheapest first, optionally filtered by name patterns and tier."""
    offers = get_provider(provider).catalog(gpus, tier)
    return {"offers": [{"gpu_id": o.gpu_id, "vram_gb": o.vram_gb,
                        "price_hr": o.price_hr, "secure": o.secure,
                        "availability": o.availability}
                       for o in offers[:20]]}


@mcp.tool(title="List Recipes", annotations={"readOnlyHint": True})
def list_recipes(domain: str | None = None) -> dict:
    """List available training recipes, optionally filtered to one domain."""
    out = []
    bases = [(corpora_dir() / "recipes", ""), (ROOT / "axolotl", "axolotl/")]
    for base, prefix in bases:
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if not d.is_dir() or (domain and d.name != domain):
                continue
            for f in sorted(d.glob("*.yaml")):
                out.append({"domain": d.name, "model": f.stem,
                            "recipe": prefix + f.relative_to(base).as_posix()})
    return {"recipes": out}


@mcp.tool(title="Submit Training", annotations={"readOnlyHint": False, "openWorldHint": True}, meta={"async": True})
async def submit_training(domain: str, recipe: str, mini: bool = True,
                          subset: int = 0,
                          overrides: dict | None = None,
                          gpus: list[str] | None = None, tier: str | None = None,
                          max_runtime: int = 3600, max_cost: float | None = None,
                          dry: bool = False, provider: str = "local",
                          pair: str | None = None,
                          pair_mode: str = "concurrent",
                          force_guards: list[str] | None = None,
                          retrain: bool = False,
                          ctx: Context = None) -> dict:
    """Launch background training (pilot mini first; pair= CO-TENANT; micro_batch_size 1; never pair FFT); poll job_status(run_id)."""
    recipe_path = resolve_recipe(recipe)
    if not recipe_path.is_file():
        return {"error": f"recipe not found: {recipe}"}
    pair_path = None
    if pair:
        pair_path = resolve_recipe(pair)
        if not pair_path.is_file():
            return {"error": f"pair recipe not found: {pair}"}
    if not dry:
        denied = await require_approval(
            ctx, tool="submit_training", kind="spend",
            summary={
                "domain": domain, "recipe": recipe, "pair": pair,
                "pair_mode": pair_mode, "provider": provider, "tier": tier,
                "gpus": gpus or [], "mini": mini, "max_runtime": max_runtime,
                "max_cost": max_cost, "force_guards": force_guards or [],
                "retrain": retrain,
            },
            evidence=_approval_evidence(
                "train", provider=provider, max_runtime=max_runtime,
                max_cost=max_cost, pair=bool(pair), pair_mode=pair_mode))
        if denied:
            return {"error": denied, "state": "approval_required"}
    cancel = threading.Event()
    out = await run_registered(
        lambda on_run_id: dispatch.submit(
            domain, recipe_path, mini=mini, overrides=overrides or {},
            subset=subset, gpus=gpus, tier=tier, max_runtime=max_runtime,
            max_cost=max_cost, dry=dry, provider=provider, pair=pair_path,
            force_guards=force_guards, pair_mode=pair_mode, retrain=retrain,
            on_run_id=on_run_id, cancel_event=cancel),
        timeout_s=240, cancel_event=cancel, thread_name="submit-training")
    if "run_id" in out:
        return {"run_id": out["run_id"], "state": "submitted",
                "note": "full cycle continues in background; poll "
                        "job_status()"}
    if out.get("done"):
        return {"error": out.get("error"), "result": out.get("result")}
    return out


@mcp.tool(title="Recipe Report", annotations={"readOnlyHint": True})
def recipe_report(recipe: str, pair: str | None = None,
                  overrides: dict | None = None) -> dict:
    """Read resolved recipe guidance, guard refusals, advisories, and bypass codes before overriding."""
    rp = resolve_recipe(recipe)
    if not rp.is_file():
        return {"error": f"recipe not found: {recipe}"}
    ov = dict(overrides or {})
    merged = {**(yaml.safe_load(rp.read_text()) or {}), **ov}
    merged_pair = None
    if pair:
        pp = resolve_recipe(pair)
        if not pp.is_file():
            return {"error": f"pair recipe not found: {pair}"}
        merged_pair = {**(yaml.safe_load(pp.read_text()) or {}), **ov}
    refusals, advisories = dispatch.config_guards(merged, merged_pair)
    return {"recipe": str(rp), "base_model": merged.get("base_model", ""),
            "family": (dispatch.families.family_for(
                str(merged.get("base_model", ""))) or ("unknown", {}))[0],
            "resolved": {k: merged.get(k) for k in
                         ("adapter", "lora_r", "lora_alpha",
                          "learning_rate", "micro_batch_size",
                          "num_epochs", "sequence_len", "load_in_4bit")},
            "refusals": refusals, "advisories": advisories,
            "bypassable": [r["code"] for r in refusals],
            "knob_guide": dispatch.KNOB_GUIDE}


@mcp.tool(title="Dataset Metrics", annotations={"readOnlyHint": True})
def dataset_metrics(domain: str = "", path: str = "", recipe: str = "",
                    limit: int = 5000) -> dict:
    """Measure dataset shape + chars/4 trainable share + loss-mask verdict before submitting."""
    from orchestrator import metrics
    if path:
        p = Path(path)
    elif domain:
        base = corpora_dir() / "datasets" / domain
        if base.is_dir():
            core = base / "core.jsonl"
            if core.is_file():
                p = core
            else:
                files = sorted(base.glob("*.jsonl"))
                if not files:
                    return {"error": f"no *.jsonl under {base}"}
                p = files[0]
        else:
            p = base.with_suffix(".jsonl")
    else:
        return {"error": "pass domain or path"}
    rp = None
    if recipe:
        try:
            rp = resolve_recipe(recipe)
        except Exception as e:                            # noqa: BLE001
            return {"error": f"recipe not resolved: {e}"}
        if not Path(rp).is_file():
            return {"error": f"recipe not found: {recipe}"}
    return metrics.dataset_metrics(p, rp, limit=limit)


def _run_log_text(run_id: str, row: dict | None = None) -> str | None:
    local = ROOT / "runs" / run_id / "run.log"
    if local.is_file():
        return local.read_text(errors="replace")
    prov = ((row or {}).get("provider") or "local")
    raw = _lane_get(f"runs/{run_id}/run.log", prov)
    if raw is None:
        return None
    return raw.decode(errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)


@mcp.tool(title="Training Metrics", annotations={"readOnlyHint": True})
def training_metrics(run_id: str, tail: int = 0) -> dict:
    """Read exact tokens/trainable share, loss, grad_norm, lr from run.log; warns on context_as_target."""
    from orchestrator import metrics
    row = next((r for r in _led().list() if r["run_id"] == run_id), None)
    if row is None:
        return {"error": f"no such run: {run_id}"}
    text = _run_log_text(run_id, row)
    if text is None:
        return {"run_id": run_id, "state": row["state"],
                "error": "no run.log on disk or lane yet",
                "hint": "metrics land after the first logging step; "
                        "use job_status/run_progress meanwhile"}
    hb = progress.status(run_id, row.get("provider") or "local")
    out = metrics.training_metrics(run_id, text, hb)
    if tail > 0:
        out["last_lines"] = text.splitlines()[-tail:]
    return out


@mcp.tool(title="Job Status", annotations={"readOnlyHint": True})
def job_status(run_id: str) -> dict:
    """Read one run's ledger state, live heartbeat, terminal manifest, and exact tokens/trainable metrics; poll until done."""
    row = next((r for r in _led().list()
                if r["run_id"] == run_id), None)
    if row is None:
        return {"error": f"no such run: {run_id}"}
    out = {"run_id": run_id, "state": row["state"], "kind": row["kind"],
           "instance_id": row["instance_id"],
           "artifact_uri": row["artifact_uri"], "error": row["error"],
           "updated_at": row["updated_at"]}
    try:
        prov = row["provider"] or "local"
        hb = _lane_get(f"runs/{run_id}/status.json", prov)
        if hb:
            out["heartbeat"] = json.loads(hb)
        man = _lane_get(f"runs/{run_id}/manifest.json", prov)
        if man:
            m = json.loads(man)
            out["manifest"] = {
                "status": m.get("status"), "training": m.get("training"),
                "artifacts": sorted(m.get("artifacts", {}))[:12],
                "problems": m.get("problems")}
        text = _run_log_text(run_id, row)
        if text:
            from orchestrator import metrics
            out["training_metrics"] = metrics.training_metrics(
                run_id, text, out.get("heartbeat"))
    except Exception as e:                              # noqa: BLE001
        out["lane_error"] = str(e)[:200]
    return out


@mcp.tool(title="Submit Stage", annotations={"readOnlyHint": False, "openWorldHint": True}, meta={"async": True})
async def submit_stage(kind: str, from_run: str, base_model: str | None = None,
                       provider: str = "local", max_runtime: int = 3600,
                       max_cost: float | None = None, dry: bool = False,
                       fresh_holdout: bool = False,
                       score_base: bool = False,
                       leg: str = "",
                       ctx: Context = None) -> dict:
    """Submit a non-blocking stage (merge/onnx/int8/awq) on a finished run; poll job_status(run_id)."""
    if not dry:
        denied = await require_approval(
            ctx, tool="submit_stage", kind="spend",
            summary={
                "stage": kind, "from_run": from_run, "base_model": base_model,
                "provider": provider, "max_runtime": max_runtime,
                "max_cost": max_cost, "fresh_holdout": fresh_holdout,
                "score_base": score_base, "leg": leg,
            },
            evidence=_approval_evidence(
                kind, provider=provider, max_runtime=max_runtime,
                max_cost=max_cost))
        if denied:
            return {"error": denied, "state": "approval_required"}
    cancel = threading.Event()
    out = await run_registered(
        lambda on_run_id: dispatch.submit_stage(
            kind, from_run, base_model=base_model, provider=provider,
            max_runtime=max_runtime, max_cost=max_cost, dry=dry,
            fresh_holdout=fresh_holdout, score_base=score_base, leg=leg,
            on_run_id=on_run_id, cancel_event=cancel),
        timeout_s=60, cancel_event=cancel, thread_name="submit-stage")
    if "run_id" in out:
        return {"run_id": out["run_id"], "state": "submitted"}
    if out.get("done"):
        return {"error": out.get("error"), "result": out.get("result")}
    return out


@mcp.tool(title="Convert Model", annotations={"readOnlyHint": False, "openWorldHint": True}, meta={"async": True})
async def convert_model(from_run: str, format: str = "gguf",
                        provider: str = "local", max_runtime: int = 3600,
                        max_cost: float | None = None, dry: bool = False,
                        leg: str = "",
                        ctx: Context = None) -> dict:
    """Convert a finished run's merged model to gguf (non-blocking); poll job_status(run_id)."""
    if format.strip().lower() != "gguf":
        return {"status": "error",
                "error": f"convert format {format!r} not wired yet "
                         "(have: gguf; awq/onnx/int8 go via submit_stage)"}
    if not dry:
        denied = await require_approval(
            ctx, tool="convert_model", kind="spend",
            summary={
                "from_run": from_run, "format": format, "provider": provider,
                "max_runtime": max_runtime, "max_cost": max_cost, "leg": leg,
            },
            evidence=_approval_evidence(
                "gguf", provider=provider, max_runtime=max_runtime,
                max_cost=max_cost))
        if denied:
            return {"error": denied, "state": "approval_required"}
    cancel = threading.Event()
    out = await run_registered(
        lambda on_run_id: dispatch.submit_stage(
            "gguf", from_run, provider=provider, max_runtime=max_runtime,
            max_cost=max_cost, dry=dry, leg=leg, on_run_id=on_run_id,
            cancel_event=cancel),
        timeout_s=60, cancel_event=cancel, thread_name="convert-model")
    if "run_id" in out:
        return {"run_id": out["run_id"], "state": "submitted",
                "format": "gguf", "from_run": from_run}
    if out.get("done"):
        return {"error": out.get("error"), "result": out.get("result")}
    return out


# ops/run/pod/budget tools registered from mcp_trainer.tools_ops
from . import tools_ops as _tools_ops  # noqa: E402,F401
from .tools_ops import (  # noqa: E402,F401
    row_provider, job_logs, list_runs, list_pods, terminate_pod, doctor,
    refresh_corpora, reconcile, resume_open_runs, run_progress, verify,
    families, eval_history, wait_for_events, progress_resource, reap_pods,
    janitor_pass, preflight_report, budget_report, lane_hygiene,
    bench_models, rebuild_run_index, budget_trend,
)


# prompts registered from mcp_trainer.prompts
from . import prompts as _prompts  # noqa: E402,F401
from .prompts import (  # noqa: E402,F401
    orientation, plan_training, run_pipeline, status_report,
    troubleshooting, diagnose_dataset, diagnose_run, diagnose_pod,
)


# ------------------------------------------------------------------ serve


def build_app():
    app = mcp.http_app(path="/mcp")
    # gate ALWAYS wraps: refuse-all is the safe default without a token
    app.add_middleware(BearerGate)
    return app


from .pod_stop import pod_stop_token, register_pod_stop  # noqa: E402

_pod_stop = register_pod_stop(mcp, _led, lambda p: get_provider(p))




def _port() -> int:
    raw = os.environ.get("MCP_TRAINER_PORT", "3022")
    try:
        return int(raw)
    except ValueError:      # e.g. k8s service-link tcp://... if re-enabled
        return 3022


def _janitor_loop() -> None:
    """Periodic reap+relaunch sweep for controllers that own the lane.
    OFF unless QTRAIN_JANITOR=1: the server ledger is pod-local, so
    enabling it is a declaration that this process is THE janitor."""
    interval = int(os.environ.get("QTRAIN_JANITOR_INTERVAL", "900"))
    while True:
        try:
            out = dispatch.janitor_once(dry=False)
            interesting = {k: out.get(k) for k in ("reaped", "relaunched",
                                                   "healed")
                           if out.get(k)}
            if interesting:
                print("qtrain-janitor "
                      + json.dumps(interesting, default=str)[:600],
                      flush=True)
        except Exception as e:                              # noqa: BLE001
            print(f"qtrain-janitor error: {e}", flush=True)
        time.sleep(interval)


def main(argv=None) -> int:
    import uvicorn
    load_dotenv()
    # events -> container log as machine-parseable lines: `kubectl logs -f
    # mcp-trainer` becomes a live feed for humans and cluster tooling
    notify.register_listener(
        lambda e: print("qtrain-event "
                        + json.dumps(e, default=str), flush=True))
    if not os.environ.get("MCP_TRAINER_TOKEN"):
        print("WARNING: MCP_TRAINER_TOKEN unset — REFUSING all tool traffic "
              "except /healthz (set MCP_TRAINER_ALLOW_OPEN=1 for local dev)",
              flush=True)
    port = _port()
    n = resume_open_runs()
    if n:
        print(f"mcp-trainer: {n} open run(s) re-attached", flush=True)
    if os.environ.get("QTRAIN_JANITOR", "") == "1":
        threading.Thread(target=_janitor_loop, daemon=True,
                         name="janitor").start()
        print("mcp-trainer: janitor loop active "
              f"(every {os.environ.get('QTRAIN_JANITOR_INTERVAL', '900')}s)",
              flush=True)
    print(f"mcp-trainer {__version__} listening :{port} (/mcp, /healthz)",
          flush=True)
    uvicorn.run(build_app(), host="0.0.0.0", port=port, log_level="info")
    return 0
