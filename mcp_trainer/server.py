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

mcp = FastMCP(
    "trainer",
    instructions=(
        "Fine-tune LoRA/QLoRA/FFT models on the 3xGPU cluster (RunPod fallback). "
        "Flow: read trainer://laws and trainer://state, list_recipes, recipe_report, "
        "preflight_report, submit_training (pilot mini first), then poll "
        "job_status/run_progress. Use prompts for lifecycle guidance; bench_models "
        "scores endpoints; trainer://docs serves design docs."),
)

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
@mcp.resource("trainer://laws", title="Fleet Laws", description="Operational laws of the training fleet.")
def laws_resource() -> str:
    """Operational laws of the training fleet, machine-readable."""
    return """\
FLEET LAWS (each cited; full text SPEC.md, tests are the enforcement):

RECEIPTS & PROVENANCE
- Every claim cites a run id answerable by `qtrain verify`. The lane
  payload IS the job contract — relaunch reuses staged bytes, never
  re-stages (dispatch relaunch).
- 13ak: dataset/image/config bytes are attested IN-POD after sha-verify
  (agent materialize -> attest.json -> manifest). Absence of complaint
  is not proof.
- HOLDOUT LAW v2 (13am): rows bucket by first-message template hash;
  a template held out in round K is held out forever. Row-hash splitting
  leaked ~100% (templated families share variants — synth measured).
  val_set_size is forced 0 by render_config; eval happens post-train
  against the served bytes.

MONEY
- Caps from history, not hope; jobs die at max_cost/max_runtime with a
  stated reason. Over-ceiling offers are never launched: waiting beats
  overbuying.
- 13an DEADMAN: volume-lane pods watch the orchestrator ping; silence
  past grace = save artifacts, stamp deadman, manifest, ask the
  PLATFORM to stop the pod, then exit (r2 law: container exit alone
  does NOT stop RunPod billing — restart loop, ~$3.3, 5 zombies).
  The wiring itself is pinned by test_arm_deadman_wires_the_watchdog —
  an indented-line refactor once SILENTLY DISARMED this while every
  other test stayed green (fixed 86d5e9a). Trust wiring tests, not
  docstrings.

TRAINING
- Qwen3.5 family: text-path LoRA targets ONLY (1a6ea5 VLM trap —
  lora_target_linear bakes dead visual tensors and vLLM then refuses
  the adapter); micro_batch_size 1 (425e6c: fla kernels reject batch>1
  with packing cu_seqlens); per-LoRA chat templates do NOT exist fleet
  wide (13ai) — identity/behavior lives in weights.
- Tool-calling domains: `axolotl preprocess --debug` must show the
  template's tools branch emitting tool-call TOKENS before any spend.
  Otherwise the model pays full price to learn prose ABOUT tools.
- Datasets carry per-row `tools` (field_tools); one arg key = one type
  corpus-wide (HF datasets casting is fatal; extract_opencode.py
  stringifies collisions and RECORDS it).
- Teacher quality is a corpus receipt, not a hope: name the source
  model in the extraction report (qwen3.8-flash self-distillation is
  capability-PROOF, not capability-CEILING).
- Corpus rows are LITERAL: expand.py scans row JSON for $-grid markers,
  and transcripts ABOUT the corpus carry live grid syntax inside tool
  outputs AND tool inputs (receipt 2026-11-28, three steps to truth:
  prepare-domain died "missing $ arrays"; defusing outputs-only left it
  dying — the survivors were inside edit/write ARGUMENTS, the same
  place secrets hid). The extractor deep-scrubs every string a row can
  contain, SELF-TESTS the defuser against expand's exact matcher at
  every start, and VERIFY-FAILS (exit 3) if any live marker survives
  the written file. Generated corpora must be expand-idempotent BY
  CHECK, not by hope.
- Tool NAME whitelist: transcripts carry teacher decoding damage
  (`ash`, `shll`, `tool_use`, `invalid`) — drop, never schema-ify;
  training hallucinated tool names INTO a small model is the tier-1
  failure (extractor receipt 2026-11-27: 19 such calls).

CO-TENANT PAIR MODE (one pod, two recipes)
- MEMORY-GATED, not free: full-CE legs peak ~21.3 GiB EACH at 8192
  (d90d9a — the old launch-bound "fills the idle SM" premise is dead,
  the pair OOMed both legs at step 0). Concurrent pair needs the 48 GB
  class; that class can be unsourceable in a volume's DC (d009dd: 8
  waves / 1800s, no instances) while 24 GB is plentiful — so
  pair_mode="sequential" chains legs one-at-a-time (PAIR_SEQ_MIN_VRAM
  28 — quiet-card 25.2/leg + headroom, c4f1ec): one run_id, one
  manifest, same gate, serialized wall-clock.
- One run_id, one manifest (file map), per-slug output trees + per-slug
  prepared dirs (shared prepared dir = HF fingerprint race). Gate
  requires BOTH trees: half-success fails HONESTLY.
- Never pair two sustained-memory-heavy legs (FFT vs big qlora): an OOM
  kills both models in one manifest. Proven-fit pilot pair: 0.8B-lora +
  4B-qlora.

SAFETY SPINE
- Corpora mounts read-only into RENTED pods: secret scrubbing runs at
  extraction, with an alarm rate that FAILS the build (exit 2). Secrets
  never reach the lane, the pod, or the product.
- Every terminal path terminates the pod; keep-alive only when bytes
  worth money sit on the instance (TrainingError keep_alive).
- Family registry (recipes/_families.yaml, 13al): targets proven false
  are REFUSED at submit_stage for free; re-asking needs new evidence.

QUANT & SERVING
- The train recipe returns NO quant: QLoRA's 4-bit base is training-time
  math, never a product. Artifacts are bf16 adapters; quants are STAGE
  children of a MERGED model (train -> merge -> awq|fp8), each its own
  run row + gate. One train run may fan out to many quant products.
- vLLM (2026 status, maintainer table): FP8+LoRA dynamic switching ✅
  but W8A8 kernels need Ada/Hopper (Ampere dead); AWQ+LoRA ✅ with the
  #50059 caveat — r=32 all-layer adapters over int4 W4A16 go weak/non-
  reproducible on some stacks. bnb-4bit base + adapter switching ❌ —
  never serve a training quant as a product.
- HOLDOUT LAW EXTENSION: adapter holdout NLL does NOT certify the
  quantized product. The QUANTIZED ENDPOINT benches before register
  flips traffic. Quantize-on-hybrid (qwen3.5 GDN) expects PARTIAL
  products — linears without kernels stay bf16; measure the delta.

GUIDANCE vs LAW (assumption audit, 2026-11-27)
- Recipes carry PRIORS, not ceilings: lora_r=32, alpha=64, lr=1e-4,
  epochs=2, adamw_bnb_8bit are tuned defaults that travel by copy —
  NOTHING enforces them; per-task tuning is expected (r scales with
  skill breadth, sequence_len is always task-measured, never tradition).
  Read recipe_report() for the per-knob truth before inventing laws.
- A REFUSAL exists only where money burned: qwen3.5 micro_batch>1
  (fla/cu_seqlens, 425e6c) and adapter-without-target-list (VLM trap,
  1a6ea5). Every refusal cites its run and names its bypass code —
  force_guards=["code"] proceeds knowingly, and the choice is recorded
  on the ledger row (guards spec field). No silent assumptions.
- Silent forcing is a bug: render_config forces val_set_size=0 (law —
  clash recorded even against overrides), logging_steps/save_total_limit
  (soft — recipe-declared value RECORDED in the row when different).
  The packaging bug survived months because the books could not see
  what actually ran; visibility first, refusal only for burns.

PIPELINE DEFAULTS (stage/budget audit, 2026-11-27 — read pipeline_report())
- The silent min_vram=10 stage floor is REMOVED: CPU-only kinds (onnx,
  int8) declare 0 (the floor was EXCLUDING their cheapest fits), and GPU
  kinds declare labeled PRIORS (merge/ablate/holdout 12, awq 16 — the
  4B pilots correct these numbers; DEFAULT_MIN_VRAM fallback is reported
  as an assumption in preflight, never hidden).
- Preflight must quote the SAME kill math as launch: max_runtime is
  SECONDS (/3600, the 425e6c units law) — the /60-vs-/3600 bug class is
  why preflight output is test-pinned against the launch path.
- Estimates name their basis: observed-median / static-prior /
  FALLBACK-30 (unknown kind = a guess the gate runs on — declare it in
  EST_MINUTES or see it in the report). Calibration-contamination law:
  obs samples expire with EST_VERSION, never deleted (cb059d).
- DEADMAN stale-warning threshold derives from QTRAIN_DEADMAN_GRACE_S
  (70% of grace), not a hardcoded 420 — knobs and their watchers cannot
  drift apart.
- HOLDOUT modulo (1-in-50) is a NAMED constant with a law note: changing
  it reshuffles every historical split — that is a HOLDOUT_LAW version
  bump + rebase (c3d7027), never a quiet edit.
- Money gates (QTRAIN_BUDGET/_MARGIN/_RESERVE/QTRAIN_REAP_GRACE) are all
  env knobs WITH defaults stated in pipeline_report — the aggregate gate
  refuses BEFORE launch, the soft kill acts during, the deadman covers
  watcher death. Three layers, one vocabulary. The gate number prices
  INTENT: for full train runs it is max(profile, ceiling x max_runtime)
  — a raised runtime cap is a declared worst case (658ab2 calibration:
  the 60-min profile priced a 104-hour job as $0.77); mini stays on the
  smoke profile (f44f27's other edge: over-pricing starves the cheap
  validation lane), and stages stay profile-kill-consistent.
- IMPORT-ORDER LAW (81d85e): budget snapshots its knobs at module
  import, so budget.py loads the .env ITSELF before reading — an
  operator's QTRAIN_BUDGET=20 in the file was invisible to a CLI that
  imported budget before calling load_dotenv(), and a legal $16 launch
  died as "QTRAIN_BUDGET $5.00". Env file visible at import everywhere;
  process env and knob_set writes still win (load is non-clobbering).
  Regression-pinned by a SUBPROCESS test — in-process can never prove
  an import-order property.
- Remote tuning has a surface: fleet_settings (read values + provenance)
  and knob_set (audited writes). Whitelist exhaustive; money ceilings
  and rate caps DOWNWARD-only over the API, safety floors UPWARD-only —
  a compromised surface can tighten the purse and raise the floors,
  never the reverse. Writes are process-lifetime; persistence is git's
  job (env file/infra, reviewed like code). Image pins and the holdout
  law are git-only by design.
- Idempotence (DUP-POD LAW): every train row carries work_key = sha of
  (dataset sha x rendered configs). Re-submitting identical work that
  already DONE — artifacts still on hand — returns prior_run and buys NO
  pod; the check itself is journaled (state 'unchanged'). retrain=True
  is the deliberate re-roll. A done row whose artifacts were GC'd is a
  receipt for nothing, so then a fresh run is the honest answer.
- Watcher death is a class, now with three machines (da62ed): the agent
  IDLES on boot-revival when a terminal manifest is already on the lane
  (RunPod REVIVES exited containers — re-running was the r2 billing
  loop); launches that arm a deadman without a kill endpoint journal
  'deadman_inert' instead of failing silently; and the janitor HEALS
  open rows past their pod deadline — harvest the lane's truth, else
  close the row and terminate the zombie it claims. A LANDED manifest
  heals IMMEDIATELY (terminal truth needs no deadline — a parked
  revival bills while we wait). An unrun janitor is
  folklore: bin/supervise carries the timer.
- ABANDONED IS NOT STALLED (7a3551: the watchdog SIGTERM'd a healthy
  F1 run at 2.25 s/it, step 1500/2485, because the CONTROLLER restarted
  — routine here). The deadman now fires only on evidence, all content-
  based: manifest on lane -> stop billing at once; job step advancing
  -> WAIT out the silence (the janitor early-heal closes it when the
  epoch lands); step frozen past DEADMAN_STALL_S (1800s) -> cancel +
  finalize, the r2 hung-pod shape. Killing live work is not a fail-safe.

- Recovery rides the CONTRACT (9ddeb5): relaunch reads the pair shape
  (configs[]) off the lane payload, so the VRAM floor applies on the
  recovery path too — a janitor-healed pair on single-leg thinking
  picked a 16GB card and re-burned the OOM; and a live pod matching the
  run-name suffix is ATTACHED, never double-booked (crash between
  pod-create and the ledger write leaves 'pending + no instance').

SEQUENCE LAW (smoke 1ffca0, pinned by the window guard)
- The WINDOW belongs to the DATA (rows + template render, including
  per-sample tools schemas). --mini trims ROWS and epochs — NEVER
  sequence_len: forcing 256 under ~4.6K-token agentic rows produced
  num_samples=0 and step-0 death for both pair legs. submit refuses a
  starved window (bypass code window_starved) BEFORE any pod launches.

MEMORY LAW (receipts da62ed + d90d9a + c4f1ec + 2a7b95)
- Full-materialization cross-entropy costs ~25.2 GiB PER LEG at the
  8192 window x 151,936 Qwen vocab — QUIET-CARD measurement (c4f1ec:
  17.62 in-use + 7.58 attempt on a 23.43 GiB Blackwell; the earlier
  21.3 was a collision-corrupted number). Consequences: the 24 GB class
  cannot hold ANY single leg at 8192; sequential pairs need the 32 GB
  class (floor 28); concurrent pairs need 48 — and d009dd showed the
  volume's DC may not source 48 AT ALL despite catalogs (DC alignment,
  not market absence: preflight later listed A40/A6000/L40S at $0.59+).
- The pinned axolotl has NO CE-optimization path, PROVEN BY TWO
  BEHAVIORAL PROBES: chunks_per_batch (d90d9a) and use_liger (2a7b95)
  both rode the config, left ZERO trace in the pod log, and the OOM
  allocation came back byte-identical at 7.58 GiB — silent drops, no
  error, no effect. Boot dumps also omit ACCEPTED keys
  (gradient_checkpointing lived yet never appears in serialization), so
  absence-from-dump is not schema truth — absence-plus-inert-behavior
  is. The machine: unknown_keys guard on the never-observed signature
  (bypassable, receipted — 2a7b95 BYPASSED it deliberately to run this
  very probe). v2 = dump the schema from the image itself (O4.3).
- The 'sample_packing & sdpa => 0.0 loss' warning is neutralized in
  this build by the sdpa_varlen cu_seqlens patch; attention stays sdpa.
"""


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


def row_provider(run_id: str) -> str:
    row = next((r for r in _led().list() if r["run_id"] == run_id), None)
    return (row or {}).get("provider") or "local"


@mcp.tool(title="Job Logs", annotations={"readOnlyHint": True})
def job_logs(run_id: str, tail: int = 100) -> dict:
    """Read the last N lines of a run's training log from local disk or the lane."""
    local = ROOT / "runs" / run_id / "run.log"
    raw = local.read_bytes() if local.is_file() else _lane_get(
        f"runs/{run_id}/run.log", row_provider(run_id))
    if raw is None:
        return {"error": "no run.log on disk or lane (still running on an "
                         "older image? heartbeat has progress meanwhile)"}
    lines = raw.decode(errors="replace").splitlines()
    return {"run_id": run_id, "lines": lines[-tail:]}


@mcp.tool(title="List Runs", annotations={"readOnlyHint": True})
def list_runs(limit: int = 20) -> dict:
    """List recent runs from the lane index, falling back to the local ledger."""
    try:
        from orchestrator import progress as prog
        rows = prog.read_index("runpod", limit=limit)
        if rows:
            return {"source": "lane_index", "runs": list(reversed(rows))}
    except Exception:                              # noqa: BLE001
        pass
    rows = _led().list()[-max(1, limit):]
    return {"source": "ledger", "runs": [_ledger_run_row(r) for r in rows]}


def _ledger_run_row(r: dict) -> dict:
    """Normalize one ledger row to the same rich shape the lane index emits
    (compare/history/lineage/spend need metadata, not just identity)."""
    try:
        spec = json.loads(r.get("spec_json") or "{}")
    except Exception:                                   # noqa: BLE001
        spec = {}
    created = float(r.get("created_at") or 0)
    updated = float(r.get("updated_at") or 0)
    state = str(r.get("state") or "")
    terminal = state in {"done", "failed", "error", "verified", "unchanged",
                          "cancelled", "canceled"}
    seconds = max(0, int(round(updated - created))) if terminal and updated > created else None
    price = r.get("price_hr")
    cost = None
    if terminal and seconds is not None and price:
        cost = round(float(price) * seconds / 3600.0, 4)
    elif r.get("est_cost") is not None and state in {"done", "verified"}:
        cost = round(float(r.get("est_cost") or 0), 4)
    row = {
        "run_id": r["run_id"], "status": state, "state": state,
        "kind": r.get("kind"), "provider": r.get("provider"),
        "instance_id": r.get("instance_id"),
        "artifact_uri": r.get("artifact_uri"), "error": r.get("error"),
        "ts": created, "started_at": created,
        "finished_at": updated if terminal else None,
        "seconds": seconds, "cost": cost,
        "est_cost": r.get("est_cost"), "price_hr": price,
    }
    for key, target in (("domain", "domain"), ("recipe", "recipe"),
                        ("base_model", "base_model"), ("from_run", "from_run"),
                        ("gpu", "gpu"), ("image", "image_tag"),
                        ("exit_code", "exit_code")):
        if spec.get(key) not in (None, ""):
            row[target] = spec[key]
    return row


@mcp.tool(title="List Pods", annotations={"readOnlyHint": True})
def list_pods(provider: str = "local") -> dict:
    """List live provider instances to audit capacity against list_runs."""
    return {"pods": [{"id": i.id, "status": i.status, "name": i.name,
                      "gpu": i.gpu_type, "price_hr": i.price_hr}
                     for i in get_provider(provider).list_instances()]}


@mcp.tool(title="Terminate Pod", annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
async def terminate_pod(instance_id: str, provider: str = "local",
                        ctx: Context = None) -> dict:
    """Force-terminate one provider instance for budget emergencies or orphan cleanup."""
    denied = await require_approval(
        ctx, tool="terminate_pod", kind="destructive",
        summary={"instance_id": instance_id, "provider": provider})
    if denied:
        return {"error": denied, "state": "approval_required"}
    return {"id": instance_id,
            "terminated": get_provider(provider).terminate(instance_id)}


@mcp.tool(title="Doctor", annotations={"readOnlyHint": True})
def doctor(provider: str = "local") -> dict:
    """Find orphan live pods with no ledger claim (billable leaks)."""
    live = {i.id: i for i in get_provider(provider).list_instances()}
    claimed = {r["instance_id"] for r in _led().list()
               if r["instance_id"]}
    orphans = [{"id": i, "gpu": p.gpu_type, "price_hr": p.price_hr}
               for i, p in live.items() if i not in claimed]
    return {"live_pods": len(live), "orphans": orphans}


@mcp.tool(title="Refresh Corpora", annotations={"readOnlyHint": False})
def refresh_corpora() -> dict:
    """Run git pull on the corpora checkout so the next submit sees new data."""
    d = os.environ.get("CORPORA_DIR", "")
    if not d or not (Path(d) / ".git").is_dir():
        return {"error": f"CORPORA_DIR={d!r} is not a git checkout"}
    r = subprocess.run(["git", "-C", d, "pull", "--ff-only"],
                       capture_output=True, text=True, timeout=120)
    return {"rc": r.returncode, "out": (r.stdout or r.stderr).strip()[:300]}


@mcp.tool(title="Reconcile", annotations={"readOnlyHint": False}, meta={"async": True})
def reconcile(run_id: str | None = None) -> dict:
    """Re-attach a crashed controller's watch to an open run and finish harvest and termination."""
    holder: dict = {}
    gate = threading.Event()

    def _bg() -> None:
        try:
            holder["result"] = dispatch.resume(run_id=run_id)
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
    """Boot hook: fleet restarts mid-job must not orphan runs. Any ledger
    row in an open state gets a watcher thread (harvest + terminate)."""
    try:
        rows = [r for r in _led().list() if r["state"] in dispatch.OPEN_STATES]
    except Exception:                                    # noqa: BLE001
        return 0
    for row in rows:
        threading.Thread(target=dispatch.resume,
                         kwargs={"run_id": row["run_id"]}, daemon=True,
                         name=f"resume-{row['run_id'][-6:]}").start()
        print(f"mcp-trainer: resumed watch for open run {row['run_id']} "
              f"(state={row['state']})", flush=True)
    return len(rows)


@mcp.tool(title="Run Progress", annotations={"readOnlyHint": True})
def run_progress(run_id: str) -> dict:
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
    """List recorded bench scores, optionally filtered by model, newest first."""
    return {"evals": _led().list_evals(model=model, limit=limit)}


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
    """Progress snapshot as a subscribable resource: clients may
    resources/subscribe and receive updated notifications when this
    server's watch loop emits them."""
    return json.dumps(progress.snapshot(run_id), default=str)


@mcp.tool(title="Reap Pods", annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
async def reap_pods(provider: str = "local", dry: bool = True,
                    ctx: Context = None) -> dict:
    """Terminate stray GPUs with no active task (dry-run by default; pass dry=False to reap)."""
    if not dry:
        denied = await require_approval(
            ctx, tool="reap_pods", kind="destructive",
            summary={"provider": provider, "dry": False})
        if denied:
            return {"error": denied, "state": "approval_required"}
    return dispatch.reap(provider, dry=dry)


@mcp.tool(title="Janitor Pass", annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
async def janitor_pass(provider: str = "local", dry: bool = True,
                       ctx: Context = None) -> dict:
    """Run one idempotent sweep to reap stray pods, relaunch stale runs, and heal open rows."""
    if not dry:
        denied = await require_approval(
            ctx, tool="janitor_pass", kind="destructive",
            summary={"provider": provider, "dry": False})
        if denied:
            return {"error": denied, "state": "approval_required"}
    return dispatch.janitor_once(provider, dry=dry)


@mcp.tool(title="Preflight Report", annotations={"readOnlyHint": True})
def preflight_report(kind: str = "train", provider: str = "local",
                     max_price_hr: float | None = None,
                     max_runtime: int = 3600,
                     pair: bool = False,
                     pair_mode: str = "concurrent") -> dict:
    """Estimate fit, cost, kill threshold, and budget verdicts without launching anything."""
    return dispatch.preflight(kind, provider=provider,
                              max_price_hr=max_price_hr,
                              max_runtime=max_runtime, pair=pair,
                              pair_mode=pair_mode)


@mcp.tool(title="Budget Report", annotations={"readOnlyHint": True})
def budget_report(provider: str = "local") -> dict:
    """Read live spend: balance, open projections, and observed per-kind runtimes."""
    from orchestrator import budget as bud
    led = _led()
    bal = None
    if provider == "runpod":
        try:
            bal = get_provider(provider).balance()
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
    """Rebuild the lane's runs index from local manifests, logs, and ledger records."""
    return progress.reindex(provider)


# ------------------------------------------------------- synthesis (FRAMEWORK §10)

_SYNTH = None
_SYNTH_JOBS: dict = {}


def _synth():
    """Lazy-load src/synth.py (the deterministic IR synthesis engine —
    zero LLM, every artifact oracle-gated before it lands)."""
    global _SYNTH
    if _SYNTH is None:
        import importlib.machinery
        import importlib.util
        path = ROOT / "src" / "synth.py"
        spec = importlib.util.spec_from_file_location(
            "synth", str(path),
            loader=importlib.machinery.SourceFileLoader("synth", str(path)))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SYNTH = mod
    return _SYNTH


def _synth_run(argv: list[str]) -> dict:
    """Drive synth.main() and return its JSON report (stdout contract)."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        _synth().main(argv)
    out = buf.getvalue().strip()
    try:
        return json.loads(out)
    except Exception:                                    # noqa: BLE001
        return {"raw": out[:2000]}


_DISTILL = None


def _distill():
    """Lazy-load corpora/tools/distill.py (teacher→student rejection
    sampling distillation, FRAMEWORK P9/P22/P23). Zero LLM-as-judge — the
    fleet bench-check grammar is the oracle."""
    global _DISTILL
    if _DISTILL is None:
        import importlib.machinery
        import importlib.util
        path = corpora_dir() / "tools" / "distill.py"
        spec = importlib.util.spec_from_file_location(
            "distill", str(path),
            loader=importlib.machinery.SourceFileLoader("distill", str(path)))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _DISTILL = mod
    return _DISTILL


def _distill_run(argv: list[str]) -> dict:
    """Drive distill.main() and return its JSON report (stdout contract)."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        _distill().main(argv)
    out = buf.getvalue().strip()
    try:
        return json.loads(out)
    except Exception:                                    # noqa: BLE001
        return {"raw": out[:2000]}


@mcp.tool(title="Synth Derive", annotations={"readOnlyHint": False}, meta={"async": True})
def synth_derive(codes: list[str] | None = None, systems: list[str] | None = None,
                 per_code: int = 4, limit: int = 0, background: bool = True,
                 out: str | None = None, tmp: str | None = None) -> dict:
    """Synthesize one-error IR mutants and DPO pairs; background by default, poll synth_status."""
    argv = ["derive", "--per-code", str(per_code), "--limit", str(limit)]
    if codes:
        argv += ["--codes", ",".join(codes)]
    if systems:
        argv += ["--systems", ",".join(systems)]
    if out:
        argv += ["--out", out]
    if tmp:
        argv += ["--tmp", tmp]
    if not background:
        return _synth_run(argv)
    job = f"synth-{int(time.time()) % 100000:05d}"

    def _bg() -> None:
        try:
            _SYNTH_JOBS[job] = {"state": "done", "stats": _synth_run(argv)}
        except Exception as e:                           # noqa: BLE001
            _SYNTH_JOBS[job] = {"state": "error", "error": str(e)[:400]}

    _SYNTH_JOBS[job] = {"state": "running", "argv": argv}
    threading.Thread(target=_bg, daemon=True, name=job).start()
    return {"job": job, "state": "running",
            "note": "poll synth_status(job)"}


@mcp.tool(title="Synth Abstain", annotations={"readOnlyHint": False})
def synth_abstain(per_code: int = 2, out: str | None = None) -> dict:
    """Generate refusal rows for facts a program can no longer derive (anti-hallucination)."""
    argv = ["abstain", "--per-code", str(per_code)]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Graph", annotations={"readOnlyHint": False})
def synth_graph(ttl_path: str, domain: str | None = None,
                max_facts: int = 50, out: str | None = None,
                decoys: int = 6, max_each: int = 6,
                dpo_out: str | None = None) -> dict:
    """Turn a TTL knowledge graph into oracle-gated QA, hop, and abstention templates."""
    if not Path(ttl_path).exists():
        return {"error": f"no such ttl path: {ttl_path}"}
    argv = ["graph", ttl_path, "--max-facts", str(max_facts),
            "--decoys", str(decoys), "--max-each", str(max_each)]
    if domain:
        argv += ["--domain", domain]
    if dpo_out:
        argv += ["--dpo-out", dpo_out]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Bench", annotations={"readOnlyHint": False})
def synth_bench(eval_dir: str, per: int = 40, out: str | None = None) -> dict:
    """Build an execution-graded bench from an eval dataset directory (never train data)."""
    argv = ["bench", "--dir", eval_dir, "--per", str(per)]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Fuse", annotations={"readOnlyHint": False})
def synth_fuse(ttl_path: str, domain: str = "construction",
               out: str | None = None, clusters: int = 24) -> dict:
    """Fuse multi-graph clause codes into one context and generate cross-document templates."""
    if not Path(ttl_path).exists():
        return {"error": f"no such ttl path: {ttl_path}"}
    argv = ["fuse", ttl_path, "--domain", domain,
            "--clusters", str(clusters)]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Audit", annotations={"readOnlyHint": True})
def synth_audit() -> dict:
    """Audit corpus health: task coverage, phrasing entropy, near-duplicates, derived inventory."""
    return _synth_run(["audit"])


@mcp.tool(title="Synth Manifest", annotations={"readOnlyHint": False})
def synth_manifest(out: str | None = None) -> dict:
    """Content-address derived templates and oracle digests, writing derived/manifest.json."""
    argv = ["manifest"]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Bundle", annotations={"readOnlyHint": False})
def synth_bundle(domain: str = "cognition", out: str | None = None,
                 forms: int = 1, distill_run: str | None = None) -> dict:
    """Expand derived templates into trainable corpora datasets with optional surface forms and distillation."""
    argv = ["bundle", "--domain", domain]
    if forms > 1:
        argv += ["--forms", str(forms)]
    if out:
        argv += ["--out", out]
    report = _synth_run(argv)
    if distill_run:
        d = Path(distill_run)
        manifest_path = d / "manifest.json"
        students_path = d / "students.jsonl"
        distill_info = {"run": distill_run, "found": False}
        if manifest_path.is_file():
            try:
                m = json.loads(manifest_path.read_text())
                distill_info.update({
                    "found": True,
                    "run_id": m.get("run_id"),
                    "corpus_id": m.get("corpus_id"),
                    "students": m.get("students"),
                    "preferences": m.get("preferences"),
                    "pass_rate": m.get("stats", {}).get("pass_rate"),
                    "gate": m.get("gate", {}).get("decision"),
                })
            except (ValueError, OSError):
                distill_info["error"] = f"unreadable manifest: {manifest_path}"
        n_students = 0
        if students_path.is_file():
            n_students = sum(1 for _ in students_path.open() if _.strip())
        distill_info["students_on_disk"] = n_students
        report["distill"] = distill_info
    return report


@mcp.tool(title="Synth Augment", annotations={"readOnlyHint": False})
def synth_augment(path: str, forms: int = 3, out: str | None = None) -> dict:
    """Add natural-English surface forms to an existing stamped bundle; reports per-file coverage."""
    argv = ["augment", path, "--forms", str(forms)]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Status", annotations={"readOnlyHint": True})
def synth_status(job: str) -> dict:
    """Read a background synth job's result, or list live jobs when job is empty."""
    if not job:
        return {"jobs": {k: v.get("state") for k, v in _SYNTH_JOBS.items()}}
    return {"job": job, **_SYNTH_JOBS.get(job, {"state": "unknown"})}


@mcp.tool(title="Synth Sample", annotations={"readOnlyHint": False})
def synth_sample(url: str, model: str = "kandi", k: int = 4, limit: int = 50,
                 task: str | None = None, dataset: str | None = None,
                 temperature: float = 0.8, max_tokens: int = 512,
                 ledger: str = "current") -> dict:
    """Sample and filter student completions from an OpenAI-compatible endpoint via the oracle."""
    return _synth_run(["sample", "--url", url, "--model", model,
                       "--k", str(k), "--limit", str(limit),
                       "--temperature", str(temperature),
                       "--max-tokens", str(max_tokens),
                       "--ledger", ledger]
                      + (["--task", task] if task else [])
                      + (["--dataset", dataset] if dataset else []))


@mcp.tool(title="Synth Replay", annotations={"readOnlyHint": False})
def synth_replay(ledger: str, out: str, s: int | None = 1,
                 family: str | None = None, trace: bool = False) -> dict:
    """Rebuild a dataset from a sampling ledger with no model calls; s=1 SFT, s=0 DPO."""
    argv = ["replay", "--ledger", ledger, "--out", out]
    if s is not None:
        argv += ["--s", str(s)]
    if family:
        argv += ["--family", family]
    if trace:
        argv += ["--trace"]
    return _synth_run(argv)


@mcp.tool(title="Synth Ledger Stats", annotations={"readOnlyHint": True})
def synth_ledger_stats(ledger: str, family: str | None = None) -> dict:
    """Report per-family pass/reject counts and trace coverage from a sampling ledger."""
    argv = ["ledger-stats", "--ledger", ledger]
    if family:
        argv += ["--family", family]
    return _synth_run(argv)


@mcp.tool(title="Synth Mix", annotations={"readOnlyHint": False})
def synth_mix(sources: str, name: str, rows: int = 4000, seed: int = 7) -> dict:
    """Merge prepared datasets into a seeded, content-addressed mix for regression experiments."""
    return _synth_run(["mix", "--sources", sources, "--rows", str(rows),
                       "--seed", str(seed), "--name", name])


@mcp.tool(title="Synth Grade", annotations={"readOnlyHint": False})
def synth_grade(path: str, out: str | None = None) -> dict:
    """Grade message rows against derived-template contracts to produce RLVR reward pairs."""
    argv = ["grade", path]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Distill", annotations={"readOnlyHint": False, "openWorldHint": True}, meta={"async": True})
def synth_distill(prompts: str, teacher_url: str, teacher_model: str,
                  teacher_key: str | None = None,
                  checks: str = "none", k: int = 8,
                  temperature: float = 0.8, max_tokens: int = 512,
                  seed: int = 7, min_pass_rate: float = 0.8,
                  out: str | None = None,
                  background: bool = False,
                  kd: bool = False,
                  kd_temperature: float = 1.0) -> dict:
    """Distill a teacher into student data via rejection sampling or KD; background polls synth_status."""
    argv = [prompts, "--teacher-url", teacher_url,
            "--teacher-model", teacher_model, "--k", str(k),
            "--temperature", str(temperature),
            "--max-tokens", str(max_tokens), "--seed", str(seed),
            "--min-pass-rate", str(min_pass_rate),
            "--checks", checks]
    if kd:
        argv += ["--kd", "--kd-temperature", str(kd_temperature)]
    if teacher_key:
        argv += ["--teacher-key", teacher_key]
    if out:
        argv += ["--out", out]
    if background:
        job = f"synth-distill-{int(time.time()) % 100000:05d}"

        def _bg() -> None:
            try:
                _SYNTH_JOBS[job] = {"state": "done",
                                    "stats": _distill_run(argv)}
            except Exception as e:                           # noqa: BLE001
                _SYNTH_JOBS[job] = {"state": "error",
                                    "error": str(e)[:400]}

        _SYNTH_JOBS[job] = {"state": "running", "argv": argv}
        threading.Thread(target=_bg, daemon=True, name=job).start()
        return {"job": job, "state": "running",
                "note": "poll synth_status(job)"}
    return _distill_run(argv)


@mcp.tool(title="Synth Gaps", annotations={"readOnlyHint": True})
def synth_gaps(bench_path: str) -> dict:
    """Propose targeted synthesis commands from failed bench questions."""
    return _synth_run(["gaps", "--bench", bench_path])


@mcp.tool(title="Synth Gbnf", annotations={"readOnlyHint": False})
def synth_gbnf(out: str | None = None) -> dict:
    """Emit the Graph IR GBNF grammar for llama.cpp or vLLM guided decoding."""
    return _synth_run(["gbnf", "--out", out] if out else ["gbnf"])


@mcp.tool(title="Synth Merge", annotations={"readOnlyHint": False})
def synth_merge(base: str, adapters: str, method: str = "ties",
                density: float = 0.5) -> dict:
    """Generate a mergekit config to combine persona, domain, and cognition adapters into one."""
    return _synth_run(["merge", "--base", base, "--adapters", adapters,
                       "--method", method, "--density", str(density)])


@mcp.tool(title="Synth Contrasts", annotations={"readOnlyHint": False})
def synth_contrasts(domain: str = "queer", behaviors: str | None = None,
                    limit: int = 400) -> dict:
    """Build labeled doing/not-doing contrast pairs for ablate and steering stages."""
    argv = ["contrasts", "--domain", domain, "--limit", str(limit)]
    if behaviors:
        argv += ["--behaviors", behaviors]
    return _synth_run(argv)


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


# ------------------------------------------------------------- prompts ---
# The on-ramp (2026-12-04): tools say WHAT, laws say WHAT NOT, prompts
# say HOW — ordered paths through the surface for each stage of an
# agent's life here, from "what even is this fleet" to running a full
# train->merge->bench->ship pipeline with receipts. They embed live
# state (ledger/budget/lane math — the skip_network flavor: prompts
# fetch often, pod censuses belong to the resource path) so orientation
# is never stale boilerplate.

@mcp.prompt(title="Orientation")
def orientation() -> str:
    """Orient to the fleet: map, live state, and first moves before any spend."""
    st = _live_state(skip_network=True)
    bud = st.get("budget", {})
    opens = st["runs"]["open"]
    return f"""\
You are looking at quadra's training control plane (mcp-trainer).

RIGHT NOW: cap $bud_total / open-projected $proj / lane $lane_gb of \
$lane_cap GB. Open runs: {len(opens)} \
({', '.join(o['run_id'][-6:] + ':' + o['state'] for o in opens) or 'none'}).

THE MAP:
- Tools do the work: list_recipes -> recipe_report -> preflight_report ->
  submit_training / submit_stage -> run_progress / job_status -> verify.
  Stages chain via from_run: train -> merge -> (awq|fp8) -> serve-bench.
- Resources are the truth to READ: trainer://laws (the operational law
  book — every rule cites the run that paid for it), trainer://state
  (money/jobs/pods/lane now), trainer://capacity (GPU classes + prices),
  trainer://budget, trainer://lane (storage pressure + stale map),
  trainer://runs/<id>/progress + /log, trainer://versions.
- Other prompts walk the lifecycle: plan_training, run_pipeline,
  status_report, troubleshooting.

NON-NEGOTIABLES before you touch anything:
1. Read trainer://laws in full. It is not documentation, it is the
   money-and-safety contract (deadman, holdout, pair memory, window law).
2. Nothing launches without a budget cap you chose deliberately
   (max_cost + max_runtime + max_price). Defaults derive from history;
   overriding them is allowed once you've READ pipeline_report.
3. Pilot mini=True (or dry=True) before ANY real spend. The dup-pod law
   makes unchanged re-submits $0 — pilot mistakes are cheap only if you
   pilot.
4. Results exist when they are ON DISK: artifacts + manifest + receipt.
   A running job's optimism is not a result; never narrate numbers
   before job_status says done and the bytes are harvested.
5. If your controller/session restarts mid-run, RE-ATTACH with the
   reconcile tool (it feeds the pod's deadman ping). Watching/reading
   state without reconcile STARVES the pod — a live job self-kills on
   silence (~600 s grace) and you pay for a corpse.

Tell me what you're trying to achieve (train a domain? stage a quant?
bench a model? clear a failure?) and I'll route you through the matching
prompt or tool chain.

LIVE STATE (ledger/budget/lane, no provider calls):
{json.dumps(st, indent=1, default=str)}\
""".replace("$bud_total", str(bud.get("cap_total"))) \
   .replace("$proj", str(bud.get("open_projected"))) \
   .replace("$lane_gb", str(st.get("lane", {}).get("used_gb"))) \
   .replace("$lane_cap", str(st.get("lane", {}).get("cap_gb")))


@mcp.prompt(title="Plan Training")
def plan_training(domain: str = "") -> str:
    """Plan a safe training run from recipe selection and guards through pilot and real submit."""
    return f"""\
Plan a training run on this fleet — one ladder, no skipping:

1. DATA EXISTS? corpora checkout = the authority (list_recipes shows
   what's trained-able{f' for {domain!r}' if domain else ''}). New corpus?
   KB lane: ingest_put -> ingest_status -> ingest_pull (ttl@h) ->
   synth_graph / synth_fuse -> synth_bench / synth_bundle ->
   prepare-domain via submit's expansion. The bundle's ROW CONTRACT
   (stamped id+bucket, family floors) is KB-LANE 11 — unstamped corpora
   fall back to legacy uniform slicing silently; stamp when you can.
2. CONFIG IS HONEST? recipe_report(recipe[, pair, overrides]) — reads
   the resolved config, which knobs are priors vs burned refusals, and
   the exact bypass codes. Then families(base_model) for serving targets.
3. WHAT WOULD IT COST? preflight_report(kind="train") — fitting cards,
   price, kill thresholds, budget gate, estimate BASIS (observed-median /
   static-prior / FALLBACK-30). The estimate must name its basis; if
   it says FALLBACK-30 for your kind you are guessing — pilot anyway
   (mini) and let budget_report observe.
4. CHECK THE MONEY + LANE first: trainer://budget (balance vs cap —
   concurrent caps gate BEFORE launch) and trainer://lane (pressure gate
   refuses when free < headroom; the lane also carries other lanes'
   bytes — prune with lane_hygiene or CLI `qtrain space --apply`).
5. PILOT: submit_training(mini=True, dry=True) reads the exact payload
   without billing; then mini=True for real — it validates data shape +
   template rendering ($0.20-$1.50 class). A tool-calling domain must
   show template tool-call TOKENS in the preprocess debug before any
   real run (the prose-ABOUT-tools failure class, in the laws).
6. SHIP THE REAL RUN with deliberate caps: submit_training(mini=False,
   max_runtime=<measured x 2>, max_cost, subset? ). subset=N is the
   cheap slice anchor (stable hash-rank + family floors). Record the
   run_id.
7. TEND IT: run_progress polls cheap; wait_for_events long-polls. If
   THIS process restarts, reconcile the run (see troubleshooting).
8. PROVE IT: verify(run_id) cross-checks pod-attested bytes vs ledger
   vs corpora; trend(domain) reads holdout NLL by SPLIT SHA (cross-sha
   comparison is refused by law, not averaged); eval_history for bench
   scores.

Laws that bite at this stage: holdout (val_set_size forced 0 — eval is
post-train, served-bytes), Qwen3.5 lora_target/micro_batch, pair-mode
memory floors (concurrent 48 GB / sequential 28 — sequential is the
mode that ships), window belongs to data (mini never trims sequence_len)."""


@mcp.prompt(title="Run Pipeline")
def run_pipeline(from_run: str = "", domain: str = "") -> str:
    """Walk the train, merge, quantize, bench, and ship pipeline with gates and cost guidance."""
    ctx = f"source run: {from_run}" if from_run else \
          "no source run yet — start at plan_training"
    return f"""\
Pipeline doctrine ({ctx}{f', domain {domain}' if domain else ''}):

The chain is STAGES, each its own ledger row + budget gate, chained by
from_run. Quants are children of the MERGED model, never of a train run
(QLoRA's 4-bit base is training math, not a product).

train -> merge: submit_stage("merge", from_run=<train>) — needs the base
model (auto-resolves from the train row's recipe; pass --base only to
override). Measured: ~$0.05 on 24 GB, minutes. manifest problems must
be [] before downstream trust.
merge -> (awq|fp8): submit_stage("awq", <merge>, ...) calibrates on the
source lineage's dataset (the lineage trace is why leg/from_run exist);
fp8 similar, kernels need Ada/Hopper (families() is the registry).
any -> bench: submit_stage("serve-bench", <train-or-merge>) boots ONE
vLLM pod serving base + the LoRA side-by-side, grades 227 (or your
synth_bench file) exec questions with the CLOSED-WORLD fixture that
minted the golds — adapter AND base score on identical bytes, same
engine, same messages shape as training rows. Measured shape:
RTX PRO 4000 Blackwell $0.57/hr, ~72 min wall incl ~4.6 min boot,
--max-cost 1.50 --max-price 0.60. Card-clean McNemar pairs require the
SAME card CLASS on BOTH sides of a comparison (receipts record the gpu).
The bench config swaps via QTRAIN_BENCH_PATH (typo = loud refusal, and
the staged bench.json sha lands in the row's inputs — verify it).
bench -> register: only the QUANTIZED/SERVED product benches before
traffic flips (adapter holdout NLL does NOT certify a quant). Register
via qtrain register / the models tooling with digests, pin the family.
register -> ship: artifacts land on the lane + local mirror; evidence:
evidence_audit() HEADs every artifact-claiming row (ok / RESTORE-FIRST =
lane lost but local mirror alive, restore NOW / missing = the (ay)
class — no claim may depend on it). The fleet consumer reads through
rmcp-models (catalog entry at the deploy digest; licensed-provenance
weights = egress fleet-only).

Orchestration rules for a long session:
- One verb owns the watch per run (submit/stage/reconcile). Two watchers
  court the corpse; a viewer (watch/status) WITHOUT a feeder starves the
  live one. After a restart: reconcile. Always.
- Harvest = disk: runs/<id>/artifacts.tar.gz + manifest.json + ledger
  state done, sha-matched. Numbers come from the extracted artifact.
- Receipts per hop: the compare/serve JSONs are the memory; keep them
  in corpora provenance with the yardstick sha + card + cost (the v3
  night's pattern: serve-<run>.json raw + compare-*.json with McNemar
  math + per-family tables + lineage).
- Failure classes you WILL meet (see troubleshooting): lane-pressure,
  artifact-preflight, budget gate, deadman starvation, finalize_error,
  dup-pod unchanged (a $0 answer, not a bug)."""


@mcp.prompt(title="Status Report")
def status_report() -> str:
    """Interpret live fleet state across ledger, heartbeat, and manifest truth layers."""
    st = _live_state(skip_network=True)
    return f"""\
Live state (ledger/budget/lane):
{json.dumps(st, indent=1, default=str)}

The three truth layers, in rising authority:
1. LEDGER (list_runs / job_status): the controller's book. States:
   pending -> provisioning -> running -> done|failed|killed. A row can
   be stale (watcher died); the ledger alone never declares success
   alone.
2. HEARTBEAT (runs/<id>/status.json + progress.jsonl on the lane):
   in-pod truth while running — step/loss/cost ticks. progress.jsonl is
   the trail; cost there is live billed-dollars.
3. MANIFEST (runs/<id>/manifest.json, written LAST): terminal truth —
   artifact sha256s, training exit, problems[]. No manifest = no
   completion, whatever the pod says. job_status shows it when landed.

Reading state like an operator:
- provisioning for 15-30 min can be NORMAL (pip installs inside the
  pod image lane, queue waits); check the lane marks (payload.json +
  ping + progress.jsonl appearing) before panic. A run with ZERO lane
  objects and a fresh row = staging-side problem; objects but no ticks
  = pod-side.
- A FROZEN cost column or a step that stops advancing while the ledger
  still says running = the corpse tells (finalize died / pod gone);
  the janitor heals open rows past their pod deadline, but reconcile
  is the fast path.
- budget_report's open_projected vs balance: the gate refuses BEFORE
  launch when projection+reserve can't cover; soft-kill watches during.
- Lane pressure lives in trainer://lane (used/cap/headroom + stale
  verdicts). The pre-pod gate refuses when free < headroom; the probe
  refuses hard-full. Both name the fix.
- "done" is: manifest on lane + artifacts harvested + sha verified +
  row terminal. Anything earlier is optimism (see the laws' receipts
  section — and tonight's standing lesson: never narrate numbers
  before the bytes)."""


@mcp.prompt(title="Troubleshooting")
def troubleshooting(run_id: str = "") -> str:
    """Diagnose common refusal and failure classes with their named fixes."""
    live = ""
    if run_id:
        try:
            live = "\nLIVE for that run:\n" + json.dumps(job_status(run_id),
                                                          indent=1,
                                                          default=str)
        except Exception as e:                            # noqa: BLE001
            live = f"\n(job_status unreachable: {e})"
    return f"""\
Refusal / failure taxonomy — each row: signature -> meaning -> fix.
{live or ''}
- refused:"lane-quota" (pre-pod): volume write probe failed — lane is
  FULL. Fix: lane_hygiene tool or `qtrain space --apply`, or grow the
  volume, then resubmit.
- refused:"lane-pressure": fits NOW but not the run's artifacts at the
  END (free < QTRAIN_LANE_HEADROOM_GB). Fix: same prune, or
  QTRAIN_VOLUME_GB is stale vs the dashboard — the refusal quotes the
  declared cap.
- refused:"artifact-preflight": the stage's from-run artifacts.tar.gz is
  not on the lane. Booting a pod to fetch nothing = the full-runtime
  burn (07bea4). Fix: point from_run at a run whose bytes exist
  (evidence_audit shows the class), or rebuild the hop.
- refused: config-guard / "window_starved" / batch>1 on qwen3.5: burned
  footguns, each cites its run. Fix the config, or proceed KNOWINGLY:
  force_guards=["<code>"] records the bypass on the row.
- refused: budget gate (estimate vs balance-reserve): waiting beats
  overbuying. Fix: cheaper card class (preflight lists fits), shorter
  max_runtime, or top up.
- status "unchanged" + prior_run: the DUP-POD law — identical
  dataset-sha x configs already DONE with artifacts on hand. That is a
  $0 SUCCESS, not a bug. retrain=True to re-roll deliberately.
- watch verb after a restart: qtrain watch (and read-only polling) never
  writes runs/<id>/ping; the pod's deadman self-kills healthy work ~600
  s into silence. The re-attach verb is reconcile (feeds the ping).
  Symptom of the mistake: fresh progress then nothing; frozen cost.
- manifest missing but row terminal/failed: read runs/<id>/status.json
  — a finalize_error stamp means the agent DIED POST-work (the disk/
  upload class, e0ecdf), not that training failed. The work may be
  resumable from the lane; the fast-fail watch raises one tick after the
  stamp.
- EDQUOT / 403 on any lane write: the RunPod volume is quota-full (S3
  face) — NOT the workstation's disk. Prune the lane.
- pod "running" but nothing on the lane + no ping: pre-agent death
  (image/boot failure). logs on the provider; the row will time out at
  max_runtime — reconcile or janitor closes it.
- OOM at step 0 (pair): memory is the constraint — concurrent pair
  needs 48 GB, sequential 28+ (micro_batch 1 is a kernel law too).
  pair_mode="sequential" is the mode that ships.
- revived pod re-billing after a restart: RunPod revives exited
  containers; the agent IDLES when a terminal manifest is on the lane,
  and the deadman route ends in a real kill (r2 law: exit != stop).
  If in doubt: doctor() finds orphans, reap_pods (dry first) reaps them.
- result looks impossible (base scores 0 while you expect 30%?): check
  the SCORER's view of the bytes before blaming the model — tonight's
  1/227 was a grammar-shape collapse, and yardstick/gold mismatches
  announce themselves as silence. Read the rows, not the headline."""


@mcp.prompt(title="Diagnose Dataset")
def diagnose_dataset(domain: str = "", recipe: str = "") -> str:
    """Terse pre-training dataset audit: loss-mask verdict, trainable share, shape counts, next action."""
    return f"""\
Before any training submit ({domain or 'domain?'}{', recipe ' + recipe if recipe else ''}):
1. Call dataset_metrics(domain="{domain}", recipe="{recipe or ''}").
2. GO only if loss_mask.verdict == "ok", context_as_target_rows == 0,
   assistant_turns per row is 1, and estimate.trainable_share_pct is low
   (answer-only user-shape ≈ 3-15%; assistant-context ≈ 85-95% = REFUSE).
3. If verdict is context_as_target: do NOT submit or bypass the guard.
   Repackage rows user-shape [user(ctx + blank line + question),
   assistant(gold)] with tools/build_coach_corpus.py, rebuild, rerun
   dataset_metrics.
4. Then recipe_report -> preflight_report -> submit_training(dry=True)
   -> submit_training(mini=True) -> real run.
Exact tokens/trainable appears only after launch: call training_metrics(run_id)."""


@mcp.prompt(title="Diagnose Run")
def diagnose_run(run_id: str = "") -> str:
    """Terse run triage: tokens/trainable share, loss/grad, stuck step, exact next tool."""
    return f"""\
Triage run {run_id or '<run_id>'} in this order:
1. job_status(run_id) + training_metrics(run_id).
2. If tokens.trainable_share_pct >= 50: code context_as_target_suspected —
   context is being supervised (20261229: 89% => exec 5/50). Stop spending;
   rebuild user-shape dataset, then retrain.
   If <= 20: answer-only mask likely — keep going.
3. Check loss/grad_norm: non_finite_loss or repeated last_gt_2x_min -> stop
   and read job_logs; no verbose guessing.
4. Step frozen with ping stale -> reconcile(run_id); manifest missing on a
   terminal row -> job_logs(run_id) (finalize error, not training failure).
5. Done only when job_status.state == "done" and manifest.status == "succeeded".
Never narrate loss/quality from heartbeat alone."""


@mcp.prompt(title="Diagnose Pod")
def diagnose_pod(pod: str = "", namespace: str = "quadra") -> str:
    """Terse stuck-pod triage: phase/waiting/hostPath/events and remediation."""
    return f"""\
Stuck pod triage ({namespace}/{pod or 'all non-Running'}):
1. Call pod_diagnose(pod="{pod}", namespace="{namespace}").
2. ContainerCreating/Pending > 5 min is broken, not slow. Read waiting.reason
   and events:
   - FailedMount / hostPath missing on node -> fix scheduler nodeSelector or
     volume path; delete the stuck pod; do not wait hours.
   - ImagePullBackOff/ErrImagePull -> check image digest + pull secret.
   - CrashLoopBackOff -> read previous container logs before restarting.
   - Pending with cannot allocate claims -> free the DRA/GPU claim or scale
     down the holder.
3. If events are RBAC-forbidden, report that missing capability instead of
   guessing; use kubectl describe pod from a client with access.
4. Remediate: apply manifest fix -> delete/recreate pod -> verify Ready 1/1.
Report the evidence line (reason/message) for any fix."""


# ------------------------------------------------------------------ serve


def build_app():
    app = mcp.http_app(path="/mcp")
    # gate ALWAYS wraps: refuse-all is the safe default without a token
    app.add_middleware(BearerGate)
    return app


# ---------------------------------------------------------------------------
# POD-STOP KILL ROUTE (deadman cost guard; SPEC 13an + r2 postmortem).
# RunPod's CreatePodRequest has NO restartPolicy (OpenAPI-verified): an
# exited container is REVIVED, so a deadman fire must end in a real pod
# kill. The pod may not hold the scoped RunPod key (it lives HERE), so
# dispatch hands each pod a per-run capability token:
#     token = sha256(f"{run_id}|{MCP_TRAINER_TOKEN}")[:32]
# Possibility of killing = knowledge of token + global secret; the token
# binds to exactly one run (run_id is enumerable, NOT a credential; the
# secret never leaves the orchestrator/server envs). BearerGate lets the
# /pod-stop/ prefix reach THIS handler, which authenticates fail-closed:
# no MCP_TRAINER_TOKEN set -> every call 401s (refuse-all chassis law).
# Cross-controller honest: the server ledger is pod-local, so the kill
# resolves by POD NAME prefix (trainer-<run8>-*, the same convention
# doctor resolves by suffix) — a workstation-launched run is killable
# without its row existing in this ledger.

import hashlib as _hashlib
import hmac as _hmac

from starlette.responses import JSONResponse as _JSONResponse

# SINGLE SOURCE: dispatch owns the per-run kill-token derivation
# (workstation mints via _pod_stop_env, this route verifies) — drift
# between mint and check silently disarms the deadman kill, which is
# exactly the r2 failure mode this route exists to end.
pod_stop_token = dispatch.pod_stop_token


async def _pod_stop(request):
    run_id = (request.path_params.get("run_id") or "").strip()
    if len(run_id) < 15:                     # 20261127-150613-d2886a shape
        return _JSONResponse({"error": "bad run id"}, status_code=400)
    got = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    want = pod_stop_token(run_id)
    if not want or not _hmac.compare_digest(got or "", want):
        return _JSONResponse({"error": "unauthorized"}, status_code=401)
    # ledger is corroboration only (pod-local DB — a workstation-
    # launched row may not exist here at all; the TOKEN is the claim)
    row = next((r for r in _led().list() if r["run_id"] == run_id), None)
    if row is not None and row["state"] not in dispatch.OPEN_STATES \
            and not row.get("instance_id"):
        return _JSONResponse({"stopped": None,
                              "note": f"already terminal ({row['state']})"})
    provider = (row or {}).get("provider") or "local"
    # _pod_name contract (SPEC 14b): names END with run_id[-8:] (kind
    # prefix + hint before it) — reap/doctor map by that tail, so this
    # route must too. startswith on run_id[:8] matches NOTHING.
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


mcp.custom_route("/pod-stop/{run_id}", methods=["POST"])(_pod_stop)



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
