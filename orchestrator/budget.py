"""Normalized budgeting (SPEC §13q) — one vocabulary, three gates.

Hard vs soft, stated honestly:
  HARD floor   provider prepaid balance — you cannot spend past what the
               account holds (RunPod refuses). Checked pre-launch with a
               reserve, best-effort (scoped keys may not expose it).
  SOFT kill    existing _watch threshold: wallclock x rate crosses
               max_cost -> terminate + failed. Reactive backstop.
  PREDICTIVE   THE normalized piece: every job class knows its estimated
               minutes; estimate = rate x est_minutes x MARGIN. The kill
               threshold defaults to the estimate (never a magic number),
               and the aggregate gate refuses to start a job whose
               estimate would put all concurrent open estimates over
               QTRAIN_BUDGET.

Right-sizing (also here, not in the ladder): the RATE CEILING is the
statement "a 360M job must not burn a $7.99/hr B200 even when it's the
only thing in stock — waiting is cheaper than overbuying". Margin of
error = MARGIN (default 1.5x estimate), nothing more.
"""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

from .config import ROOT, load_dotenv

# IMPORT-ORDER LAW (81d85e): module import snapshots these numbers, so
# the env file must be loaded BEFORE any of them are read — the CLI
# imports budget at module top and calls load_dotenv() later in main(),
# which silently ran the operator's raise from .env past a frozen
# default (gate said $5.00 while .env said 20). load_dotenv does not
# clobber existing env, so process env (knob_set writes, systemd
# Environment=) still wins over the file. Idempotent: callers that
# load first pay nothing.
load_dotenv()

MARGIN = float(os.environ.get("QTRAIN_BUDGET_MARGIN", "1.5"))
TOTAL = float(os.environ.get("QTRAIN_BUDGET", "5.0"))       # concurrent est.
RESERVE = float(os.environ.get("QTRAIN_RESERVE", "2.0"))    # balance floor

# merge: 12 was calibrated against the NO-OP era (c7cde2 forensics: the
# peft merge moved zero bytes and finished in 9 min). A real merge
# downloads base, applies ~186 fp32 deltas, saves+uploads ~1.5GB: 45.
# awq: raised 25 -> 45 as a deliberately generous PRIOR for the real
# pipeline (base download + 256-sample calibration forwards + W4A16
# quant + ~0.5GB publish). RETRACTION, owned: a38256b justified 45 with
# "24/24 layers @ 88.7s/it = 35.5min MEASURED" from 7060c3's run.log —
# that log was NEVER recoverable: the pod died ~15s in at tokenizer
# load (postproc transformers predates qwen3.5 — the 45efe0 class, now
# pinned by moving awq to the trainer image), and the volume-full lane
# blocked even its run.log upload (only a 0-byte .part exists). The obs
# tail cannot self-correct either (all pre-stamp small-model samples,
# v2-retired). 45 is a labeled prior; the first trainer-image pilot
# replaces it with the real observation (median takes over at >=2).
EST_MINUTES = {"merge": 45, "onnx": 20, "int8": 8, "awq": 45,
               # holdout: was riding the 30-min UNKNOWN-KIND fallback
               # (ad4662 post-mortem: a $0.24/hr Ada would cap-murder a
               # real holdout at 45min, and the 5400s stage default
               # killed it at exactly step 426/426 — both ceilings
               # sized against fiction, not work). 45 = MEASURED-ish
               # for the 0.8B era (f24218 reached row 400/407 in ~23
               # min on Ada; bfa979 full pair incl. boot+publish ~55
               # min on Blackwell). 4B legs on slow cards need explicit
               # --max-runtime/--max-cost at submit until the
               # per-kind table grows family scaling (known TODO).
               "holdout": 45,
               # serve-bench-exec (2026-12-02): the exec-A/B profile —
               # pip+boot+download+2×227 temp-0 chats. MEASURED: 996ed2
               # 66.1 min (PRO-4000), 97ce14 61.9 min (Ada). NOT the
               # probe-era "serve-bench" ~10 min median: sizing the
               # kill threshold on that cap-murdered 9a0e10 mid-run.
               "serve-bench-exec": 65,
               # serve-bench: pip-of-vllm + engine boot dominate; 45
               # PRIOR per the awq lesson (generous, then calibrate).
               "serve-bench": 45,
               "train": 60, "smoke": 10}

# CALIBRATION-CONTAMINATION LAW, as code (cb059d: no-op-era merge medians
# caps-killed the first REAL merge; the documented fix — "MUST delete the
# obs tail" — was folklore one forgetful day from recurring). Every obs
# sample is stamped with the EST table's profile version; bump
# EST_VERSION whenever a kind's work profile changes and old samples
# AUTO-RETIRE from estimation. Nothing is deleted: the file keeps every
# number as evidence; only TRUST expires with the profile.
EST_VERSION = 2      # v1: peft-era merges; v2: real delta merges (13ao)

# states that can actually BURN money (ledger row exists, pod may be up).
# 'verified' is deliberately absent: it marks DRY runs — staged, never
# launched, $0 — which must not haunt the aggregate gate.
BILLED = ("pending", "provisioning", "running", "uploading")

# self-calibration: observed wall-clock per kind, kept as a rolling tail of
# the last samples; the median replaces the static EST_MINUTES guess once
# real data exists (observations from live runs beat folklore). Stage
# kinds only: train duration is a property of the user's recipe, not a
# job-class default, and must not be polluted by mini validations.
OBS_FILE = Path(os.environ.get("QTRAIN_BUDGET_OBS",
                               str(ROOT / "state" / "budget_obs.json")))
OBS_KINDS = ("merge", "onnx", "int8", "awq", "serve-bench",
             # serve-bench-exec joins its own key (f580c6 forensics):
             # the exec-A/B shape SUCCEEDS under kind serve-bench-exec
             # (result.get("kind") feeds record_observed), and its
             # measured 41c921 = 83.1 min was silently dropped because
             # the key was unknown — while the legacy serve-bench key
             # poisoned the median with Nov probe-era shapes (7.5-10.5
             # min, untrusted-marked v:0). Work-shape classes self-
             # calibrate separately or the profile lies.
             "serve-bench-exec")


def _obs():
    try:
        return json.loads(OBS_FILE.read_text())
    except (OSError, ValueError):
        return {}


def record_observed(kind: str, minutes: float) -> None:
    if kind not in OBS_KINDS or not (0.2 <= minutes <= 720):
        return                                   # outliers: boot ghosts
    data = _obs()
    tail = (data.get(kind) or [])[-9:] + [{"min": round(minutes, 2),
                                           "v": EST_VERSION}]
    data[kind] = tail
    try:
        OBS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = OBS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, OBS_FILE)
    except OSError:
        pass


def obs_minutes(kind: str) -> list[float]:
    """Minutes of the TRUSTED samples only: entries stamped with the
    current EST_VERSION. Bare floats (pre-stamp format) carry an unknown
    work profile — untrusted by law, ignored, but kept in the file as
    evidence."""
    return [e["min"] for e in (_obs().get(kind) or [])
            if isinstance(e, dict) and e.get("v") == EST_VERSION]


def est_minutes(kind: str):
    obs = obs_minutes(kind)
    if len(obs) >= 2:
        return statistics.median(obs)
    return EST_MINUTES.get(kind, 30)


def est_basis(kind: str) -> dict:
    """WHICH number backs the estimate — 'observed median' vs 'static
    prior' vs 'unknown-kind fallback 30'. Surfaced by preflight so a
    calibration guess is never mistaken for a measurement."""
    obs = obs_minutes(kind)
    if len(obs) >= 2:
        return {"kind": kind, "basis": "observed-median", "minutes":
                round(statistics.median(obs), 1), "samples": len(obs)}
    if kind in EST_MINUTES:
        return {"kind": kind, "basis": "static-prior",
                "minutes": EST_MINUTES[kind], "samples": len(obs)}
    return {"kind": kind, "basis": "FALLBACK-30 (kind unknown to "
            "EST_MINUTES — declare it or the gate runs on a guess)",
            "minutes": 30, "samples": 0}


def estimate(price_hr: float, kind: str) -> float:
    """Predicted all-in dollars with bounded margin."""
    return price_hr * est_minutes(kind) / 60 * MARGIN


def fits(offers, min_vram: int, ceiling_hr: float):
    """Right GPU = cheapest offer that FITS: vram floor + rate ceiling.
    Returns (fit_offers, best_price_seen) — fit sorted by price."""
    ok = sorted((o for o in offers
                 if o.vram_gb >= min_vram and o.price_hr <= ceiling_hr),
                key=lambda o: o.price_hr)
    pool = [o for o in offers if o.vram_gb >= min_vram]
    best = min((o.price_hr for o in pool), default=None)
    return ok, best


def worst_case(price_hr: float, max_runtime_s: float) -> float:
    """Most a run CAN spend: the runtime kill cap is a hard money
    ceiling (price x seconds/3600 — same arithmetic as the launch kill
    threshold, 425e6c units law). The aggregate gate must never price a
    run below its own cap: 658ab2 calibration showed the static 'train'
    profile (60 min) describing a $0.77 job while max_runtime=104h made
    it a $75 decision. max(profile, worst_case) = never optimistic."""
    return price_hr * max_runtime_s / 3600.0


def aggregate_gate(open_ests, est: float, total: float | None = None) -> str | None:
    """None = allowed; else the refusal reason. open_ests = the stored
    est_cost of every already-BILLED run (exact sum, not a count proxy)."""
    cap = total if total is not None else TOTAL
    projected = sum(open_ests) + est
    if projected > cap:
        return (f"aggregate budget: {len(open_ests)} open run(s) at "
                f"${sum(open_ests):.2f} + this ${est:.2f} -> projected "
                f"${projected:.2f} > QTRAIN_BUDGET ${cap:.2f}; raise the "
                "env or wait out open runs")
    return None


def balance_gate(balance: float | None, est: float) -> str | None:
    if balance is None:
        return None                        # provider won't tell us; prepaid
    if balance - RESERVE < est:            # hard floor is still the account
        return (f"balance ${balance:.2f} minus reserve ${RESERVE:.2f} < "
                f"estimate ${est:.2f}")
    return None
