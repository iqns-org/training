"""Pipeline defaults report and read-only preflight decision report.

Extracted from orchestrator/dispatch.py. Dependencies are injected by the
dispatch wrappers so existing monkeypatch seams (ROOT/get_provider/storage)
keep working.
"""
from __future__ import annotations

import os

from . import budget as _budget, storage as _storage
from .config import ROOT
from .ledger import Ledger
from .models import ProviderError
from .providers import get_provider
from .stage_specs import (DEFAULT_MIN_VRAM, HOLDOUT_LAW, STAGE_SPECS, budget_kind)

MINI_LINES = 48
_default_min_vram = DEFAULT_MIN_VRAM
PAIR_MIN_VRAM = 48
PAIR_SEQ_MIN_VRAM = 28

# PIPELINE DEFAULTS REPORT (assumption audit leg 2, 2026-11-27): the
# stage/budget/hygiene side of the guidance-vs-law doctrine. ONE function
# object serves the MCP tool and the CLI `defaults` command — mint/check
# drift is the r2 lesson, applied to REPORTING too.
def pipeline_report(kind: str | None = None, *, stage_specs=None, budget_mod=None,
                    holdout_law=HOLDOUT_LAW, mini_lines=MINI_LINES) -> dict:
    """Every DEFAULT the stage/budget machinery applies: per-stage
    contracts (gate files, DECLARED min_vram with PRIOR labels,
    ceilings), estimate basis (observed vs static-prior vs fallback-30),
    env knobs, and the law notes (deadman re-arm, holdout modulo). The
    silent min_vram=10 this replaced EXCLUDED cheap cards for CPU-only
    kinds and was never validated for 4B — defaults must be declared,
    labeled, and visible, never assumed."""
    stage_specs = stage_specs if stage_specs is not None else STAGE_SPECS
    budget = budget_mod if budget_mod is not None else _budget
    specs = {}
    for k, spec in stage_specs.items():
        if kind and k != kind:
            continue
        specs[k] = {"gate_required": spec["required"],
                    "min_vram": spec.get("min_vram", _default_min_vram),
                    "min_vram_declared": "min_vram" in spec,
                    "max_price_hr": spec.get("max_price_hr"),
                    "gpu": bool(spec.get("gpu")),
                    "needs_base": bool(spec.get("needs_base")),
                    "needs_dataset": bool(spec.get("needs_dataset")),
                    "image": spec.get("image", "postproc(-gpu)"),
                    "est": budget.est_basis(k)}
    return {
        "stages": specs,
        "train": {"default_max_runtime_s": 3600, "mini_lines": mini_lines,
                  "est": budget.est_basis("train"),
                  "rate_ceiling": float(os.environ.get("QTRAIN_MAX_PRICE_HR",
                                                       "1.50")),
                  "presign_hours": 48},
        "budget": {"margin": budget.MARGIN, "total": budget.TOTAL,
                   "reserve": budget.RESERVE,
                   "knobs": ["QTRAIN_BUDGET", "QTRAIN_BUDGET_MARGIN",
                             "QTRAIN_RESERVE", "QTRAIN_MAX_PRICE_HR",
                             "QTRAIN_DEADMAN_GRACE_S", "QTRAIN_REAP_GRACE"]},
        "deadman": {"grace_s": float(os.environ.get("QTRAIN_DEADMAN_GRACE_S",
                                                    "600")),
                    "law": "13an; re-armed 86d5e9a; wiring test-pinned"},
        "holdout": {"modulo": 50, "law_version": holdout_law,
                    "law": "v2 template-keyed (13am); changing the modulo "
                           "RESHUFFLES historical splits — cut a law "
                           "version, never a quiet edit (c3d7027)"},
        "assumption_doctrine": "defaults are labeled PRIOR or cited; "
                               "silent forcing is a bug; refusals need "
                               "burned evidence + bypass codes",
    }


def preflight(kind: str = "train", *, provider: str = "local",
              max_price_hr: float | None = None,
              max_runtime: int = 3600, pair: bool = False,
              pair_mode: str = "concurrent", root=None, get_provider_fn=None,
              storage_mod=None, budget_mod=None, stage_specs=None,
              pair_min_vram=None, pair_seq_min_vram=None, budget_kind_fn=None) -> dict:
    """Read-only decision report (the plan's `--preflight`): which cards
    pass the fit, what the estimate/kill threshold would be, gate verdicts
    — launches NOTHING, writes NOTHING. Answers 'what would this job
    cost, on what' before committing a cent. pair=True applies the PAIR
    VRAM floor (co-tenant sizing PRIOR, see PAIR_MIN_VRAM)."""
    root = root or ROOT
    budget = budget_mod if budget_mod is not None else _budget
    storage = storage_mod if storage_mod is not None else _storage
    stage_specs = stage_specs if stage_specs is not None else STAGE_SPECS
    pair_min_vram = PAIR_MIN_VRAM if pair_min_vram is None else pair_min_vram
    pair_seq_min_vram = PAIR_SEQ_MIN_VRAM if pair_seq_min_vram is None else pair_seq_min_vram
    budget_kind_fn = budget_kind_fn or budget_kind
    led = Ledger(root / "state" / "ledger.db")
    prov = (get_provider_fn or get_provider)(provider)
    out: dict = {"kind": kind, "provider": provider}
    try:
        raw_catalog = prov.catalog()
    except Exception as e:                             # noqa: BLE001
        out["decision"] = f"refuse: catalog unavailable: {str(e)[:160]}"
        return out
    is_stage = kind in stage_specs
    if is_stage:
        spec = stage_specs[kind]
        pool = [o for o in raw_catalog if o.secure]
        for pat in spec.get("arch_exclude", []):
            pool = [o for o in pool if pat.lower() not in o.gpu_id.lower()]
        ceiling = (max_price_hr if max_price_hr is not None
                   else spec.get("max_price_hr", 1.50))
        vram_floor = spec.get("min_vram", _default_min_vram)
        assumed = [] if "min_vram" in spec else [
            f"min_vram={vram_floor} is the FALLBACK default — this stage "
            "declares no floor (assumption audit 2026-11-27)"]
        offers, best = budget.fits(pool, vram_floor, ceiling)
    else:
        ceiling = (max_price_hr if max_price_hr is not None
                   else float(os.environ.get("QTRAIN_MAX_PRICE_HR", "1.50")))
        assumed = ([] if max_price_hr is not None else
                   [f"ceiling ${ceiling:.2f}/hr from "
                    "QTRAIN_MAX_PRICE_HR default (right-sizing prior, "
                    "13q)"])
        all_ = raw_catalog
        if pair:
            _floor = (pair_seq_min_vram if pair_mode == "sequential"
                      else pair_min_vram)
            all_ = [o for o in all_ if (o.vram_gb or 0) >= _floor]
            assumed.append(f"pair floor ({pair_mode}): vram >= {_floor}GB "
                           "(measured receipts da62ed/d90d9a/9ddeb5; "
                           "QTRAIN_PAIR_MIN_VRAM/_SEQ_ to retune)")
        if storage.vol_cfg():
            all_ = [o for o in all_ if o.secure]
        offers = sorted((o for o in all_
                         if (o.price_hr or 0.0) <= ceiling),
                        key=lambda o: o.price_hr or 0.0)
        best = min((o.price_hr for o in all_ if o.price_hr), default=None)
    out["ceiling_hr"] = ceiling
    out["assumed"] = assumed
    out["est_basis"] = budget.est_basis(
        budget_kind_fn(kind) if is_stage else "train")
    out["candidates"] = [{"gpu": o.gpu_id, "price_hr": o.price_hr,
                          "vram_gb": o.vram_gb} for o in offers[:5]]
    if not offers:
        cheap = f"${best:.2f}/hr" if best is not None else "none"
        out["decision"] = (f"refuse: no in-stock offer within "
                           f"${ceiling:.2f}/hr (cheapest fit: {cheap})")
        return out
    profile = budget.estimate(offers[0].price_hr or 0.0,
                              kind if is_stage else "train")
    # UNITS LAW (425e6c): max_runtime is SECONDS — the train launch path
    # kills at price*runtime/3600; this report must quote the SAME
    # number or preflight lies by 60x (the original bug's shape, reborn
    # here). 658ab2 calibration: the GATE number is likewise bounded by
    # that cap (never optimistic), while stage kills stay profile-based
    # — preflight mirrors the launch arithmetic for BOTH kinds.
    kill = (profile if is_stage
            else budget.worst_case(offers[0].price_hr or 0.0, max_runtime))
    est = profile if is_stage else max(profile, kill)
    opens = [r.get("est_cost") or 0.0 for r in led.list()
             if r["state"] in budget.BILLED]
    why = budget.aggregate_gate(opens, est)
    bal = None
    if provider == "runpod":
        try:
            bal = prov.balance()
        except Exception:                            # noqa: BLE001
            pass
    why = why or budget.balance_gate(bal, est)
    out.update({"balance": bal, "estimate": round(est, 2),
                "kill_threshold": round(kill, 2),
                "open_projected": round(sum(opens), 2),
                "decision": why or
                f"launch {offers[0].gpu_id} @ ${offers[0].price_hr}/hr"})
    return out
