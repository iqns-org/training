"""Pod identity, naming, stop-token and deadman-env helpers for dispatch.

Pure/narrow helpers extracted from orchestrator/dispatch.py so pod-name
laws and kill-token derivation have one focused home. Re-exported by
dispatch for existing callers and tests.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import yaml

from . import notify

JOB_KINDS = ("train", "merge", "onnx", "int8", "awq", "serve-bench",
             "ablate", "holdout")   # noqa: F841 re-export


def _pod_hint(domain=None, recipe=None, parent=None) -> str:
    """Human tag for pod names: domain + model slug. The slug prefers the
    recipe's INTERNAL `base_model` (Qwen/Qwen3.5-0.8B -> qwen3.5-0.8b —
    reads like the thing it trains) over the filename; filename stem is
    the fallback. Stages tag their parent run (`for<token>`)."""
    import yaml
    bits = []
    if domain:
        bits.append(re.sub(r"[^a-z0-9.-]+", "", str(domain).lower())[:12])
    if recipe:
        slug = ""
        try:
            bm = str((yaml.safe_load(Path(str(recipe)).read_text())
                      or {}).get("base_model", ""))
            slug = bm.rsplit("/", 1)[-1]
        except Exception:                              # noqa: BLE001
            pass
        if not slug:
            slug = re.sub(r"[-_ ]?qlora\b", "",
                          Path(str(recipe)).stem, flags=re.I)
        slug = re.sub(r"[^a-z0-9.-]+", "", slug.lower())[:24].strip("-.")
        if slug and slug not in bits:
            bits.append(slug)
    if parent:
        tok = re.sub(r"[^a-z0-9]+", "", str(parent).split("-")[-1].lower())[:8]
        if tok:
            bits.append(f"for{tok}")
    return "-".join(b for b in bits if b)


def _pod_name(kind: str, run_id: str, hint: str = "") -> str:
    """CONTRACT (SPEC 14b): starts with the kind (legacy trainer- names
    remain reapable) and ENDS with run_id[-8:] — reap maps pods to ledger
    rows by that trailing token, so hint parts must never occupy the
    tail. Total length stays k8s-safe (<= 63)."""
    tail = f"{run_id[-8:]}"
    return "-".join(p for p in (kind.lower(), hint.lower().strip("-."),
                                tail) if p)[:63].rstrip("-.")


def pod_stop_token(run_id: str, secret: str | None = None) -> str:
    """sha256(run_id|secret)[:32]; empty secret/env -> empty token. The
    run_id is enumerable, never a credential — the secret binding is
    what makes this a kill CAPABILITY scoped to exactly one run."""
    s = (os.environ.get("MCP_TRAINER_TOKEN", "") if secret is None
         else secret)
    if not s:
        return ""
    return hashlib.sha256(f"{run_id}|{s}".encode()).hexdigest()[:32]


def _pod_stop_env(run_id: str) -> dict:
    base = os.environ.get("QTRAIN_POD_STOP_URL_BASE", "").rstrip("/")
    tok = pod_stop_token(run_id)
    if not base or not tok:
        return {}
    return {"QTRAIN_POD_STOP_URL": f"{base}/pod-stop/{run_id}",
            "QTRAIN_POD_STOP_TOKEN": tok}


# Fragmentation was a proven co-contributor in da62ed (a 64 MiB alloc
# failed with 41 MiB free + "reserved but unallocated" hints). Env is
# per-pod; expandable_segments is torch-official and side-effect free.
_ALLOC_ENV = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def _warn_deadman_inert(run_id: str, env: dict, kind: str = "train") -> None:
    """(da62ed class) Volume-lane pods arm the deadman; but without the
    kill endpoint in the pod env, its final act — container exit — is
    UNMADE by RunPod's revive-on-exit runtime: the pod lives, billing,
    the job re-runs. Silent inertness was paid for in GPU-hours; journal
    it on every such launch so 'why is the deadman not enough?' has a
    dated answer."""
    if "JOB_PAYLOAD_PATH" in env and not _pod_stop_env(run_id):
        notify.emit("deadman_inert", run_id, kind=kind,
                    note="QTRAIN_POD_STOP_URL_BASE/MCP_TRAINER_TOKEN unset:"
                         " pod survives a dead watcher until janitor heals"
                         " (run qtrain reconcile on a timer — bin/supervise)")

# states whose work is OVER — a pod still alive under one of these is a
# leak (crash between harvest and terminate), never a live task.
SETTLED = {"done", "failed", "cancelled", "verified", "delivered", "lost",
           "unchanged"}


def _max_wait(explicit: int | None) -> int:
    if explicit is not None:
        return max(0, int(explicit))
    return int(os.environ.get("QTRAIN_MAX_WAIT", "1800"))

