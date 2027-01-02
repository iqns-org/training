"""Lane progress/index/harvest IO helpers for dispatch.

Extracted from orchestrator/dispatch.py; path-dependent harvest accepts a
root override via the dispatch wrapper.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

from . import budget, notify, progress
from .config import ROOT
from .ledger import Ledger

def _tolerant_get(get_run, key: str, state: dict, limit: int = 5):
    """Lane reads during the watch loop can blip (network, provider API);
    tolerate a few consecutive failures before declaring the lane dead.
    `state` tracks the streak across loop iterations."""
    try:
        data = get_run(key)
        state["errors"] = 0
        return data
    except Exception:
        state["errors"] = state.get("errors", 0) + 1
        if state["errors"] >= limit:
            raise
        return None


def _progress_tick(run_id: str, get_run, put_run, price_hr, started: float,
                   memo: dict) -> None:
    """wandb-lite (SPEC 14): join the live heartbeat into a durable history
    row (progress.jsonl — S3 has no append, so read-modify-write a file
    that stays KB-small), and emit progress events on state change or a
    >=10% step jump. Everything here is best-effort BY DESIGN: a broken
    history sink must never affect the run; the heartbeat + manifest
    remain the authoritative signals."""
    sstate = memo.setdefault("status", {})
    raw = _tolerant_get(get_run, f"runs/{run_id}/status.json", sstate)
    if raw is None:
        return
    try:
        st = json.loads(raw.decode() if isinstance(raw, (bytes, bytearray))
                        else raw)
    except (ValueError, UnicodeDecodeError):
        return
    if not isinstance(st, dict):
        return
    row = {"ts": round(time.time(), 3)}
    for k in ("state", "step", "total", "loss", "epoch"):
        if st.get(k) is not None:
            row[k] = st[k]
    if price_hr and started:
        row["cost"] = round(price_hr * (time.time() - started) / 3600, 4)
    sig = (row.get("state"), row.get("step"), row.get("cost"))
    if sig == memo.get("sig"):
        return
    memo["sig"] = sig
    if put_run:
        try:
            key = f"runs/{run_id}/progress.jsonl"
            prev = get_run(key) or b""
            if isinstance(prev, str):
                prev = prev.encode()
            put_run(key, prev + (json.dumps(row) + "\n").encode())
        except Exception:                              # noqa: BLE001
            pass
    pct = (100.0 * row["step"] / row["total"]) if row.get("total") else None
    prev_pct = memo.get("pct")
    jumped = pct is not None and (prev_pct is None or abs(pct - prev_pct) >= 10)
    if row.get("state") != memo.get("state") or jumped:
        memo["pct"], memo["state"] = pct, row.get("state")
        notify.emit("progress", run_id,
                    pct=round(pct, 1) if pct is not None else None,
                    **{k: v for k, v in row.items() if k != "ts"})


def _index_write(run_id: str, get_run, put_run, *, cost, price_hr,
                 started, led=None) -> None:
    """Append this run's flat rollup to runs/index.jsonl on the lane
    (SPEC 14c). Manifest + run.log are re-read from the lane (they were
    just written; cheap and lane-agnostic) so the record works for harvests
    from ANY controller — the local sqlite stays orchestrator-private, the
    index is the shared UI view. Best-effort: index failure never touches
    the run's terminal state."""
    try:
        man_raw = get_run(f"runs/{run_id}/manifest.json")
        if not man_raw:
            return
        man = json.loads(man_raw.decode() if isinstance(
            man_raw, (bytes, bytearray)) else man_raw)
        row = led.get(run_id) if led else None
        log = get_run(f"runs/{run_id}/run.log") or b""
        if isinstance(log, (bytes, bytearray)):
            log = log.decode(errors="replace")
        progress.append_index(
            progress.build_record(
                run_id, man, row, provider=(row or {}).get("provider")
                or "local", seconds=time.time() - started, cost=cost,
                price_hr=price_hr, log_text=log), get_run, put_run)
    except Exception:                              # noqa: BLE001
        pass


def _keepalive_public_lane() -> None:
    """Quick tunnels idle-expire; during training the pod sends no traffic,
    so the orchestrator pings the public endpoint each poll cycle (presign
    lane only; no-op when public == LAN or volume lane)."""
    import httpx
    pub = os.environ.get("S3_PUBLIC_ENDPOINT", "").rstrip("/")
    lan = os.environ.get("S3_ENDPOINT", "").rstrip("/")
    if not pub or pub == lan:
        return
    try:
        httpx.get(f"{pub}/minio/health/live", timeout=10)
    except Exception:
        pass  # keepalive only — the presigned calls surface real errors



def _harvest(run_id: str, manifest_raw: bytes, get_run, led: Ledger,
             result: dict, *, root=None) -> None:
    """Terminal-lane logic shared by submit() and resume(): verify, store,
    ledger. Raises on artifact corruption (state stays failed-able).

    VERDICT-THENS-MIRROR ordering (267033 heal, 2026-11-30): the
    manifest's own status IS the run's verdict and lands on the ledger
    BEFORE any local mirror work. A mirror/download transport failure
    after a succeeded manifest must never rewrite that verdict — the
    lane copy is durable and is what stages/register read; the local
    tar is a cache. Only a REAL integrity violation (sha mismatch)
    escalates: it flips succeeded->failed, because it proves the bytes
    are NOT what the run shipped."""
    manifest = json.loads(manifest_raw)
    ok = manifest.get("status") == "succeeded"
    local = (root or ROOT) / "runs" / run_id
    local.mkdir(parents=True, exist_ok=True)
    (local / "manifest.json").write_bytes(manifest_raw)
    if ok:
        # VERDICT FIRST: a succeeded manifest is terminal truth.
        led.update(run_id, state="done",
                   artifact_uri=f"runs/{run_id}/artifacts.tar.gz")
        result.update({"status": "succeeded",
                       "artifacts": len(manifest.get("artifacts", {}))})
        # MIRROR SECOND: best-effort local cache. Transport faults are
        # logged as note, never as a verdict change.
        try:
            tar = get_run(f"runs/{run_id}/artifacts.tar.gz")
            assert tar is not None
            got = hashlib.sha256(tar).hexdigest()
            (local / "artifacts.tar.gz").write_bytes(tar)
            log = get_run(f"runs/{run_id}/run.log")   # forensic trail
            if log:
                (local / "run.log").write_bytes(log)
        except Exception as e:                       # noqa: BLE001
            led.merge_spec(run_id, mirror_note=(
                f"local cache incomplete ({str(e)[:120]}); lane copy "
                "intact — verdict stands, mirror can be re-pulled"))
            result["mirror"] = "incomplete"
            return
        want = str(manifest.get("artifacts_tar_sha256", "")).removeprefix("sha256:")
        if want and got != want:
            # integrity violation escalates: bytes on the lane differ
            # from what the run shipped — that IS a failed outcome.
            led.update(run_id, state="failed",
                       error=f"artifact sha mismatch: {got} != {want}")
            result.update({"status": "failed",
                           "problems": ["artifact sha mismatch"]})
            return
        result["local"] = str(local)
    else:
        led.update(run_id, state="failed",
                   error=str(manifest.get("problems"))[:400])
        try:
            log = get_run(f"runs/{run_id}/run.log") or b""
            (local / "run.log").write_bytes(log[-20000:])
        except Exception:                            # noqa: BLE001
            pass
        result.update({"status": "failed", "problems": manifest.get("problems")})

def _finish_done(run_id: str, started: float, price_hr, get_run=None,
                 put_run=None, kind: str = "", status: str = "succeeded",
                 led=None) -> None:
    """Terminal signal for the progress channel: final history row (best
    effort) + a run_done or run_gated event. Gate-FAILED harvests are NOT
    'done' — they delivered a manifest whose artifact gate refused, so
    they must not train the self-calibration stats either (a failed run's
    duration is not the duration of success)."""
    cost = (round(price_hr * (time.time() - started) / 3600, 4)
            if price_hr else None)
    if get_run and put_run:
        try:
            key = f"runs/{run_id}/progress.jsonl"
            prev = get_run(key) or b""
            if isinstance(prev, str):
                prev = prev.encode()
            put_run(key, prev + (json.dumps(
                {"ts": round(time.time(), 3), "state": status,
                 "cost": cost}) + "\n").encode())
        except Exception:                              # noqa: BLE001
            pass
    if get_run and put_run:
        _index_write(run_id, get_run, put_run, cost=cost,
                     price_hr=price_hr, started=started, led=led)
    if status == "succeeded":
        if kind:
            budget.record_observed(kind, (time.time() - started) / 60)
        notify.emit("run_done", run_id, cost=cost,
                    seconds=round(time.time() - started))
    else:
        notify.emit("run_gated", run_id, status=status, cost=cost,
                    seconds=round(time.time() - started))
