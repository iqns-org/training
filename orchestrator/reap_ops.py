"""Pod reap, relaunch and janitor sweep services for dispatch.

Extracted from orchestrator/dispatch.py. Each entry point looks up the
dispatch module lazily so existing monkeypatch seams (ROOT, get_provider,
storage, reap/resume) keep working unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

from .config import ROOT
from .ledger import Ledger
from .models import ProviderError, pod_is_ours
from .providers import get_provider

def reap(provider: str = "local", *, grace: int | None = None,
         dry: bool = False) -> dict:
    from . import dispatch as d
    """Idempotent GPU hygiene (SPEC 14): terminate live pods that have NO
    ACTIVE TASK behind them. Rules, in order:

      * only pods OUR naming scheme produced are candidates — kind-first
        (train-/merge-/onnx-/int8-/awq-) or the legacy trainer- prefix;
        other workflows sharing the account are not ours to touch;
      * claimed by THIS ledger with an open state -> KEEP (live run;
        terminating it would destroy paid work);
      * claimed by THIS ledger in a settled state -> leak from a crashed
        watch cycle: terminate;
      * unclaimed HERE but matching a settled run's id suffix in the pod
        name -> stale pod whose claim row moved on: terminate;
      * fully unclaimed -> it may live in ANOTHER controller's ledger
        (mcp-trainer keeps its own). Kept with a reason unless
        QTRAIN_REAP_UNCLAIMED=1 declares this the single controller.

    Grace protects the launch->ledger-write window (a dispatch in flight
    is not a leak)."""
    if grace is None:
        grace = int(os.environ.get("QTRAIN_REAP_GRACE", "900"))
    unclaimed_ok = os.environ.get("QTRAIN_REAP_UNCLAIMED", "") == "1"
    led = d.Ledger(d.ROOT / "state" / "ledger.db")
    prov = d.get_provider(provider)
    claims = {r["instance_id"]: r for r in led.list() if r["instance_id"]}
    by_suffix = {r["run_id"][-8:]: r for r in led.list()}
    killed, kept = [], []
    for inst in prov.list_instances():
        if not inst.alive or not pod_is_ours(inst.name or ""):
            continue
        row = claims.get(inst.id)
        why = ""
        if row is None:
            # identity = trailing run-suffix token (works for hint-bearing
            # names trainer-<kind>.<hint>-<suffix> AND legacy plain ones)
            row2 = by_suffix.get(inst.name[-8:])
            if row2 is not None and row2["state"] in d.SETTLED:
                row, why = row2, (f"stale pod of settled run "
                                  f"{row2['run_id'][-8:]} "
                                  f"(state={row2['state']})")
            else:
                age = inst.created_epoch
                if age is not None and time.time() - age < grace:
                    kept.append({"id": inst.id, "why": "within launch grace"})
                    continue
                if not unclaimed_ok:
                    kept.append({"id": inst.id, "why": "unclaimed here — "
                                 "another controller may own it "
                                 "(QTRAIN_REAP_UNCLAIMED=1)"})
                    continue
                why = "unclaimed beyond grace"
        elif row["state"] in d.SETTLED:
            why = f"terminal claim (state={row['state']})"
        else:
            kept.append({"id": inst.id,
                         "why": f"open run {row['run_id'][-8:]} "
                                f"({row['state']})"})
            continue
        item = {"id": inst.id, "gpu": inst.gpu_type, "why": why,
                "run_id": row["run_id"] if row is not None else ""}
        if dry:
            item["dry"] = True
            killed.append(item)
            continue
        try:
            prov.terminate(inst.id)
            killed.append(item)
            d.notify.emit("reaped", item["run_id"], pod=inst.id, why=why)
        except Exception as e:                              # noqa: BLE001
            item["error"] = str(e)[:160]
            killed.append(item)
    return {"provider": provider, "killed": killed, "kept": kept,
            "grace_s": grace, "unclaimed_kill": unclaimed_ok}


def relaunch(run_id: str, *, poll: int = 20, max_runtime: int = 4 * 3600,
             max_wait: int | None = None) -> dict:
    from . import dispatch as d
    """Bring the GPU up for a STAGED-BUT-NEVER-LAUNCHED run (crash
    between payload staging and pod launch). Idempotent by construction:
    the lane payload IS the complete job contract — same run_id, prefix,
    gate — so nothing is re-staged; wave-launch + watch, done. Defaults
    to the env capacity-wait: recovery SHOULD wait for stock, because
    fast-failing here flips the row terminal and LOSES the run — exactly
    the non-idempotency this path exists to remove."""
    led = d.Ledger(d.ROOT / "state" / "ledger.db")
    row = led.get(run_id)
    result = {"run_id": run_id}
    if row is None:
        return {"status": "error", "error": f"no such run: {run_id}"}
    if row["instance_id"]:
        return {"status": "error", "error": "already has an instance — "
                "use resume, not relaunch"}
    if row["state"] != "pending":
        return {"status": "error", "error": f"state={row['state']}, "
                "not pending — nothing to relaunch"}
    provider = row["provider"] or "local"
    spec = json.loads(row["spec_json"] or "{}")
    is_stage = row["kind"] == "stage"
    pod_id = ""
    try:
        if provider == "local":
            mount = os.environ.get("LOCAL_MOUNT", "/data")
            get_run = d.storage.host_get
            put_run = lambda k, d, ct="": d.storage.host_put(k, d)  # noqa: E731
            vol = None
            lane = "host"
        elif provider == "runpod":
            vol = d.storage.vol_cfg()
            if not vol:
                raise ProviderError("volume lane not configured")
            mount = vol["mount"]
            get_run = d.storage.vol_get
            put_run = lambda k, d, ct="": d.storage.vol_put(k, d)  # noqa: E731
            lane = "volume"
        elif provider == "gpuai":
            # presign lane: rustfs + public URLs (jobs can't mount the
            # RunPod volume; agent self-boots from JOB_PAYLOAD_URL)
            get_run = d.storage.get_object
            put_run = lambda k, d, ct="": d.storage.put_object(k, d, ct)  # noqa: E731
            vol = None
            lane = "presign"
        else:
            raise ProviderError(f"relaunch: provider {provider!r} "
                                "unsupported")
        raw = get_run(f"runs/{run_id}/payload.json")
        if raw is None:
            raise ProviderError("payload missing on lane — nothing to "
                                "relaunch")
        payload = json.loads(raw)
        meta = payload.get("meta") or {}
        if not payload.get("volume"):
            raise ProviderError("presign-lane payloads cannot relaunch "
                                "(signed URLs expire) — resubmit instead")
        result["lane"] = lane
        kind = (spec.get("kind") if is_stage else "train") or "train"
        if is_stage and kind not in d.STAGE_SPECS:
            raise ProviderError(f"stage kind {kind!r} unknown")
        token = hashlib.sha256(run_id.encode()).hexdigest()[:24]
        if is_stage:
            s = d.STAGE_SPECS[kind]
            image = d._stage_image(s)
            ceiling = s.get("max_price_hr", 1.50)
            offers_fn = lambda: d._stage_pool(prov, s, provider, ceiling)  # noqa: E731
            rate_bound = 0.0 if provider == "local" else ceiling
        else:
            s = None
            image = d._image_ref()
            ceiling = float(os.environ.get("QTRAIN_MAX_PRICE_HR", "1.50"))
            # THE FLOOR RIDES THE CONTRACT (9ddeb5 post-mortem): a pair
            # relaunch on single-leg thinking picked a 16GB card and
            # re-burned the exact OOM the floor exists to prevent. Pair
            # shape is readable straight off the lane payload (configs[]
            # = two legs); recovery must respect it like submit does.
            pair_floor = bool(payload.get("configs"))
            pmode = (payload.get("meta") or {}).get("pair_mode",
                                                    "concurrent")
            offers_fn = lambda: d._train_pool(  # noqa: E731
                prov, None, None, vol, ceiling,
                min_vram=((d.PAIR_SEQ_MIN_VRAM if pmode == "sequential"
                           else d.PAIR_MIN_VRAM)
                          if pair_floor else 0))
            rate_bound = ceiling
        env = {"JOB_PAYLOAD_PATH":
               f"{payload['volume']['mount']}/runs/{run_id}/payload.json",
               "AGENT_TOKEN": token, "IMAGE_TAG": image,
               **d._ALLOC_ENV,
               "DEADMAN_GRACE_S": os.environ.get("QTRAIN_DEADMAN_GRACE_S",
                                            "600"),
               **d._pod_stop_env(run_id)}
        prov = d.get_provider(provider)
        lk = ({"volume_id": vol["bucket"], "volume_path": vol["mount"],
               "data_center": vol["dc"]} if provider == "runpod" else {})
        # CRASH-AFTER-LAUNCH (9ddeb5 class): if the original dispatch died
        # between pod-create and the ledger instance write, the row is
        # 'pending + no instance' YET A POD LIVES. The name contract
        # (SPEC 14b: pod name ENDS with run_id[-8:]) lets relaunch ATTACH
        # it — two pods racing one lane is the non-idempotency this path
        # explicitly denies.
        try:
            ours = [i for i in prov.list_instances()
                    if i.alive and (i.name or "").endswith(run_id[-8:])]
        except Exception:                                  # noqa: BLE001
            ours = []
        if ours:
            inst = ours[0]
            pod_id = inst.id
            result["kind"] = kind
            led.update(run_id, state="provisioning", instance_id=inst.id,
                       base_url=getattr(inst, "base_url", "") or "")
            result["instance"] = {"id": inst.id, "attached": True}
            d.notify.emit("relaunch_attach", run_id, kind=kind, pod=inst.id,
                        note="crash-after-launch: attached live pod, "
                             "no second launch")
            d._watch(run_id, get_run, result, led, poll,
                   started=row["created_at"], max_runtime=max_runtime,
                   prov=prov, inst_id=inst.id, put_run=put_run)
            return result
        result["kind"] = kind
        # d.budget profile rides the row spec (serve-bench-exec law): a
        # crash-resume must size the kill threshold like the original
        # submit, not the stale probe-era median
        bk = (meta.get("d.budget_kind") or spec.get("d.budget_kind")
              or d.budget_kind(kind)) if is_stage else kind
        result["estimate"] = round(d.budget.estimate(rate_bound, bk), 2)
        d.notify.emit("relaunching", run_id, kind=kind, lane=lane)
        inst, offer = d._wave_launch(prov, offers_fn,
                                   name=d._pod_name(
                                       kind, run_id,
                                       (d._pod_hint(meta.get("domain"),
                                                  meta.get("recipe"))
                                        if not is_stage else
                                        d._pod_hint(parent=meta.get("from_run")))),
                                   image=image, env=env, lk=lk,
                                   run_id=run_id, kind=kind,
                                   max_wait=d._max_wait(max_wait))
        pod_id = inst.id
        result["instance"] = {"id": inst.id, "gpu": offer.gpu_id,
                              "price_hr": offer.price_hr}
        mc = (d.budget.estimate(offer.price_hr or rate_bound, bk) if is_stage
              else (offer.price_hr or 0.0) * max_runtime / 60)
        led.update(run_id, state="provisioning", instance_id=inst.id,
                   base_url=getattr(inst, "base_url", "") or "",
                   est_cost=round(mc, 4), price_hr=offer.price_hr or 0.0)
        d._watch(run_id, get_run, result, led, poll, started=time.time(),
               max_runtime=max_runtime, prov=prov, inst_id=inst.id,
               price_hr=offer.price_hr, max_cost=mc, keepalive=False,
               put_run=put_run)
        return result
    except Exception as e:                                  # noqa: BLE001
        if pod_id and d._net_blip(e):
            led.update(run_id, error=f"watch lost (network): "
                       f"{str(e)[:140]} — pod kept; `qtrain watch` re-attaches")
            result.update({"status": "unwatched", "error": str(e)[:200],
                           "pod": pod_id})
            d.notify.emit("watch_lost", run_id, pod=pod_id, kind=kind,
                        relaunch=True, error=str(e)[:160])
        else:
            led.update(run_id, state="failed", error=str(e)[:400])
            result.update({"status": "error", "error": str(e)})
            d.notify.emit("run_failed", run_id, error=str(e)[:300],
                        relaunch=True)
        return result
    finally:
        if pod_id and not result.get("unwatched"):
            try:
                result["terminated"] = bool(
                    d.get_provider(provider).terminate(pod_id))
            except Exception as e:                          # noqa: BLE001
                result["terminate_error"] = str(e)


def janitor_once(provider: str = "local", *, grace: int | None = None,
                 stale_after: int = 900, dry: bool = False) -> dict:
    from . import dispatch as d
    """One idempotency sweep (SPEC 14): reap pods with no active task,
    then relaunch stale pending-but-unlaunched runs. Deliberately does
    NOT re-watch open provisioning/running rows — those belong to a live
    dispatch or to boot-resume; a second watcher would race the harvest."""
    out: dict = {"provider": provider}
    try:
        r = d.reap(provider, grace=grace, dry=dry)
        out["reaped"] = r["killed"]
        out["kept"] = r["kept"]
    except Exception as e:                                  # noqa: BLE001
        out["reap_error"] = str(e)[:200]
    led = d.Ledger(d.ROOT / "state" / "ledger.db")
    # A pending row is only a GHOST once its original dispatch can no
    # longer be launching: capacity-waits run up to QTRAIN_MAX_WAIT
    # (default 1800 s). Relaunching inside that window = double launch.
    horizon = max(stale_after,
                  int(os.environ.get("QTRAIN_MAX_WAIT", "1800")) + 120)
    cutoff = time.time() - horizon
    out["relaunched"] = []
    for row in led.list():
        if (row["state"] == "pending" and not row["instance_id"]
                and row["created_at"] < cutoff
                and (row["provider"] or "local") == provider):
            if dry:
                out["relaunched"].append({"run_id": row["run_id"],
                                          "dry": True})
                continue
            r2 = d.relaunch(row["run_id"])
            out["relaunched"].append({"run_id": row["run_id"],
                                      "status": r2.get("status")
                                      or "watched to completion"})
    # STALE-CLAIM HEAL (da62ed class): rows whose dispatch can no longer
    # be watching — pod deadline + grace passed — are nobody's property.
    # resume() now does the right thing on such rows: harvest a terminal
    # manifest if the lane holds one, else close the row failed AND
    # terminate the pod it claims (the zombie a deadman-without-kill-env
    # cannot stop). An unrun janitor is folklore; run this on a timer
    # (bin/supervise) or from cron.
    out["healed"] = []
    for row in led.list():
        if (row["state"] not in ("provisioning", "running", "uploading")
                or not row["instance_id"]
                or (row["provider"] or "local") != provider):
            continue
        try:
            spec = json.loads(row["spec_json"] or "{}")
        except ValueError:
            spec = {}
        deadline = (row["created_at"]
                    + int(spec.get("max_runtime") or 3600)
                    + max(stale_after, 120))
        # TERMINAL TRUTH NEEDS NO DEADLINE: a published manifest means
        # the job is OVER — waiting out the full pod runtime (20h for an
        # F1 run) only lets a parked revived pod bill (v0.5.2 idles it;
        # idle still costs). Past stale_after a LIVE watcher would have
        # harvested a landed manifest already, so probing it is race-
        # free: manifest present -> heal now; absent -> deadline rules.
        if time.time() < deadline:
            if time.time() < row["created_at"] + max(stale_after, 120):
                continue
            raw = None
            try:
                if provider == "local":
                    raw = d.storage.host_get(f"runs/{row['run_id']}/manifest.json")
                elif provider == "runpod" and d.storage.vol_cfg():
                    raw = d.storage.vol_get(f"runs/{row['run_id']}/manifest.json")
                else:
                    raw = d.storage.get_object(f"runs/{row['run_id']}/manifest.json")
            except Exception:                                  # noqa: BLE001
                raw = None
            if raw is None:
                continue          # still training (or lane quiet): the
                                  # deadline is the honest wait
        if dry:
            out["healed"].append({"run_id": row["run_id"], "dry": True})
            continue
        r2 = d.resume(row["run_id"], poll=5, max_runtime=120)
        out["healed"].append({"run_id": row["run_id"],
                              "status": r2.get("status"),
                              "terminated": r2.get("terminated")})
        d.notify.emit("healed", row["run_id"], kind=row["kind"],
                    status=r2.get("status"),
                    note="janitor: terminal lane manifest harvested "
                         "before pod deadline"
                    if time.time() < deadline else
                    "janitor: stale claim past pod deadline")
    return out


