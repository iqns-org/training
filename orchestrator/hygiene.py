"""Lane hygiene (SPEC 13ao, entry (ar)) — delete only PROVEN junk,
verify-after-delete, evidence forever.

The volume lane carries the account-wide RunPod quota, so housekeeping
exists — but its whole design is that a deletion needs a PROOF, and two
proof shapes are implemented here and nothing else:

  orphan .part   only a LIVE pod writes ``*.part`` objects (finalize's
                 _vol_write stages through them), so a .part under a run
                 the ledger says is TERMINAL is a corpse — byte-for-byte
                 unresumable. Unknown run ids are NOT proof of death:
                 absence of a row keeps the object.
  manifest-sha   finalize hashed every artifact and wrote manifest.json
                 LAST, so the tiny manifest is the authoritative index:
                 a run whose manifest records an artifact sha256 in the
                 caller's bad-sha set (e.g. the no-op base-clone blob
                 2cdf190a, 13ao) has a proven-junk artifacts.tar.gz —
                 no 1.3 GB download needed to prove it.

manifest.json itself is NEVER a candidate: after the junk bytes die,
the manifest is the evidence of what the junk was. Every other object
lives forever. And a delete is not done until HEAD answers 404 —
unverified removals are reported as failures, never as freed bytes.
"""

from __future__ import annotations

import json
import os
import re
import time

from . import storage
from .budget import BILLED
from .config import ROOT
from .ledger import Ledger


def _run_of(key: str) -> str | None:
    parts = key.split("/")
    if key.startswith("runs/") and len(parts) > 2:
        return parts[1]
    return None


def classify(keys, manifests, terminal_ids, bad_shas) -> list[dict]:
    """Pure proof classifier (no I/O — the suite pins the laws here).

    keys: [(key, size)]; manifests: {run_id: parsed manifest dict or None};
    terminal_ids: runs the LEDGER explicitly says are terminal;
    bad_shas: artifact sha256 values proven junk. -> plan rows."""
    plan = []
    for key, size in keys:
        rid = _run_of(key)
        if rid is None or key.endswith("/manifest.json"):
            continue                     # out of scope / evidence law
        if key.endswith(".part"):
            if rid in terminal_ids:
                plan.append({"key": key, "size": size,
                             "reason": f"orphan .part under terminal "
                                       f"run {rid}"})
            continue
        if key.endswith("/artifacts.tar.gz") and bad_shas:
            man = manifests.get(rid)
            for name, meta in (man or {}).get("artifacts", {}).items():
                if meta.get("sha256") in bad_shas:
                    plan.append({"key": key, "size": size,
                                 "reason": f"manifest records proven-bad "
                                           f"sha {meta['sha256'][:12]} "
                                           f"({name})"})
                    break
    return plan


def sweep(bad_shas=(), apply: bool = False, led: Ledger | None = None) -> dict:
    """List the lane, classify, and (only with apply=True) delete +
    VERIFY each removal. Dry-run is the default — the plan is printed
    for a human before bytes die."""
    led = led or Ledger()
    bad_shas = set(bad_shas)
    keys = storage.vol_list("runs/")
    terminal = {r["run_id"] for r in led.list() if r["state"] not in BILLED}
    want_manifests = {rid for k, _ in keys if (rid := _run_of(k))
                      and k.endswith("/artifacts.tar.gz")} if bad_shas else set()
    manifests: dict = {}
    for rid in want_manifests:
        raw = storage.vol_get(f"runs/{rid}/manifest.json")
        try:
            manifests[rid] = json.loads(raw) if raw else None
        except ValueError:
            manifests[rid] = None        # unreadable manifest = not proof
    plan = classify(keys, manifests, terminal, bad_shas)
    out = {"apply": apply, "plan": plan, "deleted": [],
           "unverified": [], "freed_bytes": 0}
    if not apply:
        return out
    for row in plan:
        if storage.vol_del(row["key"]) and storage.vol_head(row["key"]) == 404:
            out["deleted"].append(row["key"])
            out["freed_bytes"] += row["size"]
        else:
            # verify-after-delete law: still there (or delete refused) —
            # report the failure, never count it as freed
            out["unverified"].append(row["key"])
    return out


# ---------------------------------------------------------------- space ---
# CAPACITY GOVERNANCE (2026-12-04). The 20 GB era ended the night a
# merge's 604 MB finalize PUT died 403 on a 96%-full lane (e0ecdf): the
# write probe catches FULL, not ALMOST-FULL, and nothing on the lane
# knew its own capacity. These functions make capacity a declared fact,
# turn "is there room to launch" into a pre-pod gate, and extend the
# proof-before-delete law to datasets/ generations — where the ledger
# IS the reference: every dataset a run uses is recorded in that run's
# spec (dataset_sha/holdout_sha), rows never forget, and prepare_dataset
# can rebuild any unreferenced slice from corpora@sha.

def declared_cap_gb() -> int | None:
    """Operator-declared lane size (QTRAIN_VOLUME_GB). Config first: a
    deliberate value set next to the dashboard must not be silently
    overridden by an upstream field rename or a slow API."""
    raw = (os.environ.get("QTRAIN_VOLUME_GB") or "").strip()
    try:
        n = int(float(raw))
    except ValueError:
        return None
    return n if n > 0 else None


def api_cap_gb() -> int | None:
    """Provider truth, best-effort: RunPod's GraphQL volume record
    (REST v2 has no volume face). Never raises — capacity informs a
    gate, it must not become one more way a submission can die."""
    vid = (os.environ.get("RUNPOD_VOLUME_ID") or "").strip()
    if not vid:
        return None
    try:
        from .providers import get_provider
        rec = get_provider("runpod").volume_size(vid) or {}
        n = int(rec.get("size") or 0)          # GiB, per RunPod schema
    except Exception:                           # noqa: BLE001 — degrade
        return None
    return n if n > 0 else None


def cap_gb() -> int | None:
    return declared_cap_gb() or api_cap_gb()


def headroom_gb() -> float:
    """Free bytes a NEW run must see before any pod bills: stage tars
    and finalize uploads land at the END of a run, after the pod has
    already billed. e0ecdf's 604 MB artifact sets the observed floor;
    default 2 GB covers a 360M-era run with room to spare."""
    try:
        return float(os.environ.get("QTRAIN_LANE_HEADROOM_GB", "2.0"))
    except ValueError:
        return 2.0


def lane_refusal(used: float, cap_gb_: int, head: float) -> str | None:
    """Pure refusal math (the suite pins the law here): a launch is
    refused only when used + required headroom exceeds the declared
    capacity. None = room proven."""
    free = cap_gb_ * 1e9 - used
    if free < head * 1e9:
        return (f"lane at {used / 1e9:.1f} GB of {cap_gb_} GB "
                f"({free / 1e9:.1f} GB free, need {head:g} GB "
                "headroom for artifacts) — `qtrain space` maps the "
                "stale bytes, `qtrain space --apply` prunes, or grow "
                "the volume")
    return None


def pressure_check() -> str | None:
    """Refusal sentence when the lane cannot safely hold another run,
    None when room is proven — or capacity is UNDECLARED. The gate
    reads declared config only (QTRAIN_VOLUME_GB, never the provider
    API): a submission must not gain a network dependency nor refuse
    on arithmetic over a guess. A stale declaration errs SAFE — the
    refusal names the declared number, and the operator's fix is one
    .env line. The report verb (usage/space) does consult api_cap_gb.
    Tests pin the logic on lane_refusal and the wiring on this seam."""
    cap = declared_cap_gb()
    if not cap:
        return None
    used = sum(s for _, s in storage.vol_list(""))
    return lane_refusal(used, cap, headroom_gb())


def usage(led: Ledger | None = None) -> dict:
    """The report view: bytes present (S3 listing, not df), capacity
    and its source, and the top consumers per lane prefix."""
    dated = storage.vol_list_dated("")
    used = sum(row[1] for row in dated)
    decl = declared_cap_gb()
    cap = decl or api_cap_gb()
    top: dict[str, int] = {}
    for row in dated:
        k, s = row[0], row[1]
        parts = k.split("/")
        if parts[0] in ("runs", "datasets") and len(parts) > 1:
            pre = "/".join(parts[:2])
        else:
            pre = parts[0]
        top[pre] = top.get(pre, 0) + s
    return {"used_gb": round(used / 1e9, 2), "objects": len(dated),
            "cap_gb": cap,
            "cap_source": "declared" if decl else ("api" if cap else None),
            "pct": round(100 * used / (cap * 1e9), 1) if cap else None,
            "headroom_gb": headroom_gb(),
            "top": sorted(top.items(), key=lambda x: -x[1])[:10]}


def stale_datasets(led: Ledger, max_age_d: float = 14.0,
                   now: float | None = None) -> list[dict]:
    """datasets/<domain>/<sha16>/ generations that no lineage can chain
    from — the stale half of the lane pressure (692 MB of superseded
    slices lived there with zero policy). Three verdicts, one keep:

      referenced  ANY row of ANY state names the sha16 (spec or result
                  text) — the ledger vouches, the bytes stay forever.
      foreign     the domain appears in no row of THIS ledger: another
                  lane's lineage lives elsewhere, and absence here is
                  not death there (the unknown-run .part law, applied
                  at domain scope).
      young / unknown-age   the newest object is inside the age window
                  or the clock is unreadable — an in-flight chain may
                  still claim it, and deletion needs POSITIVE proof.
      stale       unreferenced, known domain, provably old.

    Only 'stale' is deletable, and only under the 13ao verify law."""
    now = now if now is not None else time.time()
    named: set[str] = set()
    domains: set[str] = set()
    for r in led.list():
        # structured read FIRST: json.dumps(row) escapes the inner quotes
        # of spec_json, so a regex over the dump misses every sha field
        # (the escaped-quote class that broke v1 of this scan).
        raw = json.dumps(r, default=str)
        try:
            spec = json.loads(r.get("spec_json") or "")
        except ValueError:
            spec = None
        if isinstance(spec, dict):
            dom = spec.get("domain") or ""
            if dom:
                domains.add(dom)
            for f in ("dataset_sha", "holdout_sha"):
                sha = str(spec.get(f) or "")
                if re.fullmatch(r"[0-9a-f]{16,64}", sha):
                    named.add(sha[:16])
        for m in re.finditer(r"datasets/([a-z0-9_-]+)/([0-9a-f]{16})", raw):
            domains.add(m.group(1))
            named.add(m.group(2))
    gens: dict[str, list] = {}
    for row in storage.vol_list_dated("datasets/"):
        k, s = row[0], row[1]
        m = row[2] if len(row) > 2 else 0.0   # absent clock = age-UNKNOWN
        parts = k.split("/")
        if len(parts) < 3 or not re.fullmatch(r"[0-9a-f]{16}", parts[2]):
            continue
        g = gens.setdefault("/".join(parts[:3]), [0, 0.0, 0])
        g[0] += s
        g[1] = max(g[1], m)
        g[2] += 1
    out = []
    for pre, (b, newest, objs) in sorted(gens.items()):
        dom, sha16 = pre.split("/")[1], pre.split("/")[2]
        if sha16 in named:
            continue
        row = {"prefix": pre, "bytes": b, "objects": objs}
        if dom not in domains:
            out.append(row | {"verdict": "foreign",
                              "why": f"domain {dom!r} absent from this "
                                     "ledger — another lane's lineage, "
                                     "NOT judged"})
            continue
        if not newest:
            out.append(row | {"verdict": "young", "age_d": None,
                              "why": "no readable clock on the objects — "
                                     "age is not proven, so it is not "
                                     "stale"})
            continue
        age_d = (now - newest) / 86400
        if age_d < max_age_d:
            out.append(row | {"verdict": "young", "age_d": round(age_d, 1),
                              "why": f"unreferenced but only {age_d:.1f} d "
                                     "old — a live chain may still claim "
                                     "it"})
            continue
        out.append(row | {"verdict": "stale", "age_d": round(age_d, 1),
                          "why": "no ledger row names this generation and "
                                 f"its newest byte is {age_d:.0f} d old; "
                                 "rebuild authority is corpora@sha"})
    return out


def prune_stale(stale: list[dict], apply: bool = False) -> dict:
    """Delete verdict='stale' dataset generations, key by key, under
    the same verify-after-delete law as sweep (vol_head == 404 or it
    counts as unverified, never freed). foreign/young rows are skipped
    by verdict — the classifier's job is the proof, this loop's is the
    erasure."""
    doomed = [c["prefix"] for c in stale if c["verdict"] == "stale"]
    res = {"deleted": [], "unverified": [], "freed_bytes": 0,
           "skipped": [c["prefix"] for c in stale
                       if c["verdict"] != "stale"]}
    if not apply or not doomed:
        return res
    for row in storage.vol_list_dated("datasets/"):
        k, s = row[0], row[1]
        if any(k.startswith(p + "/") for p in doomed):
            if storage.vol_del(k) and storage.vol_head(k) == 404:
                res["deleted"].append(k)
                res["freed_bytes"] += s
            else:
                res["unverified"].append(k)
    return res


def space(max_age_d: float = 14.0, apply: bool = False,
          led: Ledger | None = None, now: float | None = None) -> dict:
    """One honest view of the lane — and, with --apply, the only
    sanctioned way to make it bigger without growing it. runs/ junk
    keeps its existing proof laws (classify/sweep); datasets/ stale
    generations answer to stale_datasets. Every applied run leaves a
    receipt in state/ because disk is the only ledger."""
    led = led or Ledger()
    junk = sweep(led=led, apply=apply)
    stale = stale_datasets(led, max_age_d=max_age_d, now=now)
    pruned = prune_stale(stale, apply=apply)
    out = {"apply": apply,
           "pressure": usage(led=led),
           "junk_plan": junk["plan"],
           "junk_deleted": junk["deleted"],
           "junk_unverified": junk["unverified"],
           "stale_datasets": stale,
           "datasets_deleted": pruned["deleted"],
           "datasets_unverified": pruned["unverified"],
           "datasets_skipped": pruned["skipped"],
           "freed_bytes": junk["freed_bytes"] + pruned["freed_bytes"]}
    if apply:
        rec = ROOT / "state" / f"space-{time.strftime('%Y%m%d-%H%M%S')}.json"
        rec.parent.mkdir(parents=True, exist_ok=True)
        rec.write_text(json.dumps(out, indent=1, default=str))
        out["receipt"] = str(rec)
    return out
