"""Trend quality machinery (SPEC (az)): the generic advice — watch the
trend, not the number; pair persona against base; distrust a single
loss — as MACHINES, not folklore.

1. paired_stats — when a stage run carries per-row NLL dumps for BOTH
   models (--score-base: one pod, identical rows, identical guards),
   the delta is a PAIRED sample: per-row differences, seeded bootstrap
   CI, exact sign test. Cross-model row noise cancels; what remains is
   the weights change. Runs predating the row-dump law degrade to point
   deltas — never a fabricated CI.

2. parse_train_trace — the axolotl log lands in runs/<id>/run.log at
   harvest: HF-trainer dict lines, loss QUOTED ('loss': '4.757'). The
   curve was free evidence we discarded. generalization_gap = holdout
   minus the train-set floor: the overbake canary (r2: loss down,
   behavior flat) WITHOUT a random val split — the holdout law forbids
   those, so the gap measures against the never-seen bucket.

3. trend_report — reads ONLY the gate-required holdout.json artifacts
   (numbers ride artifacts, never prose), restricted to rows whose
   spec declares kind=holdout, grouped by split SHA. Within a group:
   in-pod pairs (--score-base) carry paired CI; bare rows pair against
   another row's base_loss and are marked cross-pod (no CI). Across
   groups: NOTHING — the seam is declared, not averaged ((ay): 0.9178
   was never real; era labels are inadmissible, the sha is the unit).
"""
from __future__ import annotations

import ast
import io
import json
import math
import random
import re
import tarfile
from pathlib import Path
from statistics import mean

from . import storage
from .config import ROOT
from .ledger import Ledger

# (ba) OOM law: holdout.json lives in a ~KB tar. A tar of the 64 MB+
# class is NOT what this verb is for (merge artifacts are GB-scale and
# their bodies must never enter trend memory on a pressured box) —
# declared oversized, never downloaded.
MAX_HOLDOUT_TAR = 64 * 1024 * 1024

# bootstrap: 2000 seeded resamples — two `qtrain trend` calls agree to
# the digit (receipts, not vibes)
BOOT_N = 2000
BOOT_SEED = 0xC0FFEE


# ---------------------------------------------------------------- paired
def paired_stats(persona: dict, base: dict,
                 n: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """persona/base: {row_id: nll}. Paired intersection ->
    mean_delta (persona - base; negative = persona closer to gold),
    bootstrap CI95, exact two-sided sign test."""
    common = sorted(set(persona) & set(base))
    if not common:
        return {"error": "no shared row ids between the two dumps"}
    diffs = [persona[k] - base[k] for k in common]
    m = len(diffs)
    rng = random.Random(seed)
    boots = sorted(mean(rng.choices(diffs, k=m)) for _ in range(n))
    lo, hi = boots[int(0.025 * n)], boots[int(0.975 * n)]
    wins = sum(1 for d in diffs if d < 0)      # persona better on row
    losses = sum(1 for d in diffs if d > 0)
    ties = m - wins - losses
    k, nn = min(wins, losses), wins + losses
    p = sum(math.comb(nn, i) for i in range(k + 1))
    p = min(1.0, 2.0 * p / (2 ** nn)) if nn else 1.0
    return {"n": m,
            "mean_delta": round(mean(diffs), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "persona_wins": wins, "base_wins": losses, "ties": ties,
            "sign_p": round(p, 6),
            # full per-row table lives in the artifact; the report
            # carries only the extremes for eyeballing
            "worst": sorted(common, key=lambda x: persona[x]-base[x])[:3]}


# ----------------------------------------------------------------- trace
_STEP = re.compile(r"['\"]?(?:global_step|current_steps|step)['\"]?[:=]\s*['\"]?(\d+)")


def parse_train_trace(text: str) -> dict:
    """axolotl run.log -> curve facts. Trainer lines are python dicts
    with QUOTED metrics: {'loss': '4.757', 'ppl': '116.4', ...,
    'epoch': '0.01836'}. ast.literal_eval is the strict parser; a
    regex-on-loss fallback covers log mangling (truncation, prefixes)."""
    pts = []
    for line in text.splitlines():
        d = None
        m = re.search(r"\{.*\}", line)
        if m:
            try:
                d = ast.literal_eval(m.group(0))
            except Exception:                              # noqa: BLE001
                d = None
        if isinstance(d, dict) and d.get("loss") not in (None, ""):
            try:
                loss = float(d["loss"])
            except (TypeError, ValueError):
                continue
            step = None
            sm = _STEP.search(line)
            if sm:
                step = int(sm.group(1))
            ep = None
            try:
                ep = float(d.get("epoch") or "") or None
            except (TypeError, ValueError):
                pass
            ppl = None
            try:
                ppl = float(d["ppl"]) if d.get("ppl") else None
            except (KeyError, TypeError, ValueError):
                pass
            pts.append((step if step is not None else len(pts) + 1,
                        loss, ep, ppl))
        else:
            # unquoted / mangled lines: (?<![\w]) so 'logits_loss' etc
            # cannot masquerade as a loss metric
            lm = re.search(r"(?<![A-Za-z_])loss[\"']?\s*[:=]\s*"
                           r"[\"']?(\d+\.?\d*)", line, re.IGNORECASE)
            if lm:
                sm = _STEP.search(line)
                pts.append((int(sm.group(1)) if sm else len(pts) + 1,
                            float(lm.group(1)), None, None))
    if len(pts) < 3:
        return {"n": len(pts), "short": True, "points": pts[:8]}
    losses = [v for _, v, _, _ in pts]
    spikes = []
    for i in range(1, len(losses) - 1):
        nb = max(losses[i - 1], losses[i + 1]) or 1e-9
        if losses[i] / nb >= 1.4:
            spikes.append([pts[i][0], round(losses[i], 4), round(nb, 4)])
    tail = losses[max(0, len(losses) // 10):]
    drift = abs(tail[-1] - tail[0]) / (abs(tail[0]) or 1e-9)
    floor = min(losses)
    return {"first": round(losses[0], 4), "min": round(floor, 4),
            "final": round(mean(losses[-3:]), 4), "n": len(losses),
            "plateau": drift < 0.005, "spikes": spikes[:20],
            "shape": "stalled" if floor > losses[0] * 0.98
                     and drift < 0.02 else "fitting"}


def generalization_gap(trace: dict, holdout_nll: float) -> dict | None:
    """holdout minus the TRAIN floor — the overbake canary. ~1.0 means
    the never-seen rows are no harder than the trained-on ones (good
    coverage or overfit-to-style); growing across rounds = memorizing,
    not learning. Uses the stable holdout bucket: no random val split
    anywhere (holdout law 13am). MEANINGFUL ONLY when the scored bytes
    were TRAINED on this log — a base reference (or any foreign row)
    has no gap; read its curve for shape, not interpretation."""
    if not trace or trace.get("short") or holdout_nll is None:
        return None
    return {"gap": round(holdout_nll - trace["min"], 4),
            "train_floor": trace["min"], "holdout": holdout_nll}


# ----------------------------------------------------------------- trend
def read_holdout(report: dict) -> dict | None:
    """gate artifact -> normalized pair entry (None: not a holdout)."""
    if "holdout_loss" not in report:
        return None
    return {
        "loss": report.get("holdout_loss"),
        "base_loss": report.get("base_loss"),
        "sha": (report.get("holdout_sha256") or "")[:16] or None,
        "law": report.get("holdout_law"),
        "rows": report.get("rows_scored"),
        "tokens": report.get("tokens_scored"),
        "adapter": report.get("adapter"),
        "row_nll": report.get("row_nll"),
        "base_row_nll": report.get("base_row_nll"),
    }


def _holdout_bytes(rid: str, root: Path, require_lane: bool = True):
    """holdout.json for a run: local tar (harvest mirror, the normal
    case), local raw, then the durable lane copy. (dict|None, where,
    problem|None). require_lane=False -> never touch the lane (rows
    that never harvested have no business triggering reads)."""
    def from_tar(data):
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            for m in tf.getmembers():
                if m.name.endswith("holdout.json"):
                    return json.load(tf.extractfile(m))
        return None

    local = root / "runs" / rid
    tar = local / "artifacts.tar.gz"
    if tar.is_file():
        if tar.stat().st_size > MAX_HOLDOUT_TAR:
            return None, "local", (f"local tar oversized "
                                   f"({tar.stat().st_size} B > "
                                   f"{MAX_HOLDOUT_TAR}) — refusing to "
                                   "read into memory")
        try:
            rep = from_tar(tar.read_bytes())
            if rep is not None:
                return rep, "local-tar", None
        except Exception as e:                           # noqa: BLE001
            return None, "local-tar", f"tar unreadable: {str(e)[:60]}"
    raw = local / "holdout.json"
    if raw.is_file():
        try:
            return json.loads(raw.read_text()), "local", None
        except Exception as e:                           # noqa: BLE001
            return None, "local", f"unreadable: {str(e)[:60]}"
    try:
        if not require_lane:
            return None, "local", "not harvested (no lane read)"
        key = f"runs/{rid}/artifacts.tar.gz"
        sz = storage.vol_size(key)
        if sz is not None and sz > MAX_HOLDOUT_TAR:
            return None, "lane", (f"lane tar oversized ({sz} B > "
                                  f"{MAX_HOLDOUT_TAR}) — refused by "
                                  "HEAD, body never downloaded")
        data = storage.vol_get(key)
    except Exception as e:                               # noqa: BLE001
        return None, "lane", f"lane read failed: {str(e)[:60]}"
    if not data:
        return None, "lane", "no artifacts (lane or local)"
    try:
        rep = from_tar(data)
    except Exception as e:                               # noqa: BLE001
        return None, "lane", f"lane tar unreadable: {str(e)[:60]}"
    if rep is None:
        return None, "lane", "no holdout.json member"
    return rep, "lane", None


def _train_of(led: Ledger, rid: str, depth: int = 6) -> str:
    cur = rid
    for _ in range(depth):
        row = led.get(cur)
        if not row:
            return ""
        if row["kind"] == "train":
            return cur
        cur = _spec(row).get("from_run") or ""
    return ""


def _lineage_domain(led: Ledger, rid: str) -> str:
    cur = rid
    for _ in range(6):
        row = led.get(cur)
        if not row:
            return ""
        sp = json.loads(row["spec_json"] or "{}")
        if sp.get("domain"):
            return sp["domain"]
        cur = sp.get("from_run") or ""
    return ""


def _spec(row) -> dict:
    try:
        return json.loads(row["spec_json"] or "{}")
    except Exception:                                    # noqa: BLE001
        return {}


def _curve(root: Path, train_rid: str, holdout_loss) -> dict | None:
    """train-side evidence for a scored run: curve shape + gap, read
    from the ANCESTOR TRAIN run's mirrored run.log (the stage's own log
    holds only script prints — no train curve there). None when no log
    or no usable trace."""
    if not train_rid:
        return None
    log = root / "runs" / train_rid / "run.log"
    if not log.is_file():
        return None
    tr = parse_train_trace(log.read_text(errors="replace"))
    if tr.get("short"):
        return None
    out = dict(tr)
    out["train"] = train_rid
    g = generalization_gap(tr, holdout_loss)
    if g:
        out["gap"] = g
    return out


def trend_report(domain: str, *, led: Ledger | None = None,
                 root=None, limit: int = 24) -> dict:
    led = led or Ledger()
    root = Path(root) if root else Path(ROOT)
    out = {"domain": domain, "groups": [], "seams": [], "skipped": []}
    entries = []
    for row in sorted(led.list(include_terminal=True),
                      key=lambda r: r["run_id"], reverse=True):
        if len(entries) >= limit:
            break
        if row["kind"] != "stage":
            continue
        sp = _spec(row)
        if sp.get("kind") != "holdout":
            continue                    # merge/onnx tars: no holdout,
                                        # never worth a lane read
        dom = _lineage_domain(led, sp.get("from_run") or "")
        if dom != domain:
            continue
        rid = row["run_id"]
        rep, where, problem = _holdout_bytes(
            rid, root, require_lane=bool(row.get("artifact_uri")))
        if rep is None:
            # only rows that claim a delivered artifact are "skipped"
            # (a real read failure); pre-launch refusals stay silent
            if row.get("artifact_uri"):
                out["skipped"].append({"run": rid, "why": problem or "?"})
            continue
        norm = read_holdout(rep)
        if norm is None:
            continue
        norm["run"] = rid
        norm["where"] = where
        norm["state"] = row["state"]
        norm["train"] = _train_of(led, sp.get("from_run") or "")
        entries.append(norm)

    by_sha: dict = {}
    for e in entries:
        by_sha.setdefault(e["sha"] or "unknown", []).append(e)
    for sha, group in sorted(by_sha.items()):
        g = {"split_sha": sha, "law": group[0]["law"], "rows": [],
             "paired": None, "point_delta": None}
        base_pool = [e for e in group if e["base_loss"] is not None]
        for e in group:
            ref, kind = e["base_loss"], "in-pod"
            if ref is None:
                others = [b for b in base_pool if b["run"] != e["run"]]
                if others:
                    ref, kind = others[0]["base_loss"], "cross-pod"
            g["rows"].append({
                "run": e["run"], "state": e["state"], "where": e["where"],
                "loss": e["loss"], "base_loss": ref,
                "delta": (round(e["loss"] - ref, 4)
                          if ref is not None and e["loss"] is not None
                          else None),
                "pairing": kind, "rows_scored": e["rows"],
                "adapter": e["adapter"],
                "curve": _curve(root, e["train"], e["loss"])})
        for e in group:
            if e["row_nll"] and e["base_row_nll"]:
                st = paired_stats(e["row_nll"], e["base_row_nll"])
                st.pop("worst", None)
                g["paired"] = {"run": e["run"], **st}
                break
        deltas = [r["delta"] for r in g["rows"] if r["delta"] is not None]
        if deltas:
            g["point_delta"] = round(mean(deltas), 4)
        out["groups"].append(g)

    shas = {g["split_sha"] for g in out["groups"]} - {"unknown"}
    if len(shas) > 1:
        out["seams"].append({
            "shas": sorted(shas),
            "note": "trend does NOT continue across split shas: rows in "
                    "different groups are NOT comparable ((ay): the v1 "
                    "era measured memorization). Report each group on "
                    "its own."})
    if "unknown" in {g["split_sha"] for g in out["groups"]} and shas:
        out["seams"].append({
            "shas": ["unknown"],
            "note": "UNKNOWN-group rows predate sha/law stamping "
                    "(pre-(av) era: no holdout_sha256/holdout_law in "
                    "holdout.json) — they are HISTORY ONLY: comparable "
                    "with nothing, never a trend anchor. Re-score under "
                    "--fresh-holdout to bring a claim forward."})
    return out
