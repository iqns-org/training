"""Evidence audit (SPEC (bc)): a row whose manifest claims a delivered
artifact can LOSE that artifact after the fact — the c7cde2/5c698d/
6b74d0 base-clone tars went missing from the lane silently between
harvest and the rebase attempts that needed them ((ay) postmortem:
trend work died on dangling inputs). "present at harvest" is not a
durable fact; HEAD is.

audit() answers, for every row that claims an artifact_uri:
  present_on_lane  — vol_head == 200 (bytes are durable)
  present_local    — local mirror still holds the tar (sole copy?!)
  action           — what to do: ok / RESTORE-FIRST (lane lost, local
                     mirror is the only survivor) / MISSING (gone from
                     both — record it and stop making claims that
                     depend on it)

This is the periodic witness the GC incident deserved: run it after
any hygiene sweep, any volume churn, before any rebase/scoring plan.
"""
from __future__ import annotations

from pathlib import Path

from . import storage
from .config import ROOT
from .ledger import Ledger


def audit(domain: str | None = None, *, led: Ledger | None = None,
          root=None, head=None) -> dict:
    led = led or Ledger()
    root = Path(root) if root else Path(ROOT)
    head = head or storage.vol_head
    rows = {"ok": [], "restore_first": [], "missing": []}
    bytes_out: dict = {}
    checked = 0
    for row in led.list(include_terminal=True):
        uri = row.get("artifact_uri") or ""
        rid = row["run_id"]
        if not uri:
            continue
        sp = {}
        try:
            import json
            sp = json.loads(row["spec_json"] or "{}")
        except Exception:                                # noqa: BLE001
            pass
        dom = sp.get("domain") or ""
        if domain and dom and dom != domain:
            continue
        key = uri if not uri.startswith("runs/") and not uri.startswith(
            "/" ) else uri.lstrip("/")
        # artifact_uri is stored as runs/<id>/artifacts.tar.gz (lane key)
        if not key.startswith("runs/"):
            key = f"runs/{rid}/artifacts.tar.gz"
        try:
            lane = head(key) == 200
        except Exception:                                # noqa: BLE001
            lane = None        # lane unreadable right now: inconclusive
        local = root / key
        local_sz = local.stat().st_size if local.is_file() else 0
        checked += 1
        if lane is True:
            rows["ok"].append(rid)
        elif local.is_file():
            rows["restore_first"].append(rid)           # sole copy!
            # the CF wall is size-dependent (413 above ~100 MB single
            # PUT from a workstation): a restore_first row only becomes
            # actionable once its bytes are visible here
            bytes_out[rid] = local_sz
        elif lane is None:
            rows.setdefault("lane_unreachable", []).append(rid)
        else:
            rows["missing"].append(rid)
    return {"checked": checked, "domain": domain or "all",
            "restore_bytes": bytes_out, **rows}
