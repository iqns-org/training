"""Normalization helpers for trainer MCP run answers."""
from __future__ import annotations

import json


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

