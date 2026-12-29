"""Decision metrics for datasets and training runs.

Born from the 20261229 diagnosis: assistant-first GraphIR rows with
roles_to_train=["assistant"] spent ~89% of trainable tokens on the
context and ~3% on the gold answer (run 20261229-035813-d0e84e), so the
loss curve looked healthy while exec answered 5/50. These helpers make
that failure visible BEFORE submit (dataset_metrics) and DURING/AFTER a
run (training_metrics), using exact tokens/trainable when the trainer log
carries it and an explicit chars/4 estimate when it does not.
"""
from __future__ import annotations

import collections
import json
import math
import statistics
from pathlib import Path

from . import progress

ROLES_DEFAULT = ("assistant",)


def _load_recipe(recipe_path: Path | None) -> dict:
    if not recipe_path or not Path(recipe_path).is_file():
        return {}
    import yaml
    return yaml.safe_load(Path(recipe_path).read_text()) or {}


def _recipe_roles(cfg: dict) -> list[str]:
    ds = ((cfg.get("datasets") or [{}])[0] if cfg.get("datasets")
          else {})
    roles = ds.get("roles_to_train")
    return list(roles) if roles else list(ROLES_DEFAULT)


def dataset_metrics(path: Path, recipe_path: Path | None = None,
                    limit: int = 5000) -> dict:
    """Pre-submit measurement: shapes, chars/4 token estimate, trainable
    share, answer share, and the context_as_target guard verdict."""
    path = Path(path)
    if not path.is_file():
        return {"error": f"dataset not found: {path}"}
    cfg = _load_recipe(recipe_path)
    roles = _recipe_roles(cfg)
    shapes = collections.Counter()
    role_chars = collections.Counter()
    rows = 0
    total_chars = 0
    trainable_chars = 0
    answer_chars = 0
    leading_ctx_chars = 0
    ctx_rows = 0
    partial = False
    task_stats: dict[str, dict] = {}
    task_family_counts = collections.Counter()
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            if rows >= limit:
                partial = True
                break
            try:
                row = json.loads(line)
            except ValueError:
                continue
            msgs = row.get("messages") or []
            if not msgs:
                continue
            rows += 1
            shape = ",".join(str(m.get("role", "")) for m in msgs)
            shapes[shape] += 1
            bucket = str(row.get("bucket") or "")
            if ":" in bucket:
                task, family = bucket.split(":", 1)
            else:
                task, family = "untagged", bucket or "untagged"
            ts = task_stats.setdefault(task, {
                "rows": 0, "shapes": collections.Counter(),
                "families": collections.Counter(), "role_chars": collections.Counter(),
                "total_chars": 0, "trainable_chars": 0, "answer_chars": 0,
                "leading_ctx_chars": 0, "ctx_rows": 0,
            })
            ts["rows"] += 1
            ts["shapes"][shape] += 1
            ts["families"][family] += 1
            task_family_counts[f"{task}:{family}"] += 1
            row_chars = 0
            for m in msgs:
                c = len(str(m.get("content", "")))
                role_chars[str(m.get("role", ""))] += c
                ts["role_chars"][str(m.get("role", ""))] += c
                row_chars += c
                if m.get("role") in roles:
                    trainable_chars += c
                    ts["trainable_chars"] += c
            total_chars += row_chars
            ts["total_chars"] += row_chars
            asst = [m for m in msgs if m.get("role") == "assistant"]
            if asst:
                answer_chars += len(str(asst[-1].get("content", "")))
                ts["answer_chars"] += len(str(asst[-1].get("content", "")))
            if (len(asst) > 1 and msgs[0].get("role") == "assistant"):
                ctx_rows += 1
                leading_ctx_chars += len(str(asst[0].get("content", "")))
                ts["ctx_rows"] += 1
                ts["leading_ctx_chars"] += len(str(asst[0].get("content", "")))

    # Reuse the exact submit-time guard on the same lines (first 500 rows).
    sample_lines = []
    with path.open(encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if i >= 500 or not line.strip():
                break
            sample_lines.append(line)
    from . import dispatch
    legs = [("main", {"datasets": [{"roles_to_train": roles}],
                      "sequence_len": cfg.get("sequence_len", 4096)})]
    guard = dispatch.loss_mask_guard(legs, sample_lines)
    share = (100.0 * trainable_chars / total_chars) if total_chars else 0.0
    ans_share = ((100.0 * answer_chars / trainable_chars)
                 if trainable_chars else 0.0)
    ctx_share = ((100.0 * leading_ctx_chars / trainable_chars)
                 if trainable_chars else 0.0)
    verdict = "context_as_target" if guard else "ok"
    advice = []
    if guard:
        advice.append("Repackage rows user-shape [user(ctx + blank line + "
                      "question), assistant(gold)] or mask the leading "
                      "context turn from loss.")
    elif share > 50:
        advice.append(f"trainable share {share:.1f}% is high — confirm the "
                      "model is not being trained on context/filler tokens.")
    else:
        advice.append("single-assistant/answer-only shape: trainable share "
                      "is consistent with loss-masked user-shape rows.")
    def _ts_out(ts: dict) -> dict:
        tc, trc = ts["total_chars"], ts["trainable_chars"]
        ac, cc = ts["answer_chars"], ts["leading_ctx_chars"]
        return {
            "rows": ts["rows"],
            "families": dict(ts["families"]),
            "shape_counts": dict(ts["shapes"]),
            "trainable_tokens_est": math.ceil(trc / 4),
            "total_tokens_est": math.ceil(tc / 4),
            "trainable_share_pct": round(100.0 * trc / tc, 2) if tc else 0.0,
            "answer_share_of_trainable_pct": (round(100.0 * ac / trc, 2)
                                              if trc else 0.0),
            "leading_context_share_of_trainable_pct": (round(100.0 * cc / trc, 2)
                                                       if trc else 0.0),
            "context_as_target_rows": ts["ctx_rows"],
        }

    return {
        "path": str(path),
        "rows_seen": rows,
        "partial": partial,
        "limit": limit,
        "recipe": str(recipe_path) if recipe_path else None,
        "recipe_metrics": {
            k: cfg.get(k) for k in
            ("base_model", "sequence_len", "num_epochs", "adapter",
             "lora_r", "learning_rate", "train_on_inputs")
            if k in cfg
        } | {"roles_to_train": roles},
        "shape_counts": dict(shapes),
        "assistant_turns_histogram": {
            str(k): v for k, v in collections.Counter(
                shape.count("assistant") for shape in shapes.elements()).items()
        },
        "role_chars": dict(role_chars),
        "estimate": {
            "method": "ceil(chars/4), no tokenizer in controller image",
            "total_tokens_est": math.ceil(total_chars / 4),
            "trainable_tokens_est": math.ceil(trainable_chars / 4),
            "answer_tokens_est": math.ceil(answer_chars / 4),
            "trainable_share_pct": round(share, 2),
            "answer_share_of_trainable_pct": round(ans_share, 2),
        },
        "by_task": {t: _ts_out(ts) for t, ts in sorted(task_stats.items())},
        "task_family_counts": dict(sorted(task_family_counts.items())),
        "context_as_target_rows": ctx_rows,
        "leading_context_share_of_trainable_pct": round(ctx_share, 2),
        "median_row_chars": (statistics.median(
            [len(l) for l in sample_lines]) if sample_lines else 0),
        "loss_mask": {"verdict": verdict, "guard": guard},
        "advice": advice,
    }


def training_metrics(run_id: str, log_text: str,
                     heartbeat: dict | None = None) -> dict:
    """Exact training-log metrics: tokens/trainable vs tokens/total,
    loss trajectory, grad norm, and the context_as_target warning."""
    pts = progress.parse_runlog(log_text or "")
    out: dict = {
        "run_id": run_id,
        "n_points": len(pts),
        "source": "run.log",
        "warnings": [],
    }
    if heartbeat:
        hb = dict(heartbeat)
        out["step"] = hb.get("step")
        out["total"] = hb.get("total")
        if out.get("step") is not None and out.get("total"):
            out["pct"] = round(100.0 * out["step"] / out["total"], 1)
    if not pts:
        out["warnings"].append({
            "code": "metrics_not_landed_yet",
            "message": "no axolotl metric dicts in run.log yet — wait for "
                       "the first logging step or inspect job_logs",
        })
        return out
    first, last = pts[0], pts[-1]
    losses = [float(p["loss"]) for p in pts
              if p.get("loss") not in (None, "")]
    out["first"] = first
    out["last"] = last
    if losses:
        out["loss"] = {
            "first": losses[0], "last": losses[-1],
            "min": min(losses), "max": max(losses),
            "last_gt_2x_min": losses[-1] > 2.0 * max(min(losses), 1e-9),
        }
        if math.isnan(losses[-1]) or math.isinf(losses[-1]):
            out["warnings"].append({
                "code": "non_finite_loss",
                "message": "last loss is NaN/Inf — stop and inspect the "
                           "recipe/data before burning more runtime",
            })
    def _latest(key):
        for p in reversed(pts):
            if p.get(key) is not None and p.get(key) != "":
                return p[key]
        return None

    # The final axolotl summary line has loss/train_loss only — tokens and
    # optimizer metrics live on the last per-step line. Read each latest
    # non-null value rather than only pts[-1].
    tr = _latest("tokens/trainable")
    tt = _latest("tokens/total")
    if tr is not None and tt:
        share = 100.0 * float(tr) / float(tt)
        out["tokens"] = {
            "trainable": int(float(tr)),
            "total": int(float(tt)),
            "trainable_share_pct": round(share, 2),
            "method": "exact from axolotl tokens/trainable ÷ tokens/total",
        }
        if share >= 50.0:
            out["warnings"].append({
                "code": "context_as_target_suspected",
                "message": f"tokens/trainable is {share:.1f}% of "
                           "tokens/total — the context is being supervised "
                           "(20261229: 89% => exec 5/50). Stop/retrain with "
                           "user-shape loss-masked rows.",
            })
        elif share <= 20.0:
            out["warnings"].append({
                "code": "answer_only_mask_likely",
                "message": f"tokens/trainable is {share:.1f}% of "
                           "tokens/total — consistent with loss-masked "
                           "user-shape answer-only training.",
            })
    for k in ("grad_norm", "learning_rate", "ppl", "epoch"):
        v = _latest(k)
        if v is not None:
            out[k] = v
    return out
