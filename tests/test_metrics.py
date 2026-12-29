"""Decision metrics: dataset loss-mask estimate + run log tokens/trainable."""
import json

from orchestrator import metrics, progress


def _rows(kind):
    ctx = "x" * 3000
    gold = "MATCH IN <urn:kb:world> { } AS my:?v.\nRETURN my:?v."
    if kind == "assistant":
        msgs = [{"role": "assistant", "content": ctx},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": gold}]
    else:
        msgs = [{"role": "user", "content": ctx + "\n\nq"},
                {"role": "assistant", "content": gold}]
    return json.dumps({"messages": msgs}) + "\n"


def test_dataset_metrics_flags_assistant_context_and_passes_user_shape(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(_rows("assistant") * 6)
    m = metrics.dataset_metrics(bad)
    assert m["loss_mask"]["verdict"] == "context_as_target"
    assert m["estimate"]["trainable_share_pct"] > 90
    assert m["context_as_target_rows"] == 6
    assert m["assistant_turns_histogram"] == {"2": 6}
    good = tmp_path / "good.jsonl"
    good.write_text(_rows("user") * 6)
    g = metrics.dataset_metrics(good)
    assert g["loss_mask"]["verdict"] == "ok"
    assert g["context_as_target_rows"] == 0
    assert g["estimate"]["answer_share_of_trainable_pct"] == 100.0
    assert g["assistant_turns_histogram"] == {"1": 6}
    # per-task breakdown (new rows carry task:family buckets)
    tagged = tmp_path / "tagged.jsonl"
    rows = [json.loads(_rows("user")) for _ in range(3)]
    for r in rows:
        r["bucket"] = "nl2ir:graph-qa"
    rows += [{"bucket": "ir2nl:graph-qa",
              "messages": [{"role": "user", "content": "x" * 4000 + "\n\nq"},
                           {"role": "assistant", "content": "The graph derives the value: y."}]}]
    tagged.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    t = metrics.dataset_metrics(tagged)
    assert set(t["by_task"]) == {"nl2ir", "ir2nl"}
    assert t["by_task"]["nl2ir"]["rows"] == 3
    assert t["by_task"]["ir2nl"]["rows"] == 1
    assert t["task_family_counts"] == {"nl2ir:graph-qa": 3, "ir2nl:graph-qa": 1}
    assert t["by_task"]["nl2ir"]["answer_share_of_trainable_pct"] == 100.0


def test_training_metrics_exact_tokens_share_warnings():
    hi = ("{'loss': '0.3', 'epoch': '1', 'tokens/trainable': 7880155, "
          "'tokens/total': 8839168, 'grad_norm': '0.5', 'learning_rate': '1e-4'}\n")
    m = metrics.training_metrics("r1", hi, {"step": 10, "total": 20})
    assert m["tokens"]["trainable_share_pct"] == 89.15
    assert m["pct"] == 50.0
    assert m["warnings"][0]["code"] == "context_as_target_suspected"
    lo = ("{'loss': '1.2', 'epoch': '1', 'tokens/trainable': 120000, "
          "'tokens/total': 8000000}\n")
    l = metrics.training_metrics("r2", lo)
    assert l["tokens"]["trainable_share_pct"] == 1.5
    assert l["warnings"][0]["code"] == "answer_only_mask_likely"
    empty = metrics.training_metrics("r3", "still booting\n")
    assert empty["warnings"][0]["code"] == "metrics_not_landed_yet"


def test_progress_summary_carries_trainable_share():
    text = ("{'loss': '0.2', 'tokens/trainable': 7880155, "
            "'tokens/total': 8839168, 'grad_norm': '0.4'}\n")
    s = progress.metrics_summary(text)
    assert s["tokens_trainable"] == 7880155
    assert s["tokens_total"] == 8839168
    assert s["trainable_share_pct"] == 89.15
    pts = progress.parse_runlog(text)
    assert pts[0]["grad_norm"] == "0.4"
