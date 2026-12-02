"""SPEC (az) trend machinery: paired stats, train-trace parsing,
sha-grouped trend. Pure python (stdlib) — the numbers ride the gated
artifacts, the math must be reproducible on a laptop."""
import json

import pytest

from orchestrator import quality
from orchestrator.ledger import Ledger


# ----------------------------------------------------------------- paired
def test_paired_stats_recovers_planted_shift():
    rng = __import__("random").Random(7)
    base = {f"r{i}": 2.0 + rng.random() for i in range(200)}
    persona = {k: v - 0.9 for k, v in base.items()}
    st = quality.paired_stats(persona, base)
    assert st["n"] == 200
    assert st["mean_delta"] == pytest.approx(-0.9, abs=0.02)
    assert all(d[0] < -0.5 and d[1] < -0.5
               for d in [st["ci95"]])
    assert st["persona_wins"] == 200 and st["sign_p"] < 1e-6
    # deterministic: identical CI across calls (seeded)
    assert quality.paired_stats(persona, base)["ci95"] == st["ci95"]


def test_paired_stats_edge_shapes():
    assert "error" in quality.paired_stats({"a": 1.0}, {"b": 2.0})
    tie = quality.paired_stats({"a": 1.0, "b": 2.0},
                               {"a": 1.0, "b": 2.0})
    assert tie["mean_delta"] == 0.0 and tie["ties"] == 2
    assert tie["sign_p"] == 1.0


# ------------------------------------------------------------------ trace
REAL_TRAIN_LINES = [
    # verbatim shape from runs/.../29ce66/run.log (loss QUOTED strings)
    "{'loss': '4.757', 'grad_norm': '5.987', 'learning_rate': '4e-05',"
    " 'ppl': '116.4', 'epoch': '0.01836'}",
    "{'loss': '3.937', 'grad_norm': '2.874', 'ppl': '51.28',"
    " 'epoch': '0.03671'}",
    "{'loss': '3.45', 'ppl': '31.49', 'epoch': '0.05507'}",
    "{'loss': '3.131', 'ppl': '22.89', 'epoch': '0.07343'}",
    "{'loss': '2.02', 'ppl': '7.53', 'epoch': '0.9'}",
    "{'loss': '1.61', 'ppl': '5.01', 'epoch': '1.8'}",
]


def test_parse_train_trace_reads_real_format():
    t = quality.parse_train_trace("\n".join(REAL_TRAIN_LINES))
    assert t["first"] == 4.757 and t["min"] == 1.61
    assert t["n"] == 6 and not t["plateau"]
    assert t["spikes"] == [] and t["shape"] == "fitting"


def test_parse_train_trace_spikes_stall_and_mangled():
    spiked = "\n".join(
        "{'loss': '%s', 'epoch': '0.%d'}" % ("1.6" if i != 4 else "2.6", i)
        for i in range(8))
    t = quality.parse_train_trace(spiked)
    assert len(t["spikes"]) == 1 and t["spikes"][0][0] == 5  # step idx

    stalled = "\n".join("{'loss': '0.550', 'epoch': '%d'}" % i
                        for i in range(30))
    t2 = quality.parse_train_trace(stalled)
    assert t2["plateau"] and t2["shape"] == "stalled"

    mangled = "prefix junk loss: 0.9155 step 12\n" * 5
    t3 = quality.parse_train_trace(mangled)
    assert t3["min"] == 0.9155 and t3["n"] == 5

    assert quality.parse_train_trace("nothing here")["short"] is True


def test_generalization_gap():
    g = quality.generalization_gap({"min": 0.7, "short": False}, 1.0575)
    assert g["gap"] == pytest.approx(0.3575)
    assert quality.generalization_gap({"short": True}, 1.0) is None
    assert quality.generalization_gap({"min": 0.5}, None) is None


# ------------------------------------------------------------------ trend
def _stage(led, tr, rid, kind="holdout"):
    return led.create("stage", {"kind": kind, "from_run": tr},
                      provider="runpod", run_id=rid)


def _put_holdout(tmp_path, rid, sha, loss, base=None, law=2,
                 rows=None, base_rows=None, with_log=True):
    d = tmp_path / "runs" / rid
    d.mkdir(parents=True)
    rep = {"holdout_loss": loss, "rows_scored": 10, "rows_total": 10,
           "tokens_scored": 500, "adapter": "merged",
           "holdout_sha256": sha, "holdout_law": law}
    if base is not None:
        rep["base_loss"] = base
    if rows:
        rep["row_nll"] = rows
    if base_rows:
        rep["base_row_nll"] = base_rows
    (d / "holdout.json").write_text(json.dumps(rep))
    if with_log:
        (d / "run.log").write_text(
            "{'loss': '2.5', 'epoch': '0.4'}\n"
            "{'loss': '1.8', 'epoch': '0.7'}\n"
            "{'loss': '1.2', 'epoch': '1'}\n")


def test_trend_groups_by_sha_and_declares_seams(tmp_path):
    led = Ledger(tmp_path / "ledger.db")
    tr = led.create("train", {"domain": "queer"}, provider="runpod")
    v2 = _stage(led, tr, "20261127-000000-v2aaa")
    v1 = _stage(led, tr, "20261101-000000-v1bbb")
    led.update(v2, state="done", artifact_uri="runs/x/a.tar.gz")
    led.update(v1, state="done", artifact_uri="runs/x/b.tar.gz")
    _put_holdout(tmp_path, v2, "5dca1c17" + "0" * 56, 1.0575, 3.7905, law=2)
    _put_holdout(tmp_path, v1, "0b33bcb5" + "0" * 56, 0.9178, 4.1088, law=1)
    rep = quality.trend_report("queer", led=led, root=tmp_path)
    assert {g["split_sha"] for g in rep["groups"]} == \
        {"5dca1c1700000000", "0b33bcb500000000"}
    assert rep["seams"], "two split shas must declare a seam"
    g2 = [g for g in rep["groups"] if g["split_sha"].startswith("5dca")][0]
    assert g2["rows"][0]["delta"] == pytest.approx(-2.733)
    assert g2["rows"][0]["pairing"] == "in-pod"
    assert g2["point_delta"] == pytest.approx(-2.733)
    assert g2["paired"] is None          # no row dumps -> NO fake CI
    assert {g["law"] for g in rep["groups"]} == {1, 2}


def test_trend_paired_ci_from_row_dumps(tmp_path):
    led = Ledger(tmp_path / "ledger.db")
    tr = led.create("train", {"domain": "queer"}, provider="runpod")
    rid = _stage(led, tr, "20261127-000001-pairx")
    led.update(rid, state="done", artifact_uri="x")
    persona = {f"r{i}": 2.0 + (i % 5) * 0.1 for i in range(30)}
    base = {k: v + 0.8 for k, v in persona.items()}
    _put_holdout(tmp_path, rid, "aa" * 32, 1.2, 2.0,
                 rows=persona, base_rows=base, with_log=False)
    rep = quality.trend_report("queer", led=led, root=tmp_path)
    st = rep["groups"][0]["paired"]
    assert st and st["run"] == rid
    assert st["n"] == 30 and st["mean_delta"] < -0.7
    assert st["ci95"][0] <= st["ci95"][1]


def test_trend_skips_never_launched_and_wrong_kind(tmp_path):
    """pre-launch refusals (no artifact_uri, no bytes) must NOT pollute
    skipped; merge-stage rows must not be tar-read at all."""
    led = Ledger(tmp_path / "ledger.db")
    tr = led.create("train", {"domain": "queer"}, provider="runpod")
    refused = _stage(led, tr, "20261127-000002-deady")   # pending, no uri
    m = _stage(led, tr, "20261127-000003-mearg", kind="merge")
    led.update(m, state="done", artifact_uri="runs/x/m.tar.gz")
    rep = quality.trend_report("queer", led=led, root=tmp_path)
    assert rep["groups"] == []
    assert rep["skipped"] == [], rep["skipped"]
    assert refused == "20261127-000002-deady"


def test_trend_local_tar_beats_raw_and_lane(tmp_path):
    """real harvest layout: holdout.json lives INSIDE the mirrored
    artifacts.tar.gz, not beside it."""
    import tarfile
    led = Ledger(tmp_path / "ledger.db")
    tr = led.create("train", {"domain": "queer"})
    rid = _stage(led, tr, "20261127-120000-tarux")
    led.update(rid, state="done", artifact_uri="x")
    d = tmp_path / "runs" / rid
    d.mkdir(parents=True)
    rep = {"holdout_loss": 1.5, "rows_scored": 7, "rows_total": 10,
           "tokens_scored": 300, "adapter": "merged",
           "holdout_sha256": "ee" * 32, "holdout_law": 2,
           "base_loss": 3.0}
    (d / "holdout.json").write_text(json.dumps(rep))   # decoy raw file
    import io
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = json.dumps({**rep, "rows_scored": 7,
                           "adapter": "merged"}).encode()
        ti = tarfile.TarInfo("holdout.json")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    (d / "artifacts.tar.gz").write_bytes(buf.getvalue())
    (d / "holdout.json").write_text(json.dumps({**rep, "holdout_loss": 9.9}))
    out = quality.trend_report("queer", led=led, root=tmp_path)
    row = out["groups"][0]["rows"][0]
    assert row["loss"] == 1.5 and row["where"] == "local-tar"


def test_trend_domain_scope_via_train(tmp_path):
    led = Ledger(tmp_path / "ledger.db")
    q = led.create("train", {"domain": "queer"})
    cog = led.create("train", {"domain": "cognition"})
    a = _stage(led, q, "20261127-100000-queux")
    b = _stage(led, cog, "20261127-100001-cogux")
    led.update(a, state="done", artifact_uri="x")
    led.update(b, state="done", artifact_uri="x")
    _put_holdout(tmp_path, a, "bb" * 32, 1.0, 2.0, with_log=False)
    _put_holdout(tmp_path, b, "cc" * 32, 1.0, 2.0, with_log=False)
    rep = quality.trend_report("queer", led=led, root=tmp_path)
    assert [g["rows"][0]["run"] for g in rep["groups"]] == [a]


def test_trend_attaches_curve(tmp_path):
    led = Ledger(tmp_path / "ledger.db")
    tr = led.create("train", {"domain": "queer"})
    rid = _stage(led, tr, "20261127-110000-curvx")
    led.update(rid, state="done", artifact_uri="x")
    _put_holdout(tmp_path, rid, "dd" * 32, 1.0575, 3.79, with_log=False)
    # the CURVE lives in the train ancestor's mirrored log, not the
    # stage's own (which holds only script prints)
    tl = tmp_path / "runs" / tr
    tl.mkdir(parents=True)
    (tl / "run.log").write_text(
        "{'loss': '2.5', 'epoch': '0.4'}\n"
        "{'loss': '1.8', 'epoch': '0.7'}\n"
        "{'loss': '1.2', 'epoch': '1'}\n")
    rep = quality.trend_report("queer", led=led, root=tmp_path)
    c = rep["groups"][0]["rows"][0]["curve"]
    assert c["min"] == 1.2 and c["train"] == tr
    assert c["gap"]["gap"] == pytest.approx(-0.1425)


def test_trend_refuses_oversized_tar_without_downloading(tmp_path,
                                                          monkeypatch):
    """(ba) OOM law: the size question must never cost a body read. A
    GB-scale merge tar (or any artifact past MAX_HOLDOUT_TAR) is
    declared oversized from HEAD/stat and NEVER downloaded — a dev
    probe that vol_get()ed a 1.6 GB tar to print its length is what
    killed shells under memory pressure this night."""
    led = Ledger(tmp_path / "ledger.db")
    tr = led.create("train", {"domain": "queer"})
    rid = _stage(led, tr, "20261128-000000-huget")
    led.update(rid, state="done", artifact_uri="runs/x/huge.tar.gz")

    reads = []

    def boom(key, *a, **k):
        reads.append(key)
        raise AssertionError("oversized tars must not be downloaded")
    monkeypatch.setattr(quality.storage, "vol_size",
                        lambda k: quality.MAX_HOLDOUT_TAR + 1)
    monkeypatch.setattr(quality.storage, "vol_get", boom)
    out = quality.trend_report("queer", led=led, root=tmp_path)
    assert reads == []
    assert out["groups"] == []
    assert out["skipped"] and "oversized" in out["skipped"][0]["why"]

    # local mirror path obeys the same ceiling (stat, no read)
    d = tmp_path / "runs" / rid
    d.mkdir(parents=True)
    tar = d / "artifacts.tar.gz"
    with tar.open("wb") as fh:
        fh.seek(quality.MAX_HOLDOUT_TAR)
        fh.write(b"\0")
    monkeypatch.setattr(quality.storage, "vol_size", lambda k: None)
    out2 = quality.trend_report("queer", led=led, root=tmp_path)
    assert out2["skipped"] and "oversized" in out2["skipped"][0]["why"]


# ---------------------------------------------------------------- evidence
def test_evidence_audit_classes_rows(tmp_path, monkeypatch):
    """(bc): manifest-claiming rows split three ways — lane-durable ok,
    lane-lost-but-local-mirror sole survivor RESTORE-FIRST, gone-from-both
    missing. The c7cde2 incident is exactly the middle class; this verb
    must never let it be discovered by a $0.43 GPU run again."""
    from orchestrator import evidence
    led = Ledger(tmp_path / "ledger.db")
    for rid, uri in (("r-ok", "runs/r-ok/artifacts.tar.gz"),
                     ("r-restore", "runs/r-restore/artifacts.tar.gz"),
                     ("r-missing", "runs/r-missing/artifacts.tar.gz")):
        led.create("stage", {"kind": "merge"}, provider="runpod", run_id=rid)
        led.update(rid, state="done", artifact_uri=uri)
    (tmp_path / "runs/r-restore").mkdir(parents=True)
    (tmp_path / "runs/r-restore/artifacts.tar.gz").write_bytes(b"x")

    def head(key):
        return 200 if key == "runs/r-ok/artifacts.tar.gz" else 404
    out = evidence.audit(led=led, root=tmp_path, head=head)
    assert out["ok"] == ["r-ok"]
    assert out["restore_first"] == ["r-restore"]
    assert out["missing"] == ["r-missing"]
    assert out["checked"] == 3
    # (cf-wall): a restore verdict is only actionable with its bytes —
    # ~100 MB restores ride a plain PUT, GB-class needs multipart or the
    # pod-mount path (the lane's upload asymmetry)
    assert out["restore_bytes"] == {"r-restore": 1}


def test_vol_put_file_streams_and_confirms_size(tmp_path, monkeypatch):
    """(ba)/(bc): restore = boto3 multipart upload_file (the only
    gateway-proven path for GB tars: single PUT dies at Cloudflare's
    body limit 413/524, raw-signer complete trips weak ETags) — the
    file path (never bytes) goes IN, and the verdict is HEAD
    content-length equality. Size disagreement = False: the caller
    must keep its only local copy."""
    from orchestrator import storage

    f = tmp_path / "artifacts.tar.gz"
    f.write_bytes(b"payload" * 1234)
    size = f.stat().st_size
    calls = {}

    class FakeS3:
        def upload_file(self, filename, bucket, key, Config=None):
            # filename (path), not bytes — streaming is the point
            calls["filename"] = filename
            calls["bucket"] = bucket
            calls["key"] = key
            from pathlib import Path as _P
            assert not isinstance(filename, bytes), "no bytes body"
            assert _P(filename).is_file(), "must read from disk"
            calls["chunked"] = Config is not None and \
                getattr(Config, "multipart_threshold", 0) >= 1

    monkeypatch.setattr(storage, "s3_client", lambda: FakeS3())
    monkeypatch.setattr(storage, "vol_size", lambda k: size)
    monkeypatch.setattr(storage, "vol_cfg", lambda: {
        "bucket": "quadra", "endpoint": "https://x", "key": "k",
        "secret": "s", "region": "r"})
    assert storage.vol_put_file("runs/x/artifacts.tar.gz", f) is True
    assert calls["filename"] == str(f)
    assert calls["bucket"] == "quadra" and calls["chunked"]

    # a 200 whose content-length lies is NOT a durable restore
    monkeypatch.setattr(storage, "vol_size", lambda k: size - 1)
    assert storage.vol_put_file("runs/x/artifacts.tar.gz", f) is False

    # the (ba) law, source-pinned: no whole-file slurp in the restore
    import inspect
    body = inspect.getsource(storage.vol_put_file)
    assert "read_bytes" not in body
