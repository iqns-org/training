"""Lane hygiene law tests (SPEC (ar)): deletion needs PROOF, deletes
verify, and the manifest is evidence — never a candidate."""
import json

from orchestrator import hygiene, storage


def _rows(*specs):
    return [{"run_id": rid, "state": st} for rid, st in specs]


TERMINAL = "done"          # any state outside budget.BILLED
OPEN = "running"


def test_classify_orphan_part_terminal_run_is_junk():
    keys = [("runs/dead1/artifacts.tar.gz.part", 900),
            ("runs/dead1/manifest.json", 10)]
    plan = hygiene.classify(keys, {}, {"dead1"}, set())
    assert [p["key"] for p in plan] == ["runs/dead1/artifacts.tar.gz.part"]


def test_classify_part_of_live_or_unknown_run_is_NOT_proof():
    keys = [("runs/live1/artifacts.tar.gz.part", 900),
            ("runs/ghost/artifacts.tar.gz.part", 900)]
    # live1 is OPEN (not in terminal_ids) and ghost has no ledger row at
    # all — absence of evidence is not proof of death; nothing dies here.
    plan = hygiene.classify(keys, {}, set(), set())
    assert plan == []


def test_classify_manifest_never_a_candidate():
    bad = {"a" * 64}
    keys = [("runs/r1/manifest.json", 10), ("runs/r1/artifacts.tar.gz", 500)]
    manifests = {"r1": {"artifacts": {
        "model.safetensors": {"size": 1, "sha256": "a" * 64}}}}
    plan = hygiene.classify(keys, manifests, {"r1"}, bad)
    assert [p["key"] for p in plan] == ["runs/r1/artifacts.tar.gz"]


def test_classify_bad_sha_needs_the_manifest_record():
    # no sha match -> keep; no manifest -> keep (unreadable != proof)
    keys = [("runs/r1/artifacts.tar.gz", 500)]
    ok = {"artifacts": {"model.safetensors": {"sha256": "b" * 64}}}
    assert hygiene.classify(keys, {"r1": ok}, {"r1"}, {"a" * 64}) == []
    assert hygiene.classify(keys, {}, {"r1"}, {"a" * 64}) == []
    hit = {"artifacts": {"model.safetensors": {"sha256": "a" * 64},
                         "adapter_model.safetensors": {"sha256": "c" * 64}}}
    plan = hygiene.classify(keys, {"r1": hit}, {"r1"}, {"a" * 64})
    assert len(plan) == 1 and "manifest records proven-bad" in plan[0]["reason"]


def test_classify_out_of_scope_prefixes_survive():
    keys = [("datasets/whatever.part", 1), ("toplevel.part", 1),
            ("runs/nested", 1)]
    assert hygiene.classify(keys, {"n": None}, {"n"}, {"z" * 64}) == []


def _wire(monkeypatch, keys, manifests, rows, head_after=404):
    deleted = []

    class FakeLedger:
        def list(self, *a, **k):
            return rows

    monkeypatch.setattr(storage, "vol_list", lambda prefix: list(keys))
    monkeypatch.setattr(storage, "vol_get",
                        lambda k: (json.dumps(manifests[k.split('/')[1]])
                                   if k in [f"runs/{r}/manifest.json"
                                            for r in manifests] else None))
    monkeypatch.setattr(storage, "vol_del",
                        lambda k: (deleted.append(k) or True))
    monkeypatch.setattr(storage, "vol_head", lambda k: head_after)
    return deleted, FakeLedger


def test_sweep_dry_run_touches_nothing(monkeypatch):
    deleted, FakeLedger = _wire(
        monkeypatch, [("runs/dead1/artifacts.tar.gz.part", 900)], {},
        _rows(("dead1", TERMINAL)))
    out = hygiene.sweep(apply=False, led=FakeLedger())
    assert deleted == [] and out["apply"] is False
    assert len(out["plan"]) == 1


def test_sweep_apply_verifies_and_counts_freed(monkeypatch):
    deleted, FakeLedger = _wire(
        monkeypatch, [("runs/dead1/artifacts.tar.gz.part", 900)], {},
        _rows(("dead1", TERMINAL)))
    out = hygiene.sweep(apply=True, led=FakeLedger())
    assert deleted == ["runs/dead1/artifacts.tar.gz.part"]
    assert out["deleted"] == deleted and out["freed_bytes"] == 900
    assert out["unverified"] == []


def test_unverified_delete_is_never_a_success(monkeypatch):
    # verify-after-delete law: HEAD still answers 200 after DELETE ->
    # reported as failure, bytes NOT counted as freed
    deleted, FakeLedger = _wire(
        monkeypatch, [("runs/dead1/artifacts.tar.gz.part", 900)], {},
        _rows(("dead1", TERMINAL)), head_after=200)
    out = hygiene.sweep(apply=True, led=FakeLedger())
    assert out["deleted"] == [] and out["freed_bytes"] == 0
    assert out["unverified"] == ["runs/dead1/artifacts.tar.gz.part"]


def test_sweep_bad_sha_reads_manifest_from_lane(monkeypatch):
    sha = "e" * 64
    deleted, FakeLedger = _wire(
        monkeypatch, [("runs/r1/artifacts.tar.gz", 1_300_000_000),
                      ("runs/r1/manifest.json", 40)],
        {"r1": {"artifacts": {"model.safetensors": {"sha256": sha}}}},
        _rows(("r1", TERMINAL)))
    out = hygiene.sweep(bad_shas=[sha], apply=True, led=FakeLedger())
    assert out["deleted"] == ["runs/r1/artifacts.tar.gz"]
    assert out["freed_bytes"] == 1_300_000_000
    # the manifest itself was never a delete candidate
    assert "runs/r1/manifest.json" not in deleted


# ------------------------------------------------- capacity governance --


def test_lane_refusal_math():
    # room proven -> None; at/above headroom exactly passes (strict <)
    assert hygiene.lane_refusal(1.6e9, 30, 2.0) is None
    assert hygiene.lane_refusal(29.0e9, 30, 1.0) is None
    why = hygiene.lane_refusal(29.0e9, 30, 2.0)
    assert why and "headroom" in why and "qtrain space" in why


def test_pressure_inert_when_cap_undeclared(monkeypatch):
    # e0ecdf lesson the OTHER way: refusing on arithmetic over NOTHING
    # would strand every submission on a box without .env — and the
    # gate must not even LIST (no network) when the cap is unknown.
    monkeypatch.delenv("QTRAIN_VOLUME_GB", raising=False)
    calls = []
    monkeypatch.setattr(storage, "vol_list",
                        lambda p: (calls.append(p), [])[1])
    assert hygiene.pressure_check() is None
    assert calls == []


def test_pressure_armed_refuses_below_headroom(monkeypatch):
    monkeypatch.setenv("QTRAIN_VOLUME_GB", "3")
    monkeypatch.setenv("QTRAIN_LANE_HEADROOM_GB", "1")
    monkeypatch.setattr(storage, "vol_list",
                        lambda p: [("runs/x/artifacts.tar.gz", int(2.5e9))])
    why = hygiene.pressure_check()
    assert why and "headroom" in why
    monkeypatch.setenv("QTRAIN_VOLUME_GB", "30")
    assert hygiene.pressure_check() is None


class _Led:
    def __init__(self, rows):
        self._rows = rows

    def list(self, *a, **k):
        return self._rows


def test_stale_datasets_verdicts(tmp_path, monkeypatch):
    now, D = 1_800_000_000.0, 86400.0
    dated = [
        (f"datasets/construction/{'a' * 16}/train.jsonl", 10, now - 30 * D),
        (f"datasets/construction/{'b' * 16}/train.jsonl", 20, now - 30 * D),
        (f"datasets/construction/{'c' * 16}/train.jsonl", 30, now - 2 * D),
        (f"datasets/construction/{'d' * 16}/train.jsonl", 40, 0.0),
        (f"datasets/opencode/{'e' * 16}/x.jsonl", 50, now - 30 * D),
        ("datasets/construction/README.md", 5, now - 30 * D),
    ]
    rows = [{"run_id": "r1", "state": "done", "spec_json": json.dumps(
        {"domain": "construction", "dataset_sha": "a" * 64})}]
    monkeypatch.setattr(storage, "vol_list_dated", lambda p: list(dated))
    out = hygiene.stale_datasets(_Led(rows), max_age_d=14, now=now)
    v = {c["prefix"].split("/")[2][:1]: c["verdict"] for c in out}
    assert v == {"b": "stale", "c": "young", "d": "young", "e": "foreign"}
    # 'a' referenced -> not even reported; README -> not a generation
    assert set(v) == {"b", "c", "d", "e"}


def test_prune_stale_only_stale_and_verified(monkeypatch):
    bpre = f"datasets/construction/{'b' * 16}"
    epre = f"datasets/opencode/{'e' * 16}"
    stale = [{"prefix": bpre, "verdict": "stale"},
             {"prefix": epre, "verdict": "foreign"}]
    dated = [(f"{bpre}/train.jsonl", 20, 0.0),
             (f"{bpre}/holdout.jsonl", 7, 0.0),
             (f"{epre}/x.jsonl", 50, 0.0)]
    deleted = []
    monkeypatch.setattr(storage, "vol_list_dated", lambda p: list(dated))
    monkeypatch.setattr(storage, "vol_del",
                        lambda k: (deleted.append(k) or True))
    monkeypatch.setattr(storage, "vol_head", lambda k: 404)
    res = hygiene.prune_stale(stale, apply=True)
    assert res["deleted"] == [dated[0][0], dated[1][0]]
    assert res["freed_bytes"] == 27
    assert epre + "/x.jsonl" not in deleted          # foreign never dies
    assert res["skipped"] == [epre]


def test_space_apply_writes_receipt(tmp_path, monkeypatch):
    # one end-to-end pass: junk (.part under terminal run) + stale
    # dataset generation both die under the verify law; the receipt is
    # on disk (disk is the only ledger).
    now, D = 1_800_000_000.0, 86400.0
    keys = [("runs/dead1/artifacts.tar.gz.part", 900)]
    dated = keys + [(f"datasets/construction/{'b' * 16}/train.jsonl",
                     20, now - 30 * D)]
    monkeypatch.setattr(storage, "vol_list", lambda p: list(keys))
    monkeypatch.setattr(storage, "vol_list_dated", lambda p: list(dated))
    monkeypatch.setattr(storage, "vol_get", lambda k: None)
    monkeypatch.setattr(storage, "vol_del", lambda k: True)
    monkeypatch.setattr(storage, "vol_head", lambda k: 404)
    monkeypatch.setattr(hygiene, "ROOT", tmp_path)
    monkeypatch.setenv("QTRAIN_VOLUME_GB", "30")
    rows = [{"run_id": "dead1", "state": "done",
             "spec_json": json.dumps({"domain": "construction"})}]
    out = hygiene.space(max_age_d=14, apply=True, led=_Led(rows), now=now)
    assert out["junk_deleted"] + out["datasets_deleted"] == [
        "runs/dead1/artifacts.tar.gz.part",
        f"datasets/construction/{'b' * 16}/train.jsonl"]
    assert out["freed_bytes"] == 920
    import pathlib
    rec = pathlib.Path(out["receipt"])
    assert rec.exists() and "dead1" in rec.read_text()


def test_api_cap_gb_degrades_never_raises(monkeypatch):
    monkeypatch.setenv("RUNPOD_VOLUME_ID", "v1")
    import orchestrator.providers as provs

    class Boom:
        def volume_size(self, vid):
            raise RuntimeError("api renamed the field")
    monkeypatch.setattr(provs, "get_provider", lambda n: Boom())
    assert hygiene.api_cap_gb() is None
    monkeypatch.delenv("RUNPOD_VOLUME_ID")
    assert hygiene.api_cap_gb() is None
