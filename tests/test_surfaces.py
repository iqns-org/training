"""surfaces law tests (KB-LANE 15): the transfer cure is machinery, not
a prose promise — the twin is rebuildable from the shared tables,
variants are inert to the laws that matter (holdout split, family
parse, gold bytes), and the retrofit verb reports coverage instead of
assuming it."""
import hashlib
import importlib.machinery as mach
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT.parent / "corpora" / "bench"


def _load(name, filename):
    p = ROOT / "src" / filename
    spec = importlib.util.spec_from_file_location(
        name, str(p), loader=mach.SourceFileLoader(name, str(p)))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


surfaces = _load("surfaces", "surfaces.py")


def row(rid, bucket, prompt, gold="kb:x kb:p kb:y", ctx="@PREFIX facts"):
    return {"id": rid, "bucket": bucket,
            "messages": [{"role": "assistant", "content": ctx},
                         {"role": "user", "content": prompt},
                         {"role": "assistant", "content": gold}]}


# --------------------------------------------------------------- twin --


def test_twin_rebuild_byte_identical():
    """The diagnostic and the cure share ONE table set: regenerating
    every reworded prompt from surfaces must reproduce the shipped
    twin EXACTLY (receipts pin its staged sha, 3cde6a69…)."""
    if not (BENCH / "construction-reword-20261204.json").is_file():
        pytest.skip("twin not on disk")
    base = json.loads((BENCH / "construction.json").read_text())
    twin = json.loads(
        (BENCH / "construction-reword-20261204.json").read_text())
    assert len(base["questions"]) == len(twin["questions"])
    for a, b in zip(base["questions"], twin["questions"]):
        assert surfaces.reword(a["id"], a["prompt"]) == b["prompt"]


# ------------------------------------------------------------ variants --


def test_augment_row_invariants():
    r = row("graph/e/8b85-w7--qa#497", "graph-qa",
            "What is the label of the control-ppe?")
    vs = surfaces.augment_row(r, 3)
    assert len(vs) == 2
    assert [v["id"] for v in vs] == ["graph/e/8b85-w7--qa#497s1",
                                     "graph/e/8b85-w7--qa#497s2"]
    for v in vs:
        assert v["messages"][0] == r["messages"][0]        # ctx byte-stable
        assert v["messages"][-1] == r["messages"][-1]      # gold byte-stable
        assert v["bucket"] == r["bucket"]
        assert v["messages"][1]["content"] != r["messages"][1]["content"]
        assert "control-ppe" in v["messages"][1]["content"]
    # distinct surfaces, and the base row object never mutated
    assert vs[0]["messages"][1]["content"] != vs[1]["messages"][1]["content"]
    assert r["messages"][1]["content"] == \
        "What is the label of the control-ppe?"


def test_family_parse_survives_variant_stamp():
    import sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
    from orchestrator import dispatch
    # consumer parses (both current `#497s1` and twin-era `#497.s1`):
    for rid in ("x--qa#497s1", "x--abstain#868s2", "x--cfkg#1s1",
                "x--qa#497.s1", "x--abstain#868.s2"):
        fam = rid.rsplit("--", 1)[-1].split("#")[0]
        assert fam in ("qa", "abstain", "cfkg")
    # the slice cluster key folds every form back onto the base stamp:
    assert dispatch._surface_key('{"id": "x--qa#497s1"}') == "x--qa#497"
    assert dispatch._surface_key('{"id": "x--qa#497.s1"}') == "x--qa#497"
    assert dispatch._surface_key('{"id": "x--qa#497"}') == "x--qa#497"


def test_user_shape_seam_respected():
    """A 2-message user-shape row: ctx part (before the blank-line seam)
    is packaging — variants move the request, never the head. The
    rpartition semantics mirror holdout_key's seam law (c3d7027)."""
    r = {"id": "g/x--qa#2", "bucket": "graph-qa",
         "messages": [{"role": "user",
                       "content": "@PREFIX kb:facts here\n\nWhat is the "
                                  "type of the control-ppe?"},
                      {"role": "assistant", "content": "kb:x a kb:Type"}]}
    vs = surfaces.augment_row(r, 3)
    assert vs
    for v in vs:
        assert v["messages"][0]["content"].startswith(
            "@PREFIX kb:facts here\n\n")


def test_uncovered_row_gets_no_variants():
    r = row("g/x--qa#3", "qa",
            "Explain the history of the scaffolds directive in prose.")
    assert surfaces.augment_row(r, 3) == []


def test_forms_1_is_noop():
    r = row("g/x--qa#4", "qa", "What is the label of the control-ppe?")
    assert surfaces.augment_row(r, 1) == []


# ------------------------------------------------------- split safety --


def test_holdout_same_side_both_laws(monkeypatch):
    """THE law: every surface form of a fact lands on the same side of
    the holdout split as its base — under the template law (keys on
    ctx, untouched) and the gold law (keys on gold, untouched)."""
    synth = _load("synth_holdout", "synth.py")
    base = row("g/x--qa#9", "graph-qa",
               "What is the evidence of the whs-regs-clause-326?")
    vs = surfaces.augment_row(base, 3)
    assert vs, "this fixture must be a covered row for the law to bite"
    for law in ("template", "gold"):
        monkeypatch.setenv("QTRAIN_HOLDOUT_LAW", law)
        h0 = synth._is_holdout(json.dumps(base))
        for v in vs:
            assert synth._is_holdout(json.dumps(v)) == h0, (law, v["id"])


def test_line_fallback_guard(monkeypatch):
    """Empty ctx (template law) degenerates the bucket key to the whole
    line — variant bytes could then split differently. No augment."""
    monkeypatch.delenv("QTRAIN_HOLDOUT_LAW", raising=False)
    r = row("g/x--qa#10", "qa", "What is the label of the control-ppe?",
            ctx="")
    assert surfaces.augment_row(r, 3) == []


def test_recheck_veto_drops_variant():
    """An oracle that rejects the variant message vetoes it —
    verified-or-absent, never assumed."""
    r = row("g/x--qa#11", "qa", "What is the label of the control-ppe?")
    assert surfaces.augment_row(r, 3, recheck=lambda m: True)
    assert surfaces.augment_row(r, 3, recheck=lambda m: False) == []


# --------------------------------------------------------------- verb --


def test_cmd_augment_argv_path(tmp_path, capsys, monkeypatch):
    """The retrofit runs THROUGH main()'s argparse registration (argv
    path, not private call) and reports coverage honestly: covered rows
    get 3 forms, prose rows stay single, counts name the difference."""
    src = tmp_path / "graph-qa.jsonl"
    src.write_text("\n".join([
        json.dumps(row("g/x--qa#1", "qa",
                       "What is the label of the control-ppe?")),
        json.dumps(row("g/x--qa#2", "qa",
                       "Explain the scaffolds rule in prose please")),
    ]) + "\n")
    out = tmp_path / "aug"
    synth = _load("synth_augment", "synth.py")
    monkeypatch.setattr(synth, "TMP", tmp_path)   # no default-dir writes
    assert synth.main(["augment", str(src), "--forms", "3",
                       "--out", str(out)]) == 0
    rep = json.loads(capsys.readouterr().out)
    r = rep["graph-qa.jsonl"]
    assert r["bases"] == 2 and r["base_covered"] == 1
    assert r["variants_added"] == 2 and r["total_rows"] == 4
    rows = [json.loads(l) for l in
            (out / "graph-qa.jsonl").read_text().splitlines()]
    assert [x["id"] for x in rows] == ["g/x--qa#1", "g/x--qa#1s1",
                                        "g/x--qa#1s2", "g/x--qa#2"]


def test_retrofit_is_deterministic(tmp_path, capsys, monkeypatch):
    """Same inputs -> same bytes, twice (the dup-pod law's foundation:
    dataset sha stability). And forms=1 leaves base bytes only —
    default bundles stay byte-identical to today's."""
    src = tmp_path / "a.jsonl"
    src.write_text(json.dumps(row("g/x--qa#1", "qa",
                                  "What is the label of the control-ppe?"))
                   + "\n")
    synth = _load("synth_aug_det", "synth.py")
    monkeypatch.setattr(synth, "TMP", tmp_path)
    hashes = []
    for i in range(2):
        o = tmp_path / f"out{i}"
        synth.main(["augment", str(src), "--forms", "3", "--out", str(o)])
        capsys.readouterr()
        hashes.append(hashlib.sha256((o / "a.jsonl").read_bytes()).hexdigest())
    assert hashes[0] == hashes[1]
    o1 = tmp_path / "out1"
    synth.main(["augment", str(src), "--forms", "1", "--out", str(o1)])
    capsys.readouterr()
    assert (o1 / "a.jsonl").read_text().splitlines() == \
        [json.dumps(row("g/x--qa#1", "qa",
                        "What is the label of the control-ppe?"))]


def test_mcp_augment_tool_registered():
    import asyncio
    from mcp_trainer import server
    names = {t.name for t in asyncio.run(server.mcp.list_tools())}
    assert {"synth_augment", "synth_bundle"} <= names
