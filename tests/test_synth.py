"""synth wave-1 + wave-2 engine: mutation/DPO/abstain/audit (FRAMEWORK §4b, §10).

The scenarios tree is rebuilt per test from minimal nl-to-ir templates so
tests never depend on the sibling corpora checkout. t01 exercises the
wave-1 text rules; t02 (MATCH AS handle, BIND literal, CALL with declared
ONE param, EMIT, indented WRITE, TYPE/EVENT/CAPABILITY decls) exercises
every wave-2 AST-dependent family.
"""
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def synth():
    spec = importlib.util.spec_from_file_location("synth", ROOT / "src" / "synth.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NL_TO_IR = {
    "id": "nl-to-ir/t01",
    "label": "nl-to-ir t01",
    "comment": "two-role lookup",
    "system": "nl-to-ir",
    "variants": {
        "domain": [{
            "item": "my:doc", "edge1": "ai:origin", "first": "my:depotA",
            "edge2": "ai:destination", "second": "my:depotB",
            "role1": "origin", "role2": "destination", "text": "document",
        }],
        "phrasing": [
            "Return the document's origin and destination as a list.",
            "Build a two-element result: origin then destination.",
        ],
    },
    "messages": [
        {"role": "assistant", "content":
         "PREFIX my: <http://example.org/entity/>.\n"
         "PREFIX ai: <http://example.org/property/>.\n"
         "WORLD {\n"
         "    my:doc ai:origin my:depotA .\n"
         "    my:doc ai:destination my:depotB .\n"
         "}\n"
         "MEMORY {}"},
        {"role": "user", "content": "{phrasing}"},
        {"role": "assistant", "content":
         "READ WORLD my:doc ai:origin my:?first . ONE.\n"
         "READ WORLD my:doc ai:destination my:?second . ONE.\n"
         "BIND my:?pair = [my:?first, my:?second].\n"
         "RETURN my:?pair."},
    ],
    "assert": {
        "valid": True, "world_add": [], "world_delete": [],
        "memory_add": [], "memory_delete": [], "emitted": [],
        "returned": ["{domain.first}", "{domain.second}"],
    },
}

WAVE2_FIRST = (
    "PREFIX my: <http://example.org/entity/>.\n"
    "PREFIX ai: <http://example.org/property/>.\n"
    "TYPE my:Thing.\n"
    "EVENT ai:Logged.\n"
    "CAPABILITY ai:inspect(my:?t : my:Thing ONE).\n"
    "WORLD {\n    my:box ai:temp my:Warm .\n}\nMEMORY {}")
WAVE2_STMTS = (
    "MATCH WORLD {\n    my:box ai:temp my:?t .\n} AS my:?all.\n"
    "BIND my:?n = 14.\n"
    "CALL ai:inspect(my:?t).\n"
    "BRANCH {\n    WHEN my:?n < 12 THEN {\n"
    "        WRITE WORLD {\n            my:box ai:flag my:Low .\n        }.\n"
    "        EMIT ai:Logged(my:?n).\n        RETURN my:box.\n    }\n"
    "    ELSE {\n        RETURN my:box.\n    }\n}")

WAVE2 = {
    "id": "nl-to-ir/t02",
    "label": "nl-to-ir t02",
    "comment": "threshold + capability + effect shapes for wave 2 rules",
    "system": "nl-to-ir",
    "variants": {
        "domain": [{"x": "1"}],
        "phrasing": [
            "Flag the box when its count is below 12 and return it.",
            "Below 12, mark the box Low and log; return the box.",
        ],
    },
    "messages": [
        {"role": "assistant", "content": WAVE2_FIRST},
        {"role": "user", "content": "{phrasing}"},
        {"role": "assistant", "content": WAVE2_STMTS},
    ],
    "assert": {"valid": True},
}


@pytest.fixture()
def tree(tmp_path, synth):
    scen = tmp_path / "scenarios"
    (scen / "nl-to-ir").mkdir(parents=True)
    (scen / "nl-to-ir" / "t01.json").write_text(json.dumps(NL_TO_IR))
    (scen / "nl-to-ir" / "t02.json").write_text(json.dumps(WAVE2))
    out = tmp_path / "derived"
    tmp = tmp_path / "tmp-synth"
    return scen, out, tmp


def run(synth, argv):
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = synth.main(argv)
    return code, json.loads(buf.getvalue())


def test_source_selection(synth, tree):
    scen, out, tmp = tree
    sources = list(synth.iter_sources(scen, synth.SOURCE_SYSTEMS, 0))
    assert len(sources) == 4                       # 2 phrasings × 2 templates


def test_derive_emits_verified_templates(synth, tree):
    scen, out, tmp = tree
    code, stats = run(synth, ["derive", "--scenarios", str(scen),
                              "--out", str(out), "--tmp", str(tmp)])
    assert code == 0
    assert stats["candidates"] > 0
    assert stats["accepted"], "at least one error class must be reachable"
    assert stats["preflight_fail"] == []
    accepted = set(stats["accepted"])
    # wave 1 — the text-rule families
    assert {"E1_DUP_PREFIX", "E2_UNBOUND", "E3_REDEFINE"} <= accepted
    # wave 2 — every AST-dependent family fires on the t02 shape
    assert {"E4_TYPE_MISMATCH", "E4_TYPE_CYCLE", "E5_CARD_MISMATCH",
            "E6_UNREACHABLE", "E7_IMMUTABLE_SCOPE", "E7_EFFECT_IN_PROJECTION",
            "E1_DUP_TYPE", "E1_DUP_EVENT", "E1_DUP_CAPABILITY"} <= accepted, \
        f"missing: {accepted ^ {'E4_TYPE_MISMATCH', 'E4_TYPE_CYCLE', 'E5_CARD_MISMATCH', 'E6_UNREACHABLE', 'E7_IMMUTABLE_SCOPE', 'E7_EFFECT_IN_PROJECTION', 'E1_DUP_TYPE', 'E1_DUP_EVENT', 'E1_DUP_CAPABILITY'}}"
    # declaration-tier codes are diagnosis-only (no statements-only repair
    # contract exists); statement-tier codes are repairable
    assert {"E4_TYPE_CYCLE", "E7_EFFECT_IN_PROJECTION", "E1_DUP_TYPE"} \
        <= set(stats["no_repair"])
    # wave 3 — inject-then-break families fire on any source; nested E6
    assert {"E6_PARALLEL_ARITY", "E6_BAD_TIMEOUT"} <= accepted, accepted


def test_each_mutant_carries_exactly_the_intended_error(synth, tree):
    scen, out, tmp = tree
    run(synth, ["derive", "--scenarios", str(scen), "--out", str(out),
                "--tmp", str(tmp)])
    checked = 0
    for path in (out / "invalid-program").glob("*.json"):
        rec = json.loads(path.read_text())
        assert rec["system"] == "invalid-program"
        for messages, expected in synth.check.expansions(rec):
            _doc, rep = synth.validate(messages[0]["content"])
            assert rep is not None and not rep["valid"]
            assert [e["code"] for e in rep["errors"]] == \
                [expected["errors"][0]["code"]], path.name
            assert not rep["warnings"]
            assert expected["errors"][0]["code"] in messages[2]["content"]
            checked += 1
    assert checked >= 8
    for path in (out / "repair").glob("*.json"):
        rec = json.loads(path.read_text())
        assert rec["input_error"] in rec["messages"][0]["content"]
        for messages, _ in synth.check.expansions(rec):
            assert messages[2]["content"].strip()
            fixed = synth.check.document(
                synth.check.context_nodes(synth.validate(messages[0]["content"])[0])
                + synth.ir.parse(messages[2]["content"])["body"])
            rep2 = synth.sanity.validate_ast(fixed, strict=True)
            assert rep2["valid"] and not rep2["warnings"], (path.name, rep2["errors"])


def test_inject_families_shape_free(synth, tmp_path):
    """Wave 4: E4/E5/dup-block families fire even on a source WITHOUT the
    fixture shapes — the rules inject them (real corpus had zero of those
    shapes before this)."""
    scen = tmp_path / "scenarios"
    (scen / "nl-to-ir").mkdir(parents=True)
    (scen / "nl-to-ir" / "t01.json").write_text(json.dumps(NL_TO_IR))
    out = tmp_path / "derived"
    tmp = tmp_path / "tmp-synth"
    code, stats = run(synth, ["derive", "--scenarios", str(scen),
                              "--out", str(out), "--tmp", str(tmp)])
    assert code == 0 and stats["preflight_fail"] == []
    accepted = set(stats["accepted"])
    assert {"E4_TYPE_MISMATCH", "E5_CARD_MISMATCH",
            "E1_DUP_PLAN", "E1_DUP_PROJECTION"} <= accepted, accepted
    # DPO pairs only from ctx-identical mutants: every rejected is truly
    # invalid under the ORIGINAL context, every chosen valid
    for line in (tmp / "dpo.jsonl").read_text().splitlines():
        pair = json.loads(line)
        chosen = synth._full(pair["messages"][0]["content"],
                             pair["messages"][2]["content"])
        rejected = synth._full(pair["messages"][0]["content"],
                               pair["rejected"]["messages"][2]["content"])
        assert synth.is_valid_program(chosen)
        assert not synth.is_valid_program(rejected)


def test_p23_dpo_pairs(synth, tree):
    scen, out, tmp = tree
    run(synth, ["derive", "--scenarios", str(scen), "--out", str(out),
                "--tmp", str(tmp)])
    lines = (tmp / "dpo.jsonl").read_text().splitlines()
    assert lines
    for line in lines:
        pair = json.loads(line)
        chosen = synth._full(pair["messages"][0]["content"],
                             pair["messages"][2]["content"])
        rejected = synth._full(pair["messages"][0]["content"],
                               pair["rejected"]["messages"][2]["content"])
        assert synth.is_valid_program(chosen)
        assert not synth.is_valid_program(rejected)


def test_codes_filter(synth, tree):
    scen, out, tmp = tree
    code, stats = run(synth, ["derive", "--scenarios", str(scen),
                              "--out", str(out), "--tmp", str(tmp),
                              "--codes", "E5_CARD_MISMATCH"])
    assert code == 0
    assert set(stats["accepted"]) == {"E5_CARD_MISMATCH"}
    assert list((out / "invalid-program").glob("*e5_card_mismatch*"))
    assert not list((out / "invalid-program").glob("*e7_immutable_scope*"))


def test_abstain_rows_are_not_derivable(synth, tree):
    scen, out, tmp = tree
    code, stats = run(synth, ["abstain", "--scenarios", str(scen),
                              "--out", str(out)])
    assert code == 0
    assert stats["accepted"] >= 1
    for path in (out / "abstain").glob("*.json"):
        rec = json.loads(path.read_text())
        # r4 law: the template carries a placeholder; the LESSON is
        # the expansion. Every composed gold starts with NOT DERIVABLE
        # and the old catchphrase is banned outright.
        for messages, _exp in synth.check.expansions(rec):
            gold = messages[2]["content"]
            assert gold.startswith("NOT DERIVABLE"), gold
            assert "fact required to answer is absent" not in gold
        assert synth.preflight(rec) == []


def test_rows_expansion(synth, tree):
    scen, out, tmp = tree
    run(synth, ["derive", "--scenarios", str(scen), "--out", str(out),
                "--tmp", str(tmp)])
    code, written = run(synth, ["rows", "--out", str(out),
                                "--rows-out", str(tmp)])
    assert code == 0 and written
    total = 0
    for path in (tmp / "rows").glob("*.jsonl"):
        lines = [json.loads(l) for l in path.read_text().splitlines()]
        assert all(set(l) == {"messages"} and [m["role"] for m in l["messages"]]
                   == ["assistant", "user", "assistant"] for l in lines)
        total += len(lines)
    assert total > 0


def test_audit_runs(synth, tree):
    scen, out, tmp = tree
    code, report = run(synth, ["audit", "--scenarios", str(scen),
                               "--out", str(tmp / "audit.json")])
    assert code == 0
    assert report["templates"] == 2
    assert report["coverage_by_system"]["nl-to-ir"] == 2
    assert (tmp / "audit.json").is_file()


TTL = """\
@PREFIX my: <http://example.org/entity/> .
@PREFIX ai: <http://example.org/property/> .
my:site1 ai:hasStatus my:Active .
my:site1 ai:inspectedBy my:inspector7 .
my:inspector7 ai:holdsCert "Class-A" .
my:inspector7 ai:yearsExp 12 .
my:inspector7 ai:worksFor my:firm3 .
my:firm3 ai:accredited my:iso9001 .
my:site1 ai:riskScore 7 .
"""


def test_graph_bridge_templates(synth, tree, tmp_path):
    scen, out, _tmp = tree
    ttl = tmp_path / "site-register.ttl"
    ttl.write_text(TTL)
    code, stats = run(synth, ["graph", str(ttl), "--domain", "construction",
                              "--out", str(out)])
    assert code == 0 and stats["templates"] >= 4 and stats["skipped"] == 0
    assert stats["preflight_fail"] == []

    qa = json.loads((out / "nl-to-ir" / "site-register--qa.json").read_text())
    assert qa["system"] == "nl-to-ir"
    # answers are RECOMPUTED (P3): every expansion executes clean, and the
    # literal object types survive (int stays int, "Class-A" stays str)
    seen = set()
    for messages, expected in synth.check.expansions(qa):
        synth.check.check_record(qa, messages, expected)
        seen.add(str(expected["returned"]))
    assert any("12" in s for s in seen) and any("Class-A" in s for s in seen)
    # hop chain site1 -> inspector7 -> cert exists
    hops = json.loads((out / "nl-to-ir" / "site-register--hops.json").read_text())
    mids = {e["mid"] for e in hops["variants"]["domain"]}
    assert "my:inspector7" in mids
    # hop-3 (r3 depth ladder): site1 -> inspector7 -> firm3 -> iso9001
    h3f = out / "nl-to-ir" / "site-register--hops3.json"
    assert h3f.is_file(), stats
    h3 = json.loads(h3f.read_text())
    assert {"mid": "my:inspector7", "mid2": "my:firm3",
            "obj": "my:iso9001"} in [
        {k: e[k] for k in ("mid", "mid2", "obj")}
        for e in h3["variants"]["domain"]]
    for messages, expected in synth.check.expansions(h3):
        synth.check.check_record(h3, messages, expected)
    # CFKG: every edited fact's answer is the ALTERNATE, never the original
    cf = json.loads((out / "nl-to-ir" / "site-register--cfkg.json").read_text())
    assert cf["variants"]["domain"]
    for e in cf["variants"]["domain"]:
        assert e["obj"] != e["orig"], e
        # numeric edits preserve type (native+100), qname edits pick a
        # different entity from the graph pool
    for messages, expected in synth.check.expansions(cf):
        synth.check.check_record(cf, messages, expected)
    ab = json.loads((out / "abstain" / "site-register--abstain.json").read_text())
    assert synth.preflight(ab) == []


def test_manifest_bundle(synth, tree, tmp_path, monkeypatch):
    scen, out, tmp = tree
    run(synth, ["derive", "--scenarios", str(scen), "--out", str(out),
                "--tmp", str(tmp)])
    code, man = run(synth, ["manifest", "--out", str(out)])
    assert code == 0
    assert man["corpus_id"].startswith("derived@") and man["count"] >= 8
    assert set(man["oracles"]) == set(synth.ORACLE_FILES)
    monkeypatch.setattr(synth, "DATA_ROOT", tmp_path)
    code, bun = run(synth, ["bundle", "--domain", "cognition",
                            "--out", str(out), "--dpo", str(tmp / "dpo.jsonl")])
    assert code == 0 and bun["rows"] > 0
    dest = tmp_path / "datasets" / "cognition"
    assert sorted(p.name for p in dest.iterdir()) == \
        ["diagnosis.jsonl", "repair.jsonl"]
    # R1: preference rows live in their OWN dataset domain (prepare-domain
    # merges everything in a dir — chosen/rejected must not leak into SFT)
    pdest = tmp_path / "datasets" / "cognition-dpo"
    pref = json.loads((pdest / "preference.jsonl").read_text().splitlines()[0])
    assert set(pref) == {"chosen", "rejected"}
    assert [m["role"] for m in pref["chosen"]] == \
        ["assistant", "user", "assistant"]
    first = json.loads((dest / "diagnosis.jsonl").read_text().splitlines()[0])
    assert [m["role"] for m in first["messages"]] == \
        ["assistant", "user", "assistant"]


def test_graph_bridge_multivalue_cardinality(synth, tree, tmp_path):
    """Cardinality law (measured 2026-12-01, first REAL fleet graph —
    KB-LANE demo): scalar ONE. families may only use (s,p) pairs with a
    UNIQUE object; multi-valued pairs (one hazard → many controls) are
    filtered, never emitted as gold the evaluator would refuse."""
    scen, out, _tmp = tree
    ttl = tmp_path / "multi.ttl"
    ttl.write_text(
        "@prefix my: <http://example.org/entity/> .\n"
        "@prefix ai: <http://example.org/property/> .\n"
        "my:h1 ai:controls my:c1 .\n"
        "my:h1 ai:controls my:c2 .\n"      # multi-valued (s,p): not scalar-safe
        "my:h2 ai:controls my:c3 .\n"
    )
    code, stats = run(synth, ["graph", str(ttl), "--domain", "construction",
                              "--out", str(out)])
    assert code == 0 and stats["preflight_fail"] == []      # clean, not broken
    qa = json.loads((out / "nl-to-ir" / "multi--qa.json").read_text())
    pairs = {(e["subj"], e["pred"]) for e in qa["variants"]["domain"]}
    assert ("my:h1", "ai:controls") not in pairs           # 2-row pair dropped
    assert ("my:h2", "ai:controls") in pairs               # unique pair kept


def test_graph_bridge_all_multivalue_refuses_cleanly(synth, tree, tmp_path):
    scen, out, _tmp = tree
    ttl = tmp_path / "allmulti.ttl"
    ttl.write_text(
        "@prefix my: <http://example.org/entity/> .\n"
        "@prefix ai: <http://example.org/property/> .\n"
        "my:h1 ai:controls my:c1 .\n"
        "my:h1 ai:controls my:c2 .\n"
    )
    code, stats = run(synth, ["graph", str(ttl), "--domain", "construction",
                              "--out", str(out)])
    assert code == 0
    # 2026-12-02 EACH law: the pair is still refused by the ONE. families
    # (qa/hops/cfkg/abstain stay 0), but the multi-valued pair now HAS A
    # HOME — exactly one --each template lands, gold = the full set.
    assert stats["templates"] == 1
    assert stats["preflight_fail"] == []    # verified, not silently broken
    rec = json.loads((out / "nl-to-ir" / "allmulti-w0--each.json"
                      if (out / "nl-to-ir" / "allmulti-w0--each.json").exists()
                      else out / "nl-to-ir" / "allmulti--each.json").read_text())
    assert rec["id"].endswith("--each")
    assert rec["assert"]["returned"] == "{domain.set}"
    assert rec["variants"]["domain"][0]["set"] == ["my:c1", "my:c2"]


# ── reading discipline + set families (2026-12-02 improvement pass) ────

DIVS = (
    "@prefix kb: <urn:kb:entity#> .\n"
    "@prefix kbv: <urn:kb:vocab#> .\n"
    "kb:div_b kbv:has_member_part kb:sec_1 .\n"
    "kb:div_b kbv:has_member_part kb:sec_2 .\n"
    "kb:div_b kbv:has_member_part kb:sec_3 .\n"
    "kb:sec_1 kbv:heading \"Part one\" .\n"
    "kb:sec_2 kbv:heading \"Part two\" .\n"
    "kb:sec_3 kbv:heading \"Part three\" .\n"
)


def test_each_family_lands_full_set(synth, tree, tmp_path):
    """Multi-valued pairs are the STRUCTURE of law graphs (one division,
    many parts). The each family templates them; gold = the complete
    sorted object set via the v2 COLLECT fold (KB-LANE §10 — the
    EVENT/EACH/EMIT loop it replaced is retired grammar)."""
    scen, out, tmp = tree
    ttl = tmp_path / "divs.ttl"
    ttl.write_text(DIVS)
    code, stats = run(synth, ["graph", str(ttl), "--domain", "construction",
                              "--out", str(out)])
    assert code == 0 and stats["preflight_fail"] == []
    rec = json.loads((out / "nl-to-ir" / "divs--each.json").read_text())
    entry = rec["variants"]["domain"][0]
    assert entry["subj"] == "kb:div_b" and entry["pred"] == "kbv:has_member_part"
    assert entry["set"] == ["kb:sec_1", "kb:sec_2", "kb:sec_3"]
    assert rec["assert"]["returned"] == "{domain.set}"
    prog = rec["messages"][2]["content"]
    assert "MATCH IN <urn:kb:world>" in prog
    assert "COLLECT my:?v AS my:?set.\nRETURN my:?set." in prog
    assert "EVENT" not in prog and "EACH" not in prog and "EMIT" not in prog
    ctx = rec["messages"][0]["content"]
    assert "@PREFIX kb:" in ctx and "IQ <urn:kb:world> {" in ctx
    assert "WORLD {" not in ctx and "MEMORY" not in ctx   # v1 face dead


def test_decoys_join_ctx_not_gold(synth, tree, tmp_path):
    """Sibling-window facts enter the ctx (reading past near-twins is the
    skill) but never the gold entries (subjects stay window-pure)."""
    scen, out, tmp = tree
    ttl = tmp_path / "wide.ttl"
    ttl.write_text("@prefix kb: <urn:kb:entity#>.\n@prefix kbv: <urn:kb:vocab#>.\n"
                   + "".join(f"kb:s{i} kbv:p kb:o{i} .\n" for i in range(8))
                   + "".join(f"kb:t{i} kbv:q kb:u{i} .\n" for i in range(8)))
    code, stats = run(synth, ["graph", str(ttl), "--domain", "construction",
                              "--max-facts", "8", "--out", str(out)])
    assert code == 0 and stats["preflight_fail"] == []
    qa0 = json.loads((out / "nl-to-ir" / "wide-w0--qa.json").read_text())
    ctx0 = qa0["messages"][0]["content"]
    assert any(f"kb:t{i}" in ctx0 for i in range(8))  # decoys joined w0
    subs = {e["subj"] for e in qa0["variants"]["domain"]}
    assert all(s.startswith("kb:s") for s in subs)   # gold stayed pure


def test_fuse_blends_two_docs(synth, tree, tmp_path):
    """The P13 blend: clause 5.4 lives in two documents; fusion joins
    them with sameAs + per-member sourceDoc strings, and the which-docs
    SET, the hop-through, and the join-cut abstain all gold-verify."""
    scen, out, tmp = tree
    src = tmp_path / "graphs"
    src.mkdir()
    (src / "iso-a.ttl").write_text(
        "@prefix kb: <urn:kb:entity#>.\n@prefix kbv: <urn:kb:vocab#>.\n"
        "@prefix rdfs: <http://x/rdf-schema#>.\n"
        "kb:consult rdfs:label \"5.4 worker consultation\" .\n"
        "kb:consult kbv:requires kb:records .\n")
    (src / "iso-b.ttl").write_text(
        "@prefix kb: <urn:kb:entity#>.\n@prefix kbv: <urn:kb:vocab#>.\n"
        "@prefix rdfs: <http://x/rdf-schema#>.\n"
        "kb:participation rdfs:label \"5.4 participation planning\" .\n"
        "kb:participation kbv:feeds kb:review .\n")
    code, stats = run(synth, ["fuse", str(src), "--domain", "construction",
                              "--out", str(out)])
    assert code == 0 and stats["clusters"] == 1 \
        and stats["preflight_fail"] == []
    xdocs = json.loads((out / "nl-to-ir" /
                        "fuse-5-4--xdocs.json").read_text())
    assert xdocs["assert"]["returned"] == ["iso-a", "iso-b"]
    assert "COLLECT my:?d AS my:?docs." in xdocs["messages"][2]["content"]
    xhop = json.loads((out / "nl-to-ir" /
                       "fuse-5-4--xhop.json").read_text())
    assert xhop["assert"]["returned"] == ["k2:participation", "iso-b"]
    assert "kbv:sameAs my:?m . my:?m kbv:sourceDoc" in \
        xhop["messages"][2]["content"]              # one MATCH, two triples
    assert (out / "abstain" /
            "fuse-5-4--xabst.json").exists()


def test_dpo_rows_from_counterfactuals(synth, tree, tmp_path):
    """cfkg edits double as preference fuel: chosen reads the edited
    graph, rejected pins the pre-edit value (valid IR, zero rows here)."""
    scen, out, tmp = tree
    ttl = tmp_path / "divs.ttl"
    ttl.write_text(DIVS)
    dpo = tmp_path / "dpo" / "dpo-tparts.jsonl"
    code, stats = run(synth, ["graph", str(ttl), "--domain", "tparts",
                              "--out", str(out), "--dpo-out", str(dpo)])
    assert code == 0 and dpo.is_file()
    rows = [json.loads(l) for l in dpo.read_text().splitlines() if l.strip()]
    assert rows, "counterfactual edits must yield preference rows"
    for r in rows:
        assert set(r) == {"id", "messages", "rejected"}
        assert r["messages"][0] == r["rejected"]["messages"][0]   # same ctx
        assert r["messages"][1] == r["rejected"]["messages"][1]   # same ask
        chosen, rejected = r["messages"][-1], r["rejected"]["messages"][-1]
        assert chosen != rejected and "sec_" in rejected["content"]


def test_literal_escape_roundtrip(synth, tree, tmp_path):
    """Regression (2026-12-02, WHS regs): labels from PDF extraction can
    carry literal backslash escapes. parse_ttl must decode natives with
    the SAME lexer the fixture uses, and cfkg must RE-ESCAPE alt values
    — otherwise a '\\n' label makes the ONE. gold unmatchable (asserted
    3 chars, executed 2)."""
    scen, out, tmp = tree
    ttl = tmp_path / "escapes.ttl"
    ttl.write_text(
        "@prefix kb: <urn:kb:entity#>.\n@prefix kbv: <urn:kb:vocab#>.\n"
        "kb:div-2 kbv:evidence \"design\\\\nplant\"" \
        " .\n"
        "kb:div-2 kbv:heading \"plain\" .\n")
    plines, facts, _sk, _r = synth.parse_ttl(ttl.read_text())
    native = [f for f in facts if f[1] == "kbv:evidence"][0][3]
    assert native == "design" + chr(92) + "nplant"   # lexer decode:
    #   file \ \ n  ->  value \ n (backslash+n — NOT a raw newline)
    code, stats = run(synth, ["graph", str(ttl), "--domain", "esc",
                              "--out", str(out), "--max-each", "0"])
    assert code == 0 and stats["preflight_fail"] == []
    assert stats["templates"] >= 1


# ---- namespace profile + reader gate (2026-12-03, KB-LANE §10) ---------


def test_ns_profile_interpolates_every_byte(synth, tree, tmp_path):
    """Namespaces are CLIENT config: root IRI, variable prefix and
    provenance vocab flow from --ns into ctx and gold alike — no minted
    byte may carry the default urn when a profile is in force."""
    scen, out, tmp = tree
    ttl = tmp_path / "divs.ttl"
    ttl.write_text(DIVS)
    code, stats = run(synth, ["graph", str(ttl), "--domain", "construction",
                              "--ns", "graph=urn:client:docs,var=q,vocab=p",
                              "--out", str(out)])
    assert code == 0 and stats["preflight_fail"] == []
    assert stats["ns"]["construction"]["graph"] == "urn:client:docs"
    rec = json.loads((out / "nl-to-ir" / "divs--qa.json").read_text())
    ctx, prog = rec["messages"][0]["content"], rec["messages"][2]["content"]
    assert "IQ <urn:client:docs> {" in ctx
    assert "MATCH IN <urn:client:docs>" in prog and "q:?v" in prog
    assert "urn:kb:world" not in ctx + prog and " my:" not in prog
    each = json.loads((out / "nl-to-ir" / "divs--each.json").read_text())
    assert "COLLECT q:?v AS q:?set." in each["messages"][2]["content"]


def test_ns_ledger_profile_is_authority(synth, tree, tmp_path, monkeypatch):
    """Corpora law: client config lives with the corpus — a
    ledger/<domain>/NS.json needs no flag to bind."""
    scen, out, tmp = tree
    led = tmp_path / "ledger" / "acme"
    led.mkdir(parents=True)
    (led / "NS.json").write_text(json.dumps({"graph": "urn:acme:g",
                                             "var": "z"}))
    monkeypatch.setattr(synth, "LEDGER_ROOT", tmp_path / "ledger")
    ttl = tmp_path / "divs.ttl"
    ttl.write_text(DIVS)
    code, stats = run(synth, ["graph", str(ttl), "--domain", "acme",
                              "--out", str(out)])
    assert code == 0 and stats["preflight_fail"] == []
    rec = json.loads((out / "nl-to-ir" / "divs--qa.json").read_text())
    assert "IQ <urn:acme:g>" in rec["messages"][0]["content"]
    assert "z:?v" in rec["messages"][2]["content"]


def test_ns_invalid_dies_before_minting(synth, tree, tmp_path):
    """A broken profile poisons EVERY template — fail at the edge with
    the offending value named, before a byte is written."""
    scen, out, tmp = tree
    ttl = tmp_path / "divs.ttl"
    ttl.write_text(DIVS)
    for bad in ("graph=urn:bad graph", "var=9bad", "boguskey=1"):
        with pytest.raises(SystemExit):
            run(synth, ["graph", str(ttl), "--domain", "x",
                        "--ns", bad, "--out", str(out)])
        assert not (out / "nl-to-ir").exists()


def test_iq_gate_rejects_and_warns_offline(synth, tree, tmp_path,
                                           monkeypatch, capsys):
    """The gate law: a REJECTING reader zeroes the mint with every id
    recorded (grammar break ≠ gold break); a MISSING reader warns once on
    stderr and proceeds — loud skip, never a silent pass."""
    scen, out, tmp = tree
    ttl = tmp_path / "divs.ttl"
    ttl.write_text(DIVS)
    fake = tmp_path / "fake-iq"
    fake.write_text("#!/bin/sh\necho 'E_SYNTAX boom' >&2\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("IQ_BIN", str(fake))
    code, stats = run(synth, ["graph", str(ttl), "--domain", "construction",
                              "--out", str(out)])
    assert code == 0 and stats["templates"] == 0
    assert stats["preflight_fail"] == []          # fixture said YES...
    assert stats["gate_fail"] and "divs--qa" in stats["gate_fail"][0]
    assert "E_SYNTAX" in stats["gate_fail"][0]    # ...the reader said NO
    monkeypatch.setenv("IQ_BIN", str(tmp_path / "no-such-iq"))
    monkeypatch.setattr(synth, "_IQ_MISSING_WARNED", False)
    code, stats = run(synth, ["graph", str(ttl), "--domain", "construction",
                              "--out", str(out)])
    assert code == 0 and stats["templates"] >= 1
    assert "gate_fail" not in stats
    assert "IQ GATE OFFLINE" in capsys.readouterr().err


def test_fuse_alias_collision_avoided(synth, tree, tmp_path):
    """A client graph legitimately declaring k1: used to have its mapping
    SILENTLY STOLEN by our alias (merged worlds, wrong IRIs). The alias
    base now advances past every collision; the client keeps its own."""
    scen, out, tmp = tree
    src = tmp_path / "graphs"
    src.mkdir()
    (src / "d1.ttl").write_text(
        "@prefix kb: <urn:kb:entity#>.\n@prefix kbv: <urn:kb:vocab#>.\n"
        "@prefix k1: <http://client/legacy#>.\n"
        "@prefix rdfs: <http://x/rdf-schema#>.\n"
        'kb:consult rdfs:label "5.4 worker consultation" .\n'
        "kb:consult kbv:requires k1:legacy-node .\n")
    (src / "d2.ttl").write_text(
        "@prefix kb: <urn:kb:entity#>.\n@prefix kbv: <urn:kb:vocab#>.\n"
        "@prefix rdfs: <http://x/rdf-schema#>.\n"
        'kb:participation rdfs:label "5.4 participation" .\n'
        "kb:participation kbv:feeds kb:review .\n")
    code, stats = run(synth, ["fuse", str(src), "--domain", "construction",
                              "--out", str(out)])
    assert code == 0 and not stats["preflight_fail"] \
        and not stats["refused"] and stats["templates"] >= 1
    xdocs = json.loads((out / "nl-to-ir" / "fuse-5-4--xdocs.json").read_text())
    ctx = xdocs["messages"][0]["content"]
    assert "@PREFIX z1: <urn:kb:entity#>" in ctx      # our alias moved to z
    assert "@PREFIX k1: <http://client/legacy#>" in ctx  # theirs survives
    assert "z1:consult kbv:requires k1:legacy-node" in ctx
    assert "z1:consult" in ctx and xdocs["assert"]["returned"] == ["d1", "d2"]


def test_fuse_prefix_conflict_refused(synth, tree, tmp_path):
    """Two members mapping one prefix NAME to different IRIs cannot
    make an honest sameAs claim — the cluster is refused and recorded,
    not silently last-writer-merged."""
    scen, out, tmp = tree
    src = tmp_path / "graphs"
    src.mkdir()
    (src / "a.ttl").write_text(
        "@prefix kb: <urn:kb:entity#>.\n@prefix kbv: <urn:kb:vocab#>.\n"
        "@prefix rdfs: <http://one/schema#>.\n"
        'kb:x rdfs:label "9.9 alpha" .\nkb:x kbv:p kb:y .\n')
    (src / "b.ttl").write_text(
        "@prefix kb: <urn:kb:entity#>.\n@prefix kbv: <urn:kb:vocab#>.\n"
        "@prefix rdfs: <http://two/schema#>.\n"
        'kb:m rdfs:label "9.9 beta" .\nkb:m kbv:q kb:n .\n')
    code, stats = run(synth, ["fuse", str(src), "--domain", "construction",
                              "--out", str(out)])
    assert code == 0 and stats["clusters"] == 1
    assert stats["refused"] and "rdfs" in stats["refused"][0]
    assert stats["templates"] == 0


def test_fuse_code_re_override(synth, tree, tmp_path):
    """The join-key SHAPE is a domain assumption (ISO/NCC numbering by
    default) — clients fusing accession numbers say so once, and the
    cluster lands under the new key."""
    scen, out, tmp = tree
    src = tmp_path / "graphs"
    src.mkdir()
    (src / "a.ttl").write_text(
        "@prefix kb: <urn:kb:entity#>.\n@prefix kbv: <urn:kb:vocab#>.\n"
        "@prefix rdfs: <http://x/rdf-schema#>.\n"
        'kb:x rdfs:label "ACC-7713 concrete pour" .\nkb:x kbv:p kb:y .\n')
    (src / "b.ttl").write_text(
        "@prefix kb: <urn:kb:entity#>.\n@prefix kbv: <urn:kb:vocab#>.\n"
        "@prefix rdfs: <http://x/rdf-schema#>.\n"
        'kb:m rdfs:label "ACC-7713 cold joint" .\nkb:m kbv:q kb:n .\n')
    code, stats = run(synth, ["fuse", str(src), "--domain", "construction",
                              "--out", str(out)])
    assert code == 0 and stats["clusters"] == 0     # NCC/ISO shape: no join
    code, stats = run(synth, ["fuse", str(src), "--domain", "construction",
                              "--code-re", r"ACC-\d+", "--out", str(out)])
    assert code == 0 and stats["clusters"] == 1 \
        and stats["templates"] >= 1 and not stats["preflight_fail"]
    xdocs = json.loads((out / "nl-to-ir" / "fuse-acc-7713--xdocs.json"
                        ).read_text())
    assert xdocs["assert"]["returned"] == ["a", "b"]


# ---- 2026-12-03 restructure seams: authority resolves by location ----


def test_resolve_graphs_domain_shorthand(synth, tmp_path, monkeypatch):
    led = tmp_path / "ledger" / "construction" / "graphs"
    (led / "2026-12-01").mkdir(parents=True)
    (led / "2026-11-30").mkdir()
    (led / "2026-12-01" / "abc.ttl").write_text("x")
    monkeypatch.setattr(synth, "LEDGER_ROOT", tmp_path / "ledger")
    # a bare domain name maps to the NEWEST snapshot
    assert synth.resolve_graphs("construction") == led / "2026-12-01"
    # an existing real path wins verbatim, domain or not
    assert synth.resolve_graphs(str(led / "2026-11-30")) == led / "2026-11-30"
    # a missing path that is not a domain raises HERE — the '0 templates'
    # class of silent wrong-path runs is now impossible
    with pytest.raises(SystemExit):
        synth.resolve_graphs("nonexistent-lane")


def test_bench_cfg_path_is_corpora_first(synth, monkeypatch):
    monkeypatch.setattr(synth, "BENCH_ROOT", Path("/x/corpora/bench"))
    assert synth.bench_cfg_path("construction") == Path(
        "/x/corpora/bench/construction.json")


# ── row stamping (F2): family + stable id ride every bundled row ───────

def test_bundle_stamps_family_ids(synth, tree, tmp_path, monkeypatch):
    """Every bundled row carries {id, bucket}: the training-slice floor
    reads bucket, McNemar pairing reads id — both derive from the
    TEMPLATE, never the row's position in the merged file."""
    scen, out, tmp = tree
    ttl = tmp_path / "divs.ttl"
    ttl.write_text(DIVS)
    code, stats = run(synth, ["graph", str(ttl), "--domain", "construction",
                              "--out", str(out)])
    assert code == 0
    monkeypatch.setattr(synth, "DATA_ROOT", tmp_path / "data")
    code, bun = run(synth, ["bundle", "--domain", "construction",
                            "--out", str(out),
                            "--dpo", str(tmp_path / "none.jsonl")])
    assert code == 0 and bun["rows"] > 0
    row = json.loads((tmp_path / "data" / "datasets" / "construction" /
                      "graph-qa.jsonl").read_text().splitlines()[0])
    assert set(row) >= {"id", "bucket", "messages"}
    assert row["bucket"] == "graph-qa"
    assert row["id"].startswith("graph/construction/divs--qa#")


def test_bench_prefers_stamped_ids(synth, tree, tmp_path, monkeypatch):
    """The yardstick question keeps the ROW's id when stamped: a bench
    re-sample (--per/--seed) pairs the same underlying question across
    receipts instead of comparing positional accidents."""
    scen, out, tmp = tree
    ctx = ("@PREFIX kb: <urn:kb:entity#>\n@PREFIX kbv: <urn:kb:vocab#>\n"
           "IQ <urn:kb:world> {\n    LEARN {\n"
           "        kb:a kbv:p kb:b .\n    }\n}")
    gold = ("MATCH IN <urn:kb:world> { kb:a kbv:p my:?v . } AS my:?v.\n"
            "RETURN my:?v.")
    ev = tmp_path / "construction-eval"
    ev.mkdir()
    (ev / "graph-qa.jsonl").write_text(json.dumps({
        "id": "graph/construction/x--qa#3", "bucket": "graph-qa",
        "messages": [{"role": "assistant", "content": ctx},
                     {"role": "user", "content": "the p of a?"},
                     {"role": "assistant", "content": gold}]}) + "\n")
    monkeypatch.setattr(synth, "BENCH_ROOT", tmp_path / "bench")
    code, outj = run(synth, ["bench", "--dir", str(ev), "--domain", "q"])
    assert code == 0 and outj["questions"] == 1 and not outj["dropped"]
    cfg = json.loads((tmp_path / "bench" / "q.json").read_text())
    assert cfg["questions"][0]["id"] == "graph/construction/x--qa#3"
    assert cfg["questions"][0]["bucket"] == "graph-qa"


def test_cmd_sample_batched_one_call(tmp_path, monkeypatch, capsys):
    """BATCH GEN (2026-12-04): k completions ride ONE call (n=k, shared
    prefill) instead of k round trips; every returned choice is graded
    and kept independently. Guided mode stays serial (no n)."""
    import argparse
    import importlib.machinery as mach
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "synth_batch", str(root / "src" / "synth.py"),
        loader=mach.SourceFileLoader("synth_batch", str(root / "src" / "synth.py")))
    synth = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(synth)

    calls = []

    def fake_http(url, body, timeout=None):
        calls.append(dict(body))
        n = body.get("n", 1)
        return {"choices": [{"message": {"content": "kb:a kb:p kb:b"}}
                            for _ in range(n)]}
    rec = {"id": "derived/nl-to-ir/t1", "system": "nl-to-ir", "messages": []}
    msgs = [{"role": "assistant", "content": "ctx"},
            {"role": "user", "content": "say it"},
            {"role": "assistant", "content": "kb:a kb:p kb:b"}]
    monkeypatch.setattr(synth, "http_json", fake_http)
    monkeypatch.setattr(synth.check, "expansions", lambda r: [(msgs, None)])
    monkeypatch.setattr(synth, "grade_completion",
                        lambda rec, m, e, c: (True, "oracle pass"))
    monkeypatch.setattr(synth, "TMP", tmp_path)
    args = argparse.Namespace(url="http://fake/v1", model="m", k=3,
                              limit=2, temperature=0.8, max_tokens=16,
                              task=None, out=None, dataset=None,
                              guided=False)
    # no roots on board -> empty streams; drive the loop directly with
    # a scenarios root holding one rec
    src = tmp_path / "scen"
    src.mkdir()
    (src / "t1.json").write_text(__import__("json").dumps(rec))
    args.out = str(src)
    assert synth.cmd_sample(args) == 0
    assert len(calls) == 1 and calls[0]["n"] == 3   # k in ONE call
    stats = __import__("json").loads(capsys.readouterr().out)
    assert stats["sampled"] == 3 and stats["kept"] == 3
    rows = (tmp_path / "rft" / "rft.jsonl").read_text().splitlines()
    assert len(rows) == 3
    # WP-1: every completion also landed in the ledger with FULL text
    ledger = (tmp_path / "rft" / "ledger-current.jsonl").read_text()
    lrows = [__import__("json").loads(l) for l in ledger.splitlines()]
    assert len(lrows) == 3
    assert all(r["s"] == 1 and r["completion"] for r in lrows)
    assert stats["ledger"].endswith("ledger-current.jsonl")


def test_cmd_sample_logprobs_into_ledger(tmp_path, monkeypatch, capsys):
    """WP-4 rung 2 (KD soft targets): --logprobs asks the teacher for its
    per-token logprob distribution + stores it in the ledger `logprobs`
    field — the soft-target signal a student trains on, not hard labels.
    The request body carries logprobs (+ top_logprobs width); the ledger
    row carries the compacted per-token distribution."""
    import argparse
    import importlib.machinery as mach
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "synth_lp", str(root / "src" / "synth.py"),
        loader=mach.SourceFileLoader("synth_lp", str(root / "src" / "synth.py")))
    synth = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(synth)

    calls = []
    lp_content = [{"token": "kb:a", "logprob": -0.25},
                  {"token": "kb:p", "logprob": -1.5,
                   "top_logprobs": [{"token": "kb:p", "logprob": -1.5},
                                    {"token": "kb:q", "logprob": -3.0}]}]

    def fake_http(url, body, timeout=None):
        calls.append(dict(body))
        n = body.get("n", 1)
        return {"choices": [{"message": {"content": "kb:a kb:p kb:b"},
                             "logprobs": {"content": lp_content}}
                            for _ in range(n)]}
    msgs = [{"role": "assistant", "content": "ctx"},
            {"role": "user", "content": "say it"},
            {"role": "assistant", "content": "kb:a kb:p kb:b"}]
    rec = {"id": "derived/nl-to-ir/t1", "system": "nl-to-ir", "messages": []}
    monkeypatch.setattr(synth, "http_json", fake_http)
    monkeypatch.setattr(synth.check, "expansions", lambda r: [(msgs, None)])
    monkeypatch.setattr(synth, "grade_completion",
                        lambda rec, m, e, c: (True, "oracle pass"))
    monkeypatch.setattr(synth, "TMP", tmp_path)
    args = argparse.Namespace(url="http://fake/v1", model="m", k=1,
                              limit=2, temperature=0.8, max_tokens=16,
                              task=None, out=None, dataset=None,
                              guided=False, logprobs=True, top_logprobs=2)
    src = tmp_path / "scen"
    src.mkdir()
    (src / "t1.json").write_text(__import__("json").dumps(rec))
    args.out = str(src)
    assert synth.cmd_sample(args) == 0
    # the request asked for the teacher's logprobs (+ the top-N width)
    assert calls[0]["logprobs"] is True
    assert calls[0]["top_logprobs"] == 2
    # the ledger row carries the compacted teacher distribution
    ledger = (tmp_path / "rft" / "ledger-current.jsonl").read_text()
    lrows = [__import__("json").loads(l) for l in ledger.splitlines()]
    assert len(lrows) == 1
    lp = lrows[0]["logprobs"]
    assert lp and lp[0]["token"] == "kb:a" and lp[0]["logprob"] == -0.25
    assert lp[1]["top"] == [["kb:p", -1.5], ["kb:q", -3.0]]


def test_ledger_records_rejects_full_text(tmp_path, monkeypatch, capsys):
    """WP-1 LAW: rejection is a grade, not a deletion. A reject row
    carries the FULL completion (no 1500-char cut) + the why bucket."""
    import argparse
    import importlib.machinery as mach
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "synth_rej", str(root / "src" / "synth.py"),
        loader=mach.SourceFileLoader("synth_rej", str(root / "src" / "synth.py")))
    synth = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(synth)
    long_completion = "X" * 4000
    monkeypatch.setattr(synth, "http_json", lambda url, body, timeout=None: {
        "choices": [{"message": {"content": long_completion,
                                 "reasoning_content": "think hard"}}]})
    msgs = [{"role": "assistant", "content": "ctx"},
            {"role": "user", "content": "say it"},
            {"role": "assistant", "content": "gold"}]
    rec = {"id": "derived/nl-to-ir/t1", "system": "nl-to-ir"}
    monkeypatch.setattr(synth.check, "expansions", lambda r: [(msgs, None)])
    monkeypatch.setattr(synth, "grade_completion",
                        lambda rec, m, e, c: (False, "CompileError: bad"))
    monkeypatch.setattr(synth, "TMP", tmp_path)
    src = tmp_path / "scen"
    src.mkdir()
    (src / "t1.json").write_text(__import__("json").dumps(rec))
    args = argparse.Namespace(url="http://fake/v1", model="m", k=1,
                              limit=1, temperature=0.8, max_tokens=16,
                              task=None, out=str(src), dataset=None,
                              guided=False, ledger="rej-test")
    assert synth.cmd_sample(args) == 0
    lrow = __import__("json").loads(
        (tmp_path / "rft" / "ledger-rej-test.jsonl")
        .read_text().splitlines()[0])
    assert lrow["s"] == 0 and lrow["why"] == "CompileError: bad"
    assert lrow["completion"] == long_completion       # FULL, not cut
    assert lrow["reasoning"] == "think hard"
    assert lrow["cycle_id"] == "rej-test"
    # the pairs-lane dump also carries the full text now
    rj = __import__("json").loads(
        (tmp_path / "rft" / "rejects.jsonl").read_text().splitlines()[0])
    assert rj["completion"] == long_completion


def test_ledger_replay_roundtrip(tmp_path, monkeypatch, capsys):
    """WP-1 L2: replay rebuilds SFT and DPO datasets from a ledger with
    ZERO model calls — the grades are already in the rows."""
    import argparse
    import importlib.machinery as mach
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "synth_replay", str(root / "src" / "synth.py"),
        loader=mach.SourceFileLoader("synth_replay", str(root / "src" / "synth.py")))
    synth = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(synth)
    monkeypatch.setattr(synth, "TMP", tmp_path)
    prompt = [{"role": "system", "content": "s"},
              {"role": "user", "content": "u"}]
    rows = [
        {"row_id": "a", "s": 1, "completion": "GOOD", "why": "oracle pass",
         "family": "nl-to-ir", "reasoning": "trace", "prompt": prompt,
         "gold": "GOLD"},
        {"row_id": "b", "s": 0, "completion": "BAD", "why": "CompileError",
         "family": "nl-to-ir", "reasoning": "", "prompt": prompt,
         "gold": "GOLD"},
    ]
    ledger = tmp_path / "rft" / "ledger-rt.jsonl"
    ledger.parent.mkdir(parents=True)
    ledger.write_text("".join(__import__("json").dumps(r) + "\n"
                              for r in rows))
    # SFT replay (s=1)
    out = tmp_path / "out" / "rft.jsonl"
    args = argparse.Namespace(ledger=str(ledger), out=str(out), s=1,
                              family=None, trace=False)
    assert synth.cmd_replay(args) == 0
    receipt = __import__("json").loads(capsys.readouterr().out)
    assert receipt["kept"] == 1 and receipt["rejected"] == 0
    rec = __import__("json").loads(out.read_text().splitlines()[0])
    assert rec["messages"][-1]["content"] == "GOOD"
    assert "rejected" not in rec
    # DPO replay (s=0)
    out0 = tmp_path / "out" / "dpo.jsonl"
    args0 = argparse.Namespace(ledger=str(ledger), out=str(out0), s=0,
                               family=None, trace=False)
    assert synth.cmd_replay(args0) == 0
    receipt0 = __import__("json").loads(capsys.readouterr().out)
    assert receipt0["rejected"] == 2 or receipt0["rejected"] == 1
    rec0 = __import__("json").loads(out0.read_text().splitlines()[0])
    assert rec0["messages"][-1]["content"] == "GOLD"
    assert rec0["rejected"]["messages"][-1]["content"] == "BAD"
    # trace replay (WP-2): reasoning prepended
    outt = tmp_path / "out" / "trace.jsonl"
    argst = argparse.Namespace(ledger=str(ledger), out=str(outt), s=1,
                               family=None, trace=True)
    assert synth.cmd_replay(argst) == 0
    capsys.readouterr()
    rect = __import__("json").loads(outt.read_text().splitlines()[0])
    assert rect["messages"][-1]["content"] == "trace\n\nGOOD"
    # ledger-stats report
    args2 = argparse.Namespace(ledger=str(ledger), family=None)
    assert synth.cmd_ledger_stats(args2) == 0
    report = __import__("json").loads(capsys.readouterr().out)
    assert report["rows"] == 2 and report["pass"] == 1
    assert report["reject_buckets"] == {"CompileError": 1}
    assert report["trace_coverage"] == 0.5
