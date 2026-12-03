"""IQIR v2 KB dialect (KB-LANE §10): compiler + fixture execution.

Every shape here was ratified against the official reader (`iq inspect`
rc=0, 2026-12-03) and is re-checked three ways per test: the Python
parser, the strict sanity pass, and the Fixture's executed channel
contract. The v1 corpus keeps running through the SAME Fixture — the
full suite is that regression; these tests are the v2 frontier.
"""
import importlib.util
import importlib.machinery as mach
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, fn):
    p = str(ROOT / "src" / fn)
    spec = importlib.util.spec_from_file_location(
        name, p, loader=mach.SourceFileLoader(name, p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ir = pytest.fixture(scope="module")(lambda: _load("ir_v2", "ir-compile.py"))
chk = pytest.fixture(scope="module")(
    lambda: _load("chk_v2", "ir-check-scenarios.py"))

CTX = ("@PREFIX kb: <urn:kb:entity#>\n@PREFIX kbv: <urn:kb:vocab#>\n"
       "@PREFIX my: <urn:kb:mine#>\n"
       "IQ <urn:kb:doc-test> {\n    LEARN {\n"
       "        kb:a kbv:p kb:b .\n        kb:a kbv:p kb:c .\n"
       "        kb:b kbv:q kb:z .\n    }\n}\n")


def run(irmod, chkmod, src):
    """Parse → strict validate → execute; returns (report, delta)."""
    doc = irmod.parse(src)
    rep = chkmod.sanity.validate_ast(doc, strict=True)
    return rep, chkmod.Fixture().run(doc)


def test_lookup_shape(ir, chk):
    rep, d = run(ir, chk, CTX + (
        "MATCH IN <urn:kb:doc-test> { kb:b kbv:q my:?v . } AS my:?v.\n"
        "RETURN my:?v.\n"))
    assert rep["valid"] and not rep["warnings"]
    assert d["returned"] == "kb:z"
    # roots are SETUP: facts never appear as program deltas
    assert not d["world_add"] and not d["world_delete"]


def test_set_fold_shape(ir, chk):
    rep, d = run(ir, chk, CTX + (
        "MATCH IN <urn:kb:doc-test> { kb:a kbv:p my:?v . } AS my:?v.\n"
        "COLLECT my:?v AS my:?set.\nRETURN my:?set.\n"))
    assert rep["valid"]
    # determinism law: repr-sorted fold, gold-vs-answer byte-equal
    assert d["returned"] == ["kb:b", "kb:c"]


def test_hop_pair_shape(ir, chk):
    # the pair channel is multi-term RETURN — no BIND, no tuple literal
    rep, d = run(ir, chk, CTX + (
        "MATCH IN <urn:kb:doc-test> { kb:a kbv:p my:?m . "
        "my:?m kbv:q my:?o . } AS my:?m, my:?o.\n"
        "RETURN my:?m, my:?o.\n"))
    assert rep["valid"]
    assert d["returned"] == ["kb:b", "kb:z"]


def test_xdoc_multiroot_shape(ir, chk):
    src = ("@PREFIX kb: <urn:kb:entity#>\n@PREFIX kbv: <urn:kb:vocab#>\n"
           "@PREFIX my: <urn:kb:mine#>\n"
           "IQ <urn:kb:doc-a> { LEARN { kb:c1 kbv:sourceDoc kb:doc-a . } }\n"
           "IQ <urn:kb:doc-b> { LEARN { kb:c2 kbv:sourceDoc kb:doc-b . } }\n"
           "MATCH IN <urn:kb:doc-a>, <urn:kb:doc-b> "
           "{ my:?e kbv:sourceDoc my:?d . } AS my:?d.\n"
           "COLLECT my:?d AS my:?docs.\nRETURN my:?docs.\n")
    rep, d = run(ir, chk, src)
    assert rep["valid"]
    assert d["returned"] == ["kb:doc-a", "kb:doc-b"]
    assert not d["world_add"]                       # both roots = setup


def test_keyed_collect_refused_like_the_reader(ir):
    # E-FUTURE-001 mirror: the fixture never accepts what the runtime
    # of record rejects
    with pytest.raises(ir.IRError, match="E-FUTURE-001"):
        ir.parse(CTX + "COLLECT (my:?a, my:?b) AS my:?x.\n")


def test_multirow_return_without_fold_keeps_one_law(ir, chk):
    # AS with MULTIPLE rows keeps the set for COLLECT; a bare RETURN
    # of the still-single var must not silently flatten — env only
    # carries the single-row binding
    with pytest.raises(AssertionError):
        _, d = run(ir, chk, CTX + (
            "MATCH IN <urn:kb:doc-test> { kb:a kbv:p my:?v . }\n"
            "RETURN my:?v.\n"))      # 2 rows, no AS/COLLECT contract


def test_v1_face_still_parses_and_runs(ir, chk):
    # the migration is ADDITIVE: legacy ctx/READ/RETURN untouched
    v1 = ("PREFIX kb: <urn:kb:entity#>.\nPREFIX kbv: <urn:kb:vocab#>.\n"
          "PREFIX my: <urn:kb:mine#>.\n"
          "WORLD { kb:a kbv:p kb:b . }\nMEMORY {}\n"
          "READ WORLD kb:a kbv:p my:?v . ONE.\nRETURN my:?v.\n")
    doc = ir.parse(v1)
    rep = chk.sanity.validate_ast(doc, strict=True)
    d = chk.Fixture().run(doc)
    assert rep["valid"] and d["returned"] == "kb:b"
