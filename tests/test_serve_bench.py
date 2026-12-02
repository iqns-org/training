"""serve-bench exec A/B mode: the pod scorer is OUR scorer (shipped
file input + BENCH_SRC); the loop must grade PASS/FAIL purely from the
channel contract — a mocked endpoint stands in for vLLM."""
import importlib.util
import json
import os
import sys
from argparse import Namespace
from pathlib import Path as P

import pytest

ROOT = P(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sb():
    spec = importlib.util.spec_from_file_location(
        "serve_bench", ROOT / "postproc" / "serve_bench.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CTX = ("PREFIX kb: <urn:kb:entity#>.\nPREFIX kbv: <urn:kb:vocab#>\n."
       "\nPREFIX my: <urn:kb:mine#>.\n"
       "WORLD {\n  kb:a kbv:p kb:b .\n}\nMEMORY {}")
GOLD = "READ WORLD kb:a kbv:p my:?v . ONE.\nRETURN my:?v."


@pytest.fixture()
def bench_cfg(tmp_path, monkeypatch):
    cfg = {"questions": [
        {"id": "graph-qa-0", "prompt": "the p of a?", "ctx": CTX,
         "gold": GOLD, "check": "exec", "max_tokens": 64},
        {"id": "abstain-0", "prompt": "the z of a?", "ctx": CTX,
         "check": "regex:NOT DERIVABLE"},
    ]}
    f = tmp_path / "bench.json"
    f.write_text(json.dumps(cfg))
    # flat-import the shipped scorer the way the pod does
    monkeypatch.syspath_prepend(str(ROOT / "orchestrator"))
    monkeypatch.setenv("BENCH_SRC", str(ROOT / "src"))
    sys.modules.pop("bench", None)
    return f


def _answer(sb_mod, monkeypatch, answer):
    monkeypatch.setattr(sb_mod, "post", lambda *a, **k: {
        "choices": [{"message": {"content": answer}}]})


def test_bench_mode_scores_both_names(sb, bench_cfg, monkeypatch):
    args = Namespace(bench=str(bench_cfg), served="base-model",
                     adapter_name="adapt", bench_per=0)
    _answer(sb, monkeypatch, GOLD)          # exec row PASSES, regex row FAILS
    out = sb._run_bench("http://fake", args)
    assert set(out) == {"base", "adapter"}  # ONE pod, BOTH halves
    base = out["base"]
    assert base["overall"]["pass"] == 1 and base["overall"]["fail"] == 1
    assert base["per_bucket"]["graph-qa"]["pass"] == 1
    assert base["per_bucket"]["abstain"]["fail"] == 1     # answered with a
    # program instead of a refusal = FAIL, correctly
    rows = {r["id"]: r for r in base["rows"]}
    assert rows["graph-qa-0"]["answer"].startswith("READ WORLD")


def test_bench_mode_refusal_passes_abstain(sb, bench_cfg, monkeypatch):
    args = Namespace(bench=str(bench_cfg), served="base-model",
                     adapter_name="adapt", bench_per=0)
    _answer(sb, monkeypatch,
            "NOT DERIVABLE: no kbv:z fact for kb:a. invent nothing.")
    # the exec row now FAILS (refusal is not a program) while abstain
    # PASSES — the two tiers grade opposite behaviors, by design
    out = sb._run_bench("http://fake", args)
    assert out["base"]["overall"]["pass"] == 1
    assert out["base"]["overall"]["fail"] == 1
    assert out["adapter"]["overall"] == out["base"]["overall"]  # same mock


def test_bench_mode_transport_error_is_other(sb, bench_cfg, monkeypatch):
    import urllib.error
    def boom(*a, **k):
        raise urllib.error.URLError("tunnel dead")
    monkeypatch.setattr(sb, "post", boom)
    args = Namespace(bench=str(bench_cfg), served="base-model",
                     adapter_name="adapt", bench_per=0)
    out = sb._run_bench("http://fake", args)
    assert out["base"]["overall"]["other"] == 2
    assert out["base"]["overall"]["pass"] == 0
