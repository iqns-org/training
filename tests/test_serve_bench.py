"""serve-bench exec A/B mode: the pod scorer is OUR scorer (shipped
file input + BENCH_SRC); the loop must grade PASS/FAIL purely from the
channel contract — a mocked endpoint stands in for vLLM."""
import importlib.util
import json
import os
import shutil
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
def bench_cfg(tmp_path, monkeypatch, sb):
    cfg = {"questions": [
        {"id": "graph-qa-0", "prompt": "the p of a?", "ctx": CTX,
         "gold": GOLD, "check": "exec", "max_tokens": 64},
        {"id": "abstain-0", "prompt": "the z of a?", "ctx": CTX,
         "check": "regex:NOT DERIVABLE"},
    ]}
    f = tmp_path / "bench.json"
    f.write_text(json.dumps(cfg))
    # replicate the POD layout flat next to the script: bench.py + the
    # src trio in the same dir, script __file__ pointing there. The
    # fixture must NOT pre-seed sys.path/BENCH_SRC — _import_scorer's
    # own relocation logic is what is under test (round-9 law)
    pod = tmp_path / "stage"
    pod.mkdir()
    shutil.copy(ROOT / "orchestrator" / "bench.py", pod / "bench.py")
    for fn in ("ir-compile.py", "ir-check-scenarios.py", "ir-ast-sanity.py"):
        shutil.copy(ROOT / "src" / fn, pod / fn)
    monkeypatch.setattr(sb, "__file__", str(pod / "serve_bench.py"))
    monkeypatch.delenv("BENCH_SRC", raising=False)
    sys.modules.pop("bench", None)
    return f


def _answer(sb_mod, monkeypatch, answer):
    monkeypatch.setattr(sb_mod, "post", lambda *a, **k: {
        "choices": [{"message": {"content": answer}}]})


def test_scorer_seam_refuses_without_shipped_files(sb, monkeypatch, tmp_path):
    # the round-9 incident in one assertion: relocated WITHOUT the trio
    # beside it, grading must be a loud ImportError (dies before writing
    # the gate file) — never a silent "?"-flood of fictional scores
    monkeypatch.setattr(sb, "__file__", str(tmp_path / "serve_bench.py"))
    monkeypatch.delenv("BENCH_SRC", raising=False)
    sys.modules.pop("bench", None)
    saved = sys.path[:]
    try:
        with pytest.raises(ImportError):
            sb._import_scorer()
    finally:
        sys.path[:] = saved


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
