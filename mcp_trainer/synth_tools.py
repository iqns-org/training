"""Synthesis MCP tools (IR synthesis, distillation, health/mutation views).

Extracted from server.py: tool registration rides the shared FastMCP
instance in mcp_trainer.instance.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from orchestrator.config import ROOT, corpora_dir

from .instance import mcp

# ------------------------------------------------------- synthesis (FRAMEWORK §10)

_SYNTH = None
_SYNTH_JOBS: dict = {}


def _synth():
    """Lazy-load src/synth.py (the deterministic IR synthesis engine —
    zero LLM, every artifact oracle-gated before it lands)."""
    global _SYNTH
    if _SYNTH is None:
        import importlib.machinery
        import importlib.util
        path = ROOT / "src" / "synth.py"
        spec = importlib.util.spec_from_file_location(
            "synth", str(path),
            loader=importlib.machinery.SourceFileLoader("synth", str(path)))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SYNTH = mod
    return _SYNTH


def _synth_run(argv: list[str]) -> dict:
    """Drive synth.main() and return its JSON report (stdout contract)."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        _synth().main(argv)
    out = buf.getvalue().strip()
    try:
        return json.loads(out)
    except Exception:                                    # noqa: BLE001
        return {"raw": out[:2000]}


_DISTILL = None


def _distill():
    """Lazy-load corpora/tools/distill.py (teacher→student rejection
    sampling distillation, FRAMEWORK P9/P22/P23). Zero LLM-as-judge — the
    fleet bench-check grammar is the oracle."""
    global _DISTILL
    if _DISTILL is None:
        import importlib.machinery
        import importlib.util
        path = corpora_dir() / "tools" / "distill.py"
        spec = importlib.util.spec_from_file_location(
            "distill", str(path),
            loader=importlib.machinery.SourceFileLoader("distill", str(path)))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _DISTILL = mod
    return _DISTILL


def _distill_run(argv: list[str]) -> dict:
    """Drive distill.main() and return its JSON report (stdout contract)."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        _distill().main(argv)
    out = buf.getvalue().strip()
    try:
        return json.loads(out)
    except Exception:                                    # noqa: BLE001
        return {"raw": out[:2000]}


@mcp.tool(title="Synth Derive", annotations={"readOnlyHint": False}, meta={"async": True})
def synth_derive(codes: list[str] | None = None, systems: list[str] | None = None,
                 per_code: int = 4, limit: int = 0, background: bool = True,
                 out: str | None = None, tmp: str | None = None) -> dict:
    """Synthesize one-error IR mutants and DPO pairs; background by default, poll synth_status."""
    argv = ["derive", "--per-code", str(per_code), "--limit", str(limit)]
    if codes:
        argv += ["--codes", ",".join(codes)]
    if systems:
        argv += ["--systems", ",".join(systems)]
    if out:
        argv += ["--out", out]
    if tmp:
        argv += ["--tmp", tmp]
    if not background:
        return _synth_run(argv)
    job = f"synth-{int(time.time()) % 100000:05d}"

    def _bg() -> None:
        try:
            _SYNTH_JOBS[job] = {"state": "done", "stats": _synth_run(argv)}
        except Exception as e:                           # noqa: BLE001
            _SYNTH_JOBS[job] = {"state": "error", "error": str(e)[:400]}

    _SYNTH_JOBS[job] = {"state": "running", "argv": argv}
    threading.Thread(target=_bg, daemon=True, name=job).start()
    return {"job": job, "state": "running",
            "note": "poll synth_status(job)"}


@mcp.tool(title="Synth Abstain", annotations={"readOnlyHint": False})
def synth_abstain(per_code: int = 2, out: str | None = None) -> dict:
    """Generate refusal rows for facts a program can no longer derive (anti-hallucination)."""
    argv = ["abstain", "--per-code", str(per_code)]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Graph", annotations={"readOnlyHint": False})
def synth_graph(ttl_path: str, domain: str | None = None,
                max_facts: int = 50, out: str | None = None,
                decoys: int = 6, max_each: int = 6,
                dpo_out: str | None = None) -> dict:
    """Turn a TTL knowledge graph into oracle-gated QA, hop, and abstention templates."""
    if not Path(ttl_path).exists():
        return {"error": f"no such ttl path: {ttl_path}"}
    argv = ["graph", ttl_path, "--max-facts", str(max_facts),
            "--decoys", str(decoys), "--max-each", str(max_each)]
    if domain:
        argv += ["--domain", domain]
    if dpo_out:
        argv += ["--dpo-out", dpo_out]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Bench", annotations={"readOnlyHint": False})
def synth_bench(eval_dir: str, per: int = 40, out: str | None = None) -> dict:
    """Build an execution-graded bench from an eval dataset directory (never train data)."""
    argv = ["bench", "--dir", eval_dir, "--per", str(per)]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Fuse", annotations={"readOnlyHint": False})
def synth_fuse(ttl_path: str, domain: str = "construction",
               out: str | None = None, clusters: int = 24) -> dict:
    """Fuse multi-graph clause codes into one context and generate cross-document templates."""
    if not Path(ttl_path).exists():
        return {"error": f"no such ttl path: {ttl_path}"}
    argv = ["fuse", ttl_path, "--domain", domain,
            "--clusters", str(clusters)]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Audit", annotations={"readOnlyHint": True})
def synth_audit() -> dict:
    """Audit corpus health: task coverage, phrasing entropy, near-duplicates, derived inventory."""
    return _synth_run(["audit"])


@mcp.tool(title="Synth Manifest", annotations={"readOnlyHint": False})
def synth_manifest(out: str | None = None) -> dict:
    """Content-address derived templates and oracle digests, writing derived/manifest.json."""
    argv = ["manifest"]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Bundle", annotations={"readOnlyHint": False})
def synth_bundle(domain: str = "cognition", out: str | None = None,
                 forms: int = 1, distill_run: str | None = None) -> dict:
    """Expand derived templates into trainable corpora datasets with optional surface forms and distillation."""
    argv = ["bundle", "--domain", domain]
    if forms > 1:
        argv += ["--forms", str(forms)]
    if out:
        argv += ["--out", out]
    report = _synth_run(argv)
    if distill_run:
        d = Path(distill_run)
        manifest_path = d / "manifest.json"
        students_path = d / "students.jsonl"
        distill_info = {"run": distill_run, "found": False}
        if manifest_path.is_file():
            try:
                m = json.loads(manifest_path.read_text())
                distill_info.update({
                    "found": True,
                    "run_id": m.get("run_id"),
                    "corpus_id": m.get("corpus_id"),
                    "students": m.get("students"),
                    "preferences": m.get("preferences"),
                    "pass_rate": m.get("stats", {}).get("pass_rate"),
                    "gate": m.get("gate", {}).get("decision"),
                })
            except (ValueError, OSError):
                distill_info["error"] = f"unreadable manifest: {manifest_path}"
        n_students = 0
        if students_path.is_file():
            n_students = sum(1 for _ in students_path.open() if _.strip())
        distill_info["students_on_disk"] = n_students
        report["distill"] = distill_info
    return report


@mcp.tool(title="Synth Augment", annotations={"readOnlyHint": False})
def synth_augment(path: str, forms: int = 3, out: str | None = None) -> dict:
    """Add natural-English surface forms to an existing stamped bundle; reports per-file coverage."""
    argv = ["augment", path, "--forms", str(forms)]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Status", annotations={"readOnlyHint": True})
def synth_status(job: str) -> dict:
    """Read a background synth job's result, or list live jobs when job is empty."""
    if not job:
        return {"jobs": {k: v.get("state") for k, v in _SYNTH_JOBS.items()}}
    return {"job": job, **_SYNTH_JOBS.get(job, {"state": "unknown"})}


@mcp.tool(title="Synth Sample", annotations={"readOnlyHint": False})
def synth_sample(url: str, model: str = "kandi", k: int = 4, limit: int = 50,
                 task: str | None = None, dataset: str | None = None,
                 temperature: float = 0.8, max_tokens: int = 512,
                 ledger: str = "current") -> dict:
    """Sample and filter student completions from an OpenAI-compatible endpoint via the oracle."""
    return _synth_run(["sample", "--url", url, "--model", model,
                       "--k", str(k), "--limit", str(limit),
                       "--temperature", str(temperature),
                       "--max-tokens", str(max_tokens),
                       "--ledger", ledger]
                      + (["--task", task] if task else [])
                      + (["--dataset", dataset] if dataset else []))


@mcp.tool(title="Synth Replay", annotations={"readOnlyHint": False})
def synth_replay(ledger: str, out: str, s: int | None = 1,
                 family: str | None = None, trace: bool = False) -> dict:
    """Rebuild a dataset from a sampling ledger with no model calls; s=1 SFT, s=0 DPO."""
    argv = ["replay", "--ledger", ledger, "--out", out]
    if s is not None:
        argv += ["--s", str(s)]
    if family:
        argv += ["--family", family]
    if trace:
        argv += ["--trace"]
    return _synth_run(argv)


@mcp.tool(title="Synth Ledger Stats", annotations={"readOnlyHint": True})
def synth_ledger_stats(ledger: str, family: str | None = None) -> dict:
    """Report per-family pass/reject counts and trace coverage from a sampling ledger."""
    argv = ["ledger-stats", "--ledger", ledger]
    if family:
        argv += ["--family", family]
    return _synth_run(argv)


@mcp.tool(title="Synth Mix", annotations={"readOnlyHint": False})
def synth_mix(sources: str, name: str, rows: int = 4000, seed: int = 7) -> dict:
    """Merge prepared datasets into a seeded, content-addressed mix for regression experiments."""
    return _synth_run(["mix", "--sources", sources, "--rows", str(rows),
                       "--seed", str(seed), "--name", name])


@mcp.tool(title="Synth Grade", annotations={"readOnlyHint": False})
def synth_grade(path: str, out: str | None = None) -> dict:
    """Grade message rows against derived-template contracts to produce RLVR reward pairs."""
    argv = ["grade", path]
    if out:
        argv += ["--out", out]
    return _synth_run(argv)


@mcp.tool(title="Synth Distill", annotations={"readOnlyHint": False, "openWorldHint": True}, meta={"async": True})
def synth_distill(prompts: str, teacher_url: str, teacher_model: str,
                  teacher_key: str | None = None,
                  checks: str = "none", k: int = 8,
                  temperature: float = 0.8, max_tokens: int = 512,
                  seed: int = 7, min_pass_rate: float = 0.8,
                  out: str | None = None,
                  background: bool = False,
                  kd: bool = False,
                  kd_temperature: float = 1.0) -> dict:
    """Distill a teacher into student data via rejection sampling or KD; background polls synth_status."""
    argv = [prompts, "--teacher-url", teacher_url,
            "--teacher-model", teacher_model, "--k", str(k),
            "--temperature", str(temperature),
            "--max-tokens", str(max_tokens), "--seed", str(seed),
            "--min-pass-rate", str(min_pass_rate),
            "--checks", checks]
    if kd:
        argv += ["--kd", "--kd-temperature", str(kd_temperature)]
    if teacher_key:
        argv += ["--teacher-key", teacher_key]
    if out:
        argv += ["--out", out]
    if background:
        job = f"synth-distill-{int(time.time()) % 100000:05d}"

        def _bg() -> None:
            try:
                _SYNTH_JOBS[job] = {"state": "done",
                                    "stats": _distill_run(argv)}
            except Exception as e:                           # noqa: BLE001
                _SYNTH_JOBS[job] = {"state": "error",
                                    "error": str(e)[:400]}

        _SYNTH_JOBS[job] = {"state": "running", "argv": argv}
        threading.Thread(target=_bg, daemon=True, name=job).start()
        return {"job": job, "state": "running",
                "note": "poll synth_status(job)"}
    return _distill_run(argv)


@mcp.tool(title="Synth Gaps", annotations={"readOnlyHint": True})
def synth_gaps(bench_path: str) -> dict:
    """Propose targeted synthesis commands from failed bench questions."""
    return _synth_run(["gaps", "--bench", bench_path])


@mcp.tool(title="Synth Gbnf", annotations={"readOnlyHint": False})
def synth_gbnf(out: str | None = None) -> dict:
    """Emit the Graph IR GBNF grammar for llama.cpp or vLLM guided decoding."""
    return _synth_run(["gbnf", "--out", out] if out else ["gbnf"])


@mcp.tool(title="Synth Merge", annotations={"readOnlyHint": False})
def synth_merge(base: str, adapters: str, method: str = "ties",
                density: float = 0.5) -> dict:
    """Generate a mergekit config to combine persona, domain, and cognition adapters into one."""
    return _synth_run(["merge", "--base", base, "--adapters", adapters,
                       "--method", method, "--density", str(density)])


@mcp.tool(title="Synth Contrasts", annotations={"readOnlyHint": False})
def synth_contrasts(domain: str = "queer", behaviors: str | None = None,
                    limit: int = 400) -> dict:
    """Build labeled doing/not-doing contrast pairs for ablate and steering stages."""
    argv = ["contrasts", "--domain", domain, "--limit", str(limit)]
    if behaviors:
        argv += ["--behaviors", behaviors]
    return _synth_run(argv)


