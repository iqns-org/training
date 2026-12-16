#!/usr/bin/env python3
"""vLLM serve+bench of a quantized artifact — the PARTIAL-gate closer.

Registry law (a12f10, 2026-11-29): the AWQ product EXISTING is not the
ENGINE SERVING IT. This stage boots vLLM against the materialized
artifact and answers three temperature-0 capability probes, so
"quantized model decodes coherently through vLLM" becomes a measured
row instead of a hypothesis.

Contract mirrors quantize_awq.py: the from-run's artifacts.tar.gz
materializes at --in, results land at --out, and the finalize gate
demands serve_bench.json. vLLM lives at /tmp/vlibs (pip --target in
the prelude, reached via PYTHONPATH on the CHILD ONLY): the 52e877
class of failure is the resolver downgrading the trainer image's
proven torch/transformers stack IN PLACE; a foreign prefix the venv
never imports from cannot do that. Every dependency is resolved by
pip's own closure for --target (no venv-module gamble: whether the
axolotl venv can create a venv is an UNPROVEN image fact, and five
deaths are on record for gambling on those).

Exit discipline: 0 = engine loaded AND every probe returned HTTP 200
(scores ride inside the json — a wrong ANSWER is a measurement, not a
crash). Nonzero = boot died; the vllm log tail is echoed to stdout so
the transport forensics ride the run.log like every other stage.
"""
import argparse
import hashlib
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

VENV_PREFIX = "/tmp/vlibs"

# persona-neutral integrity probes: a quantized model that formats
# JSON, obeys a verbatim-echo order, and adds two numbers is decoding
# through its own weights, not mush. (Persona/tier gold belongs to the
# nano0 bench suite; this stage answers only "does the engine serve it".)
QUESTIONS = [
    ("json", 'Reply with exactly this JSON and nothing else: {"ok": true}',
     "json"),
    ("echo", "Repeat exactly, with no other words: the quick brown fox",
     "contains:the quick brown fox"),
    ("math", "What is 17 + 25? Reply with just the number.", "contains:42"),
]


def score(check: str, text: str) -> bool:
    if check == "json":
        try:
            return isinstance(json.loads(text.strip()), dict)
        except Exception:
            return False
    if check.startswith("contains:"):
        return check.split(":", 1)[1].lower() in text.lower()
    if check == "none":
        return True
    return len(text.strip()) > 0


def _import_scorer():
    """Relocation seam: the pod ships bench.py + the src trio as flat
    file inputs NEXT TO this script; BENCH_SRC tells bench._engine where
    the trio lives when relocated (its default is two dirs above itself,
    a workstation fact that is false on a pod). Without this seam every
    exec row silently degrades to '?' — the round-9 finding: the import
    'worked' (script dir is sys.path[0]) while the engine load threw
    inside the grader's broad except. A test that PRE-SEEDS this setup
    grades a fiction: the fixture must replicate the pod layout and let
    this function find its own way."""
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (here, "/work/inputs"):
        if (os.path.isfile(os.path.join(cand, "bench.py"))
                and os.path.isfile(
                    os.path.join(cand, "ir-check-scenarios.py"))):
            # ir-check-scenarios.py resolves its OWN dependencies via
            # the workstation convention (__file__/../src/ir-compile.py)
            # — dispatch ships the trio flat, so rebuild that subtree
            # here once, or the second loader dies on a missing file
            # while every verdict silently degrades to '?'
            src = os.path.join(cand, "src")
            os.makedirs(src, exist_ok=True)
            for fn in ("ir-compile.py", "ir-check-scenarios.py",
                       "ir-ast-sanity.py"):
                dst = os.path.join(src, fn)
                if not os.path.isfile(dst):
                    shutil.copyfile(os.path.join(cand, fn), dst)
            if cand not in sys.path:
                sys.path.insert(0, cand)
            os.environ["BENCH_SRC"] = src
            import bench
            return bench
    raise ImportError("bench.py not shipped as a file input — exec "
                      "grading is impossible; the stage wiring is the "
                      "bug, never pretend a score")


def _gpu_name() -> str:
    """Card fingerprint IN the receipt (paired-comparison law): temp-0
    seed-7 answers drift ~±10% across card families (996ed2 abstain
    52.5% on a PRO-4000 vs 97ce14 42.5% on an Ada — identical
    requests), so a verdict is only comparable to one from the SAME
    family. Best-effort: an empty name degrades compare to a warning,
    never to a block of legacy receipts."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name",
                              "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 \
            else ""
    except Exception:                                    # noqa: BLE001
        return ""


def _engine_fp_of(models: dict, served_id: str) -> str:
    """ENGINE fingerprint IN the receipt (RUNTIMES §5A, the card law's
    runtime sibling): the digest of the served model's own /v1/models
    entry — the runtime identity that makes paired numbers comparable.
    Same law as the orchestrator's bench.engine_fingerprint (sha256 of
    the normalized entry); "" when the id is absent (honest absence)."""
    for m in models.get("data", []):
        if m.get("id") == served_id:
            return hashlib.sha256(
                json.dumps(m, sort_keys=True, default=str).encode()
            ).hexdigest()
    return ""


def _gold_audit(benchmod, questions: list) -> list:
    """Grade every exec row against ITS OWN gold BEFORE any model call.
    A relocated/broken engine or a malformed row fails here, at zero
    GPU cost — not later as a '?'-flood that still writes the gate
    file (996ed2 law: the stage that graded 187 rows as '?' PASSED
    its gate). Returns bad-row descriptions; empty means grade-ready."""
    bad = []
    for q in questions:
        if q.get("check", "exec") != "exec" or not q.get("gold"):
            continue
        try:
            v = benchmod.score("exec", q["gold"], q)
        except Exception as e:                           # noqa: BLE001
            bad.append(f"{q['id']}: {type(e).__name__} {e}")
            continue
        if v != "PASS":
            bad.append(f"{q['id']}: audit verdict {v!r}")
    return bad


def _flood_counts(out: dict) -> int:
    """Silent grader faults = rows verdicted neither PASS nor FAIL and
    carrying NO transport error — the exact 996ed2 signature. Transport
    errors are honest measurements of a live fault, counted elsewhere."""
    return sum(1 for d in out.values() for r in d["rows"]
               if r["verdict"] not in ("PASS", "FAIL") and "error" not in r)


# stamped family suffix -> bundle bucket tag (mirrors cmd_bundle's
# tagging law so receipt buckets and slice buckets speak one language)
_TAG = {"qa": "graph-qa", "hops": "graph-hops", "hops3": "graph-hops",
        "xhop": "graph-hops", "cfkg": "counterfactual",
        "each": "graph-each", "xdocs": "graph-xdoc",
        "abstain": "abstain"}


def _bucket_of(q: dict) -> str:
    """Family tag for a question: the embedded field wins (v3 bench
    configs carry it), then the stamped-id suffix --fam#seq, then the
    legacy 'tag-N' positional rsplit. The old rsplit alone truncated
    stable ids to the graph-window prefix and turned 6 families into
    49 buckets (d8911f forensics 2026-12-03) — overall counts survived,
    per-family claims did not."""
    b = q.get("bucket")
    if b:
        return str(b)
    fam = str(q["id"]).rsplit("--", 1)
    if len(fam) == 2 and fam[1].split("#")[0] in _TAG:
        return _TAG[fam[1].split("#")[0]]
    return str(q["id"]).rsplit("-", 1)[0]


def _run_bench(api_base: str, args) -> dict:
    """Exec-tier A/B: the shipped bench (227 construction questions,
    ctx + gold IR per row) runs against BOTH served names on the one
    engine — args.served is the base, args.adapter_name the LoRA.
    The scorer is the workstation's orchestrator/bench.py VERBATIM
    (file input + BENCH_SRC pointing at its relocated trio): a pod
    verdict and a local verdict CANNOT drift by construction. The ctx
    is sent as the assistant preamble — the SAME shape the training
    rows carry — because a bench that chats user-only grades the
    packaging seam, not the knowledge.

    BATCHED (2026-12-04): questions ride concurrent waves
    (--bench-parallel, default 32) — vLLM's continuous batching turns
    per-STEP into per-BATCH weight reads, so aggregate decode scales
    ~linearly with in-flight requests until KV saturates (the queued
    overflow just waits server-side). Wall time: hours -> minutes, and
    the cheap slow cards stop mattering. Laws the rewrite preserves:
    request bytes identical (temp 0, seed 7, per-row max_tokens), rows
    in CONFIG order regardless of completion order, one bad request is
    a measured error row (never a crash), bucket tallies unchanged.
    Numerics honesty: wave shape changes bf16 reduction order, so a
    borderline answer may flip between parallel levels — this rides
    INSIDE the documented ~±10% card-family drift envelope (996ed2 vs
    97ce14, same requests), and the pairing law was always
    card-family-scoped, never bit-scoped. --bench-parallel 1 is the
    serial escape: byte-identical legacy path for receipt replication."""
    benchmod = _import_scorer()
    cfg = json.loads(open(args.bench).read())
    bad = _gold_audit(benchmod, cfg["questions"])
    if bad:
        # dies BEFORE the gate file: an engine that cannot reproduce its
        # own golds has no business measuring a model
        raise RuntimeError(f"gold self-audit FAILED on {len(bad)} row(s) "
                           f"(engine/row fault, NOT a model result; "
                           f"first 3: {bad[:3]})")
    parallel = max(1, int(getattr(args, "bench_parallel", 32) or 32))
    req_timeout = 600 if parallel > 1 else 240
    out = {}
    for name, label in ((args.served, "base"), (args.adapter_name, "adapter")):
        t0 = time.time()

        def ask(q):
            row = {"id": q["id"], "bucket": _bucket_of(q),
                   "verdict": "other"}
            try:
                r = post(f"{api_base}/v1/chat/completions", {
                    "model": name,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "assistant", "content": q["ctx"]},
                                 {"role": "user", "content": q["prompt"]}],
                    "temperature": 0, "seed": 7,
                    "max_tokens": int(q.get("max_tokens", 640))},
                    timeout=req_timeout)
                answer = r["choices"][0]["message"]["content"]
                row["verdict"] = benchmod.score(q.get("check", "exec"),
                                                answer, q)
                row["answer"] = answer[:1200]  # full programs, incl. the
                # EACH/hop shapes — a 240-char forensic cap silently
                # truncates them and poisons any later local re-grade
            except Exception as e:           # noqa: BLE001 — one bad
                row["error"] = str(e)[:160]  # request is a measurement
            return row

        if parallel == 1:                    # legacy serial path, as-is
            rows = [ask(q) for q in cfg["questions"]]
        else:
            from concurrent.futures import ThreadPoolExecutor
            # map preserves input order; rows land in CONFIG order even
            # though completions interleave (receipt pairing depends on
            # it, and a diffable rows file is a forensics law)
            with ThreadPoolExecutor(max_workers=parallel) as ex:
                rows = list(ex.map(ask, cfg["questions"]))
        per = {}
        for row in rows:
            cell = per.setdefault(row["bucket"], {"pass": 0, "fail": 0,
                                                  "other": 0, "n": 0})
            cell["n"] += 1
            cell["pass" if row["verdict"] == "PASS" else
                 "fail" if row["verdict"] == "FAIL" else "other"] += 1
        tot = {k: sum(c[k] for c in per.values())
               for k in ("pass", "fail", "other", "n")}
        out[label] = {"per_bucket": per, "overall": tot, "rows": rows,
                      "bench_s": round(time.time() - t0, 1),
                      "parallel": parallel}
    silent = _flood_counts(out)
    if silent:
        # backstop for faults the audit cannot see (engine drifts
        # MID-run): a '?'-flood must die at the gate, never gate-pass
        # as data
        raise RuntimeError(f"bench produced {silent} ungradeable rows "
                           "(no verdict, no transport error) — scorer/"
                           "environment fault, not a model number")
    return out


def model_summary(model_dir: str) -> dict:
    """Bytes-per-dtype from safetensors headers only (no tensor load):
    documents WHAT the engine was pointed at, so a serve verdict can
    never be quoted without the artifact it served."""
    out = {"files": {}, "dtype_bytes": {}}
    for f in sorted(os.listdir(model_dir)):
        if not f.endswith(".safetensors"):
            continue
        try:
            with open(os.path.join(model_dir, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
        except Exception:
            continue
        tot = 0
        esz = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8, "I32": 4, "I16": 2,
               "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}
        for name, m in hdr.items():
            if name == "__metadata__":
                continue
            b = esz.get(m["dtype"], 2)
            for s in m["shape"]:
                b *= s
            tot += b
            out["dtype_bytes"][m["dtype"]] = (out["dtype_bytes"]
                                              .get(m["dtype"], 0) + b)
        out["files"][f] = tot
    return out


def post(url: str, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(url: str, timeout: int = 5) -> dict:
    # e5f09e law: /v1/models is GET-only — POSTing it returns 405 while a
    # HEALTHY engine serves for 20 minutes, and a file-only gate calls it
    # a silent death. Readiness probes GET; only completions POST.
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True,
                    help="materialized quantized model dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--served", default="bench-model")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--port", type=int, default=8123,
                    help="NOT 8000 — the pod's own agent binds 8000 "
                         "(d9417a death: Errno 98 from the neighbor)")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--ready-timeout", type=int, default=2700,
                    help="vLLM cold start incl. first-run compile — "
                         "286e9d died HERE (2026-12-04): a pod's cold "
                         "HF route took 1127s to load a 0.67GB model "
                         "and the 1200s watchdog SIGTERM'd a server "
                         "that was one JIT build from serving. Boot "
                         "is a NETWORK race, not a compute budget — "
                         "outwait it, don't out-think it.")
    ap.add_argument("--base", default="",
                    help="adapter mode: HF id of the model the LoRA was "
                         "trained on. With --bench, vLLM boots THIS base "
                         "with --enable-lora and the --in adapter "
                         "attached, so base and adapter are graded by "
                         "ONE engine on ONE pod (same torch, same "
                         "template, same temperature — a fair A/B)")
    ap.add_argument("--bench", default="",
                    help="exec-tier bench config (synth bench output): "
                         "questions carry ctx + gold IR; the answer is "
                         "parsed + EXECUTED against the closed-world "
                         "fixture. Scores are measurements, never "
                         "crashes — a wrong answer exits 0.")
    ap.add_argument("--adapter-name", default="construct-adapter")
    ap.add_argument("--bench-per", type=int, default=0,
                    help="cap questions per bucket (0 = all)")
    ap.add_argument("--bench-parallel", type=int, default=32,
                    help="concurrent in-flight bench requests (vLLM "
                         "continuous batching: waves turn hours into "
                         "minutes; 1 = legacy serial byte-path)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": VENV_PREFIX}
    bench_mode = bool(args.bench and args.base)
    if bench_mode:
        model_arg = args.base
        extra = ["--enable-lora", "--max-lora-rank", "64",
                 "--lora-modules", f"{args.adapter_name}={args.input}"]
    else:
        model_arg = args.input
        extra = []
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
           "--model", model_arg,
           "--served-model-name", args.served] + extra + [
           "--port", str(args.port),
           "--max-model-len", str(args.max_len),
           "--gpu-memory-utilization", str(args.gpu_util),
           "--enforce-eager"]
    log_path = "/work/vllm.log"
    result = {"cmd": cmd[2:], "model": model_arg, "gpu": _gpu_name(),
              "engine_fp": "",
              "summary": model_summary(args.input), "rows": []}

    with open(log_path, "wb") as logf:
        proc = subprocess.Popen(cmd, env=env, stdout=logf,
                                stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{args.port}"
        t0 = time.time()
        loaded = False
        try:
            while time.time() - t0 < args.ready_timeout:
                if proc.poll() is not None:
                    break
                try:
                    models = get(f"{base}/v1/models", 5)
                    ids = [m.get("id") for m in models.get("data", [])]
                    if args.served in ids:
                        loaded = True
                        # RUNTIMES §5A: the served model's own entry IS
                        # the receipt's engine fingerprint — captured
                        # from THIS payload (zero extra calls); "" when
                        # never loaded (honest absence, never faked).
                        result["engine_fp"] = _engine_fp_of(
                            models, args.served)
                        break
                except Exception:
                    pass
                time.sleep(5)
            result["boot_s"] = round(time.time() - t0, 1)
            result["loaded"] = loaded

            if loaded:
                for qid, prompt, check in QUESTIONS:
                    for rep in range(args.repeats):
                        row = {"q": qid, "rep": rep, "ok": False,
                               "latency_s": None, "answer": ""}
                        t1 = time.time()
                        try:
                            # 0e1a82 law: hybrid thinker — without the
                            # template toggle, budget-48 probes grade the
                            # REASONING, not the answer (all three rows
                            # ended mid-</think>, deterministically).
                            r = post(f"{base}/v1/chat/completions", {
                                "model": args.served,
                                "chat_template_kwargs": {
                                    "enable_thinking": False},
                                "messages": [{"role": "user",
                                              "content": prompt}],
                                "temperature": 0, "max_tokens": 48,
                                "seed": 7})
                            row["answer"] = (r["choices"][0]["message"]
                                             ["content"][:400])
                            row["ok"] = score(check, row["answer"])
                        except (urllib.error.URLError, OSError,
                                KeyError, IndexError) as e:
                            row["error"] = str(e)[:160]
                        row["latency_s"] = round(time.time() - t1, 2)
                        result["rows"].append(row)
                if bench_mode:
                    result["bench"] = _run_bench(base, args)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()

    if not result.get("loaded"):
        # a12f10 law: the death line belongs at the FRONT of the story
        try:
            tail = open(log_path).read()[-4000:]
        except OSError:
            tail = "(no vllm.log)"
        print(f"SERVE FAILED rc={proc.returncode} after "
              f"{result.get('boot_s')}s — vllm log tail:\n{tail}",
              flush=True)
        # Evidence lives OUTSIDE outputs on the failure path: the baked
        # agent's gate is file-only (d9417a law until the image rebuild
        # ships the finalize fix), so a crashed bench must not leave a
        # gate-satisfying verdict file behind. The log + /work copy carry
        # everything; run.log is uploaded on failed paths by contract.
        with open("/work/serve_bench.json", "w") as f:
            result["verdict"] = "load_failed"
            json.dump(result, f, indent=1)
        print("verdict json: " + json.dumps(
            {"verdict": "load_failed", "boot_s": result["boot_s"]}),
            flush=True)
        return 1

    passes = {}
    for q in {r["q"] for r in result["rows"]}:
        rs = [r for r in result["rows"] if r["q"] == q]
        passes[q] = f"{sum(1 for r in rs if r['ok'])}/{len(rs)}"
    result["pass_by_question"] = passes
    transport_all_200 = all("error" not in r for r in result["rows"])
    result["verdict"] = ("served" if transport_all_200
                         else "served_with_transport_errors")
    if "bench" in result:
        # strip per-row answers from the RECEIPT print (the tar keeps
        # them); stdout stays a summary, forensics stay in the file
        result["bench_summary"] = {
            lbl: d["overall"] for lbl, d in result["bench"].items()}
    with open(os.path.join(args.out, "serve_bench.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({"boot_s": result["boot_s"],
                      "pass_by_question": passes,
                      "verdict": result["verdict"],
                      "bench": result.get("bench_summary")}), flush=True)
    # the gate is the FILE (serve_bench.json); a scored-wrong answer is
    # a finding to read, not a crash to retry. Only transport death is.
    return 0 if transport_all_200 else 1


if __name__ == "__main__":
    sys.exit(main())
