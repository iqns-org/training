"""Stage contracts, lineage resolution and image selection for dispatch.

Extracted from orchestrator/dispatch.py. Functions that resolve config/ledger
paths accept keyword overrides so dispatch wrappers preserve its test seams.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import yaml

from .config import ROOT, corpora_dir, resolve_recipe
from .ledger import Ledger
from .models import ProviderError

DEFAULT_MIN_VRAM = 10
STAGE_SPECS = {
    "merge": {"script": "merge_adapter.py", "needs_base": True,
              "min_vram": 12,       # PRIOR: base bf16 (4B ~8GB) + deltas +
                                    # save headroom; pilot data corrects it
              "required": ["config.json", "model.safetensors",
                           "merge_stats.json"],
              "max_price_hr": 0.80},
    # R15 (docs/ORACLES.md): contrast activations -> behavior direction;
    # soft mode emits a steering-LoRA spec (rides the vLLM lane), hard
    # mode projects W <- W(I - vv^T). Fuel: `synth contrasts`. The lane
    # ships the pod payload; probe forward-passes run torch-side when
    # the image provides it — direction math is pure python (tested).
    "ablate": {"script": "ablate.py", "needs_base": True,
               "min_vram": 12, "required": ["steer.json"],
               "max_price_hr": 0.80},
    # preludes now carry ONLY the dependency stack (pip drift-fixes until
    # p-v0.1.4+ images land via CI); the stage scripts + util.py ride along
    # as sha-verified file inputs (see submit_stage), so script fixes NEVER
    # wait on an image rebuild.
    "onnx": {"script": "export_onnx.py", "required": ["model.onnx"],
             "min_vram": 0,   # CPU workload — no VRAM floor (was: silent 10)
             "max_price_hr": 0.80,
             # torch 2.6: newer torches dropped the symbolic_opset14
             # symbols optimum 1.x imports; optimum 2.x dropped the
             # exporters extra entirely.
             # PROBE CLOSED 2026-11-25 (9aea4b + 32606b): for qwen3_5_text
             # this pin-set is an IMPOSSIBLE triangle — new transformers
             # breaks optimum 1.x at import (is_tf_available removed),
             # old transformers cannot LOAD the hybrid config. No pin
             # reaches optimum's support list at all. Edge target for the
             # qwen3.5 family is GGUF (SPEC 13al); ONNX here stays for
             # optimum-era families (smollm2 etc.).
             "prelude": "pip install --no-cache-dir -q --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.*'"
                        " && pip install --no-cache-dir -q 'optimum[exporters]<2' onnx"},
    "int8": {"script": "quantize_onnx.py", "required": ["model.int8.onnx"],
             "min_vram": 0,   # CPU workload — same audit finding as onnx
             "max_price_hr": 0.80,
             "prelude": "pip install --no-cache-dir -q onnx"},
    # HOLDOUT STAGE (SPEC 13am): teacher-forced NLL on the content-hashed
    # unseen split, against the train run's adapter bytes. Post-train by
    # design — this axolotl rejects eval_strategy at val_set_size==0 and
    # a random val split would violate the stability law. Retroactive:
    # any historical train run can be scored after the fact.
    # image: "trainer" — 45efe0 died KeyError 'qwen3_5' on the
    # postproc-gpu stack (transformers 4.57.6 predates the hybrid arch);
    # the trainer image knows this generation AND ships peft (axolotl
    # dependency), so no prelude. e7712c (missing peft) taught the same
    # lesson from the other side.
    "holdout": {"script": "holdout_loss.py", "needs_base": True, "gpu": True,
                "min_vram": 12,   # PRIOR: 4B base + adapter scoring; the
                                  # 10GB floor was never validated at 4B
                "image": "trainer", "required": ["holdout.json"],
                "max_price_hr": 0.85},
    "awq": {"script": "quantize_awq.py", "required": ["config.json"],
            "gpu": True, "needs_dataset": True,
            "image": "trainer",
            # 45efe0-class LAW, RE-PROVEN by 5a9084 (2026-11-29): the
            # postproc image's transformers predates the qwen3.5 hybrid
            # — AutoTokenizer on a merged tar dies 'Tokenizer class
            # Qwen3_5Tokenizer does not exist'. Trainer image fixes the
            # arch but ships NO pip IN THE VENV (597cf1: 'sh: 1: pip:
            # not found' for bare pip; 576ec5: '/workspace/axolotl-venv/
            # bin/python: No module named pip' for python -m pip) —
            # ensurepip bootstraps pip INTO THE VERY INTERPRETER that
            # runs the script (cross-interpreter installs would land in
            # the wrong site-packages; --upgrade makes an old bundled
            # pip usable). 6709e3 law: llmcompressor stays pinned to
            # 0.11.0 — the QM-field introspection was written against
            # it. NO cu128 swap: the trainer torch is Blackwell-proven
            # (F1 trained on RTX PRO 4500, bfa979 scored on PRO 4000) —
            # replacing a measured-working torch is the clobbering kind
            # of fix this repo keeps logging.
            # Trainer image: arch-aware transformers (5.22.0, axolotl's
            # own pin — proven by F1) but NO pip in the venv (597cf1:
            # 'sh: 1: pip: not found'; 576ec5: '/workspace/axolotl-venv/
            # bin/python: No module named pip'). ensurepip bootstraps it
            # (52e877: 'Successfully installed pip-25.0.1' — WORKED).
            # THE RANGE IMPOSSIBILITY, measured 2026-11-29:
            #  - llmcompressor latest stable = 0.15.0 (PyPI), requiring
            #    'transformers>=5.15,<=5.21';
            #  - qwen3_5 is ABSENT in transformers v5.21.0 (raw-github
            #    404 on modeling_/configuration_ files); the arch needs
            #    the image-native 5.22.0;
            #  - so NO supported combination loads qwen3.5 — installing
            #    any release the supported way downgrades transformers
            #    below the arch floor and the venv self-collides (52e877:
            #    pinned 0.11.0 [the postproc image's baked fossil] ->
            #    tf 4.57.6 + torch 2.11 -> 'StrictDataclassFieldValidation
            #    Error' on import, 122-line log, zero output).
            # This prelude probes the ONE-MINOR-OVER escape hatch with
            # the FULL direct closure (pypi.org metadata, 2026-11-29):
            # llmcompressor==0.15.0 + compressed-tensors==0.20.1 (its
            # exact pin, ABSENT from the venv — next import wall) +
            # loguru (pilot5's actual death: ModuleNotFoundError).
            # All three --no-deps: tf/torch NEVER touched, the image's
            # coherent tf-5.22 stack stays whole; compressed-tensors
            # 0.20.1's own metadata caps transformers at NOTHING
            # ('>=4.45'), so 52e877's collision was a downgrade
            # artifact, not code incompatibility. Verdict lands in the
            # FIRST log lines (stack echo ~2s after boot). Registry
            # (corpora recipes/_families.yaml awq) flips to true (this
            # run's evidence) or false (this run's death) on the result.
            # 6709e3 law honored: every leg pinned to exact versions.
            "prelude": "python -m ensurepip --upgrade 2>&1 | tail -1;"
                       " python -m pip install --no-cache-dir -q --no-deps"
                       " llmcompressor==0.15.0 compressed-tensors==0.20.1"
                       " loguru && python -c 'import"
                       " transformers, llmcompressor; print(\"stack:\","
                       " transformers.__version__, llmcompressor.__version__)'",
            "max_price_hr": 0.80,
            # PRIOR, deliberately generous: calibration forward-passes the
            # base at full precision; 10 never met a 4B qwen3.5 (registry:
            # awq untested on the hybrid — the pilot corrects this number)
            "min_vram": 16},
     # GGUF CONVERSION — the documented STAGE_SPECS["gguf"] fill-in (the
     # recipe model-engines parked here: carriers/llama-cpp.md §"GGUF
     # production pipeline", README "recipe ownership = the training lane").
     # Input = the merge stage's bf16/f32 dir; output = GGUF (+ quant) +
     # convert_stats.json receipt. CPU workload (converter loads on cpu,
     # llama-quantize is cpu) — same min_vram=0 audit finding as onnx/int8.
     # TOOLING LAW: convert_hf_to_gguf.py + gguf-py + llama-quantize live in
     # the llama tree, NOT in the postproc image; the exec env must carry
     # them (IQ_GGUF_CONVERT / IQ_LLAMA_SRC / IQ_LLAMA_QUANTIZE, or the
     # engines/llama image layout /opt/convert + PATH). Until that image is
     # published (digests.json "llama": "no registry image yet"), run
     # provider=local on a board with the tree (nano0 /home/me/llama/src).
     # Converts from MERGES only — convert_gguf.py refuses compressed-tensors
     # (AWQ) inputs (quant-of-a-quant is forbidden, families ruling).
    "gguf": {"script": "convert_gguf.py",
             "required": ["model.gguf", "convert_stats.json"],
             "min_vram": 0,   # CPU workload — no VRAM floor (as onnx/int8)
             "max_price_hr": 0.80},
    "serve-bench": {"script": "serve_bench.py",
                    "required": ["serve_bench.json"],
                    "gpu": True, "needs_dataset": False,
                    "image": "trainer",
                    # PARTIAL-gate stage (a12f10 law: PRODUCT exists !=
                    # ENGINE serves it). The prelude NEVER pip-installs
                    # into the axolotl venv — 52e877 died
                    # 'StrictDataclassFieldValidationError' the moment a
                    # resolver swapped torch/tf under a coherent stack.
                    # vLLM is a whole torch world (2.14 + nvidia-*);
                    # --target /tmp/vlibs keeps it in a private prefix
                    # the image cannot import from, and the script sets
                    # PYTHONPATH=/tmp/vlibs on the api_server CHILD
                    # only. No `python -m venv` gamble either: whether
                    # the axolotl interpreter ships the venv module is
                    # an UNPROVEN image fact (5-death law). Disk: ~14
                    # GB closure rides the default 30 GB pod disk.
                    "prelude": "python -m ensurepip --upgrade 2>&1 | tail -1;"
                               " python -m pip install -q --no-cache-dir"
                               " --target /tmp/vlibs vllm==0.34.0"
                               " && PYTHONPATH=/tmp/vlibs python -c 'import"
                               " vllm, transformers, torch; print(\"stack:\","
                               " vllm.__version__, transformers.__version__,"
                               " torch.__version__)'",
                    "max_price_hr": 0.80,
                    # 45 PRIOR, deliberately generous: datacenter pip
                    # of the full vLLM closure dominates (~10 min), boot
                    # + first-request warmup ~10, probes minutes. The
                    # obs median self-calibrates like awq's did.
                    # EXEC-A/B UPDATE (2026-12-02, re-homed 2026-12-03):
                    # when the corpora bench config ships (see
                    # _bench_cfg_path — corpora/bench/ is authority),
                    # the profile is NOT the
                    # probe-era ~10 min the obs median remembers — base
                    # download + 2×227 temp-0 chats run ~40-50 min on a
                    # PRO-4000-class card, 2× that on a cheap Ada, and
                    # the default kill threshold (= estimate, $0.15)
                    # cap-murders it mid-run (9a0e10 died at 10.4 min,
                    # the ad4662 holdout's failure shape). 9178f6 then
                    # proved the RUNTIME half matters too: still
                    # RUNNING, pod healthy, when the 3600s ceiling
                    # killed it having spent $0.22 of its $1.50 cap.
                    # Submit shape until the obs median absorbs
                    # bench-profile samples: --max-runtime 9000
                    # --max-cost 1.50.
                    "min_vram": 16},
}

POSTPROC_PIN = ("ghcr.io/iqns-org/postproc"
                "@sha256:e61e6254628793f5003b3a5aeb61b37d913065f11c474380e871fcfda5d361ac")
POSTPROC_GPU_PIN = ("ghcr.io/iqns-org/postproc-gpu"
                    "@sha256:905f4fe0bc64cd6eaca90f87f8d9a418b8b84e2dd17b0862eedf2bd0bec12b2d")


def _postproc_image() -> str:
    return os.environ.get("POSTPROC_IMAGE", POSTPROC_PIN)


def _postproc_gpu_image() -> str:
    return os.environ.get("POSTPROC_GPU_IMAGE", POSTPROC_GPU_PIN)


def _stage_image(spec: dict) -> str:
    """Stage image selection (SPEC 13am): 'trainer' rides the trainer
    digest (its transformers knows the current generation's archs and
    peft ships inside); everything else stays on the postproc pair."""
    if spec.get("image") == "trainer":
        return _image_ref()
    return _postproc_gpu_image() if spec.get("gpu") else _postproc_image()


def _trace_dataset(get_run, run_id: str, depth: int = 4) -> dict | None:
    """Walk the artifact lineage upstream (stage -> stage -> train) until a
    payload carries a dataset reference — calibration provenance is
    inherited, never guessed."""
    rid = run_id
    for _ in range(depth):
        raw = get_run(f"runs/{rid}/payload.json")
        if not raw:
            return None
        p = json.loads(raw)
        ds = p.get("dataset") or {}
        if ds.get("path") or ds.get("url"):
            return ds
        nxt = None
        for inp in p.get("inputs", []):
            if inp.get("name") == "model":
                src = inp.get("path") or inp.get("url") or ""
                m = re.search(r"runs/([^/]+)/artifacts", src)
                if m:
                    nxt = m.group(1)
        if nxt is None:
            return None
        rid = nxt
    return None


def _model_slug(base_model: str) -> str:
    """Qwen/Qwen3.5-4B -> qwen3.5-4b — the slug the PAIR runner uses for
    per-leg output dirs (same internal-base_model preference as
    _pod_hint; the manifest artifact keys are the authority, this mirrors
    the derivation for leg->recipe matching)."""
    return re.sub(r"[^a-z0-9._-]+", "-",
                  str(base_model).rsplit("/", 1)[-1].lower()).strip("-")


def _pair_legs(get_run, run_id: str):
    """Leg directory names in a run's artifact tar (PAIR layout stores
    each adapter under <slug>/; single-leg runs store adapter files at
    the tar root). Read from the MANIFEST (already on the lane) — a
    346MB tar is never re-unpacked for layout discovery. The manifest
    schema (agent finalize.build_manifest) is an `artifacts` dict
    {path: {size, sha256}}; a files[] list shape is accepted as
    fallback for foreign producers.
    Returns: list of leg dirs ([] = definitively FLAT), or None when
    the manifest is unreadable (unknown layout — the caller falls back
    to the legacy flat contract instead of refusing a known-good arg)."""
    try:
        raw = get_run(f"runs/{run_id}/manifest.json")
        if not raw:
            return None
        man = json.loads(raw)
    except Exception:                              # noqa: BLE001
        return None
    # AGENT SCHEMA (finalize.py build_manifest): "artifacts" is a
    # {path: {size,sha256}} dict — the primary. A "files:[{path}]" list
    # is accepted defensively for other producers, but 752fced's claim
    # that the LIVE manifests used it was WRONG (the dry runs it cites
    # enumerated legs correctly through the artifacts dict — see the
    # ce7d2a/313d0b/fe6293 refusal rows carrying real legs).
    paths = list(man.get("artifacts") or {}) or [
        f.get("path", "") for f in (man.get("files") or [])
        if isinstance(f, dict)]
    tops = {}
    for k in paths:
        parts = str(k).split("/")
        if len(parts) > 1:
            tops.setdefault(parts[0], set()).add(parts[1])
    return sorted(d for d, fs in tops.items() if "adapter_config.json" in fs)


def _recipe_base_from_row(run_id: str, leg: str = "", *, root=None,
                          resolve_recipe_fn=None) -> str:
    """Best-effort base_model for stage auto-resolution: the from-run's
    recorded recipe (corpora-relative since the provenance fix) is the
    same file that drove training, so its base_model IS the base —
    requiring --base to repeat it invites drift. PAIR LEGS: with a leg,
    the winner is the recipe whose model slug matches (main or
    pair_recipe) — resolving the 4B leg against the MAIN recipe would
    merge a 4B adapter onto a 0.8B base. Swallows everything:
    unknown/unreachable ledger is simply 'no base', and the caller's
    validation error (which must fire BEFORE any I/O) is actionable."""
    try:
        root = root or ROOT
        resolver = resolve_recipe_fn or resolve_recipe
        led = Ledger(root / "state" / "ledger.db")
        row = led.get(run_id)
        sp = json.loads((row or {}).get("spec_json") or "{}")
        rec = sp.get("recipe")
        if not rec:
            # stage rows record the RESOLVED base_model on their own
            # spec (auto-resolution at their submit) — the ledger's
            # word beats a hand-typed --base (same anti-drift law);
            # this closes the stage-of-stage dead-end that made
            # `stage holdout --from-run <merge>` refuse honest inputs
            return str(sp.get("base_model", ""))
        if leg:
            for key in ("pair_recipe", "recipe"):
                rp = sp.get(key)
                if not rp:
                    continue
                try:
                    bm = str((yaml.safe_load(resolver(rp).read_text())
                              or {}).get("base_model", ""))
                except Exception:                  # noqa: BLE001
                    continue
                if bm and _model_slug(bm) == leg:
                    return bm
        p = resolver(rec)
        return str((yaml.safe_load(p.read_text()) or {}).get(
            "base_model", ""))
    except Exception:                                  # noqa: BLE001
        return ""


def _lineage_base(led: Ledger, run_id: str, depth: int = 4, *,
                  recipe_base_fn=None) -> str:
    """Walk the artifact lineage (stage -> stage -> train) until a base
    model is known: stage rows record base_model, train rows via their
    recipe. Registry gating uses this — the family must come from the
    actual lineage, never from a caller's memory."""
    cur, seen = run_id, set()
    while cur and depth > 0 and cur not in seen:
        seen.add(cur)
        row = led.get(cur)
        if not row:
            break
        spec = json.loads(row["spec_json"])
        if spec.get("base_model"):
            return spec["base_model"]
        if spec.get("recipe"):
            b = (recipe_base_fn or _recipe_base_from_row)(cur)
            if b:
                return b
        cur = spec.get("from_run", "")
        depth -= 1
    return ""


# BAKING STATUS: the (ar) audit asks whether laws are machines or
# folklore. Three were folklore; they are now machines (13ar/av):
# EST_VERSION (budget contamination), merge_law_error (no-op refusal),
# hygiene.classify (proven-junk-only deletion). The pod-kill env
# (QTRAIN_POD_STOP_*) and the holdout bucketing law below still carry
# their audit pointers in (av)/(au) until wired — a constant is the
# first draft of a machine.
HOLDOUT_LAW = 2      # 1 = row-content hash (c3d7027: leaked templated
                     # families); 2 = template-key bucketing


def _holdout_fresh(led: Ledger, get_run, from_run: str) -> str:
    """Domain at the head of the lineage (train row's spec carries it —
    stage rows reference the parent). The rebase input: re-split NOW."""
    cur = from_run
    for _ in range(6):
        row = next((r for r in led.list(include_terminal=True)
                    if r["run_id"] == cur), None)
        if row is None:
            break
        spec = json.loads(row["spec_json"] or "{}")
        if spec.get("domain"):
            return spec["domain"]
        cur = spec.get("from_run") or ""
    raise ProviderError(f"no domain in the lineage of {from_run}")


def _lineage_holdout(get_run, run_id: str, depth: int = 5) -> dict | None:
    """Walk the artifact lineage (stage -> stage -> train) to the payload
    carrying the holdout input (SPEC 13am). Volume-lane payloads only:
    a presign-era holdout URL is expired. None -> caller refuses
    honestly (never a silent zero-eval)."""
    cur = run_id
    while cur and depth > 0:
        depth -= 1
        try:
            raw = get_run(f"runs/{cur}/payload.json")
            payload = json.loads(raw) if raw else {}
        except Exception:                              # noqa: BLE001
            payload = {}
        for i in payload.get("inputs", []):
            name = str(i.get("name", ""))
            if "holdout" in name and i.get("sha256") and i.get("path"):
                return {"name": "holdout.jsonl", "path": i["path"],
                        "sha256": i["sha256"]}
        cur = payload.get("meta", {}).get("from_run", "") \
            or payload.get("from_run", "")
    return None


def _bench_cfg_path(*, root=None, corpora_dir_fn=None):
    """Construction-lane bench config, NEW-HOME-FIRST (2026-12-03
    restructure: authored eval is authority and lives in
    corpora/bench/; the training tmp path is a migration fallback,
    last-looked-for, never authoritative). None = no bench to ship.

    QTRAIN_BENCH_PATH overrides wholesale (phase-0 reword twin,
    2026-12-04): an explicit config pointing at NOTHING must fail LOUD —
    a silent fallback to the default bench would grade the wrong yard-
    stick under the wrong receipt, and a silent None would downgrade
    the run to legacy probes with a happy-looking manifest."""
    ov = (os.environ.get("QTRAIN_BENCH_PATH") or "").strip()
    if ov:
        p = Path(ov)
        if not p.is_file():
            raise RuntimeError(f"QTRAIN_BENCH_PATH={ov!r} is not a file — "
                               "fix the path (a typo must not silently "
                               "swap or drop the bench)")
        return p
    root = root or ROOT
    cdir = (corpora_dir_fn or corpora_dir)()
    for cand in (cdir / "bench" / "construction.json",
                 root / "tmp" / "kb-bench" / "construction.json"):
        if cand.is_file():
            return cand
    return None


def _bench_ship(*, root=None, cfg_path_fn=None) -> bool:
    """Exec-A/B profile predicate (2026-12-02): the bench ships whenever
    the workstation has BOTH the bench config and the relocatable scorer
    trio — submit_stage and preflight must agree on this, so it lives
    once, here."""
    root = root or ROOT
    bc = (cfg_path_fn or _bench_cfg_path)()
    return bc is not None and all(
        (root / rel).is_file() for rel in
        ("orchestrator/bench.py", "src/ir-compile.py",
         "src/ir-check-scenarios.py", "src/ir-ast-sanity.py"))


def budget_kind(kind: str, *, bench_ship_fn=None) -> str:
    """Budget/estimation PROFILE key for a stage kind: serve-bench with
    the exec bench is ~65 min of work, not the probe-era ~10 min the
    bare kind's obs median remembers — conflating them cap-murdered
    9a0e10 (serve-bench-exec law, 2026-12-02)."""
    return "serve-bench-exec" if kind == "serve-bench" and (bench_ship_fn or _bench_ship)() \
        else kind




IMAGE_PIN = ("ghcr.io/iqns-org/trainer"
             "@sha256:226d915dbe5dddc2db69caf3c159a827b8686e5ea9d6f6dd5450ab5bb872acec")
IMAGE_TAG = "v0.5.3"


def _image_ref() -> str:
    return os.environ.get("TRAINER_IMAGE", IMAGE_PIN)


def _image_tag() -> str:
    return os.environ.get("TRAINER_IMAGE_TAG", IMAGE_TAG)

