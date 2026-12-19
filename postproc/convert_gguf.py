#!/usr/bin/env python3
"""Convert a merged model dir to GGUF (optionally quantized).

This is the training lane's STAGE_SPECS["gguf"] recipe — the documented
fill-in (carriers/llama-cpp.md §"GGUF production pipeline"; model-engines
README: "recipe ownership = the training lane"). Input = the merge stage's
bf16/f32 model dir (LlamaForCausalLM-class config.json + safetensors).
Output = a GGUF, optionally quantized, plus a producer receipt.

LAW — this script ORCHESTRATES the llama.cpp converter, it does not
reimplement it. It locates the tooling and fails LOUDLY when absent: a
silent no-op "conversion" that publishes the base bytes is exactly the
failure the merge no-op (c7cde2) was bought to prevent. Every construction
rejection is logged; nothing is swallowed.

Tooling resolution (first hit wins; the exec env must carry these):
  convert_hf_to_gguf.py : $IQ_GGUF_CONVERT, else $IQ_LLAMA_SRC/, else
                          /opt/convert/ (engines/llama image layout), else
                          the monorepo llamampere-src (dev convenience).
  gguf-py (import path) : $IQ_LLAMA_SRC/gguf-py, else /opt/convert/gguf-py.
  llama-quantize        : $IQ_LLAMA_QUANTIZE, else $IQ_LLAMA_SRC build bin,
                          else on PATH (shutil.which). Optional — a f16-only
                          conversion (--quant none) is valid without it.
  converter interpreter : $IQ_GGUF_PYTHON, else this interpreter.

GGUF converts from MERGES, never from compressed-tensors AWQ dirs —
quantizing a quant is how you forge a bad model (families ruling); an AWQ
input is refused before any conversion runs.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# Quant presets the fleet actually ships (llama-quantize type strings).
QUANTS = ("q4_k_m", "q5_k_m", "q6_k", "q8_0", "q4_0", "q5_0", "q4_k", "q5_k")
# Deterministic ship-artifact name the stage gate (required_files) anchors on.
SHIP_NAME = "model.gguf"
RECEIPT_NAME = "convert_stats.json"


def die(msg: str) -> None:
    raise SystemExit(f"convert_gguf: {msg}")


def _first_existing(cands) -> "Path | None":
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    return None


def locate_converter() -> Path:
    """convert_hf_to_gguf.py — env, llama tree, or image layout.

    The monorepo llamampere-src fallback is DEV-ONLY (opt-in via
    IQ_GGUF_DEV=1): in a stage pod this script lives at /work/inputs/, so
    the relative tree path does not resolve, and silently running a
    converter found by luck under a torch-less interpreter is the exact
    silent-failure mode this tool exists to prevent. Prod resolves via
    IQ_GGUF_CONVERT / IQ_LLAMA_SRC or the engines/llama image's /opt/convert.
    """
    env = os.environ.get("IQ_GGUF_CONVERT")
    src = os.environ.get("IQ_LLAMA_SRC")
    here = Path(__file__).resolve().parent
    cands = [
        env,
        f"{src}/convert_hf_to_gguf.py" if src else None,
        "/opt/convert/convert_hf_to_gguf.py",
    ]
    if os.environ.get("IQ_GGUF_DEV"):
        cands.append(here / "../../model-engines/engines/llamampere/"
                              "llamampere-src/convert_hf_to_gguf.py")
    found = _first_existing(cands)
    if found is None:
        die("convert_hf_to_gguf.py not found — set IQ_GGUF_CONVERT or "
            "IQ_LLAMA_SRC (or run in an image carrying /opt/convert/); "
            "dev only: IQ_GGUF_DEV=1 to use the monorepo tree")
    return found


def gguf_py_path() -> "str | None":
    """gguf-py import root (the converter does `from gguf import ...`)."""
    src = os.environ.get("IQ_LLAMA_SRC")
    for cand in (f"{src}/gguf-py" if src else None, "/opt/convert/gguf-py"):
        if cand and Path(cand).is_dir():
            return cand
    return None


def locate_quantize() -> "str | None":
    """llama-quantize binary — env, llama tree build, PATH. None = absent."""
    env = os.environ.get("IQ_LLAMA_QUANTIZE")
    if env and Path(env).is_file():
        return env
    src = os.environ.get("IQ_LLAMA_SRC")
    if src:
        found = _first_existing([
            f"{src}/build/bin/llama-quantize", f"{src}/llama-quantize"])
        if found:
            return str(found)
    return shutil.which("llama-quantize")


def converter_python() -> str:
    return os.environ.get("IQ_GGUF_PYTHON") or sys.executable


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, env=None) -> None:
    """Run a tooling subprocess; die loudly on a nonzero exit (never silent)."""
    printable = " ".join(str(c) for c in cmd)
    print(f"+ {printable}", flush=True)
    rc = subprocess.run([str(c) for c in cmd], env=env).returncode
    if rc != 0:
        die(f"command failed rc={rc}: {printable}")


def refuse_quant_of_quant(in_dir: Path) -> None:
    """GGUF converts from merges, never from compressed-tensors AWQ dirs."""
    cfg_path = in_dir / "config.json"
    if not cfg_path.is_file():
        return
    try:
        cfg = json.loads(cfg_path.read_text())
    except (OSError, ValueError) as e:                              # noqa: BLE001
        print(f"config.json unreadable, skipping AWQ pre-check: {e}",
              flush=True)
        return
    qc = cfg.get("quantization_config") or {}
    blob = json.dumps(qc).lower()
    if "compressed" in blob or "awq" in blob or "gptq" in blob:
        die(f"input {in_dir} is a compressed-tensors/AWQ/GPTQ dir — GGUF "
            "converts from bf16 MERGES only (quant-of-a-quant is forbidden; "
            "families ruling). Point --in at the merge stage output.")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True,
                    help="merged bf16/f32 model dir (the merge stage output)")
    ap.add_argument("--out", required=True, help="output dir for the GGUF")
    ap.add_argument("--outtype", default="f16", choices=["f32", "f16", "bf16"],
                    help="intermediate conversion precision")
    ap.add_argument("--quant", default="q4_k_m",
                    help="llama-quantize type, or 'none' to ship the "
                         "unquantized conversion")
    a = ap.parse_args(argv)

    in_dir = Path(a.input)
    if not (in_dir / "config.json").is_file():
        die(f"{in_dir} has no config.json — is this a merged model dir?")
    refuse_quant_of_quant(in_dir)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    converter = locate_converter()
    quant = (a.quant or "").strip().lower()
    if quant not in ("", "none", "f16") and quant not in QUANTS:
        die(f"unknown quant {quant!r} (have: {', '.join(QUANTS)}, none)")

    env = dict(os.environ)
    gguf_py = gguf_py_path()
    if gguf_py:
        env["PYTHONPATH"] = gguf_py + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    py = converter_python()
    ship = out_dir / SHIP_NAME
    quantize_to = "" if quant in ("", "none", "f16", a.outtype) else quant

    if not quantize_to:
        # No quantization: convert straight to the ship artifact.
        run([py, converter, str(in_dir), "--outtype", a.outtype,
             "--outfile", str(ship)], env=env)
    else:
        # Quantize: convert to an f16 intermediate, then llama-quantize.
        inter = out_dir / f"model-{a.outtype}.gguf"
        run([py, converter, str(in_dir), "--outtype", a.outtype,
             "--outfile", str(inter)], env=env)
        if not inter.is_file():
            die(f"converter produced no {inter}")
        q = locate_quantize()
        if not q:
            die(f"quant {quant!r} requested but llama-quantize not found — "
                "set IQ_LLAMA_QUANTIZE / IQ_LLAMA_SRC, or --quant none")
        run([q, str(inter), str(ship), quant])
        if not ship.is_file():
            die(f"llama-quantize produced no {ship}")

    if not ship.is_file():
        die(f"no ship artifact {ship} — conversion did not produce it")

    # STATS RIDE A GATED ARTIFACT (same law as merge_stats.json): the receipt
    # is the producer's proof; the stage gate anchors on it + the ship file.
    receipt = {
        "converted_at": datetime.now(timezone.utc).isoformat(),
        "input": str(in_dir),
        "outtype": a.outtype,
        "quant": quantize_to or "none",
        "converter": str(converter),
        "quantizer": locate_quantize() if quantize_to else None,
        "artifacts": [
            {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(out_dir.glob("*.gguf"))
        ],
    }
    (out_dir / RECEIPT_NAME).write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt), flush=True)
    print(f"converted -> {out_dir} (quant={receipt['quant']})", flush=True)


if __name__ == "__main__":
    main()