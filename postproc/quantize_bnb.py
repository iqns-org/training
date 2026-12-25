#!/usr/bin/env python3
"""Offline quantization of a bf16/f32 safetensors base -> a PRE-QUANTIZED
artifact directory (the serving seat loads bytes; it NEVER quantizes at
load — operator ruling 2026-12-25, carried by the ModelCard).

Recipe lane: the training lane owns the recipe (model-engines README
ruling); iq-zoo-keeper delegates here (`convert --to bnb:<mode>`, and the
emitted quant Job runs this script inside the pinned bnb-convert image).

Modes (the ladder, validated by the keeper catalog too):
  nf4  — bitsandbytes 4-bit NF4 + double quant (~6GB per 7B-class model:
         the 3090 serving target where bf16 ~21.5GB does not fit)
  int8 — bitsandbytes 8-bit weight-only (higher fidelity, ~half size)

Laws carried:
  - CUDA OR NAMED REFUSAL: bitsandbytes quantizes on-device; a CPU box
    fails loudly here instead of shipping a silent fallback artifact.
  - Quant-of-a-quant is forbidden (the families ruling): an input whose
    config already carries a quantization_config is refused by name.
  - The output is a COMPLETE HF directory (weights + config + tokenizer +
    processor files): a seat points OMNI_MODEL / model_path at it and
    loads with zero quant compute in any boot.
  - convert_stats.json rides beside the artifact (mode, byte counts,
    seconds, stack versions) — the producer's receipt; the KEEPER writes
    its own receipt.json + ledger row over the whole variant.

Usage (the keeper emits exactly this shape):
  python3 quantize_bnb.py --in <base-dir> --out <variant-dir> --mode nf4
"""
import argparse
import json
import shutil
import time
from pathlib import Path

# Aux files a serving seat needs beside the weights (the completeness law:
# a quantized checkpoint that cannot tokenize is not an artifact).
AUX_FILES = [
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
    "merges.txt", "added_tokens.json", "chat_template.json",
    "preprocessor_config.json", "spk_dict.pt",
]


def main() -> int:
    ap = argparse.ArgumentParser(prog="quantize_bnb.py",
                                 description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="input", required=True,
                    help="base dir (bf16/f32 safetensors + config.json)")
    ap.add_argument("--out", required=True, help="variant dir (created here)")
    ap.add_argument("--mode", required=True, choices=["nf4", "int8"])
    a = ap.parse_args()

    src, dst = Path(a.input), Path(a.out)
    cfg_path = src / "config.json"
    if not cfg_path.is_file():
        raise SystemExit(f"refused: `{src}` has no config.json — not a model dir")
    cfg = json.loads(cfg_path.read_text())
    qc = cfg.get("quantization_config")
    if qc:
        raise SystemExit(
            f"refused: input `{src}` is already quantized ({qc.get('quant_method', '?')}) "
            "— quant-of-a-quant is forbidden (the families ruling); point at the "
            "bf16/f32 base or the merge output")

    import torch
    from transformers import BitsAndBytesConfig, AutoProcessor
    if not torch.cuda.is_available():
        raise SystemExit(
            "refused: no CUDA device — bitsandbytes quantizes on-device; run "
            "the bnb-convert Job on a GPU node (or pass --image with the "
            "tooling) rather than shipping a CPU-quantized artifact")

    if a.mode == "nf4":
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.bfloat16,
                                  bnb_4bit_use_double_quant=True)
    else:
        qcfg = BitsAndBytesConfig(load_in_8bit=True)

    t0 = time.time()
    # Architecture-agnostic load: the declared class drives the candidate
    # order (the same fail-closed law phase_se/ablate.py carries — a
    # near-miss class loads silently-random and must be rejected).
    declared = (cfg.get("architectures") or [""])[0]
    itt_first = "ConditionalGeneration" in declared or "Omni" in declared
    order = (["AutoModelForImageTextToText", "AutoModel", "AutoModelForCausalLM"]
             if itt_first else
             ["AutoModelForCausalLM", "AutoModel", "AutoModelForImageTextToText"])
    errors, model = [], None
    import transformers
    for name in order:
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            cand = cls.from_pretrained(str(src), quantization_config=qcfg,
                                       device_map="cuda", torch_dtype=torch.bfloat16)
            got = type(cand).__name__
            if declared and got != declared and "ForConditionalGeneration" not in got:
                errors.append(f"{name}: loaded {got} != declared {declared} (rejected)")
                del cand
                continue
            model = cand
            break
        except Exception as e:  # noqa: BLE001 — next candidate
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")
    if model is None:
        raise SystemExit("model load failed:\n  " + "\n  ".join(errors))
    model.eval()

    dst.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(dst), safe_serialization=True)
    proc = AutoProcessor.from_pretrained(str(src))
    proc.save_pretrained(str(dst))
    for f in AUX_FILES:
        p = src / f
        if p.is_file() and not (dst / f).exists():
            shutil.copy2(p, dst / f)

    in_bytes = sum(p.stat().st_size for p in src.iterdir()
                   if p.is_file() and p.suffix in (".safetensors", ".bin"))
    out_bytes = sum(p.stat().st_size for p in dst.iterdir() if p.is_file())
    stats = {
        "recipe": "bnb", "mode": a.mode, "seconds": round(time.time() - t0, 1),
        "in_dir": str(src), "in_weight_bytes": in_bytes,
        "out_dir": str(dst), "out_bytes": out_bytes,
        "stack": {"torch": torch.__version__,
                  "transformers": __import__("transformers").__version__},
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (dst / "convert_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"QUANT_DONE mode={a.mode} {in_bytes / 1e9:.2f}GB -> "
          f"{out_bytes / 1e9:.2f}GB in {stats['seconds']}s -> {dst}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
