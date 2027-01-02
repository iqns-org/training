"""Recipe/config guard laws and gate helpers for dispatch.

Pure config guards (schema linter, window starvation, context-as-target)
extracted from dispatch.py; the mutable schema-key fixture state stays in
dispatch.config_guards for caller monkeypatch compatibility.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from .pod_identity import _pod_hint

# artifact gate law: recipes WITHOUT `adapter:` are full fine-tunes — the
# produced bytes are model*.safetensors shards + config, not an adapter
# pair. Agent finalize defaults (REQUIRED_FILES) are adapter-shaped, so a
# successful FFT round would die at the gate without this override.
_FULL_GATE = ["config.json", "model*.safetensors",
              "tokenizer.json", "tokenizer_config.json"]
_ADAPTER_GATE = ["adapter_config.json", "adapter_model.safetensors",
                 "tokenizer.json", "tokenizer_config.json"]


def _gate_required(recipe: Path, slug: str = "") -> list[str]:
    base = (_ADAPTER_GATE if (yaml.safe_load(recipe.read_text()) or {})
            .get("adapter") else _FULL_GATE)
    return [f"{slug}/{f}" for f in base] if slug else list(base)


def _cfg_slug(recipe: Path) -> str:
    """Filename-safe per-model slug for pair mode (co-tenant outputs)."""
    hint = _pod_hint(recipe=recipe) or recipe.stem
    return re.sub(r"[^a-z0-9._-]+", "-", hint.lower()).strip("-")


GUARD_BYPASS = "pass force_guards=[code] to override a refusal"

KNOB_GUIDE = {
    "lora_r": "PRIOR not law: 32 is corpus convention (works 360M-4B). "
              "Scale to task capacity: format/persona skills often "
              "survive 8-16 (cheaper serving, less overfit); broad "
              "behavior may want 64. Nothing enforces 32.",
    "lora_alpha": "PRIOR: 2x r convention. r/alpha ratio moves effective "
                  "LR more than either alone — tune the ratio, not ritual.",
    "learning_rate": "PRIOR 1e-4 (lora/qlora), 2e-5 (FFT: full weights "
                     "cook at LoRA rates). Advisory refusal only for FFT "
                     ">1e-4; otherwise per-task judgement.",
    "micro_batch_size": "SPLIT CATEGORY: qwen3.5 family >1 = REFUSED on "
                        "BURNED evidence (425e6c step-0 death via fla "
                        "cu_seqlens; c4b9eb/8250dc re-proved via "
                        "overrides). Other families: free (smollm2 runs 2).",
    "num_epochs": "PRIOR 2; preference/FFT regimes often want 1 "
                  "(cognition dpo note: overfits fast). Holdout law is "
                  "what catches overtraining — not this number.",
    "optimizer": "PRIOR adamw_bnb_8bit (fleet-wide, memory-cheap, no "
                 "known harm). adamw_torch fine for small LoRAs.",
    "sequence_len": "TASK-DERIVED, never tradition: rows + template "
                    "render (incl. tools schemas) must fit p99 or you "
                    "train truncation artifacts. opencode agentic = 8192 "
                    "BY MEASUREMENT, chat domains 1024 BY MEASUREMENT.",
    "lora_target_modules": "GUARDED: text-path list is the 1a6ea5 VLM-Trap "
                           "fix (lora_target_linear bakes dead visual "
                           "tensors -> vLLM refuses the adapter). The "
                           "MODULE LIST guards; r stays free.",
    "val_set_size": "always forced to 0 (holdout law 13am) — the recipe "
                    "value is decorative; forcing is RECORDED per row.",
}

DEFAULT_SEQ_LEN = 512   # axolotl's own default when a recipe omits one


def window_guard(leg_cfgs: "list[tuple[str, dict]]", est_tokens: float,
                 ) -> list[dict]:
    out = []
    for leg, cfg in leg_cfgs:
        seq = int(cfg.get("sequence_len") or DEFAULT_SEQ_LEN)
        if est_tokens > 0.95 * seq:
            out.append({"code": "window_starved", "leg": leg, "reason":
                f"{leg}: median row ~{est_tokens:.0f} tokens exceeds "
                f"sequence_len={seq} — packing would yield zero/truncated "
                "samples (1ffca0: num_samples=0, step-0 death). Raise the "
                "window to fit the corpus, or the corpus to fit the "
                "window; do not launch. " + GUARD_BYPASS})
    return out


def loss_mask_guard(leg_cfgs: "list[tuple[str, dict]]",
                    sample_lines: "list[str]") -> list[dict]:
    """Refuse a chat_template dataset whose LEADING ASSISTANT CONTEXT is
    supervised. Burned evidence (run 20261229-035813-d0e84e): rows shaped
    [assistant(ctx), user(q), assistant(gold)] with roles_to_train
    ["assistant"] put 89% of trainable tokens on the long context and only
    ~3% on the gold answer; exec stayed at 5/50 and abstain collapsed
    9/10 -> 1/10. The fix is packaging: user-shape rows put ctx+question
    in ONE user turn, leaving a single assistant gold. This guard catches
    the old shape before a pod is bought; bypass with force_guards when a
    genuinely multi-turn dialogue needs it."""
    out = []
    for leg, cfg in leg_cfgs:
        ds = (cfg.get("datasets") or [{}])[0]
        roles = ds.get("roles_to_train") or ["assistant"]
        if "assistant" not in roles:
            continue
        bad = seen = 0
        for line in sample_lines:
            try:
                msgs = json.loads(line).get("messages") or []
            except Exception:                              # noqa: BLE001
                continue
            amsgs = [m for m in msgs if m.get("role") == "assistant"]
            if len(amsgs) < 2 or not msgs or msgs[0].get("role") != "assistant":
                continue
            seen += 1
            ctx_chars = len(str(amsgs[0].get("content", "")))
            ans_chars = len(str(amsgs[-1].get("content", "")))
            if ctx_chars > 2 * max(1, ans_chars):
                bad += 1
        if seen and bad * 2 >= seen:
            out.append({"code": "context_as_target", "leg": leg, "reason":
                f"{leg}: {bad}/{seen} sampled rows start with a long "
                "assistant CONTEXT turn that roles_to_train supervises "
                "(ctx-as-target: 20261229 run spent 89% of trainable "
                "tokens on context, ~3% on gold). Repackage rows user-shape "
                "(ctx+question in one user turn, single assistant gold) or "
                "mask the context turn. " + GUARD_BYPASS})
    return out
