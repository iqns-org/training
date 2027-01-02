"""Fleet laws resource (the machine-readable operational law surface).

Extracted verbatim from mcp_trainer/server.py.
"""
from __future__ import annotations

from .instance import mcp

@mcp.resource("trainer://laws", title="Fleet Laws", description="Operational laws of the training fleet.")
def laws_resource() -> str:
    """Operational laws of the training fleet, machine-readable."""
    return """\
FLEET LAWS (each cited; full text SPEC.md, tests are the enforcement):

RECEIPTS & PROVENANCE
- Every claim cites a run id answerable by `qtrain verify`. The lane
  payload IS the job contract — relaunch reuses staged bytes, never
  re-stages (dispatch relaunch).
- 13ak: dataset/image/config bytes are attested IN-POD after sha-verify
  (agent materialize -> attest.json -> manifest). Absence of complaint
  is not proof.
- HOLDOUT LAW v2 (13am): rows bucket by first-message template hash;
  a template held out in round K is held out forever. Row-hash splitting
  leaked ~100% (templated families share variants — synth measured).
  val_set_size is forced 0 by render_config; eval happens post-train
  against the served bytes.

MONEY
- Caps from history, not hope; jobs die at max_cost/max_runtime with a
  stated reason. Over-ceiling offers are never launched: waiting beats
  overbuying.
- 13an DEADMAN: volume-lane pods watch the orchestrator ping; silence
  past grace = save artifacts, stamp deadman, manifest, ask the
  PLATFORM to stop the pod, then exit (r2 law: container exit alone
  does NOT stop RunPod billing — restart loop, ~$3.3, 5 zombies).
  The wiring itself is pinned by test_arm_deadman_wires_the_watchdog —
  an indented-line refactor once SILENTLY DISARMED this while every
  other test stayed green (fixed 86d5e9a). Trust wiring tests, not
  docstrings.

TRAINING
- Qwen3.5 family: text-path LoRA targets ONLY (1a6ea5 VLM trap —
  lora_target_linear bakes dead visual tensors and vLLM then refuses
  the adapter); micro_batch_size 1 (425e6c: fla kernels reject batch>1
  with packing cu_seqlens); per-LoRA chat templates do NOT exist fleet
  wide (13ai) — identity/behavior lives in weights.
- Tool-calling domains: `axolotl preprocess --debug` must show the
  template's tools branch emitting tool-call TOKENS before any spend.
  Otherwise the model pays full price to learn prose ABOUT tools.
- Datasets carry per-row `tools` (field_tools); one arg key = one type
  corpus-wide (HF datasets casting is fatal; extract_opencode.py
  stringifies collisions and RECORDS it).
- Teacher quality is a corpus receipt, not a hope: name the source
  model in the extraction report (qwen3.8-flash self-distillation is
  capability-PROOF, not capability-CEILING).
- Corpus rows are LITERAL: expand.py scans row JSON for $-grid markers,
  and transcripts ABOUT the corpus carry live grid syntax inside tool
  outputs AND tool inputs (receipt 2026-11-28, three steps to truth:
  prepare-domain died "missing $ arrays"; defusing outputs-only left it
  dying — the survivors were inside edit/write ARGUMENTS, the same
  place secrets hid). The extractor deep-scrubs every string a row can
  contain, SELF-TESTS the defuser against expand's exact matcher at
  every start, and VERIFY-FAILS (exit 3) if any live marker survives
  the written file. Generated corpora must be expand-idempotent BY
  CHECK, not by hope.
- Tool NAME whitelist: transcripts carry teacher decoding damage
  (`ash`, `shll`, `tool_use`, `invalid`) — drop, never schema-ify;
  training hallucinated tool names INTO a small model is the tier-1
  failure (extractor receipt 2026-11-27: 19 such calls).

CO-TENANT PAIR MODE (one pod, two recipes)
- MEMORY-GATED, not free: full-CE legs peak ~21.3 GiB EACH at 8192
  (d90d9a — the old launch-bound "fills the idle SM" premise is dead,
  the pair OOMed both legs at step 0). Concurrent pair needs the 48 GB
  class; that class can be unsourceable in a volume's DC (d009dd: 8
  waves / 1800s, no instances) while 24 GB is plentiful — so
  pair_mode="sequential" chains legs one-at-a-time (PAIR_SEQ_MIN_VRAM
  28 — quiet-card 25.2/leg + headroom, c4f1ec): one run_id, one
  manifest, same gate, serialized wall-clock.
- One run_id, one manifest (file map), per-slug output trees + per-slug
  prepared dirs (shared prepared dir = HF fingerprint race). Gate
  requires BOTH trees: half-success fails HONESTLY.
- Never pair two sustained-memory-heavy legs (FFT vs big qlora): an OOM
  kills both models in one manifest. Proven-fit pilot pair: 0.8B-lora +
  4B-qlora.

SAFETY SPINE
- Corpora mounts read-only into RENTED pods: secret scrubbing runs at
  extraction, with an alarm rate that FAILS the build (exit 2). Secrets
  never reach the lane, the pod, or the product.
- Every terminal path terminates the pod; keep-alive only when bytes
  worth money sit on the instance (TrainingError keep_alive).
- Family registry (recipes/_families.yaml, 13al): targets proven false
  are REFUSED at submit_stage for free; re-asking needs new evidence.

QUANT & SERVING
- The train recipe returns NO quant: QLoRA's 4-bit base is training-time
  math, never a product. Artifacts are bf16 adapters; quants are STAGE
  children of a MERGED model (train -> merge -> awq|fp8), each its own
  run row + gate. One train run may fan out to many quant products.
- vLLM (2026 status, maintainer table): FP8+LoRA dynamic switching ✅
  but W8A8 kernels need Ada/Hopper (Ampere dead); AWQ+LoRA ✅ with the
  #50059 caveat — r=32 all-layer adapters over int4 W4A16 go weak/non-
  reproducible on some stacks. bnb-4bit base + adapter switching ❌ —
  never serve a training quant as a product.
- HOLDOUT LAW EXTENSION: adapter holdout NLL does NOT certify the
  quantized product. The QUANTIZED ENDPOINT benches before register
  flips traffic. Quantize-on-hybrid (qwen3.5 GDN) expects PARTIAL
  products — linears without kernels stay bf16; measure the delta.

GUIDANCE vs LAW (assumption audit, 2026-11-27)
- Recipes carry PRIORS, not ceilings: lora_r=32, alpha=64, lr=1e-4,
  epochs=2, adamw_bnb_8bit are tuned defaults that travel by copy —
  NOTHING enforces them; per-task tuning is expected (r scales with
  skill breadth, sequence_len is always task-measured, never tradition).
  Read recipe_report() for the per-knob truth before inventing laws.
- A REFUSAL exists only where money burned: qwen3.5 micro_batch>1
  (fla/cu_seqlens, 425e6c) and adapter-without-target-list (VLM trap,
  1a6ea5). Every refusal cites its run and names its bypass code —
  force_guards=["code"] proceeds knowingly, and the choice is recorded
  on the ledger row (guards spec field). No silent assumptions.
- Silent forcing is a bug: render_config forces val_set_size=0 (law —
  clash recorded even against overrides), logging_steps/save_total_limit
  (soft — recipe-declared value RECORDED in the row when different).
  The packaging bug survived months because the books could not see
  what actually ran; visibility first, refusal only for burns.

PIPELINE DEFAULTS (stage/budget audit, 2026-11-27 — read pipeline_report())
- The silent min_vram=10 stage floor is REMOVED: CPU-only kinds (onnx,
  int8) declare 0 (the floor was EXCLUDING their cheapest fits), and GPU
  kinds declare labeled PRIORS (merge/ablate/holdout 12, awq 16 — the
  4B pilots correct these numbers; DEFAULT_MIN_VRAM fallback is reported
  as an assumption in preflight, never hidden).
- Preflight must quote the SAME kill math as launch: max_runtime is
  SECONDS (/3600, the 425e6c units law) — the /60-vs-/3600 bug class is
  why preflight output is test-pinned against the launch path.
- Estimates name their basis: observed-median / static-prior /
  FALLBACK-30 (unknown kind = a guess the gate runs on — declare it in
  EST_MINUTES or see it in the report). Calibration-contamination law:
  obs samples expire with EST_VERSION, never deleted (cb059d).
- DEADMAN stale-warning threshold derives from QTRAIN_DEADMAN_GRACE_S
  (70% of grace), not a hardcoded 420 — knobs and their watchers cannot
  drift apart.
- HOLDOUT modulo (1-in-50) is a NAMED constant with a law note: changing
  it reshuffles every historical split — that is a HOLDOUT_LAW version
  bump + rebase (c3d7027), never a quiet edit.
- Money gates (QTRAIN_BUDGET/_MARGIN/_RESERVE/QTRAIN_REAP_GRACE) are all
  env knobs WITH defaults stated in pipeline_report — the aggregate gate
  refuses BEFORE launch, the soft kill acts during, the deadman covers
  watcher death. Three layers, one vocabulary. The gate number prices
  INTENT: for full train runs it is max(profile, ceiling x max_runtime)
  — a raised runtime cap is a declared worst case (658ab2 calibration:
  the 60-min profile priced a 104-hour job as $0.77); mini stays on the
  smoke profile (f44f27's other edge: over-pricing starves the cheap
  validation lane), and stages stay profile-kill-consistent.
- IMPORT-ORDER LAW (81d85e): budget snapshots its knobs at module
  import, so budget.py loads the .env ITSELF before reading — an
  operator's QTRAIN_BUDGET=20 in the file was invisible to a CLI that
  imported budget before calling load_dotenv(), and a legal $16 launch
  died as "QTRAIN_BUDGET $5.00". Env file visible at import everywhere;
  process env and knob_set writes still win (load is non-clobbering).
  Regression-pinned by a SUBPROCESS test — in-process can never prove
  an import-order property.
- Remote tuning has a surface: fleet_settings (read values + provenance)
  and knob_set (audited writes). Whitelist exhaustive; money ceilings
  and rate caps DOWNWARD-only over the API, safety floors UPWARD-only —
  a compromised surface can tighten the purse and raise the floors,
  never the reverse. Writes are process-lifetime; persistence is git's
  job (env file/infra, reviewed like code). Image pins and the holdout
  law are git-only by design.
- Idempotence (DUP-POD LAW): every train row carries work_key = sha of
  (dataset sha x rendered configs). Re-submitting identical work that
  already DONE — artifacts still on hand — returns prior_run and buys NO
  pod; the check itself is journaled (state 'unchanged'). retrain=True
  is the deliberate re-roll. A done row whose artifacts were GC'd is a
  receipt for nothing, so then a fresh run is the honest answer.
- Watcher death is a class, now with three machines (da62ed): the agent
  IDLES on boot-revival when a terminal manifest is already on the lane
  (RunPod REVIVES exited containers — re-running was the r2 billing
  loop); launches that arm a deadman without a kill endpoint journal
  'deadman_inert' instead of failing silently; and the janitor HEALS
  open rows past their pod deadline — harvest the lane's truth, else
  close the row and terminate the zombie it claims. A LANDED manifest
  heals IMMEDIATELY (terminal truth needs no deadline — a parked
  revival bills while we wait). An unrun janitor is
  folklore: bin/supervise carries the timer.
- ABANDONED IS NOT STALLED (7a3551: the watchdog SIGTERM'd a healthy
  F1 run at 2.25 s/it, step 1500/2485, because the CONTROLLER restarted
  — routine here). The deadman now fires only on evidence, all content-
  based: manifest on lane -> stop billing at once; job step advancing
  -> WAIT out the silence (the janitor early-heal closes it when the
  epoch lands); step frozen past DEADMAN_STALL_S (1800s) -> cancel +
  finalize, the r2 hung-pod shape. Killing live work is not a fail-safe.

- Recovery rides the CONTRACT (9ddeb5): relaunch reads the pair shape
  (configs[]) off the lane payload, so the VRAM floor applies on the
  recovery path too — a janitor-healed pair on single-leg thinking
  picked a 16GB card and re-burned the OOM; and a live pod matching the
  run-name suffix is ATTACHED, never double-booked (crash between
  pod-create and the ledger write leaves 'pending + no instance').

SEQUENCE LAW (smoke 1ffca0, pinned by the window guard)
- The WINDOW belongs to the DATA (rows + template render, including
  per-sample tools schemas). --mini trims ROWS and epochs — NEVER
  sequence_len: forcing 256 under ~4.6K-token agentic rows produced
  num_samples=0 and step-0 death for both pair legs. submit refuses a
  starved window (bypass code window_starved) BEFORE any pod launches.

MEMORY LAW (receipts da62ed + d90d9a + c4f1ec + 2a7b95)
- Full-materialization cross-entropy costs ~25.2 GiB PER LEG at the
  8192 window x 151,936 Qwen vocab — QUIET-CARD measurement (c4f1ec:
  17.62 in-use + 7.58 attempt on a 23.43 GiB Blackwell; the earlier
  21.3 was a collision-corrupted number). Consequences: the 24 GB class
  cannot hold ANY single leg at 8192; sequential pairs need the 32 GB
  class (floor 28); concurrent pairs need 48 — and d009dd showed the
  volume's DC may not source 48 AT ALL despite catalogs (DC alignment,
  not market absence: preflight later listed A40/A6000/L40S at $0.59+).
- The pinned axolotl has NO CE-optimization path, PROVEN BY TWO
  BEHAVIORAL PROBES: chunks_per_batch (d90d9a) and use_liger (2a7b95)
  both rode the config, left ZERO trace in the pod log, and the OOM
  allocation came back byte-identical at 7.58 GiB — silent drops, no
  error, no effect. Boot dumps also omit ACCEPTED keys
  (gradient_checkpointing lived yet never appears in serialization), so
  absence-from-dump is not schema truth — absence-plus-inert-behavior
  is. The machine: unknown_keys guard on the never-observed signature
  (bypassable, receipted — 2a7b95 BYPASSED it deliberately to run this
  very probe). v2 = dump the schema from the image itself (O4.3).
- The 'sample_packing & sdpa => 0.0 loss' warning is neutralized in
  this build by the sdpa_varlen cu_seqlens patch; attention stays sdpa.
"""

