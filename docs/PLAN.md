# opencode program — delivery plan (cut 2026-11-28)

Goal: a small Qwen (0.8B → 4B → up) distilled from the OpenCode session
DB into an agentic coding assistant, maintained by an IDEMPOTENT,
INCREMENTAL pipeline — "next week only the new transcripts train" — with
every safety layer wired, deployed, and field-proven.

Pins at cut time: training `c3b84c6` (main pushed; tags v0.5.2 agent,
m-v0.5.8 mcp), corpora `e35b938` (LOCAL-ONLY — see D5), suite 275
passed / 1 named skip, balance $7.77 (cap $5.0). Smoke #6 `d009dd` in
flight; its verdict forks O0 (decision point D1). Every number here
cites a run, commit, or tool output — none from memory of a run.

## Definition of done (the program, not the tranche)

1. gen-0 registered endpoint (0.8B + 4B), lineage-complete: corpus sha,
   recipe, image digest, work_key, bench scores on the FROZEN holdout.
2. Tier-1 (valid-call rate ≥ 90%) and tier-2 (action-match ≥ last
   measured floor) pass on the served quantized endpoint.
3. Weekly freshness costs one cron line: extract --delta → mini gate →
   warm_from run → bench → promote-or-reject. Re-running identical
   work is a $0 no-op (DUP-POD law).
4. No unbounded billing mode survives: deadman CAN kill (wired), the
   janitor heals with the full contract, boot revivals park.

## Tranches

### O0 — pilot closeout (gen-0) `[me]` — L, ~$3-5 spend
1. Smoke #6 verdict → per-step wall-clock + measured VRAM/leg on the
   48-class card → full-run estimate (hours, $) presented BEFORE spend.
2. **Budget pre-step**: a full pair at 8192 plausibly exceeds the $5
   cap; QTRAIN_BUDGET raises are env/git acts by law (knob is
   down-only). Raise deliberately at the estimate, not mid-run.
3. Full pair run = gen-0. Ledger receipt: work_key, pair spec, agent
   digest — all already stamped.
4. Fallbacks ride D1/D2 (below).

### O1 — post-pilot chain `[me]` — M, ~$0.3
holdout stage (frozen mod-50 buckets, gold census) → merge → AWQ quant
→ serve (vllm-lora bf16 first per QUANT law; AWQ as the serving
quant; fp8 ONLY if AWQ disappoints AND a stage script exists —
registry says untested, needs Ada/Hopper probe) → bench the QUANTIZED
endpoint (never just the bf16) → register with lineage + tier scores.

STATUS 2026-11-30 (F1 gen-0, all numbers lane-published):
- holdout 0.8B: NLL 1.5927 vs base 2.1562 (-26.1%) [bfa979]
- holdout 4B:   NLL 1.3273 vs base 1.8479 (-28.2%) [79d61b]
- merge 0.8B: true (186/186 applied) [7a0bcf]; 4B: TRUE, 8.41GB real
  bytes, zero problems [267033]
- AWQ 0.8B: TRUE — W4A16 partial, 766MB vs 1.52GB [a12f10]; registry
  flipped true (corpora 1eb60e7); AWQ 4B: TRUE — W4, 3.11GB vs 8.41GB
  [60468c, ~14.7min on Ada → obs sample v:2 self-calibrates the 45
  prior toward reality]. Ratio story consistent: untied/embedding
  layers stay bf16, so 0.8B→2.0x, 4B→2.7x compression.
  SERVE-BENCH PROVEN (feded9): vllm 0.34 loads+answers the artifact
  9/9 no-think (boot 195s, lat 0.13-0.21s, temp-0 deterministic) —
  the ct-0.17-loader x 0.20.1-artifact crossing works; PARTIAL gate
  CLOSED for the AWQ line (corpora f028b60). Stage births along the
  way: d9417a (:8000 neighbor collision + gate-silent-success bug —
  fixed da0584f: gate can fail a run, never unfail one), e5f09e
  (POST-to-GET 405 metronome while the engine served fine).
- ZOMBIE INCIDENT 2026-11-30 (all of O1's cost lesson): harness
  restart killed the chain watcher; the */15 janitor was OOM-killed
  EVERY tick for the zombie's 11.5h life (45 "Killed" lines, swap 4/4
  — my parallel tar-into-RAM probes started the thrash). ~$6.6 bound
  on balance (20.8→13.3; pod record GC'd on terminate, so cost stays
  None — and cost was NEVER written to rows anyway: `led.update
  cost=` exists nowhere, a pre-existing uniform under-report).
  The heal attempt exposed the verdict-authority bug: _harvest fetched
  the 8.4GB mirror BEFORE the ledger write, the GET died at 290MB
  ("peer closed…"), resume()'s failure branch wrote `failed` over a
  lane manifest saying `succeeded, problems: []`. Fixed 02196dd:
  manifest-status = verdict lands FIRST, mirror faults become
  mirror_note, only sha mismatch escalates; NET_MARKERS += "peer
  closed"/"incomplete message body". Third face of ABANDONED IS NOT
  STALLED: dead watcher ≠ dead pod ≠ dead download. 60468c then ran
  the fixed path in production clean (verdict+mirror both OK).
- AWQ recipe (5 deaths mapped): trainer image + ensurepip +
  --no-deps [llmcompressor==0.15.0 compressed-tensors==0.20.1
  loguru]; the tf<=5.21 ceiling is paper, not code (echo proves
  5.22.0+0.15.0 runs).
- volume: 10GB -> 20GB (REST PATCH /v2/network-volumes/{id}
  {"size":20}, lane drained) — this was the D8-adjacent "volume
  call"; "finish it" took it. HEADROOM NOW ~1.4/20GB (merge 8.41 +
  awq-4B 2.59 + prior tars): no new stage may publish until register
  drains the products or the volume grows again — do the size check
  BEFORE submit, not at the ENOSPC'd finalize.
- serve/bench/register: CLOSED for what the lanes allow — RESCRIBED
  afternoon + evening 2026-11-30. The "offline host" was DEAD .lan
  NAMES (both nodes answer mDNS .local; ssh config carried this truth
  since Nov 24 and I tripped on it anyway). nano0: reachable, both
  AWQ products registered (awq08b/awq4b, sha-verified), currently in
  a DISK DOOM-LOOP (vllm image ~30G vs 116G root -> GC eats the pull;
  peer session owns the node fix; qwen deploy parked 0/0 — theirs).
  Serving verdicts, all measured: (1) cloud serve-bench STAGE —
  0e1a82 engine-serves PROVEN, feded9 9/9 no-think; kind built on
  the awq graveyard (--target pip, no venv gamble, ensurepip, pinned,
  stack echo), two instrument bugs caught en route (gate-unfail law
  da0584f, GET-vs-POST); (2) GGUF lane — 4B merge -> llama.cpp
  Q4_K_M 2.74G on-node, llama-bench 28.6 pp / 8.0 tg @25W, :8001
  probes 3/3 (probe-verified engine-neutral toggle), mmap warm-load
  9s. docs/BENCHMARK.md is the artifact; register-into-traffic
  (quadra.yaml backends) stays gated on node disk health + user go.
- laws proven in production during the chain: dup-stage gate (my own
  triple-submit contained to ONE pod — 547a06/3b2fa1/713402 refused,
  9dfe05 law holding); row-deadline (485a22) enforced correctly —
  the ad4662 wire-death was MY contract sizing (90min default on a
  4B leg), fixed by declaring holdout:45 + explicit ceilings.

### O2 — decision loop around the bench `[me; instrument is peer's]` — M
Consume the peer's bench P0s (loader lint, engine preflight,
full-answer sink — `3758120`); my surface adds:
- tier-1 valid-call rate (tool-name whitelist + arg-schema validity on
  holdout sessions) and tier-2 action-match (predicted vs logged call),
  per the accepted expectation tiers;
- decision rule wired where it bites: tier-1 miss = template problem
  (fail the tranche, cite it), tier-2 stall = FFT signal (open FFT
  pilot); thresholds recorded in the registry line next to the model,
  keyword-pinned in tests (no folklore thresholds);
- pipeline_report gains a "gen curve" view (cost + tier scores per
  registered gen) — that series is what makes D7 measurable.

### O3 — generations (the idempotence thread, parts 2–3) `[me]` — L
Part 1 (DUP-POD law, work_key) is LANDED and field-tested (9ddeb5
window).
1. Extractor `--delta`: stable row keys (session_message rowid),
   `opencode-delta.jsonl` + gen tag in `.index.json`; holdout stays
   content-hash-stable so old rows never move buckets (the property
   that makes gen-to-gen numbers comparable). Corpora commit per gen.
2. `warm_from=<run_id>`: resolve prior MERGED model as base_model
   (merge-then-LoRA, NEVER optimizer-resume — per-run configs must
   re-state their own truth); `replay_ratio` recipe PRIOR (0.2,
   labeled movable); manifest lineage: parent_run, delta_sha,
   replay_ratio. Pair legs warm from their own parents independently.
3. Promotion gate: new gen must not regress tier-1/tier-2 on the
   frozen holdout vs last-good gen; regressions chain from last-good,
   not from the failure.
4. Compaction: full-corpus retrain every K gens OR on measured drift —
   K set from the O2 gen-curve, not hardcoded (guidance-vs-law
   doctrine; the LSM framing lives in laws).
5. Weekly cron: extract --delta → submit mini (gate) → warm run →
   bench → register — DUP-POD makes every rung safely re-runnable.

### O4 — fleet hardening `[me + infra handoff]` — M, blocks D4 done
1. **Pod-stop wiring** (the last inert safety layer): public ingress
   URL + MCP_TRAINER_TOKEN on the fleet mcp server AND controller
   `.env` (`9118740` carries the exact quadra.yaml line; route exists
   server-side ≥ m-v0.5.2). Receipt: e2e kill test — kill a watcher
   mid-run, pod self-terminates within grace, journal shows the kill
   (not `deadman_inert`). Until wired, janitor cadence (≤15 min +
   deadline grace) is the bound and this box is a dependency.
2. Fleet mcp deploy to m-v0.5.8+ + live-probe banner == surface
   (pair=, retrain=, knobs, laws must exist on the deployed surface —
   the smoke #2 image-drift lesson generalized).
3. Recipe-key linter (d90d9a class: lenient schema SILENTLY drops
   unknown keys): SHIPPED INTERIM — unknown_keys guard refuses recipe
   keys never observed surviving a post-parse boot dump, never used by
   a trained fleet recipe, nor injected by dispatch (union fixture,
   tests/fixtures/axolotl_schema_keys.json). Limitation learned the
   hard way: boot dumps omit even ACCEPTED keys (gradient_checkpointing
   absent from d90d9a's yet demonstrably lived), so the fixture is
   never-observed-union, not schema truth; refusal is bypassable with
   receipt, and conftest resets the loader cache per test. v2: dump the
   schema from the pinned image itself (cheap stage: python -c on the
   axolotl base, artifacts = the key list) and replace the union.
4. Recovery-path assumption audit (9ddeb5 class): every submit-era
   concept (floor, guards, dup-check, pair shape, est profile)
   re-checked through relaunch() and resume() — the two paths where
   assumptions died twice; pin each with a test.
5. Housekeeping: janitor ages out ancient `verified` dry rows; pods
   get an owner tag (two controllers, one RunPod account, two ledgers
   — today `unclaimed` reap is correctly off; a tag makes the census
   honest).
6. Corpora backup: see D5.

### O5 — capability ladder `[me]` — L, starts only on O0/O2 evidence
- Ladder discipline as decided: 0.8B proves the lane → 4B (pair gen-0
  covers its first full run) → next rung (7/8B-class FFT or LoRA)
  opens ONLY on measured tier curves, not confidence.
- **Liger FLCE image bump**: kills the ~21.3 GiB/leg CE wall → pair on
  20-24 GB cards at ~$0.28/hr. Not free: re-verify the `425e6c`
  (fla, batch-1) and `1a6ea5` (VLM-trap) laws against the new digest
  before any trust; bump deliberately via Dockerfile ARG digest + CI,
  never retag-in-place.
- Long-horizon autonomy stays EXPECTED-WEAK (capacity-bound per the
  accepted tiers) — it is not a delivery gate; do not spend tranches
  chasing it before O5's ladder says the capacity is there.

### O6 — interface points with the peer program (not mine to build)
R1/R2 DPO bundles, R3 GBNF, R6 merge-algebra, self-model IR: when they
land, opencode consumes them via the same stage contract (`submit_
stage`). Cross-listed dependencies: O2's instrument, the gold-holdout
law (peer's `c1c554d`+), and the r4 gold-diversity tranche.

## Decision points (explicit forks, not vibes)

| # | Fork | Trigger | Branches |
|---|------|---------|----------|
| D1 | smoke #6 | result | RESOLVED GREEN: sequential on PRO 4500 Blackwell 32GB ($0.72) trained 44/44 steps both legs (658ab2, done, 18 artifacts, train_loss 0.90, 18.1 min pod). Floors now: concurrent 48 (unsourceable in this volume DC — DC-alignment, not market: preflight shows A40/A6000/L40S in catalog), sequential 28 (quiet-card 25.2/leg + headroom, c4f1ec) |

## Measured economics (658ab2 — the numbers that gate D2)

Mini sequential, PRO 4500 Blackwell: 0.8B ~3.7 s/it, 4B ~5.2 s/it
(5.15 avg incl. warmup), 0.917 packed steps per row at 8192.
Full corpus (22,947 rows) per EPOCH:
- 0.8B: ~21,000 steps x 5.15s ~= 30 h -> $21.6
- 4B:   ~21,000 steps x 5.2s+  ~= 31-41 h -> $22-30
- sequential pair: 1 epoch ~= $44-52; recipes' num_epochs=2 ~= $88-104
Balance at cut: $7.41. The cap was set BEFORE the pilot measured this —
D2 is now a real fork:

| Path | Full-run cost | What it buys |
|------|--------------|--------------|
| F1: 5-6K stratified gen0, 2 epochs | ~$16-22 | real tier scores now; weekly deltas (~582 rows, ~$2/wk) fill in distribution anyway |
| F2: full corpus, 1 epoch | ~$44-52 | maximal data pass; no epoch-2 generalization-repair |
| F3: full corpus, 2 epochs | ~$88-104 | the textbook gen0; pays ~2x F2 for pass 2 |
| F4: faster class (A100-80/H100) | ~$50-90 full-2ep | 3-4x s/it cut at 2-3x rate; net ~= F3, days -> hours of wall |

Recommendation: F1 now (fits current balance + cap raise ~$25), F2/F3 as
a deliberate compaction event later — the GENERATIONS design makes
gen0-size a strategy choice, not a one-way door: deltas keep any gen
current. Weekly delta run at 582 rows: ~$2-3, and DUP-POD makes the
whole cron safely re-runnable.
| D2 | budget raise | before full run | EXECUTED: topped up to $27.40, QTRAIN_BUDGET 5→20 (env act, receipt = this table). F1 CHOSEN: subset 5500, num_epochs 1, PRO 4500 Blackwell sequential pair, runtime 20h — gate-priced $16, expected ~$12. Full-corpus F2/F3 deferred until the O2 tier curve says size buys tier-2 |
| D3 | FFT pilot | tier-2 stall at gen-0 | run `Qwen3.5-0.8B-fft.yaml` single-leg (gate/tooling already built) |
| D4 | "all safety wired" claim | until O4.1 lands | janitor-cadence-bound is NOT wired; the plan's DoD #4 fails while pod-stop is inert — do not call the loop production-grade before the kill-test receipt |
| D5 | corpora remote | disk is a single point | push corpora to Forgejo (recipes/tools are precious; rows are regenerable) — needs explicit user go, like every push |
| D6 | image bump timing | after O1 registers | liger bump goes AFTER gen-0 registers, so a kernel-law regression never contaminates the baseline lineage |
| D7 | compaction K | after ≥3 gens | from the O2 gen-curve; until then K is unset (a movable PRIOR, not a law) |

## Risks & kill criteria

- **Capacity ceiling (accept, don't fight)**: self-distillation from
  same-family qwen3.8-flash proves the LANE, not a ceiling; if tier-1
  passes but tier-2 sits flat across ladder rungs, the program's
  verdict flips from "scale up" to "stronger teacher or RL tranche" —
  that is a finding, logged, not a failure mode to hide.
- **Stock fragility EU-RO SECURE**: 48-class offers exist ($0.59 A40)
  but volume-DC affinity is unproven under load; D1 sequential mode is
  the built-in hedge.
- **Shared worktree, two agents**: interface drift risk — banner==
  surface discipline + tests pin NO version strings; peer files
  (bench.py, synth, infra) stay untouched, commits boundary-clean
  (proven today: peer synth failures excluded from my commits, my
  pin/recipe sweeps never touched their files).
- **Spend guardrail**: program total ≈ $15-25 through O5 first rung;
  aggregate gate + balance gate + rate ceiling are the machines;
  every tranche's cost lands in the ledger, so `qtrain budget` census
  IS the burn chart.

## Today's queue (after this doc)

1. F1 receipt (~14:00; watcher re-armed via `qtrain reconcile 4c7a3e`).
2. **O7 — iqir/2.0 corpus remediation** (docs/IQIR-V2-REMEDIATION.md):
   verdict PROVEN (E-SYNTAX-ITEM refusal live-probed; census: 78,590
   WORLD{ in datasets/cognition alone). P1 = v2 mode of the T1 oracle
   (`iq inspect`) — mine, small. P2 = template+regen+gbnf+holdout
   rebase — COGNITION OWNER HANDOFF (the doc IS the brief). P3 = v2
   corpus retrains ride the r5 tranche economics (~$0.54/round).
   D8 decision: does P2 preempt F2 (full-corpus opencode gen) for the
   next tranche dollars? The comparison evals (once nano0 answers)
   decide — that's the whole point of the comparator.
3. O3.1/O4.3 remain parked behind their receipts (delta run landed;
   linter fixture v2 = dump schema from image, still open).
