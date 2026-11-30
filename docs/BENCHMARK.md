# BENCHMARK.md — the nano tier: every measure, every option

Purpose: one place for what has actually been MEASURED about serving on
nano0 (the constrained Orin), what each option costs, and the
out-of-the-box moves that will work here. Every figure carries a
source. Status legend: **LIVE** (in production), **PROBED** (measured
this session), **RECORDED** (in-repo measurement with citation),
**HYPOTHESIS** (plausible, must-probe before quoting as fact).

Hardware/OS constraints in full at docs/NANO0-LANE.md; only the
serving-relevant numbers are restated here.

## 1. The live tier: 0.8B + LoRA (vLLM on nano0)

Config (backends.json `qwen3-05`, PROBED): base `Qwen/Qwen3.5-0.8B`
bf16 (merge-scale 1.52 G) + `--enable-lora` rank-32 adapter pools,
port 8000, `--enforce-eager` (law, see §2), one engine at a time.

| measure | value | status / source |
|---|---|---|
| tok/s graph-mode, base | **55.5** | RECORDED (SPEC:1452) |
| tok/s graph-mode, +LoRA | **34.7** — LoRA compute tax ≈ 37% | RECORDED (SPEC:1452) |
| tok/s eager-mode, base | **10.4** | RECORDED (SPEC:1965) |
| tok/s eager-mode, +LoRA | **7.0** — eager costs ~3.4×/4.9× vs graph | RECORDED (SPEC:1965) |
| bench cognition-r3 (21 checks) | **9/21 pass, 7.1 tok/s med, TTFT 0.36–0.46 s** | PROBED artifact (tmp/bench-r3-fixed.md) |
| canonical 6-question suite | cognition **1/6** (ir-translate 3/3), 34.8 tok/s med — graph era | RECORDED (REGIMES:177, run 03760e) |
| persona eval-history | kandi 3/7, base 3/7, cognition 1/6 | PROBED (`qtrain evals`, Nov-26 rows) |
| voice divergence at temp 0 | kandi ≠ base measurably (terse lowercase vs boilerplate); alias live, adapter REAL | RECORDED (SPEC:1960-1968, run-keyed 29ce66) |
| holdout NLL 0.8B vs base | **1.5927 vs 2.1562 (−26.1%)** | RECORDED (bfa979, PLAN O1) |
| holdout NLL 4B vs base | **1.3273 vs 1.8479 (−28.2%)** | RECORDED (79d61b, PLAN O1) |
| cold start | 8–10 min end-to-end (probe-verified cadence) | RECORDED (AS-BUILT §7) |
| r4 attribution (vs r3) | PENDING — peer lane (bench --record 88bfcf) | open |

Quality caveat RECORDED (REGIMES:172-177): IR SHAPE is learned
(clean READ/BIND/RETURN, json-guard passes), CONTRACTS are not
(abstain/repair/diagnose/emit fail at repeats=3) — translate-pass was
single-sample noise, now pinned.

## 2. The eager law — and what it costs

`--enforce-eager` is mandatory history here: full cudagraph capture
OOM-killed (137) TWICE at the 6 Gi cap after /health passed —
"1.53 Gi model + 650 M KV + TWO rank-32 adapter pools" (RECORDED,
AS-BUILT §7). Cost: the 55.5→10.4 / 34.7→7.0 tok/s cliff in §1.
For sequential measurement traffic the cliff is irrelevant (RECORDED
law); for the persona/UX lane it is not — hence §5 idea #1.

## 3. Artifact ledger (header-scanned, not folklore)

| artifact | bytes | notes |
|---|---|---|
| 0.8B bf16 merge (7a0bcf) | 1.52 G | live base, 186/186 pairs applied |
| 0.8B AWQ (a12f10) | 766 M | ratio 2.0×; int4 linears + bf16 GDN/embed |
| 4B bf16 merge (267033) | 8.41 G | exceeds node's usable RAM — never serveable bf16 here |
| 4B AWQ (60468c) | 3.11 G | ratio 2.7×; I32 1.785 (=7.14/4 exact: ALL linears W4, GDN included) + F16 1.329 (embed table 1.271 G = the cost; lm_head TIED → free) |
| 4B GGUF Q4_K_M (gguf4b) | **2.74 G measured** (`/home/me/models/qwen35-4b-q4km.gguf`, nano0) | embeds ride q8 — the table vLLM cannot shrink; produced by llama.cpp@aa631e0 on-node (build 9 min, convert+quant ~15 min, all userspace, 29 G still free) |
| GDN KV (config-derived) | **32 KB/token** | 8 of 32 layers hold KV (interval 4, 4 kv-heads × 256); 4K×2 seqs ≈ 268 MB; GDN state ~25 MB/seq |

## 4. The options matrix on nano0

| option | engine | footprint | verdict |
|---|---|---|---|
| 0.8B + LoRA | vLLM | pool ~3.0 G | **LIVE** — the comfortable tier; adapters hot-swap (one-base-many-adapters law) |
| 0.8B AWQ | vLLM | ~2.2–2.5 G | fits easily; loader verdict **inherited by class** from the 4B gate (feded9: ct-0.17 engine serves ct-0.20.x artifacts) — nano0 boot itself still unattempted |
| 4B AWQ | vLLM | 4.3–4.6 G (util .55–.6, ctx 4096, seqs ≤2, eager) | **PROVEN 0e1a82+feded9**: vllm 0.34/ct-0.17 serves the ct-0.20.1 artifact — boot 195 s, **9/9 checks** (json exact / echo verbatim / math 42, temp-0 identical, lat 0.13–0.21 s no-think). nano0 boot still unattempted (disk-trap + fleet queue) |
| 4B GGUF | llama.cpp | **~3.0–3.5 G** | **PROVEN ON-NODE**: 3/3 integrity checks (`--no-think`, TTFT <0.8 s, 6.6 tok/s med), tg 8.0 = eager-era parity; CPU build PROBED (no nvcc) — mmap weights (9 s warm / 53 s cold load); raon-1-nano-Q8_0.gguf = GGUF precedent; zero image = no disk trap |
| 4B bf16 | any | 8.41 G | IMPOSSIBLE (total RAM incl. OS < model) |
| 4B/0.8B fp8 | vLLM | ~2.2 G | DEAD on Orin: W8A8 needs Ada/Hopper (sm_87, registry law) |
| vLLM-0.8B + llama-4B co-serve | both | ~6.4 G | exceeds 4.9 G idle-available — physics enforces the one-engine law |

## 5. Out-of-the-box ideas that will work here (each with its probe)

1. **Partial cudagraph capture** — `--cudagraph-capture-sizes 1 2 4`
   instead of full eager: recovers much of the 10.4→55.5 cliff at
   bounded graph memory. *In-band precedent:* the vl-4b backend uses
   exactly this (PROBED from backends.json). Probe: tok/s + peak RSS
   at batch 1–4; OOM-free run = adopt for the UX lane.
2. **`--swap-space=0`** — vLLM defaults to reserving 4 G of HOST RAM
   for preemption swap — over half the node's idle-available, wasted
   for sequential traffic. Status HYPOTHESIS (default not yet probed
   on this build); probe: `free -m` delta with/without the flag.
3. **mmap'd GGUF weights are reclaimable** — on unified memory,
   llama.cpp weights live in page cache (evictable under pressure),
   while a vLLM pool is pinned. The 2.6 G GGUF is *not* 2.6 G of
   hot RAM. Probe: RSS vs `free` under duress while serving.
4. **Quantized KV**: llama `--cache-type-k/v q8_0` halves an already
   tiny 32 KB/token KV → 8K–16K agent contexts on Orin. vLLM
   `--kv-cache-dtype fp8` same idea — probe both for accuracy drift
   on the ir-* gold (KV-sensitive reasoning).
5. **Ngram speculative decoding** (llama.cpp `--spec-type ngram`-era
   flags): agentic output is highly repetitive (IR patterns!), and a
   25 W box is decode-bound — free tokens from the cheap CPU pass.
   HYPOTHESIS — probe: llama-bench tg with/without spec on r4
   outputs; correctness guard: identical temp-0 answers or off.
6. **Offline adapter merge → GGUF export** (`llama-server --lora`
   runtime cost avoided): merge math at conversion time, one clean
   q4 file per persona. Probe: convert WITH `--lora` on the r-latest
   adapter; compare NLL of output artifact vs merged-safetensors
   path (expect tie within noise — the merge stage already proves
   186/186 application).
7. **`--language-model-only`** for VL checkpoints on the text lane —
   RECORDED settled (13ao/(aq): ckpt attaches, namespaced ckpt works).
8. **Prefix caching + keep-alive for bursty sessions** — system
   prompt reuse is pure hit-rate on 32 KB/token KV; probe: TTFT
   second-call delta.
9. **Time-sliced dual engines** (vLLM-0.8B for chat bursts,
   llama-4B for heavy offline work) rather than co-serving — the
   serve-test script's pause/restore pattern is already the
   mechanism, with the HOLD cap keeping it safe.
10. **The GGUF lane as disk-tripwire insurance** — everything that
    can live without the 30 G image should; the node's steady state
    is 1 artifact away from GC lockout (NANO0-LANE §5).

## 6. Pending probes (this doc's open cells)

| probe | unlocks |
|---|---|
| ~~e5f09e serve_bench.json~~ → **CLOSED**: 0e1a82 proved engine-serves (served, deterministic); **feded9 = 9/9** with thinking disabled (json/echo/math, lat 0.13–0.21 s). vLLM-vs-ct-crossing = PROVEN for both AWQ artifacts by class |
| ~~llama-bench pp512/tg128 on q4km~~ → **MEASURED** (nano0, 25 W CPU build, llama.cpp@aa631e0): **pp512 = 28.6 t/s, tg128 = 8.0 t/s** on 2.54 GiB Q4_K_M (4.21 B params). Derived effective read ≈ 22 GB/s (weights-per-token × tg; labeled derived, not datasheet). tg parity with the 0.8B+lora vLLM-EAGER era (7.0 t/s RECORDED) says the 4B-GGUF tier is *usable* on this node at eager-class latency — with zero image and zero pool |
| ~~llama-server :8001 rows~~ → **CLOSED 3/3** (`--no-think` re-run, recorded vs 60468c): json `{"ok": true}` 2/2, echo verbatim 2/2, math `42` 2/2; TTFT 0.67–0.77 s, decode 6.3–6.9 tok/s (math's "0.0" = the one-token-answer floor bench.py's own docstring names) | the GGUF lane's answer-quality rows — DONE |
| r4 attribution bench (peer) | the generation curve on the live tier |
| engine restore + live 0.8B+lora re-bench | refresh §1 rows past the disk-storm era |
| NLIR comparator non-zero rows (cron) | tier-1/tier-2 for the ir families (evals/last/nlir-base-real.json is currently n:0) |

Sources: SPEC.md:1452, SPEC.md:1960-1968, AS-BUILT §7 (+erratum),
REGIMES.md:172-180, PLAN.md O1 scoreboard, tmp/bench-r3-fixed.md,
`qtrain evals`, backends.json PROBED, safetensors headers PROBED,
this session's nano0 sweep (docs/NANO0-LANE.md §1).

## Ops lessons bank (serving-lane probes, 2026-11-30 evening)

- **`pkill -f NAME` inside `ssh '…'` kills its own session** — the remote
  `bash -c` wrapper's cmdline contains NAME, so pkill matches the killer.
  Use `pkill -x` (exact comm) or a saved pid. (Two chains died this way
  tonight; neither ever reached its server.)
- **`curl -s` exits 0 on 503** — a loading llama-server answers 503 and
  poll loops call that "up". Readiness = `curl -sf /health` (llama) or
  HTTPError-catching GET /v1/models (vLLM).
- **llama-server defaults to 127.0.0.1** since the PR#25655 security
  hardening — LAN probes must pass `--host 0.0.0.0` or the engine serves
  perfectly to nobody for 22 minutes (server.log timestamps were the
  witness, not a crash).
- **The hybrid-thinker toggle is engine-neutral in FORM, not in folklore**:
  `chat_template_kwargs.enable_thinking=false` works on BOTH vLLM 0.34
  and llama.cpp@aa631e0 (5-variant probe, `content={"ok": true}` vs
  reasoning-only otherwise); the `/no_think` prompt suffix and
  `thinking:{type:false}` fields are NOT honored by llama.cpp. bench
  grew `--no-think` accordingly (a9131b8).
