# nano0 — the constrained serving node (measured dossier, 2026-11-30)

Every number here is PROBED (this session, `me@192.168.20.139` =
`nano0.local`) or IN-RECORD (AS-BUILT §7, backends.json, run rows).
Hypotheses are labeled as such — nothing in the feasibility column
rests on an uncited figure.

## 1. The box

| dimension | value | source |
|---|---|---|
| SoC | Orin (nvgpu), aarch64, `memory.total N/A` (unified) | nvidia-smi probe |
| Power | **NV Power Mode: 25 W (MODE 1)** — bandwidth+clock capped | nvpmodel probe |
| CPU | 6 cores; load ~4.2 during llama.cpp build | /proc + uptime |
| RAM | **7546 MB total**; 4886 available with engines OFF | free probe |
| Swap | 5820 MB (402 used at idle) — thrash hazard, not headroom | free probe |
| Root disk | 116 G; **85 used / 25 free (78%) NOW**, after today's GC storm | df probe |
| Disk anatomy | containerd ~49G pre-GC (vllm image ~30G unpacked), models 9.4G, ~/.cache 14G | du probes |
| OS-in-RAM law | "node is 7.5G total with the OS living in the same RAM" — container limit 6 Gi cannot be raised | AS-BUILT §7 |
| One-engine law | "hosts one vLLM engine at a time (~6 GiB of 7.7 GiB)" | nano0-serve-test.sh |

Network (measured this afternoon): LAN pull ~15 MB/s (7.58 GB rsync ≈
8 min), WAN ~12.6 MB/s. Cold vLLM start on this node: ~8–10 min
(AS-BUILT, probe-verified cadence).

## 2. The artifacts (header-scanned, not folklore)

| product | bytes | breakdown |
|---|---|---|
| 0.8B bf16 merge (7a0bcf) | 1.52 G | served today as qwen3-05 + LoRA |
| 0.8B AWQ (a12f10) | 766 M | int4 linears + bf16 GDN/embeds |
| 4B bf16 merge (267033) | 8.41 G | **larger than the node's usable RAM** |
| 4B AWQ (60468c) | 3.11 G | I32 1.785 (ALL linears W4, exact 7.14/4) + F16 1.329 (the 248 320-vocab embed table 1.271 G dominates; lm_head TIED = free) |
| 4B GGUF Q4_K_M (building) | ~2.6 G est | embeds ride q8 — the table vLLM cannot shrink |

GDN KV math (from config.json, measured): full_attention_interval 4 →
**only 8 of 32 layers hold KV**; 8×2×4×256×2 B = **32 KB/token** →
4K ctx × 2 seqs ≈ 268 MB; GDN state ~25 MB/seq. KV is cheap; the
EMBEDDING TABLE is the cost.

## 3. Options on this node

| option | engine | footprint | verdict |
|---|---|---|---|
| **0.8B bf16 + LoRA** | vLLM | pool ~3.0 G (util ≤0.5) | **LIVE LAW** — standing engine; needs `--enforce-eager` (double-137 OOM at cudagraph capture is in-record; the limit cannot rise) |
| **0.8B AWQ** | vLLM | ~2.2–2.5 G | fits with room; vLLM-serving-AWQ gate pending (cloud `e5f09e` era — same loader class as 4B) |
| **4B AWQ** | vLLM | ~4.3–4.6 G = weights 3.11 + KV .27 + ctx/act ~0.9, at util 0.55–0.6, eager, ctx 4096, seqs ≤2 | **arithmetically possible, never attempted** on Orin. Precedent is bad, not fatal: the fleet's 4B-VL attempt (vl-4b) ran util 0.4 + KV 300M + ctx **512** and is scaled 0/0 anyway — 512-ctx is the VL tax, text-4B buys its cheap KV back. First honest signal comes from the cloud gate: if vllm 0.34 can't load the 0.20.1-era format AT ALL, this row dies everywhere |
| **4B GGUF** | llama.cpp | ~3.0–3.5 G (q4 weights + q8 KV + ~250 M RSS) | **the roomiest 4B on this box** — conversion building as we speak (`gguf4b@aa631e0`); no 30-G image → sidesteps the disk doom-loop; `raon-1-nano-Q8_0.gguf` already on the node = GGUF serving is precedented here; OpenAI endpoint → `qtrain bench --url` unchanged. LoRA-hot-swap law weaker (merged product, so moot for this tier) |
| 4B bf16 | any | 8.41 G | **IMPOSSIBLE** — exceeds total RAM incl. OS |
| 4B fp8 | vLLM | ~2.2 G | DEAD HERE: W8A8 kernels need Ada/Hopper; Orin sm_87 unsupported (registry fp8 law) |

Co-serving (vLLM 0.8B + llama 4B ≈ 6.4 G) exceeds idle-available
4.9 G → the one-engine-at-a-time law stays enforced by physics, not
policy.

## 4. Pending probes (finish this dossier)

- ~~vLLM-vs-AWQ gate~~ CLOSED off-node: `0e1a82`+`feded9` proved
  vllm 0.34 serves the 4B artifact 9/9 on Ada — this node's 4B-vLLM
  row is now a DISK question (the 30 G image trap), not a format one.
- `llama-bench` pp512/tg128 → **DONE**: 28.6 / 8.0 t/s (25 W CPU,
  derived ~22 GB/s effective). mmap corroboration: server loaded the
  2.54 GiB model in **9 s** (log timestamps) — page-cache-backed,
  not RAM-pinned.
- llama-server idle RSS under load (probe at :8001 bench).
- vLLM python RSS on aarch64 (next engine boot on the standing
  deployment).
- Whether the image-GC loop re-ignites above ~90% disk (the 25 G
  free we have is NOT slack: it is the GC trip margin).

## 5. The disk rule this node taught twice in one day

The vLLM image (~30 G unpacked) + 14 G caches + 9.4 G models on a
116 G root leaves the node **structurally at GC-threshold**: the
96% storm of 2026-11-30 wasn't an anomaly, it was the steady state
after ONE extra artifact landed. Consequence for optionality:
**anything that needs the vllm image is one artifact away from
eviction-lockout**; the GGUF lane is the only 4B path whose disk
footprint (2.6 G + ~100 MB binaries) doesn't re-arm the trap.

See also: docs/BENCHMARK.md — the measures + options dossier this
node's numbers feed (serving-tier view).
