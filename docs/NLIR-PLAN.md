# NL→IR and IR→NL — improvement plan (cut 2026-11-29)

# What this plan must beat — the measured state as of 2026-11-29 13:4x.
# The full comparator sweep has NOT yet produced live numbers: every
# model-call attempt against nano0:8000 died (chat str/bytes bug, fixed
# this turn; then the vLLM itself started refusing — connection closed
# after the first successful probe). What IS measured:

- **Oracle truth table (live-probed, both directions):**
  - a v1 `WORLD{}` sample: valid under ir-ast-sanity, refused BY NAME
    under `iq inspect` (`E-SYNTAX-ITEM`, FILE ROOT LAW) — the flip,
    observed
  - a clean v2 `IQ{}` sample: accepted by the reader, rejected by the
    legacy oracle (v1 python doesn't know `IQ`) — the oracles are
    NOT interchangeable; the drift line earns its keep
  - a v2 file using `CRON` (unruled head): refused `CRON opens no v2
    item` — the corpus-vocabulary gate is real, enforced by the reader
- **Base model, single probe** (`Qwen/Qwen3.5-0.8B`, temp 0): answered
  `store my:lamp ai:controlledBy my:switch\nread my:lamp ...` — prose
  pseudo-IR that is **invalid in BOTH languages** and scores 0 on
  gold-triple match. The floor is worse than "fluent in v1": the
  untrained base is fluent in neither.
- Earlier sweep attempts recorded `n=0` rows; both garbage ledger rows
  purged. (The purge pattern `0/*` also deleted one REAL Nov-26 row
  `cognition 0/6` — an over-eager glob, acknowledged here rather than
  hidden: history rows must be matched by id+error-signature, never by
  score value. Logged as a correction, per d477af6.)

Read that floor honestly before any target below: the model is not
failing v2 — it has never been *shown* IR at all (this probe hit the
base control, not the r3 adapter; r3 is not currently served — :8001
answers nothing). The adapter arm is the plan's first data point once
nano0's vLLM is back (`bin/eval-nlir` cron fires automatically, the
marker is now success-gated so crashes retry).

## Principles

1. **The deterministic reader IS the reward.** `iq inspect` / the
   lowering diagnostics are free, exact, offline graders. The oracle
   is shipped and truth-table-probed (`--oracle v1|v2|both`), and it
   already earned its keep: the v1↔v2 mutual-rejection split IS the
   flip story, logged not averaged away.
2. **Structure first, semantics second.** GBNF-guided decoding makes
   v2-T1 ≈ 100% BY CONSTRUCTION (grammar gates what the parser
   refuses); then every T1/T2 point measured is real behavior. Always
   report BOTH guided and unguided — grammar at serve time is not
   learning in the weights, and the plan must never let one mask the
   other.
3. **Corpus ⊆ ruled vocabulary — gated by the READER, not the prose.**
   Isolated probes (this session, `iq inspect`): `CRON` refuses
   `E-SYNTAX-ITEM: CRON opens no v2 item` ✓ forbidden-in-prose,
   forbidden-in-reader; `RESUME` is a REAL v2 item but the reader
   enforces its argument shape (`E-SYNTAX-RESUME: needs a quoted
   execution id`); `BEGIN/COMMIT` lower cleanly to v1 `GraphAsserts`
   (rc=0) — the documented "v2 executes by lowering onto v1" is now
   directly observed, not just claimed from lower.rs. Vocabulary gates
   for corpus and gbnf should derive from the reader's accept set —
   grammar docs and implementation DO drift (my own draft claimed
   "RESUME accepts rc=0" — the isolated probe disproved it; corrected
   here).

4. **Verdict families exist — measure them as such.** equivalence,
   repair and invalid-program golds are intentionally invalid programs
   (the invalid text IS the answer) — my self-audit discovered this
   from the oracle's refusal, and the instrument now skips T1 there.
   Don't average the refusal away; don't force a verdict family into
   a program-scoring grid — that's the lenient-schema disease at the
   metric layer.
4. **Round-trip is the IR→NL metric.** IR→NL has no single gold, but
   it has an inverse: NL→IR. Faithful prose re-serializes to the same
   graph; fluent-but-hallucinated prose does not. This turns the soft
   direction into a hard number.

## Phases

### A — substrate (days; blocking everything)
The v2 remediation, per `docs/IQIR-V2-REMEDIATION.md`:
templates → `IQ {…}` root, READ→MATCH, SET/ASSERT→LEARN, GOAL→door
rows, RECALL→SEARCH, `@PRAGMA` headers; datasets REGENERATED (never
sed — templates are the source of truth); gbnf → v2 productions;
holdout law bump + rebase in the same commit (c3d7027 precedent —
otherwise every v2 trend silently compares different splits).
`[$:IR-surface]` markers stay OUT of prose families (they broke
ir-to-nl's gold validity). Owner: peer (templates, gbnf) + me
(regenerate, holdout rebase, oracle).

### B — instrumentation (mine, days)
1. **Round-trip metric** (`--roundtrip`): NL_out → NL→IR arm → IR′;
   score = triple-set F1(IR_input, IR′). Needs a decent NL→IR arm, so
   lands after C3 makes one.
2. Per-family history rows in the evals ledger (run-id stamped):
   r4→r5→r6 curves per family, not one global score. (The row SHAPE
   exists; the first real content lands with the next successful
   sweep — empty rows from the chat-bug era were purged.)
3. Three-arm controls, same pairs seed: base / r-current /
   r-current+gbnf. Every improvement claim becomes a delta against a
   live control, never a memory.
4. Error-code curriculum alignment: invalid-program golds must name
   codes the REAL reader emits (E-SYNTAX-ITEM, E-SCOPE-001,
   E-REG-001, E-FUTURE-002…), not only ir-ast-sanity's private
   E0..E6 — drift here = dead teaching material.

### C — the improvement loop (peer owns training; this feeds it)
1. **GBNF guided decoding** (R3, peer DOING): v2 grammar. The
   floor says why: the base control isn't even v1-fluent (prose
   pseudo-IR), so format is the FIRST wall — guided decoding makes
   the surface legal by construction and every subsequent T1/T2
   point measures behavior instead of grammar. Always report BOTH
   guided and unguided: grammar at serve time is not learning in the
   weights.
2. **RFT — student-side rejection sampling (R4): the highest-
   leverage item here.** Sample k≥4 temp>0 per prompt; keep outputs
   where `--oracle v2` validates AND triple-F1 vs gold ≥ 0.9 (or,
   once B1 lands, round-trip ≥ 0.9). Free grader, exact filter,
   self-growing corpus, no labels, no new hardware — and it attacks
   the measured floor directly: a model that has never produced a
   legal program needs EXAMPLES more than RULES, and RFT
   manufactures them at inference cost only.
3. **DPO on equivalence pairs** (datasets/cognition-dpo exists):
   (equiv, not-equiv) verdict pairs are preference data already — but
   they carry `WORLD{}` today; phase A moves them too. Target: the
   equivalence family (0/6 on the old regex instrument — row purged,
   shape remembered; live T2 pending).
4. **Process supervision (R8)**: for repair/invalid-program, supervise
   the diagnose-then-fix trajectory (name the E-code, then emit the
   repaired program) — those families' golds exist; the endpoint-only
   scoring hides the reasoning the model needs.
5. **Data-mixing (R5)**: once every round emits per-family T1/T2, the
   mix becomes a fitted object over the measured grid, not a taste.

### D — gates + targets (guided AND unguided, same seed; PENDING =
    no live measurement yet, nano0 down)

| metric | floor (measured/pending) | target (v2 corpus) |
|---|---|---|
| nl-to-ir T1 (reader-valid) | base: invalid (prose) | ≥ 0.90 |
| nl-to-ir T2 (gold-F1) | base: 0.0 (single probe) | ≥ 0.55 |
| program-completion T1/T2 | PENDING | ≥ 0.90/0.65 |
| repair verdict T2 | PENDING (old instrument: weak) | ≥ 0.60 |
| invalid-program T2 | PENDING | ≥ 0.60 |
| equivalence verdict T2 | PENDING | ≥ 0.70 |
| ir-to-nl round-trip F1 | not yet measurable (needs B1) | ≥ 0.60 |

Gates, copied from the opencode program's own law: T1 miss =
template/tooling problem (fix the harness, not the model); T2 stall
AT TARGET = capacity signal (ladder decision, not another epoch);
guided-T1 = 1.00 with unguided-T1 ≈ 0 means the grammar is teaching
and the weights are not — a logged finding, not a pass.

## E — the ir→nl / nl→ir asymmetry (design, not schedule)

The two directions are not mirror images and must not share a
curriculum shape:

- **NL→IR** has ONE correct answer per prompt (up to variable
  naming): validity + gold/round-trip grading are exact, and RFT with
  the reader as reward converges cleanly. Do this first.
- **IR→NL** has infinitely many correct answers: gold-F1 on prose is
  a proxy at best, and the honest failure mode is FLUENT-AND-WRONG —
  exactly what T1-style checks cannot see. Its metric is ROUND-TRIP,
  its data is CONTRAST pairs (faithful vs subtly drifted prose over
  the same graph → DPO), and its RFT filter is round-trip F1, not
  text overlap.
- The arms feed each other: the nl→ir RFT survivors become the
  grader arm for ir→nl round-trip. Order: nl→ir first, ir→nl metrics
  second, then the loop is symmetric.

## Cost model

Oracle calls are CPU-only (`iq inspect`, zero store writes). RFT at
k=4 ≈ 4× inference on a local model — free lane, no ceiling. Rounds
stay at r-era economics (~$0.54/r3 round; ~$12 for a 5.5K gen-0 pair
like F1). No item here needs new GPU money; if one does, that is D8
revisited (next-dollar race vs opencode), decided by the comparison
table, not by advocacy.

## Decisions folded in

- **D8 stays open** (remediation-P2 vs opencode-F2 for the next
  dollars) — the ledger rows ARE its evidence; the comparator cron
  (marker-gated, crash-retry now fixed) keeps it current weekly.
- **D9**: the v1-trained cognition models are NOT the v2 emitter.
  r3-era scores (9/21 on the regex/contains instrument) measured
  text the live reader now refuses BY NAME — retire the emitter claim
  loudly at the flip commit; the models keep value as persona/prose
  carriers and base controls until RFT rounds.

## Today's queue (this doc's own first steps)

1. Serve r3 (or its best successor) on :8001 → second ledger row:
   adapter-vs-base delta, real numbers, same seed.
2. P2 handoff executed by owner: template migration + regenerate +
   gbnf flip + holdout rebase (the doc there is the brief).
3. RFT v0: k=4 sampling loop over `--oracle v2`-valid survivors from
   r-current, feed r5. (Me, corpora side, $0 infra.)
4. Round-trip mode implementation once nl-to-ir T1 ≥ 0.5 (until then
   it measures the broken arm, not the model).
