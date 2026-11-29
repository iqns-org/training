# NL→IR and IR→NL — improvement plan (cut 2026-11-29; A–E expanded
# to work packages after F1 went GREEN the same day: `4c7a3e` done,
# manifest clean, both legs 2484/2484 epochs=1, ~7h wall / ~$5 on
# PRO 4500 — D8's comparison table now has its opencode row; this
# plan's job is to earn the cognition row)

# What this plan must beat — the measured state as of 2026-11-29.
# The full comparator sweep has NOT yet produced live model numbers:
# every model-call attempt against nano0:8000 died (chat str/bytes bug,
# fixed; then the vLLM itself started refusing — connection closed
# after the first successful probe). What IS measured:

- **Oracle truth table (live-probed, both directions):**
  - a v1 `WORLD{}` sample: valid under ir-ast-sanity, refused BY NAME
    under `iq inspect` (`E-SYNTAX-ITEM`, FILE ROOT LAW) — the flip,
    observed
  - a clean v2 `IQ{}` sample: accepted by the reader, rejected by the
    legacy oracle (v1 python doesn't know `IQ`) — the oracles are
    NOT interchangeable; the drift line earns its keep
  - `CRON` (unruled head): refused `CRON opens no v2 item`; bare
    `RESUME <g>`: refused `E-SYNTAX-RESUME` (needs quoted execution
    id); `BEGIN LEARN… COMMIT`: accepted, lowers to `GraphAsserts`
    — the reader's accept-set is probed, not assumed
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

The adapter arm (r3 served on :8001) is this plan's first data point
once nano0's vLLM returns — `bin/eval-nlir` cron fires automatically,
success-gated so crashes retry.

## Principles

1. **The deterministic reader IS the reward.** `iq inspect` is a free,
   exact, offline grader, shipped as `--oracle v1|v2|both` and
   truth-table-probed; the v1↔v2 mutual-rejection split IS the flip
   story, logged not averaged away.
2. **Structure first, semantics second.** GBNF-guided decoding makes
   v2-T1 ≈ 100% BY CONSTRUCTION; every T1/T2 point measured after that
   is real behavior. Always report BOTH guided and unguided — grammar
   at serve time is not learning in the weights.
3. **Corpus ⊆ ruled vocabulary — gated by the READER, not the prose.**
   Grammar docs and implementation DO drift (my own draft claimed
   "RESUME accepts rc=0" — the isolated probe disproved it; corrected
   here). Gates derive from accept/refuse probes, never from EBNF
   comments.
4. **Verdict families exist — measure them as such.** equivalence,
   repair, invalid-program golds are intentionally-invalid programs
   (the invalid text IS the answer); the instrument skips T1 there.
   Forcing them into a program grid is the lenient-schema disease at
   the metric layer.
5. **Round-trip is the IR→NL metric.** IR→NL has no single gold but it
   has an inverse: NL→IR. Faithful prose re-serializes to the same
   graph; fluent-but-hallucinated prose does not. Soft direction,
   hard number.

## Phases

Legend: [owner] · status · dependency

### A — substrate: the v2 corpus migration [peer: templates+gbnf / me: regen+holdout+gates] · A2 DONE (gate shipped, currently FAILS = remediation unlanded, as designed) · rest BLOCKED on peer handoff

Brief: `docs/IQIR-V2-REMEDIATION.md`. This blocks every C item —
training on v1 text now manufactures outputs the reader refuses.

- **A1 [peer] Template migration.** `corpora/generate/` prompts +
  scenario skeletons → v2 spellings: `WORLD{}`→`IQ <g> {}` +
  `@PRAGMA`, `READ`→`MATCH`, `SET/ASSERT`→`LEARN`, `GET`→`MATCH`,
  `GOAL/SATISFIES`→door rows, `RECALL`→`SEARCH` vector leg,
  `PREDICT`→`EXECUTE`, `PROJECT`→`AS` list, `$:` sigils, `"""${}`
  literals. *Deliverable: migrated templates, corpora commit.*
- **A2 [me] Vocabulary gate — startable today.** Extend the
  comparator's self-audit: expand templates, run every gold block
  through `iq inspect`, FAIL on any E-code outside the intentional
  verdict families. *Deliverable: `--gate` mode + refuse-list per
  template.* (Turns A1's completeness from opinion into a check.)
- **A3 [me, after A1] Regenerate, never sed.** `bin/ir-scenarios all`
  → datasets/cognition + cognition-dpo rebuilt from templates; v1
  datasets kept as legacy, renamed not deleted.
- **A4 [peer] gbnf → v2 productions** (R3). Guided decoding must emit
  the face the reader accepts; v2-gbnf off the old grammar teaches v1.
- **A5 [me, same commit as A3] Holdout rebase.** Every row's bytes
  change at the flip → content-hash buckets reshuffle → bump the
  holdout law version and rebase in A3's commit (c3d7027 precedent:
  "change = new law version + rebase, never a quiet edit").

*Exit gate: `grep -c "WORLD {" datasets/cognition*` == 0; A2 gate
green for program families; verdict families unchanged-by-design;
prose families ([`:IR-surface`] markers) either verdict-mode or
marker convention fixed — decided in A1, not averaged by the scorer.*

### B — instrumentation [me] · B1 DONE, B2 DONE, B3 blocked (nano0), B4 deferred (after C2), B5 after A3

- **B1 [done] Dual oracle + self-auditing families** (shipped,
  truth-table-probed: `--oracle v1|v2|both`, drift line, verdict
  auto-skip).
- **B2 [startable] Error-code curriculum alignment.** Audit golds'
  named codes vs the reader's real emissions (`E-SYNTAX-ITEM`,
  `E-SYNTAX-RESUME`, `E-SCOPE-001`, `E-REG-001`, `E-FUTURE-002`,
  `E-IO`…) vs ir-ast-sanity's private `E0..E6` set. *Deliverable:
  mapping table + fix-list for A1 templates.* Drift = dead teaching
  material; this is measurable TODAY with zero network.
- **B3 [blocked: nano0] Three-arm controls.** base / r-current /
  r-current+gbnf on the same pairs seed, one runner pass; every
  improvement claim becomes a delta against a live control.
- **B4 [me, after C2 yields T1≥0.5] Round-trip mode.**
  `--roundtrip`: IR_in → NL_out → (NL→IR arm) → IR′; score =
  triple-F1(IR_in, IR′). Before C2 it measures the broken arm, not
  the model — correct to defer.
- **B5 [me, with A3] Per-family ledger curves.** Run-id-stamped
  family×{t1_v1,t1_v2,t2} rows in the evals ledger: r4→r5→r6 per
  family, not one global number.

*Exit gate: three-arm sweep JSON + ledger rows exist; NLIR-PLAN floor
table populated with live numbers; round-trip implemented.*

### C — the improvement loop [peer owns training rounds; I feed it] · BLOCKED behind A + serve, EXCEPT C2-script (SHIPPED: `evals/rft_harvest.py`, selftest green)

- **C1 [peer, DOING as R3] GBNF guided decoding (v2 grammar, after
  A4).** Attacks the measured floor first: the base control isn't
  even v1-fluent, so legality-by-construction is the cheapest
  available win. Report guided AND unguided, always (principle 2).
- **C2 [me, highest leverage] RFT v0 — student-side rejection
  sampling (R4).** `evals/rft_harvest.py`: k≥4 samples temp>0 per
  prompt → keep outputs where `valid_v2` AND triple-F1 ≥ 0.9 → emit
  accepted jsonl as the next dataset. Free grader, exact filter,
  self-growing corpus, zero new hardware; manufactures the EXAMPLES
  a model that never emitted a legal program needs. *Blocked on:
  serve back (inference) + A3 (v2 prompts) for real gain; the script
  itself is startable today against v1 prompts to burn in the
  plumbing.*
- **C3 [peer, after A3] DPO on equivalence pairs.**
  datasets/cognition-dpo already exists as preference data but
  carries `WORLD{}` — A1/A3 move it; target the equivalence family.
- **C4 [peer, after A1] Process supervision (R8).** For repair /
  invalid-program: supervise diagnose-then-fix traces (name the real
  reader code, then emit the fixed program) — golds exist; endpoint-
  only scoring hides the trajectory the small model needs.
- **C5 [me, after 2+ rounds] Data-mixing fit (R5).** Once per-family
  curves (B5) exist across rounds, the mix becomes a regression over
  measured grid — not taste.

*Exit gate: an r-round whose program-family t1_v2 ≥ targets (D table)
with unguided ≥ 0.5 — grammar teaching AND weights learning.*

### D — gates + targets (guided AND unguided, same seed; PENDING = no
    live measurement yet, nano0 down)

| metric | floor (measured/pending) | target (v2 corpus) |
|---|---|---|
| nl-to-ir T1 (reader-valid) | base: invalid (prose) | ≥ 0.90 |
| nl-to-ir T2 (gold-F1) | base: 0.0 (single probe) | ≥ 0.55 |
| program-completion T1/T2 | PENDING | ≥ 0.90/0.65 |
| repair verdict T2 | PENDING (old instrument: weak) | ≥ 0.60 |
| invalid-program T2 | PENDING | ≥ 0.60 |
| equivalence verdict T2 | PENDING | ≥ 0.70 |
| ir-to-nl round-trip F1 | not yet measurable (needs B4) | ≥ 0.60 |

Gates, copied from the opencode program's own law: T1 miss =
template/tooling problem (fix the harness, not the model); T2 stall
AT TARGET = capacity signal (ladder decision, not another epoch);
guided-T1 = 1.00 with unguided-T1 ≈ 0 means the grammar is teaching
and the weights are not — a logged finding, not a pass.

### E — the asymmetry law (design constraint on A–C, not a schedule)

The two directions are not mirror images; no shared curriculum shape:

- **NL→IR** has ONE correct answer per prompt (up to variable
  naming): validity + gold/round-trip grading are exact, and RFT with
  the reader as reward converges cleanly. Do this first (C2).
- **IR→NL** has infinitely many correct answers: gold-F1 on prose is
  a proxy at best, and the honest failure mode is FLUENT-AND-WRONG —
  exactly what T1-style checks cannot see. Its metric is ROUND-TRIP
  (B4), its data is CONTRAST pairs (faithful vs subtly-drifted prose
  over the same graph → C3-style DPO), its RFT filter is round-trip
  F1, not text overlap.
- The arms feed each other: nl→ir RFT survivors BECOME the grader arm
  for ir→nl round-trip. Order: A → C2 → B4 → ir→nl contrast → C5.

## Cost model

Oracle calls are CPU-only (`iq inspect`, zero store writes). RFT at
k=4 ≈ 4× inference on a local model — free lane, no ceiling. Rounds
stay at r-era economics (~$0.54/r3 round; F1's measured real cost:
~7 h on $0.72/hr ≈ $5 for a 5.5K-pair 1-epoch dual-model anchor —
both pipelines now have measured dollar/round, which is what D8
decides against). No item here needs new GPU money; if one does,
that is D8 revisited, decided by the comparison table, not advocacy.

## Decisions folded in

- **D8** (next dollars: cognition remediation-round vs opencode-F2):
  evidence is now two-sided — F1 landed green at ~$5 while the
  cognition side's first number is still blocked on substrate A +
  serve. Default: A/B (free lane) proceeds NOW regardless; C-round
  dollars are cheap enough that D8 is unlikely to starve opencode.
- **D9**: the v1-trained cognition models are NOT the v2 emitter.
  r3-era scores (9/21 on the regex/contains instrument) measured
  text the live reader now refuses BY NAME — retire the emitter claim
  loudly at the A3 commit; the models keep value as persona/prose
  carriers and base controls until RFT rounds.

**Now vs blocked (the honest cut, updated 2026-11-29 evening)**

| item | state |
|---|---|
| A2 vocabulary-gate mode | **SHIPPED** (`--gate`); first run = GATE FAIL by design (all program-family golds v1-rooted) — the check now quantifies A1 |
| B2 code-alignment audit | **SHIPPED** (probe table in remediation doc; E0..E7 vs E-* sets measured, zero overlap, form-sensitivity caveats recorded) |
| C2 harvest script | **SHIPPED** (`evals/rft_harvest.py --selftest` green; live run awaits serve + A3) |
| A1, A4 (templates, gbnf) | PEER — handoff brief + measured code table delivered |
| B3/C1/C2-runs, r3 adapter row | nano0 vLLM down — success-gated cron auto-retries |
| A3, A5, B5 | after A1 |
| B4 round-trip | after C2 delivers usable nl→ir arm |
