# IQIR v2 — corpus remediation finding (2026-11-29)

Status: VERDICT CONFIRMED (probe-verified below). Execution: PHASED,
cross-repo. This file is the coordination artifact; the corpus side
(cognition datasets + scenario templates) belongs to the cognition
tranche owner; the tooling side (T1 oracle, comparator) is mine.

## 1. The finding, in one line

The language the cognition corpus is written in — GraphIR v1
(`WORLD {…} MEMORY {…}`, `READ/SET/ASSERT/GET/QUERY/GOAL/PROJECT/RECALL`)
— is **retired** (D674, operator 2026-10-22) and is now **refused BY
NAME at the reader** (step-3 flip 2026-11-13, `../iq/docs/spec/train.md`
§2 dataset law; FILE ROOT LAW 2026-10-27). Everything trained on v1
text emits text the runtime rejects. The corpora need remediation —
the user's suspicion, confirmed.

## 2. Evidence (all measured, all cited)

- `../iq/README.md`: GraphIR `graphir/1.0` RETIRED (D674); `iqir/2.0`
  (`grammar/iqir.ebnf`) is the text face of record.
- `../iq/docs/spec/train.md` §2 boundary law: "the corpus is graph
  text, read as asserted (v2 verbs only since the 2026-11-13 step-3
  flip: `LEARN`-shaped exports; `WORLD`/`GRAPH` heads refuse BY NAME
  at the reader)."
- Live probe (this box, `iq` binary @ ~/bin/iq):
  - v1 sample (`WORLD { my:a ai:p my:b . }`) → rc=1,
    `E-SYNTAX-ITEM: a v2 file must root in an IQ <graph> { … }
    declaration` + remediation hint (wrap items in IQ root; R7).
  - v2 sample (`IQ <urn:my:demo> { LEARN… MATCH… RETURN }`) → rc=0.
- Census of OUR corpora (grep, 2026-11-29):
  - `datasets/cognition`: **78,590 `WORLD {`** + 16,502 `MEMORY {`;
    keyword counts: 49,945 RETURN, 14,478 READ, 14,271 BIND.
  - `datasets/cognition-dpo`: 5,364 `WORLD {` + 2,141 `MEMORY {`.
  - `generate/` (templates that EMIT them): 11,169 `WORLD {`,
    3,509 `MEMORY {`, plus retired names in live use: GOAL 1106,
    PROJECT 1674, QUERY 20, RECALL 10, PREDICT 16, RETRACT 14,
    ASSERT/SET/GET/COMPARE/TEMPLATE ~30, FUSE 19, AWAIT 0.
  - READ is dead (→ MATCH per GAPS IG-28); BIND and RETURN SURVIVE
    (v2 `item` production: `iq|on|emit|learn|unlearn|match|bind|filter|
    collect|execute|invocation|begin|commit|rollback|resume|search|
    rank|compute|code|compile|return`).

## 3. The wrinkle that makes it survivable

`../iq/crates/iqir/src/lower.rs` (T4): "**A v2 program executes only by
landing on the v1 pipeline**" — LEARN lowers to v1 `GraphAsserts`,
elided scopes materialize the header graph, sigils map onto v1 seats
(L1–L3 laws, pinned in tests/lower.rs). PROBED THIS SESSION:
`BEGIN LEARN {…} COMMIT` through `iq inspect` → rc=0, AST shows
`GraphAsserts` — the lowering claim is observed, not trusted. So v2 is
a TEXT-FACE change with the v1 runtime kept underneath; remediation is
a GENERATION problem (templates, golds, gbnf, prompts, the T1 oracle),
not a runtime one.

Per-item reader behaviour (isolated probes — grammar prose and reader
implementation drift, trust the probe):

| construct | reader verdict |
|---|---|
| `WORLD {…}` root (v1) | `E-SYNTAX-ITEM` — must root in `IQ <graph> {…}` |
| `IQ { LEARN/MATCH/RETURN/RESUME }` | rc=0 accepted |
| `CRON` | `E-SYNTAX-ITEM` — "opens no v2 item" (unruled heads refuse) |
| `RESUME <urn>` bare | `E-SYNTAX-RESUME` — needs a quoted execution id |
| `BEGIN … COMMIT` | lowers to v1 `GraphAsserts` (rc=0) |
| duplicate `PREFIX my:` (before root) | `E-SYNTAX-ITEM` — the ROOT LAW fires FIRST; lexical dup checks never see it (a v1-shaped file fails on ROOT, not DUP-PREFIX) |
| bare integers (`1`) as terms | `E-SYNTAX-TERM` — "bare integers are not valid Graph IR terms" |
| BIND-as-item | `E-SYNTAX-EXPECT` — "expected AS": v2 BIND is `BIND ?x AS …`, not the corpus's `BIND ?x = 1 .` shape |
| out-of-scope var in RETURN | FORM-SENSITIVE: `MATCH{…?u} RETURN ?v` → **`E-SCOPE-001`** "not bound in program"; bare never-bound `RETURN ?x` → ACCEPTED. The reader's scope law is narrower than the corpus's `E2_UNBOUND` (its MOST-taught code, 2,456×) — probe each shape before teaching it |
| effect-after-READ | `E-SYNTAX-EXPECT` "expected AS" on the READ-binding form; `MATCH{} LEARN{}` alone is ACCEPTED |
| `IQ { foo bar baz }` | **ACCEPTED** — grammar is item-shaped; not semantic validation |

**Caveats (probed, not assumed):**
- The reader is a GRAMMAR+SCOPE gate, not an oracle: nonsense items
  pass, some unbound-return shapes pass. T1-gate validity is NECESSARY
  not SUFFICIENT — hence gold-F1 / round-trip always accompany it, and
  the RFT filter is `valid_v2 AND triple-F1 ≥ min` (validity alone
  would harvest garbage).
- ROOT fires before LEXICAL: v1-shaped files always report
  `E-SYNTAX-ITEM`, never their deeper flaws. Verdict-family re-derivation
  (A1) must break programs ALREADY UNDER an `IQ` root to surface the
  per-error codes the corpus should teach.
- triples() was rewritten statement-aware (the v1-era line parser scored
  v2 block-forms as empty sets = free 1.0 — the selftest caught it;
  same silent-1.0 disease class as the lenient schema, in my own code).
| duplicate `PREFIX my:` | `E-SYNTAX-DUP-PREFIX` (warn) + `E-SYNTAX-PREFIX-DUP` (error) |
| bare integer as term | `E-SYNTAX-TERM` — "bare integers are not valid Graph IR terms" |
| BIND as an item | `E-BIND-002` — "expected, got BIND" |
| `RETURN` of unbound var | `E-SCOPE-001` — "not bound in program" |
| garbage-but-IQ-rooted (`foo bar`) | ACCEPTED rc=0 — see caveat below |

**Caveat found by probing:** `iq inspect` accepts nonsense under an
`IQ` root (`IQ <x> { foo bar baz }` → rc=0). The reader is a
GRAMMAR+SCOPE gate, not a semantic oracle — so T1-gate validity alone
is NOT sufficiency; gold-F1 (or round-trip) is the real quality
signal. An RFT filter that used validity only would harvest the
nonsense; the shipped filter is `valid_v2 AND triple-F1 ≥ min`, and
this row is why.

## 4. Phased remediation

**P0 — evidence (DONE, this file).**

**P1 — my side (small, can run any time):**
1. `evals/nlir_eval.py`: add `--v2` T1 oracle mode → **`iq inspect
   FILE`** — the verified validate-only verb (probes this turn: on the
   v1 sample it emits the same `E-SYNTAX-ITEM` refusal with no
   execution; on the v2 sample it prints the lowered AST, `-- ast (1
   items) -- GraphAsserts(...)`). `run` executes; `inspect` analyzes —
   the comparator uses the latter. Score = rc==0 AND no E-* in the
   diagnostic line; keep the v1 python oracle as `--v1` legacy mode.
2. The audit's family classification (program/verdict) re-runs
   automatically under the new oracle; the equivalence-family
   `E6_UNREACHABLE` question gets settled by v2 semantics, not guesswork.

**P2 — corpus side (cognition owner — handoff, this file is the brief):**
1. Template migration in `corpora/generate/` (prompts/ir/*/system.md +
   scenario skeletons): every `WORLD {`→`IQ <g> {` root,
   `READ`→`MATCH`, `SET/ASSERT`→`LEARN`, `GET`→`MATCH`,
   `GOAL/SATISFIES`→rows-at-the-door (IG-30), `RECALL`→`SEARCH`
   vector leg, `PREDICT`→`EXECUTE` through `$:executes`,
   `PROJECT`→`AS` list, `TEMPLATE`→literal law `"""…${…}"""`,
   `QUERY`→recipe-as-data; `$:` spelling for internal mapped terms
   (Q2); `@PRAGMA IQ >= 0.3.0` headers. Canonical example to
   migrate TOWARD: `../iq/fixtures/iqir/iq-ir.iq` +
   `WIP/backlog/iqir/{SPEC,VOCAB,GAPS}.md` (every IG-n ruling).
2. REGENERATE corpora datasets from migrated templates (never
   sed-rename gold text — regen keeps templates and golds
   consistent; the templates are the source of truth).
3. gbnf grammar (`src/ir-generator`/bin/ir-gbnf peer side) to v2
   productions — guided decoding on the old grammar would teach v1.
4. HOLDOUT REBASE: v2 rewrites every row's bytes → content-hash
   buckets reshuffle wholesale → cross-flip eval trends are NOT
   comparable without a rebase (c3d7027 precedent: "change = new law
   version + rebase, never a quiet edit"). Raise the holdout-law
   version in the same commit that flips the corpus.

**P3 — training consequence:**
- r-current (v1-trained) models keep answering but their graph-text
  outputs are reader-invalid post-flip: useful as a BASE control and
  persona carrier, NOT as the IR emitter.
- r-next = v2 corpus, v1-era cost band (~$0.54/round — the economics
  this whole comparison exists to confirm).
- The opencode program is UNAFFECTED at corpus level (transcripts are
  transcripts, literal law) — but note: agentic transcripts that
  embedded v1 IR tool payloads teach v1 mimicry; that's a tier-2
  eval nuance, not a remediation item.

## 5. What was NOT the problem (checked)

- The v1 validator (`src/ir-ast-sanity.py`, bin/ir-sanity) — works as
  designed, for v1; P1 switches the comparator's oracle, the v1
  oracle stays as legacy mode until corpus P2 lands.
- `docs/spec/corpus.md` (iq repo) — about the D586 virtual store
  (RUNTIME/USER/PROJECTION legs), not the training corpus. Name
  collision, no relation.
