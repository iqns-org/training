# quadra — KB lane: corpus → semantic knowledge base → training substrate

Status: **DRAFT v1** (2026-12-01). Companions: `FRAMEWORK.md` (the loop;
§6 marks `ingest.*`/`graphs.query` planned — this doc is their law and
§3 is their code), `infra/RAG.md` (the retrieval contract, fleet-side),
`rmcp/crates/rmcp-extract/SPEC.md` (the funnel), `corpora/SPEC.md` §3
(the construction shelves this exists to fill).

## 0. The one idea, applied

FRAMEWORK §0: a model proposes, a deterministic oracle disposes. The
document funnel is that idea with the LLM as proposer and the SHACL/ASK
funnel as disposer — so the KB lane is NOT a new system. It is the
corpus kernel (FRAMEWORK §2) extended one artifact class upstream:

```
source@h ──► md@h ──► ttl@h ──► scenario@h ──► dataset@h ──► run@id ──► model@digest
 (vault)   (twin.md)  (sem.*)   (synth graph)  (expand)     (qtrain)
```

Every arrow is content-addressed and oracle-gated. Nothing below may
weaken that: a row whose ttl@h lineage can't be walked is untrainable
(L2), and a ttl@h produced by an old rule/vocab digest is invalid
downstream (L3 — the registry bytes are already hashed into the rule
digest, so this is mechanical, not aspirational).

## 1. Three faces of one funnel — do not conflate them

The same extraction feeds three consumers with DIFFERENT truth claims.
Conflating them is how a KB rots:

| Face | Where | What lands | Question it answers |
|---|---|---|---|
| **audit** | `vault.meta/<src>.{md,ttl,info}` + `.sem.<rule>.ttl` | PROV-O work graph, evidence-gated assertions, the `.info` envelope | *what happened to this file, and what does it verifiably say* |
| **search** | iq graph via `feed.rs → $:librarian.ingest` | markdown TEXT → chunks + minilm embeddings (`(model, recipe, source-hash)` per chunk) | *what is the corpus saying right now* (RAG) |
| **kernel** | S3 `quadra-ml/graphs/<domain>/<sha16>.ttl` → `ttl@h` | merged, canonicalized, verified SEMANTIC facts only | *what the model trained on* |

Decisions this doc makes, normatively:

- **D1 — the training substrate is `ttl@h` in the kernel, not the IQ
  graph and not the vault twins.** The twins are the audit trail, the IQ
  graph is the serve-time memory; only `ttl@h` carries the L2/L3 digest
  contract the ledger already verifies. (L1: S3, not git; no LFS.)
- **D2 — the provenance `.ttl` never merges into `ttl@h`.** The PROV-O
  work graph describes the extraction; the WORLD block in a scenario
  must contain only domain facts. `include_prov` is a debug flag, not a
  training option.
- **D3 — the search face is prose, not RDF, TODAY.** `feed.rs` ships the
  markdown twin to the librarian door; the verified `*.sem.*.ttl` legs
  do NOT flow into iq. Until a sem→iq leg exists (§5 gap G5), "the KB"
  means two things at once and must be named explicitly in any sentence.

## 2. Weights vs. ledger — the lane decision

The reframe that governs every corpus-assembly call downstream: **a LoRA
over a huge corpus learns the SHAPE of the domain, not its facts — and
baking facts into weights is irreversible.** Three proofs from our own
history:

1. r3 LANED bytes: 97.7% assistant-turn coverage of the persona name,
   and greedy `who are you` still answered "I am Qwen" at token one —
   2.8% first-person openers cannot outvote the pretraining prior
   (corpora SPEC §10). The fact slot behaves the same way as the
   identity slot: an 0.8B adapter over 10k pages of HSE law mostly buys
   HSE-shaped prose plus confident boundary hallucination.
2. mcp-facts gives the ledger `retract`/`asOf`/`explain` (P18). A merged
   adapter gives weights NO equivalent: a retracted wrong fact survives
   every merge, quantization, and deploy as a copy that walks through
   every policy at `stage`.
3. The honesty loop (cite + decline + cleanup, run green twice — mcps
   STATUS 2026-12-01) proves cite-and-refuse are TRAINABLE SKILLS that
   generalize. They generalize from rows whose oracle recomputes the
   answer from the graph (P4/P6/P12/P13) — not from memorized triples.

**Laws:**

- L4 — **Skills in weights, facts in the ledger.** Knowledge-axis rows
  default to KB-USE patterns (P4 round-trip, P6 hops, P12 abstain, P13
  cite, P19 conflict). Distilling facts INTO weights is permitted only
  for small, closed, release-tagged cores (site registers, control
  families, a unit-cost table) — size is what keeps the copy honest:
  you can retrain a register, you cannot audit a corpus.
- L5 — **Classification gates the drop.** `ingest.put` carries a
  `flow: kb|rag|weights|forbidden` classification at PUT time (recorded
  in the vault path convention + the kernel index). Only `weights`-flow
  sources may reach `dataset.build`. The corpora repo's "never mirror
  publicly" law extends: a merged adapter INHERITS the classification
  of its sources, because merge is a copy, not a link. Restricted by
  licence (AS/NZ standards, client IMS) = `kb` or `forbidden`, never
  `weights`.
- L6 — **`$`-grids vary phrasing, never the fact payload.** The r2/r3
  combinatorial-variety lesson (data-audit) applied upward: a knowledge
  row's facts are ground truth (oracle-recomputable from ttl@h); a
  grid-expanded *answer* is fabricated coverage.

## 3. The wiring (shipped 2026-12-01)

Code: `orchestrator/ingest.py`, CLI `bin/ingest`, MCP tools on
`mcp_trainer` (`ingest_put`, `ingest_status`, `ingest_pull`,
`graphs_query`, `graphs_list`). Tools mirror the CLI (FRAMEWORK §6 law).
Stdlib + httpx, DAV + sidecar clients, no new deps.

**Contracts pinned from the Rust fleet (not assumed):**

| Fact | Source |
|---|---|
| source `vault/<rel>` → twin base `vault.meta/<rel>`, artifacts `.md/.ttl/.info`, sem `*.sem.<rule>.ttl` | rmcp-extract README §Layout; `pipeline.rs` `derive_meta_path` |
| DAV auth: Basic, **username slot ignored**, password = token, server digests sha256 | `rmcp-files/webdav.rs::authenticate` |
| extract sidecar binds **127.0.0.1 only** (invariant 5) → `EXTRACT_URL` calls work same-node only; the notify hub (files→extract, match `vault`) is what makes a plain PUT self-driving | `rmcp-extract/server.rs::serve`, rmcp-files README §Notify sinks |
| `/re-extract {paths:[…]}`, `/hooks/vault {event,path}` | `server.rs` routes |
| `.info.sem` = rule → `{artifact:{path}, …}`; the `.info` IS the sem index (malformed info loses only its index) | `pipeline.rs::delete_lane/old_sem` |
| staleness is one compare: `info.sourceEtag` vs `files.stat/head(source)` now | rmcp-extract README |
| kernel lane: `graphs/<domain>/<sha16>.ttl` in bucket `quadra-ml`, header-signed via `storage` | FRAMEWORK L1; `orchestrator/storage.py` |

**Flow:**

```
bin/ingest put construction pump.pdf        # DAV PUT → vault/construction/pump.pdf
  └─ hub notify (auto) ──► rmcp-extract ──► vault.meta/…{md,ttl,info,sem.*}
bin/ingest status vault/construction/pump.pdf   # reads .info: state ok|stale|pending,
                                            # per-rule verdicts (ok/failed/skipped)
bin/ingest pull vault/construction/pump.pdf     # sem ttls (status ok only) →
  canonicalize (merge prefixes, dedupe facts, sort) → sha256 → ttl@h → S3
  + one line in state/graphs.jsonl (the kernel index — runs/index.jsonl pattern)
bin/ingest query construction@<sha16> --ask "my:site1 ai:hasStatus ?s"
  # BGP ASK over ttl@h via the SAME parse_ttl the synth engine uses —
  # the matcher here is a SUBSET (triple patterns, ?vars, literals),
  # honest about it: SPARQL-grade checking stays in the funnel/SHACL side.
```

**Identity law (extends corpora §8):** `ttl@h` is
`<domain>@sha16(canonical bytes)`. Canonicalization is part of the
identity: shards merge in sorted order, duplicate triples collapse, so
the same facts extracted in different orders or by overlapping rules
mint the SAME hash — content-addressed, re-pull is a no-op (`created:
false`), and `pull` twice ≠ a different dataset. Zero-fact graphs REFUSE
to materialize: empty is a gap report, not an artifact.

**Fleet-reader laws (measured live 2026-12-01, KB-ACCEPT §F1–F4 —
the first 63-doc demo round, 110 verified templates out):**

1. The sem twins are REAL turtle (`@base`, `;/,`-lists, full-IRI
   predicates, `^^<iri>` typed literals). ingest owns a fleet reader;
   synth's `parse_ttl` stays the fixture oracle (L3: the lane adapts
   to the oracle, never the reverse).
2. Canonical bytes are DEPLOYMENT-FREE: `@base`-derived entity IRIs and
   the per-install `ex:` vocab face fold to `urn:kb:` namespaces, and
   the fleet's `<#gen-…>` summary block (its subject embeds the FILE
   NAME) is dropped — else two revisions of identical knowledge mint
   different `ttl@h`.
3. Every emitted qname MUST be declared in the @prefix block —
   `E1_UNDECLARED_PREFIX` is a hard checker law, not a warning.
4. Canonical output is read by synth's `parse_ttl`: in-literal `,`/`;`
   lines are SKIPPED (fixture-subset law). Domain-relation lines never
   carry punctuation; metadata lines (~11% measured) do. The cite-
   the-proof family (G10) must read evidence, not the fixture parser.

**Env:** `FILES_DAV` (default `http://127.0.0.1:13016/dav` = tunnel face,
see below; pi00 decommissioned 2026-12-18),
`FILES_TOKEN` (a files ADMIN token — same token class EXTRACT_TOKEN is),
`KB_STORE` (default `vault`), `EXTRACT_URL` (optional, same-node only,
for `health` / direct `hook` / `re_extract`). All secrets env-only, the
config-seam law holds.

### 3b. Fleet wiring (production, landed 2026-12-01)

| piece | where | truth |
|---|---|---|
| rule packs | `mcps/mcp-extract/config/extractors/` → ConfigMap `mcp-extract-rules` (`infra/deploy/app/mcps/update-rules.sh`, or `tar \| ssh kubectl create --from-file`) | 9 rules live-verified on the pod (`/rules` digests after `POST :3017/reload`); the CM mount shadows the image copy — re-apply after ANY rule edit |
| vocab registry | ConfigMap `mcp-extract-ontologies` (`dice.json`) | the boot law bites FOR REAL: `isMemberPartOf` is `toc-guess` in the registry snapshot → `ims.structure` was REFUSED until swapped for `hasMemberPart`. Vocabulary drift is caught, not absorbed |
| lane identity | `mcp-files` auth table: principal `kb-trainer` (admin) | digest in git (`mcps/mcp-files/config/auth_tokens.json`), plaintext only in SOPS `secrets/mcp-trainer.enc.yaml` → secret `mcp-trainer-env`. Additive hot-rotation via the table's mtime poll — no re-provisioning, no restart |
| trainer envs | `mcp-trainer.yaml`: `FILES_DAV=http://127.0.0.1:3016/dav`, `EXTRACT_URL=http://127.0.0.1:3017`, `S3_ENDPOINT=http://127.0.0.1:30900`, `S3_BUCKET=quadra-ml`, `FILES_TOKEN`/`S3_*` via secretKeyRef | hostNetwork pod = node loopback, the SAME faces the extract sidecar uses. Graphs land at `graphs/<domain>/<sha16>.ttl` in the real kernel bucket |
| sidecar budget | `rmcp-files.yaml`: `EXTRACT_LLM_MAX_CALLS_DAY` 300→900, new `EXTRACT_LLM_MAX_TOKENS=12000` | round-2 lessons F6/F7 as fleet config, not folklore |
| trigger | rmcp-files notify hub (`match: [vault]` → `:3017`) | a plain DAV PUT IS the production ingest; `--hook` remains a dev-box affordance (invariant 5) |

**Model law (KB lane, 2026-12-01):** `openai/gpt-oss-120b` on Groq
serverless, pinned identically in `rmcp-files.yaml` + rig recipe.
Fallback `qwen/qwen3.6-27b` is BANNED for this lane: 8x the token price
($1.2/$4.8 per M vs $0.15/$0.6 — ai-router config carries the oss
price), worse canonical-envelope compliance, and its 429 storm produced
the F6 retry cascade (billed). Every `budget=900/day` math in this doc
assumes oss pricing; re-derive it before any model change. (Future
option, not yet taken: route the sidecar through `ai-router` instead of
direct Groq — the router already carries per-principal/day egress
budgets + ledger; direct-key wiring keeps lane accounting ambiguous,
e.g. rig traffic landing on the `iqns-translator` key.)

**Image-train note (the honest boundary):** the deployed mcp-trainer
image (m-v0.5.1, training@7234920) PREDATES `ingest_*/graphs_*` — the
tools landed in main only at 5517297. The env-staged apply DID NOT
LAND: `rollout undo` returned the live pod to the HEAD shape (env =
`CORPORA_DIR` only) before the node went down — the KB-ACCEPT round-3
forensics end the session with pi00 k3s crash-looping on
`bad --node-ip "10.9.0.1,192.168.20.181"` (fleet DOWN; not a lane
defect; the fix is an infra decision, not a re-apply). Convergence
is ONE deliberate m-v0.5.2 train: tag → CI digest → pin + selector/
drift fix → apply, once k3s is stable.

**Until then the lane is production-real from the workstation over a
node tunnel** — same vault, same sidecar, same S3, same rules; only the
tool-host sits workstation-side:

```bash
# pi00 decommissioned 2026-12-18: DAV lives on svc/rmcp-files
# (ClusterIP, hostNetwork=false) on daddy; rustfs is s3-models, NodePort
# 30910 on EVERY node — directly reachable, no tunnel needed.
ssh -f -N -L 13016:$(kubectl -n quadra get svc rmcp-files \
    -o jsonpath='{.spec.clusterIP}'):3016 me@192.168.20.222
FILES_DAV=http://127.0.0.1:13016/dav S3_ENDPOINT=http://192.168.20.222:30910 \
  bin/ingest pull vault/corpus/whs/Model-WHS-Regulations-2025.pdf --domain construction
```

**DNS-alias law (this workstation):** mDNS is dead; `pi00.lan` resolves
ONLY through the ssh-config alias (git yes, bare curl no — tunnel or
ssh-exec). corpora's git remote still names `pi00.local` (mDNS-era):
`git remote set-url origin ssh://git@pi00.lan:30022/quadra/corpora.git`.

## 4. What is NOT wired yet (the honest gap register)

Gaps in dependency order; each names its first victim if skipped.

- **G1 — entity resolution (P20).** The funnel is explicitly per-document
  (mcp-extract SPEC §1 out-of-scope). Without cross-document `sameAs`,
  the "KB" is N per-doc fact dumps: `vault/specs/pump.pdf` and
  `hse/swms-042.md` yield two nodes for one pump. **First victim: P4/P6
  multi-hop rows** — hop-ladders over unresolved graphs teach wrong
  chains with confident golds. The resolution pass itself is oracle-able
  (transitive-closure check + golden pairs), so it belongs in the kernel,
  between pull and `ttl@h`, as its own artifact (`res@h`, rule-style
  digest). Ship it before the corpus is big enough to make the retrofit
  expensive.
- **G2 — rule economy.** Rule authoring is the bottleneck, not
  extraction: 3 rules exist (hazards.swms, org.ims, project.sow), a
  huge corpus needs a dozen+ packs (legal.fwc, specs, xlsx). No
  **rule-yield metric** exists today — funnel rejects are visible, but
  "rule matched 40/2000 docs" is invisible. `coverage.py` is lexical and
  persona-scoped (corpora §5 admits both). **First victim: silent
  knowledge holes** — construction shelves fill unevenly and the bench
  asks questions the corpus never backs, the r2 failure shape again.
  Mechanize: per-rule (docs-matched, triples-emitted, funnel-reject-rate,
  tokens-spent) into `/healthz` + `graphs_list` rollups.
- **G3 — xlsx engine** (FRAMEWORK §3 "[NEW]"): structured tables are the
  cheapest ttl@h per dollar in the whole plan — cmd-driver, no LLM.
  Registers, plant lists, takeoffs. **First victim if skipped: the LLM
  budget burns on prose while the easy knowledge sits unpulled.**
- **G4 — two-lane agreement (P36).** Specs carry drawings and tables;
  text-lane vs vision-lane extractions of the same fact should agree
  (mcp-vision exists). No gate today. **First victim: gold contradictions
  already inside the "verified" tier** — SHACL passes both readings.
- **G5 — sem→iq leg.** D3 above: the SEARCH face is prose-only.
  The graph answers (`?s ?p ?o ?score` rows, citations-by-construction,
  RAG.md) deserve the verified RDF, not just its source text. Mechanical:
  idempotence is already byte-identity at the door.
- **G6 — validator strictness flip (RMCP_SPEC R3).** The Rust funnel
  hand-rolls the SHACL/ASK subset for TS byte-parity; oxirs-shacl full
  SHACL "changes verdicts" (R3, flagged). Verdict changes = L3 invalidation
  of every downstream ttl@h. The shadow-mode diff (SPEC Phase-2 exit)
  is the gate; the funnel digest must ride `manifest.json` lineage like
  any oracle (L3). **First victim: silent corpus re-validations nobody
  asked for** — or worse, nobody noticed.
- **G7 — contamination by GRAPH (P30).** Held-out eval must split by
  domain × graph, not row: rows minted from one ttl@h share golds, so a
  row-level holdout leaks ~100% (the holdout-law v2 lesson, template
  hashing, 13am). Bucket by ttl@h; a graph is train or eval, forever.
- **G8 — rows-per-dollar (P33).** No cost signal per pattern×domain×
  teacher yet; `maxCallsPerDay` is per-rule. **First victim: the outer
  loop optimizes the wrong axis** and mines trivia from cheap rules.
- **G9 — knowledge-slot vs skill-slot eval.** One bench conflating
  "recall the fact from weights" (expect low, L4) with "given the graph,
  derive/cite/refuse" (expect high, the actual product) will fool us the
  way r3's NLL win fooled us on the identity slot. Bench split first,
  before the construction lane gets numbers.

- **G10 — multi-valued golds have no scalar home** (found by the live
  round, KB-ACCEPT F5): real extracted graphs are multi-valued by
  nature (one hazard → N controls/evidence) and the fixture evaluator's
  `ONE.` asserts one row. Scalar families now restrict to unique
  `(s,p)` pairs (pinned by 2 regression tests) — but the rows that
  carry the most P13 value (evidence quotes!) are exactly the filtered
  ones. An EACH-shaped cite-the-proof generator is the knowledge
  axis's next synthesis family.
- **G11 — CLOSED (rmcp e0ac32a, 2026-12-02)**: raw answers cached on the
  PROMPT INPUTS (model|system|user|schema|params), not the ruleDigest —
  frontmatter-only iterations re-gate for $0 (proven live: `cache=12/0`
  on Volume Two after two digest rotations); a prompt edit misses by
  construction, so stale answers cannot impersonate new rules. Receipts
  carry honest `cache {hits, calls}`. F8 follow-through: learned dialects
  persist per model (a8b4178) — the 1:1 200/400 console pairs end.

## 5. Work order

0. **Live acceptance — DONE 2026-12-01** (KB-ACCEPT-2026-12-01.md):
   63 real PDFs → 30 `ttl@h` → 110 oracle-verified templates; fleet-
   reader laws §3; gaps G2/G8 quantified, G10/G11 added.

1. **This cut (done):** wiring (§3) — put/status/pull/query/list, kernel
   index, identity law. Verify against the LIVE funnel: one real PDF in,
   one `ttl@h` out, receipts walkable (`qtrain verify`-style, end to end).
2. **Round 1 (data):** construction rule-pack round — xlsx engine (G3),
   legal.fwc pack, `hse/ ims/ law/au` shelves filled from real ttl@h,
   rule-yield reporting (G2). The funnel's first real customer.
3. **Round 2 (integrity):** entity resolution pass (G1) + two-lane
   agreement gate (G4) + graph-bucketed holdout (G7) + the L5
   classification gate enforced in `dataset.build` (not just documented).
4. **Round 3 (loop):** `loop.plan/step` over the knowledge axis, cost
   signal (G8), sem→iq (G5), eval split (G9). THEN the recursion — the
   ratchet needs oracles that exist, not a scheduler.

Human gates unchanged (FRAMEWORK §5): money (budget.py), taste (rule/vocab
packs via git — a rule is code-shaped truth), release (`domain-YYYY.NN`
tags — still zero tags cut; the first ttl@h-fed run must cut one).

## 6. Verify (agent checklist before trusting a ttl@h)

```bash
bin/ingest health && bin/ingest status vault/<src>     # funnel claimed it
bin/ingest pull  vault/<src> --domain construction     # canonical, refuses empty
bin/ingest query construction@<sha16> --ask "?s a my:Equipment"
python3 - <<'EOF'                                      # lineage walks (L2)
import json
for line in open("state/graphs.jsonl"):
    g = json.loads(line)
    assert g["ttl_h"].split("@")[1] and g["triples"] > 0, g
EOF
```

Never: hand-edit `state/graphs.jsonl` (index, regenerable from S3);
train from `vault.meta` twins directly (bypasses canonicalization — the
identity law is the point); merge a `kb|rag`-classified source into a
weights corpus (L5).

## 10. IQIR-v2 KB dialect (contract ratified by probe, 2026-12-03)

The v1 face (`WORLD{}` roots, `READ`, `EACH/EVENT`, `BIND x = e`) is
DEAD at the reader of record — `iq inspect` refuses it at the file root
(`E-SYNTAX-ITEM`), so every program the v1/v2 corpora emit is illegible
to the runtime of record. The KB lane migrates to this dialect; every
shape below was probed against `~/bin/iq inspect` (0.3.0, grammar
e2364c831) and carries rc=0 — **this table, not memory, is the
template contract**:

```
@PREFIX kb: <urn:kb:entity#>          # no trailing dot; @PREFIX is the
@PREFIX kbv: <urn:kb:vocab#>          # v2 word (IG-1: v1 has no PREFIX)
@PREFIX my: <urn:kb:mine#>

IQ <urn:kb:DOC> {                     # FILE ROOT LAW: root first; the
    LEARN {                           # block declares its graph (D433)
        kb:x kbv:p kb:y .             # facts live inside LEARN (the only
    }                                 # triple-carrying item production)
}
```

| family | program shape |
|---|---|
| lookup (qa/cf) | `MATCH IN <urn:kb:DOC> { kb:x kbv:p my:?v . } AS my:?v.` → `RETURN my:?v.` |
| set (each) | `MATCH IN <g> { … my:?v . } AS my:?v.` → `COLLECT my:?v AS my:?set.` → `RETURN my:?set.` |
| hop-ladder | `MATCH IN <g> { kb:x p my:?m . my:?m q my:?o . } AS my:?m, my:?o.` → `RETURN my:?m, my:?o.` |
| cross-doc (xdoc) | one `IQ` root per doc; `MATCH IN <g1>, <g2> { … }` (scope is a graph_list) → `COLLECT … AS …` → `RETURN` |

**Probed refusals (do NOT re-litigate, do not template against):**
- FLAT `MATCH {…}` with elided scope (item OUTSIDE any IQ block) →
  refused at the reader (E-SCOPE class: "flat elision → validator
  refusal", grammar note on scope_prefix). Elision is legal only for
  items INSIDE a root. The synth templates therefore always emit the
  explicit `MATCH IN <doc>` form; the fixture's elided-scope support
  (first root) exists for checkers/tests, never for corpus bytes.
- `BIND [a, b] AS p` → `E-SYNTAX-EXPR` — list literals are not
  expression primaries; the pair channel is multi-term `RETURN` (v2
  grammar: `return = "RETURN" term ("," term)*`), which parses rc=0.
- `COLLECT (k, v) AS bag` → `E-FUTURE-001` — keyed fold is parked
  (D738, host leg OPEN); single-var `COLLECT v AS x` is live.
- `EACH`/`EVENT` — not v2 items at all (PRUNE PASS, GAPS IG-28..32).
  The v2 set primitive is MATCH→COLLECT; no loop construct exists.

**Fixture semantics for v2 (the KB lane defines execution until G5
sem→iq lands; `src/ir-compile.py` + `ir-check-scenarios.py` carry it):**
- `IQ` root + its LEARNs = **setup** (context_nodes): facts populate
  the named graph; they are NOT program deltas (world_add stays clean).
- `MATCH … AS vars` yields the solution set; **bare `RETURN var`**
  preserves the ONE. law (≠1 solution → error); `COLLECT` folds all
  solutions into an ordered list bound to the handle; multi-term
  `RETURN a, b.` yields one tuple per solution (list of pairs).
- Named graphs: `MATCH IN <iri>` resolves against the LEARN'd roots;
  elided scope = the file's first root (IG-33 default graph).

**Gate law:** every minted template must pass `iq inspect` rc=0 on
(ctx + gold) BEFORE it enters the corpus — synth refuses templates the
reader refuses, same fail-loud discipline as the bench gold audit.
`IQ_BIN` env overrides the binary path; a missing binary SKIPS the
gate with a loud stderr line, never silently. Gate and gold failures
are recorded SEPARATELY (`preflight_fail` = fixture/gold break,
`gate_fail` = grammar/reader break): a stage that cannot distinguish
them cannot fix either.

**Namespace profile law (2026-12-03):** every IRI the lane WRITES is
client config, never a literal in the templates — the closed-world root
(`graph`), the variable namespace (`var`), the synthetic provenance
vocab (`vocab` + its `vocab_iri`), and the preferred entity prefix
(`entity`) resolve in one place: `NS_DEFAULTS` < `ledger/<domain>/NS.json`
< `--ns` (inline `k=v,k=v` or a JSON path), and the resolved profile is
pinned into the run receipt (`stats["ns"]`). `my:?v`-style VARIABLES
need no `@PREFIX` declaration (probed rc=0) — the v1 EMIT-IRI machinery
(MY_PREFIX/_each_ctx) is retired with COLLECT. Related fuse laws: alias
bases avoid every member-declared prefix (a client's `k1:` is never
stolen); two members mapping one prefix NAME to different IRIs REFUSE
the cluster (`stats["refused"]`) rather than silently last-write-merge;
the join-key shape is `--code-re` (ISO/NCC numbering is our domain's
convention, not a law); `--fuse-lines` exposes the sequence-budget cap.
Zero-row signals differ by face — `preflight`'s not-derivable probe
accepts BOTH v1's "0 rows" and v2's "MATCH bound nothing".

Display-artifact caution (near-miss, 2026-12-03): this harness renders
`/1999/02/22` as `1999-02-22` in some text views — a "malformed RDF
namespace" was almost "fixed" because read/grep output lied while
`hexdump`/ord() showed the bytes were already canonical. Character-
identity claims need byte-level verification before action, same law as
every other claim.

Why this helps the model, not just the spec: the v2 word-set is
`MATCH/RETURN/COLLECT/LEARN` — v1's `EACH/DO/EVENT/BIND[=]` (the
constructs 276 hops rows and 1,095 each rows failed to teach) no
longer exist; the pair-return that failed at 0/40 is now just
`RETURN ?m, ?o.` — the same word the model already uses for lookups.

## 11. Row stamps & family floors (F2, v3 2026-12-03)

The v2 yardstick proved the zeros in each/hops/xdoc were NOT grammar
failures alone: the uniform hash-rank slice (sub22000 of a 27:1 qa pool)
fed the model 19 xdoc rows — below any learnable dose. Slice membership
was laundering pool starvation into every generation. Two contracts
close it, both training b038d77:

- **Stamping**: `synth bundle` writes every row as
  `{id: "<template-id>#<seq>", bucket: "<family-tag>", messages: …}`.
  `prepare-domain` passes raw lines (verified on disk), so family +
  identity survive merge. Stems derive from the TEMPLATE, never output
  position — a resampled slice or re-cut yardstick keeps pairing.
  `cmd_bench` rides the stamped id as the question id (legacy positional
  ids only for unstamped corpora): McNemar now pairs the SAME underlying
  question across receipts, and a `--per/--seed` re-cut cannot silently
  compare different rows.
- **Floors**: `dispatch._stratified_subset` guarantees each bucket
  `min(12%, its whole pool)` of the slice (pool-capped: xdoc's 72 rows
  arrive ENTIRE), the remainder fills proportional-to-pool
  (largest-remainder, ties by name). Determinism law unchanged:
  membership is a function of row BYTES, never position. Untagged
  corpora (cognition era) take the legacy uniform branch BYTE-IDENTICAL
  — old dataset shas still reproduce.

Measured on v3's pool (78,408 train-split rows): qa 6,986 / cf 7,076 /
abstain 3,855 / each 2,826 / hops 1,020 / xdoc 69 / site-chat 168 at
sub22000 — v2 gave xdoc 19, hops ~275.

Ceiling-vs-cap audit (2026-12-03, same day as the first slice — the
"pool is the ceiling" claim needed bytes before it became a law): the
TRAIN pool joins on **118** clause codes present in >=2 graphs, but
`synth fuse` ran at the default `--clusters 24` — xdoc's 72 rows were
CAP-limited, not data-limited. Fixed same day: fuse-b at `--clusters
128` minted 118 clusters / 317 templates, bundle-b `construction@
cdd6f611eb152718` = 82,426 rows with graph-xdoc 354 (x4.9), hops 1,172,
abstain 10,998 — qa/cf/each byte-identical (receipts build-v3b-*).
The EVAL side is genuinely at its ceiling: 9 joinable codes across the
4 eval graphs, ALL fused — the bench's xdoc bucket caps at 27 questions
no matter how train-side breadth grows. More xdoc MEASUREMENT needs
more cross-referenced docs REGISTERED in eval, not re-fusing. Lesson
kept: "starvation is a ceiling" is a data claim — prove it against the
joinable-code census before shipping it to the docs.

Bench gate note (same law as §10's display caution, one instance
earlier): the yardstick's exec questions carry `check:"exec"` + a
separate `gold` field — concatenating ctx+check produces pure garbage
and looks exactly like a corpus failure. Read the schema before
gate-probing anyone's bytes. Verified clean: all 187 exec ctx+gold pairs
pass `iq inspect` rc=0 (receipt
`corpora/provenance/construction/2026-12-03/bench-v3-reader-gate.json`,
iq `22d51658…`); 40 abstain checks are prose text-contracts by design —
their gold is a refusal, not a program, nothing for the reader to gate.

## 12. Lane capacity governance (2026-12-04)

The volume lane ran the 20 GB era blind: nothing on the controller knew
the cap, the write probe caught FULL but not ALMOST-FULL, and `datasets/`
had 692 MB of superseded slices under zero policy (`classify` is scoped
to `runs/` by design). e0ecdf is the signature failure: the merge agent's
604 MB finalize PUT died 403 on a 96%-full lane — every pod-second
billed, artifacts stranded, watcher waiting on a corpse. The volume is
now 30 GB and the pressure is machinery, not dashboard-guessing:

- **Declared capacity is config, and it is primary.** `QTRAIN_VOLUME_GB`
  (in `.env`) is the fact the launch gate reads; RunPod's GraphQL volume
  face 401s for this account's key shape (PROBED 2026-12-04), so
  `volume_size()` is a best-effort report-side fallback that degrades to
  `{}` — never a dependency a submission can die on. A stale declaration
  errs SAFE: the refusal quotes the declared number, and the fix is one
  .env line.
- **Headroom gate, pre-pod.** `hygiene.pressure_check()` = probe (a byte
  fits NOW) plus `lane_refusal(used, cap, QTRAIN_LANE_HEADROOM_GB=2)`
  (a whole run's artifacts still fit at the END). Wired at both launch
  sites (submit + submit_stage) right after the quota probe, same
  refusal shape (`refused: "lane-pressure"`), row failed, zero provider
  calls. Unknown cap ⇒ the gate declines to refuse on arithmetic over
  nothing — and does not even LIST the lane (hermetic by construction:
  conftest delclares, tests arm the env explicitly).
- **datasets/ staleness joins the proof-before-delete law** as a fourth
  verdict family (`stale_datasets`): a generation is deletable only when
  NO ledger row names its sha16 (structured `spec_json` read — a
  `json.dumps`-of-the-row scan misses every inner-quoted field, the
  escaped-quote class that broke the first draft), the domain is KNOWN
  to this ledger (foreign domains = another lane's memory; absence here
  is not death there), and the newest object's clock is READABLE and
  older than `--max-age` (default 14 d — an in-flight chain may still
  claim a young slice; `m = 0` from an unreadable LastModified is
  age-UNKNOWN, never age-infinity). `qtrain space --apply` deletes only
  verdict=`stale` + classified `runs/` junk, key by key, under the
  existing `vol_head == 404` verify law, and writes its receipt to
  `state/space-*.json` because disk is the only ledger.
- **`vol_list_dated`** adds the clock column (`key, size,
  last-modified`) that staleness needs; `vol_list` is its ageless face,
  so every existing seam and test stays byte-identical.

Live first report (pre-apply): 1.62 GB / 30 GB, 5.4%, 217 objects;
construction slices stay (ledger-referenced), queer-era slices are
`young` (4–10.5 d) and will expire into `stale` by policy, not by hand.
Bench b0d5aa unaffected — it staged, booted and progressed on the room
the old lane never had.

## 13. v3 measured (b0d5aa, 2026-12-04)

The comparison the whole v3 cycle was for, on the frozen yardstick
(`corpora/bench/construction.json`, sha `24ec919e…`, 227 exec questions,
closed-world fixture golds) and a card-clean pair — both adapters on
RTX PRO 4000 Blackwell, same bytes, pairs by stamped question id:

| family         | v2 (d8911f) | v3 (b0d5aa) | base |
|----------------|-------------|-------------|------|
| abstain        | 0/40        | **15/40**   | 0/40 |
| counterfactual | 1/40        | **14/40**   | 0/40 |
| graph-qa       | 0/40        | **14/40**   | 0/40 |
| graph-each     | 0/40        | 1/40        | 0/40 |
| graph-hops     | 0/40        | 1/40        | 0/40 |
| graph-xdoc     | 0/27        | 0/27        | 0/27 |
| **TOTAL**      | **1/227**   | **45/227**  | 0/227 |

McNemar: v3 vs v2 **44:0, p≈1.1e-13**; v3 vs base 45:0. The F2 bet is
paid: stamps+floors turned a grammar-mismatch collapse into recoverable
signal, and abstain (38/40 in-vocab-era display → 0/40 v2-shape → 15/40
v3) is the grammar-shape signature measured three ways. v2's lone pass
was counterfactual. Graph multi-hop families stay near floor
(each/hops 1/40, xdoc 0/27): dose-vs-capability question for 360M, and
xdoc MEASUREMENT caps at 27 regardless (eval-fuse ceiling, §11) — next
breadth move is REGISTERING cross-referenced docs in eval, not re-fusing.

Receipts: `corpora/provenance/construction/2026-12-04/
serve-20261204-b0d5aa.json` (raw pod output, artifact sha `a09b296e…`) +
`compare-v2-v3-2026-12-04.json` (tables, McNemar math, lineage). Cost
$0.69 / 72.4 min wall (boot 275 s included). Ship target: merged model
`nano0:/home/me/models/construction-360m-v3` — QA desk consumes via
rmcp-models catalog; egress fleet-only (licensed-standards weights).

## 14. Phase 0 — the phrasing transfer twin (198894, 2026-12-04)

§13's 45/227 measured the model in the dialect WE mint. The honest
question was transfer, so `training/tools/reword_bench.py` built a
twin yardstick — same 227 ids/ctx/golds, prompts rewritten to natural
English by deterministic tables (sha256(id) rotation; no LLM touched
a question, so no reword can leak an answer; coverage-or-death: all
227 matched or the tool exits 1). The stage seam `QTRAIN_BENCH_PATH`
ships the twin (typo = loud refusal pre-row; staged sha `3cde6a69…`
verified in the inputs ledger — the override is receipt-visible).

Result (same adapter 9133d2, same card class, 69.9 min, $0.71):

| family         | original | reworded | transfer |
|----------------|----------|----------|----------|
| abstain        | 15/40    | **18/40**| 120%     |
| counterfactual | 14/40    | 4/40     | 29%      |
| graph-qa       | 14/40    | 5/40     | 36%      |
| graph-each     | 1/40     | 0/40     | —        |
| graph-hops     | 1/40     | 0/40     | —        |
| graph-xdoc     | 0/27     | 0/27     | —        |
| **TOTAL**      | **45**   | **27**   | **60%**  |

McNemar reword-vs-original: **15 gains : 33 losses, p=0.013**. The
shape of that split is the finding: (a) 15 questions pass ONLY in
natural English — the knowledge is not purely template-locked;
(b) factual families (qa/cf) are the brittle ones — the model learned
question-SHAPE→answer-IR associations next to the facts; (c) abstain
IMPROVES reworded (15→18) — refusal keys on "not derivable", not on
phrasing, so honesty is the robust skill; (d) each/hops/xdoc are at
floor both ways — not phrasing problems, dose/capability problems.

60% sits between §13's cliff and robustness. Consequences: phase 1
(field questions) proceeds — 27/227 cold in non-template English is
already above the floor that made v2 meaningless, and each field
question is another phrasing family to sample; the next bundle should
carry 2-3 SURFACE FORMS per fact (the reword tables are a free
augmenter). Receipts: `corpora/provenance/construction/2026-12-04/
reword-20261204-198894.json` (raw) + `transfer-reword-20261204.json`.

## 15. The surface augmenter — bundle v4 (2026-12-04)

§14's diagnosis (qa/cf shape-locked, 60% transfer) became machinery: every
fact ships in 2–3 natural-English SURFACE FORMS beside its template form,
generated from deterministic tables — no LLM rewording (a table cannot leak
the answer into the question).

**One table set, two consumers.** `src/surfaces.py` holds the frames that
built the phase-0 twin; `tools/reword_bench.py` is now a thin shell over it
and `test_surfaces.py::test_twin_rebuild_byte_identical` pins the twin's
regeneration (yardstick `3cde6a69…` must reproduce byte-for-byte). The law
that measures the disease and the law that cures it cannot drift — hand-
copied tables drifted 14/227 prompts before the mechanical splice from the
shipped tool (117b013) made transcription error structurally impossible.

**Bundle law: `synth bundle --forms N`** mints variants at every stamped
site; **`synth augment --domain D`** retrofits existing datasets. Variant
ids ride the `#seq` slot (`x--qa#497s1` — `split("#")`, `rsplit("--")` and
tag logic parse it exactly like the base; the twin-era `.s<k>` form still
folds in `_surface_key`). Invariants, all tested: ctx/gold bytes untouched
(both split laws keep every form of a fact on the same side; degenerate
whole-line keys REFUSE augmentation), only frame-covered requests move,
coverage reported per file — never silent.

**The oracle lesson (live cost, one dead run):** variants were first gated
on `check.check_record` — which compares the request to the TEMPLATE
RENDER. A reword fails that equality by construction: 0 of 160,266
variants shipped. The render oracle is the right gate for repackaging
(ship), the wrong one for phrasing. The variant contract instead:
bytes-stable ctx/gold (the gold oracle is a function of those) plus the
twin-pinned tables — whose field effect §14 MEASURED, same frames, unseen
facts. `recheck=None` at surface sites, proven in code by
`test_bundle_variant_recheck_honored`.

**Root provenance law:** `bundle` silently skips absent roots —
`generate/derived/` is gone; the rebuild authority is
`corpora/tmp/v3/derived-train/`. Before ANY v4 byte was trusted,
`bundle --forms 1` against that root reproduced all SEVEN v3b receipt
shas (2c7af7b6…2933c5ad) — determinism proven against the real lineage,
not against disk staleness.

**Surface-affinity slice law (`dispatch._stratified_subset`):** rows
sharing a stem travel as ONE group — independent row ranking diluted the
cure (at a 9% slice ~77% of touched facts arrive single-form, the exact
failure v4 exists to kill). Group rank = min member rank (still
function-of-bytes); pools without variant stamps reduce to the old law
EXACTLY — v3's own floor tests re-pinned the legacy slices byte-identical.

**Efficient generation (`synth sample`):** the k completions ride ONE
call (`n=k`, shared prefill — k rows per round trip, not k round trips per
row), every choice graded independently by the student-side oracle.
Guided stays serial: AS-BUILT §7's orphan hazard must not multiply.

**v4 bundle** (receipt `corpora/provenance/construction/2026-12-04/
build-v4-bundle-train.json`): `construction@32dd75a4b9c6767e` — 242,692
rows = 81,104 bases + **160,266 variants + 1,322 dpo**, zero rejects.
Coverage per family: xdoc 100% (354/354), qa/cf 99.3%, abstain 97.2%,
each 97.0%, hops 91.7%. Laws checked against the written files (400-group
samples): ctx/gold/seam bytes stable, holdout same-side under BOTH laws.
Slice preview (train pool 248,825 → 22,007, deterministic) and the LIVE
lane slice (dataset `f24ab879…`, 22,005 rows) agree: **3,644 facts × 3
forms** travel together, zero partial groups, zero stem collisions.

**v4 run:** `20261204-213806-fb0337`, recipe unchanged (98e1aa7b),
$0.25/hr — an offer inside the --wait window after preflight refused
$0.24: the market moved overnight (b0d5aa and 198894 both paid $0.57/hr).
Operator disclosure: `QTRAIN_RESERVE` lowered 2.00→0.30 in `.env`
(gitignored) for this cycle — train ~$1.2 + bench + re-twin must fit the
$2.64 balance; the remote knob stays down-only by law.

**Scaling doctrine (360M → 0.8B → 4B; "data-poor for bigger models?"):**
the augmenter IS the data answer — 3× effective rows per fact,
deterministic, free, and base-size agnostic: the SAME bundle drives any
recipe. Gate for leaving 360M: v4 must hold raw ≥ §13's 45/227 on the
frozen yardstick AND twin transfer ≥75% (§14 measured 60% at one surface
per fact — the surfaces are the intervention being tested). Past that,
0.8B QLoRA (pair-mode fits 48 GB) reuses everything; 4B is qlora recipe
territory. If transfer stays capped at 3 surfaces, the limit is knowledge
breadth, not parameters — add PDFs (G7 eval-registration keeps every new
document honest: train-side facts only, xdoc ceiling rises with the eval
graph it is graded against), not weights.

Suite: 426 passed, 2 skipped.

## 16. Bench batching + widened yardsticks (2026-12-04/05)

**serve_bench batching** (`--bench-parallel`, default 32): the 227×2
exec-tier loop was sequential — ~8s/question, 67 wall-minutes on a
Blackwell, because a small model's decode is latency-bound ONE
REQUEST AT A TIME. vLLM's continuous batching turns per-STEP into
per-BATCH weight reads, so questions now ride concurrent waves:
aggregate decode scales ~linearly in-flight until KV saturates, hours
collapse toward minutes, and the $0.24 slow cards stop costing wall-
time leverage. Preserved laws: request bytes identical (temp 0,
seed 7, per-row max_tokens), rows in CONFIG order regardless of
completion order (ex.map), one bad request = a measured error row,
flood-gate unchanged, `--bench-parallel 1` = byte-identical serial
escape. Honest caveat: wave shape perturbs bf16 reduction order, so a
borderline answer may flip between parallel levels — INSIDE the
documented ~±10% card-family drift envelope (996ed2/97ce14); pairing
was always card-family-scoped, never bit-scoped.

**286e9d post-mortem — boot is a network race:** the raw bench died at
`ready-timeout 1200` on an RTX 2000 Ada ($0.24 — market discipline at
work): the pod's cold HF route took **1127s to pull a 0.67GB model**,
and the watchdog SIGTERM'd a server one flashinfer-JIT away from
serving. Fix in the script (ready-timeout 1200→2700): cheap cards are
cheap partly BECAUSE their network is cold; outwait it, don't
out-think it. $0.10 burned, lesson harvested.

**Widened yardsticks (bench v2):** `synth bench --per 120` against the
eval split gives **627 questions** (120×5 families + ALL 27 xdocs —
the cross-doc ceiling is supply, not a flag, and lifts only when new
PDFs cross-reference INSIDE the eval graph, G7). The frozen 227 are a
VERIFIED exact-id subset (same seeded prefix of the same stamped
files; rows byte-identical except the added `bucket` field), and the
twin rewords shared ids identically (227/227) — v2-vs-b0d5aa/198894
pair directly on the old ids while 400 fresh questions per side add
resolution exactly where v4 will climb past a 227-question floor.
Receipts: `corpora/provenance/construction/2026-12-04/bench-v2-widen.
json` (shas b2945110 / bf2a978b).

**Tables widened with them:** the v2 draw exposed 13 prompts outside
the phase-0 frames (`hasequipment` renderings, `xabst` bracketed
source-document shape, `xhop` two-hop cross-doc). Additions are
APPEND-ONLY (new predicate keys, frames added at the tail where the
first-match order makes stealing impossible) and the shipped 227-twin
rebuilds BYTE-IDENTICAL after the widen — the test that makes "the
diagnostic and the cure cannot drift" survive its own extension.
Side effect: a future `bundle --forms 3` regen now covers those
train-side shapes too (the 2,293 v4-uncovered bases shrink).

**First pod run of the waves:** 789c65 (v2-era twin bench... note: it
carries the phase-0 227 twin file — staged before v2 existed; v2
re-runs queue behind it as chain B).
