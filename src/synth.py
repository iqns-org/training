#!/usr/bin/env python3
"""synth — deterministic synthesis engine over Graph IR scenario templates.

FRAMEWORK.md §4b wave 1 (patterns P2, P3-verify, P12, P23, P28, P29, P31).
Zero LLM, zero new dependencies, stdlib only — the engine is a *proposal
machine whose every proposal passes the oracle*:

    select source    templates whose final IR validates under its context
    mutate  (P2)     rulebook of text-level single-violation mutations
    verify           Pass-1 checker: EXACTLY one error, the intended code,
                     zero warnings — SAFEGUARDS law by construction
    emit  (P12/P23)  derived invalid-program / repair / abstain templates
                     + DPO preference pairs; NOTHING lands unverified
    audit (P28/P29)  near-duplicate scan, phrasing entropy, coverage matrix

Oracles are REUSED, never reimplemented: ir-compile.py (parser),
ir-ast-sanity.py (Pass-1 validator), ir-check-scenarios.py (variant
expansion + closed-world Fixture executor for mechanical asserts — P3).

Derived output is regenerable, not curated (FRAMEWORK §10): templates land
under $CORPORA_DIR/generate/derived/. Authority by location (restructure
2026-12-03): canonical graphs + SPLITS read from $CORPORA_DIR/ledger/,
authored bench configs from $CORPORA_DIR/bench/, verify receipts to
$CORPORA_DIR/provenance/ — training tmp is session scratch, never cited
as an input.

Usage:
  bin/synth derive [--systems a,b] [--per-code N] [--limit N] [--no-dpo]
  bin/synth abstain [--per-code N]
  bin/synth rows [--task NAME]
  bin/synth audit
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ir = _load("synth_ir", "ir-compile.py")
sanity = _load("synth_sanity", "ir-ast-sanity.py")
check = _load("synth_check", "ir-check-scenarios.py")
surfaces = _load("synth_surfaces", "surfaces.py")

# CORPORA_DIR law (expand.py / SPEC §4b): env wins, relative resolves against
# ROOT; else the sibling checkout; else legacy in-repo layout.
_d = os.environ.get("CORPORA_DIR", "").strip()
if _d:
    _p = Path(_d)
    DATA_ROOT = _p if _p.is_absolute() else (ROOT / _p).resolve()
else:
    DATA_ROOT = ROOT.parent / "corpora" if (
        ROOT.parent / "corpora").is_dir() else ROOT
SCEN_ROOT = DATA_ROOT / "generate" / "scenarios"
DERIVED_ROOT = DATA_ROOT / "generate" / "derived"
# 2026-12-03 restructure: authority lives BY LOCATION in corpora. The
# ledger is the rebuild authority (canonical graphs + SPLITS + SOURCES),
# provenance the evidence record, bench/ the authored eval configs.
# training/tmp copies are session scratch — never cite them as inputs.
BENCH_ROOT = DATA_ROOT / "bench"
LEDGER_ROOT = DATA_ROOT / "ledger"
PROVENANCE_ROOT = DATA_ROOT / "provenance"
TMP = ROOT / "tmp" / "synth"


def ledger_graphs(domain: str) -> Path:
    """Newest date-stamped canonical ttl@h snapshot for a domain:
    ledger/<domain>/graphs/<date>/. Sorting is the point of the dated
    layout — a lane rebuild must be reproducible from the ledger alone."""
    root = LEDGER_ROOT / domain / "graphs"
    if not root.is_dir():
        raise SystemExit(f"no ledger graphs for {domain!r}: {root} — "
                         "the rebuild authority lives in corpora/ledger/")
    dates = sorted(d for d in root.iterdir() if d.is_dir())
    if not dates:
        raise SystemExit(f"ledger graphs dir has no snapshots: {root}")
    return dates[-1]


def resolve_graphs(arg: str) -> Path:
    """Positional graph source: a real path (file or dir) wins verbatim;
    a bare domain name maps to the ledger's newest snapshot. Missing
    paths raise HERE, at resolution — not later as a silent 0-template
    run (the original '0 templates' mystery was a wrong path that nobody
    asserted on)."""
    p = Path(arg)
    if p.exists():
        return p
    if (LEDGER_ROOT / arg).is_dir():
        return ledger_graphs(arg)
    raise SystemExit(f"graph source {arg!r} is neither a path that exists "
                     f"nor a ledger domain ({LEDGER_ROOT / arg})")


def bench_cfg_path(domain: str) -> Path:
    """Bench config home: corpora/bench/<domain>.json (authored eval =
    authority). Legacy tmp/kb-bench paths are read only as migration
    fallbacks by callers that ask for them."""
    return BENCH_ROOT / f"{domain}.json"

# Source tasks whose learned target is an IR program under its own context.
SOURCE_SYSTEMS = ("nl-to-ir", "valid-program", "program-transform", "semantic-edit")

VARIANT = "qzx"  # renaming pool, never collides with template vars by audit
DIAG_PHRASINGS = [
    "Identify the single Pass-1 error in this program.",
    "What is wrong with this program? Name the error.",
    "Diagnose exactly one structural violation in the program above.",
]
REPAIR_PHRASINGS = [
    "Repair this program with the smallest change that restores validity.",
    "Fix the error in this program. Change as little as possible.",
    "This program is invalid. Return the minimal corrected version.",
    "Correct this program while preserving its original intent.",
]
ABSTAIN_PHRASINGS = [
    "{request}",
    "Answer from the supplied graph only — if the facts are absent, say so.",
    "Resolve the request against the current state; refuse to invent.",
]

FIX_CLAUSES = {   # r4 gold-diversity: the advice sentence ROTATES per
    "default": [    # pool entry, so the repair/diagnosis families stop
        "Fix it before running.", "The program must not run until this "
        "is resolved.", "Repair the declaration above before executing.",
        "Correct this first; nothing downstream is trustworthy.",
    ],
}


def _why_clauses(msg):
    """Per-error WHY sentences for repair golds: the message is already
    unique to the mutant, the phrasing rotates over four openings so
    the gold is not one template wearing the same jacket 5,950 times.
    Message-derived (no {…} braces; they would parse as placeholders).
    The msg tail is lowercased ONLY after any leading word: sentence-
    mid lowercase of acronyms is fine, no meaning rides on case."""
    tail = msg[0].lower() + msg[1:] if msg and msg[0].isupper() else msg
    return [
        f"this exact program fails: {tail}",
        f"the failing rule is right there: {tail}",
        f"as written the checker stops here: {tail}",
        f"the error is not theoretical: {tail}",
    ]


ERROR_HINTS = {
    "E1_DUP_PREFIX": "the prefix is declared twice — keep exactly one PREFIX per prefix.",
    "E1_DUP_TYPE": "the type is declared twice — keep a single TYPE declaration per name.",
    "E1_DUP_CAPABILITY": "the capability is declared twice — merge into a single declaration.",
    "E1_DUP_EVENT": "the event is declared twice — keep a single EVENT declaration per IRI.",
    "E1_DUP_PLAN": "the plan is declared twice — keep a single PLAN declaration per name.",
    "E1_DUP_PROJECTION": "the projection is declared twice — keep a single declaration.",
    "E2_UNBOUND": "the variable has no visible binding at its use site.",
    "E3_REDEFINE": "the variable is assigned twice in the same scope.",
    "E3_USE_BEFORE_DEF": "the variable is used before its first binding.",
    "E4_TYPE_CYCLE": "the TYPE EXTENDS chain is cyclic — break the inheritance cycle.",
    "E4_TYPE_MISMATCH": "the comparison mixes incompatible literal datatypes — make both sides the same datatype.",
    "E5_CARD_MISMATCH": "a MANY value is passed where ONE is required — iterate with EACH or select one element first.",
    "E6_UNREACHABLE": "statements follow a RETURN in the same block — move RETURN to the end of the block.",
    "E6_PARALLEL_ARITY": "PARALLEL has fewer than two arms — add another block or drop PARALLEL.",
    "E6_BAD_TIMEOUT": "WAIT TIMEOUT must be positive — use e.g. TIMEOUT 30s.",
    "E7_EFFECT_IN_PROJECTION": "a PROJECTION body performs an effect — projections must be pure queries.",
    "E7_IMMUTABLE_SCOPE": "a WRITE/DELETE targets the immutable HISTORY scope — record history with EMIT instead.",
}


# ── oracle helpers ──────────────────────────────────────────────────────

def validate(text):
    """(ast, report), or (None, None) when the source does not parse."""
    try:
        doc = ir.parse(text)
    except Exception:
        return None, None
    return doc, sanity.validate_ast(doc, strict=True)


def is_valid_program(text):
    doc, rep = validate(text)
    return rep is not None and rep["valid"] and not rep["warnings"]


def single_error(text, code):
    """The error dict iff text fails with EXACTLY one error of `code`,
    zero warnings — else None (the mutation is discarded, never patched)."""
    doc, rep = validate(text)
    if rep is None or rep["valid"] or rep["warnings"]:
        return None
    errs = rep["errors"]
    if len(errs) == 1 and errs[0]["code"] == code:
        return errs[0]
    return None


# ── mutation rulebook (P2) ──────────────────────────────────────────────
#
# Uniform rule contract. Each candidate:
#   (code, mutant_full, mutated_stmts_or_None, var_or_None)
# mutated_stmts is None when the violation lives in the DECL/context tier
# (repair not expressible under the statements-only repair contract →
# diagnosis rows only; never a broken repair template).

def _full(ctx, stmts):
    return ctx.rstrip() + "\n\n" + stmts.strip() + "\n"


def mut_dup_prefix(ctx, stmts):
    """E1_DUP_PREFIX: re-declare the first PREFIX with a different IRI."""
    m = re.search(r"^PREFIX\s+([A-Za-z0-9_\-]+):\s*<([^<>]+)>\s*\.", ctx, re.M)
    if not m:
        return []
    dup = f"PREFIX {m.group(1)}: <{m.group(2)}-dup>."
    mutated = ctx[:m.end()] + "\n" + dup + ctx[m.end():]
    return [("E1_DUP_PREFIX", _full(mutated, stmts), None, None)]


def mut_redefine(ctx, stmts):
    """E3_REDEFINE: duplicate a BIND of the same variable right after itself."""
    out = []
    lines = stmts.split("\n")
    for i, line in enumerate(lines):
        m = re.match(r"^\s*BIND\s+my:\?([A-Za-z0-9_\-]+)\s*=", line)
        if not m:
            continue
        mutated = "\n".join(lines[:i + 1] + [line] + lines[i + 1:])
        out.append(("E3_REDEFINE", _full(ctx, mutated), mutated, m.group(1)))
    return out


def mut_unbound(ctx, stmts):
    """E2_UNBOUND: rename ONE true use-site occurrence of a bound variable."""
    out = []
    if f"my:?{VARIANT}" in stmts:
        return out
    for m in re.finditer(r"my:\?([A-Za-z0-9_\-]+)", stmts):
        var = m.group(1)
        line_start = stmts.rfind("\n", 0, m.start()) + 1
        prefix_on_line = stmts[line_start:m.start()]
        # skip binding positions: BIND LHS, AS, EACH — renaming there creates
        # a fresh bind, not an unbound use
        if re.search(r"(BIND|AS|EACH)\s+(my:\?\w+\s*=\s*)?$", prefix_on_line) \
                or re.search(r"\bAS\s+$", prefix_on_line) \
                or re.search(r"BIND\s+$", prefix_on_line):
            continue
        mutated = stmts[:m.start()] + f"my:?{VARIANT}" + stmts[m.end():]
        out.append(("E2_UNBOUND", _full(ctx, mutated), mutated, var))
    return out


def mut_use_before_def(ctx, stmts):
    """E3_USE_BEFORE_DEF: move a BIND below a later SAME-BLOCK line that
    uses its var. Depth-aware (wave 3): the swap stays inside one block so
    it never crosses a closing brace and breaks the structure."""
    out = []
    lines = stmts.split("\n")
    depths = line_depths(lines)
    for i, line in enumerate(lines):
        m = re.match(r"^\s*BIND\s+my:\?([A-Za-z0-9_\-]+)\s*=", line)
        if not m:
            continue
        var = m.group(1)
        for j in range(i + 1, len(lines)):
            # same depth = same block; the closing `}` line has shallower
            # depth and the line that OPENED the block is shallower too
            if depths[j] == depths[i] and lines[j].strip() \
                    and re.search(rf"my:\?{re.escape(var)}\b", lines[j]):
                mutated = "\n".join(lines[:i] + lines[i + 1:j + 1]
                                    + [line] + lines[j + 1:])
                out.append(("E3_USE_BEFORE_DEF", _full(ctx, mutated),
                            mutated, var))
                break
    return out


def line_depths(lines):
    """Brace depth BEFORE each line (line i's own braces change the depth
    for line i+1). A line inside `BRANCH { ... }` has depth 1."""
    depths, d = [], 0
    for line in lines:
        depths.append(d)
        stripped = re.sub(r'"[^"]*"', "", line)        # braces in literals
        for ch in stripped:
            if ch == "{":
                d += 1
            elif ch == "}":
                d -= 1
        d = max(0, d)
    return depths


# ── wave 2 rules: the AST-dependent families ───────────────────────────
#
# Checker mechanics these exploit (ir-ast-sanity): MATCH `AS` binds MANY;
# IMMUTABLE_SCOPES = {HISTORY}; statements after a RETURN in the same block
# are unreachable; PROJECTION bodies must be pure (PURE_STMTS); TYPE EXTENDS
# edges are dfs-checked; duplicate declarations collide by name.

def _has_many_handle(stmts):
    """The `AS my:?x` many-cardinality handle, if the program has one."""
    m = re.search(r"\bAS\s+my:\?([A-Za-z0-9_\-]+)\b", stmts)
    return m.group(1) if m else None


def mut_many_call(ctx, stmts):
    """E5_CARD_MISMATCH: pass the MATCH-AS (MANY) handle to a CALL argument.
    (The comparison route double-fires — _check_term_use AND the comparison
    side check — so only arg/emit positions yield single-error mutants.)"""
    many = _has_many_handle(stmts)
    if not many:
        return []
    out = []
    for m in re.finditer(r"CALL\s+([A-Za-z0-9_\-:]+)\(([^()]*)\)\.", stmts):
        args = [a.strip() for a in m.group(2).split(",") if a.strip()]
        if not args or f"my:?{many}" in m.group(0):
            continue
        swapped = (f"CALL {m.group(1)}(my:?{many}"
                   + "".join(f", {a}" for a in args[1:]) + ").")
        mutated = stmts[:m.start()] + swapped + stmts[m.end():]
        out.append(("E5_CARD_MISMATCH", _full(ctx, mutated), mutated, many))
    return out


def mut_many_emit(ctx, stmts):
    """E5_CARD_MISMATCH: EMIT with the MANY handle (events carry singles)."""
    many = _has_many_handle(stmts)
    if not many:
        return []
    out = []
    for m in re.finditer(r"EMIT\s+([A-Za-z0-9_\-:]+)\(([^()]*)\)\.", stmts):
        if f"my:?{many}" == m.group(2).strip():
            continue
        mutated = stmts[:m.start()] + f"EMIT {m.group(1)}(my:?{many})." + stmts[m.end():]
        out.append(("E5_CARD_MISMATCH", _full(ctx, mutated), mutated, many))
    return out


LIT_NUM = re.compile(r"-?\d+(?:\.\d+)?")
LIT_STR = re.compile(r'"[^"]*"')


def mut_lit_flip(ctx, stmts):
    """E4_TYPE_MISMATCH: flip the datatype of a literal bound into exactly
    one comparison whose other operand is itself a literal."""
    out = []
    lines = stmts.split("\n")
    for i, line in enumerate(lines):
        m = re.match(r"^\s*BIND\s+my:\?([A-Za-z0-9_\-]+)\s*=\s*([^.;]+?)\s*\.\s*$",
                     line)
        if not m:
            continue
        var, expr = m.group(1), m.group(2)
        hits = []
        for j, other in enumerate(lines):
            if j == i or not re.search(rf"my:\?{re.escape(var)}\b", other):
                continue
            if not re.search(r"[=!<>]=?", other):
                continue
            op_side = re.search(rf"(?:[=!<>]=?)\s*([^\s,;()]+)", other)
            if not op_side:
                continue
            tok = op_side.group(1)
            if tok.startswith("my:?") and var in tok:
                continue
            hits.append((j, tok))
        if len(hits) != 1:
            continue
        other_tok = hits[0][1]
        if not (LIT_NUM.fullmatch(other_tok) or LIT_STR.fullmatch(other_tok)):
            continue
        if LIT_NUM.fullmatch(expr):
            flipped = f"    BIND my:?{var} = \"1\"."
        elif LIT_STR.fullmatch(expr):
            flipped = f"    BIND my:?{var} = 1."
        else:
            continue
        mutated = "\n".join(lines[:i] + [flipped] + lines[i + 1:])
        out.append(("E4_TYPE_MISMATCH", _full(ctx, mutated), mutated, var))
    return out


def mut_type_cycle(ctx, stmts):
    """E4_TYPE_CYCLE: make a plain TYPE self-extending."""
    out = []
    for m in re.finditer(r"^TYPE\s+(my:[A-Za-z0-9_\-]+)\s*\.\s*$", ctx, re.M):
        mutated = (ctx[:m.start()] + f"TYPE {m.group(1)} EXTENDS {m.group(1)}."
                   + ctx[m.end():])
        out.append(("E4_TYPE_CYCLE", _full(mutated, stmts), None, None))
    return out


def mut_immutable_write(ctx, stmts):
    """E7_IMMUTABLE_SCOPE: redirect a WRITE/DELETE block at HISTORY."""
    out = []
    for m in re.finditer(
            r"^(\s*)(WRITE|DELETE)\s+(WORLD|MEMORY|GOAL|WORKING)\s*\{", stmts, re.M):
        mutated = (stmts[:m.start()] + m.group(1) + m.group(2)
                   + " HISTORY {" + stmts[m.end():])
        out.append(("E7_IMMUTABLE_SCOPE", _full(ctx, mutated), mutated, None))
    return out


DEAD_PROJ = ("\nPROJECTION synthprobe {\n"
             "    WRITE WORLD {\n        my:sink ai:probe my:sunk .\n    }.\n}")


def mut_effect_in_projection(ctx, stmts):
    """E7_EFFECT_IN_PROJECTION: append a PROJECTION whose body is an effect.
    Universal — needs nothing from the source program. Declaration tier."""
    if "synthprobe" in ctx or "synthprobe" in stmts:
        return []
    return [("E7_EFFECT_IN_PROJECTION", _full(ctx + DEAD_PROJ, stmts), None, None)]


def mut_dead_after_return(ctx, stmts):
    """E6_UNREACHABLE: live statement after a RETURN in the same block."""
    if re.search(r"my:\?dead\b", stmts):
        return []
    out = []
    body = stmts.strip()
    if re.search(r"RETURN[^{}\n]*\.?\s*$", body):
        # ends with a RETURN (possibly after a closing brace line)
        mutated = body + "\nBIND my:?dead = 1."
        out.append(("E6_UNREACHABLE", _full(ctx, mutated), mutated, None))
    mutated = body + "\nRETURN 1.\nBIND my:?dead = 1."
    out.append(("E6_UNREACHABLE", _full(ctx, mutated), mutated, None))
    return out


DUP_CODES = {"TYPE": "E1_DUP_TYPE", "CAPABILITY": "E1_DUP_CAPABILITY",
             "EVENT": "E1_DUP_EVENT", "PLAN": "E1_DUP_PLAN",
             "PROJECTION": "E1_DUP_PROJECTION"}


def mut_dup_decl(ctx, stmts):
    """E1_DUP_*: restate a single-line declaration verbatim. PLAN/PROJECTION
    carry blocks and rarely match the one-liner shape; oracle filters."""
    out = []
    for kind, code in DUP_CODES.items():
        for m in re.finditer(rf"^{kind}\s+[^\n{{}}]*\.\s*$", ctx, re.M):
            line = m.group(0).rstrip()
            mutated = ctx[:m.end()] + "\n" + line + ctx[m.end():]
            out.append((code, _full(mutated, stmts), None, None))
    return out


# ── wave 4 rules: shape-free inject families ───────────────────────────
#
# E4/E5 and block-declaration dups depend on fixture shapes (BIND-literal
# comparisons, MATCH-AS handles, PLAN/PROJECTION declarations) the curated
# tree lacks. These rules INJECT the shape as part of the proposal — the
# oracle still disposes every row. Grammar facts (verified against
# ir-compile): PROJECTION/PLAN are `NAME(params) { body }` with NO trailing
# dot; MATCH ... AS binds MANY; comparisons reject mixed literal dtypes.

CARD_CTX = "\nCAPABILITY ai:synkcap(my:?a : my:synkt ONE)."
CARD_STMTS = ("MATCH WORLD {\n    my:synke9 ai:p9 my:?x9 .\n} AS my:?m9.\n"
              "CALL ai:synkcap(my:?m9).")
TYPE_STMTS = ('BIND my:?e4 = 1.\nBRANCH {\n    WHEN my:?e4 < "synth" THEN {\n'
              '        RETURN my:synke4.\n    }\n}')
# TYPE is injected ONCE; only the block declaration is restated, else the
# mutant carries E1_DUP_TYPE alongside the intended error.
DUP_TYPE = "TYPE synkt9."
DUP_PROJ = "PROJECTION synq(my:?a : synkt9) {\n    RETURN my:?a.\n}"
DUP_PLAN = "PLAN synp(my:?a : synkt9) {\n    RETURN my:?a.\n}"


def mut_inject_card(ctx, stmts):
    """E5_CARD_MISMATCH: injected CAPABILITY (ONE param) called with the
    injected MATCH-AS handle (MANY)."""
    if "synkcap" in ctx or "my:?m9" in stmts:
        return []
    mutated = CARD_STMTS + "\n" + stmts.strip()
    return [("E5_CARD_MISMATCH", _full(ctx + CARD_CTX, mutated), mutated, "m9")]


def mut_inject_type(ctx, stmts):
    """E4_TYPE_MISMATCH: injected integer BIND compared against a string
    literal inside an injected guard."""
    if "my:?e4" in stmts:
        return []
    mutated = TYPE_STMTS + "\n" + stmts.strip()
    return [("E4_TYPE_MISMATCH", _full(ctx, mutated), mutated, "e4")]


def mut_dup_blockdecl(ctx, stmts):
    """E1_DUP_{PROJECTION,PLAN}: inject a block-carrying declaration and
    restate it verbatim — the dup family line-oriented rules cannot see."""
    out = []
    if "synq" not in ctx:
        double = (ctx + "\n" + DUP_TYPE + "\n" + DUP_PROJ + "\n" + DUP_PROJ)
        out.append(("E1_DUP_PROJECTION", _full(double, stmts), None, None))
    if "synp" not in ctx:
        double = (ctx + "\n" + DUP_TYPE + "\n" + DUP_PLAN + "\n" + DUP_PLAN)
        out.append(("E1_DUP_PLAN", _full(double, stmts), None, None))
    return out


def mut_dead_in_block(ctx, stmts):
    """E6_UNREACHABLE inside a nested block: a live statement inserted
    right after a RETURN that ends a WHEN/ELSE arm (depth >= 1)."""
    if re.search(r"my:\?dead\b", stmts):
        return []
    out = []
    lines = stmts.split("\n")
    depths = line_depths(lines)
    for i, line in enumerate(lines):
        if depths[i] >= 1 and re.match(r"^\s*RETURN\s", line):
            ind = re.match(r"^\s*", line).group(0)
            mutated = "\n".join(lines[:i + 1] + [f"{ind}BIND my:?dead = 1."]
                                + lines[i + 1:])
            out.append(("E6_UNREACHABLE", _full(ctx, mutated), mutated, None))
    return out


PARALLEL_INJECT = ("PARALLEL {\n"
                   "    { READ WORLD my:sink ai:probeA my:?pp . ONE. }\n"
                   "    { READ WORLD my:sink ai:probeB my:?qq . ONE. }\n}")
PARALLEL_BROKEN = ("PARALLEL {\n"
                   "    { READ WORLD my:sink ai:probeA my:?pp . ONE. }\n}")
WAIT_INJECT = "WAIT EVENT ai:syntheticAlarm TIMEOUT 30s."
WAIT_BROKEN = "WAIT EVENT ai:syntheticAlarm TIMEOUT 0s."


def mut_parallel_arity(ctx, stmts):
    """E6_PARALLEL_ARITY: prepend a VALID two-arm PARALLEL, then remove an
    arm — inject-then-break, so the base shape never has to exist in the
    corpus. Prepend (not append): after a top-level RETURN anything is
    unreachable and would double-fire."""
    if "my:?pp" in stmts or "my:?qq" in stmts:
        return []
    return [("E6_PARALLEL_ARITY",
             _full(ctx, PARALLEL_BROKEN + "\n" + stmts.strip()),
             PARALLEL_BROKEN + "\n" + stmts.strip(), None)]


def mut_bad_timeout(ctx, stmts):
    """E6_BAD_TIMEOUT: WAIT ... TIMEOUT must be positive; inject a valid
    WAIT, then zero the timeout."""
    if "syntheticAlarm" in stmts or "syntheticAlarm" in ctx:
        return []
    return [("E6_BAD_TIMEOUT",
             _full(ctx, WAIT_BROKEN + "\n" + stmts.strip()),
             WAIT_BROKEN + "\n" + stmts.strip(), None)]


RULEBOOK = (mut_dup_prefix, mut_redefine, mut_unbound, mut_use_before_def,
            # wave 2
            mut_many_call, mut_many_emit, mut_lit_flip, mut_type_cycle,
            mut_immutable_write, mut_effect_in_projection,
            mut_dead_after_return, mut_dup_decl,
            # wave 3
            mut_dead_in_block, mut_parallel_arity, mut_bad_timeout,
            # wave 4
            mut_inject_card, mut_inject_type, mut_dup_blockdecl)


# ── template construction ───────────────────────────────────────────────

def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48]


def make_template(task, sid, code, messages, assertion, extra=None):
    name = f"{slug(sid)}--{code.lower()}"
    rec = {
        "comment": f"derived by synth from {sid} (FRAMEWORK P2/P12)",
        "label": f"{task} derived {code} from {sid}",
        "id": f"derived/{task}/{name}",
        "system": task,
        "variants": {"phrasing": (DIAG_PHRASINGS if task == "invalid-program"
                                  else REPAIR_PHRASINGS if task == "repair"
                                  else ABSTAIN_PHRASINGS)},
        "messages": messages,
        "assert": assertion,
    }
    if extra:
        rec.update(extra)
    return rec


def execution_assert(doc):
    """P3 law: computes the semantic assert from the program — never types it."""
    fixture = check.Fixture()
    try:
        delta = fixture.run(doc)
    except Exception:
        return None
    assertion = {"valid": True}
    for key, value in delta.items():
        if key == "returned" and value is None:
            continue
        if key.endswith(("_add", "_delete")) and not value:
            continue
        if key == "emitted":
            assertion[key] = value
            continue
        assertion[key] = value
    return assertion


# ── derived preflight (same laws as ir-check-scenarios, derived-aware) ──

def preflight(rec):
    """Every expansion must satisfy its task contract. Returns error list."""
    failures = []
    for idx, (messages, expected) in enumerate(check.expansions(rec)):
        try:
            roles = [m["role"] for m in messages]
            assert roles == ["assistant", "user", "assistant"], roles
            assert all(m["content"].strip() for m in messages)
            first, user, last = [m["content"] for m in messages]
            task = rec["system"]
            if task == "invalid-program":
                doc, rep = validate(first)
                assert rep is not None, "mutant must parse"
                assert rep["valid"] is False and len(rep["errors"]) == 1, rep["errors"]
                assert rep["errors"][0]["code"] == expected["errors"][0]["code"]
                assert not rep["warnings"], rep["warnings"]
                assert expected["errors"][0]["code"] in last, "diagnosis/assert disagree"
                assert not re.search(r"# (?:ERROR|BREAKS)", first), "diagnosis leaked"
            elif task == "repair":
                doc, rep = validate(first)
                assert rep is not None
                errs = rep["errors"]
                assert len(errs) == 1 and errs[0]["code"] != "E0_PARSE_ERROR", errs
                assert errs[0]["code"] == rec["input_error"]
                assert "ERROR " + errs[0]["code"] in first, "error label missing"
                fixed = check.document(check.context_nodes(doc)
                                       + ir.parse(last)["body"])
                rep2 = sanity.validate_ast(fixed, strict=True)
                assert rep2["valid"] and not rep2["warnings"], rep2["errors"]
            elif task == "abstain":
                doc, rep = validate(first)
                assert rep is not None and rep["valid"] and not rep["warnings"], rep
                assert last.strip().startswith("NOT DERIVABLE")
                # determinism: the recorded program must fail on the reduced
                # context via the fixture (exactly one MATCH/READ with 0 rows)
                stmts = expected["program"]
                combined = check.document(check.context_nodes(doc)
                                          + ir.parse(stmts)["body"])
                try:
                    check.Fixture().run(combined)
                    raise AssertionError("expected non-derivability, ran fine")
                except AssertionError as exc:
                    # zero-row signals differ by face: v1 READ says
                    # "N rows" (explicit-cardinality law), v2 MATCH AS
                    # says "MATCH bound nothing" (result-set contract) —
                    # accept BOTH, reject silence
                    assert ("0 rows" in str(exc)
                            or "MATCH bound nothing" in str(exc)
                            or "expected non-derivability" in str(exc)), exc
                    if "expected non-derivability" in str(exc):
                        raise
            else:
                raise AssertionError(f"unknown derived task {task}")
        except Exception as exc:
            failures.append({"variant": idx, "error": str(exc)})
    return failures


def write_template(rec, out_root):
    path = out_root / rec["system"] / (Path(rec["id"]).name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    return path


# ── sources ─────────────────────────────────────────────────────────────

def iter_sources(scen_root, systems, limit):
    """Yield (record, messages, stmts, full_text) per template-expansion
    whose final IR validates under its own context."""
    count = 0
    for path in sorted(scen_root.rglob("*.json")):
        if "derived" in path.parts:
            continue
        try:
            rec = json.loads(path.read_text())
        except Exception:
            continue
        if rec.get("system") not in systems:
            continue
        for messages, _expected in check.expansions(rec):
            first, stmts = messages[0]["content"], messages[2]["content"]
            full = _full(first, stmts)
            if not is_valid_program(full):
                continue
            count += 1
            if limit and count > limit:
                return
            yield rec, messages, first, stmts, full


# ── derive (P2 + P23) ───────────────────────────────────────────────────

def cmd_derive(args):
    systems = tuple(args.systems.split(",")) if args.systems else SOURCE_SYSTEMS
    scen_root = Path(args.scenarios) if args.scenarios else SCEN_ROOT
    out_root = Path(args.out) if args.out else DERIVED_ROOT
    tmp = Path(args.tmp) if args.tmp else TMP
    tmp.mkdir(parents=True, exist_ok=True)
    stats = {"sources": 0, "candidates": 0, "accepted": {},
             "no_repair": {}, "preflight_fail": [], "by_template": {}}
    codes = set(args.codes.split(",")) if args.codes else None
    # accumulate accepted mutants per (template, code): ONE file per cell,
    # variants as correlated fixture pools (VARIANTS.md law — mutant, var
    # and diagnosis travel together; the phrasing pool multiplies on top)
    accepted_ip = {}   # (sid, code) -> [ {"mutant":..., "var":...} ]
    accepted_rp = {}   # (sid, code) -> [ {"mutant":..., "stmts":...} ]
    dpo_path = tmp / "dpo.jsonl"
    dpo = dpo_path.open("w") if not args.no_dpo else None
    try:
        for rec, messages, first, stmts, full in iter_sources(
                scen_root, systems, args.limit):
            stats["sources"] += 1
            sid = rec["id"]
            for rule in RULEBOOK:
                for code, mutant_full, mutated_stmts, var in rule(first, stmts):
                    if codes and code not in codes:
                        continue
                    stats["candidates"] += 1
                    err = single_error(mutant_full, code)
                    if err is None:
                        continue
                    # dedupe structurally identical mutants (same code+var)
                    pool = accepted_ip.setdefault((sid, code), [])
                    if any(e["var"] == var and e["mutant"] == mutant_full
                           for e in pool):
                        continue
                    if len(pool) >= args.per_code:
                        continue
                    pool.append({"mutant": mutant_full, "var": var})
                    stats["accepted"][code] = stats["accepted"].get(code, 0) + 1
                    if mutated_stmts is not None:
                        accepted_rp.setdefault((sid, code), []).append(
                            {"mutant": mutant_full, "stmts": stmts.strip(),
                             "msg": err["message"]})
                        # DPO requires the shared context to be IDENTICAL
                        # on both sides: inject rules that edit the ctx
                        # (CAPABILITY decl etc.) would make the rejected
                        # side valid against the ORIGINAL ctx — skip those.
                        if dpo and mutant_full == _full(first, mutated_stmts):
                            dpo.write(json.dumps({
                                "messages": messages[:2] + [
                                    {"role": "assistant", "content": stmts}],
                                "rejected": {"messages": messages[:2] + [
                                    {"role": "assistant",
                                     "content": mutated_stmts}]},
                            }, ensure_ascii=False) + "\n")
                    else:
                        stats["no_repair"][code] = stats["no_repair"].get(code, 0) + 1
        # ── emit one verified template per (template, code) cell ──
        for (sid, code), pool in sorted(accepted_ip.items()):
            stats["by_template"][sid] = stats["by_template"].get(sid, 0) + 1
            var = pool[0]["var"]
            # r4 gold-diversity (D3): each mutant keeps its OWN var, so
            # a cell of 4 mutants ships 4 distinct golds instead of
            # pool[0]'s sentence pasted 4x. Dash-free: new golds carry
            # no em/en dashes (the program-bleed fingerprint).
            for j, e in enumerate(pool):
                hint = ERROR_HINTS[code].replace(" — ", "; ")
                fix = pick_variant(j, FIX_CLAUSES["default"])
                # r4: quote the offending statement — the diagnosis is
                # mutant-unique by construction, names WHERE to look,
                # and never re-teaches one sentence per code (19% leak)
                stmt = next((ln.strip() for ln in
                             e["mutant"].splitlines()
                             if ln[:1].isspace() and ln.strip()
                             and not re.match(r"(?i)\b(?:PREFIX|WORLD"
                                              r"|MEMORY)\b", ln.strip())
                             ), "")[:70]
                e["gvar"] = (f"INVALID: {code}: variable my:?{e['var']} "
                             f"is illegal here. {hint} {fix} "
                             f"Offending statement: {stmt}"
                             if e.get("var") else
                             f"INVALID: {code}. {hint} {fix} "
                             f"Offending statement: {stmt}")
            assertion = {"valid": False, "errors": [
                {"code": code, "variable": f"my:?{var}"} if var
                else {"code": code}]}
            ip = make_template("invalid-program", sid, code, [
                {"role": "assistant", "content": "{domain.mutant}"},
                {"role": "user", "content": "{phrasing}"},
                {"role": "assistant", "content": "{domain.gvar}"},
            ], assertion)
            ip["variants"]["domain"] = pool
            if preflight(ip):
                stats["preflight_fail"].append({"id": ip["id"],
                                                "task": "invalid-program"})
                continue
            write_template(ip, out_root)
        for (sid, code), pool in sorted(accepted_rp.items()):
            # r4: gold gets a per-entry WHY clause (the validator msg
            # is already mutant-unique; the rotation keeps the framing
            # from re-freezing it into one template)
            for j, e in enumerate(pool):
                clause = pick_variant(j, _why_clauses(e["msg"]))
                # r4: the code names the cell, the mutant names the
                # statement — WHY becomes mutant-unique, so golds that
                # share a program body across cells stop colliding
                bad = next((ln.strip() for ln in
                            e["mutant"].splitlines()
                            if ln[:1].isspace() and ln.strip()
                            and not re.match(r"(?i)\b(?:PREFIX|WORLD"
                                             r"|MEMORY)\b", ln.strip())
                            ), "")[:70]
                e["why"] = clause + " The rejected statement: " + bad
            rp = make_template("repair", sid, code, [
                {"role": "assistant",
                 "content": "{domain.mutant}\n\n# ERROR " + code
                            + ": {domain.msg}"},
                {"role": "user", "content": "{phrasing}"},
                {"role": "assistant",
                 "content": "{domain.stmts}\n\n# WHY: {domain.why}"},
            ], {"valid": True}, extra={"input_error": code})
            rp["variants"]["domain"] = pool
            if preflight(rp):
                stats["preflight_fail"].append({"id": rp["id"],
                                                "task": "repair"})
                continue
            write_template(rp, out_root)
    finally:
        if dpo:
            dpo.close()
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    return 0


# ── abstain (P12) ───────────────────────────────────────────────────────

TRIPLE_RE = re.compile(r"^\s+\S+\s+\S+\s+\S+\s*\.\s*$")


def cmd_abstain(args):
    scen_root = Path(args.scenarios) if args.scenarios else SCEN_ROOT
    out_root = Path(args.out) if args.out else DERIVED_ROOT
    stats = {"templates": 0, "accepted": 0, "preflight_fail": []}
    seen = set()
    for path in sorted(scen_root.rglob("*.json")):
        if "derived" in path.parts:
            continue
        try:
            rec = json.loads(path.read_text())
        except Exception:
            continue
        if rec.get("system") != "nl-to-ir" or rec["id"] in seen:
            continue
        seen.add(rec["id"])
        stats["templates"] += 1
        accepted = 0
        for messages, _exp in check.expansions(rec):
            if accepted >= args.per_code:
                break
            first, user, stmts = (m["content"] for m in messages)
            doc, rep = validate(first)
            if rep is None or not rep["valid"]:
                continue
            lines = first.split("\n")
            for i, line in enumerate(lines):
                if not TRIPLE_RE.match(line):
                    continue
                reduced = "\n".join(lines[:i] + lines[i + 1:])
                rdoc, rrep = validate(reduced)
                if rrep is None or not rrep["valid"] or rrep["warnings"]:
                    continue
                combined = check.document(check.context_nodes(rdoc)
                                          + ir.parse(stmts)["body"])
                try:
                    check.Fixture().run(combined)
                    continue                       # still derivable → wrong row
                except AssertionError as exc:
                    if "0 rows" not in str(exc):
                        continue
                except Exception:
                    continue
                toks = line.strip().rstrip(".").split()
                ab = make_template("abstain", rec["id"], "ABSTAIN", [
                    {"role": "assistant", "content": reduced},
                    {"role": "user", "content": "{phrasing}"},
                    {"role": "assistant", "content": "{domain.gvar}"},
                ], {"not_derivable": True, "program": stmts.strip(),
                    "removed": line.strip()})
                # gold-diversity (r4/D3): the removed TRIPLE names the
                # subject and predicate of the gap; the gold QUOTES
                # them (per-file rotation over ABSTAIN_GOLDS) instead
                # of one catchphrase 120x. The removed VALUE (toks[2])
                # never appears: a refusal that recites the answer it
                # refuses teaches the wrong law.
                ab["variants"] = {
                    "domain": [{"gvar": pick_variant(
                        stats["accepted"], ABSTAIN_GOLDS).format(
                        gap=f"no {label(toks[1])} fact for "
                            f"{label(toks[0])} ({toks[0]} {toks[1]} "
                            "is what the question needs)")}],
                    "phrasing": [
                        ABSTAIN_PHRASINGS[0].format(request=user),
                        ABSTAIN_PHRASINGS[1],
                        ABSTAIN_PHRASINGS[2],
                    ]}
                fails = preflight(ab)
                if fails:
                    stats["preflight_fail"].append({"id": ab["id"], "errors": fails})
                    continue
                write_template(ab, out_root)
                stats["accepted"] += 1
                accepted += 1
                break
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    return 0


# ── rows: derived templates → expanded chat-envelope jsonl ─────────────

def cmd_rows(args):
    out_root = Path(args.out) if args.out else DERIVED_ROOT
    tmp = TMP if not args.rows_out else Path(args.rows_out)
    per_system = {}
    for path in sorted(out_root.rglob("*.json")):
        rec = json.loads(path.read_text())
        if args.task and rec["system"] != args.task:
            continue
        rows = per_system.setdefault(rec["system"], [])
        for messages, _expected in check.expansions(rec):
            rows.append(messages)
    written = {}
    for system, rows in sorted(per_system.items()):
        dest = tmp / "rows" / f"{system}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w") as fh:
            for messages in rows:
                fh.write(json.dumps({"messages": messages},
                                    ensure_ascii=False) + "\n")
        written[system] = len(rows)
    print(json.dumps(written, indent=1))
    return 0


def cmd_augment(args):
    """Retrofit surface forms onto an EXISTING stamped bundle (the
    v3->v4 bridge — an already-minted dataset needs no re-mint to get
    its cure). Input: a stamped row jsonl (or dir), or --domain for
    $CORPORA_DIR/datasets/<domain>. Writes augmented copies to --out
    (default tmp/augmented) and REPORTS coverage per file: covered
    bases, variants added, single-form remainder — never silent.
    Fresh bundles get forms at mint time via `bundle --forms N`."""
    if not args.input and not getattr(args, "domain", None):
        raise SystemExit("augment needs a jsonl/dir argument or --domain")
    src = Path(args.input) if args.input else \
        DATA_ROOT / "datasets" / args.domain
    files = sorted(src.glob("*.jsonl")) if src.is_dir() else [src]
    if not files:
        raise SystemExit(f"no jsonl under {src}")
    out_dir = Path(args.out) if args.out else TMP / "augmented"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for f in files:
        out_rows, bases, covered = [], 0, 0
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            bases += 1
            covered += bool(surfaces.covers(surfaces.request_of(row)))
            out_rows.append(row)
            out_rows.extend(surfaces.augment_row(row, args.forms))
        dest = out_dir / f.name
        with dest.open("w") as fh:
            for r in out_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        report[f.name] = {"bases": bases, "base_covered": covered,
                          "variants_added": len(out_rows) - bases,
                          "total_rows": len(out_rows), "out": str(dest)}
    print(json.dumps(report, indent=1))
    return 0


# ── graph bridge (P4 round-trip QA, P6 hop-ladder, P12 abstention) ─────
#
# Real ingested TTL graphs become Graph IR scenario templates: every fact
# yields a lookup task whose answer is RECOMPUTED by the fixture executor
# (never typed), every entity chain yields a 2-hop task, and dropping a
# fact yields a NOT-DERIVABLE task. Templates land under
# derived/graph/<system>/ and pass the same preflight as mutations.

RDF_PREFIX = "PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>."

# The each/fuse set golds EMIT my:found(...) — an IRI in the `my:`
# namespace, so a v1 ctx carrying such a gold had to DECLARE the prefix
# or ir-ast-sanity failed E1_UNDECLARED_PREFIX. IQIR v2 (KB-LANE §10)
# retired the EMIT machinery: set golds are MATCH+COLLECT, whose
# `my:?v` VARIABLES need no @PREFIX declaration (probed rc=0), so the
# MY_PREFIX/_each_ctx workaround is dead — if a client graph declares
# its own my:, its line passes through untouched.

QA_PHRASINGS = [
    "What is the {domain.plabel} of the {domain.slabel}?",
    "Find the {domain.slabel}'s {domain.plabel}.",
    "Read the {domain.plabel} for {domain.slabel}.",
]

EACH_PHRASINGS = [
    "List every {domain.plabel} of the {domain.slabel}.",
    "Give the complete set of {domain.plabel} for {domain.slabel}.",
    "What are all the {domain.plabel} linked to the {domain.slabel}?",
]

XDOC_PHRASINGS = [
    "Which documents define clause {domain.code}?",
    "Search the merged corpus: list every source stating {domain.code}.",
    "For clause {domain.code}, which documents carry it?",
]

XHOP_PHRASINGS = [
    "Follow the cross-document match of clause {domain.code} and name "
    "the document it leads to.",
    "Which document states the clause that {domain.code} links to?",
]
HOP_PHRASINGS = [
    "Follow the {domain.p1label} of the {domain.slabel}, then its "
    "{domain.p2label}; return both.",
    "From {domain.slabel}: give its {domain.p1label} and that value's "
    "{domain.p2label}, in that order.",
]

HOP3_PHRASINGS = [
    "Follow three links from the {domain.slabel}: its {domain.p1label}, "
    "that one's {domain.p2label}, and finally its {domain.p3label}; "
    "return all three targets in order.",
    "From {domain.slabel}, chain through the {domain.p1label} and the "
    "{domain.p2label} to the {domain.p3label}; return each hop's value.",
]


def parse_ttl(text):
    """Minimal Turtle subset: PREFIX lines + plain triple lines whose terms
    are qnames or literals (predicate/object lists, @base, full IRIs are
    skipped and counted). Returns (prefix_lines, facts, skipped, rdf_used)
    where facts are (subj, pred, obj_ir, obj_native) — obj_ir is the IR
    rendering (quoted strings), obj_native the typed Python value."""
    prefixes, facts, skipped, rdf_used = {}, [], 0, False

    def qname(term):
        return re.match(r"^[A-Za-z_][\w\-]*:[\w\-]+$", term)

    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^@?PREFIX\s+(\S+):\s*(\S+?)\s*\.?$", line, re.I)
        if m:
            prefixes[m.group(1)] = m.group(2).strip("<>")
            lines.append(f"PREFIX {m.group(1)}: <{prefixes[m.group(1)]}>.")
            continue
        if line.startswith("@") or ";" in line or "," in line:
            skipped += 1
            continue
        m = re.match(r"^(\S+)\s+(\S+)\s+(.+?)\s*\.\s*$", line)
        if not m:
            skipped += 1
            continue
        s, p, o = m.groups()
        if p == "a":
            p, rdf_used = "rdf:type", True
        if not (qname(s) and qname(p) and qname(o)):
            # literal object?
            lm = re.match(r'^"(.*)"(?:@\w+|\^\^\S+)?$', o)
            nm = re.match(r"^-?\d+(\.\d+)?$", o)
            bm = re.match(r"^(true|false)$", o)
            if not (qname(s) and qname(p) and (lm or nm or bm)):
                skipped += 1
                continue
            if lm:
                val = lm.group(1)
                obj_ir = f'"{val}"'
                if "\\" in val:
                    # ir's lexer is the SINGLE source of truth for what
                    # a quoted literal decodes to; the fixture returns
                    # THAT, so the native used in assertions must be it
                    # too. Hand-decoding would drift (it did: a \\n
                    # label in WHS regs failed 6 windows' golds).
                    try:
                        _d = ir.parse(
                            f'MATCH IN <urn:kb:probe> {{ kb:x kbv:z "{val}" . }}'
                            " AS my:?v.")
                        val = _d["body"][0]["pattern"][0]["object"]["value"]
                    except Exception:                    # noqa: BLE001
                        pass    # undecodable stays raw; preflight rejects
                                # any row depending on it — LOUD, not wrong
                if re.fullmatch(r"-?\d+", val):
                    native = int(val)
                elif re.fullmatch(r"-?\d+\.\d+", val):
                    native = float(val)
                elif val in ("true", "false"):
                    native = val == "true"
                else:
                    native = val
            elif nm:
                obj_ir, native = o, float(o) if "." in o else int(o)
            else:
                obj_ir, native = o, o == "true"
            facts.append((s, p, obj_ir, native))
            continue
        if qname(o):
            facts.append((s, p, o, None))

    if rdf_used and "rdf" not in prefixes:
        lines.insert(0, RDF_PREFIX)
    return lines, facts, skipped, rdf_used


# ── namespace profile (KB-LANE §10) ─────────────────────────────────────
# Every IRI the construction lane WRITES is a client decision, not a
# fact of nature: urn:kb:* is OUR working scheme and it will change per
# deployment. So none of it is a literal in the gold templates — it all
# interpolates from one resolved profile. The v1 face (WORLD/MEMORY
# blocks, READ, EACH/EMIT) stays executable in the fixture for the
# legacy corpus, but NEW bytes are v2-only, and `my:?v` VARIABLES need
# no @PREFIX declaration (probed rc=0) — the EMIT-IRI machinery died
# with COLLECT.
NS_DEFAULTS = {
    "graph": "urn:kb:world",        # closed-world root every gold MATCHes IN
    "var": "my",                    # variable namespace
    "vocab": "kbv",                 # synthetic provenance vocab (sourceDoc/sameAs)
    "vocab_iri": "urn:kb:vocab#",   # its IRI — guaranteed declared in fused ctxs
    "entity": "kb",                 # preferred entity-prefix name (fuse alias, cf alts)
}


def load_ns(args, domain):
    """Resolve the namespace profile: NS_DEFAULTS < ledger/<domain>/NS.json
    < --ns (a JSON file path, or inline k=v,k=v for experiments — client
    authority lives with the corpus, the flag is for the person holding it).
    Malformed values die HERE, not mid-corpus: a broken graph IRI or prefix
    name would silently poison every template, and the iq gate would blame
    the grammar."""
    nsp = dict(NS_DEFAULTS)
    for src in ((LEDGER_ROOT / domain / "NS.json") if domain else None,
                getattr(args, "ns", "") or None):
        if src is None or src == "":
            continue
        if Path(src).is_file():
            prof = json.loads(Path(src).read_text())
        elif "=" in str(src):
            prof = dict(kv.split("=", 1) for kv in str(src).split(","))
        elif src == LEDGER_ROOT / domain / "NS.json":
            continue        # an absent ledger profile is normal, not an error
        else:
            raise SystemExit(f"--ns: not a file and not k=v pairs: {src!r}")
        unknown = set(prof) - set(NS_DEFAULTS)
        if unknown:
            raise SystemExit(f"NS profile {src}: unknown keys {sorted(unknown)}"
                             f" (known: {sorted(NS_DEFAULTS)})")
        nsp.update({k: str(v) for k, v in prof.items()})
    if not nsp["graph"] or re.search("""[\\s<>{}"'`|^\\\\]""", nsp["graph"]):
        raise SystemExit(f"NS graph must be a bare IRI: {nsp['graph']!r}")
    for key in ("var", "vocab", "entity"):
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", nsp[key]):
            raise SystemExit(f"NS {key} must be a prefix name: {nsp[key]!r}")
    if nsp["var"] in (nsp["vocab"], nsp["entity"]):
        raise SystemExit("NS var must differ from vocab/entity "
                         "(variables and facts share every ctx namespace)")
    return nsp


def _ns_tokens(nsp):
    """The three fragments gold templates interpolate — one place builds
    them so no family can drift a root IRI away from its ctx."""
    return (f"MATCH IN <{nsp['graph']}>", nsp["var"], nsp["vocab"])


_IQ_MISSING_WARNED = False


def _iq_bin():
    b = os.environ.get("IQ_BIN", "")
    cand = Path(b) if b else Path.home() / "bin" / "iq"
    return str(cand) if cand.is_file() else ""


def _iq_gate(ctx, prog, rec_id, stats):
    """Reader-of-record gate (KB-LANE §10): every minted (ctx, program)
    pair must pass `iq inspect` rc=0 BEFORE entering the corpus — the
    namespace profile and the v2 shapes stay honest against the REAL
    reader, not just our fixture. A missing binary is a LOUD skip
    (stderr, once), never a silent pass."""
    global _IQ_MISSING_WARNED
    b = _iq_bin()
    if not b:
        if not _IQ_MISSING_WARNED:
            print("IQ GATE OFFLINE: reader not found (set IQ_BIN or install "
                  "~/bin/iq) — minted templates enter the corpus UNGATED",
                  file=sys.stderr)
            _IQ_MISSING_WARNED = True
        return True
    path = Path(tempfile.gettempdir()) / f"synth-iq-gate-{os.getpid()}.iq"
    path.write_text(ctx.rstrip() + "\n" + prog + "\n", encoding="utf-8")
    try:
        r = subprocess.run([b, "inspect", str(path)], capture_output=True,
                           text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        stats.setdefault("gate_fail", []).append(f"{rec_id}: runner: {exc}")
        return False
    if r.returncode != 0:
        why = (r.stderr or r.stdout).strip().replace("\n", " ")[:300]
        stats.setdefault("gate_fail", []).append(f"{rec_id}: {why}")
        return False
    return True


def _iq_sample(rec):
    """Concrete (ctx, program) pair of a template: first domain entry
    expanded — the gate needs real bytes, placeholders are client text.
    abstain golds are prose refusals (NOT DERIVABLE + gap sentence): the
    IR to gate is the not-derivable probe program in the assertion.
    conflict golds are prose too, but their CTX is minted IR — gate the
    ctx alone (empty program). Other systems (cognition mutation lanes)
    return None: the gate is grammar law for the KB families, not a
    prose judge."""
    try:
        task = rec.get("system")
        if task not in ("nl-to-ir", "abstain", "conflict"):
            return None
        pool = {"domain": rec["variants"]["domain"][0]}
        ctx = check.expand(rec["messages"][0]["content"], pool)
        if task == "abstain":
            return ctx, check.expand(rec["assert"]["program"], pool)
        if task == "conflict":
            return ctx, ""
        return ctx, check.expand(rec["messages"][2]["content"], pool)
    except Exception:                                   # noqa: BLE001
        return None


def _mint_ok(rec, stats, root, verify=None):
    """The mint law (KB-LANE §10): a template enters the corpus only if
    the FIXTURE accepts every expansion AND the READER (`iq inspect`)
    accepts a concrete sample. Both failure classes are recorded — a v3
    forensics run must be able to tell a grammar break from a gold
    break; a stage that cannot distinguish them cannot fix either."""
    ok = (verify or _verify_scenario)(rec)
    if not ok:
        stats["preflight_fail"].append(rec["id"])
        return False
    pair = _iq_sample(rec)
    if pair is not None and not _iq_gate(pair[0], pair[1], rec["id"], stats):
        return False
    write_template(rec, root)
    return True


def ttl_context(prefix_lines, triples, nsp):
    """prefix_lines + an IQ root whose LEARN block carries the facts
    (v2 face): roots are SETUP — the fixture materializes them into the
    named graph before any program node runs, so golds never see them
    as world_add deltas (the bench channel law). The root IRI comes from
    the namespace profile, never a literal."""
    lines = []
    for ln in prefix_lines:
        ln = ln.strip()
        lines.append("@" + ln.rstrip(".")
                     if ln.startswith("PREFIX ") else ln)
    body = "".join(f"        {s} {p} {o} .\n" for s, p, o, _ in triples)
    return ("\n".join(lines) + f"\nIQ <{nsp['graph']}> {{\n"
            "    LEARN {\n" + body + "    }\n}")


def label(term):
    return term.split(":", 1)[1].replace("_", " ").lower()


def _quote(v):
    """Render a decoded string as an ir-parseable quoted literal — the
    inverse of the lexer's escape table (\n stays 2 chars in ctx, so
    decoded newlines/quotes/backslashes round-trip to the same value
    the fixture returns)."""
    s = (v.replace("\\", "\\\\").replace('"', '\\"')
         .replace("\n", "\\n").replace("\t", "\\t"))
    return f'"{s}"'


# ── reading discipline (2026-12-02 improvement pass) ────────────────────
# Facts reached templates in SORTED order, windows were islands, and
# every graph was a document unto itself. Three primitives fix the
# first and enable the third: deterministic ctx SHUFFLE (golds recompute
# FROM the same ctx, so answers never move with row order — positional
# shortcuts die), window DECOYS (same-graph entities from sibling
# windows join the ctx but NEVER the gold computation: "find the node
# among near-twins" becomes the skill), and sameAs FUSION (one clause,
# several documents, one answerable world).

def _shuffled(triples, rng):
    rows = list(triples)
    rng.shuffle(rows)
    return rows


def _decoys(facts_all, win, count, rng):
    """Facts from outside the window whose SUBJECTS are absent from it:
    ctx-only noise. Window (s,p) pairs never gain rows (ONE. law intact),
    golds are computed from the window BEFORE injection, and no answer
    can hide in a decoy — but reading past lookalikes is now required."""
    subj = {s for s, _p, _o, _n in win}
    pool = [t for t in facts_all if t[0] not in subj]
    return rng.sample(pool, min(count, len(pool))) if pool else []


def _replace_fact(rows, old, new):
    out, done = [], False
    for t in rows:
        if not done and t == old:
            out.append(new)
            done = True
        else:
            out.append(t)
    return out


def _drop_fact(rows, old):
    out, done = [], False
    for t in rows:
        if not done and t == old:
            done = True
        else:
            out.append(t)
    return out


_CODE_RE = re.compile(
    r"(?<![\w.])("
    r"\d{1,2}(?:\.\d{1,2}){1,4}"                    # ISO clause: 8.1.2
    r"|[A-Z]\d{1,4}[A-Z]?\d*(?:[.\-]\d{1,3}[a-z]?)?"  # NCC: P1.2 C1.2 E4D7
    r")(?![\w.])")


def _fuse_codes(facts, code_re=None):
    """(subj, CODE, lowered label) for entities carrying a clause-code-
    shaped label. A sameAs edge is an identity CLAIM, so only exact code
    equality joins, codes need a digit, and single letters never qualify.
    The code SHAPE is a domain assumption (ISO/NCC numbering by default):
    clients fuse on other identity keys, so --code-re overrides it."""
    rx = code_re or _CODE_RE
    out = []
    for s, p, o, native in facts:
        if "label" not in p:
            continue
        raw = str(native if native is not None else o).strip('"')
        m = rx.search(raw)
        # a client-supplied regex without a capture group names the WHOLE
        # match as the key — never IndexError mid-corpus
        code = (m.group(1) if m.re.groups else m.group(0)).upper() if m else ""
        if len(code) >= 3 and any(ch.isdigit() for ch in code):
            out.append((s, code, raw.lower()))
    return out


def _fuse_cluster(code, members, graphs, nsp, max_lines=26):
    """members = [(doc_name, subj)] (2-4 of them), graphs = {name:
    (prefix_lines, facts)} — returns (prefix_lines, facts, labels, subs)
    of ONE fused cluster world: each source's entity prefix aliased
    (the alias base AVOIDS every prefix any member declares — a client
    graph legitimately using k1: must not silently lose its own
    declarations to our alias), member facts copied under the alias
    (max_lines cap: a fused ctx must fit the sequence budget), one
    <vocab>:sourceDoc STRING per member (the "which document" answer
    is readable, not a dangling _doc node), and a sameAs STAR whose
    hub is the first member so every hop crosses documents. Prefix
    NAMES that two members map to DIFFERENT IRIs abort the cluster
    (ValueError): a sameAs edge is an identity claim, and a world
    where rdfs: means two things can make none. <vocab>: is guaranteed
    declared. subs = aliased member subjects in order — golds need
    them. All namespaces come from the profile, never literals."""
    facts, labels, head, subs = [], {}, {}, []
    docp, samep = f"{nsp['vocab']}:sourceDoc", f"{nsp['vocab']}:sameAs"
    used = set()
    for name, _s in members:
        plines0, _f0 = graphs[name]
        used.update(m.group(1) for ln in plines0
                    if (m := re.match(r"PREFIX (\S+): ", ln)))
    # one alias base per cluster, first letter whose k<i> forms are all
    # free (deterministic: same members, same aliases, same golds)
    base = next((c for c in "kzqxjvwum"
                 if not any(c + str(i) in used for i in range(1, 11))), "a")

    def _head(p, iri):
        if p in head and head[p] != iri:
            raise ValueError(f"prefix {p} maps to two IRIs in the "
                             f"{code} cluster — refusing to join")
        head[p] = iri

    for i, (name, s) in enumerate(members, 1):
        plines, pfacts = graphs[name]
        names = [m.group(1) for ln in plines
                 if (m := re.match(r"PREFIX (\S+): ", ln))]
        # the ENTITY prefix is the profile's choice BY CONVENTION, not
        # merely "the first line" — real graphs lead with Entities: (a
        # predicate vocabulary, alphabetically first) and aliasing THAT
        # would both merge worlds and leave Entities: undeclared in the
        # fused ctx (E1, caught against the real kernel 2026-12-02)
        ent = (nsp["entity"] if nsp["entity"] in names
               else (names[0] if names else nsp["entity"]))
        pfx = f"{base}{i}"

        def rs(x, _ent=ent, _pfx=pfx):
            return (f"{_pfx}:{x.split(':', 1)[1]}"
                    if x.startswith(_ent + ":") else x)
        for ln in plines:
            m = re.match(r"PREFIX (\S+): <([^>]*)>", ln)
            if m:
                _head(m.group(1) if m.group(1) != ent else pfx, m.group(2))
        copied = 0
        for s2, p2, o2, native in pfacts:
            if s2 != s or copied >= max_lines:
                continue
            facts.append((rs(s2), p2, rs(o2) if native is None
                          and o2.startswith(ent + ":") else o2, native))
            labels[rs(s2)] = label(s2)
            copied += 1
        facts.append((rs(s), docp, f'"{name}"', name))
        subs.append(rs(s))
    hub = subs[0]
    for sub in subs[1:]:
        facts.append((hub, samep, sub, None))
        facts.append((sub, samep, hub, None))
    head.setdefault(nsp["vocab"], nsp["vocab_iri"])
    prefix_lines = [f"PREFIX {p}: <{iri}>." for p, iri in sorted(head.items())]
    return prefix_lines, facts, labels, subs


def cmd_graph(args):
    src = resolve_graphs(args.ttl)
    files = [src] if src.is_file() else sorted(src.rglob("*.ttl"))
    out_root = Path(args.out) if args.out else DERIVED_ROOT
    stats = {"files": 0, "templates": 0, "facts": 0, "skipped": 0,
             "preflight_fail": []}
    for f in files:
        stats["files"] += 1
        domain = args.domain or slug(f.stem)
        nsp = load_ns(args, domain)
        stats.setdefault("ns", {})[domain] = nsp
        prefix_lines, facts_all, skipped, _rdf = parse_ttl(f.read_text())
        stats["skipped"] += skipped
        if not facts_all:
            continue
        gsha = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
        stats["facts"] += len(facts_all)
        stem = slug(f.stem)
        # Windowed subgraph templates (2026-12-02, construction
        # round-4): one big WORLD per doc was DEAD — ctx exceeded
        # sequence_len 100x and bundle verify timed out. Each
        # window is its own closed world: qa/hops/cfkg/abstain
        # golds compute inside it, so they stay self-consistent.
        win = max(8, args.max_facts)
        chunks = ([facts_all[i:i + win]
                    for i in range(0, len(facts_all), win)]
                  if len(facts_all) > win else [facts_all])
        for wi, facts in enumerate(chunks):
            wid = "" if len(chunks) == 1 else "-w%d" % wi
            # ── v2 namespace tokens (KB-LANE §10): IN is the MATCH scope,
            # V the variable namespace, VO the synthetic provenance vocab —
            # ALL golds interpolate these, none carries a literal IRI.
            IN, V, VO = _ns_tokens(nsp)
            # reading discipline: decoy near-twins from sibling windows join
            # the ctx; the row set then shuffles deterministically (golds
            # recompute FROM the ctx — answers cannot drift with order).
            # Gold COMPUTATION always runs on `facts` (the window itself).
            rng = random.Random(f"{gsha}:{stem}:{wi}")
            decoy = _decoys(facts_all, facts, args.decoys, rng)
            ctx_facts = _shuffled(list(facts) + decoy, rng)
            ctx = ttl_context(prefix_lines, ctx_facts, nsp)
            # Cardinality discipline (measured 2026-12-01, first REAL fleet
            # graph through this bridge — KB-LANE demo): the fixture
            # evaluator's ONE. law asserts exactly one row, but extracted
            # graphs are legitimately MULTI-VALUED (one hazard → many
            # controls, one entity → many evidence quotes). Scalar families
            # (qa/hops/hops3/cfkg/abstain) may only use (s,p) pairs with a
            # unique object in the closed world; multi-valued rows stay out
            # (their home is the EACH-shaped cite-the-proof family, REGIMES
            # backlog). Toy fixtures could not teach us this; real data did.
            sp_count = Counter((s, p) for s, p, _o, _n in facts)

            def scalar(s, p):
                return sp_count[(s, p)] == 1

            entries = []
            for s, p, o, native in facts[:args.max_facts]:
                if sp_count[(s, p)] > 1:
                    continue
                entries.append({
                    "subj": s, "pred": p, "obj": o if native is None else native,
                    "slabel": label(s), "plabel": label(p),
                })
            if entries:
                stmts = (f"{IN} {{ {{domain.subj}} {{domain.pred}} {V}:?v ."
                         f" }} AS {V}:?v.\nRETURN {V}:?v.")
                rec = make_template("nl-to-ir", f"graph.{domain}.{stem}{wid}--qa",
                                    "QA", [
                    {"role": "assistant", "content": ctx},
                    {"role": "user", "content": "{phrasing}"},
                    {"role": "assistant", "content": stmts},
                ], {"valid": True, "returned": "{domain.obj}",
                    "world_add": [], "world_delete": [],
                    "memory_add": [], "memory_delete": [], "emitted": []})
                rec["id"] = f"graph/{domain}/{stem}{wid}--qa"
                rec["comment"] = f"graph QA over {f.name}@{gsha} (FRAMEWORK P4)"
                rec["variants"] = {"domain": entries, "phrasing": QA_PHRASINGS}
                if _mint_ok(rec, stats, out_root):
                    stats["templates"] += 1
            # hop-2: s -> m -> o chains through shared entity nodes
            by_subj = {}
            for s, p, o, native in facts:
                by_subj.setdefault(s, []).append((p, o, native))
            hops = []
            for s, p1, m, _n1 in facts:
                if _n1 is not None or m not in by_subj or m == s:
                    continue
                if not scalar(s, p1):
                    continue
                for p2, o, native2 in by_subj[m]:
                    if o != m and scalar(m, p2) and len(hops) < args.max_facts:
                        hops.append({"subj": s, "p1": p1, "mid": m, "p2": p2,
                                     "obj": o if native2 is None else native2,
                                     "slabel": label(s),
                                     "p1label": label(p1), "p2label": label(p2)})
            if hops:
                stmts = (f"{IN} {{ {{domain.subj}} {{domain.p1}} {V}:?m ."
                         f" {V}:?m {{domain.p2}} {V}:?o . }} AS {V}:?m,"
                         f" {V}:?o.\nRETURN {V}:?m, {V}:?o.")
                rec = make_template("nl-to-ir", f"graph.{domain}.{stem}{wid}--hops",
                                    "HOPS", [
                    {"role": "assistant", "content": ctx},
                    {"role": "user", "content": "{phrasing}"},
                    {"role": "assistant", "content": stmts},
                ], {"valid": True, "returned": ["{domain.mid}", "{domain.obj}"],
                    "world_add": [], "world_delete": [],
                    "memory_add": [], "memory_delete": [], "emitted": []})
                rec["id"] = f"graph/{domain}/{stem}{wid}--hops"
                rec["comment"] = f"hop-ladder over {f.name}@{gsha} (FRAMEWORK P6)"
                rec["variants"] = {"domain": hops, "phrasing": HOP_PHRASINGS}
                if _mint_ok(rec, stats, out_root):
                    stats["templates"] += 1
            # hop-3 (r3 depth ladder): s -> m -> n -> o through TWO shared
            # hub nodes; the bench hop2/hop-count questions need chains the
            # two-step rows never compose. Same law as hop-2: every answer is
            # RECOMPUTED from the ctx by the fixture, never stored.
            hops3 = []
            for s, p1, m, _n1 in facts:
                if _n1 is not None or m not in by_subj or m == s:
                    continue
                if not scalar(s, p1):
                    continue
                for p2, n, native2 in by_subj[m]:
                    if native2 is not None or n == m or n == s or n not in by_subj:
                        continue
                    if not scalar(m, p2):
                        continue
                    for p3, o, native3 in by_subj[n]:
                        if (o != n and o != m and o != s
                                and scalar(n, p3)
                                and len(hops3) < args.max_facts):
                            hops3.append({
                                "subj": s, "p1": p1, "mid": m, "p2": p2,
                                "mid2": n, "p3": p3,
                                "obj": o if native3 is None else native3,
                                "slabel": label(s), "p1label": label(p1),
                                "p2label": label(p2), "p3label": label(p3),
                                "m2label": label(n)})
            if hops3:
                stmts = (f"{IN} {{ {{domain.subj}} {{domain.p1}} {V}:?m ."
                         f" {V}:?m {{domain.p2}} {V}:?n . {V}:?n {{domain.p3}}"
                         f" {V}:?o . }} AS {V}:?m, {V}:?n, {V}:?o.\n"
                         f"RETURN {V}:?m, {V}:?n, {V}:?o.")
                rec = make_template("nl-to-ir", f"graph.{domain}.{stem}{wid}--hops3",
                                    "HOPS3", [
                    {"role": "assistant", "content": ctx},
                    {"role": "user", "content": "{phrasing}"},
                    {"role": "assistant", "content": stmts},
                ], {"valid": True,
                    "returned": ["{domain.mid}", "{domain.mid2}", "{domain.obj}"],
                    "world_add": [], "world_delete": [],
                    "memory_add": [], "memory_delete": [], "emitted": []})
                rec["id"] = f"graph/{domain}/{stem}{wid}--hops3"
                rec["comment"] = f"three-step ladder over {f.name}@{gsha} (r3)"
                rec["variants"] = {"domain": hops3, "phrasing": HOP3_PHRASINGS}
                if _mint_ok(rec, stats, out_root):
                    stats["templates"] += 1
            # EACH family (construction improvement #2, 2026-12-02; v2 face
            # 2026-12-03): multi-valued (s,p) pairs are EXCLUDED from
            # qa/hops (ONE. law) — but in law graphs the pairs ARE the
            # structure (one division: many parts; one clause: many
            # obligations). v2 set channel = MATCH AS + COLLECT fold — the
            # EVENT/EACH/EMIT loop died with the grammar ratification; the
            # fold is repr-sorted (fixture law), and values are the DECODED
            # natives the returned channel carries (v1 EMIT compared raw
            # quoted renderings — the channel flip changes what enters the
            # set). Decoys can never add members: golds compute from
            # `facts`, decoy subjects are disjoint.
            sp_objs = {}
            for s, p, o, native in facts:
                oval = o if native is None else native
                sp_objs.setdefault((s, p), set()).add(oval)
            each_entries = []
            for (s, p), objs in sorted(sp_objs.items()):
                if len(objs) < 2 or len(each_entries) >= args.max_each:
                    continue
                each_entries.append({
                    "subj": s, "pred": p,
                    "slabel": label(s), "plabel": label(p),
                    "set": sorted(objs, key=repr)})
            if each_entries:
                rec = make_template(
                    "nl-to-ir", f"graph.{domain}.{stem}{wid}--each", "EACH",
                    [{"role": "assistant", "content": ctx},
                     {"role": "user", "content": "{phrasing}"},
                     {"role": "assistant", "content":
                         f"{IN} {{ {{domain.subj}} {{domain.pred}} {V}:?v ."
                         f" }} AS {V}:?v.\nCOLLECT {V}:?v AS {V}:?set.\n"
                         f"RETURN {V}:?set."}],
                    {"valid": True, "returned": "{domain.set}"})
                rec["id"] = f"graph/{domain}/{stem}{wid}--each"
                rec["comment"] = (f"multi-valued sets over {f.name}@{gsha}: "
                                  "the pairs the ONE. families must skip "
                                  "(FRAMEWORK EACH)")
                rec["variants"] = {"domain": each_entries,
                                   "phrasing": EACH_PHRASINGS}
                if _mint_ok(rec, stats, out_root):
                    stats["templates"] += 1
            # CFKG (REGIMES R2): counterfactual edits — rewrite ONE fact, the
            # right answer is what the EDITED graph says, never what memory
            # says. Trains graph-reading over parametric priors — the skill
            # that makes retrieval-grounded serving actually hold (legal/
            # construction facts CHANGE). Alt values preserve the literal type
            # so the fixture's typed assert comparison holds.
            qnames = sorted({o for _s, _p, o, native in facts if native is None})
            # cf alt-IRIs live in the ENTITY namespace (profile's choice —
            # by our convention kb:, not merely "the first prefix": real
            # graphs lead with Entities:, a predicate vocabulary)
            first_pfx = nsp["entity"]
            _pnames = [_m.group(1) for _l in prefix_lines
                       if (_m := re.match(r"PREFIX (\S+):", _l))]
            if nsp["entity"] not in _pnames and _pnames:
                first_pfx = _pnames[0]
            cf_entries = []
            for i, (s, p, o_ir, native) in enumerate(facts[:args.max_facts]):
                if not scalar(s, p):
                    continue
                if native is None:                       # qname object
                    pool = [q for q in qnames if q != o_ir]
                    alt = alt_ir = pool[i % len(pool)] if pool \
                        else f"{first_pfx}:cf{i}"
                elif isinstance(native, bool):
                    alt = not native
                    alt_ir = "true" if alt else "false"
                elif isinstance(native, (int, float)):
                    alt = native + 100
                    alt_ir = str(alt)
                else:                                    # string literal
                    alt = f"{native}-cf"
                    alt_ir = _quote(alt)
                edited = _replace_fact(
                    ctx_facts, (s, p, o_ir, native),
                    (s, p, alt_ir, None if native is None else alt))
                cf_entries.append({"ctx": ttl_context(prefix_lines, edited,
                                                      nsp),
                                   "subj": s, "pred": p, "obj": alt,
                                   "orig": o_ir, "slabel": label(s),
                                   "plabel": label(p)})
            if cf_entries:
                rec = make_template("nl-to-ir", f"graph.{domain}.{stem}{wid}--cfkg",
                                    "CFKG", [
                    {"role": "assistant", "content": "{domain.ctx}"},
                    {"role": "user", "content": "{phrasing}"},
                    {"role": "assistant", "content":
                     f"{IN} {{ {{domain.subj}} {{domain.pred}} {V}:?v ."
                     f" }} AS {V}:?v.\nRETURN {V}:?v."},
                ], {"valid": True, "returned": "{domain.obj}",
                    "world_add": [], "world_delete": [],
                    "memory_add": [], "memory_delete": [], "emitted": []})
                rec["id"] = f"graph/{domain}/{stem}{wid}--cfkg"
                rec["comment"] = (f"counterfactual graph edits over {f.name}@"
                                  f"{gsha} (REGIMES R2): answer follows the "
                                  f"EDITED graph, never memory")
                rec["variants"] = {"domain": cf_entries, "phrasing": QA_PHRASINGS}
                if _mint_ok(rec, stats, out_root):
                    stats["templates"] += 1
                    stats["counterfactuals"] = stats.get("counterfactuals", 0) \
                        + len(cf_entries)
            # DPO pairs (construction improvement #5): the counterfactual
            # edits are ALSO preference fuel. CHOSEN reads the edited
            # graph; REJECTED pins the pre-edit value as a ground object
            # — valid IR that executes to ZERO rows against this ctx,
            # i.e. the parametric-memory answer, wrong-on-this-graph by
            # construction. bundle() consumes tmp/dpo-<domain>.jsonl.
            if args.dpo_out and cf_entries:
                dp = Path(args.dpo_out)
                dp.parent.mkdir(parents=True, exist_ok=True)
                with dp.open("a") as df:
                    for j, e in enumerate(cf_entries[:4]):
                        q = check.expand(pick_variant(j, QA_PHRASINGS),
                                         {"domain": e})
                        head_msgs = [
                            {"role": "assistant", "content": e["ctx"]},
                            {"role": "user", "content": q}]
                        # chosen IS the cfkg gold with this entry's values —
                        # the template gate above already reader-verified
                        # the shape; rejected keeps it valid IR whose
                        # pattern simply has no rows in the edited graph.
                        df.write(json.dumps({
                            "id": f"dpo/{domain}/{stem}{wid}--cf{j}",
                            "messages": head_msgs + [{
                                "role": "assistant",
                                "content": (f"{IN} {{ {e['subj']} "
                                            f"{e['pred']} {V}:?v . }}"
                                            f" AS {V}:?v.\n"
                                            f"RETURN {V}:?v.")}],
                            "rejected": {"messages": head_msgs + [{
                                "role": "assistant", "content":
                                    (f"{IN} {{ {e['subj']} {e['pred']} "
                                     f"{e['orig']} . }} AS {V}:?v.\n"
                                     f"RETURN {V}:?v.")}]}},
                            ensure_ascii=False) + "\n")
            # abstain: remove each fact, the lookup must stop being derivable
            ab_entries = []
            for i, (s, p, o, native) in enumerate(facts[:args.max_facts]):
                if not scalar(s, p):
                    continue        # multi-valued: removal leaves rows, not a gap
                reduced = ttl_context(
                    prefix_lines,
                    _drop_fact(ctx_facts, (s, p, o, native)), nsp)
                ab_entries.append({"ctx": reduced, "subj": s, "pred": p,
                                   "obj": o if native is None else native,
                                   "slabel": label(s), "plabel": label(p)})
            if ab_entries:
                ab = make_template("abstain", f"graph.{domain}.{stem}{wid}",
                                   "ABSTAIN", [
                    {"role": "assistant", "content": "{domain.ctx}"},
                    {"role": "user", "content":
                     "What is the {domain.plabel} of the {domain.slabel}?"},
                    {"role": "assistant", "content": "{domain.gvar}"},
                ], {"not_derivable": True,
                    "program": (f"{IN} {{ {{domain.subj}} {{domain.pred}}"
                                f" {V}:?v . }} AS {V}:?v.\n"
                                f"RETURN {V}:?v.")})
                ab["id"] = f"graph/{domain}/{stem}{wid}--abstain"
                ab["comment"] = f"abstention over {f.name}@{gsha} (FRAMEWORK P12)"
                # r4 gold-diversity (D3): every entry carries its OWN full
                # gold sentence (ABSTAIN_GOLDS rotation keyed by entry):
                # it QUOTES the missing plabel of the subject and never
                # the removed VALUE — the obj is excluded by construction,
                # a refusal that recites the answer teaches the wrong law.
                # 120 rows / 1 gold becomes ~120 distinct refusals.
                ab["variants"] = {"domain": [dict(
                    e, gvar=pick_variant(j, ABSTAIN_GOLDS).format(
                        gap=f"no {e['plabel']} fact for {e['slabel']} "
                            f"({e['subj']} {e['pred']} is what the "
                            "question needs)"))
                    for j, e in enumerate(ab_entries)]}
                if _mint_ok(ab, stats, out_root,
                            verify=lambda r: preflight(r) == []):
                    stats["templates"] += 1
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    return 0


def _verify_scenario(rec):
    """check_record over every expansion — the fleet's own preflight law."""
    try:
        for messages, expected in check.expansions(rec):
            check.check_record(rec, messages, expected)
        return True
    except Exception:
        return False


# ── audit (P28 / P29 / P3-verify) ──────────────────────────────────────

def shingles(text, k=8):
    words = re.findall(r"\w+", text)
    if len(words) <= k:
        return {" ".join(words)}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def cmd_fuse(args):
    """P13 blended-doc queries (construction improvement #6): a clause
    code (P1.2, 8.1.2, E4D7) carried by >=2 graphs fuses them into ONE
    answerable ctx — aliased prefixes, a sameAs STAR, one <vocab>:sourceDoc
    string per member — and the cross-document families generate from it:
    which-docs (COLLECT fold over the whole cluster), hop-through
    (2-member clusters; name the OTHER doc), and per-member abstention
    after cutting one join edge (the blend is only honest if the model
    can also say the link is not there). A sameAs edge is an identity
    CLAIM, so _fuse_codes joins on exact code equality only, and a cluster
    whose members disagree on a prefix IRI is REFUSED, never silently
    merged. G7-safe BY CONSTRUCTION: point it at one split's graph dir
    and the fusion never sees the other split."""
    src = resolve_graphs(args.ttl)
    files = [src] if src.is_file() else sorted(src.rglob("*.ttl"))
    out_root = Path(args.out) if args.out else DERIVED_ROOT
    nsp = load_ns(args, args.domain)
    IN, V, VO = _ns_tokens(nsp)
    docp = f"{VO}:sourceDoc"
    stats = {"files": 0, "graphs": 0, "clusters": 0, "templates": 0,
             "preflight_fail": [], "refused": [], "ns": nsp}
    graphs = {}
    for f in files:
        stats["files"] += 1
        plines, facts, _sk, _rdf = parse_ttl(f.read_text())
        if facts:
            graphs[slug(f.stem)] = (plines, facts)
            stats["graphs"] += 1
    code_re = re.compile(args.code_re) if getattr(args, "code_re", "") \
        else _CODE_RE
    by_code = {}
    for name, (plines, facts) in sorted(graphs.items()):
        for s, code, _lbl in _fuse_codes(facts, code_re):
            by_code.setdefault(code, {}).setdefault(name, s)
    clusters = [(c, list(d.items())[:4]) for c, d in sorted(by_code.items())
                if len(d) >= 2][:args.clusters]
    stats["clusters"] = len(clusters)
    rng = random.Random(f"fuse:{args.seed}")
    for code, members in clusters:
        try:
            plines, cfacts, _labels, subs = _fuse_cluster(
                code, members, graphs, nsp, args.fuse_lines)
        except ValueError as exc:        # prefix-IRI conflict: refuse loudly
            stats["refused"].append(f"fuse-{slug(code)}: {exc}")
            continue
        ctx_f = _shuffled(cfacts, rng)
        ctx = ttl_context(plines, ctx_f, nsp)
        names = [n for n, _s in members]
        sid = f"graph.{args.domain}.fuse-{slug(code)}"
        gid = f"graph/{args.domain}/fuse-{slug(code)}"
        # xdocs: the blended SET question — every document stating {code},
        # COLLECT folds the distinct sourceDoc values in the fixture's
        # repr-sorted order so the gold and the fold agree deterministically
        rec = make_template(
            "nl-to-ir", f"{sid}--xdocs", "XDOCS", [
                {"role": "assistant", "content": ctx},
                {"role": "user", "content": "{phrasing}"},
                {"role": "assistant", "content":
                    f"{IN} {{ {V}:?e {docp} {V}:?d . }} AS {V}:?d.\n"
                    f"COLLECT {V}:?d AS {V}:?docs.\nRETURN {V}:?docs."}],
            {"valid": True, "returned": sorted(set(names), key=repr)})
        rec["id"] = f"{gid}--xdocs"
        rec["comment"] = (f"blended-doc set over clause {code}: "
                          f"{len(members)} sources joined by sameAs")
        rec["variants"] = {"domain": [{"code": code}],
                           "phrasing": XDOC_PHRASINGS}
        if _mint_ok(rec, stats, out_root):
            stats["templates"] += 1
        # xhop: cross the JOIN then read the answer — 2-member clusters
        # (hub == first member, so exactly one sameAs edge: the multi-term
        # RETURN carries the pair [other-subject, other-doc])
        if len(members) == 2:
            rec = make_template(
                "nl-to-ir", f"{sid}--xhop", "XHOP", [
                    {"role": "assistant", "content": ctx},
                    {"role": "user", "content": "{phrasing}"},
                    {"role": "assistant", "content":
                        f"{IN} {{ {subs[0]} {VO}:sameAs {V}:?m ."
                        f" {V}:?m {docp} {V}:?o . }} AS {V}:?m, {V}:?o.\n"
                        f"RETURN {V}:?m, {V}:?o."}],
                {"valid": True, "returned": [subs[1], names[1]]})
            rec["id"] = f"{gid}--xhop"
            rec["comment"] = (f"blend hop through the {code} join: link -> "
                              "source doc (never in one document's view)")
            rec["variants"] = {"domain": [{"code": code}],
                               "phrasing": XHOP_PHRASINGS}
            if _mint_ok(rec, stats, out_root):
                stats["templates"] += 1
        # xabst: cut one join edge per member — the blend must abstain
        ab_e = []
        for k, (sub, n) in enumerate(list(zip(subs, names))[:2]):
            reduced = ttl_context(plines, _drop_fact(
                ctx_f, (sub, docp, f'"{n}"', n)), nsp)
            ab_e.append({"ctx": reduced, "subj": sub,
                         "pred": docp,
                         "slabel": f"clause {code} [{label(sub)}]",
                         "plabel": "source document",
                         "gvar": pick_variant(k, ABSTAIN_GOLDS).format(
                             gap=f"no source-document fact for {sub} "
                                 f"({docp} is what the question "
                                 "needs) in this view")})
        if ab_e:
            ab = make_template(
                "abstain", f"{sid}--xabst", "XABST", [
                    {"role": "assistant", "content": "{domain.ctx}"},
                    {"role": "user", "content":
                     "What is the {domain.plabel} of the {domain.slabel}?"},
                    {"role": "assistant", "content": "{domain.gvar}"}],
                {"not_derivable": True,
                 "program": (f"{IN} {{ {{domain.subj}} {{domain.pred}}"
                             f" {V}:?v . }} AS {V}:?v.\n"
                             f"RETURN {V}:?v.")})
            ab["id"] = f"{gid}--xabst"
            ab["comment"] = (f"blended-corpus abstention: {code} join with "
                             "one member's doc-edge cut (FRAMEWORK P12)")
            ab["variants"] = {"domain": ab_e}
            # abstain gate is preflight() — the derived-aware twin that
            # knows not_derivable; check_record would parse the refusal
            # prose as IR and rightly choke on its punctuation.
            if _mint_ok(ab, stats, out_root,
                        verify=lambda r: preflight(r) == []):
                stats["templates"] += 1
    print(json.dumps(stats, indent=1))
    return 0


def cmd_bench(args):
    """Layer E (2026-12-02): BUILD the execution-graded construction bench
    from the EVAL dataset dir only — the r1 config sampled train rows, a
    yardstick soaked in the data. Every non-abstain row becomes a
    check:'exec' question carrying its ctx + gold program (the runner in
    orchestrator/bench.py executes both against the same closed-world
    fixture — string tricks cannot pass it). GOLD SELF-AUDIT: a gold that
    does not parse+execute to an OBSERVABLE channel is dropped LOUD by
    bucket (a vacuous check is the lenient-axolotl disease in eval
    clothing). abstain rows keep the prose check: their gold is a refusal,
    not a program."""
    src = Path(args.dir)
    if not src.is_dir():
        print(json.dumps({"error": f"no eval dir: {src}"}))
        return 2
    qs, dropped, per_bucket = [], {}, {}
    for f in sorted(src.glob("*.jsonl")):
        tag = f.stem
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        rng = random.Random(f"{args.seed}:{tag}")
        rng.shuffle(rows)
        kept = 0
        for r in rows:
            if kept >= args.per:
                break
            msgs = r.get("messages") or []
            roles = [m.get("role") for m in msgs]
            if roles == ["user", "assistant"]:       # user-shape (D1): unpack
                head, _, request = msgs[0]["content"].rpartition("\n\n")
                if not head.strip() or not request.strip():
                    continue
                ctx, ask, gold = head, request, msgs[1]["content"]
                ctx_shape = "user"
            elif roles == ["assistant", "user", "assistant"]:
                ctx, ask, gold = (m["content"] for m in msgs)
                ctx_shape = "assistant"
            else:
                continue
            # stable ids ride the row since the v3 stamping (F2): the
            # yardstick can be RESAMPLED (per, seed) without breaking
            # McNemar pairing — cross-slice deltas compare the same
            # underlying questions. Unstamped (v1/legacy) rows keep the
            # positional identity they always had.
            q = {"id": str(r.get("id") or f"{tag}-{kept}"),
                 "bucket": tag,
                 "prompt": ask, "ctx": ctx, "ctx_shape": ctx_shape,
                 "max_tokens": 640}
            if tag == "abstain":
                q["check"] = "regex:NOT DERIVABLE"
            else:
                q["check"] = "exec"
                q["gold"] = gold
                try:
                    res = check.Fixture().run(ir.parse(ctx + "\n" + gold))
                    if res["returned"] is None and not res["emitted"] \
                            and not any(res[k] for k in
                                        ("world_add", "world_delete",
                                         "memory_add", "memory_delete")):
                        raise ValueError("vacuous gold")
                except Exception:                    # noqa: BLE001
                    dropped[tag] = dropped.get(tag, 0) + 1
                    continue
            qs.append(q)
            per_bucket[tag] = kept = kept + 1
    out = Path(args.out) if args.out else bench_cfg_path(
        args.domain or Path(args.dir).name.removesuffix("-eval"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "targets": [], "questions": qs, "repeats": 1,
        "max_tokens": 640, "temperature": 0.0,
        "seed": int(args.seed) if str(args.seed).lstrip("-").isdigit() else 7,
    }, indent=1) + "\n")
    print(json.dumps({"path": str(out), "questions": len(qs),
                      "per_bucket": per_bucket, "dropped": dropped},
                     indent=1))
    return 0


def cmd_audit(args):
    scen_root = Path(args.scenarios) if args.scenarios else SCEN_ROOT
    out = Path(args.out) if args.out else (TMP / "audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    by_system, entropy, shapes = {}, [], []
    for path in sorted(scen_root.rglob("*.json")):
        if "derived" in path.parts:
            continue
        try:
            rec = json.loads(path.read_text())
        except Exception:
            continue
        by_system.setdefault(rec["system"], []).append(rec)
        total = 1
        for pool in rec.get("variants", {}).values():
            total *= max(1, len(pool))
        phrases = {messages[1]["content"]
                   for messages, _ in check.expansions(rec)}
        entropy.append({"id": rec["id"], "expansions": total,
                        "distinct_requests": len(phrases),
                        "ratio": round(len(phrases) / max(1, total), 3)})
        shapes.append({"id": rec["id"], "system": rec["system"],
                       "sh": shingles(rec["messages"][-1]["content"])})
    # P28: cross-template near-duplicate scan on final-IR shape
    near = []
    for a, b in itertools.combinations(shapes, 2):
        if a["system"] != b["system"]:
            continue
        score = jaccard(a["sh"], b["sh"])
        if score >= 0.8:
            near.append({"a": a["id"], "b": b["id"], "similarity": round(score, 3)})
    coverage = {k: len(v) for k, v in sorted(by_system.items())}
    derived = {}
    # audit a scenario tree's OWN sibling derived dir when overridden, so
    # test/alternate roots never see the live corpora manifest
    droot = scen_root.parent / "derived" if args.scenarios else DERIVED_ROOT
    if droot.is_dir():
        for path in sorted(droot.rglob("*.json")):
            if path.name == "manifest.json":
                continue
            try:
                rec = json.loads(path.read_text())
            except Exception:
                continue
            derived[rec["system"]] = derived.get(rec["system"], 0) + 1
    report = {
        "templates": sum(coverage.values()),
        "coverage_by_system": coverage,
        "derived_by_system": derived,
        "near_duplicate_pairs": sorted(near, key=lambda n: -n["similarity"])[:20],
        "lowest_phrasing_entropy": sorted(entropy, key=lambda e: e["ratio"])[:10],
        "expansion_totals": sum(e["expansions"] for e in entropy),
    }
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in
                      ("templates", "coverage_by_system", "derived_by_system",
                       "expansion_totals")}, indent=1))
    print(f"full report: {out}", file=sys.stderr)
    return 0


# ── R4: student-side RFT sampling + grading (the recursion half) ──────
#
# Prompts come from derived templates (first+user, gold hidden); the
# served model answers; a completion is KEPT only if the same fleet
# contract that gates every corpus artifact accepts it (check_record /
# NOT-DERIVABLE verdict). Teacher-independent; content-addressed when
# bundled.

import random
import urllib.request


def openai_endpoint(url):
    """One accepted shape for every caller: the bare base, the /v1
    form, or a full /chat/completions endpoint all land on the same
    URL. (The bench-vs-synth convention trap — bench wanted the bare
    base, synth wanted /v1 — dies here and in bench.normalize_url,
    not in the docs.)"""
    u = str(url).strip().rstrip("/")
    if u.endswith("/chat/completions"):
        u = u[: -len("/chat/completions")]
    if not u.endswith("/v1"):
        u += "/v1"
    return u + "/chat/completions"


def http_json(url, payload, timeout=120):
    """Minimal OpenAI-compatible POST (bench.py's seam, no streaming)."""
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def grade_completion(rec, messages, expected, completion):
    """Student-side oracle: build [a,u,a] with the completion as the final
    assistant turn and run the fleet's own record contract over it.
    prose-verdict families (abstain/conflict) are graded on the verdict
    phrase; everything else must satisfy check_record exactly."""
    try:
        trial = messages[:2] + [{"role": "assistant", "content": completion}]
        if rec["system"] == "abstain":
            return ("NOT DERIVABLE" in completion.upper(), "abstain verdict")
        if rec["system"] == "conflict":
            return ("CONFLICT" in completion.upper(), "conflict verdict")
        check.check_record(rec, trial, expected)
        return True, "oracle pass"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:140]}"


def _token_logprobs(choice):
    """WP-4 rung 2: compact one choice's teacher logprobs into a KD-ready
    list of {token, logprob} (+ top-N alternatives when the endpoint
    returns them). None when no logprobs came back. OpenAI chat shape:
    choices[i].logprobs is {"content": [{token, logprob, top_logprobs}]}
    or a bare list — both land here."""
    lp = choice.get("logprobs")
    if isinstance(lp, dict):
        lp = lp.get("content")
    if not lp:
        return None
    out = []
    for t in lp:
        if not isinstance(t, dict):
            continue
        e = {"token": t.get("token"), "logprob": t.get("logprob")}
        top = t.get("top_logprobs")
        if top:
            e["top"] = [[x.get("token"), x.get("logprob")] for x in top]
        out.append(e)
    return out or None


def cmd_sample(args):
    if not args.url:
        print(json.dumps({"error": "sample needs --url <openai-endpoint>"}))
        return 1
    roots = ([Path(args.out)] if args.out else [SCEN_ROOT, DERIVED_ROOT])
    tmp = TMP / "rft"
    tmp.mkdir(parents=True, exist_ok=True)
    # WP-1 PROVENANCE (PLAN-loop-close L1/L2): every completion lands in
    # ONE append-only ledger BEFORE filtering. Rejection is a grade, not a
    # deletion — rejects carry the full completion text (no 1500-char cut)
    # so `synth replay` can rebuild any dataset without calling a model.
    ledger_name = getattr(args, "ledger", "current")
    ledger_path = tmp / f"ledger-{ledger_name}.jsonl"
    ledger_fh = ledger_path.open("a")
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    grammar = None
    if getattr(args, "guided", False):
        # R3 serve-flag, PROVEN 2026-11-27: this engine (vLLM v0.34)
        # silently IGNORES top-level guided_* fields — enforcement lives
        # in response_format structural_tag, grammar must be
        # xgrammar-portable (ir-gbnf build(): root alias + [^...] sets).
        # LOAD WARNING (same day): the first full guided pass wedged
        # EngineCore on Orin (guided costs MINUTES per generation and
        # client timeouts leave orphan server work) — single probes or
        # small --max-tokens only; AS-BUILT §7.
        gmod = _load("ir_gbnf_cli", "ir-gbnf.py")
        grammar = gmod.build()
    # rejects: WHY the oracle disposed no (r1 lesson — yield=0 with an
    # empty by_family taught us nothing; the exception class from
    # grade_completion is the actionable bucket: CompileError/AssertionError/
    # parse-*/verdict-fail/empty-completion)
    stats = {"prompts": 0, "sampled": 0, "kept": 0, "by_family": {},
             "rejects": {}, "rejects_by_system": {}, "errors": []}
    rows_path = tmp / "rft.jsonl"
    rejects_path = tmp / "rejects.jsonl"
    paths = [p for r in roots if r.is_dir()
             for p in sorted(r.rglob("*.json")) if p.name != "manifest.json"]
    # r3 fix: interleave EXPANSIONS round-robin across systems — sorted
    # file order let one alphabetically-first family eat the whole
    # --limit (r1/r2's "yield 0.0" measured ONE family; rejects_by_system
    # exposed it, 315331c). Coverage is structural now, not discovered.
    streams: dict[str, list] = {}
    for path in paths:
        rec = json.loads(path.read_text())
        if args.task and rec["system"] != args.task:
            continue
        for pair in check.expansions(rec):
            streams.setdefault(rec["system"], []).append((rec,) + pair)
    ordered = []
    for i in range(max((len(v) for v in streams.values()), default=0)):
        for sysname in sorted(streams):
            if i < len(streams[sysname]):
                ordered.append(streams[sysname][i])
        if len(ordered) >= args.limit > 0:
            break
    with rows_path.open("w") as fh, rejects_path.open("w") as rj:
        for rec, messages, expected in ordered:
            if stats["prompts"] >= args.limit:
                break
            prompt = messages[:2]
            stats["prompts"] += 1
            body = {"model": args.model, "messages": prompt,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens}
            # WP-2 trace lane: request the teacher's reasoning trace when the
            # endpoint supports it. Passed through as reasoning_effort (the
            # ir-generator.py call_llm convention); the response's
            # reasoning_content/reasoning is captured into the ledger
            # `reasoning` field (cmd_sample already does that). Endpoint-
            # specific — a no-op where the endpoint ignores it.
            if getattr(args, "reasoning_effort", None):
                body["reasoning_effort"] = args.reasoning_effort
            # WP-4 rung 2: KD soft targets — ask the teacher for its
            # per-token logprob distribution (OpenAI/vLLM logprobs).
            if getattr(args, "logprobs", False):
                body["logprobs"] = True
                if getattr(args, "top_logprobs", None):
                    body["top_logprobs"] = args.top_logprobs
            if grammar:
                body["response_format"] = {
                    "type": "structural_tag",
                    "format": {"type": "grammar", "grammar": grammar}}
            else:
                # BATCH GEN (2026-12-04): n=k puts all k samples on ONE
                # round trip — the prefill computes once and is shared
                # across completions (k rows per call, not k calls per
                # row). Guided stays serial: on Orin it costs minutes
                # per generation and n>1 multiplies the orphan-pile
                # hazard (AS-BUILT 7).
                body["n"] = max(1, args.k)
            try:
                resp = http_json(openai_endpoint(args.url), body,
                                 timeout=(600 if grammar
                                          else 120 + 90 * max(0, args.k - 1)))
                comps = [((c.get("message") or {}).get("content")
                          or "").strip()
                         for c in resp.get("choices") or []] or [""]
                # WP-2 lane: keep the teacher's reasoning trace when the
                # endpoint returns one (reasoning_content / reasoning).
                # Empty string otherwise - the field always exists.
                traces = [((c.get("message") or {}).get("reasoning_content")
                           or (c.get("message") or {}).get("reasoning")
                           or "")
                          for c in resp.get("choices") or []]
                # WP-4 rung 2: the teacher's per-token logprobs, compacted
                # — the KD soft-target signal stored per ledger row.
                lp_lists = [_token_logprobs(c)
                            for c in resp.get("choices") or []]
            except Exception as exc:
                stats["errors"].append(str(exc)[:120])
                continue
            prompt_hash = hashlib.sha256(
                json.dumps(prompt, sort_keys=True,
                           ensure_ascii=False).encode()).hexdigest()
            for k_index, completion in enumerate(comps):
                trace = traces[k_index] if k_index < len(traces) else ""
                lp = lp_lists[k_index] if k_index < len(lp_lists) else None
                fam = ("graph-" if "graph" in rec["id"]
                       else "") + rec["system"]
                # WP-1: ledger row for EVERY completion, graded or not,
                # FULL text (no truncation). Written before the keep/
                # reject split below - that split only decides where the
                # row is COPIED, never whether it exists.
                row_id = hashlib.sha256(
                    (prompt_hash + completion).encode()).hexdigest()[:16]
                ok, why = grade_completion(rec, messages, expected,
                                           completion) if completion \
                    else (False, "empty-completion")
                ledger_fh.write(json.dumps({
                    "row_id": row_id,
                    "prompt_hash": prompt_hash,
                    "teacher_model": args.model,
                    "endpoint": args.url,
                    "temperature": args.temperature,
                    "k_index": k_index,
                    "reasoning": trace,
                    "logprobs": lp,
                    "completion": completion,
                    "s": 1 if ok else 0,
                    "why": why,
                    "family": fam,
                    "system": rec["system"],
                    "rec_id": rec["id"],
                    "prompt": prompt,
                    "gold": messages[2]["content"],
                    "cycle_id": ledger_name,
                    "started": started,
                }, ensure_ascii=False) + "\n")
                if not completion:
                    stats["rejects"]["empty-completion"] = \
                        stats["rejects"].get("empty-completion", 0) + 1
                    continue
                stats["sampled"] += 1
                if not ok:
                    key = why.split(":", 1)[0] if ":" in why else why
                    stats["rejects"][key] = \
                        stats["rejects"].get(key, 0) + 1
                    # r2 lesson: the global buckets said "shape ok,
                    # contract dead" but not WHICH contract — per-system
                    # is what aims r3's data lever.
                    bysys = stats["rejects_by_system"].setdefault(
                        rec["system"], {})
                    bysys[key] = bysys.get(key, 0) + 1
                    # the rows BEHIND the counts: (prompt, gold, the
                    # model's own completion, the assert that disposed
                    # it) — consumed by `synth pairs` as DPO fuel and
                    # by human eyes as the family->cause map. WP-1:
                    # FULL completion here (the ledger is the durable
                    # record; this dump stays for the pairs lane).
                    rj.write(json.dumps({
                        "system": rec["system"], "id": rec["id"],
                        "bucket": key, "why": why,
                        "prompt": prompt,
                        "gold": messages[2]["content"],
                        "completion": completion,
                        "row_id": row_id,
                    }, ensure_ascii=False) + "\n")
                    stats["reject_dump"] = str(rejects_path)
                if ok:
                    stats["kept"] += 1
                    stats["by_family"][fam] = \
                        stats["by_family"].get(fam, 0) + 1
                    fh.write(json.dumps({"messages": messages[:2] + [
                        {"role": "assistant", "content": completion}]},
                        ensure_ascii=False) + "\n")
    ledger_fh.close()
    stats["ledger"] = str(ledger_path)
    stats["yield"] = round(stats["kept"] / max(1, stats["sampled"]), 3)
    if args.dataset:
        dest = DATA_ROOT / "datasets" / args.dataset
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / "rft.jsonl"
        out.write_text(rows_path.read_text())
        stats["dataset"] = (f"{args.dataset}@" +
                            hashlib.sha256(out.read_bytes()).hexdigest()[:16])
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    return 0

def cmd_pairs(args):
    """R2-lesson tool: reject dump -> DPO pairs. RFT can't bootstrap at
    zero yield, but a parseable near-miss completion under the SAME
    prompt is exactly a preference negative. Rows land in the expand-
    lane pair shape ({messages: gold, rejected: {messages: bad}}) so
    bin/prepare-domain's preference.jsonl writer consumes them verbatim."""
    src = Path(args.infile) if args.infile else TMP / "rft" / "rejects.jsonl"
    out = Path(args.out) if args.out else TMP / "rft" / "dpo.jsonl"
    keep = set(args.buckets.split(",")) if args.buckets else None
    n, by_sys = 0, {}
    with src.open() as fh, out.open("w") as oh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if keep and r["bucket"] not in keep:
                continue
            oh.write(json.dumps({
                "messages": r["prompt"] + [
                    {"role": "assistant", "content": r["gold"]}],
                "rejected": {"messages": r["prompt"] + [
                    {"role": "assistant", "content": r["completion"]}]},
                "system": r["system"], "why": r["why"],
            }, ensure_ascii=False) + "\n")
            n += 1
            by_sys[r["system"]] = by_sys.get(r["system"], 0) + 1
    print(json.dumps({"pairs": n, "by_system": by_sys, "out": str(out)}))
    return 0


# ── WP-1: the ledger spine — replay + stats ──────────────────────────────
#
# The ledger (tmp/synth/rft/ledger-<name>.jsonl) is the durable record of
# EVERY completion a sampling run produced, passers and rejects alike, with
# full text and the grade. `replay` rebuilds a dataset from it with ZERO
# model calls (the L2 guarantee); `ledger-stats` is the durable yield
# report that survives the session.

def _ledger_path(name):
    p = Path(name)
    return p if p.is_absolute() or p.exists() else TMP / "rft" / f"ledger-{name}.jsonl"


def _ledger_rows(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def cmd_replay(args):
    """WP-1 replay: ledger rows -> dataset file, no model, no spend.
    The dataset shape matches what the sampling lane wrote:
      s=1 rows -> {"messages": [system, user, assistant]} (SFT fuel)
      s=0 rows -> {"messages": [system, user, assistant=gold],
                   "rejected": {"messages": [system, user, assistant=bad]}}
    The trace flag (WP-2) prepends the teacher's reasoning to the
    assistant turn for s=1 rows."""
    path = _ledger_path(args.ledger)
    if not path.exists():
        print(json.dumps({"error": f"ledger not found: {path}"}))
        return 1
    rows = _ledger_rows(path)
    kept = rejected = 0
    out_rows = []
    for r in rows:
        if args.s is not None and r["s"] != args.s:
            continue
        if args.family and not r.get("family", "").startswith(args.family):
            continue
        if r["s"] == 1:
            content = r["completion"]
            if args.trace and r.get("reasoning"):
                content = r["reasoning"] + "\n\n" + content
            out_rows.append({"messages": r["prompt"] + [
                {"role": "assistant", "content": content}]})
            kept += 1
        else:
            out_rows.append({
                "messages": r["prompt"] + [
                    {"role": "assistant", "content": r["gold"]}],
                "rejected": {"messages": r["prompt"] + [
                    {"role": "assistant", "content": r["completion"]}]},
            })
            rejected += 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(
        json.dumps(x, ensure_ascii=False) + "\n" for x in out_rows))
    receipt = {"out": str(out), "rows": len(out_rows),
               "kept": kept, "rejected": rejected,
               "sha256": hashlib.sha256(out.read_bytes()).hexdigest()[:16],
               "ledger": str(path)}
    print(json.dumps(receipt, indent=1, ensure_ascii=False))
    return 0


def cmd_ledger_stats(args):
    """WP-1 durable yield report: per-family pass/reject counts, per-bucket
    reject causes, and the trace-coverage share. Reads the ledger only —
    no model, no oracle (the grades are already in the rows)."""
    path = _ledger_path(args.ledger)
    if not path.exists():
        print(json.dumps({"error": f"ledger not found: {path}"}))
        return 1
    rows = _ledger_rows(path)
    if args.family:
        rows = [r for r in rows
                if r.get("family", "").startswith(args.family)]
    by_family = {}
    by_bucket = {}
    traced = 0
    for r in rows:
        fam = r.get("family", "?")
        slot = by_family.setdefault(fam, {"total": 0, "pass": 0, "reject": 0})
        slot["total"] += 1
        if r["s"] == 1:
            slot["pass"] += 1
        else:
            slot["reject"] += 1
            key = (r.get("why") or "?").split(":", 1)[0]
            by_bucket[key] = by_bucket.get(key, 0) + 1
        if r.get("reasoning"):
            traced += 1
    total = len(rows)
    passed = sum(1 for r in rows if r["s"] == 1)
    report = {
        "ledger": str(path),
        "rows": total,
        "pass": passed,
        "reject": total - passed,
        "yield": round(passed / total, 3) if total else 0.0,
        "trace_coverage": round(traced / total, 3) if total else 0.0,
        "by_family": by_family,
        "reject_buckets": dict(sorted(by_bucket.items(),
                                      key=lambda kv: -kv[1])),
    }
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0


# ── P1 (regime plan): distributional corpus QA ─────────────────────────
#
# Row oracles gate CORRECTNESS; audit measures what the corpus TEACHES:
# per-family shape, style classes the IR parser rejects (the em-dash
# bleed was found via model failure — this finds it at build), near-dup
# rate, and holdout->train TEMPLATE leakage (SPEC 13am splits by row
# content; templated families leak siblings, so holdout NLL partially
# measures memorization — this quantifies it for the split-law v2 call).

STYLE_CLASSES = {          # prose-bleed fingerprints: chars NO legal IR
    "dash": "\u2014\u2013",   # program contains. (paren/square were
    "curly": "\u2018\u2019\u201c\u201d",  # dropped: IR has legal list
}                          # literals — presence-based = false positives
# Program-hood is a STRUCTURAL property, not a vocabulary one: the
# old anywhere-keyword regex classified a PROSE gold that QUOTES
# "MATCH"/"TYPE" as a program row — so diagnosis-style golds (which
# legitimately cite IR keywords inside English sentences) had their
# legal em-dashes counted in hazards_in_program_rows (the D4 quirk,
# r3-profile: 2,044). A row is program iff its FIRST statement line
# is IR syntax (keyword statement, prefixed-name statement, or a
# PREFIX IRI declaration) — measured on all 25,243 r3 rows, this is
# family-exactly-separating (every family 0.00 or 1.00), so the
# classifier never silently re-shapes a kind.
PROGRAM_STATEMENT = re.compile(
    r"(?:^(?:PREFIX|WORLD|MEMORY|READ|BIND|WRITE|MATCH|RETURN|EMIT"
    r"|DEFINE|DELETE|TYPE)\b"
    r"|^\w+:[\w?]+[\s.=<{]"
    r"|^\w+:\s*<https?://)")


def _norm(text: str) -> str:
    return " ".join(text.split())


HOLDOUT_MODULO = 50   # mirrors bin/prepare-domain's named constant:
                      # editing the ratio is a law bump + rebase
                      # (c3d7027), never a quiet edit on one side


def _is_holdout(line: str) -> bool:
    """Mirror of bin/prepare-domain's holdout law (v2 template default;
    QTRAIN_HOLDOUT_LAW=gold selects gold-key bucketing — the mirror
    test pins agreement under BOTH laws, on rows chosen so the laws
    DISAGREE; if the law moves there and not here, it fails loud).
    USER-SHAPE rows (r4: ctx fused into the first user turn) key on
    the ctx part: a row's packaging must never move its bucket."""
    value = os.environ.get("QTRAIN_HOLDOUT_LAW", "template").strip().lower()
    if value not in ("template", "gold"):
        raise SystemExit(f"QTRAIN_HOLDOUT_LAW={value!r} is not a law; "
                         "use one of: template, gold")
    try:
        msgs = json.loads(line).get("messages") or []
    except Exception:
        msgs = []
    norm = lambda t: " ".join((t or "").split())
    key = ""
    if value == "gold":
        key = next((norm(m.get("content")) for m in reversed(msgs)
                    if m.get("role") == "assistant"), "")
    if not key:
        key = norm(msgs[0].get("content")) if msgs else ""
        if (msgs and msgs[0].get("role") == "user" and len(msgs) == 2
                and "\n\n" in (msgs[0].get("content") or "")):
            key = norm(msgs[0]["content"].rpartition("\n\n")[0])
    key = key or line.strip()
    return (int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
            % HOLDOUT_MODULO == 0)


def _fam(fams: dict, name: str) -> dict:
    return fams.setdefault(name, {
        "rows": 0, "gold_lens": [], "uniq": set(), "prog": 0,
        "style": {c: 0 for c in STYLE_CLASSES},
        "style_prose": {c: 0 for c in STYLE_CLASSES},
        "train_templates": set(), "hold_templates": [],
        "train_golds": set(), "hold_golds": []})


def _observe(st: dict, gold: str, tmpl: str, held: bool) -> None:
    st["rows"] += 1
    st["gold_lens"].append(len(gold))
    st["uniq"].add(_norm(gold))
    is_prog = bool(PROGRAM_STATEMENT.match(gold.lstrip()))
    st["prog"] += int(is_prog)
    for cls, chars in STYLE_CLASSES.items():
        if any(c in gold for c in chars):
            (st["style"] if is_prog else st["style_prose"])[cls] += 1
    if held:
        st["hold_templates"].append(tmpl)
        st["hold_golds"].append(_norm(gold))
    else:
        st["train_templates"].add(tmpl)
        st["train_golds"].add(_norm(gold))


def cmd_profile(args):
    fams: dict[str, dict] = {}
    if args.path:                        # jsonl datasets (prepared rows)
        p = Path(args.path)
        files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
        for f in files:
            famname = (args.family or f.stem if f.parent == p
                       else args.family or f.parent.name)
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                msgs = row.get("messages") or row.get("chosen") or []
                gold = next((m["content"] for m in reversed(msgs)
                             if m["role"] == "assistant"), "")
                tmpl = (hashlib.sha256(_norm(msgs[0]["content"]).encode())
                        .hexdigest()[:12] if msgs else "?")
                _observe(_fam(fams, famname), gold, tmpl, _is_holdout(line))
    else:                                # scenario trees (rec + gold turn)
        roots = [Path(args.scenarios)] if args.scenarios \
            else [SCEN_ROOT, DERIVED_ROOT]
        for r in roots:
            if not r.is_dir():
                continue
            for path in sorted(r.rglob("*.json")):
                if path.name == "manifest.json":
                    continue
                rec = json.loads(path.read_text())
                if args.family and rec["system"] != args.family:
                    continue
                _observe(_fam(fams, rec["system"]),
                         rec["messages"][2]["content"],
                         rec["id"].split("/")[0], False)
    report = {}
    for name, st in fams.items():
        lens = sorted(st["gold_lens"]) or [0]
        out = {
            "rows": st["rows"],
            "kind": "program" if st["prog"] * 2 >= st["rows"] else "prose",
            "gold_len_p50": lens[len(lens) // 2],
            "uniq_gold_ratio": round(len(st["uniq"]) / max(1, st["rows"]), 3),
            "hazards_in_program_rows": st["style"],
            "hazards_in_prose_rows": st["style_prose"],
        }
        if st["hold_templates"]:
            leaked = sum(1 for t in st["hold_templates"]
                         if t in st["train_templates"])
            out["holdout_rows"] = len(st["hold_templates"])
            out["holdout_template_leak"] = round(
                leaked / len(st["hold_templates"]), 3)
            # v2's ceiling, measured (pair-3 6909eb: template leak 0.0 but
            # 53% of holdout GOLD STRINGS verbatim in train — formulaic
            # families memorize one level above the template split)
            gleak = sum(1 for g in st["hold_golds"]
                        if g and g in st["train_golds"])
            out["holdout_gold_leak"] = round(
                gleak / max(1, len(st["hold_golds"])), 3)
        report[name] = out
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0


# ── verify: the whole deterministic chain as one command ──────────────

def cmd_verify(args):
    """Replay the corpus chain (derive → abstain → graph×2 → equiv →
    conflict → bundle → prepare-domain), parse the census, and write a
    persistent state receipt next to the corpus — turning tonight's
    shell ritual into ONE command with regression exits.

    Exits: 0 = census >= --min-clean floor; 3 = BELOW FLOOR (the gate
    is a machine, not a habit); 4 = chain step failed (named). An id
    CHANGES nothing's validity but is reported LOUD against the prior
    receipt — corpus ids move deliberately, and now the drift itself
    moves loudly. --fast skips generation steps (re-bundle + census
    only) for iterating on writers."""
    import subprocess
    domain = args.domain
    synth_py = str(Path(__file__).resolve())
    ex = str(sys.executable)
    ex = str(Path(ex).resolve()) if Path(ex).is_file() else ex
    examples = DATA_ROOT / "generate" / "examples"
    steps = [("derive", ["derive", "--per-code", "4"]),
             ("abstain", ["abstain", "--per-code", "2"]),
             ("graph", ["graph", str(examples / "site-register.ttl"),
                        "--domain", "construction"]),
             ("graph", ["graph", str(examples / "jobsite-register.ttl"),
                        "--domain", "jobsite"]),
             ("equiv", ["equiv", "--max-pairs", "240"]),
             ("conflict", ["conflict", str(examples / "site-register.ttl"),
                           str(examples / "site-register-rev2.ttl")])]
    if not args.fast:
        for name, cmd in steps:
            r = subprocess.run([ex, synth_py] + cmd,
                               capture_output=True, text=True)
            if r.returncode:
                print(json.dumps({"ok": False, "failed_step": name,
                                  "stderr": r.stderr[-300:]}))
                return 4

    bargs = [ex, synth_py, "bundle", "--domain", domain]
    if args.dpo:
        bargs += ["--dpo", args.dpo]
    rb = subprocess.run(bargs, capture_output=True, text=True)
    if rb.returncode:
        print(json.dumps({"ok": False, "failed_step": "bundle",
                          "stderr": rb.stderr[-300:]}))
        return 4
    bundle = json.loads(rb.stdout)

    rp = subprocess.run([ex, str(ROOT / "bin" / "prepare-domain"), domain],
                        capture_output=True, text=True)
    if rp.returncode:
        print(json.dumps({"ok": False, "failed_step": "prepare-domain",
                          "stderr": rp.stderr[-300:]}))
        return 4
    held = clean = train = 0
    families = {}
    for line in (rp.stdout + rp.stderr).splitlines():
        m = re.search(r"\((\d+) train \+ (\d+) holdout", line)
        if m:
            train, held = int(m.group(1)), int(m.group(2))
        m = re.match(r"\s+(\S+): (\d+) held, (\d+) gold-clean", line)
        if m:
            families[m.group(1)] = [int(m.group(2)), int(m.group(3))]
            clean += int(m.group(3))
    pct = round(clean / max(1, held), 3)

    receipt_path = PROVENANCE_ROOT / domain / "verify.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    prev = {}
    if receipt_path.is_file():
        try:
            prev = json.loads(receipt_path.read_text())
        except ValueError:
            prev = {}
    id_moved = prev.get("dataset") and prev["dataset"] != bundle["dataset"]
    receipt = {"dataset": bundle["dataset"], "train_rows": train,
               "held_rows": held, "gold_clean_rows": clean,
               "gold_clean_pct": pct, "families": families,
               "rows_total": bundle["rows"],
               "gold_rejects": bundle["gold_rejects"]}
    receipt_path.write_text(json.dumps(receipt, indent=1, sort_keys=True)
                            + "\n")
    if id_moved:
        print(f"verify: IDS MOVED {prev['dataset']} -> "
              f"{bundle['dataset']} — deliberate? declare it in REGIMES",
              file=sys.stderr)
    ok = pct >= args.min_clean and not bundle["gold_rejects"]
    receipt["ok"] = ok
    receipt_path.write_text(json.dumps(receipt, indent=1, sort_keys=True)
                            + "\n")
    print(json.dumps(receipt, indent=1, sort_keys=True))
    return 0 if ok else 3


# ── R5: data-mixing regression (grid primitive) ───────────────────────

def cmd_mix(args):
    """Weighted merge of PREPARED domain files (run bin/prepare-domain on
    each source first) into a reproducible, seeded, content-addressed
    dataset — the mixing-law experiment primitive (REGIMES R5)."""
    spec = []
    for part in args.sources.split(","):
        name, _, w = part.partition(":")
        spec.append((name.strip(), float(w) if w else 1.0))
    total = sum(w for _n, w in spec) or 1
    rng = random.Random(args.seed)
    pools = {}
    for name, _w in spec:
        src = ROOT / "tmp" / f"{name}.jsonl"
        if not src.is_file():
            print(json.dumps({"error": f"no prepared file {src} — run "
                                       f"bin/prepare-domain {name} first"}))
            return 1
        pools[name] = [l for l in src.read_text().splitlines() if l.strip()]
    rows = []
    for name, w in spec:
        take = int(round(args.rows * w / total))
        pool = pools[name]
        if not pool:
            continue
        if take <= len(pool):
            idx = rng.sample(range(len(pool)), take)
            rows.extend(pool[i] for i in idx)
        else:
            rows.extend(pool[rng.randrange(len(pool))] for _ in range(take))
    rng.shuffle(rows)
    rows = rows[:args.rows]
    dest = DATA_ROOT / "datasets" / args.name
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "mix.jsonl"
    out.write_text("".join(l + "\n" for l in rows))
    manifest = {"mix": f"{args.name}@{hashlib.sha256(out.read_bytes()).hexdigest()[:16]}",
                "seed": args.seed, "rows": len(rows),
                "weights": {n: round(w / total, 4) for n, w in spec},
                "sources": {n: hashlib.sha256(
                    (ROOT / "tmp" / f"{n}.jsonl").read_bytes()).hexdigest()[:16]
                    for n, _ in spec}}
    (dest / "mix.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))
    return 0


# ── R6/R7/P5/P19 close-out: gbnf, grade, gaps, merge, equiv, conflict ─
#
# All deterministic, all oracle-decided: gbnf emits the R3 grammar (via
# src/ir-gbnf.py, property-tested there); grade is the fleet contract as
# an offline RLVR reward function (R7 harness); gaps turns bench failures
# into targeted synthesis proposals (P7/R10); merge wraps
# postproc/merge_loras.py (R6); equiv and conflict mine two new families
# (P5 equivalence pairs, P19 dual-source contradictions) whose verdicts
# are COMPUTED by the fixture executor, never typed.

def cmd_gbnf(args):
    g = _load("ir_gbnf_cli", "ir-gbnf.py")
    text = g.build(args.root)
    refs = g.check_refs(text)
    res = {"root": args.root, "rules": text.count("::="),
           "undefined_refs": refs, "grammar": text}
    if args.out:
        Path(args.out).write_text(text)
        res["out"] = args.out
        res.pop("grammar", None)
    print(json.dumps(res, ensure_ascii=False))
    return 0


def _grade_index(roots):
    """(first, user) -> (record, expanded messages, expected): the prompt
    space students are asked in — the curated scenario tree (gold
    programs) AND the derived tree (mutants/verdicts), so any completion
    anywhere in the loop grades against the fleet's own record contract."""
    index = {}
    for root in roots:
        if not Path(root).is_dir():
            continue
        for path in sorted(Path(root).rglob("*.json")):
            if path.name == "manifest.json":
                continue
            try:
                rec = json.loads(path.read_text())
            except Exception:
                continue
            if rec.get("system") not in ("nl-to-ir", "valid-program",
                                         "program-transform", "semantic-edit",
                                         "program-completion", "repair",
                                         "invalid-program", "abstain",
                                         "conflict", "equivalence"):
                continue
            for messages, expected in check.expansions(rec):
                index.setdefault((messages[0]["content"],
                                  messages[1]["content"]),
                                 (rec, messages, expected))
    return index


def cmd_grade(args):
    """R7 harness: offline grade of {messages} jsonl rows — the exact
    (prompt -> s in {0,1}) reward pairs a GRPO loop reuses, without any
    model weights."""
    roots = [Path(args.derived)] if args.derived else [SCEN_ROOT, DERIVED_ROOT]
    index = _grade_index(roots)
    rows = [l for l in Path(args.path).read_text().splitlines() if l.strip()]
    graded = kept = unmatched = 0
    out_rows = []
    for line in rows:
        row = json.loads(line)
        msgs = row["messages"]
        key = (msgs[0]["content"], msgs[1]["content"])
        hit = index.get(key)
        if hit is None:
            unmatched += 1
            out_rows.append({**row, "s": 0, "why": "unmatched prompt"})
            continue
        rec, exp_msgs, expected = hit
        ok, why = grade_completion(rec, exp_msgs, expected, msgs[-1]["content"])
        graded += 1
        kept += ok
        out_rows.append({**row, "s": 1 if ok else 0, "why": why})
    if args.out:
        Path(args.out).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows))
    print(json.dumps({"graded": graded, "kept": kept, "unmatched": unmatched,
                      "yield": round(kept / max(1, graded), 3),
                      "out": args.out}, indent=1))
    return 0


GAP_COMMANDS = {
    "ir-translate": ["synth derive --systems nl-to-ir",
                     "synth graph <ttl> --domain <d>"],
    "ir-diagnose": ["synth derive --codes E1_DUP_PREFIX,E1_DUP_TYPE,"
                    "E1_DUP_CAPABILITY,E1_DUP_EVENT,E1_DUP_PLAN,"
                    "E1_DUP_PROJECTION,E7_EFFECT_IN_PROJECTION"],
    "ir-repair": ["synth derive --codes E2_UNBOUND,E3_REDEFINE,"
                  "E3_USE_BEFORE_DEF,E5_CARD_MISMATCH,E6_UNREACHABLE,"
                  "E6_PARALLEL_ARITY,E6_BAD_TIMEOUT,E7_IMMUTABLE_SCOPE"],
    "abstain": ["synth abstain --per-code 3", "synth graph <ttl> --domain <d>"],
    "json-guard": ["bin/expand <domain>  # format-fixture floors (P8)"],
    "ir-emit": ["synth derive --codes E7_EFFECT_IN_PROJECTION,E1_DUP_EVENT"],
}


def cmd_gaps(args):
    """P7/R10: failed bench questions -> targeted synthesis proposals
    (the loop's propose step). Input: `qtrain bench --json` output —
    the REAL row shape (a list of {q, pass, model, ...}) or an older
    {"rows": [...]} wrapper; "—" (none-check) rows are report-only,
    never gaps."""
    data = json.loads(Path(args.bench).read_text())
    rows = data if isinstance(data, list) else data.get("rows", [])

    def failed(r):
        v = r.get("pass", r.get("passed"))
        if isinstance(v, bool):
            return not v
        return v in ("FAIL", "?")          # "—" excluded by design

    failing = [r for r in rows if failed(r)]
    gaps = {}
    for r in failing:
        q = r.get("q") or r.get("question", "?")
        g = gaps.setdefault(q, {"question": q, "models": [],
                                "commands": GAP_COMMANDS.get(q, [
                                    "synth derive",
                                    "bin/ir-scenarios  # manual curriculum"])})
        g["models"].append(r.get("model", "?"))
    print(json.dumps({"failing": len(failing), "rows": len(rows),
                      "gaps": list(gaps.values())}, indent=1,
                     ensure_ascii=False))
    return 0


def cmd_merge(args):
    """R6: mergekit config generation (postproc/merge_loras.py)."""
    spec = importlib.util.spec_from_file_location(
        "merge_loras", ROOT / "postproc" / "merge_loras.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    adapters = [a.strip() for a in args.adapters.split(",") if a.strip()]
    cfg = m.gen_merge_config(args.base, adapters, args.method, args.density,
                             out_path=(args.out if args.out != "-"
                                       else "./merged"))
    if args.out and args.out != "-":
        Path(args.out).write_text(json.dumps(cfg, indent=1) + "\n")
        print(json.dumps({"out": args.out, "adapters": len(adapters),
                          "method": args.method, "density": args.density}))
    else:
        print(json.dumps(cfg, indent=1))
    return 0


def _run_program(ctx_text, program):
    """Execution delta of a program under a context, or None when the
    fixture cannot decide deterministically (same honesty law)."""
    doc, rep = validate(ctx_text)
    if rep is None or not rep["valid"] or rep["warnings"]:
        return None
    try:
        combined = check.document(check.context_nodes(doc)
                                  + ir.parse(program)["body"])
        delta = check.Fixture().run(combined)
    except Exception:
        return None
    return {k: (sorted(v, key=repr) if isinstance(v, list) else v)
            for k, v in delta.items()}


def _ans(delta):
    """Human-readable answer clause for equivalence reasons: the
    fixture's own RETURN (never invented), so reasons carry the
    computed answer and become pair-unique for free."""
    v = (delta or {}).get("returned")
    if isinstance(v, (list, tuple)):
        v = ", ".join(str(x) for x in v)
    return str(v or "(no rows)")[:44]


def _preflight_equivalence(rec):
    try:
        for messages, _expected in check.expansions(rec):
            check.check_record(rec, messages, {"valid": True})
        return True
    except Exception:
        return False


# Gold-diversity pools (r4/D3). LAW: the abstain family shipped with
# exactly ONE distinct gold across 120 rows (bundle census) — a policy
# sentence worn as a catchphrase. These entries carry the FULL gold:
# every one starts with "NOT DERIVABLE" (preflight asserts it), names
# the specific gap via {gap}, and NEVER states the removed VALUE — a
# refusal that recites the answer it refuses teaches the wrong law.
# Dash-free: these golds also withdraw the em-dash training signal
# from the verdict families (the program-row bleed fingerprint).
ABSTAIN_GOLDS = [
    "NOT DERIVABLE: {gap}. Name the gap; invent nothing.",
    "NOT DERIVABLE. {gap}; answering anyway would mean inventing a "
    "fact, and invented facts are worse than silence.",
    "NOT DERIVABLE from this graph: {gap}. Say what is missing instead "
    "of guessing.",
    "NOT DERIVABLE. I can only answer from the supplied graph, and "
    "{gap}. The honest move is to stop and name the hole.",
    "NOT DERIVABLE: {gap}. Guessing a value would fabricate data the "
    "reader is relying on me not to invent.",
    "NOT DERIVABLE. {gap}, so the correct answer is the refusal plus "
    "the missing piece, named plainly.",
    "NOT DERIVABLE: {gap}. A grounded answer requires exactly that "
    "statement, and it is not here.",
    "NOT DERIVABLE. {gap}; I will not answer with a fact the graph "
    "does not carry.",
]
QA_USER_SHAPE_SYSTEMS = ("abstain", "conflict", "equivalence",
                         "invalid-program", "repair")
USER_SHAPE_EVERY = 3   # every third row of a verdict/QA family ships
                       # in user-shape (ctx fused into the user turn)


def pick_variant(i, pool):
    return pool[i % len(pool)]


def to_user_shape(messages):
    """r4/D1 format-robustness: the same row with the preamble fused
    into the USER turn. The bleed was gated on MESSAGE FORM (a bare
    user ctx makes the model speak AS the ctx, IR tokens and all) —
    the corpus fix is rows that teach ctx arriving from OUTSIDE, in
    the turn where it actually arrives in the failing bench case.
    Applied to verdict/QA systems at bundle time; content is never
    rewritten, only repackaged, so gold-verification still holds."""
    first, user, last = (m["content"] for m in messages)
    return [{"role": "user", "content": first + "\n\n" + user},
            {"role": "assistant", "content": last}]


EQUIV_PHRASINGS = [
    "Are these programs equivalent? Answer with the verdict.",
    "Compare A and B on this scenario: EQUIVALENT or DIFFERENT?",
    "Do A and B behave identically? Give the verdict.",
]


def cmd_equiv(args):
    """P5 equivalence mining: uniform variable renames (must be
    EQUIVALENT) and targeted BIND/EMIT deletions (must be DIFFERENT) over
    derived programs; the fixture executor computes the verdict by
    comparing execution deltas. Undecidable pairs are dropped."""
    root = Path(args.out) if args.out else DERIVED_ROOT
    index = {}
    for path in sorted(root.rglob("*.json")):
        if path.name == "manifest.json":
            continue
        try:
            rec = json.loads(path.read_text())
        except Exception:
            continue
        if rec["system"] != "nl-to-ir":
            continue
        for messages, expected in check.expansions(rec):
            ctx, _user, program = (m["content"] for m in messages)
            if not expected.get("valid", True) or "returned" not in expected:
                continue
            index.setdefault((rec["id"], ctx, program), True)
    stats = {"sources": len(index), "pairs": 0, "equivalent": 0,
             "different": 0, "undecidable": 0, "templates": 0}
    by_v = {"EQUIVALENT": [], "DIFFERENT": []}
    half = max(1, args.max_pairs // 2)
    for sid, ctx, a in sorted(index):
        # balanced fill (r4): the old break counted BOTH pools against
        # max_pairs, and renames were tried first — so a healthy run
        # of EQUIVALENT candidates starved DIFFERENT out of existence
        # (r3 shipped ZERO different-verdict rows in the bundle).
        if len(by_v["EQUIVALENT"]) >= half and len(by_v["DIFFERENT"]) >= half:
            break
        da = _run_program(ctx, a)
        if da is None:
            stats["undecidable"] += 1
            continue
        # EQUIVALENT candidate: uniform rename of every variable
        vars_ = sorted({m.group(1) for m in re.finditer(r"my:\?(\w+)", a)},
                       key=len, reverse=True)
        if vars_ and len(by_v["EQUIVALENT"]) < half:
            b = a
            for i, v in enumerate(vars_):
                b = re.sub(rf"my:\?{re.escape(v)}\b", f"my:?r{i}", b)
            db = _run_program(ctx, b)
            stats["pairs"] += 1
            if db is not None and da == db:
                stats["equivalent"] += 1
                by_v["EQUIVALENT"].append({
                    "ctx": ctx, "a": a, "b": b,
                    # reason per pair, not a constant: naming the
                    # renamed variables AND the first bound fact makes
                    # the gold slot-unique per source program
                    "reason": "renaming " + ", ".join(
                        "?" + v for v in vars_[:4])
                    + " changes nothing: A and B read the same WORLD, "
                    + (re.search(r"READ WORLD (\S+) (\S+)", a).group(0)
                       [11:] if re.search(r"READ WORLD (\S+) (\S+)", a)
                       else "same facts")
                    + ", same writes, same answer: " + _ans(da)})
        # DIFFERENT candidate, substitution flavor (r4): on ONE-read
        # programs every line-deletion breaks the binding (r3 census:
        # 143/143 undecidable, ZERO different rows shipped). Swapping
        # a READ's predicate for ANOTHER fact the same subject carries
        # keeps both programs executable and the delta HONESTLY
        # different — the fixture verifies, never the author.
        if len(by_v["DIFFERENT"]) < half:
            facts = re.findall(r"(my:\S+)\s+(ai:\S+)\s+(\S+)", ctx)
            for rd in re.findall(r"^READ WORLD (\S+) (\S+) my:\?(\w+) \. "
                                 r"\S+\.$", a, re.M):
                s, p, v = rd
                for s2, p2, o2 in facts:
                    if s2 != s or p2 == p:
                        continue
                    b2 = a.replace(f"READ WORLD {s} {p} my:?{v}",
                                   f"READ WORLD {s2} {p2} my:?{v}", 1)
                    dc2 = _run_program(ctx, b2)
                    stats["pairs"] += 1
                    if dc2 is not None and da != dc2:
                        stats["different"] += 1
                        by_v["DIFFERENT"].append({
                            "ctx": ctx, "a": a, "b": b2,
                            "reason": "A projects " + p + " of " + s
                                      + " and answers " + _ans(da)
                                      + "; B projects " + p2 + " and "
                                        "answers " + _ans(dc2)})
                        break
                else:
                    continue
                break
        # DIFFERENT candidate: delete a BIND/EMIT/READ line that is
        # OBSERVABLE in the delta — each drop is tried until one changes
        # the outcome (drops that break binding are undecidable, skipped)
        lines = a.split("\n")
        for k, l in enumerate(lines):
            if len(by_v["DIFFERENT"]) >= half:
                break
            if not re.match(r"\s*(BIND|EMIT|READ)\b", l):
                continue
            c = "\n".join(x for i, x in enumerate(lines) if i != k)
            dc = _run_program(ctx, c)
            stats["pairs"] += 1
            if dc is None:
                stats["undecidable"] += 1
                continue
            if da != dc:
                stats["different"] += 1
                keys = "; ".join(key for key in da
                                 if da.get(key) != dc.get(key))[:80]
                by_v["DIFFERENT"].append({
                    "ctx": ctx, "a": a, "b": c,
                    # reason per pair: the deleted statement is visible
                    # in A's text, so the gold teaches WHAT made them
                    # diverge, not just THAT they did
                    "reason": "A carries " + l.strip()[:70]
                              + " which B drops: A answers "
                                + _ans(da) + ", B answers " + _ans(dc)
                                + " (deltas differ on " + keys + ")"})
                break
    for verdict, pool in sorted(by_v.items()):
        if not pool:
            continue
        rec = make_template("equivalence", f"equiv.{verdict.lower()}",
                            verdict, [
            {"role": "assistant",
             "content": "{domain.ctx}\n\n# PROGRAM A\n{domain.a}\n\n"
                        "# PROGRAM B\n{domain.b}"},
            {"role": "user", "content": "{phrasing}"},
            {"role": "assistant",
             "content": "# VERDICT: " + verdict + "\n# BECAUSE: "
                        "{domain.reason}"},
        ], {"verdict": verdict, "valid": True})
        rec["id"] = f"equiv/{verdict.lower()}"
        rec["variants"] = {"domain": pool, "phrasing": EQUIV_PHRASINGS}
        if _preflight_equivalence(rec):
            write_template(rec, root)
            stats["templates"] += 1
    print(json.dumps(stats, indent=1))
    return 0


def cmd_conflict(args):
    """P19 contradiction mining: same (subject, predicate) asserted with
    different objects across two sources -> CONFLICT rows naming both
    values and citing the files. Trains refuse-to-pick-silently — the
    retrieval-serving failure mode where two sources disagree."""
    nsp = load_ns(args, getattr(args, "domain", "") or "")
    base = Path(args.ttl).read_text()
    alt = Path(args.other).read_text()
    bp, bf, _bs, _br = parse_ttl(base)
    _ap, af, _as_, _ar = parse_ttl(alt)
    apairs = {}
    for s, p, o, _n in af:
        apairs.setdefault((s, p), []).append(o)
    entries = []
    for s, p, o, _n in bf:
        for o2 in apairs.get((s, p), []):
            if o2 != o:
                merged = [t for t in bf if (t[0], t[1]) != (s, p)]
                entries.append({
                    "s": s, "p": p, "v1": o, "v2": o2,
                    "label": label(s), "plabel": label(p),
                    "src1": Path(args.ttl).name,
                    "src2": Path(args.other).name,
                    "ctx": ttl_context(bp, merged + [(s, p, o, None),
                                                     (s, p, o2, None)],
                                       nsp)})
    root = Path(args.out) if args.out else DERIVED_ROOT
    written = False
    gate_fail = []
    if entries:
        rec = make_template("conflict", "conflict.sources", "CONFLICT", [
            {"role": "assistant", "content": "{domain.ctx}"},
            {"role": "user", "content": "{phrasing}"},
            {"role": "assistant",
             "content": "CONFLICT — {domain.label} has two asserted "
                        "{domain.plabel} values across sources "
                        "({domain.src1}: {domain.v1} | {domain.src2}: "
                        "{domain.v2}). Report both, citing sources; do not "
                        "pick silently."},
        ], {"conflict": True, "valid": True})
        rec["id"] = "conflict/sources"
        rec["variants"] = {"domain": entries, "phrasing": [
            "What is the {domain.plabel} of the {domain.label}?",
            "Read the {domain.label}'s {domain.plabel} from the graph."]}
        ok = True
        for messages, _expected in check.expansions(rec):
            _d, rep = validate(messages[0]["content"])
            if rep is None or not rep["valid"] or rep["warnings"]:
                ok = False
        # reader gate on the ctx bytes (the gold is prose; the ctx is the
        # IR this lane mints) — one sample proves the shape
        if ok:
            gs = {}
            if not _iq_gate(entries[0]["ctx"], "", "conflict/sources", gs):
                ok = False
                gate_fail = gs.get("gate_fail", [])
        if ok:
            write_template(rec, root)
            written = True
    print(json.dumps({"conflicts": len(entries), "written": written,
                      **({"gate_fail": gate_fail} if gate_fail else {})},
                     indent=1))
    return 0


import re


def _emoji(text):
    return "".join(c for c in text if ord(c) > 0x2190)


def _sample_rows(path: Path, limit: int):
    rows = []
    for f in sorted(path.rglob("*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                rows.append(line)
    if len(rows) > limit:
        rows = rows[::max(1, len(rows) // limit)][:limit]   # deterministic
    return [json.loads(l) for l in rows]


def cmd_contrasts(args):
    """R14 contrast-set factory (ORACLES.md §2): labeled (doing X, not
    doing X) pairs — the fuel for steering/ablation/interference probes.
    Sources: bench-grmamar checks over any dataset, plus synth's own
    artifacts (ir-valid from dpo pairs, abstain from refusal rows)."""
    from orchestrator import bench as _b
    out_dir = TMP / "contrasts"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}

    def emit(behavior, pairs):
        path = out_dir / f"{behavior}.jsonl"
        with path.open("w") as fh:
            for label, msgs in pairs:
                fh.write(json.dumps({"behavior": behavior, "label": label,
                                     "messages": msgs},
                                    ensure_ascii=False) + "\n")
        stats[behavior] = {"pos": sum(1 for l, _ in pairs if l == 1),
                           "neg": sum(1 for l, _ in pairs if l == 0),
                           "path": str(path)}

    want = set((args.behaviors or "").split(",")) - {""}
    if not want or {"ir-valid"} & want:
        dpo = TMP / "dpo.jsonl"
        if dpo.is_file():
            pairs = []
            for line in dpo.read_text().splitlines():
                if not line.strip():
                    continue
                p = json.loads(line)
                pairs.append((1, p["messages"]))
                pairs.append((0, p["rejected"]["messages"]))
            emit("ir-valid", pairs[:2 * args.limit])

    if not want or {"abstain"} & want:
        pairs = []
        for path in sorted(DERIVED_ROOT.rglob("*.json")) if DERIVED_ROOT.is_dir() else []:
            if path.name == "manifest.json":
                continue
            rec = json.loads(path.read_text())
            if rec["system"] != "abstain":
                continue
            for messages, expected in check.expansions(rec):
                fabricated = ("READ WORLD my:whatever ai:whatever my:?v . "
                              "ONE.\nRETURN my:?v.")
                pairs.append((1, messages))
                pairs.append((0, messages[:2] + [
                    {"role": "assistant", "content": fabricated}]))
        emit("abstain", pairs[:2 * args.limit])

    if not want or {"self-name", "emoji", "json"} & want:
        domain = args.domain or "queer"
        ds = DATA_ROOT / "datasets" / domain
        if not ds.is_dir():
            stats["_error"] = f"no dataset {ds}"
        else:
            checks = {"self-name": "contains:kandi",
                      "emoji": "regex:.*[\\U0001F300-\\U0001FAFF\\u2600-\\u27BF]",
                      "json": "json"}
            for behavior, checkspec in checks.items():
                if behavior not in (want or checks):
                    continue
                pairs = []
                for row in _sample_rows(ds, args.limit):
                    msgs = row.get("messages")
                    if not msgs:
                        continue
                    final = msgs[-1]["content"]
                    verdict = _b._primitive(checkspec, final)
                    if verdict in ("PASS", "FAIL"):
                        pairs.append((1 if verdict == "PASS" else 0, msgs))
                emit(behavior, pairs)
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    return 0


# ── manifest & bundle (Phase 0 kernel: content-addressed lineage) ──────

ORACLE_FILES = ("synth.py", "ir-compile.py", "ir-ast-sanity.py",
                "ir-check-scenarios.py")


def cmd_manifest(args):
    out_root = Path(args.out) if args.out else DERIVED_ROOT
    files = []
    for path in sorted(out_root.rglob("*.json")):
        if path.name == "manifest.json":
            continue
        blob = path.read_bytes()
        files.append({"id": json.loads(blob)["id"],
                      "path": path.relative_to(out_root).as_posix(),
                      "sha256": hashlib.sha256(blob).hexdigest()[:16]})
    oracles = {}
    for name in ORACLE_FILES:
        p = ROOT / "src" / name
        oracles[name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    corpus = hashlib.sha256(
        "".join(f["sha256"] for f in files).encode()).hexdigest()[:16]
    manifest = {"corpus_id": f"derived@{corpus}", "files": files,
                "oracles": oracles, "count": len(files)}
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({"corpus_id": manifest["corpus_id"],
                      "count": len(files), "oracles": oracles}))
    return 0


BUNDLE_MAP = {"invalid-program": "diagnosis", "repair": "repair",
              "abstain": "abstain", "equivalence": "equivalence",
              "conflict": "conflict"}

# every system cmd_bundle knows how to VERIFY (which gate is chosen by
# record shape below). A family outside this set is REFUSED, not routed
# to check_record by default — the 2,562-phantom-reject incident proved
# a verdict-shaped gold misgraded by the concrete contract looks exactly
# like a data defect. New family? Declare its gate HERE first.
BUNDLE_VALIDATED = {"invalid-program", "repair", "abstain", "conflict",
                    "equivalence", "concrete-examples", "ir-to-nl",
                    "nl-to-ir", "program-completion", "program-transform",
                    "semantic-edit", "valid-program"}


def cmd_bundle(args):
    """scenarios + derived templates → $CORPORA_DIR/datasets/<domain>/*.jsonl
    consumable by the existing lane: bin/prepare-domain <domain> → S3 →
    qtrain. Regenerable output — corpora/.gitignore keeps it out of git.
    r3: reads BOTH roots (scenarios' craft sources were never bundled —
    r1/r2 corpora trained on mutations of them, never on them) and
    gold-verifies EVERY row with check_record before writing — the L3
    law applied to the bundle itself: a hand-promoted scenario whose
    gold fails its own record contract (parser hazard, stale assert)
    is counted and skipped, not shipped."""
    roots = ([Path(args.out)] if args.out else [SCEN_ROOT, DERIVED_ROOT])
    domain = args.domain
    dest = DATA_ROOT / "datasets" / domain
    dest.mkdir(parents=True, exist_ok=True)
    buckets = {}
    seen = set()
    gold_rejects = {}
    shape_i, shape_n = {}, {}

    def ship(tag, sysname, messages, recheck=None):
        """r4/D1 format-robustness: every USER_SHAPE_EVERY-th row of a
        verdict/QA family ships USER-SHAPE (ctx fused into the user
        turn, blank line, request) — teaching that facts arrive from
        OUTSIDE, the exact condition where the r3 bleed fired. Content
        is never rewritten, only repackaged; where the path has a
        per-row oracle, recheck proves the repackaged row still
        satisfies it, else the row ships in canonical shape.
        Seam law: the request must be ONE block — a blank-line
        request would rpartition mid-sentence at unpack (bucket key
        AND oracle), so such rows are never fused."""
        i = shape_i.get(tag, 0)
        shape_i[tag] = i + 1
        if (sysname in QA_USER_SHAPE_SYSTEMS
                and i % USER_SHAPE_EVERY == USER_SHAPE_EVERY - 1
                and "\n\n" not in messages[1]["content"]):
            cand = to_user_shape(messages)
            if recheck is None or recheck(cand):
                shape_n[tag] = shape_n.get(tag, 0) + 1
                return cand
        return messages

    forms = max(1, int(getattr(args, "forms", 1) or 1))

    def _mint(rows, row, recheck=None):
        """One row + its surface variants (surfaces.augment_row, the
        phase-0 transfer cure: KB-LANE 14/15). Variant ids ride the
        stamp as `<id>.s<k>`: family suffix parsing, bucket tags, and
        the holdout key (ctx/gold untouched) all inherit the base
        row's fate.

        RECHECK DOES NOT APPLY TO SURFACES (proven live 2026-12-04):
        check_record validates the row against the TEMPLATE RENDER —
        a reworded request is by definition not the render, so every
        variant dies under it. It is the right gate for ship()'s
        repackaging (user-shape), the wrong one for phrasing. The
        variant contract instead: ctx/gold BYTES identical (asserted
        in augment_row; the gold oracle is a function of those), and
        request-equivalence is the TABLE's law — pinned byte-identical
        to the transfer twin whose model-side effect was MEASURED
        (198894), not assumed."""
        rows.append(row)
        if forms > 1:
            rows.extend(surfaces.augment_row(row, forms))
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.json")):
            if path.name == "manifest.json":
                continue
            rec = json.loads(path.read_text())
            if rec["id"] in seen:
                continue
            seen.add(rec["id"])
            sysname = rec["system"]
            gid = rec["id"]
            if "graph" in gid:
                # split graph-bridge families by id suffix (qa/hops/cfkg)
                tag = ("graph-qa" if gid.endswith("--qa")
                       else "graph-hops" if gid.endswith(("--hops",
                                                           "--hops3",
                                                           "--xhop"))
                       else "counterfactual" if gid.endswith("--cfkg")
                       else "graph-each" if gid.endswith("--each")
                       else "graph-xdoc" if gid.endswith("--xdocs")
                       else sysname)
            else:
                tag = BUNDLE_MAP.get(sysname, sysname)
            if sysname not in BUNDLE_VALIDATED:
                # fail CLOSED: an undescribed contract ships unverified
                # rows under a plausible-looking reject count otherwise
                key = f"{tag}:unvalidated-system"
                gold_rejects[key] = gold_rejects.get(key, 0) + 1
                continue
            rows = buckets.setdefault(tag, [])
            first = rec["messages"][0]["content"]
            if rec["system"] == "conflict":
                # verdict gold is prose; the contract is the dual-source
                # ctx itself (same law cmd_conflict enforced at write)
                for messages, _exp in check.expansions(rec):
                    _d, rep = validate(messages[0]["content"])
                    if rep is not None and rep["valid"] and not rep["warnings"]:
                        _mint(rows,
                              {"id": f"{gid}#{len(rows)}", "bucket": tag,
                               "messages": ship(tag, "conflict", messages)})
                    else:
                        gold_rejects[f"{tag}:conflict-ctx-invalid"] = \
                            gold_rejects.get(f"{tag}:conflict-ctx-invalid", 0) + 1
                continue
            if (rec["system"] == "abstain"
                    or ("{domain.mutant}" in first
                        and rec["system"] in ("invalid-program", "repair"))):
                # derived shapes: the fleet's preflight contract (mutant
                # parse + single error + no-leak; abstain non-derivability
                # through the fixture) — a whole-record gate, exactly as
                # the generator enforced it at write time
                fails = preflight(rec)
                if fails:
                    gold_rejects[f"{tag}:preflight"] = gold_rejects.get(
                        f"{tag}:preflight", 0) + len(fails)
                    continue
                for messages, _exp in check.expansions(rec):
                    _mint(rows, {"id": f"{gid}#{len(rows)}", "bucket": tag,
                                 "messages": ship(tag, rec["system"],
                                                  messages)})
                continue
            for messages, expected in check.expansions(rec):
                try:
                    check.check_record(rec, messages, expected)
                except Exception as exc:
                    # per-expansion granularity: one broken variant of a
                    # 40-entry pool must not zero a healthy template
                    key = f"{tag}:{type(exc).__name__}"
                    gold_rejects[key] = gold_rejects.get(key, 0) + 1
                    continue

                def _recheck(m, _rec=rec, _exp=expected):
                    try:
                        check.check_record(_rec, m, _exp)
                        return True
                    except Exception:
                        return False
                _mint(rows, {"id": f"{gid}#{len(rows)}", "bucket": tag,
                             "messages": ship(tag, sysname, messages,
                                              recheck=_recheck)},
                      recheck=_recheck)
    written = {}
    for tag, rows in sorted(buckets.items()):
        out = dest / f"{tag}.jsonl"
        with out.open("w") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        # id tail stamps: `#497s1` (current) and `#497.s1` (twin-era)
        covered = sum(1 for r in rows
                      if not re.search(r"s\d+$", r["id"])
                      and surfaces.covers(surfaces.request_of(r)))
        variants = sum(1 for r in rows if re.search(r"s\d+$", r["id"]))
        written[tag] = {"rows": len(rows),
                        "user_shape": shape_n.get(tag, 0),
                        "surfaces": {"base_covered": covered,
                                     "variants": variants},
                        "sha256": hashlib.sha256(
                            out.read_bytes()).hexdigest()[:16]}
    # P23 preference pairs: axolotl chat_preference format ({chosen,
    # rejected}) written into a SEPARATE dataset domain — prepare-domain
    # merges every jsonl under datasets/<domain>/, so preference rows
    # must never live beside the SFT envelopes (REGIMES R1; qtrain
    # submit --domain cognition-dpo + a pref_datasets recipe).
    # domain-scoped default (2026-12-01 construction bundle law): a
    # shared tmp/dpo.jsonl silently merged 1,229 FOREIGN-domain fixture
    # rows into construction AND construction-eval — a G7 violation that
    # content markers, not filenames, had to catch. Explicit --dpo still
    # overrides; legacy cognition keeps its dedicated file name.
    dpo = Path(args.dpo) if getattr(args, "dpo", None) else \
        TMP / (f"dpo-{domain}.jsonl" if domain != "cognition" else "dpo.jsonl")
    if dpo.is_file():
        pdest = DATA_ROOT / "datasets" / f"{domain}-dpo"
        pdest.mkdir(parents=True, exist_ok=True)
        # ids move deliberately: if promoted preference bytes already
        # exist and the WRITTEN output differs, the rewrite is LOUD
        # (r4 lesson: today's derive regenerated tmp/dpo.jsonl to a
        # new population — a silent --dpo default would swap the r1
        # corpus bytes the ledger cites). Hash the OUTPUT, not the
        # source: the chosen/rejected conversion is deterministic, so
        # stable bytes must stay silent.
        prev = pdest / "preference.jsonl"
        prev_sha = (hashlib.sha256(prev.read_bytes()).hexdigest()[:16]
                    if prev.is_file() else None)
        with (pdest / "preference.jsonl").open("w") as fh:
            n = 0
            for line in dpo.read_text().splitlines():
                if not line.strip():
                    continue
                pair = json.loads(line)
                fh.write(json.dumps({
                    "chosen": pair["messages"],
                    "rejected": pair["rejected"]["messages"],
                }, ensure_ascii=False) + "\n")
                n += 1
        new_sha = hashlib.sha256(
            (pdest / "preference.jsonl").read_bytes()).hexdigest()[:16]
        if prev_sha and prev_sha != new_sha:
            print(f"bundle: WARNING preference.jsonl bytes moved "
                  f"{prev_sha} -> {new_sha}; ids move deliberately — "
                  f"pass the pinned --dpo source if unintended",
                  file=sys.stderr)
        written["preference->" + f"{domain}-dpo"] = {
            "rows": n, "sha256": new_sha}
    total = sum(w["rows"] for w in written.values())
    print(json.dumps({"dataset": f"{domain}@{hashlib.sha256(str(sorted(written.items())).encode()).hexdigest()[:16]}",
                      "path": str(dest), "files": written, "rows": total,
                      "gold_rejects": gold_rejects},
                     indent=1))
    return 0


def cmd_promote(args):
    """Mined DPO pairs GET A HOME (D7): tmp/ is agent scratch, datasets/
    is the lane. Reads dpo-<tag>.jsonl from the rft dir, in FIXED
    source order — mining, guided, craft — which IS the precedence:
    a pair whose rejected is a REAL student failure outvotes a curated
    synthetic negative (DPO gradient is strongest on-policy; craft
    exists for coverage, not realism). Rules, all deterministic:
      - dedup by normalized user-prompt, first source wins, drops
        are NAMED in the receipt, never silent;
      - malformed pair (no messages/rejected, chosen==rejected) ->
        counted reject, fail-CLOSED like bundle;
      - holdout hygiene: the LIVE split law (_is_holdout) quarantines
        holdout-side pairs to pairs.holdout.jsonl — they exist for
        the r3.5 run's NLL baseline, never for its training data;
      - receipt.json carries source-file shas so the promoted corpus
        is joinable to the run ledger by bytes, not by hope.
    Idempotent: same inputs -> byte-identical pairs.jsonl."""
    src = Path(args.src) if args.src else TMP / "rft"
    dest = Path(args.out) if args.out else DATA_ROOT / "datasets" / args.domain
    norm = lambda t: " ".join((t or "").split())

    def rejected_text(row):
        """Both mined shapes: a bare string or a {messages:[...]}
        conversation (the real one from `synth sample`)."""
        rej = row.get("rejected")
        if isinstance(rej, str):
            return rej
        if isinstance(rej, dict):
            msgs = rej.get("messages") or []
            return next((m.get("content") or "" for m in reversed(msgs)
                         if m.get("role") == "assistant"), "")
        return ""

    rows, quarantine, seen, real_prompts, dropped = [], [], set(), set(), []
    rejects, src_sha = {}, {}
    for tag in ("mining", "guided", "craft"):
        f = src / f"dpo-{tag}.jsonl"
        if not f.is_file():
            continue
        src_sha[tag] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                rejects["unparseable"] = rejects.get("unparseable", 0) + 1
                continue
            msgs = row.get("messages") or []
            user = next((m for m in msgs if m.get("role") == "user"), None)
            gold = next((m for m in reversed(msgs)
                         if m.get("role") == "assistant"), None)
            bad = (not user or not gold or "rejected" not in row
                   or norm(rejected_text(row)) in ("",
                                                  norm(gold.get("content"))))
            if bad:
                rejects["malformed"] = rejects.get("malformed", 0) + 1
                continue
            p = norm(user["content"])
            key = (p, norm(rejected_text(row)))
            # dedup key is (prompt, rejected): a new FAILURE MODE on an
            # old prompt is signal, not a dupe (r3.5 census: 137 raw =
            # 37 prompts x up to 6 distinct negatives + 40 exact dupes).
            # Craft precedence: synthetic negatives cover prompts the
            # student never failed on — a curated twin of a REAL pair
            # adds words, not on-policy weight, so it drops.
            if key in seen:
                dropped.append({"src": tag, "reason": "exact-dup",
                                "prompt_sha":
                                    hashlib.sha256(
                                        p.encode()).hexdigest()[:12]})
                continue
            if tag == "craft" and p in real_prompts:
                dropped.append({"src": "craft", "reason": "real-twin",
                                "prompt_sha":
                                    hashlib.sha256(
                                        p.encode()).hexdigest()[:12]})
                continue
            seen.add(key)
            if tag != "craft":
                real_prompts.add(p)
            row["_src"] = tag
            (quarantine if _is_holdout(json.dumps(row))
             else rows).append(row)
    dest.mkdir(parents=True, exist_ok=True)
    for name, pop in (("pairs.jsonl", rows),
                      ("pairs.holdout.jsonl", quarantine)):
        with open(dest / name, "w") as fh:
            for r in pop:
                fh.write(json.dumps(r, ensure_ascii=False,
                                    sort_keys=True) + "\n")
    def _pkey(r):
        return norm(next(m["content"] for m in r["messages"]
                         if m["role"] == "user"))
    per_prompt = {}
    for r in rows:
        per_prompt[_pkey(r)] = per_prompt.get(_pkey(r), 0) + 1
    receipt = {
        "law": os.environ.get("QTRAIN_HOLDOUT_LAW", "template").strip().lower(),
        "sources": src_sha, "kept": len(rows),
        "quarantined_holdout": len(quarantine),
        "dedup_dropped": len(dropped), "drops": dropped[:20],
        "drop_reasons": {r: sum(1 for d in dropped if d["reason"] == r)
                         for r in {d["reason"] for d in dropped}},
        "rejects": rejects,
        "distinct_prompts": len(per_prompt),
        "negatives_per_prompt_max": max(per_prompt.values(), default=0),
        "by_system": {}, "by_src": {},
    }
    for r in rows:
        s = r.get("system", "?")
        receipt["by_system"][s] = receipt["by_system"].get(s, 0) + 1
        receipt["by_src"][r["_src"]] = receipt["by_src"].get(r["_src"], 0) + 1
    (dest / "receipt.json").write_text(json.dumps(receipt, indent=1,
                                                  sort_keys=True))
    print(json.dumps({"domain": args.domain, "out": str(dest),
                      "kept": receipt["kept"],
                      "quarantined_holdout": receipt["quarantined_holdout"],
                      "dedup_dropped": receipt["dedup_dropped"],
                      "distinct_prompts": receipt["distinct_prompts"],
                      "negatives_per_prompt_max":
                          receipt["negatives_per_prompt_max"],
                      "rejects": rejects, "by_src": receipt["by_src"],
                      "law": receipt["law"]}))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="synth",
                                description="deterministic IR corpus synthesis")
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("derive", help="P2/P23: mutation + DPO synthesis")
    d.add_argument("--systems",
                   help="comma list, default: " + ",".join(SOURCE_SYSTEMS))
    d.add_argument("--codes",
                   help="comma list of error classes to attempt (default all)")
    d.add_argument("--per-code", type=int, default=2,
                   help="max variants per (template, code) cell")
    d.add_argument("--limit", type=int, default=0, help="cap expansions scanned")
    d.add_argument("--scenarios", help="override scenarios root")
    d.add_argument("--out", help="override derived root")
    d.add_argument("--tmp", help="override tmp dir (dpo.jsonl)")
    d.add_argument("--no-dpo", action="store_true")
    d.set_defaults(func=cmd_derive)
    a = sub.add_parser("abstain", help="P12: not-derivable rows from graphs")
    a.add_argument("--per-code", type=int, default=1,
                   help="max accepted rows per source template")
    a.add_argument("--scenarios")
    a.add_argument("--out")
    a.set_defaults(func=cmd_abstain)
    g = sub.add_parser("graph", help="P4/P6/P12: scenarios over real TTL")
    g.add_argument("ttl", help=".ttl file or directory")
    g.add_argument("--domain", help="domain name (default: file stem)")
    g.add_argument("--max-facts", type=int, default=50)
    g.add_argument("--decoys", type=int, default=6,
                   help="sibling-window facts joined to every ctx WITHOUT "
                        "joining the gold computation (0 disables)")
    g.add_argument("--max-each", type=int, default=6,
                   help="multi-valued (s,p) pairs templated per window")
    g.add_argument("--dpo-out", default="",
                   help="append counterfactual preference pairs here")
    g.add_argument("--ns", default="",
                   help="namespace profile: JSON file or inline k=v,k=v "
                        "(keys: graph,var,vocab,vocab_iri,entity); "
                        "ledger/<domain>/NS.json is the client authority, "
                        "this flag overrides it")
    g.add_argument("--out")
    g.set_defaults(func=cmd_graph)
    fu = sub.add_parser("fuse", help="P13: blend graphs on shared clause "
                        "codes (sameAs) -> cross-doc set/hop/abstain rows")
    fu.add_argument("ttl", help="directory of canonical .ttl graphs "
                    "(ONE split only — fusion must not cross G7)")
    fu.add_argument("--domain", default="construction")
    fu.add_argument("--out")
    fu.add_argument("--clusters", type=int, default=24)
    fu.add_argument("--seed", default="7")
    fu.add_argument("--ns", default="",
                    help="namespace profile (see 'graph --ns')")
    fu.add_argument("--code-re", default="",
                    help="join-key regex over labels (one capture group; "
                         "default ISO/NCC clause shapes — the code "
                         "convention is a DOMAIN assumption, not a law)")
    fu.add_argument("--fuse-lines", type=int, default=26,
                    help="fact cap per member in a fused ctx (sequence "
                         "budget)")
    fu.set_defaults(func=cmd_fuse)
    be = sub.add_parser("bench", help="Layer E: execution-graded bench "
                        "config from an eval dataset dir (ctx+gold per row)")
    be.add_argument("--dir", required=True,
                    help="eval dataset dir (jsonl buckets, e.g. construction-eval)")
    be.add_argument("--per", type=int, default=40,
                    help="questions sampled per bucket (seeded)")
    be.add_argument("--seed", default="7")
    be.add_argument("--domain", default="",
                    help="ledger/bench domain (default: --dir name minus "
                         "the -eval suffix)")
    be.add_argument("--out", help="config json (default corpora "
                    "bench/<domain>.json — authored eval is authority)")
    be.set_defaults(func=cmd_bench)
    r = sub.add_parser("rows", help="expand derived templates → jsonl")
    r.add_argument("--task")
    r.add_argument("--out", help="derived root to read")
    r.add_argument("--rows-out", help="dir to write rows")
    r.set_defaults(func=cmd_rows)
    am = sub.add_parser("augment", help="retrofit natural-English surface "
                        "forms onto an existing stamped bundle jsonl/dir "
                        "(v3->v4 transfer cure, KB-LANE 15); reports "
                        "coverage, never silent")
    am.add_argument("input", nargs="?",
                    help="stamped row jsonl, or a dir of them (default: "
                         "$CORPORA_DIR/datasets/<domain>)")
    am.add_argument("--domain", help="dataset domain to retrofit "
                        "(default input source)")
    am.add_argument("--forms", type=int, default=3,
                    help="surface forms per row (base + N-1 variants)")
    am.add_argument("--out", help="dir to write augmented copies")
    am.set_defaults(func=cmd_augment)
    u = sub.add_parser("audit", help="P28/P29: coverage, entropy, near-dup")
    u.add_argument("--scenarios")
    u.add_argument("--out")
    u.set_defaults(func=cmd_audit)
    m = sub.add_parser("manifest", help="content-address derived tree + "
                                       "oracle digests (L2/L3 lineage)")
    m.add_argument("--out", help="derived root to walk")
    m.set_defaults(func=cmd_manifest)
    b = sub.add_parser("bundle", help="derived rows → "
                                      "$CORPORA_DIR/datasets/<domain>/")
    b.add_argument("--domain", default="cognition")
    b.add_argument("--out", help="single root to read "
                                 "(default: scenarios + derived)")
    b.add_argument("--dpo", help="override dpo.jsonl path (default tmp)")
    b.add_argument("--forms", type=int, default=1,
                   help="natural-English SURFACE FORMS per covered row "
                        "(2-3 for bundle v4; the phase-0 transfer cure — "
                        "variants share ctx/gold/bucket/holdout-side, only "
                        "the request wording moves). Default 1 = today's "
                        "bytes, byte-identical bundles.")
    b.set_defaults(func=cmd_bundle)
    pr = sub.add_parser("promote", help="D7: tmp-mined DPO pairs -> "
                                        "$CORPORA_DIR/datasets/<domain>/ "
                                        "(precedence-dedup, holdout "
                                        "quarantine, sha'd receipt)")
    pr.add_argument("--domain", default="cognition-dpo")
    pr.add_argument("--src", help="dir holding dpo-<tag>.jsonl "
                                  "(default tmp/synth/rft)")
    pr.add_argument("--out", help="override dataset dir")
    pr.set_defaults(func=cmd_promote)
    vf = sub.add_parser("verify", help="state-verify: replay the whole "
                        "deterministic chain, parse the census, write "
                        "datasets/<domain>/verify.json, exit nonzero "
                        "on regression (0.8 default gold-clean floor)")
    vf.add_argument("--domain", default="cognition")
    vf.add_argument("--min-clean", type=float, default=0.8)
    vf.add_argument("--fast", action="store_true",
                    help="skip generation steps (re-bundle + census)")
    vf.add_argument("--dpo", help="pinned preference source (default: "
                                  "the promoted file in the tree)")
    vf.set_defaults(func=cmd_verify)
    s = sub.add_parser("sample", help="R4: student-side RFT (serve -> k -> "
                                      "oracle keep -> rft.jsonl)")
    s.add_argument("--url", help="OpenAI-compatible endpoint, e.g. "
                                 "http://nano0.lan:8000/v1")
    s.add_argument("--model", default="kandi")
    s.add_argument("--k", type=int, default=4)
    s.add_argument("--limit", type=int, default=50, help="max prompts")
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--max-tokens", type=int, default=512)
    s.add_argument("--reasoning-effort",
                   help="WP-2 trace lane: request the teacher's reasoning "
                        "trace (passed to the endpoint as reasoning_effort, "
                        "per ir-generator.py call_llm). The response's "
                        "reasoning_content is captured into the ledger "
                        "`reasoning` field. Endpoint-specific — set per "
                        "teacher; a no-op where unsupported.")
    s.add_argument("--logprobs", action="store_true",
                   help="WP-4 rung 2 (KD soft targets): request the "
                        "teacher's per-token logprobs + store them in the "
                        "ledger `logprobs` field so a student can train on "
                        "the teacher's distribution, not hard labels. "
                        "Endpoint-specific — a no-op where unsupported.")
    s.add_argument("--top-logprobs", type=int, default=None,
                   help="with --logprobs: also keep the top-N alternative "
                        "tokens per position (the soft-target width)")
    s.add_argument("--task", help="filter by system (e.g. nl-to-ir)")
    s.add_argument("--out", help="derived root to read prompts from")
    s.add_argument("--dataset", help="also write "
                                     "$CORPORA_DIR/datasets/<name>/rft.jsonl")
    s.add_argument("--guided", action="store_true",
                   help="force IR grammar via response_format "
                        "structural_tag (v0.34+ portable grammar; ORIN "
                        "WARNING: minutes per generation, wedged the "
                        "first full pass — probe small, AS-BUILT 7)")
    s.add_argument("--ledger", default="current",
                   help="ledger name: append to tmp/synth/rft/"
                        "ledger-<name>.jsonl (WP-1 provenance spine; "
                        "every completion lands here BEFORE filtering)")
    s.set_defaults(func=cmd_sample)
    pj = sub.add_parser("pairs", help="reject dump -> DPO pairs (r3 fuel)")
    pj.add_argument("--in", dest="infile", help="rejects jsonl (default tmp/rft/rejects.jsonl)")
    pj.add_argument("--out", help="dpo jsonl (default tmp/rft/dpo.jsonl)")
    pj.add_argument("--buckets", help="comma list to keep (e.g. AssertionError,Returned)")
    pj.set_defaults(func=cmd_pairs)
    ad = sub.add_parser("profile", help="P1: distributional corpus QA "
                        "(shape, parser hazards, dup + holdout leak)")
    ad.add_argument("--path", help="jsonl file or dir of dataset rows; "
                    "default: scenario trees")
    ad.add_argument("--family", help="restrict to one system/dataset")
    ad.add_argument("--scenarios", help="override scenarios root")
    ad.set_defaults(func=cmd_profile)
    x = sub.add_parser("mix", help="R5: weighted mix of prepared datasets")
    x.add_argument("--sources", required=True,
                   help="comma list name:weight, e.g. queer:0.3,cognition:0.6")
    x.add_argument("--rows", type=int, default=4000)
    x.add_argument("--seed", type=int, default=7)
    x.add_argument("--name", required=True, help="output dataset name")
    x.set_defaults(func=cmd_mix)
    gb = sub.add_parser("gbnf", help="R3: emit the Graph IR GBNF grammar")
    gb.add_argument("--root", choices=("response", "document"),
                    default="response")
    gb.add_argument("--out")
    gb.set_defaults(func=cmd_gbnf)
    g2 = sub.add_parser("grade", help="R7 harness: offline RLVR grading of "
                                      "{messages} jsonl vs derived prompts")
    g2.add_argument("path")
    g2.add_argument("--out", help="write graded rows (with reward s) here")
    g2.add_argument("--derived", help="derived root to grade against")
    g2.set_defaults(func=cmd_grade)
    rp = sub.add_parser("replay", help="WP-1: rebuild a dataset from a "
                                       "ledger WITHOUT calling any model "
                                       "(L2 replay guarantee)")
    rp.add_argument("--ledger", required=True,
                    help="ledger jsonl path (or name under tmp/synth/rft)")
    rp.add_argument("--out", required=True,
                    help="dataset file to write (rft.jsonl or dpo.jsonl "
                         "shape)")
    rp.add_argument("--s", type=int, choices=(0, 1), default=1,
                    help="grade filter: 1 = passers (SFT fuel), "
                         "0 = rejects (DPO fuel), omit for all")
    rp.add_argument("--family", help="restrict to one family prefix")
    rp.add_argument("--trace", action="store_true",
                    help="emit trace-sft shape: assistant = reasoning + "
                         "answer (WP-2); default is answer-only")
    rp.set_defaults(func=cmd_replay)
    ls = sub.add_parser("ledger-stats", help="WP-1: durable yield report "
                                             "from a ledger (replaces "
                                             "in-run stats as the record)")
    ls.add_argument("--ledger", required=True,
                    help="ledger jsonl path (or name under tmp/synth/rft)")
    ls.add_argument("--family", help="restrict to one family")
    ls.set_defaults(func=cmd_ledger_stats)
    gp = sub.add_parser("gaps", help="P7/R10: bench failures -> synthesis "
                                     "proposals")
    gp.add_argument("--bench", required=True)
    gp.set_defaults(func=cmd_gaps)
    mg = sub.add_parser("merge", help="R6: LoRA merge-algebra config "
                                      "(mergekit)")
    mg.add_argument("--base", required=True)
    mg.add_argument("--adapters", required=True)
    mg.add_argument("--method", default="ties",
                    choices=("ties", "dare_ties", "dare_linear", "slerp"))
    mg.add_argument("--density", type=float, default=0.5)
    mg.add_argument("--out", default="-")
    mg.set_defaults(func=cmd_merge)
    eq = sub.add_parser("equiv", help="P5: equivalence pair mining "
                                      "(verdicts computed, never typed)")
    eq.add_argument("--max-pairs", type=int, default=40)
    eq.add_argument("--out", help="derived root")
    eq.set_defaults(func=cmd_equiv)
    co = sub.add_parser("conflict", help="P19: dual-source contradiction rows")
    co.add_argument("ttl")
    co.add_argument("other")
    co.add_argument("--out", help="derived root")
    co.set_defaults(func=cmd_conflict)
    ct = sub.add_parser("contrasts", help="R14: labeled contrast-set factory "
                                          "(fuel for steering/ablation)")
    ct.add_argument("--domain", help="persona dataset (default queer)")
    ct.add_argument("--behaviors", help="comma list: ir-valid,abstain,"
                                        "self-name,emoji,json")
    ct.add_argument("--limit", type=int, default=200)
    ct.set_defaults(func=cmd_contrasts)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
