#!/usr/bin/env python3
"""nl-to-IR pipeline eval — the comparison yardstick vs the opencode program.

Same two tiers the opencode pilot measures, mechanically:

  T1 VALID-IR   : model output passes the IR AST sanity oracle
                  (src/ir-ast-sanity.py via bin/ir-sanity — the fleet's
                  own validator, zero-dependency, stdlib-only; the peer
                  tool is used as a BLACK BOX via its JSON envelope, so
                  their in-flight edits to other files cannot break this).
  T2 GOLD-MATCH : triple-set agreement with the scenario gold — the
                  graph-IR analogue of the opencode action-match tier.
                  Canonical = set of normalized triple lines (PREFIXes
                  and whitespace stripped, '.' terminators trimmed);
                  score = F1(gold_triples, out_triples).

Inputs: --pairs DIR produced by `bin/ir-scenarios all --out DIR`
        (per-family dirs of {meta, messages} JSONs, gold = assistant msg).
Endpoint: --url + --model (any OpenAI-compatible; defaults target the
        serve host ports from bench configs).

--record writes into the evals ledger — so `qtrain evals` shows cognition
and opencode rows side by side: THE COMPARISON, one table.
--selftest scores canned responses offline (no LAN needed).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("nl-to-ir", "ir-to-nl", "equivalence", "program-completion",
            "program-transform", "repair", "invalid-program")
TRIPLE = re.compile(r"^\s*(my:|ai:|rdf:|PREFIX|\w+:)")


def load_pairs(pairs_dir: Path, per_family: int, seed: int = 7):
    """Load eval pairs AND self-audit each family: if the family's own
    gold programs fail the validity oracle, the family is a VERDICT
    family (invalid-program/repair: the invalid text IS the answer) —
    T1 (output-validity) is meaningless there and reported None.
    The instrument classifies by evidence, not by assumption — a
    scorer that silently treats verdict golds as program golds is the
    mirror of the lenient-axolotl silent-drop disease (d90d9a)."""
    import random
    rng = random.Random(seed)
    out, modes = {f: [] for f in FAMILIES}, {}
    base = pairs_dir / "ir" if (pairs_dir / "ir").is_dir() else pairs_dir
    for fam in FAMILIES:
        d = base / fam
        if not d.is_dir():
            continue
        files = sorted(d.glob("*.json*"))
        rng.shuffle(files)
        golds_ok = golds_n = 0
        for f in files[:per_family]:
            try:
                rec = json.loads(f.read_text())
                prompt = next(m["content"] for m in rec["messages"]
                              if m["role"] == "user")
                gold = next((m["content"] for m in rec["messages"]
                             if m["role"] == "assistant"), "")
                sysmsg = next((m["content"] for m in rec["messages"]
                               if m["role"] == "system"), None)
            except (StopIteration, KeyError, ValueError, OSError):
                continue
            out[fam].append({"id": rec.get("meta", {}).get("id", f.stem),
                             "prompt": prompt, "gold": gold,
                             "system": sysmsg})
            try:
                ok, _ = valid_ir(gold)
            except RuntimeError:
                ok = False
            golds_n += 1
            golds_ok += ok
        modes[fam] = ("program" if golds_n and golds_ok >= golds_n * 0.6
                      else "verdict")
        if modes[fam] == "verdict" and golds_n:
            print(f"[audit] {fam}: {golds_ok}/{golds_n} golds pass the "
                  "oracle -> verdict family (T1 skipped)", file=sys.stderr)
    return out, modes


TRIPLE_KW = re.compile(
    r"^\s*(iq|learn|unlearn|match|return|begin|commit|rollback|resume|on|"
    r"emit|execute|search|rank|filter|collect|bind|world|memory|read|"
    r"write|assert|set|get|query|compile|compute|code|one|many|optional)\b",
    re.I)


def triples(text: str) -> set:
    """Canonical statement set, BLOCK-FORM aware (v2 golds put triples
    INSIDE 'LEARN { … }' lines — a line-prefix parser silently produced
    EMPTY sets and scored garbage-vs-garbage as F1 1.0; caught by the
    selftest, fixed by design):
    strip PREFIX lines, peel braces into newlines, split on the '.'
    statement terminators the grammar uses, drop leading keywords,
    normalize whitespace/case."""
    text = re.sub(r"^\s*(PREFIX|@PREFIX|@PRAGMA)[^\n]*$", "",
                  text, flags=re.I | re.M)
    text = text.replace("{", "\n").replace("}", "\n")
    out = set()
    for stmt in text.split("."):
        s = " ".join(stmt.split()).lower()
        if not s:
            continue
        s = TRIPLE_KW.sub("", s, count=1).strip()
        s = re.sub(r"<[^>]*>", " ", s)          # IRI/urn literals
        s = " ".join(s.split())
        if s and not s.startswith('"'):
            out.add(s)
    return out


def triple_f1(gold: str, out: str) -> float:
    g, o = triples(gold), triples(out)
    if not g:
        return 1.0 if not o else 0.0
    if not o:
        return 0.0
    inter = len(g & o)
    p, r = inter / len(o), inter / len(g)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def valid_ir(text: str) -> tuple[bool, list]:
    """Black-box call to the fleet's AST sanity oracle. CONTRACT,
    live-probed (never guessed — the whole silent-drop lesson of
    d90d9a applies to our OWN tool boundaries): raw IR text to stdin
    via --stdin, one JSONL record on stdout with a 'valid' field,
    exit 0 valid / 2 invalid. Undeclared PREFIXes are WARNINGS:
    gold carries them, outputs may not — still valid programs, so
    T1 must not demand them."""
    p = subprocess.run(
        [sys.executable, str(ROOT / "src" / "ir-ast-sanity.py"),
         "--stdin"],
        input=text, capture_output=True, text=True, timeout=30)
    m = re.search(r"\{.*\}", p.stdout, re.S)
    if not m:
        raise RuntimeError(
            "ir-ast-sanity envelope drifted (rc=%s out=%r err=%r) — "
            "re-probe the contract, do NOT fall back to optimism"
            % (p.returncode, p.stdout[:120], p.stderr[:120]))
    rec = json.loads(m.group(0))
    if "valid" not in rec:
        raise RuntimeError("ir-ast-sanity record lacks 'valid': %r"
                           % str(rec)[:160])
    return bool(rec["valid"]), rec.get("errors", [])


# v2 reader contract, LIVE-PROBED 2026-11-29. (The earlier commit
# message claimed 'iq run --check' — no such flag exists; corrected
# here with the measured truth table, house precedent d477af6: one
# correction, the measured one. The real verb is 'iq inspect <file>'.)
#   IQ-rooted valid    -> rc=0, '-- ast (N items) --', no E- records
#   IQ-rooted invalid  -> rc=1, E-SYNTAX-ITEM (e.g. '`CRON` opens no v2
#                          item' — unruled heads refuse BY NAME)
#   v1 WORLD-rooted    -> rc=1, E-SYNTAX-ITEM 'a v2 file must root in an
#                          IQ <graph> { ... } declaration' + the
#                          remediation recipe ships in the hint
#   unknown extension  -> rc=1 'unknown file type': inspect keys on the
#                          FILE EXTENSION not content — temp MUST be .iq
    # score() speaks both oracle names; valid_ir stays the legacy alias
valid_v1 = valid_ir


# v2 reader contract, LIVE-PROBED 2026-11-29. (The earlier commit
# message claimed 'iq run --check' — no such flag exists; corrected
# here with the measured truth table, house precedent d477af6: one
# correction, the measured one. The real verb is 'iq inspect <file>'.)
#   IQ-rooted valid    -> rc=0, '-- ast (N items) --', no E- records
#   IQ-rooted invalid  -> rc=1, E-SYNTAX-ITEM (e.g. '`CRON` opens no v2
#                          item' — unrulled heads refuse BY NAME)
#   v1 WORLD-rooted    -> rc=1, E-SYNTAX-ITEM 'a v2 file must root in an
#                          IQ <graph> { ... } declaration' + the
#                          remediation recipe ships in the hint
#   unknown extension  -> rc=1 'unknown file type': inspect keys on the
#                          FILE EXTENSION not content — temp MUST be .iq
IQ_BIN = Path.home() / "bin" / "iq"


def valid_v2(text: str) -> tuple[bool, list]:
    """The REAL reader's verdict via 'iq inspect' — never 'run': run
    executes and MUTATES the store a scorer must not touch."""
    fd, path = tempfile.mkstemp(suffix=".iq")
    try:
        with os.fdopen(fd, "w") as tf:
            tf.write(text)
        p = subprocess.run([str(IQ_BIN), "inspect", path],
                           capture_output=True, text=True, timeout=30)
    finally:
        os.unlink(path)
    blob = p.stdout + p.stderr
    if "unknown file type" in blob or p.returncode not in (0, 1):
        raise RuntimeError("iq inspect contract drifted: rc=%s out=%r"
                           % (p.returncode, blob[:160]))
    ok = p.returncode == 0 and "-- ast" in p.stdout
    # E-records live on STDERR for refusals (probed: stdout empty, rc=1)
    errs = re.findall(r'"code"\s*:\s*"(E-[A-Z0-9-]+)"', blob)
    return ok, errs


def chat(url: str, model: str, prompt: str, system: str | None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) \
        + [{"role": "user", "content": prompt}]
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps({"model": model, "messages": msgs,
                         "temperature": 0.0,
                         "max_tokens": 512}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def score(pairs, responder, label, modes=None, oracle="both") -> dict:
    rows, by_fam = [], {}
    modes = modes or {}
    check_v1 = oracle in ("v1", "both")
    check_v2 = oracle in ("v2", "both")
    disagree = 0
    for fam, ps in pairs.items():
        is_program = modes.get(fam, "program") == "program"
        t1 = t1v2 = t2 = n = 0
        for p in ps:
            try:
                out = responder(p)
            except Exception as e:                        # noqa: BLE001
                rows.append({"family": fam, "id": p["id"],
                             "error": str(e)[:120]})
                continue
            v1 = valid_v1(out)[0] if (is_program and check_v1) else None
            v2 = valid_v2(out)[0] if (is_program and check_v2) else None
            if v1 is not None and v2 is not None and v1 != v2:
                disagree += 1
            f1 = triple_f1(p["gold"], out)
            n += 1
            t1 += bool(v1)
            t1v2 += bool(v2)
            t2 += f1
            rows.append({"family": fam, "id": p["id"], "q": p["prompt"][:60],
                         "valid": v1, "valid_v2": v2,
                         "match": round(f1, 3)})
        by_fam[fam] = {"mode": modes.get(fam, "program"), "n": n,
                       "t1": (round(t1 / n, 3)
                              if (n and is_program and check_v1) else None),
                       "t1_v2": (round(t1v2 / n, 3)
                                 if (n and is_program and check_v2)
                                 else None),
                       "t2": round(t2 / n, 3) if n else None}
    if check_v1 and check_v2 and disagree:
        print("[oracle-drift] v1 and v2 disagree on T1 for %d outputs — "
              "measure, don't assume the legacy oracle mirrors the reader"
              % disagree, file=sys.stderr)
    # t1 = v1-oracle mean over program families; t1_v2 same on the
    # live reader. Verdict families contribute only T2.
    def _mean(key):
        vals = [f[key] for f in by_fam.values() if f.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None
    return {"model": label, "families": by_fam, "rows": rows,
            "summary": {"n": sum(f["n"] for f in by_fam.values()),
                        "t1_valid_ir": _mean("t1"),
                        "t1_valid_v2": _mean("t1_v2"),
                        "t2_gold_match": _mean("t2")}}


def selftest():
    gold = ("PREFIX my: <x>.\nWORLD {\n"
            "  my:a ai:p my:b .\n  my:a rdf:type my:T .\n}\n")
    ok_out = "WORLD {\n  my:a ai:p my:b .\n  my:a rdf:type my:T .\n}"
    half = "WORLD {\n  my:a ai:p my:b .\n}"
    assert triple_f1(gold, ok_out) == 1.0
    assert 0.5 < triple_f1(gold, half) < 1.0
    assert triples("PREFIX x: <y>.") == set()
    bad = "WORLD { my:a ai:p }"        # missing object: structurally invalid
    ok_v, _ = valid_ir(bad)
    ok_g, _ = valid_ir(ok_out)
    assert not ok_v, "oracle let an invalid program through"
    assert ok_g, "oracle rejected a valid program"
    print("selftest OK: T1 oracle live, T2 F1 sane")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=False)
    ap.add_argument("--url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--per-family", type=int, default=8)
    ap.add_argument("--gate", action="store_true",
                    help="A2 vocabulary gate: run every GOLD through the "
                         "reader (iq inspect) and report per-family "
                         "refusal census + codes. Exit 2 if a PROGRAM "
                         "family's golds refuse (they teach vocab the "
                         "reader will not accept); verdict families "
                         "refusing is EXPECTED and exits 0. No network, "
                         "no model — this audits the corpus, not a model.")
    ap.add_argument("--oracle", choices=["v1", "v2", "both"],
                    default="both",
                    help="T1 checker: v1 = ir-ast-sanity (legacy), "
                         "v2 = live 'iq inspect' reader, both = both + "
                         "drift line when they disagree")
    ap.add_argument("--record", action="store_true",
                    help="write summary into the evals ledger")
    ap.add_argument("--probe-first", action="store_true",
                    help="single scored call before the full sweep")
    ap.add_argument("--run", default="")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.gate:
        if not a.pairs:
            ap.error("--gate needs --pairs")
        pairs, _modes = load_pairs(a.pairs, a.per_family)
        bad_families = []
        for fam, ps in pairs.items():
            if not ps:
                continue
            # verdict families INTENTIONALLY carry invalid golds — the
            # gate only condemns PROGRAM families whose golds the live
            # reader refuses (unruled/retired vocab in the corpus)
            refuse = 0
            codes = Counter()
            for p in ps:
                ok, errs = valid_v2(p["gold"])
                if not ok:
                    refuse += 1
                    codes.update(errs or ["(no-code)"])
            verdict = fam in ("equivalence", "repair", "invalid-program")
            flag = "EXPECTED" if (verdict and refuse) else (
                "FAIL" if refuse else "ok")
            print(f"{fam:20} golds={len(ps):3} reader-refused={refuse:3}"
                  f" {flag}  {dict(codes.most_common(3)) or ''}")
            if refuse and not verdict:
                bad_families.append(fam)
        if bad_families:
            print("GATE FAIL:", bad_families,
                  "— program-family golds refused by the live reader "
                  "(remediation A1 not landed / unruled vocab taught)",
                  file=sys.stderr)
            return 2
        print("GATE PASS (program families reader-clean)")
        return 0
    if not a.pairs or not a.url:
        ap.error("--pairs and --url are required (or --selftest)")
    pairs, modes = load_pairs(a.pairs, a.per_family)
    if a.probe_first:
        # one scored question before the sweep — wrong model/port fails
        # at the cost of one call, not one eval (bench P0 lesson)
        probe = next((p for ps in pairs.values() for p in ps), None)
        if probe is None:
            return 2
        out = chat(a.url, a.model or "", probe["prompt"], probe["system"])
        print("probe: %r" % out[:160], file=sys.stderr)
    total = sum(len(v) for v in pairs.values())
    if not total:
        print("no pairs — run: bin/ir-scenarios all --out <dir>",
              file=sys.stderr)
        return 2
    res = score(pairs, lambda p: chat(a.url, a.model or "", p["prompt"],
                                      p["system"]),
                a.model or a.url, modes=modes, oracle=a.oracle)
    print(json.dumps(res["summary"], indent=1))
    print(json.dumps(res["families"], indent=1))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
        print("rows ->", a.out)
    if a.record:
        sys.path.insert(0, str(ROOT))
        from orchestrator.ledger import Ledger
        led = Ledger(ROOT / "state" / "ledger.db")
        led.record_eval(a.model or a.url, res["rows"],
                        run_id=a.run, host=a.url, target="nl-to-ir")
        print("recorded into evals ledger")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())