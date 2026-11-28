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
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("nl-to-ir", "equivalence", "program-completion",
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


def triples(text: str) -> set:
    """Canonical triple multiset: strip PREFIX decls, trailing dots,
    whitespace; one line per '.'-terminated statement."""
    lines = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.upper().startswith("PREFIX"):
            continue
        s = s.rstrip(" ").rstrip(".").strip()
        if s.upper() in ("WORLD {", "MEMORY {", "}", "WORLD{", "MEMORY{"):
            continue
        if s and TRIPLE.match(s):
            lines.append(" ".join(s.lower().split()))
    return set(lines)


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


def chat(url: str, model: str, prompt: str, system: str | None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) \
        + [{"role": "user", "content": prompt}]
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps({"model": model, "messages": msgs,
                         "temperature": 0.0, "max_tokens": 512}),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def score(pairs, responder, label, modes=None) -> dict:
    rows, by_fam = [], {}
    modes = modes or {}
    for fam, ps in pairs.items():
        is_program = modes.get(fam, "program") == "program"
        t1 = t2 = n = 0
        for p in ps:
            try:
                out = responder(p)
            except Exception as e:                        # noqa: BLE001
                rows.append({"family": fam, "id": p["id"],
                             "error": str(e)[:120]})
                continue
            ok = valid_ir(out)[0] if is_program else None
            f1 = triple_f1(p["gold"], out)
            n += 1
            t1 += bool(ok)
            t2 += f1
            rows.append({"family": fam, "id": p["id"], "q": p["prompt"][:60],
                         "valid": ok, "match": round(f1, 3)})
        by_fam[fam] = {"mode": modes.get(fam, "program"), "n": n,
                       "t1": round(t1 / n, 3) if (n and is_program) else None,
                       "t2": round(t2 / n, 3) if n else None}
    t1s = [f["t1"] for f in by_fam.values() if f["t1"] is not None]
    t2s = [f["t2"] for f in by_fam.values() if f["t2"] is not None]
    return {"model": label, "families": by_fam, "rows": rows,
            "summary": {"n": sum(f["n"] for f in by_fam.values()),
                        "t1_valid_ir":
                            round(sum(t1s) / len(t1s), 3) if t1s else None,
                        "t2_gold_match":
                            round(sum(t2s) / len(t2s), 3) if t2s else None}}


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
                a.model or a.url, modes=modes)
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