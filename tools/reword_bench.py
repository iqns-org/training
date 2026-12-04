#!/usr/bin/env python3
"""Bench reword (phase 0, 2026-12-04): does the v3 knowledge survive
HUMAN phrasing? Tonight's v2->v3 swing (1/227 -> 45/227 from a format
change alone) proved phrasing is a cliff, not a slope — so the honest
open question about the shipped model is TRANSFER, not the 45 itself.

This tool emits a REWORDED twin of the frozen yardstick: same ids, same
ctx, same check/gold, same max_tokens — ONLY `prompt` is rewritten into
natural English. Ids are preserved, so the reworded run pairs against
b0d5aa question-by-question (McNemar on the same 227 facts): the delta
is pure phrasing.

The tables live in src/surfaces.py — the SAME module synth bundle
--forms and `synth augment` use to mint multi-surface training rows.
The twin (diagnostic) and the cure (augmentation) can never drift:
test_surfaces pins this tool's output byte-identical to the shipped
twin file.

Laws:
- deterministic: variant choice = sha256(question id) % len(variants).
  No LLM rewrote anything (an LLM reword can leak the answer into the
  question; a table cannot), and the twin is rebuildable from code.
- coverage or death: every prompt must match a rule; a miss exits 1 —
  a PARTIAL reword measures nothing.
- entity law: the captured entity token appears verbatim in the reword
  (gold IR references it; a renamed entity silently retargets).
- --src/--dst generalize the tool to any yardstick file (v2 widening,
  2026-12-04); the DEFAULTS are the phase-0 pair, so the byte-identity
  law keeps pinning the exact shipped twin.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from surfaces import match, reword                 # noqa: E402

BENCH = Path(__file__).resolve().parents[2] / "corpora" / "bench"
SRC = BENCH / "construction.json"
DST = BENCH / "construction-reword-20261204.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--dst", default=str(DST))
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    data = json.loads(src.read_text())
    misses, out_q = [], []
    for q in data["questions"]:
        new = reword(q["id"], q["prompt"])
        m, _mk = match(q["prompt"])
        if new is None or m is None \
                or new.strip() == q["prompt"].strip():
            misses.append((q["id"], q["prompt"]))
            continue
        # entity law: the FRAME's captured E token (not a hand-guessed
        # regex — "of" inside "ismemberpartof" ate the first attempt)
        # must appear verbatim (case-forgiving at sentence starts)
        if m["E"].rstrip(".,?").casefold() not in new.casefold():
            misses.append((q["id"], f"LOST ENTITY {m['E']!r}"))
            continue
        nq = dict(q)
        nq["prompt"] = new
        out_q.append(nq)
    if misses:
        print(f"UNMATCHED {len(misses)} — refusing partial reword:")
        for rid, p in misses[:15]:
            print("  ", rid[-36:], "|", p[:110])
        sys.exit(1)
    out = dict(data)
    out["questions"] = out_q
    out["_reword"] = {"of": src.name,
                      "tool": "training/tools/reword_bench.py",
                      "law": "deterministic tables + sha256(id) rotation; "
                             "only prompt differs; ids/ctx/check/gold frozen"}
    dst.write_text(json.dumps(out, indent=1) + "\n")

    fam = lambda i: str(i).rsplit("--", 1)[-1].split("#")[0]
    print(f"wrote {dst.name}: {len(out_q)} questions reworded")
    seen = {}
    for a, b in zip(data["questions"], out_q):
        f = fam(a["id"])
        seen[f] = seen.get(f, 0) + 1
        if seen[f] <= 2:
            print(f"  [{f}]\n    was: {a['prompt'][:112]}\n    now: {b['prompt'][:112]}")


if __name__ == "__main__":
    main()
