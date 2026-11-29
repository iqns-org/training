#!/usr/bin/env python3
"""RFT harvester (C2) — student-side rejection sampling for the IR loop.

The highest-leverage item in docs/NLIR-PLAN.md: a model that has never
emitted a legal program needs EXAMPLES more than RULES, and the live
reader is a FREE exact grader. Loop:

    prompt -> model, k samples @ temp>0
         -> keep outputs where valid_v2 (iq inspect) AND triple-F1 vs
            gold >= --min-f1
         -> emit {messages:[system?, user, assistant=THE MODEL'S OWN
            accepted text]} — student-side by law: we train on what the
            student itself produced, not on teacher gold (r1-r3 lesson:
            imitation without self-generation plateaus).

Zero new hardware: inference on the local serve, grading on CPU.
Verdict families are SKIPPED (their "correct" answers are intentionally
invalid programs — different filter semantics; C4/process-supervision
covers them).

--selftest runs the full filter plumbing against a canned responder:
no network, no model — proves accept/reject counts + output shape.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nlir_eval as E  # noqa: E402

PROGRAM_FAMILIES = ("nl-to-ir", "program-completion", "program-transform")


def harvest(pairs, responder, k=4, min_f1=0.9):
    """pairs: {fam: [pair dict]}  responder(prompt, system) -> text
    returns (accepted_rows, stats)"""
    rows, stats = [], {}
    for fam in PROGRAM_FAMILIES:
        ps = pairs.get(fam, [])
        n_acc = n_smp = 0
        for p in ps:
            for _ in range(k):
                try:
                    out = responder(p)
                except Exception:                              # noqa: BLE001
                    continue
                n_smp += 1
                try:
                    ok, _ = E.valid_v2(out)
                except RuntimeError:
                    raise          # oracle drift must STOP the harvest,
                                   # not silently filter everything out
                if not ok:
                    continue
                if E.triple_f1(p["gold"], out) < min_f1:
                    continue
                msgs = ([{"role": "system", "content": p["system"]}]
                        if p.get("system") else [])
                msgs += [{"role": "user", "content": p["prompt"]},
                         {"role": "assistant", "content": out}]
                rows.append({"meta": {"id": p["id"], "family": fam,
                                      "source": "rft", "k_samples": k},
                             "messages": msgs})
                n_acc += 1
        stats[fam] = {"prompts": len(ps), "samples": n_smp,
                      "accepted": n_acc,
                      "accept_rate": round(n_acc / n_smp, 3) if n_smp else 0}
    return rows, stats


def live_responder(url, model, temperature):
    def r(p):
        msgs = ([{"role": "system", "content": p["system"]}]
                if p.get("system") else [])
        msgs += [{"role": "user", "content": p["prompt"]}]
        req = urllib.request.Request(
            url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps({"model": model, "messages": msgs,
                             "temperature": temperature,
                             "max_tokens": 512}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read())["choices"][0]["message"]["content"]
    return r


def selftest():
    """canned responder, no network: valid+matching outputs accepted,
    invalid ones rejected, sub-threshold F1 rejected."""
    gold = ("IQ <urn:x> {\n  LEARN { my:a my:p my:b . }\n"
            "  MATCH { my:?s my:p my:?o } RETURN my:?o\n}\n")
    near = gold.replace("my:b", "my:c")        # 1 of 3 triples differ
    pairs = {"nl-to-ir": [{"id": "t1", "prompt": "q", "gold": gold,
                           "system": None},
                          {"id": "t2", "prompt": "q2", "gold": gold,
                           "system": None}],
             "program-completion": [], "program-transform": []}
    calls = {"n": 0}

    def responder(p):
        calls["n"] += 1
        cycle = calls["n"] % 4
        if cycle == 0:
            return "total garbage no iq root"    # invalid -> reject
        if cycle == 3:
            return near                          # valid, F1 0.66 -> below
        return gold                              # valid + F1 1.0 -> keep

    rows, stats = harvest(pairs, responder, k=4, min_f1=0.9)
    assert len(rows) == 4, rows                  # 2 prompts x 4 k: 2 kept each
    s = stats["nl-to-ir"]
    assert s["samples"] == 8 and s["accepted"] == 4
    # output shape must be a legal training record
    r0 = rows[0]
    assert r0["messages"][-1]["role"] == "assistant"
    assert r0["meta"]["source"] == "rft"
    print("rft selftest OK: filter, counts, output shape")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path)
    ap.add_argument("--url")
    ap.add_argument("--model")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--min-f1", type=float, default=0.9)
    ap.add_argument("--per-family", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("rft-accepted.jsonl"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not (a.pairs and a.url and a.model):
        ap.error("--pairs --url --model required (or --selftest)")
    pairs, _modes = E.load_pairs(a.pairs, a.per_family)
    rows, stats = harvest(pairs,
                          live_responder(a.url, a.model, a.temperature),
                          k=a.k, min_f1=a.min_f1)
    with open(a.out, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"stats": stats, "out": str(a.out)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())