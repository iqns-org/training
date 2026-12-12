#!/usr/bin/env python3
"""bench_lanes — multi-lane benchmark for served construction models.

Benchmarks a few models/enganes against the frozen exec bench, in waves
(serve_bench's batching law, local edition), writing per-question JSONL
and an interpolated markdown summary: pass rates, per-family tables,
latency distributions, tok/s, quantisation/lane damage vs a reference
lane (McNemar-style flip counts, question-paired), and the effect of
CONTEXT SCOPING (--trim: graph window cut to the asked entity's
neighbourhood, with a per-question gold-derivability pre-check —
a question whose gold dies in the trimmed world runs FULL, loudly).

Target spec format (--target repeatable), id=url|model[|trim]:
  --target vllm-v4=http://nano1.local:8000|construction-360m-v4
  --target q4local=http://127.0.0.1:8123|v4-q4
  --target vllm-v4-trim=http://nano1.local:8000|construction-360m-v4|trim

The grading ctx is ALWAYS the full graph (the trim is a request-side
packaging experiment; the oracle never moves). Receipt shape: temp 0,
seed 7, enable_thinking off — byte-compatible with serve_bench rows.

  tools/bench_lanes.py run --target ... [--bench F] [--per 20]
      [--parallel 4] [--out J] [--timeout 180]
  tools/bench_lanes.py report --jsonl A.jsonl [--jsonl B.jsonl ...]
      [--ref vllm-v4] --md SUMMARY.md [--title T]
"""
import argparse
import collections
import json
import os
import random
import re
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BENCH_DEFAULT = ROOT.parent / "corpora" / "bench" / "construction-v2.json"

PREFIX_END = None  # computed at trim time


# ------------------------------------------------------- context scoping --
def entity_tokens(prompt: str):
    """Entity-ish slugs in the question: hyphen/dot-joined tokens that
    look like our ids (never plain english words)."""
    return {t for t in re.findall(r"[a-z0-9]+(?:[-._][a-z0-9]+)+",
                                  prompt.lower())
            if len(t) > 3}


def triple_entities(line: str):
    return set(re.findall(r"(?:kb:|Entities:|Information:|rdf:|rdfs:)"
                          r"([A-Za-z0-9_-]+)", line)) | \
        set(re.findall(r"<urn:kb:([A-Za-z0-9_.-]+)>", line))


def trim_ctx(ctx: str, prompt: str):
    """Seed = entities named in the question; window = seed triples +
    one hop (triples touching a seed-adjacent entity — multi-hop golds
    stay derivable). PREFIX block and IQ wrapper ride intact."""
    head, _, body = ctx.partition("IQ <urn:kb:world>")
    if not body:
        return None
    lines = body.splitlines()
    triples = [l for l in lines if re.match(r"\s*kb:[\w-]+\s+\S+", l)]
    others = [l for l in lines if l not in triples]
    if not triples:
        return None
    ents = {("kb:" + e) for e in entity_tokens(prompt)}
    # match subject/object tokens exactly (slug == entity id)
    def tok(line):
        return set(re.findall(r"(?<=[:\s])([a-z0-9][a-z0-9._-]{2,})(?=\s|$|[.\"}])",
                              line.replace("\t", " ")))
    seed = [l for l in triples if ents & tok(l) or
            any(e in l for e in ents)]
    if not seed:
        return None
    near = set()
    for l in seed:
        near |= tok(l)
    hop = [l for l in triples if (l not in seed) and (near & tok(l))]
    kept = "\n".join(others + seed + hop)
    return head + "IQ <urn:kb:world>" + kept


# ---------------------------------------------------------- targets ------
def parse_target(spec: str) -> dict:
    ident, _, rest = spec.partition("=")
    bits = rest.split("|")
    if not ident or not bits or bits == [""]:
        raise SystemExit(f"bad --target {spec!r} (want id=url|model[|trim])")
    return {"id": ident, "url": bits[0].rstrip("/"), "model": bits[1],
            "trim": "trim" in bits[2:]}


def get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def post(url, body, timeout=180):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ask(t: dict, ctx: str, prompt: str, max_tokens: int, timeout: float):
    msgs = ([{"role": "assistant", "content": ctx}] if ctx else []) + \
        [{"role": "user", "content": prompt}]
    t0 = time.time()
    d = post(f"{t['url']}/v1/chat/completions",
             {"model": t["model"], "messages": msgs, "temperature": 0,
              "seed": 7, "max_tokens": max_tokens,
              "chat_template_kwargs": {"enable_thinking": False}},
             timeout=timeout)
    return d["choices"][0]["message"]["content"].strip(), \
        time.time() - t0, d.get("usage") or {}


# ---------------------------------------------------------------- run ----
def cmd_run(args):
    from orchestrator import bench
    qs = json.loads(Path(args.bench).read_text())["questions"]
    per = collections.defaultdict(list)

    def fam(q):
        return str(q["id"]).rsplit("--", 1)[-1].split("#")[0]

    for q in qs:
        per[fam(q)].append(q)
    rng = random.Random("7:lanes")
    sel = []
    for f, group in sorted(per.items()):
        group = group[:]
        rng.shuffle(group)
        sel += group[:args.per] if args.per else group
    targets = [parse_target(s) for s in args.target]
    for t in targets:
        ids = [m.get("id") for m in get(f"{t['url']}/v1/models").get(
            "data", [])]
        print(f"[lane {t['id']}] model={t['model']!r} present={t['model'] in ids} "
              f"(serving: {ids})", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    with out.open("w") as fh:
        for t in targets:
            def one(q):
                verdict_ctx = q["ctx"]           # oracle NEVER sees the trim
                send_ctx, trimmed = q["ctx"], False
                if t["trim"]:
                    tc = trim_ctx(q["ctx"], q["prompt"])
                    if tc and bench.score(q.get("check", "exec"),
                                          q.get("gold") or "",
                                          {"ctx": tc, "gold": q.get("gold"),
                                           "check": q.get("check")}) == "PASS":
                        send_ctx, trimmed = tc, True
                try:
                    ans, wall, usage = ask(t, send_ctx, q["prompt"],
                                           int(q.get("max_tokens", 640)),
                                           args.timeout)
                    v = bench.score(q.get("check", "exec"), ans, q)
                except Exception as e:            # noqa: BLE001
                    return {"target": t["id"], "id": q["id"], "family":
                            str(q["id"]).rsplit("--", 1)[-1].split("#")[0],
                            "verdict": "ERR", "error": str(e)[:160],
                            "wall_s": None, "trimmed": send_ctx != q["ctx"]}
                return {"target": t["id"], "id": q["id"],
                        "family": str(q["id"]).rsplit("--", 1)[-1]
                        .split("#")[0],
                        "verdict": v, "wall_s": round(wall, 2),
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "trimmed": trimmed, "answer": ans[:300]}
            with ThreadPoolExecutor(max_workers=args.parallel) as ex:
                for row in ex.map(one, sel):
                    fh.write(json.dumps(row) + "\n")
                    n_written += 1
            fh.flush()
            done = [json.loads(l) for l in out.read_text().splitlines()
                    if json.loads(l)["target"] == t["id"]]
            p = sum(1 for r in done if r["verdict"] == "PASS")
            print(f"[lane {t['id']}] {p}/{len(done)} PASS "
                  f"(trimmed={sum(1 for r in done if r['trimmed'])})",
                  flush=True)
    print(f"wrote {n_written} rows -> {out}")
    return 0


# ------------------------------------------------------------- report ----
def cmd_report(args):
    rows = []
    for j in args.jsonl:
        rows += [json.loads(l) for l in Path(j).read_text().splitlines()
                 if l.strip()]
    by_t = collections.defaultdict(list)
    for r in rows:
        by_t[r["target"]].append(r)
    ref = args.ref or next(iter(by_t))
    lines = [f"# {args.title}", ""]
    if ref not in by_t:
        ref = next(iter(by_t))
    reflines = {r["id"]: r for r in by_t[ref]}

    lines.append(f"| lane | n | pass | rate | p50 wall | p90 wall | "
                 f"tok/s (out) | vs {ref} (gain/loss) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    fams = sorted({r["family"] for r in rows})
    for t, rr in by_t.items():
        ok = [r for r in rr if r.get("wall_s") is not None]
        p = sum(1 for r in rr if r["verdict"] == "PASS")
        walls = sorted(r["wall_s"] for r in ok) or [0]
        cps = [r["completion_tokens"] / r["wall_s"] for r in ok
               if r.get("completion_tokens") and r["wall_s"]]
        gain = loss = 0
        if t != ref:
            for r in rr:
                o = reflines.get(r["id"])
                if o:
                    if r["verdict"] == "PASS" and o["verdict"] != "PASS":
                        gain += 1
                    elif r["verdict"] != "PASS" and o["verdict"] == "PASS":
                        loss += 1
        lines.append(
            f"| {t} | {len(rr)} | {p} | {p/len(rr):.0%} | "
            f"{statistics.median(walls):.2f}s | "
            f"{walls[int(0.9*len(walls))-1]:.2f}s | "
            f"{statistics.median(cps) if cps else 0:.1f} | "
            f"+{gain}/-{loss} |")
    lines += ["", "## Per family (pass/n)", "",
              "| lane | " + " | ".join(fams) + " |",
              "|---" * (len(fams) + 1) + "|"]
    for t, rr in by_t.items():
        cell = []
        for f in fams:
            g = [r for r in rr if r["family"] == f]
            cell.append(f"{sum(1 for r in g if r['verdict']=='PASS')}/"
                        f"{len(g)}" if g else "–")
        lines.append(f"| {t} | " + " | ".join(cell) + " |")
    trims = [r for r in rows if r.get("trimmed")]
    if trims:
        by = collections.defaultdict(list)
        for r in trims:
            by[r["target"]].append(r)
        lines += ["", "## Context scoping (trim mode)"]
        for t, rr in by.items():
            full = [r for r in by_t[t] if not r.get("trimmed")]
            wtrim = [r["wall_s"] for r in rr if r.get("wall_s")]
            wfull = [r["wall_s"] for r in full if r.get("wall_s")]
            tp = sum(1 for r in rr if r["verdict"] == "PASS")
            lines.append(
                f"- **{t}**: {len(rr)} questions ran scoped "
                f"(gold pre-check held); pass {tp}/{len(rr)}; "
                f"median wall {statistics.median(wtrim):.2f}s vs "
                f"full-ctx {statistics.median(wfull):.2f}s "
                f"on the same lane")
    md = "\n".join(lines) + "\n"
    Path(args.md).write_text(md)
    print(md)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--target", action="append", required=True)
    r.add_argument("--bench", default=str(BENCH_DEFAULT))
    r.add_argument("--per", type=int, default=20,
                   help="questions per family (0 = all)")
    r.add_argument("--parallel", type=int, default=4)
    r.add_argument("--timeout", type=float, default=180)
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("--jsonl", action="append", required=True)
    p.add_argument("--ref", default="")
    p.add_argument("--md", required=True)
    p.add_argument("--title", default="Bench lanes")
    p.set_defaults(func=cmd_report)
    args = ap.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
