#!/usr/bin/env python3
"""ask_kb — a working example of querying the construction model.

The model is CLOSED-WORLD and SHAPE-LOCKED (by design — that's what
bought the 46/227 with zero hallucinated standards): every question
must arrive as  [assistant: graph ctx]  [user: question]  with
temp 0 / seed 7 / enable_thinking off. A bare question without its
ctx returns pattern soup ("MATCH IN SENTENCE: {...}") — that is the
documented abstain-adjacent failure shape, not a server bug.

This tool wraps the exact receipt shape and PROVES the round trip:
answer -> graded by the same exec oracle the bench receipts use ->
executed against the ctx to print the actual value.

Usage:
  tools/ask_kb.py                          # first bench question
  tools/ask_kb.py --pick qa --n 3          # 3 graph-qa questions
  tools/ask_kb.py --id w10--qa#1940        # one question by id (substring)
  tools/ask_kb.py --question "..." --ctx-file graph.iq    # your own graph
  tools/ask_kb.py --list                   # what the endpoint serves

  --url default http://nano1.local:8000   --model auto-detect
        (prefers construction-360m-v4, falls back to -v3)
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # orchestrator package


def _post(url: str, body: dict, timeout: float = 180) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _get(url: str, timeout: float = 15) -> dict:
    # e5f09e law: /v1/models is GET-only — POSTing it returns 405 while
    # a HEALTHY engine answers; only completions are POST.
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def pick_model(url: str, want: str) -> str:
    d = _get(f"{url}/v1/models")
    ids = [m["id"] for m in d.get("data", [])]
    if want and want != "auto":
        return want
    for cand in ("construction-360m-v4", "construction-360m-v3"):
        if cand in ids:
            return cand
    raise SystemExit(f"no construction model at {url}; serving: {ids}")


def ask(url: str, model: str, ctx: str, question: str) -> str:
    """THE receipt shape — byte-for-byte what serve_bench grades."""
    body = {"model": model,
            "messages": ([{"role": "assistant", "content": ctx}] if ctx
                         else []) + [{"role": "user",
                                      "content": question}],
            "temperature": 0, "seed": 7, "max_tokens": 640,
            "chat_template_kwargs": {"enable_thinking": False}}
    d = _post(f"{url}/v1/chat/completions", body)
    return d["choices"][0]["message"]["content"].strip()


def grade_and_run(ctx: str, gold: str, answer: str):
    """Full-circle proof with the workstation's OWN bench engine (the
    same fixture that minted the gold): verdict + executed values."""
    from orchestrator import bench
    verdict = bench.score("exec", answer, {"ctx": ctx, "gold": gold})
    human = None
    try:
        prog = bench.extract_program(answer) or answer
        d = bench._channels(ctx, prog)
        got = []
        for ch in ("returned", "emitted"):
            v = d.get(ch)
            if isinstance(v, str):
                got.append(v)
            elif v:
                got += [str(x) for x in v]
        human = "; ".join(got)[:300] or None
    except Exception:                          # noqa: BLE001
        pass
    return verdict, human


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://nano1.local:8000")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--bench", default=str(ROOT.parent / "corpora" /
                                           "bench" / "construction.json"))
    ap.add_argument("--id", help="question id substring")
    ap.add_argument("--pick", help="family substring (qa, cfkg, each, "
                                   "hops, xdocs, abstain)")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--question", help="free-form question (pair with "
                                       "--ctx-file)")
    ap.add_argument("--ctx-file", help="path to an .iq graph file used "
                                       "as the assistant preamble")
    ap.add_argument("--list", action="store_true", help="list models")
    args = ap.parse_args()

    model = pick_model(args.url, args.model)
    if args.list:
        print(json.dumps(_get(f"{args.url}/v1/models")["data"], indent=1)[:600])
        return 0
    if args.question:
        ctx = (Path(args.ctx_file).read_text() if args.ctx_file else "")
        print(f"[model {model}]\nQ: {args.question}\nA:\n{ask(args.url, model, ctx, args.question)}")
        return 0
    qs = json.loads(Path(args.bench).read_text())["questions"]
    if args.id or args.pick:      # widen default: v2 superset may hold it
        v2 = Path(args.bench).with_name("construction-v2.json")
        if v2.is_file():
            seen = {q["id"] for q in qs}
            qs += [q for q in json.loads(v2.read_text())["questions"]
                   if q["id"] not in seen]
    if args.id:
        sel = [q for q in qs if args.id in q["id"]]
    elif args.pick:
        sel = [q for q in qs if args.pick in q["id"]]
    else:
        sel = [q for q in qs if "--qa" in q["id"]] or qs
    if not sel:
        raise SystemExit(f"no bench questions match {args.id or args.pick}")
    for q in sel[:args.n]:
        a = ask(args.url, model, q["ctx"], q["prompt"])
        v, vals = grade_and_run(q["ctx"], q["gold"], a)
        print(f"\n=== {q['id']}  [{v}] ===")
        print(f"Q:    {q['prompt']}")
        print(f"A:    {a[:400]}")
        if v == "PASS" and vals:
            print(f"VALUE: {vals}")
        elif q.get("gold"):
            print(f"GOLD:  {q['gold'][:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
