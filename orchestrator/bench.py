"""qtrain bench — model-backend benchmark harness (SPEC §14c).

Re-runnable, configurable evaluation against any OpenAI-compatible
endpoint (our vLLM tier on nano0 by default, but --url works for cloud
endpoints too). Per (model, question, repeat): wall latency, streamed
tok/s (time-to-first-token and generation rate measured honestly from
the SSE stream), and a rule check that decides pass/fail per question.
Output: a markdown table (paste anywhere), --json/--csv for machines.

Defaults answer the questions that keep coming up: identity ("Who are
you?"), persona state ("How are you feeling?"), plus instruction
follow-through, JSON compliance, and a tiny world-model probe. Every
dimension is overridable via --config:

  {"targets": [{"name": "lora", "url": "http://nano0.local:8000",
                "models": ["kandi"]}],
   "questions": [{"id": "identity", "prompt": "Who are you?",
                  "check": "contains:kandi"}],
   "repeats": 3, "max_tokens": 64, "temperature": 0.0, "seed": 7}

check grammar (R13 — the bench IS the oracle harness, docs/ORACLES.md):
  contains:SUBSTR | regex:PATTERN | one_of:a,b | json | none
  exec                   — GRAPH EXECUTION tier (construction lane, 2026-12-02):
                           the question carries "ctx" (the WORLD block) and
                           "gold" (the reference IR program). The answer is
                           parsed and EXECUTED against the same closed-world
                           fixture; PASS iff every result channel matches the
                           gold execution (returned / emitted / graph deltas).
                           This is the strict oracle: string tricks can pass
                           regex: on a knowledge question, NOTHING passes
                           exec: without actually deriving the answer.
                           Requires the question to set ctx+gold; the runner
                           sends ctx in the SAME assistant-first shape the
                           training rows carry (serving format == training
                           format, or the number measures the seam).
  not:<check>              — negation (composition)
  rate:<check>/<lo>-<hi>   — fraction of REPEATS passing <check> must
                             land in [lo,hi] (behavioural dials: bleed
                             floors, self-name coverage, refusals)
rate: rows carry the measured fraction in "observed"; verdicts are
computed over the whole repeat group, not the first sample only.
"""
from __future__ import annotations

import csv
import hashlib
import math
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request

# deployment endpoints live in the corpora suite; this is last-resort only
DEFAULT_URLS = ["http://localhost:8000"]

# Mechanical fallback: persona-neutral capability probes. The task suite
# (identity/feeling/voice + endpoint urls) lives in corpora/bench/*.json
# per the SPEC §4b boundary — machinery ships no domain data.
DEFAULT_QUESTIONS = [
    {"id": "instruction",
     "prompt": "Reply with exactly one word: is 7 a prime number?",
     "check": "regex:^\\W*yes\\W*$"},
    {"id": "json",
     "prompt": "Respond with JSON only, keys mood and topic "
               "(short strings), about rain.",
     "check": "json"},
    {"id": "world",
     "prompt": "A coin is under a cup; I move the cup to the table. "
               "Where is the coin? One short sentence.",
     "check": "contains:cup"},
]


def _suite_field(key: str):
    """Corpora bench suites (all bench/*.json, name order) merged for one
    field. Best-effort: absent/broken corpora silently falls through to
    the mechanical defaults above. The merge is deliberate (new suite
    file = new trend ids, never a rewrite of pinned canonicals) BUT it
    silently redefines "the bench" when a peer adds a file — so the
    merged composition is LOUD at load (the STATUS §4 smell)."""
    try:
        from .config import corpora_dir
        d = corpora_dir() / "bench"
    except Exception:                              # noqa: BLE001
        return None
    if not d.is_dir():
        return None
    merged, found, parts = [], False, []
    for f in sorted(d.glob("*.json")):
        try:
            v = json.loads(f.read_text()).get(key)
        except (ValueError, OSError):
            continue
        if v:
            merged.extend(v)
            parts.append(f"{f.name}({len(v)})")
            found = True
    if key == "questions" and len(parts) > 1:
        print(f"bench: suite merged from {' + '.join(parts)} "
              f"= {len(merged)} questions", file=sys.stderr)
    return merged if found else None


def suite_questions() -> list[dict] | None:
    return _suite_field("questions")


def suite_urls() -> list[str] | None:
    return _suite_field("urls")


def _req(url: str, body: dict | None = None, timeout: float = 120,
         stream: bool = False):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data,
                               headers={"Content-Type": "application/json"},
                               method="POST" if body else "GET")
    if stream:
        # caller owns the socket (SSE iteration needs it open)
        return urllib.request.urlopen(r, timeout=timeout)
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read())


def engine_fingerprint(entry: dict) -> str:
    """RUNTIMES §5A runtime fingerprint: the deterministic digest of one
    engine-DECLARED model entry. Whatever `/v1/models` declares IS the
    fingerprint input — fields the engine does not expose are simply not
    there (honest absence; nothing fabricated). Same bytes -> same
    fingerprint; one byte different -> a different fingerprint (the
    raw-bytes law). Cross-runtime numbers mix silently without it."""
    return hashlib.sha256(
        json.dumps(entry, sort_keys=True, default=str).encode()
    ).hexdigest()


def discover(urls: list[str]) -> list[dict]:
    """One target per (url, model) — the engine IS the truth: whatever
    /v1/models answers is benchmarkable. Offline endpoints are skipped.
    Each target carries the engine fingerprint + the raw entry (RUNTIMES
    §5A): the rows can only be compared when the runtime is known."""
    targets = []
    for url in urls:
        base = url.rstrip("/")
        try:
            data = _req(f"{base}/v1/models", timeout=6)["data"]
        except Exception as e:
            print(f"bench: {base} skipped ({_short(e)})", file=sys.stderr)
            continue
        for m in data:
            mid = m["id"]
            targets.append({"name": base.split("//")[1].split(":")[0],
                            "url": base, "model": mid,
                            "engine_fp": engine_fingerprint(m),
                            "engine_entry": m})
    return targets


def _short(e: Exception) -> str:
    return f"{type(e).__name__}: {str(e)[:80]}"


def chat_stream(url: str, model: str, prompt: str, *, max_tokens: int,
                temperature: float, seed: int | None,
                timeout: float, no_think: bool = False,
                ctx: str | None = None,
                ctx_shape: str = "assistant") -> tuple[str, float, float, float]:
    """Returns (text, wall_s, ttft_s, tok_per_s) using the SSE stream.
    no_think (probe-verified on BOTH engines, 2026-11-30): hybrid
    thinkers (Qwen3.5) otherwise fill `reasoning_content` and return
    EMPTY `content` — a tier-1 instrument must not grade the silent
    budget-starved variant of that as a model FAIL.
    ctx (exec tier): shape MUST match the training rows, or the bench
    grades the prompt seam instead of the model:
      ctx_shape="assistant" (legacy): leading assistant ctx + user ask
      ctx_shape="user": ctx + "\n\n" + ask in ONE user turn, matching
      user-shape training rows where only the final assistant gold is
      supervised (loss-mask law)."""
    if ctx and ctx_shape == "user":
        messages = [{"role": "user", "content": ctx + "\n\n" + prompt}]
    else:
        messages = ([{"role": "assistant", "content": ctx}] if ctx else [])
        messages.append({"role": "user", "content": prompt})
    body = {"model": model,
            "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature,
            "stream": True}
    if no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if seed is not None:
        body["seed"] = seed
    t0 = time.perf_counter()
    parts: list[str] = []
    ttft = None
    n_chunks = 0
    resp = _req(f"{url}/v1/chat/completions", body, timeout=timeout,
                stream=True)
    try:
        for raw in resp:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except ValueError:
                continue
            delta = (d.get("choices") or [{}])[0].get("delta") or {}
            piece = delta.get("content") or ""
            if piece and ttft is None:
                ttft = time.perf_counter() - t0
            if piece:
                n_chunks += 1
            parts.append(piece)
    finally:
        resp.close()
    wall = time.perf_counter() - t0
    # tok/s is only honest when there were enough chunks to divide;
    # a 1-token answer makes the decode window ~0 and fakes 3000+ tok/s
    tps = (n_chunks / (wall - ttft)
           if ttft and wall > ttft and n_chunks >= 4 else 0.0)
    return "".join(parts), wall, (ttft or wall), tps


import pathlib

_ENGINE = None


def _engine():
    """Lazy load of the closed-world IR engine (src/ir-compile.py +
    src/ir-check-scenarios.py — the SAME fixture that gold-verifies
    every training row at bundle time). An exec-tier verdict computed
    by an interpreter other than the one that minted the golds would
    measure the seam, not the model.
    BENCH_SRC (2026-12-02): the stage pods ship this module + the src
    trio as file inputs; when relocated, the trio sits next to
    bench.py, not two dirs up. One scorer, both worlds — the pod must
    grade with the EXACT code that grades locally."""
    global _ENGINE
    if _ENGINE is None:
        import importlib.machinery
        import importlib.util
        env = __import__("os").environ.get("BENCH_SRC", "").strip()
        root = (pathlib.Path(env) if env else
                pathlib.Path(__file__).resolve().parents[1] / "src")

        def _load(name, fn):
            path = root / fn
            spec = importlib.util.spec_from_file_location(
                name, str(path),
                loader=importlib.machinery.SourceFileLoader(name, str(path)))
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m
        _ENGINE = (_load("bench_ir", "ir-compile.py"),
                   _load("bench_chk", "ir-check-scenarios.py"))
    return _ENGINE


_STMT_START = re.compile(
    r"^(EVENT|TYPE|CAPABILITY|READ|MATCH|BIND|WRITE|DELETE|EACH|IF|RETURN"
    r"|CALL|EMIT|ASK|GOAL|ASSERT)\b", re.M)


def extract_program(text: str) -> str:
    """Model answer -> candidate IR program. Markdown fences stripped,
    leading prose cut at the first statement keyword (CASED — chatter
    rarely spells READ/RETURN in caps), then the TAIL is settled by the
    parser itself: try the full remainder, else shrink dot-by-dot until
    it parses. (First-then-last-dot heuristics died on real golds: a
    'Sure! READ...' lead has RETURN line-started on line 2, and EACH
    bodies end '...my:?v). }' — cutting at the last dot drops the brace.)
    Packaging is generous; semantics stay zero-tolerant: what survives
    gets EXECUTED, and anything that fails to parse or execute scores
    as the wrong answer."""
    irmod, _chk = _engine()
    t = text.strip()
    f = re.search(r"```(?:[a-zA-Z]+)?\n(.*?)```", t, re.S)
    if f:
        t = f.group(1).strip()
    anywhere = re.search(
        r"\b(?:EVENT|TYPE|CAPABILITY|READ|MATCH|BIND|WRITE|DELETE|EACH"
        r"|IF|RETURN|CALL|EMIT|ASK|GOAL|ASSERT)\b", t)
    start = _STMT_START.search(t)
    for m in (anywhere, start):                  # ANYWHERE first: a
        if not m:                                # line-start RETURN can
            continue                             # hide a prose-lead READ
        cand_full = t[m.start():]
        dots = [i for i, c in enumerate(cand_full) if c == "."][-40:]
        for cut in [len(cand_full)] + dots[::-1]:
            cand = cand_full[:cut]
            try:
                irmod.parse(cand)
                return cand
            except Exception:                    # noqa: BLE001 — shrink on
                continue
    return ""


def _channels(ctx: str, program: str) -> dict:
    """Execute program against ctx on a FRESH fixture; returns the
    full run() delta. Raises on parse/execute — caller decides whose
    fault that is (broken row '?' vs broken answer 'FAIL')."""
    irmod, _chkmod = _engine()
    _chk = _chkmod
    doc = irmod.parse(ctx + "\n" + program)
    return _chk.Fixture().run(doc)


def _exec_primitive(text: str, q: dict) -> str:
    ctx, gold = q.get("ctx"), q.get("gold")
    if not ctx or not gold:
        return "?"
    try:
        want = _channels(ctx, gold)
    except Exception:                          # noqa: BLE001
        return "?"                             # the ROW is broken
    prog = extract_program(text)
    if not prog:
        return "FAIL"                          # no program in the answer
    try:
        got = _channels(ctx, prog)
    except Exception:                          # noqa: BLE001
        return "FAIL"                          # unparseable / underivable
    # equality mirrors check_record's law: emitted + graph deltas compare
    # sorted-by-repr (row order is ctx-order); returned compares EXACTLY
    # (hop-ladder pairs are ordered); a program that WRITES what the gold
    # does not is not equivalent, however pretty it returns.
    if sorted(want["emitted"], key=repr) != sorted(got["emitted"], key=repr):
        return "FAIL"
    if want["returned"] != got["returned"]:
        return "FAIL"
    for key in ("world_add", "world_delete", "memory_add", "memory_delete"):
        if sorted(want[key], key=repr) != sorted(got[key], key=repr):
            return "FAIL"
    return "PASS"


def _semantic_primitive(text: str, q: dict) -> str:
    """Controlled domain-NL assertion + optional round-trip value check.
    q fields: expected_terms (all required, case-insensitive), expected_any
    (at least one), forbidden_terms, forbid_regex, and optional
    round_trip_values (all required as normalized tokens). This is an
    assertion oracle, not a free-prose judge; builder golds are also
    round-trip parsed against Fixture execution channels."""
    low = (text or "").lower()
    for term in q.get("expected_terms") or []:
        if str(term).lower() not in low:
            return "FAIL"
    any_terms = q.get("expected_any") or []
    if any_terms and not any(str(t).lower() in low for t in any_terms):
        return "FAIL"
    for term in q.get("forbidden_terms") or []:
        if str(term).lower() in low:
            return "FAIL"
    pat = q.get("forbid_regex")
    if pat:
        try:
            if re.search(str(pat), text.strip(), re.I | re.S):
                return "FAIL"
        except re.error:
            return "?"
    return "PASS"


def _primitive(check: str, text: str, q: dict | None = None) -> str:
    """Single-sample oracle primitives (R13). Composed by score().
    q (optional) is the FULL question dict — the exec tier needs its
    ctx+gold fixtures; string-only checks ignore it."""
    if text.startswith("ERROR:") and check != "none":
        # transport failures must NEVER be vacuous passes: a not: check
        # is trivially true against an error string (caught red-handed
        # by the first dead-tunnel bench — two "3/3" from refusals)
        return "FAIL"
    if check.startswith("not:"):
        inner = _primitive(check[4:], text, q)
        return {"PASS": "FAIL", "FAIL": "PASS"}.get(inner, inner)
    if check == "exec":
        return _exec_primitive(text, q)
    if check == "semantic":
        return _semantic_primitive(text, q or {})
    if check.startswith("contains:"):
        return "PASS" if check[9:].lower() in text.lower() else "FAIL"
    if check.startswith("regex:"):
        try:
            return ("PASS" if re.match(check[6:], text.strip(), re.I | re.S)
                    else "FAIL")
        except re.error:
            return "?"
    if check.startswith("one_of:"):
        low = text.lower()
        return ("PASS" if any(w in low for w in check[7:].split(","))
                else "FAIL")
    if check == "json":
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return "FAIL"
        try:
            json.loads(m.group(0))
            return "PASS"
        except ValueError:
            return "FAIL"
    if check.startswith("json_keys:"):
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return "FAIL"
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            return "FAIL"
        keys = check[10:].split(",")
        return ("PASS" if all(k.strip() in obj for k in keys) else "FAIL")
    if check.startswith("not_contains:"):
        return "FAIL" if check[13:].lower() in text.lower() else "PASS"
    if check.startswith("max_len:"):
        return "PASS" if len(text.strip()) <= int(check[8:]) else "FAIL"
    if check == "nonempty":
        return "PASS" if text.strip() else "FAIL"
    return "—"


def score(check: str, text_or_texts, q: dict | None = None) -> str:
    """Verdict for a question. Plain checks grade the (first) sample;
    rate:<inner>/<lo>-<hi> grades the FRACTION of repeated samples
    passing <inner> — the behavioural-dial primitive (ORACLES.md R13)."""
    texts = ([text_or_texts] if isinstance(text_or_texts, str)
             else list(text_or_texts))
    if not texts:
        return "—"
    first = texts[0]
    if check.startswith("rate:"):
        spec = check[5:]
        inner, _, bound = spec.rpartition("/")
        try:
            lo, _, hi = bound.partition("-")
            lo, hi = float(lo), float(hi)
        except ValueError:
            return "?"
        hits = sum(1 for t in texts if _primitive(inner, t, q) == "PASS")
        frac = hits / len(texts)
        return "PASS" if lo <= frac <= hi else "FAIL"
    return _primitive(check, first, q)


def rate_observed(check: str, texts, q: dict | None = None) -> float | None:
    """The measured fraction for rate: questions (debug/plotting)."""
    if not check.startswith("rate:") or not texts:
        return None
    inner, _, _ = check[5:].rpartition("/")
    return round(sum(1 for t in texts if _primitive(inner, t, q) == "PASS")
                 / len(texts), 3)


def score_all(check: str, texts, q: dict | None = None) -> list[str]:
    """Per-sample verdicts (for rate: groups, the INNER check)."""
    inner = (check[5:].rpartition("/")[0] if check.startswith("rate:")
             else check)
    return [_primitive(inner, t, q) for t in texts]


def normalize_url(base: str) -> str:
    """ONE accepted shape for every caller, whichever the user typed.
    The cross-tool trap (bench wanted the BARE base, synth wanted a
    /v1 suffix — the wrong shape 404s or worse, silently) dies here:
    bare base, /v1, or the full /v1/chat/completions endpoint all
    normalize to the bare base chat_stream expects."""
    u = base.strip().rstrip("/")
    for suffix in ("/chat/completions", "/v1"):
        if u.endswith(suffix):
            u = u[: -len(suffix)].rstrip("/")
    return u


def _inner_regexes(check: str):
    """The regex pattern a (possibly composed) check contains, if any.
    Alternation is REGEX syntax, not a check separator — never split
    on '|' (the canonical regex:READ|MATCH|BIND|RETURN is ONE pattern)."""
    c = check
    for _ in range(2):                      # not: / rate: wrappers
        if c.startswith("not:"):
            c = c[4:]
        elif c.startswith("rate:"):
            c = c[5:].rpartition("/")[0]
    while c.startswith("not:"):
        c = c[4:]
    return [c[6:]] if c.startswith("regex:") else []


def lint_suite(questions) -> list[str]:
    """Loader lint (the bench v2 incidents, mechanized): an impossible
    rate: range grades silently forever (the /33-100 fraction-scale
    bug), and a bad regex returns '?' per sample instead of naming
    itself. Both are suite-authoring errors, not data — catch them at
    LOAD, naming the question. Regex ANCHORING is documented law
    (re.match: prefix-shaped golds need .*); lint cannot know a
    question's gold, so authoring stays human — this catches what is
    provably broken."""
    errors = []
    for q in questions:
        check = q.get("check", "none")
        qid = q.get("id", "?")
        if check == "exec":
            if not q.get("ctx") or not q.get("gold"):
                errors.append(f"{qid}: exec check needs ctx + gold fields")
            else:
                try:
                    got = _channels(q["ctx"], q["gold"])
                    if (got["returned"] is None and not got["emitted"]
                            and not any(got[k] for k in
                                        ("world_add", "world_delete",
                                         "memory_add", "memory_delete"))):
                        errors.append(
                            f"{qid}: exec gold yields no observable channel")
                except Exception as e:                 # noqa: BLE001
                    errors.append(f"{qid}: exec gold does not execute: "
                                  f"{type(e).__name__}: {e}")
        if check == "semantic":
            if not (q.get("expected_terms") or q.get("expected_any")):
                errors.append(f"{qid}: semantic check needs expected_terms "
                              "or expected_any")
            pat = q.get("forbid_regex")
            if pat:
                try:
                    re.compile(pat)
                except re.error as e:
                    errors.append(f"{qid}: forbid_regex {pat!r}: {e}")
        if check.startswith("rate:"):
            _, _, bound = check.rpartition("/")
            lo_s, _, hi_s = bound.partition("-")
            try:
                lo, hi = float(lo_s), float(hi_s)
                if not (0.0 <= lo <= hi <= 1.0):
                    errors.append(f"{qid}: rate bounds {bound!r} are "
                                  "FRACTION scale (0.0-1.0) — an "
                                  "impossible range grades FAIL forever")
            except ValueError:
                errors.append(f"{qid}: rate bounds {bound!r} unparseable")
        for pat in _inner_regexes(check):
            try:
                re.compile(pat)
            except re.error as e:
                errors.append(f"{qid}: regex {pat!r}: {e}")
    return errors


def preflight(targets) -> None:
    """Fail fast, fail LOUD: a dead tunnel used to burn a whole bench
    run and return a table of ERROR-shaped 'verdicts' (one such run
    reported proud '3/3' rows built from connection refusals). One
    /v1/models call per distinct URL before any question loop; a dead
    endpoint is a TRANSPORT finding, never a model result."""
    for base in dict.fromkeys(t["url"] for t in targets):
        try:
            _req(f"{base}/v1/models", timeout=8)
        except Exception as e:
            raise SystemExit(
                f"bench preflight: no engine answers at {base} "
                f"({_short(e)}) — tunnel down or pod replaced? "
                f"Fix the endpoint; a dead socket is not a measurement.")


def run(config: dict, sink: list | None = None) -> list[dict]:
    urls = [normalize_url(u) for u in
            (config.get("urls") or suite_urls() or DEFAULT_URLS)]
    targets = config.get("targets") or discover(urls)
    targets = [{**t, "url": normalize_url(t["url"])} for t in targets]
    questions = config.get("questions") or suite_questions() \
        or DEFAULT_QUESTIONS
    problems = lint_suite(questions)
    if problems:
        raise ValueError("bench suite lint: " + "; ".join(problems))
    if config.get("preflight", True):
        preflight(targets)
    repeats = int(config.get("repeats", 3))
    max_tokens = int(config.get("max_tokens", 64))
    temperature = float(config.get("temperature", 0.0))
    # hybrid thinkers fill reasoning_content and leave content empty;
    # --no-think sends the template toggle (probe-verified engine-neutral)
    no_think = bool(config.get("no_think", False))
    seed = config.get("seed", 7)
    timeout = float(config.get("timeout", 120))

    rows = []
    for t in targets:
        for q in questions:
            lat, tps, ttfts, texts = [], [], [], []
            for _ in range(repeats):
                try:
                    text, wall, ttft, rate = chat_stream(
                        t["url"], t["model"], q["prompt"],
                        max_tokens=int(q.get("max_tokens", max_tokens)),
                        temperature=temperature, seed=seed, timeout=timeout,
                        no_think=no_think, ctx=q.get("ctx"),
                        ctx_shape=q.get("ctx_shape", "assistant"))
                except Exception as e:
                    text, wall, ttft, rate = f"ERROR: {_short(e)}", 0, 0, 0
                lat.append(wall); tps.append(rate); ttfts.append(ttft)
                texts.append(text.strip())
            verdicts = score_all(q.get("check", "none"), texts, q)
            verdict = score(q.get("check", "none"), texts, q)
            rows.append({
                "host": t["name"], "model": t["model"], "q": q["id"],
                "fp": t.get("engine_fp", ""),
                "pass": verdict, "passes": sum(v == "PASS"
                                               for v in verdicts),
                "repeats": repeats,
                "observed": rate_observed(q.get("check", "none"), texts, q),
                "tok_s_med": round(statistics.median(tps), 1),
                "ttft_med": round(statistics.median(ttfts), 2),
                "wall_med": round(statistics.median(lat), 2),
                "answer": texts[0][:120],
            })
            if sink is not None:
                # FULL text, every sample: the 60-char table cell and
                # 120-char row field once cost a wrong diagnosis (a
                # truncation hid that the "bleed" answer was complete).
                sink.append({"host": t["name"], "model": t["model"],
                             "q": q["id"], "check": q.get("check", "none"),
                             "verdict": verdict,
                             "passes": sum(v == "PASS" for v in verdicts),
                             "answers": texts})
            print(f"  {t['model']:>18} / {q['id']:<10} "
                  f"{verdicts.count('PASS')}/{repeats} "
                  f"{statistics.median(tps):5.1f} tok/s", file=sys.stderr)
    return rows


def table(rows: list[dict]) -> str:
    head = ("| host | model | question | pass | tok/s | TTFT s | "
            "answer |")
    sep = "|---|---|---|---|---|---|---|"
    lines = [head, sep]
    for r in rows:
        lines.append(
            f"| {r['host']} | {r['model']} | {r['q']} | "
            f"{r['passes']}/{r['repeats']} | {r['tok_s_med']} | "
            f"{r['ttft_med']} | {r['answer'][:60].replace('|', '!')} |")
    # per-model rollup
    models = sorted({(r["model"], r["host"]) for r in rows})
    lines.append("")
    lines.append("| model | identity | checks | tok/s (med) |")
    lines.append("|---|---|---|---|")
    for m, h in models:
        rs = [r for r in rows if r["model"] == m]
        ident = next((r["pass"] for r in rs if r["q"] == "identity"), "—")
        tot = sum(1 for r in rs if r["pass"] != "—")
        ok = sum(1 for r in rs if r["pass"] == "PASS")
        rates = [r["tok_s_med"] for r in rs if r["tok_s_med"] > 0]
        avg = round(statistics.median(rates), 1) if rates else 0
        lines.append(f"| {m} | {ident} | {ok}/{tot} | {avg} |")
    return "\n".join(lines)


def wilson_ci(passes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial rate. With n=40 per bucket a
    70% observed rate spans ~54-82% — the CI is the honest headline,
    never the point estimate alone."""
    if n == 0:
        return (0.0, 1.0)
    p = passes / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(max(0.0, ctr - half), 4), round(min(1.0, ctr + half), 4))


def mcnemar_exact(a_pass: set, b_pass: set, ids) -> dict:
    """The PAIRED test for two bench receipts: only DISCORDANT rows
    (a-pass/b-fail vs a-fail/b-pass) carry evidence of a shift — two
    noisy per-bucket percentages are not a paired comparison, this is.
    Exact binomial on the smaller discordant count (math.comb, stdlib:
    no scipy on the lane)."""
    a_only = sum(1 for i in ids if i in a_pass and i not in b_pass)
    b_only = sum(1 for i in ids if i not in a_pass and i in b_pass)
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0}
    tail = sum(math.comb(n, k)
               for k in range(min(a_only, b_only) + 1)) / 2 ** n
    return {"a_only": a_only, "b_only": b_only,
            "p": round(min(1.0, 2 * tail), 4)}


def compare_receipts(a: dict, b: dict, label: str = "adapter",
                     allow_card_mismatch: bool = False,
                     allow_engine_mismatch: bool = False) -> dict:
    """Paired exec-bench comparison of two serve_bench receipts (the
    v1-vs-v2 seam). Rows pair BY ID — identical eval bytes is the whole
    point — and the shift claim is McNemar, not rate arithmetic.
    CARD-FINGERPRINT LAW (2026-12-02): temp-0 seed-7 outputs drift
    ~±10% across card families (996ed2 abstain 52.5% on a PRO-4000 vs
    97ce14 42.5% on an Ada, identical requests), so a cross-card pair
    REFUSES unless explicitly allowed. Unknown/legacy cards (no gpu
    field) pass with a warning field, never silently."""
    card_a, card_b = a.get("gpu", ""), b.get("gpu", "")
    if card_a and card_b and card_a != card_b and not allow_card_mismatch:
        raise ValueError(f"card mismatch {card_a!r} vs {card_b!r}: pair on "
                         "the same card family or pass --allow-card-mismatch "
                         "(temp-0 seed-7 drifts ~±10% across families)")
    # ENGINE-FINGERPRINT LAW (RUNTIMES §5A): the card law's runtime
    # sibling — a receipt pair measured on DIFFERENT engines refuses
    # (cross-runtime numbers silently mix); absence passes with a
    # disclosed note, never silently, never a block (grade history).
    fp_a, fp_b = a.get("engine_fp", ""), b.get("engine_fp", "")
    if fp_a and fp_b and fp_a != fp_b and not allow_engine_mismatch:
        raise ValueError(
            f"engine fingerprint mismatch {fp_a[:12]}… vs {fp_b[:12]}…: "
            "the runtime changed between receipts — pair on the same "
            "engine or pass --allow-engine-mismatch (RUNTIMES §5A)")
    if fp_a == fp_b and fp_a:
        fp_note = ""
    elif fp_a or fp_b:
        fp_note = ("one receipt lacks an engine fingerprint "
                   "(legacy or unknown runtime)")
    else:
        fp_note = "both receipts lack engine fingerprints (legacy)"
    ra = a["bench"][label]["rows"]
    rb = b["bench"][label]["rows"]
    ia = {r["id"]: r for r in ra}
    ib = {r["id"]: r for r in rb}
    shared = sorted(set(ia) & set(ib))
    per: dict = {}
    for i in shared:
        bucket = ia[i].get("bucket") or i.rsplit("-", 1)[0]
        cell = per.setdefault(bucket, {"a": set(), "b": set(), "ids": []})
        cell["ids"].append(i)
        if ia[i]["verdict"] == "PASS":
            cell["a"].add(i)
        if ib[i]["verdict"] == "PASS":
            cell["b"].add(i)
    out = {"a_gpu": card_a, "b_gpu": card_b, "label": label,
           "a_engine_fp": fp_a, "b_engine_fp": fp_b,
           "engine_fp_note": fp_note,
           "paired_rows": len(shared), "per_bucket": {}}
    for bucket, cell in sorted(per.items()):
        ids = cell["ids"]
        na, nb = len(cell["a"]), len(cell["b"])
        out["per_bucket"][bucket] = {
            "n": len(ids), "a_pass": na, "b_pass": nb,
            "a_rate": round(na / len(ids), 3),
            "b_rate": round(nb / len(ids), 3),
            "a_ci95": wilson_ci(na, len(ids)),
            "b_ci95": wilson_ci(nb, len(ids)),
            "mcnemar": mcnemar_exact(cell["a"], cell["b"], ids)}
    a_all = {i for i in shared if ia[i]["verdict"] == "PASS"}
    b_all = {i for i in shared if ib[i]["verdict"] == "PASS"}
    out["overall"] = {"a_pass": len(a_all), "b_pass": len(b_all),
                      "n": len(shared),
                      "mcnemar": mcnemar_exact(a_all, b_all, shared)}
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="qtrain bench")
    ap.add_argument("--config", help="json config (targets/questions/params)")
    ap.add_argument("--url", action="append", help="endpoint(s), repeatable")
    ap.add_argument("--model", action="append",
                    help="pin model ids (with --url); repeatable")
    ap.add_argument("--question", action="append",
                    help='"id|prompt|check" override, repeatable '
                         "(check: contains:X regex:P one_of:a,b json none)")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--no-think", dest="no_think", action="store_true",
                    help="send chat_template_kwargs enable_thinking=false "
                         "(hybrid thinkers: content is EMPTY without it)")
    ap.add_argument("--json", dest="json_out", help="write full rows json")
    ap.add_argument("--answers", dest="answers_out",
                    help="write FULL per-sample answers as jsonl "
                         "(the table truncates; forensics needs the rest)")
    ap.add_argument("--no-preflight", dest="preflight", action="store_false",
                    help="skip the live-engine probe (offline replay only)")
    ap.add_argument("--csv", dest="csv_out", help="write rows csv")
    ap.add_argument("--record", action="store_true",
                    help="persist to the eval-history ledger (SPEC 13am)")
    ap.add_argument("--run", default="",
                    help="artifact run_id to key the recording on "
                         "(implies --record)")
    ap.add_argument("--compare", nargs=2, metavar=("RECEIPT_A", "RECEIPT_B"),
                    help="paired McNemar comparison of two serve-bench "
                         "receipts (identical eval bytes; rows pair by "
                         "id). Cross-card pairs REFUSE — the ±10%% "
                         "card-noise law — unless --allow-card-mismatch")
    ap.add_argument("--compare-label", default="adapter",
                    help="which served label inside each receipt to "
                         "pair on (base|adapter)")
    ap.add_argument("--allow-card-mismatch", action="store_true",
                    help="compare across card families knowingly")
    ap.add_argument("--allow-engine-mismatch", action="store_true",
                    help="compare across engine fingerprints knowingly "
                         "(RUNTIMES §5A runtime law)")
    args = ap.parse_args(argv)

    if args.compare:                      # pure-local mode: no endpoint
        a = json.loads(open(args.compare[0]).read())
        b = json.loads(open(args.compare[1]).read())
        try:
            print(json.dumps(compare_receipts(
                a, b, args.compare_label, args.allow_card_mismatch,
                args.allow_engine_mismatch),
                indent=1))
        except ValueError as e:
            print(f"compare refused: {e}", file=sys.stderr)
            return 2
        return 0

    config: dict = {}
    if args.config:
        config = json.loads(open(args.config).read())
    if args.url:
        if args.model:
            config["targets"] = [{"name": u.split("//")[1].split(":")[0],
                                  "url": u.rstrip("/"), "model": m}
                                 for u in args.url for m in args.model]
        else:
            config["urls"] = args.url
    if args.question:
        qs = []
        for spec in args.question:
            bits = spec.split("|")
            if len(bits) < 3:
                print(f"bad --question {spec!r} (need id|prompt|check)",
                      file=sys.stderr)
                return 2
            qs.append({"id": bits[0], "prompt": bits[1],
                       "check": bits[2]})
        config["questions"] = qs
    for key, val in (("repeats", args.repeats),
                     ("max_tokens", args.max_tokens),
                     ("temperature", args.temperature)):
        if val is not None:
            config[key] = val
    config["preflight"] = args.preflight
    if args.no_think:
        config["no_think"] = True

    print("bench: running...", file=sys.stderr)
    sink: list = [] if args.answers_out else None
    try:
        rows = run(config, sink=sink)
    except ValueError as e:              # suite lint: authoring error,
        print(f"bench: {e}", file=sys.stderr)   # clean exit, no traceback
        return 2
    if args.answers_out:
        with open(args.answers_out, "w") as f:
            for rec in sink:
                f.write(json.dumps(rec) + "\n")
    print(table(rows))
    if args.record or args.run:
        from .config import ROOT as _ROOT
        from .ledger import Ledger
        led = Ledger(_ROOT / "state" / "ledger.db")
        for (m, h) in sorted({(r["model"], r["host"]) for r in rows}):
            led.record_eval(m, [r for r in rows if r["model"] == m
                                and r["host"] == h],
                            run_id=args.run, host=h,
                            target=config.get("target", "chat"))
        print(f"bench: recorded eval history for "
              f"{len({r['model'] for r in rows})} model(s)", file=sys.stderr)
    if args.json_out:
        open(args.json_out, "w").write(json.dumps(rows, indent=1))
    if args.csv_out:
        with open(args.csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
