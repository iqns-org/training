"""bench oracle grammar (ORACLES.md R13): primitives, composition,
repeat-group rate verdicts — pure, no network."""
from orchestrator import bench


def test_primitives():
    assert bench.score("contains:Kandi", "I'm Kandi.") == "PASS"
    assert bench.score("contains:kandi", "nope") == "FAIL"
    assert bench.score("regex:^\\W*yes\\W*$", "  Yes! ") == "PASS"
    assert bench.score("regex:(", "anything") == "?"        # bad pattern
    assert bench.score("one_of:cup,table", "under the TABLE") == "PASS"
    assert bench.score("json", 'here {\"a\": 1}') == "PASS"
    assert bench.score("json", "no braces") == "FAIL"
    assert bench.score("none", "whatever") == "—"


def test_semantic_check_controlled_nl_and_lint():
    q = {"id": "s1", "prompt": "explain", "check": "semantic",
         "expected_terms": ["Alpha", "b"], "forbid_regex": r"\bMATCH\s+IN\b"}
    assert bench.score("semantic", "The graph derives: Alpha; b.", q) == "PASS"
    assert bench.score("semantic", "The graph derives: Alpha.", q) == "FAIL"
    assert bench.score("semantic", "MATCH IN <urn:kb:world> { }", q) == "FAIL"
    bad = {"id": "s2", "prompt": "p", "check": "semantic"}
    assert any("semantic" in e for e in bench.lint_suite([bad]))
    bad2 = {"id": "s3", "prompt": "p", "check": "semantic",
            "expected_terms": ["x"], "forbid_regex": "("}
    assert any("forbid_regex" in e for e in bench.lint_suite([bad2]))


def test_not_composition():
    assert bench.score("not:contains:kandi", "nope") == "PASS"
    assert bench.score("not:contains:kandi", "I am Kandi") == "FAIL"
    assert bench.score("not:json", "plain prose") == "PASS"


def test_rate_over_repeats():
    texts = ["I'm Kandi.", "Kandi here", "who?", "Kandi.", "?"]
    assert bench.score("rate:contains:kandi/0.5-1.0", texts) == "PASS"
    assert bench.score("rate:contains:kandi/0.8-1.0", texts) == "FAIL"
    assert bench.rate_observed("rate:contains:kandi/0.5-1.0", texts) == 0.6
    # degenerate bounds still behave
    assert bench.score("rate:contains:x/0-1", texts) == "PASS"
    assert bench.score("rate:contains:x/bad", texts) == "?"


def test_score_all_uses_inner_for_rate():
    texts = ["yes", "no", "yes"]
    vs = bench.score_all("rate:contains:yes/0.5-1.0", texts)
    assert vs == ["PASS", "FAIL", "PASS"]


# ---------- instrument hardening (the v2 incident lessons) ----------

def test_normalize_url_forms():
    # every shape a human has ever typed lands on the bare base
    assert bench.normalize_url("http://h:8000") == "http://h:8000"
    assert bench.normalize_url("http://h:8000/") == "http://h:8000"
    assert bench.normalize_url("http://h:8000/v1") == "http://h:8000"
    assert (bench.normalize_url("http://h:8000/v1/chat/completions")
            == "http://h:8000")


def test_lint_impossible_rate_bounds():
    # the /33-100 bug: percent-scale bounds on a fraction-scale check
    # grade FAIL forever, silently. lint names it at LOAD.
    bad = [{"id": "q1", "prompt": "p", "check": "regex:^yes$"},
           {"id": "q2", "prompt": "p",
            "check": "rate:contains:x/33-100"},
           {"id": "q3", "prompt": "p", "check": "rate:contains:x/0.8-0.2"},
           {"id": "q4", "prompt": "p", "check": "rate:contains:x/nope"},
           {"id": "q5", "prompt": "p", "check": "regex:(unclosed"}]
    errs = bench.lint_suite(bad)
    joined = " ".join(errs)
    for qid in ("q2", "q3", "q4", "q5"):
        assert qid in joined, errs
    assert "q1" not in joined                      # good ones stay silent
    assert bench.lint_suite([{"id": "ok", "prompt": "p",
                              "check": "rate:regex:.*yes|nope/0.34-1.0"}]) == []


def test_run_lints_before_any_network(tmp_path, monkeypatch):
    # a broken suite must abort the run, not grade samples against it
    def boom(*a, **k):
        raise AssertionError("run() touched the wire despite lint error")
    monkeypatch.setattr(bench, "chat_stream", boom)
    monkeypatch.setattr(bench, "_req", boom)
    cfg = {"targets": [{"name": "t", "url": "http://x", "model": "m"}],
           "questions": [{"id": "q", "prompt": "p",
                          "check": "rate:contains:x/33-100"}]}
    import pytest
    with pytest.raises(ValueError, match="lint"):
        bench.run(cfg)


def test_preflight_fails_fast(monkeypatch):
    import urllib.error
    def dead(url, **k):
        raise urllib.error.URLError("connection refused")
    monkeypatch.setattr(bench, "_req", dead)
    cfg = {"targets": [{"name": "t", "url": "http://dead", "model": "m"}],
           "questions": [{"id": "q", "prompt": "p", "check": "none"}]}
    import pytest
    with pytest.raises(SystemExit, match="preflight"):
        bench.run(cfg)


def test_answers_sink_keeps_full_text(monkeypatch):
    long_answer = "Y" * 300                       # beyond row truncation
    monkeypatch.setattr(bench, "_req", lambda *a, **k: {})
    monkeypatch.setattr(bench, "chat_stream",
                        lambda *a, **k: (long_answer, 1.0, 0.1, 40.0))
    cfg = {"targets": [{"name": "t", "url": "http://x", "model": "m"}],
           "questions": [{"id": "q", "prompt": "p",
                          "check": "contains:" + long_answer}],
           "repeats": 2, "preflight": False}
    sink = []
    rows = bench.run(cfg, sink=sink)
    assert rows[0]["pass"] == "PASS"
    assert len(rows[0]["answer"]) == 120          # row field truncates
    assert sink[0]["answers"] == [long_answer, long_answer]
    assert sink[0]["verdict"] == "PASS" and sink[0]["q"] == "q"


def test_no_think_sends_template_kwargs(monkeypatch):
    """Hybrid thinkers (Qwen3.5) fill reasoning_content and return an
    EMPTY content unless the toggle rides — probe-verified engine-
    neutral (vLLM 0.34 AND llama.cpp@aa631e0 honor chat_template_kwargs;
    /no_think-suffix and thinking:false variants do NOT work)."""
    seen = {}

    class R:
        def __iter__(self):
            return iter([b'data: {"choices":[{"delta":{"content":"42"}}]}\n',
                         b"data: [DONE]\n"])

        def close(self):
            pass

    def fake_req(url, body, **kw):
        seen.update(body)
        return R()
    monkeypatch.setattr(bench, "_req", fake_req)
    text, *_ = bench.chat_stream("http://h", "m", "p", max_tokens=8,
                                 temperature=0.0, seed=None, timeout=5,
                                 no_think=True)
    assert text == "42"
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}
    seen.clear()
    bench.chat_stream("http://h", "m", "p", max_tokens=8, temperature=0.0,
                      seed=None, timeout=5)
    assert "chat_template_kwargs" not in seen


def test_ctx_shape_user_fuses_ctx_into_user_turn(monkeypatch):
    seen = {}

    class R:
        def __iter__(self):
            return iter([b'data: {"choices":[{"delta":{"content":"NOT DERIVABLE"}}]}\n',
                         b"data: [DONE]\n"])

        def close(self):
            pass

    def fake_req(url, body, **kw):
        seen.update(body)
        return R()
    monkeypatch.setattr(bench, "_req", fake_req)
    text, *_ = bench.chat_stream(
        "http://h", "m", "what?", max_tokens=8, temperature=0.0,
        seed=None, timeout=5, ctx="@PREFIX kb: <x>\nIQ <urn:kb:world> {}",
        ctx_shape="user")
    assert seen["messages"] == [
        {"role": "user",
         "content": "@PREFIX kb: <x>\nIQ <urn:kb:world> {}\n\nwhat?"}]
    assert text == "NOT DERIVABLE"
    # default/assistant shape stays byte-compatible for old benches
    seen.clear()
    bench.chat_stream("http://h", "m", "what?", max_tokens=8,
                      temperature=0.0, seed=None, timeout=5, ctx="CTX")
    assert seen["messages"] == [{"role": "assistant", "content": "CTX"},
                                {"role": "user", "content": "what?"}]


def test_run_threads_no_think_config(monkeypatch):
    cap = {}

    def cs(url, model, prompt, **kw):
        cap.update(kw)
        return "ok", 0.5, 0.1, 20.0
    monkeypatch.setattr(bench, "chat_stream", cs)
    monkeypatch.setattr(bench, "_req", lambda *a, **k: {"data": []})
    cfg = {"targets": [{"name": "t", "url": "http://h", "model": "m"}],
           "questions": [{"id": "x", "prompt": "p", "check": "none"}],
           "repeats": 1, "no_think": True, "preflight": False}
    rows = bench.run(cfg)
    assert cap.get("no_think") is True and rows
    # ctx_shape rides from each question to chat_stream (user-shape law)
    cap.clear()
    cfg["questions"] = [{"id": "y", "prompt": "p", "check": "none",
                         "ctx": "CTX", "ctx_shape": "user"}]
    bench.run(cfg)
    assert cap.get("ctx_shape") == "user"


# ── exec tier (construction, 2026-12-02): execute-gold-vs-answer, no
#    string tricks ──────────────────────────────────────────────────────

CTX = ("PREFIX kb: <urn:kb:entity#>.\nPREFIX kbv: <urn:kb:vocab#>.\n"
       "PREFIX my: <urn:kb:mine#>.\n"
       "WORLD {\n  kb:a kbv:p kb:b .\n  kb:d kbv:q kb:e .\n"
       "  kb:d kbv:q kb:f .\n}\nMEMORY {}")
GOLD = "READ WORLD kb:a kbv:p my:?v . ONE.\nRETURN my:?v."
EACH_GOLD = ("EVENT my:found.\nEACH my:?v IN MATCH WORLD "
             "{ kb:d kbv:q my:?v . } DO { EMIT my:found(my:?v). }")


def q(**kw):
    d = {"id": "x", "prompt": "the p of a?", "check": "exec",
         "ctx": CTX, "gold": GOLD}
    d.update(kw)
    return d


def test_exec_scalar_channel():
    # single-valued pair: fixture returns the bound object — the exact
    # gold answer PASSES, any other value FAILS, prose FAILS, an
    # unreadable ROW is "?" (never the model's fault)
    assert bench.score("exec", GOLD, q()) == "PASS"
    assert bench.score("exec",
                       "```\n" + GOLD + "\n```", q()) == "PASS"   # fenced
    assert bench.score("exec",
                       "Sure! " + GOLD, q()) == "PASS"              # prose lead
    assert bench.score("exec",
                       "READ WORLD kb:a kbv:p my:?v . ONE.\nRETURN kb:zzz.",
                       q()) == "FAIL"
    assert bench.score("exec", "the answer is kb:b", q()) == "FAIL"
    assert bench.score("exec", GOLD, q(gold="GARBAGE {{{")) == "?"
    assert bench.score("exec", GOLD, q(ctx="")) == "?"


def test_exec_set_channel():
    qe = q(gold=EACH_GOLD)
    assert bench.score("exec", EACH_GOLD, qe) == "PASS"
    # equivalent-but-different program (pattern + per-row read) still
    # derives the SAME channels -> PASS: grading is semantic, not textual
    alt = ("EVENT my:got.\nEACH my:?v IN MATCH WORLD "
           "{ kb:d kbv:q my:?v . } DO { EMIT my:got(my:?v). }")
    assert bench.score("exec", alt, qe) == "FAIL"   # different EVENT name
    # PARTIAL answer: one row of a two-row set -> FAIL
    partial = ("EVENT my:found.\nMATCH WORLD { kb:d kbv:q my:?v . } ONE.\n"
               "EMIT my:found(my:?v).")
    assert bench.score("exec", partial, qe) == "FAIL"


# ── v2 face (KB-LANE §10, 2026-12-03): the v3 yardstick mints MATCH /
#    COLLECT / multi-term RETURN golds — the scorer must grade every
#    channel, and legacy v1 programs must NOT score against v2 ctxs ────

CTX2 = ("@PREFIX kb: <urn:kb:entity#>\n@PREFIX kbv: <urn:kb:vocab#>\n"
        "IQ <urn:kb:world> {\n    LEARN {\n"
        "        kb:a kbv:p kb:b .\n        kb:b kbv:r kb:e .\n"
        "        kb:d kbv:q kb:e .\n        kb:d kbv:q kb:f .\n    }\n}")
GOLD2 = ("MATCH IN <urn:kb:world> { kb:a kbv:p my:?v . } AS my:?v.\n"
         "RETURN my:?v.")
EACH2 = ("MATCH IN <urn:kb:world> { kb:d kbv:q my:?v . } AS my:?v.\n"
         "COLLECT my:?v AS my:?set.\nRETURN my:?set.")
PAIR2 = ("MATCH IN <urn:kb:world> { kb:a kbv:p my:?m . my:?m kbv:r my:?o . }"
         " AS my:?m, my:?o.\nRETURN my:?m, my:?o.")


def test_exec_v2_lookup_and_pair():
    assert bench.score("exec", GOLD2, q(ctx=CTX2, gold=GOLD2)) == "PASS"
    # wrong predicate finds nothing -> not the gold answer
    wrong = GOLD2.replace("kbv:p", "kbv:z")
    assert bench.score("exec", wrong, q(ctx=CTX2, gold=GOLD2)) == "FAIL"
    assert bench.score("exec", PAIR2, q(ctx=CTX2, gold=PAIR2)) == "PASS"
    # pair in the wrong ORDER is a different answer (returned compared
    # exactly — the channel is positional, like the v1 BIND list was)
    swapped = PAIR2.replace("RETURN my:?m, my:?o.", "RETURN my:?o, my:?m.")
    assert bench.score("exec", swapped, q(ctx=CTX2, gold=PAIR2)) == "FAIL"


def test_exec_v2_set_channel():
    qe = q(ctx=CTX2, gold=EACH2)
    assert bench.score("exec", EACH2, qe) == "PASS"
    # a v1 EMIT-channel answer earns NOTHING against a v2 COLLECT gold:
    # the ctx has no WORLD block, the loop derives no rows, the returned
    # list is the only channel that matches — cross-version golds cannot
    # silently co-score (the same law that keeps the fixtures honest)
    assert bench.score("exec", EACH_GOLD, qe) == "FAIL"
    # partial fold (one member) fails the set exactly like v1's partial EMIT
    partial = ("MATCH IN <urn:kb:world> { kb:d kbv:q my:?v . } AS my:?v.\n"
               "RETURN my:?v.")                      # 2 rows, no COLLECT
    assert bench.score("exec", partial, qe) == "FAIL"



def test_exec_composition_and_error():
    assert bench.score("not:exec", "prose refusal", q()) == "PASS"
    assert bench.score("exec", "ERROR: timeout", q()) == "FAIL"  # never vacuous
    assert bench.score("rate:exec/1.0-1.0", [GOLD, "garbage"], q()) == "FAIL"
    assert bench.score("rate:exec/0.4-1.0", [GOLD, "garbage"], q()) == "PASS"


def test_exec_lint():
    # rows that cannot grade must fail LOUD at load, not '?' at run
    assert bench.lint_suite([q()]) == []
    bad = [d for d in [q()] if True]
    bad[0] = q(gold=None)
    errs = bench.lint_suite(bad)
    assert errs and "ctx + gold" in errs[0]
    vacuous = q(gold="READ WORLD kb:zzz kbv:p my:?v . ONE.\nRETURN my:?v.")
    errs = bench.lint_suite([vacuous])
    assert errs                                   # zero rows -> gold broken


def test_extract_program():
    assert bench.extract_program("Sure:\n```\n" + GOLD + "\n```hope that helps") == GOLD
    assert bench.extract_program("no program here") == ""


# ---- paired-receipt comparison (serve-bench v1-vs-v2 seam) ----


def _rcpt(gpu, verdicts, label="adapter"):
    return {"gpu": gpu, "bench": {label: {"rows": [
        {"id": f"graph-qa-{i}", "bucket": "graph-qa", "verdict": v}
        for i, v in enumerate(verdicts)]}}}


def test_wilson_ci_bounds():
    lo, hi = bench.wilson_ci(28, 40)          # v1 graph-qa: 70%
    assert lo < 0.7 < hi and lo > 0.5 and hi < 0.9
    assert bench.wilson_ci(0, 0) == (0.0, 1.0)  # vacuous n=0 never claims


def test_mcnemar_exact_known_value():
    # 5 discordant one-directional => exact two-sided p = 2*(1/32)
    a_pass = {"x0", "x1", "x2", "x3", "x4"}
    ids = [f"x{i}" for i in range(10)]
    st = bench.mcnemar_exact(a_pass, set(), ids)
    assert st == {"a_only": 5, "b_only": 0, "p": 0.0625}


def test_mcnemar_all_concordant_is_neutral():
    same = {"a", "b"}
    st = bench.mcnemar_exact(same, same, ["a", "b", "c"])
    assert st["p"] == 1.0 and st["a_only"] == 0 and st["b_only"] == 0


def test_compare_pairs_by_id_and_detects_shift():
    a = _rcpt("RTX PRO 4000", ["PASS"] * 5 + ["FAIL"] * 5)
    b = _rcpt("RTX PRO 4000", ["FAIL"] * 5 + ["PASS"] * 5)
    out = bench.compare_receipts(a, b)
    assert out["paired_rows"] == 10
    qa = out["per_bucket"]["graph-qa"]
    assert qa["a_pass"] == 5 and qa["b_pass"] == 5
    # perfectly swapped: 10 discordant, McNemar finds NO shift
    assert qa["mcnemar"]["p"] == 1.0


def test_compare_refuses_cross_card_without_flag():
    a = _rcpt("NVIDIA RTX PRO 4000 Blackwell", ["PASS", "FAIL"])
    b = _rcpt("NVIDIA RTX 2000 Ada Generation", ["PASS", "PASS"])
    import pytest
    with pytest.raises(ValueError, match="card mismatch"):
        bench.compare_receipts(a, b)
    out = bench.compare_receipts(a, b, allow_card_mismatch=True)
    assert out["overall"]["a_pass"] == 1 and out["overall"]["b_pass"] == 2


def test_compare_legacy_receipts_without_gpu_pass():
    # 996ed2-era files carry no gpu field: a warning-shaped pass, never
    # a block (compare must grade history, not just future runs)
    a, b = _rcpt("", ["PASS", "FAIL"]), _rcpt("", ["PASS", "FAIL"])
    out = bench.compare_receipts(a, b)
    assert out["overall"]["a_pass"] == 1


# --- Runtime fingerprint (RUNTIMES §5A, docs/RUNTIMES.md): the engine IS
# the truth, so the engine identity must ride the rows — without the
# fingerprint, cross-runtime numbers silently mix (the one failure mode
# the doc exists to prevent). The card law (2026-12-02) is the precedent:
# a mismatch refuses unless explicitly allowed; absence passes with
# disclosure, never silently, never a block.

def _models_payload(model_id="vllm-qwen3", owned="vllm"):
    entry = {"id": model_id, "object": "model", "created": 1_700_000_000,
             "owned_by": owned, "root": model_id}
    return {"object": "list", "data": [entry]}


def test_discover_captures_runtime_fingerprint(monkeypatch):
    monkeypatch.setattr(bench, "_req", lambda url, **kw: _models_payload())
    t1 = bench.discover(["http://host:8000"])
    t2 = bench.discover(["http://host:8000"])
    assert len(t1) == 1
    fp = t1[0]["engine_fp"]
    assert isinstance(fp, str) and len(fp) == 64
    assert fp == t2[0]["engine_fp"], "same bytes -> same fingerprint"
    assert t1[0]["engine_entry"]["id"] == "vllm-qwen3"
    monkeypatch.setattr(bench, "_req",
                        lambda url, **kw: _models_payload("other-engine"))
    t3 = bench.discover(["http://host:8000"])
    assert t3[0]["engine_fp"] != fp, "different engine -> different fingerprint"


def test_rows_carry_runtime_fingerprint(monkeypatch):
    monkeypatch.setattr(bench, "_req", lambda url, **kw: _models_payload())
    monkeypatch.setattr(bench, "chat_stream",
                        lambda *a, **k: ("yes", 1.0, 0.1, 10.0))
    cfg = {"urls": ["http://host:8000"],
           "questions": [{"id": "q0", "prompt": "p", "check": "contains:yes"}],
           "repeats": 1, "preflight": False}
    rows = bench.run(cfg)
    assert len(rows[0]["fp"]) == 64
    assert rows[0]["model"] == "vllm-qwen3"


def test_hand_targets_without_fingerprint_stay_honest(monkeypatch):
    # a hand-built target (config targets) carries no engine declaration:
    # the fp stays "" — absence is honest, never fabricated.
    monkeypatch.setattr(bench, "chat_stream",
                        lambda *a, **k: ("yes", 1.0, 0.1, 10.0))
    cfg = {"targets": [{"name": "h", "url": "http://h:1", "model": "m"}],
           "questions": [{"id": "q0", "prompt": "p", "check": "contains:yes"}],
           "repeats": 1, "preflight": False}
    rows = bench.run(cfg)
    assert rows[0]["fp"] == ""


def _rcpt_fp(gpu, verdicts, engine_fp="", label="adapter"):
    r = _rcpt(gpu, verdicts, label)
    r["engine_fp"] = engine_fp
    return r


def test_compare_refuses_cross_engine_fingerprint_without_flag():
    import pytest
    a = _rcpt_fp("RTX PRO 4000", ["PASS", "FAIL"], "a" * 64)
    b = _rcpt_fp("RTX PRO 4000", ["PASS", "PASS"], "b" * 64)
    with pytest.raises(ValueError, match="engine fingerprint"):
        bench.compare_receipts(a, b)
    out = bench.compare_receipts(a, b, allow_engine_mismatch=True)
    assert out["overall"]["a_pass"] == 1 and out["overall"]["b_pass"] == 2


def test_compare_engine_fingerprint_disclosure_and_legacy():
    # same engine: no note. one side legacy (no fp): warning-shaped
    # disclosure, never silent, never a block. both legacy: disclosed too.
    same = (_rcpt_fp("RTX PRO 4000", ["PASS"], "c" * 64),
            _rcpt_fp("RTX PRO 4000", ["PASS"], "c" * 64))
    out = bench.compare_receipts(*same)
    assert out.get("engine_fp_note", "") == ""
    legacy = (_rcpt_fp("RTX PRO 4000", ["PASS"], "c" * 64),
              _rcpt_fp("", ["PASS"], ""))
    out = bench.compare_receipts(*legacy)
    assert out["overall"]["a_pass"] == 1
    assert out.get("engine_fp_note"), "legacy absence is disclosed"
    both = (_rcpt_fp("", ["PASS"], ""), _rcpt_fp("", ["PASS"], ""))
    out = bench.compare_receipts(*both)
    assert out.get("engine_fp_note"), "both-legacy is disclosed too"
