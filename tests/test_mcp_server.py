import asyncio
import json
from types import SimpleNamespace

import yaml

from mcp_trainer import server


class _ApprovalCtx:
    """Minimal Context stand-in for direct tool.fn tests."""
    def __init__(self, action="accept", approve=True):
        self.action = action
        self.approve = approve
        self.messages = []

    async def elicit(self, message, response_type=None, **kwargs):
        self.messages.append(message)
        if self.action != "accept":
            return SimpleNamespace(action=self.action)
        data = response_type(approve=self.approve) if response_type is not None else {"approve": self.approve}
        return SimpleNamespace(action="accept", data=data)


def _tool_names():
    return {t.name for t in asyncio.run(server.mcp.list_tools())}


def test_tools_registered():
    expected = {"gpu_catalog", "list_recipes", "submit_training",
                "job_status", "job_logs", "list_runs", "list_pods",
                "terminate_pod", "doctor", "refresh_corpora", "reconcile",
                "submit_stage", "synth_derive", "synth_abstain",
                "synth_graph", "synth_audit", "synth_manifest",
                "synth_bundle", "synth_status", "synth_sample",
                "synth_mix", "synth_grade", "synth_gaps", "synth_gbnf",
                "synth_fuse", "synth_bench", "synth_merge", "lane_hygiene",
                "dataset_metrics", "training_metrics", "pod_diagnose"}
    assert expected <= _tool_names()


def test_list_recipes_finds_repo(tmp_path, monkeypatch):
    # SPEC §4b: recipes live in corpora; CORPORA_DIR drives resolution
    monkeypatch.setenv("CORPORA_DIR", str(tmp_path))
    monkeypatch.setattr(server, "ROOT", tmp_path)
    r = (tmp_path / "recipes" / "queer")
    r.mkdir(parents=True)
    (r / "SmolLM2-360M-qlora.yaml").write_text("base_model: x\n")
    got = {t.name: t for t in asyncio.run(server.mcp.list_tools())}[
        "list_recipes"].fn()
    assert got["recipes"] == [{"domain": "queer",
                               "model": "SmolLM2-360M-qlora",
                               "recipe": "queer/SmolLM2-360M-qlora.yaml"}]


def test_bearer_gate(monkeypatch):
    from starlette.testclient import TestClient

    from mcp_trainer.auth import BearerGate

    async def ok_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200,
                    "headers": []})
        await send({"type": "http.response.body", "body": b"inner"})

    gate = BearerGate(ok_app, token="sekret")
    client = TestClient(gate)
    assert client.get("/healthz").status_code == 200        # open always
    assert client.get("/mcp").status_code == 401            # no auth
    assert client.get("/mcp", headers={
        "Authorization": "Bearer nope"}).status_code == 401
    r = client.get("/mcp", headers={"Authorization": "Bearer sekret"})
    assert r.status_code == 200 and r.text == "inner"


def test_operator_jwt_can_call_tools_other_jwts_stay_catalog_only(monkeypatch):
    from starlette.testclient import TestClient

    from mcp_trainer import auth
    from mcp_trainer.auth import BearerGate

    async def ok_app(scope, receive, send):
        # drain body like a real downstream app
        while True:
            msg = await receive()
            if msg.get("type") != "http.request" or not msg.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": b'{"ok":true}'})

    gate = BearerGate(ok_app, token="static-secret")
    client = TestClient(gate)
    call_body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                            "params": {"name": "list_runs", "arguments": {}}})
    init_body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                            "params": {}})
    hdr = {"Authorization": "Bearer a.b.c"}

    # admin JWT: full tools/call under the signed-in operator identity
    monkeypatch.setattr(auth, "_verify_oauth",
                        lambda tok: {"sub": "admin", "roles": ["admin"]})
    r = client.post("/mcp", content=call_body,
                    headers={**hdr, "content-type": "application/json"})
    assert r.status_code == 200
    # operator role too
    monkeypatch.setattr(auth, "_verify_oauth",
                        lambda tok: {"sub": "op", "roles": ["operator"]})
    assert client.post("/mcp", content=call_body, headers=hdr).status_code == 200
    # ordinary user JWT: discovery only; tools/call refused
    monkeypatch.setattr(auth, "_verify_oauth",
                        lambda tok: {"sub": "user", "roles": ["user"]})
    assert client.post("/mcp", content=init_body, headers=hdr).status_code == 200
    assert client.post("/mcp", content=call_body, headers=hdr).status_code == 403
    # static service bearer still full access
    assert client.post("/mcp", content=call_body,
                       headers={"Authorization": "Bearer static-secret"}).status_code == 200


def test_gate_open_mode_needs_explicit_flag(monkeypatch):
    from starlette.testclient import TestClient

    from mcp_trainer.auth import BearerGate

    async def ok_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200,
                    "headers": []})
        await send({"type": "http.response.body", "body": b"inner"})

    monkeypatch.delenv("MCP_TRAINER_TOKEN", raising=False)
    monkeypatch.delenv("MCP_TRAINER_ALLOW_OPEN", raising=False)
    client = TestClient(BearerGate(ok_app, token=""))
    r = client.get("/mcp")                      # refuse-all default
    assert r.status_code == 503
    assert client.get("/healthz").status_code == 200
    monkeypatch.setenv("MCP_TRAINER_ALLOW_OPEN", "1")
    open_client = TestClient(BearerGate(ok_app, token=""))  # explicit opt-in
    assert open_client.get("/mcp").status_code == 200


TTL = ('@PREFIX my: <http://example.org/entity/> .\n'
       '@PREFIX ai: <http://example.org/property/> .\n'
       'my:site1 ai:inspectedBy my:inspector7 .\n'
       'my:inspector7 ai:yearsExp 12 .\n'
       'my:site1 ai:hasStatus my:Active .\n')


def test_laws_surface_and_pair_parity(tmp_path, monkeypatch):
    """MCP must CONTAIN the lore, not just link it: the laws resource is
    readable, cites the spine, and the pair-mode signature + docstring
    laws are pinned — drift here once let a deadman sit unarmed while
    every test stayed green (r2 lesson generalized by 86d5e9a)."""
    resources = {str(r.uri): r for r in asyncio.run(server.mcp.list_resources())}
    laws_uri = next((u for u in resources if u.endswith("laws")), None)
    assert laws_uri is not None, "trainer://laws missing from the surface"
    text = asyncio.run(server.mcp.read_resource(laws_uri))
    if isinstance(text, str):
        body = text
    elif hasattr(text, "contents"):       # fastmcp ResourceResult
        body = "".join(getattr(c, "content", "") or getattr(c, "text", "")
                       for c in text.contents)
    else:
        items = list(text)
        body = getattr(items[0], "text", "") if items else ""
    for law in ("DEADMAN", "HOLDOUT LAW", "micro_batch_size", "tools",
                "CO-TENANT", "whitelist", "scrub", "QUANT & SERVING",
                "Corpus rows are LITERAL", "expand-idempotent BY",
                "DUP-POD", "deadman_inert", "MEMORY LAW",
                "ABANDONED IS NOT STALLED"):
        assert law in body, f"law text missing: {law}"
    # pair mode on the surface: parameter + its docstring laws
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    st = tools["submit_training"]
    import inspect
    sig = inspect.signature(st.fn)
    assert "pair" in sig.parameters and "retrain" in sig.parameters
    assert "pair_mode" in sig.parameters
    doc = st.description or ""
    assert "CO-TENANT" in doc and "micro_batch_size 1" in doc
    assert "FFT" in doc  # the don't-pair-heavy-legs rule travels too

    # plumbing: pair resolves and reaches dispatch.submit as a Path
    seen = {}

    def fake_submit(domain, recipe, **kw):
        seen.update(kw, domain=domain, recipe=recipe)
        kw["on_run_id"]("test-pair-run")
        return {"run_id": "test-pair-run"}
    monkeypatch.setattr(server.dispatch, "submit", fake_submit)
    ra = tmp_path / "a.yaml"
    ra.write_text("base_model: X/Y\n")
    rb = tmp_path / "b.yaml"
    rb.write_text("base_model: X/Z\n")
    out = asyncio.run(st.fn(domain="opencode", recipe=str(ra), pair=str(rb),
                            mini=True, ctx=_ApprovalCtx()))
    assert out["run_id"] == "test-pair-run"
    assert seen["pair"] == rb


def test_mcp_reports_and_guard_codes(tmp_path):
    """recipe_report is the guidance surface: resolved knobs, family,
    refusal codes + bypass names — an agent gets the lore WITHOUT being
    locked into it (priors arrive labeled as priors)."""
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    assert "recipe_report" in tools
    r = tmp_path / "q.yaml"
    r.write_text(yaml.safe_dump({"base_model": "Qwen/Qwen3.5-0.8B",
                                 "adapter": "qlora", "lora_r": 32,
                                 "datasets": [{"path": "x"}]}))
    rep = tools["recipe_report"].fn(recipe=str(r),
                                    overrides={"micro_batch_size": 2})
    assert rep["family"] == "qwen3.5"
    # both burned classes fire: batch AND the missing target list
    assert rep["bypassable"] == ["fla_batch", "vlm_lora"]
    assert rep["resolved"]["lora_r"] == 32
    # the guide EXPLICITLY labels r=32 a prior, not a law
    assert "PRIOR" in rep["knob_guide"]["lora_r"]
    assert "burned" in rep["knob_guide"]["micro_batch_size"].lower()
    # a recipe with nothing wrong: no refusals, empty bypass list
    ok = tmp_path / "ok.yaml"
    ok.write_text(yaml.safe_dump({"base_model": "Qwen/Qwen3.5-0.8B",
                                  "adapter": "lora", "micro_batch_size": 1,
                                  "lora_target_modules": ["q_proj"],
                                  "datasets": [{"path": "x"}]}))
    rep2 = tools["recipe_report"].fn(recipe=str(ok))
    assert rep2["refusals"] == []


def test_laws_text_labels_priors_as_priors():
    """The 2026-11-27 correction: 'r=32 by law' was FALSE prose (nothing
    enforced it) — the laws surface must now carry the guidance-vs-law
    distinction itself, keyword-pinned."""
    resources = {str(r.uri): r for r in asyncio.run(server.mcp.list_resources())}
    laws_uri = next(u for u in resources if u.endswith("laws"))
    text = asyncio.run(server.mcp.read_resource(laws_uri))
    body = "".join(getattr(c, "content", "") or getattr(c, "text", "")
                   for c in text.contents)
    assert "GUIDANCE vs LAW" in body
    assert "PRIORS, not ceilings" in body
    assert "Silent forcing is a bug" in body
    # and nothing claims r=32 is enforced
    assert "r=32 ALL-LAYER BY LAW" not in body.upper()


def test_pipeline_report_surface(tmp_path):
    """The stage-side audit must be READABLE from the surface: every GPU
    stage declares min_vram (no silent 10), CPU kinds declare 0, ests
    name their basis, and the CLI/MCP see the SAME object (one function
    object law)."""
    from orchestrator import dispatch
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    assert "pipeline_report" in tools
    rep = tools["pipeline_report"].fn()
    assert rep is dispatch.pipeline_report() or rep == dispatch.pipeline_report()
    st = rep["stages"]
    assert st["onnx"]["min_vram"] == 0 and st["onnx"]["min_vram_declared"]
    assert st["int8"]["min_vram"] == 0
    for gpu_kind in ("merge", "ablate", "holdout", "awq"):
        assert st[gpu_kind]["min_vram_declared"], gpu_kind
    assert st["awq"]["min_vram"] == 16 and st["holdout"]["min_vram"] == 12
    assert st["merge"]["est"]["basis"] in ("static-prior", "observed-median")
    assert rep["holdout"]["modulo"] == 50 and rep["holdout"]["law_version"] == 2
    assert "86d5e9a" in rep["deadman"]["law"]
    assert rep["assumption_doctrine"]
    # kind filter works
    only = tools["pipeline_report"].fn(kind="onnx")
    assert list(only["stages"]) == ["onnx"]


def test_laws_cover_pipeline_defaults():
    resources = {str(r.uri): r for r in asyncio.run(server.mcp.list_resources())}
    laws_uri = next(u for u in resources if u.endswith("laws"))
    text = asyncio.run(server.mcp.read_resource(laws_uri))
    body = "".join(getattr(c, "content", "") or getattr(c, "text", "")
                   for c in text.contents)
    for law in ("PIPELINE DEFAULTS", "min_vram", "SECONDS", "HOLDOUT modulo",
                "pipeline_report"):
        assert law in body, f"pipeline law missing: {law}"


def test_knob_surface_gates_and_audits(tmp_path, monkeypatch):
    """Remote tuning: whitelist exhaustive, direction-biased (a
    compromised surface may TIGHTEN money gates and RAISE safety floors,
    never the reverse), budget actually MOVES (resync, not just the
    string), every write audited via notify.emit."""
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    assert {"fleet_settings", "knob_set"} <= set(tools)
    settings = tools["fleet_settings"].fn()
    assert "QTRAIN_BUDGET" in settings["knobs"]
    assert settings["knobs"]["QTRAIN_BUDGET"]["source"] in ("env", "default")
    assert settings["law"]
    events = []
    monkeypatch.setattr(server.notify, "emit",
                        lambda *a, **kw: events.append((a, kw)))
    monkeypatch.delenv("QTRAIN_BUDGET", raising=False)
    from orchestrator import budget as bud
    monkeypatch.setattr(bud, "TOTAL", 5.0)
    # raising the purse remotely: refused
    r = tools["knob_set"].fn("QTRAIN_BUDGET", 500.0)
    assert "DOWNWARD-only" in r["error"]
    # lowering: allowed, resynced, audited
    r = tools["knob_set"].fn("QTRAIN_BUDGET", 3.0)
    assert r["new"] == 3.0 and bud.TOTAL == 3.0 and not r["persisted"]
    assert events and events[-1][0][0] == "knob"
    # unlisted names refuse with the exhaustive-argument
    assert "not whitelisted" in tools["knob_set"].fn("TRAINER_IMAGE",
                                                     "evil")["error"]
    # safety floor may only rise (value in-range but BELOW current=20);
    # the range clamp itself bites first and hard
    assert "UPWARD-only" in tools["knob_set"].fn(
        "QTRAIN_PAIR_MIN_VRAM", 15)["error"]
    assert ">= 8" in tools["knob_set"].fn("QTRAIN_PAIR_MIN_VRAM", 2)["error"]
    # the impl writes os.environ directly — undo it for sibling tests
    monkeypatch.delenv("QTRAIN_BUDGET", raising=False)


def test_synth_tools_chain(tmp_path, monkeypatch):
    """graph → manifest → bundle entirely through the MCP surface."""
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    ttl = tmp_path / "register.ttl"
    ttl.write_text(TTL)
    out = tmp_path / "derived"

    stats = tools["synth_graph"].fn(ttl_path=str(ttl), domain="construction",
                                    out=str(out))
    assert stats["templates"] >= 1 and stats["preflight_fail"] == []

    man = tools["synth_manifest"].fn(out=str(out))
    assert man["corpus_id"].startswith("derived@")

    synth = server._synth()
    monkeypatch.setattr(synth, "DATA_ROOT", tmp_path)
    bun = tools["synth_bundle"].fn(domain="cognition", out=str(out))
    assert bun["rows"] > 0
    dest = tmp_path / "datasets" / "cognition"
    tags = {p.stem for p in dest.glob("*.jsonl")}
    assert {"graph-qa", "abstain"} <= tags


def test_synth_graph_rejects_missing_path():
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    r = tools["synth_graph"].fn(ttl_path="/nonexistent/x.ttl")
    assert "error" in r


def test_synth_derive_background_and_status(tmp_path):
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    r = tools["synth_derive"].fn(limit=2, per_code=1, background=True,
                                 out=str(tmp_path / "d"),
                                 tmp=str(tmp_path / "t"))
    assert r["state"] == "running" and r["job"]
    st = tools["synth_status"].fn(job="")
    assert r["job"] in st["jobs"]


def test_bench_models_summary_by_task(tmp_path, monkeypatch):
    from orchestrator import bench as b
    bf = tmp_path / "bench.json"
    bf.write_text(json.dumps({"questions": [
        {"id": "q1", "task": "nl2ir", "bucket": "nl2ir:graph-qa",
         "prompt": "p", "check": "none"},
        {"id": "q2", "task": "ir2nl", "bucket": "ir2nl:graph-qa",
         "prompt": "p", "check": "semantic", "expected_terms": ["x"]},
    ]}))
    rows = [
        {"host": "h", "model": "m", "q": "q1", "pass": "PASS", "passes": 1,
         "repeats": 1, "answer": "x", "tok_s_med": 1.0, "ttft_med": 0.1,
         "wall_med": 0.2, "observed": None, "fp": ""},
        {"host": "h", "model": "m", "q": "q2", "pass": "FAIL", "passes": 0,
         "repeats": 1, "answer": "y", "tok_s_med": 1.0, "ttft_med": 0.1,
         "wall_med": 0.2, "observed": None, "fp": ""},
    ]
    monkeypatch.setattr(b, "run", lambda cfg: rows)
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    out = tools["bench_models"].fn(
        urls=["http://h"], repeats=1, timeout=5, max_tokens=8,
        bench_file=str(bf))
    sm = out["summary"][0]
    assert sm["by_task"]["nl2ir"] == {"passed": 1, "total": 1}
    assert sm["by_task"]["ir2nl"] == {"passed": 0, "total": 1}
    assert sm["by_bucket"]["nl2ir:graph-qa"]["passed"] == 1
    assert sm["by_bucket"]["ir2nl:graph-qa"]["total"] == 1
    assert sm["by_check"]["semantic"]["total"] == 1


def test_synth_closeout_tools(tmp_path):
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    r = tools["synth_gbnf"].fn(out=str(tmp_path / "ir.gbnf"))
    assert r["undefined_refs"] == [] and (tmp_path / "ir.gbnf").is_file()
    bench = tmp_path / "b.json"
    bench.write_text(json.dumps({"rows": [
        {"model": "m", "question": "ir-repair", "passed": False}]}))
    g = tools["synth_gaps"].fn(bench_path=str(bench))
    assert g["failing"] == 1 and g["gaps"][0]["commands"]
    mg = tools["synth_merge"].fn(base="Qwen/Qwen3.5-0.8B",
                                 adapters="/models/a,/models/b",
                                 method="dare_ties", density=0.3)
    assert mg["merge_method"] == "dare_ties" and len(mg["models"]) == 3




# ------------------------------------------------- bootstrap surfaces ---
# (2026-12-04) an agent must be able to orient WITHOUT tribal knowledge:
# prompts are the on-ramp, resources the live state. These tests pin the
# surface exists, renders live, and degrades instead of crashing.


BOOTSTRAP_PROMPTS = {"orientation", "plan_training", "run_pipeline",
                     "status_report", "troubleshooting"}
BOOTSTRAP_RESOURCES = {"trainer://state", "trainer://budget",
                       "trainer://capacity", "trainer://lane",
                       "trainer://laws", "trainer://versions"}


def _isolate(tmp_path, monkeypatch):
    """No real ledger, no real lane, no real provider in these tests."""
    monkeypatch.setattr(server, "ROOT", tmp_path)
    monkeypatch.setattr(server.storage, "vol_list", lambda p: [])
    monkeypatch.setattr(server.storage, "vol_list_dated", lambda p: [])
    monkeypatch.setattr(server.storage, "vol_get", lambda k: None)

    def boom(name, **kw):
        raise RuntimeError(f"network forbidden: {name}")
    monkeypatch.setattr(server, "get_provider", boom)


def test_bootstrap_prompts_and_resources_registered(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    names = {p.name for p in asyncio.run(server.mcp.list_prompts())}
    assert BOOTSTRAP_PROMPTS <= names
    uris = {str(r.uri) for r in
            asyncio.run(server.mcp.list_resources())}
    assert BOOTSTRAP_RESOURCES <= uris
    tmpls = {str(getattr(t, "uriTemplate", None)
                  or getattr(t, "uri_template", t))
             for t in asyncio.run(server.mcp.list_resource_templates())}
    assert "trainer://runs/{run_id}/progress" in tmpls
    assert "trainer://runs/{run_id}/log" in tmpls


def test_state_resource_live_and_degrades_never_blanks(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)          # get_provider raises => notes
    c = asyncio.run(server.mcp.read_resource("trainer://state")).contents[0]
    d = json.loads(c.content if hasattr(c, "content") else c.text)
    assert {"runs", "budget", "lane", "events", "now",
            "pods_live", "balance_runpod"} <= set(d)
    # the degradation law: unreachable is a NOTE, the rest still renders
    assert "unreachable" in str(d["pods_live"]["runpod"])
    assert "unreachable" in str(d["balance_runpod"])
    assert d["runs"]["total"] == 0 and isinstance(d["budget"], dict)


def test_capacity_resource_buckets_offers(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(server, "ROOT", tmp_path)

    class Fake:
        def catalog(self, gpus=None, tier=None):
            return [SimpleNamespace(vram_gb=24, price_hr=0.26, secure=True),
                    SimpleNamespace(vram_gb=25, price_hr=0.31, secure=False),
                    SimpleNamespace(vram_gb=48, price_hr=0.69, secure=True),
                    SimpleNamespace(vram_gb=8, price_hr=0.10, secure=False)]

    monkeypatch.setattr(server, "get_provider", lambda n, **k: Fake())
    c = asyncio.run(server.mcp.read_resource("trainer://capacity")).contents[0]
    d = json.loads(c.content if hasattr(c, "content") else c.text)
    o = d["runpod_offers"]
    assert o["24GB"] == {"n": 2, "cheapest_hr": 0.26,
                         "secure_available": True}
    assert "16GB" in o and "48GB" in o and "providers" in d


def test_lane_resource_is_report_only(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)

    def no_del(k):
        raise AssertionError("the LANE RESOURCE NEVER DELETES")
    monkeypatch.setattr(server.storage, "vol_del", no_del)
    from orchestrator import hygiene
    monkeypatch.setattr(hygiene, "Ledger",
                        lambda *a, **k: type("E", (), {"list": lambda s: []})())
    c = asyncio.run(server.mcp.read_resource("trainer://lane")).contents[0]
    d = json.loads(c.content if hasattr(c, "content") else c.text)
    assert d["apply"] is False and d["junk_deleted"] == []
    assert d["datasets_deleted"] == [] and "stale_datasets" in d


def test_prompts_carry_the_laws_not_boilerplate(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)

    def render(name, args=None):
        r = asyncio.run(server.mcp.render_prompt(name, args or {}))
        m = r.messages[0]
        return getattr(getattr(m, "content", m), "text", None) or m.content

    o = render("orientation")
    assert "trainer://laws" in o and "reconcile" in o and "RIGHT NOW" in o
    t = render("troubleshooting")
    for sig in ("lane-pressure", "lane-quota", "artifact-preflight",
                "EDQUOT", "unchanged", "reconcile", "revive"):
        assert sig in t, f"troubleshooting lost the {sig} class"
    p = render("run_pipeline")
    assert "QTRAIN_BENCH_PATH" in p and "from_run" in p \
        and "evidence_audit" in p
    for name in ("diagnose_dataset", "diagnose_run", "diagnose_pod"):
        txt = render(name)
        assert len(txt) < 2500, f"{name} prompt should stay terse"
    dd = render("diagnose_dataset", {"domain": "coach-construction"})
    assert "dataset_metrics" in dd and "context_as_target" in dd
    dr = render("diagnose_run", {"run_id": "abc"})
    assert "training_metrics" in dr and "tokens.trainable_share_pct" in dr
    dp = render("diagnose_pod")
    assert "pod_diagnose" in dp and "FailedMount" in dp


def test_docs_resource_index_serve_and_traversal(tmp_path, monkeypatch):
    """design docs join the bootstrap surface, pinned as a sandbox:
    *.md under docs/, resolved-parent check, size cap."""
    d = tmp_path / "docs"
    d.mkdir()
    (d / "KB-LANE.md").write_text("# laws\ntransfer twin result\n")
    (d / "secret.md").write_text("x")
    (tmp_path / "outside.md").write_text("do not serve")
    monkeypatch.setattr(server, "ROOT", tmp_path)
    idx = json.loads(asyncio.run(
        server.mcp.read_resource("trainer://docs")).contents[0].content)
    assert set(idx["docs"][0]) >= {"doc", "size_kb"}
    served = asyncio.run(
        server.mcp.read_resource("trainer://docs/KB-LANE.md")).contents[0]
    assert "transfer twin" in served.content
    # traversal: the router itself refuses (NotFoundError), AND the
    # function-level sandbox must refuse too (never rely on the router:
    # the guard is the law, the matcher is defense in depth)
    import pytest as _pt
    with _pt.raises(Exception):
        asyncio.run(server.mcp.read_resource("trainer://docs/../outside.md"))
    leak = server.doc_resource("../outside.md")
    assert "not a serveable doc" in leak
    c = asyncio.run(
        server.mcp.read_resource("trainer://docs/x.sh")).contents[0]
    assert "not a serveable doc" in c.content


def test_write_tool_set_matches_server_annotations():
    """The gate's read/write classification must follow the server's own
    tool annotations; drift would either leak a write to a read role or
    needlessly refuse a read."""
    from mcp_trainer import auth
    tools = asyncio.run(server.mcp.list_tools())
    declared_writes = set()
    for t in tools:
        ann = t.annotations
        ro = None
        if ann is not None:
            ro = getattr(ann, "read_only_hint", None)
            if ro is None:
                ro = getattr(ann, "readOnlyHint", None)
        if ro is not True:
            declared_writes.add(t.name)
    assert declared_writes == auth.WRITE_TOOLS


def test_auth_read_role_allows_reads_refuses_writes_and_audits_principal(monkeypatch, capsys):
    from starlette.testclient import TestClient

    from mcp_trainer import auth
    from mcp_trainer.auth import BearerGate

    async def ok_app(scope, receive, send):
        while True:
            msg = await receive()
            if msg.get("type") != "http.request" or not msg.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": b'{"ok":true}'})

    client = TestClient(BearerGate(ok_app, token="static-secret"))

    def call_body(name):
        return json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                           "params": {"name": name, "arguments": {}}})

    hdr = {"Authorization": "Bearer a.b.c", "content-type": "application/json"}
    monkeypatch.setattr(auth, "_verify_oauth",
                        lambda tok: {"sub": "alice", "roles": ["viewer"]})
    # read tool allowed for read role
    assert client.post("/mcp", content=call_body("list_runs"), headers=hdr).status_code == 200
    # write tool refused at the gate (never forwarded)
    r = client.post("/mcp", content=call_body("submit_training"), headers=hdr)
    assert r.status_code == 403
    assert "read-only role" in r.text
    out = capsys.readouterr().out
    audit_rows = [json.loads(line.split("qtrain-audit ", 1)[1])
                  for line in out.splitlines() if line.startswith("qtrain-audit ")]
    assert any(row["principal"] == "alice" and row["tool"] == "list_runs"
               and row["decision"] == "allow" and row["role"] == "read"
               for row in audit_rows)
    assert any(row["principal"] == "alice" and row["tool"] == "submit_training"
               and row["decision"] == "deny-read-only" for row in audit_rows)

    # explicit trainer:write grant restores write access under the principal
    monkeypatch.setattr(auth, "_verify_oauth",
                        lambda tok: {"sub": "bob", "roles": ["trainer:write"]})
    assert client.post("/mcp", content=call_body("submit_training"),
                       headers=hdr).status_code == 200
    out = capsys.readouterr().out
    assert any('"principal":"bob"' in line and '"tool":"submit_training"'
               for line in out.splitlines() if line.startswith("qtrain-audit "))


def test_spend_approval_is_enforced_server_side(tmp_path, monkeypatch):
    """Non-dry paid launches require an accepted MCP elicitation with
    approve=true regardless of any workflow prose; dry runs never spend."""
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    st = tools["submit_training"]
    # Context is injected, never part of the public schema
    assert "ctx" not in ((st.parameters or {}).get("properties") or {})
    r = tmp_path / "approve.yaml"
    r.write_text("base_model: Qwen/Qwen3.5-0.8B\n")
    calls = []

    def fake_submit(domain, recipe, **kw):
        calls.append({"domain": domain, "recipe": recipe, **kw})
        kw["on_run_id"]("approved-run-1")
        return {"run_id": "approved-run-1"}

    monkeypatch.setattr(server.dispatch, "submit", fake_submit)

    # decline, cancel, and approve=false all refuse BEFORE dispatch
    for ctx in (_ApprovalCtx(action="decline"),
                _ApprovalCtx(action="cancel"),
                _ApprovalCtx(action="accept", approve=False)):
        out = asyncio.run(st.fn(domain="opencode", recipe=str(r),
                                mini=True, dry=False, ctx=ctx))
        assert out.get("state") == "approval_required"
        assert "nothing was launched" in out["error"]
        assert calls == []
        assert ctx.messages and "submit_training" in ctx.messages[0]

    # accepted approve=true launches
    ok_ctx = _ApprovalCtx(action="accept", approve=True)
    out = asyncio.run(st.fn(domain="opencode", recipe=str(r),
                            mini=True, dry=False, ctx=ok_ctx))
    assert out["run_id"] == "approved-run-1"
    assert len(calls) == 1
    assert "max_runtime" in ok_ctx.messages[0]

    # dry run is free and needs no approval/context
    calls.clear()
    out = asyncio.run(st.fn(domain="opencode", recipe=str(r),
                            mini=True, dry=True, ctx=_ApprovalCtx(action="decline")))
    assert out["run_id"] == "approved-run-1"
    assert len(calls) == 1


def test_destructive_tools_require_server_approval(monkeypatch):
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    term = tools["terminate_pod"]
    called = []

    class FakeProv:
        def terminate(self, iid):
            called.append(iid)
            return True

    monkeypatch.setattr(server, "get_provider", lambda provider="local": FakeProv())

    out = asyncio.run(term.fn(instance_id="ip-9",
                              ctx=_ApprovalCtx(action="decline")))
    assert out["state"] == "approval_required"
    assert called == []
    ok = _ApprovalCtx(action="accept", approve=True)
    out = asyncio.run(term.fn(instance_id="ip-9", ctx=ok))
    assert out["terminated"] is True
    assert called == ["ip-9"]
    assert "destructive" in ok.messages[0]

    reaps = []

    def fake_reap(provider="local", dry=True):
        reaps.append((provider, dry))
        return {"dry": dry, "reaped": []}

    monkeypatch.setattr(server.dispatch, "reap", fake_reap)
    reap = tools["reap_pods"]
    out = asyncio.run(reap.fn(provider="local", dry=False,
                              ctx=_ApprovalCtx(action="decline")))
    assert out["state"] == "approval_required" and reaps == []
    out = asyncio.run(reap.fn(provider="local", dry=True))  # dry needs no ctx
    assert out["dry"] is True and reaps == [("local", True)]

    sweeps = []

    def fake_sweep(bad_shas=None, apply=False):
        sweeps.append((set(bad_shas or ()), apply))
        return {"applied": apply, "deleted": []}

    from orchestrator import hygiene
    monkeypatch.setattr(hygiene, "sweep", fake_sweep)
    lane = tools["lane_hygiene"]
    out = asyncio.run(lane.fn(bad_shas=["abc"], apply=True,
                              ctx=_ApprovalCtx(action="cancel")))
    assert out["state"] == "approval_required" and sweeps == []
    out = asyncio.run(lane.fn(bad_shas=["abc"], apply=False))
    assert out["applied"] is False and sweeps == [({"abc"}, False)]


def test_background_job_timeout_sets_cancel_before_late_launch():
    import threading
    import time
    from mcp_trainer.jobs import run_registered

    cancel = threading.Event()
    late = []
    started = time.time()

    def call(on_run_id):
        time.sleep(0.45)
        if cancel.is_set():
            return "cancelled-before-launch"
        late.append(True)
        on_run_id("late-run")
        return "launched"

    out = asyncio.run(run_registered(call, timeout_s=0.1,
                                     cancel_event=cancel,
                                     thread_name="test-job"))
    assert out["state"] == "cancelled"
    assert "did not register" in out["error"]
    assert cancel.is_set()
    time.sleep(0.5)
    assert late == []


def test_approval_form_carries_preflight_and_budget_evidence(tmp_path, monkeypatch):
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    st = tools["submit_training"]
    r = tmp_path / "ev.yaml"
    r.write_text("base_model: Qwen/Qwen3.5-0.8B\n")

    def fake_submit(domain, recipe, **kw):
        kw["on_run_id"]("ev-run")
        return {"run_id": "ev-run"}

    monkeypatch.setattr(server.dispatch, "submit", fake_submit)
    monkeypatch.setattr(server.dispatch, "preflight",
                        lambda *a, **k: {"verdict": "fits", "est_cost": 0.42})
    monkeypatch.setattr(server, "budget_report",
                        lambda provider="local": {"balance": 9.5,
                                                  "budget_total": 20})
    ctx = _ApprovalCtx(action="accept", approve=True)
    out = asyncio.run(st.fn(domain="opencode", recipe=str(r), dry=False,
                            ctx=ctx))
    assert out["run_id"] == "ev-run"
    assert '"preflight"' in ctx.messages[0]
    assert '"est_cost":0.42' in ctx.messages[0]
    assert '"budget"' in ctx.messages[0]


def test_auth_env_roles_alias_body_limit_and_audit_file(monkeypatch, tmp_path,
                                                        capsys):
    from starlette.testclient import TestClient

    from mcp_trainer import auth
    from mcp_trainer.auth import BearerGate

    async def ok_app(scope, receive, send):
        while True:
            msg = await receive()
            if msg.get("type") != "http.request" or not msg.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": b'{"ok":true}'})

    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("MCP_TRAINER_AUDIT_LOG", str(audit_path))
    client = TestClient(BearerGate(ok_app, token="static-secret"))
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "list_runs", "arguments": {}}})
    hdr = {"Authorization": "Bearer a.b.c", "content-type": "application/json"}

    # prefixed IdP group claim and env-configured write role both work
    monkeypatch.setattr(auth, "_verify_oauth",
                        lambda tok: {"sub": "carol", "roles": ["grp:admin"]})
    assert client.post("/mcp", content=body, headers=hdr).status_code == 200
    monkeypatch.setenv("MCP_TRAINER_WRITE_ROLES", "custom-write")
    monkeypatch.setattr(auth, "_verify_oauth",
                        lambda tok: {"sub": "dan", "groups": ["custom-write"]})
    assert client.post("/mcp", content=body, headers=hdr).status_code == 200
    rows = [json.loads(line.split("qtrain-audit ", 1)[1]) for line in audit_path.read_text().splitlines() if line.startswith("qtrain-audit ")]
    assert any(r["principal"] == "carol" and r["role"] == "write" for r in rows)
    assert any(r["principal"] == "dan" and r["role"] == "write" for r in rows)

    # oversized request body is refused before parsing/forwarding
    monkeypatch.setattr(auth, "MAX_BODY_BYTES", 16)
    big = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                      "params": {"name": "list_runs",
                                 "arguments": {"pad": "x" * 100}}})
    r = client.post("/mcp", content=big, headers=hdr)
    assert r.status_code == 413


def test_list_runs_ledger_fallback_carries_feature_fields(tmp_path, monkeypatch):
    import time
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    monkeypatch.setattr(server, "ROOT", tmp_path)
    from orchestrator import progress as prog
    monkeypatch.setattr(prog, "read_index", lambda *a, **k: [])
    led = server._led()
    rid = led.create("train", {"domain": "persona",
                               "recipe": "persona/qwen.yaml",
                               "base_model": "Qwen/Qwen3.5-0.8B",
                               "from_run": "qwen#r1",
                               "image": "img:v1"}, provider="runpod")
    led.update(rid, state="done", artifact_uri="s3://a", price_hr=0.4,
               est_cost=0.5)
    time.sleep(0.01)
    out = tools["list_runs"].fn(limit=5)
    assert out["source"] == "ledger"
    row = out["runs"][0]
    assert row["run_id"] == rid
    assert row["status"] == "done"
    assert row["domain"] == "persona"
    assert row["recipe"] == "persona/qwen.yaml"
    assert row["base_model"] == "Qwen/Qwen3.5-0.8B"
    assert row["from_run"] == "qwen#r1"
    assert row["cost"] is not None
    assert row["seconds"] is not None


def test_budget_trend_is_ledger_backed_chronological(tmp_path, monkeypatch):
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    monkeypatch.setattr(server, "ROOT", tmp_path)
    led = server._led()
    r1 = led.create("train", {"domain": "a"}, provider="local")
    led.update(r1, state="done", price_hr=0.4, est_cost=0.2)
    import time as _t
    _t.sleep(0.01)
    r2 = led.create("train", {"domain": "b"}, provider="local")
    led.update(r2, state="done", price_hr=0.4, est_cost=0.3)
    out = tools["budget_trend"].fn(limit=10, provider="local")
    assert out["source"] == "ledger"
    assert out["count"] == 2
    assert [p["run_id"] for p in out["points"]] == [r1, r2]
    assert all(p["cost"] is not None for p in out["points"])
    assert "recorded" in out["semantics"]
