"""KB lane wiring (KB-LANE.md §3): twin paths, canonical identity, the
sem-index law, and the closed-world ASK subset. No network, no S3, no
.env — every transport is a fake; env reads happen ONLY at client
construction (Dav/Extract), which these tests never build.

Identity law under test: ttl@h must be merge-order-independent —
same facts, any rule order, same sha16 — because content-addressing
is the whole point of the kernel lane.
"""
import hashlib
import json

import pytest

from orchestrator import ingest

RULE_A = """@prefix my: <http://example.org/entity/> .
@prefix ai: <http://example.org/property/> .
my:pump1 ai:hasStatus my:Active .
my:pump1 ai:riskScore 7 .
my:site1 ai:hasEquipment my:pump1 .
"""

# overlapping fact + one extra, SAME qnames: dedupe must collapse it
RULE_B = """@prefix my: <http://example.org/entity/> .
@prefix ai: <http://example.org/property/> .
my:pump1 ai:hasStatus my:Active .
my:site1 ai:inspectedBy my:inspector7 .
"""


class FakeDav:
    """duck-typed Dav: dict-backed, HEAD always answers with an etag."""

    def __init__(self, files: dict[str, str], etags: dict[str, str] | None = None):
        self.files = dict(files)
        self.etags = etags or {}
        self.puts: list[str] = []
        self.deletes: list[str] = []

    def head(self, path):
        if path not in self.files:
            return 404, "", 0
        return 200, self.etags.get(path, "etag-" + path), len(self.files[path])

    def get(self, path):
        if path not in self.files:
            return 404, b""
        return 200, self.files[path].encode()

    def put(self, path, data):
        self.puts.append(path)
        self.files[path] = data.decode() if isinstance(data, bytes) else data
        return 201

    def delete(self, path):
        self.deletes.append(path)
        self.files.pop(path, None)
        return 204


class FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def get(self, key):
        return self.objects.get(key)

    def put(self, key, data, content_type="application/octet-stream"):
        self.objects[key] = data


def twin_info(**sem):
    return json.dumps({"source": "vault/specs/pump.pdf",
                       "sourceEtag": "etag-vault/specs/pump.pdf",
                       "status": "ok", "extractor": "docling",
                       "extractedAt": "2026-12-01T10:00:00Z",
                       "artifacts": {"md": {}, "ttl": {}, "info": {}},
                       "sem": {k: v for k, v in sem.items()}})


def ok(path):
    return {"status": "ok", "artifact": {"path": path}}


# ------------------------------------------------------------------ paths


def test_twin_base_layout():
    assert ingest.twin_base("vault/specs/pump.pdf") == "vault.meta/specs/pump.pdf"
    assert ingest.twin_base("media/x.jpg") == "media.meta/x.jpg"


def test_twin_base_idempotent_and_pathless():
    assert ingest.twin_base("vault.meta/specs/pump.pdf") == "vault.meta/specs/pump.pdf"
    with pytest.raises(ingest.IngestError):
        ingest.twin_base("vault")          # mount-only: no rel, no answer


def test_graph_key():
    assert ingest.graph_key("construction", "abcd1234") == \
        "graphs/construction/abcd1234.ttl"


# ------------------------------------------------- canonicalize (identity)


def test_canonical_order_independent():
    t1, s1 = ingest.canonical_ttl([("a", RULE_A), ("b", RULE_B)])
    t2, _s2 = ingest.canonical_ttl([("b", RULE_B), ("a", RULE_A)])
    assert t1 == t2
    assert hashlib.sha256(t1.encode()).hexdigest()[:16] == \
        hashlib.sha256(t2.encode()).hexdigest()[:16]
    # overlapping fact present exactly once
    assert t1.count("my:pump1 ai:hasStatus my:Active") == 1
    assert s1["triples"] == 4


def test_canonical_prefix_collision_counted_not_silent():
    bad = "@prefix my: <http://elsewhere/entity/> .\nmy:x ai:p my:y .\n"
    _t, s = ingest.canonical_ttl([("a", RULE_A), ("bad", bad)])
    assert s["prefix_collisions"] == 1        # L3 drift made visible


# --------------------------------------------------------------- status


def test_status_pending_without_info():
    d = FakeDav({"vault/specs/pump.pdf": "x"})
    out = ingest.status("vault/specs/pump.pdf", dav=d)
    assert out["state"] == "pending"
    assert out["twin"] == "vault.meta/specs/pump.pdf"


def test_status_reads_sem_index_and_staleness():
    d = FakeDav({
        "vault/specs/pump.pdf": "bytes",
        "vault.meta/specs/pump.pdf.info": twin_info(
            **{"pump.specs": ok("vault.meta/specs/pump.pdf.sem.pump.specs.ttl"),
               "org.ims": {"status": "failed", "error": "shacl: 2 foci"}}),
    })
    out = ingest.status("vault/specs/pump.pdf", dav=d)
    assert out["state"] == "ok"
    assert out["rules"]["pump.specs"]["verdict"] == "ok"
    assert out["rules"]["org.ims"]["detail"] == "shacl: 2 foci"

    # source etag moved → one compare → stale (README law)
    d.etags["vault/specs/pump.pdf"] = "etag-NEW"
    out = ingest.status("vault/specs/pump.pdf", dav=d)
    assert out["state"] == "stale"


# ------------------------------------------------------------------- pull


@pytest.fixture()
def pump_vault():
    sem_a = "vault.meta/specs/pump.pdf.sem.pump.specs.ttl"
    sem_b = "vault.meta/specs/pump.pdf.sem.org.ims.ttl"
    d = FakeDav({
        "vault/specs/pump.pdf": "raw",
        "vault.meta/specs/pump.pdf.info": twin_info(
            **{"pump.specs": ok(sem_a), "org.ims": ok(sem_b),
               "hazards.swms": {"status": "skipped",
                                "note": "no markdown evidence"}}),
        sem_a: RULE_A,
        sem_b: RULE_B,
        "vault.meta/specs/pump.pdf.ttl": "@base <urn:prov> .\n",  # prov twin
    })
    return d, FakeS3()


def test_pull_mints_ttl_h_and_indexes(pump_vault, tmp_path):
    d, s3 = pump_vault
    idx = tmp_path / "graphs.jsonl"
    row = ingest.pull("vault/specs/pump.pdf", "construction",
                      dav=d, get_fn=s3.get, put_fn=s3.put, index=idx)
    assert row["created"] is True
    assert row["triples"] == 4 and row["rules"]["hazards.swms"] == "skipped"
    dom, sha = row["ttl_h"].split("@")
    assert dom == "construction" and len(sha) == 16
    assert row["key"] == f"graphs/construction/{sha}.ttl"
    body = s3.objects[row["key"]].decode()
    assert "my:pump1 ai:riskScore 7" in body
    # KB-LANE D2: provenance twin NOT merged by default
    assert "@base" not in body and "prov" not in row["rules"]
    assert json.loads(idx.read_text().strip())["ttl_h"] == row["ttl_h"]


def test_pull_idempotent_same_bytes_same_hash(pump_vault, tmp_path):
    d, s3 = pump_vault
    idx = tmp_path / "graphs.jsonl"
    r1 = ingest.pull("vault/specs/pump.pdf", "construction",
                     dav=d, get_fn=s3.get, put_fn=s3.put, index=idx)
    r2 = ingest.pull("vault/specs/pump.pdf", "construction",
                     dav=d, get_fn=s3.get, put_fn=s3.put, index=idx)
    assert r2["created"] is False and r2["ttl_h"] == r1["ttl_h"]


def test_pull_without_ok_shards_refuses(pump_vault, tmp_path):
    d, s3 = pump_vault
    d.files["vault.meta/specs/pump.pdf.info"] = twin_info(
        **{"org.ims": {"status": "failed", "error": "shacl"}})
    out = ingest.pull("vault/specs/pump.pdf", "construction",
                      dav=d, get_fn=s3.get, put_fn=s3.put,
                      index=tmp_path / "graphs.jsonl")
    assert "error" in out and not s3.objects   # gap report, not an artifact


def test_pull_missing_info_reports_hint(pump_vault, tmp_path):
    d, s3 = pump_vault
    del d.files["vault.meta/specs/pump.pdf.info"]
    out = ingest.pull("vault/specs/pump.pdf", "construction",
                      dav=d, get_fn=s3.get, put_fn=s3.put,
                      index=tmp_path / "graphs.jsonl")
    assert "not extracted" in out["error"]


# ------------------------------------------------------------- ASK subset


def test_ask_bindings_and_join():
    text, _s = ingest.canonical_ttl([("a", RULE_A), ("b", RULE_B)])
    out = ingest.ask(text, ["my:site1 ai:hasEquipment ?pump",
                            "?pump ai:hasStatus ?st"])
    assert out["answer"] is True
    assert out["solutions"][0]["?pump"] == "my:pump1"
    assert out["solutions"][0]["?st"] == "my:Active"


def test_ask_literals_and_a_predicate():
    text, _s = ingest.canonical_ttl([("a", RULE_A)])
    assert ingest.ask(text, ["my:pump1 ai:riskScore 7"])["answer"] is True
    assert ingest.ask(text, ["my:pump1 ai:riskScore 9"])["answer"] is False
    # closed-world: absent fact = NOT-DERIVABLE (the P12 gold shape)
    assert ingest.ask(text, ["?s ai:holdsCert ?c"])["answer"] is False


def test_ask_malformed_pattern():
    with pytest.raises(ingest.IngestError):
        ingest.ask(RULE_A, ["my:a ai:b"])


# ----------------------------------------------------------------- query


def test_query_via_index_and_graphs_list(pump_vault, tmp_path):
    d, s3 = pump_vault
    idx = tmp_path / "graphs.jsonl"
    row = ingest.pull("vault/specs/pump.pdf", "construction",
                      dav=d, get_fn=s3.get, put_fn=s3.put, index=idx)
    out = ingest.query(row["ttl_h"], ["my:site1 ai:inspectedBy ?who"],
                       get_fn=s3.get, index=idx)
    assert out["answer"] is True
    assert out["solutions"][0]["?who"] == "my:inspector7"
    graphs = ingest.list_graphs("construction", index=idx)
    assert [g["ttl_h"] for g in graphs] == [row["ttl_h"]]
    assert ingest.list_graphs("queer", index=idx) == []
    with pytest.raises(ingest.IngestError):
        ingest.query("nope@0000000000000000", ["?s ?p ?o"],
                     get_fn=s3.get, index=idx)


# ------------------------------------------------- fleet sem-lane format ---
# The rmcp-extract emitter's ACTUAL bytes (pinned from a live run 2026-12-01):
# @base, <#e/slug> entities under the deployment file IRI, ;/, lists across
# lines, full-IRI rdf:type, "20"^^<xsd:integer> typed literals, a per-run
# #gen-… summary node, prov: artifact references. Identity law: the host,
# the file name and the vocab face must NOT enter the bytes.

FLEET_A = """@base <http://127.0.0.1:3116/vault.meta/specs/SWMS-mwbr4ndg.pdf.sem.hazards.swms.ttl> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix ex: <http://127.0.0.1:3017/vocab.ttl#> .
@prefix entities: <https://w3id.org/digitalconstruction/0.5/Entities#> .

<#e/fall-from-height>   ex:evidence "fall from height" ;
  <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> entities:Equipment ;
  rdfs:label "Fall from height" ;
  entities:isLocatedIn <#e/slab-pour> ;
  prov:wasDerivedFrom <http://127.0.0.1:3116/vault.meta/specs/SWMS-mwbr4ndg.pdf.md> .

<#gen-vault-specs-SWMS-mwbr4ndg.pdf-abc-hazards.swms-def>   ex:dropped "20"^^<http://www.w3.org/2001/XMLSchema#integer> ;
  ex:triples "3"^^<http://www.w3.org/2001/XMLSchema#integer> .
"""

# same facts, different deployment host + revision file name → same ttl@h
FLEET_B = FLEET_A.replace("127.0.0.1:3116", "192.168.20.222:3016") \
                 .replace("127.0.0.1:3017", "192.168.20.222:3017") \
                 .replace("SWMS-mwbr4ndg", "SWMS-mwe3dj3v")


def test_fleet_reader_statements():
    stmts, decl, errs = ingest.parse_turtle(FLEET_A)
    assert errs == 0
    subs = {s for s, _p, _k, _o in stmts}
    # fragments resolve AGAINST the base (the bug this pins): entity
    # subjects must carry their #e/… identity, not collapse to the base
    assert "http://127.0.0.1:3116/vault.meta/specs/SWMS-mwbr4ndg.pdf.sem.hazards.swms.ttl#e/fall-from-height" in subs
    # typed literal "20"^^<full-IRI> is ONE token (object is lit 20)
    drop = [o for _s, p, _k, o in stmts if p.endswith("#dropped")]
    assert drop == ["20"]


def test_fleet_canonical_collapses_deployment_keeps_registry():
    text, s = ingest.canonical_ttl([("hazards.swms", FLEET_A)])
    assert "#gen" not in text and "prov" not in text.lower()
    assert "kb:fall-from-height" in text
    assert "kb:slab-pour" in text
    assert "Entities:isLocatedIn" in text           # registry kept canonical
    assert "127.0.0.1" not in text                  # identity law
    assert "mwbr4ndg" not in text                   # file name out of identity
    assert s["triples"] == 4                        # evidence+type+label+loc


def test_fleet_revision_identity():
    t1, _s1 = ingest.canonical_ttl([("r", FLEET_A)])
    t2, _s2 = ingest.canonical_ttl([("r", FLEET_B)])
    assert t1 == t2                                 # cross-host, cross-revision


def test_fleet_evidence_survives_as_literal():
    text, _s = ingest.canonical_ttl([("r", FLEET_A)])
    res = ingest.ask(text, ['kb:fall-from-height kbv:evidence ?q'])
    assert res["answer"] is True
    assert res["solutions"][0]["?q"] == '"fall from height"'
