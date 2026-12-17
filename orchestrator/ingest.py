"""KB lane wiring (KB-LANE.md §3, FRAMEWORK §6 ingest.*/graphs.query).

Three clients of the Rust fleet contracts, one content-addressed kernel:

    put   — DAV PUT into the vault; the rmcp-files notify hub (match:
            [vault]) fans out to rmcp-extract ITSELF, so a plain PUT is
            already the full ingest trigger. The direct hook path is
            same-node only (extract binds 127.0.0.1, invariant 5).
    status— reads the `.info` twin: state, staleness (one compare:
            info.sourceEtag vs files.head(source) now — rmcp-extract
            README law), per-rule sem verdicts. The `.info` IS the
            sem index (pipeline.rs::delete_lane).
    pull  — merges the `*.sem.<rule>.ttl` siblings (status-ok only,
            sorted by rule name so merge order can't leak into the
            identity) through the FLEET TURTLE READER below, canonical-
            izes (namespaced-stable qname lines, dedupe, sort), hashes →
            `ttl@h` (domain@sha16, the dataset@h convention of corpora
            §8) → S3 graphs/<domain>/<sha16>.ttl (FRAMEWORK L1: S3 not
            git) + one line in state/graphs.jsonl. Zero-fact graphs
            REFUSE to materialize: empty is a gap report, not artifact.
    query — BGP ASK over a ttl@h using the SAME parse_ttl the synthesis
            engine uses (oracles reused, never reimplemented — synth.py
            docstring law). Subset of SPARQL, honest about it: triple
            patterns with ?vars, literals, and `a`; the full power of
            the graph stays on the funnel/SHACL side.

Why the fleet reader is separate from synth's parse_ttl: rmcp-extract
emits REAL turtle (@base, ;/,-lists across lines, full-IRI predicates,
<#e/slug> entities) and synth's parser is the closed-world FIXTURE
subset by law (L3 — the oracle is shared; this lane adapts to it, never
the reverse). The canonical output of THIS module is deliberately
fixture-shaped, so what the kernel holds is what synth graph reads.

Canonicalization is also the IDENTITY normalization: deployment URIs
(the dav host, the per-install ex: vocab IRI) never enter the bytes —
the same facts extracted behind any host mint the same ttl@h. Prov
plumbing is dropped (KB-LANE D2: facts in WORLD, not metadata).

Reuse laws: storage.get_object/put_object for the kernel lane unless
KB_GRAPH_DIR names a local stand-in (dev boxes); env via
orchestrator.config (load_dotenv at entry points only — never mid-
process). DAV auth: Basic, username slot IGNORED by the server
(rmcp-files webdav.rs::authenticate), token in the password slot.

Twin path law (rmcp-extract derive_meta_path): source "vault/specs/
pump.pdf" → base "vault.meta/specs/pump.pdf"; artifacts {base}.md/
.ttl/.info, semantic siblings {base}.sem.<rule>.ttl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import httpx

from . import storage
from .config import ROOT, load_dotenv

# repo-level state, runs/index.jsonl pattern: the kernel's graph index.
# The index is REGENERABLE (S3/local-dir bytes are the truth) — never
# hand-edit it.
INDEX = ROOT / "state" / "graphs.jsonl"

_SOLUTIONS_CAP = 200


class IngestError(RuntimeError):
    pass


def _kernel_lane():
    """(get_fn, put_fn): S3 via storage, UNLESS KB_GRAPH_DIR points at a
    local stand-in directory (dev boxes without the cluster lane — the
    ttl@h identity law is lane-independent, only the bytes' home moves).
    Env is read at CALL time (config seam), never at import."""
    load_dotenv()
    local = os.environ.get("KB_GRAPH_DIR", "").strip()
    if local:
        base = Path(local)
        if not base.is_absolute():
            base = ROOT / base

        def _get(key: str) -> bytes | None:
            p = base / key
            return p.read_bytes() if p.is_file() else None

        def _put(key: str, data: bytes, content_type: str = "") -> None:
            p = base / key
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        return _get, _put
    return storage.get_object, storage.put_object


# ------------------------------------------------------------------ paths


def twin_base(source: str, meta_suffix: str = ".meta") -> str:
    """vault/<rel> → vault.meta/<rel> — the rmcp-extract layout convention.
    Idempotent (a twin base maps to itself); refuses pathless mounts."""
    mount, sep, rest = source.partition("/")
    if not sep or not rest:
        raise IngestError(f"source must be <mount>/<path>, got {source!r}")
    if mount.endswith(meta_suffix):
        return source
    return f"{mount}{meta_suffix}/{rest}"


def graph_key(domain: str, sha16: str) -> str:
    """Kernel S3 key (FRAMEWORK L1): graphs/<domain>/<sha16>.ttl."""
    return f"graphs/{domain}/{sha16}.ttl"


# --------------------------------------------------------------- clients


class Dav:
    """WebDAV client for rmcp-files: exactly the verbs the lane needs
    (HEAD/GET/PUT/DELETE), Basic auth, token in the password slot.
    Returns raw status codes — callers decide what 404 means."""

    def __init__(self, base: str | None = None, token: str | None = None,
                 user: str = "orchestrator", timeout: float = 60.0):
        load_dotenv()
        self.base = (base or os.environ.get("FILES_DAV",
                       # pi00 decommissioned 2026-12-18: the DAV daemon
                       # now rides the cluster (rmcp-files on daddy). From
                       # the workstation, tunnel it: ssh -N -L
                       # 13016:10.9.0.5:3016 me@192.168.20.222 (KB-LANE 5).
                       "http://127.0.0.1:13016/dav")).rstrip("/")
        self.token = token if token is not None else os.environ.get(
            "FILES_TOKEN", "")
        if not self.token:
            raise IngestError("FILES_TOKEN unset — needs an rmcp-files ADMIN "
                              "token (same class EXTRACT_TOKEN holds); never "
                              "committed, env-only (config seam law).")
        self.timeout = timeout
        # username is IGNORED server-side (digest of the password slot is
        # the credential); kept because Basic demands one.
        self._auth = httpx.BasicAuth(user, self.token)

    def url(self, path: str) -> str:
        return f"{self.base}/{urllib.parse.quote(path.lstrip('/'))}"

    def _request(self, method: str, path: str, **kw):
        try:
            return httpx.request(method, self.url(path), auth=self._auth,
                                 timeout=self.timeout, **kw)
        except httpx.HTTPError as e:
            raise IngestError(f"DAV {method} {path}: {e}") from e

    def head(self, path: str) -> tuple[int, str, int]:
        """→ (status, etag, size). 405/400 (origin without HEAD, the
        dav.rs law) and transport gaps → empty etag: 'not comparable',
        never 'gone'."""
        r = self._request("HEAD", path)
        if r.status_code in (400, 405):
            return r.status_code, "", 0
        return (r.status_code,
                (r.headers.get("etag") or "").strip('"'),
                int(r.headers.get("content-length") or 0))

    def get(self, path: str) -> tuple[int, bytes]:
        r = self._request("GET", path)
        return r.status_code, r.content

    def put(self, path: str, data: bytes) -> int:
        return self._request("PUT", path, content=data).status_code

    def delete(self, path: str) -> int:
        return self._request("DELETE", path).status_code


class Extract:
    """rmcp-extract sidecar control face (loopback-only by deployment:
    reachable same-node only — the PUT→hub path is the remote one)."""

    def __init__(self, base: str | None = None, timeout: float = 15.0):
        load_dotenv()
        self.base = (base or os.environ.get("EXTRACT_URL", "")).rstrip("/")
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.base)

    def _request(self, method: str, route: str, **kw):
        if not self.configured:
            raise IngestError("EXTRACT_URL unset — the sidecar binds "
                              "127.0.0.1 only; direct hooks/re-extract are "
                              "same-node operations (invariant 5). Normal "
                              "ingest is just a DAV PUT: the hub fans out.")
        try:
            return httpx.request(method, f"{self.base}{route}",
                                 timeout=self.timeout, **kw)
        except httpx.HTTPError as e:
            raise IngestError(f"extract {method} {route}: {e}") from e

    def healthz(self) -> dict:
        return self._request("GET", "/healthz").json()

    def rules(self) -> dict:
        return self._request("GET", "/rules").json()

    def hook(self, path: str, event: str = "write") -> dict:
        r = self._request("POST", "/hooks/vault",
                          json={"event": event, "path": path})
        return r.json()

    def re_extract(self, paths: list[str]) -> dict:
        r = self._request("POST", "/re-extract", json={"paths": paths})
        return r.json()


# ------------------------------------------------ fleet turtle + canonical


_TOK = re.compile(r"""
    (?P<ws>\s+)
  | (?P<iri><[^>\s]+>)
  | (?P<lit>"(?:[^"\\]|\\.)*"(?:\^\^(?:[\w\-]+:)?[\w\-]+|\^\^<[^>\s]+>|@[\w\-]+)?)
  | (?P<name>[A-Za-z_][\w\-]*(?::[\w\-]*)?)
  | (?P<punct>[.;,])
  | (?P<comment>\#[^\n]*)
  | (?P<num>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
""", re.X)

_SCHEME = re.compile(r"^[A-Za-z][\w+.-]*:")

_NS_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_NS_RDFS = "http://www.w3.org/2000/01/rdf-schema#"
_NS_PROV = "http://www.w3.org/ns/prov#"
_NS_ENT = "urn:kb:entity#"          # doc entities (#e/slug), host-stripped
_NS_VOCAB = "urn:kb:vocab#"         # per-deploy ex: vocab, host-stripped
_DROP_NS = (_NS_PROV,)


def _expand(term: str, prefixes: dict[str, str], base: str) -> tuple[str, str]:
    """token → (kind, value). kind in iri|lit|num|bool. xsd datatypes are
    STRIPPED (the funnel validated them upstream; synth's literal rows are
    datatype-free) but numeric-looking typed values stay bare (num) so the
    fixture reader reads them as numbers, the same shape as the hand
    fixtures (ai:riskScore 7)."""
    if term.startswith("<") and term.endswith(">"):
        v = term[1:-1]
        if base and not _SCHEME.match(v):
            # turtle relative resolution (the emitter uses #frag + full
            # URLs; "/"-roots and bare names handled for completeness)
            if v.startswith("#"):
                v = base + v
            elif v.startswith("/"):
                mm = re.match(r"^([A-Za-z][\w+.-]*://[^/]+)", base)
                v = (mm.group(1) if mm else base.rstrip("/")) + v
            else:
                v = base.rsplit("/", 1)[0] + "/" + v
        return "iri", v
    if term.startswith('"'):
        inner = term[1:]
        cut = len(inner)
        for marker in ('"^^', '"@', '"'):
            i = inner.find(marker)
            if i != -1:
                cut = min(cut, i)
        val = inner[:cut].replace('\\"', '"').replace("\\\\", "\\")
        if re.fullmatch(r"-?\d+(\.\d+)?", val):
            return "num", val
        if val in ("true", "false"):
            return "bool", val
        return "lit", val
    if term in ("true", "false"):
        return "bool", term
    if re.fullmatch(r"-?\d+(\.\d+)?([eE][+-]?\d+)?", term):
        return "num", term
    if ":" in term:
        pfx, _, local = term.partition(":")
        if pfx in prefixes:
            return "iri", prefixes[pfx] + local
    return "iri", term              # bare/undeclared: keep verbatim


def parse_turtle(text: str):
    """(statements, ns→declared-prefix hints, errors) over a REAL turtle
    subset: @base/@prefix pre-pass, then subject (pred obj,obj* ;*) .
    with ;/, flowing across lines. `a` folds to rdf:type."""
    prefixes: dict[str, str] = {}
    base = ""
    body: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"^@?prefix\s+([\w\-]*):\s*<([^>]*)>\s*\.?$", s, re.I)
        if m:
            prefixes[m.group(1)] = m.group(2)
            continue
        m = re.match(r"^@?base\s+<([^>]*)>\s*\.?$", s, re.I)
        if m:
            base = m.group(1)
            continue
        if s.startswith("#") or not s:
            continue
        body.append(line)
    src = "\n".join(body)
    toks: list[str] = []
    errs = 0
    pos = 0
    while pos < len(src):
        m = _TOK.match(src, pos)
        if not m:
            errs += 1
            pos += 1
            continue
        pos = m.end()
        if m.lastgroup in ("ws", "comment"):
            continue
        toks.append(m.group())

    def ex(tok: str) -> tuple[str, str]:
        return _expand(tok, prefixes, base)

    out: list[tuple[str, str, str, str]] = []   # (s,p,o_kind,o_value)
    i, n = 0, len(toks)
    while i < n:
        s_kind, s_val = ex(toks[i])
        i += 1
        if s_kind != "iri":
            errs += 1
            continue
        while i < n:
            tok = toks[i]
            if tok == ".":
                i += 1
                break
            if tok == ";":
                i += 1
                continue
            if tok == ",":
                errs += 1
                i += 1
                continue
            # predicate position
            if tok == "a":
                p_val = _NS_RDF + "type"
                i += 1
            else:
                p_kind, p_val = ex(tok)
                i += 1
            while i < n:
                t2 = toks[i]
                if t2 in (".", ";"):
                    break
                if t2 == ",":
                    i += 1
                    continue
                o_kind, o_val = ex(t2)
                i += 1
                out.append((s_val, p_val, o_kind, o_val))
    return out, {ns: p for p, ns in prefixes.items()}, errs


def _local(tail: str) -> str:
    tail = re.sub(r"[^\w.\-]", "-", tail).strip("-._") or "x"
    if not re.match(r"^[A-Za-z_]", tail):
        tail = "n-" + tail
    return tail


def _split_iri(v: str) -> tuple[str, str]:
    """IRI → (namespace, local) — # wins, else last /."""
    cut = v.rfind("#")
    if cut == -1 or "/" in v[cut:]:
        cut = v.rfind("/")
    return v[:cut + 1], v[cut + 1:]


def _registry_name(ns: str) -> str | None:
    """Stable short prefix for a registry namespace (w3id/purl trains):
    the LAST path segment before the fragment ('Entities', not '0.5')."""
    stem = ns.rstrip("#/")
    segs = [s for s in stem.split("/") if s and not re.fullmatch(r"[\d.]+", s)]
    name = re.sub(r"[^\w]", "", segs[-1]) if segs else ""
    if not name or not re.match(r"^[A-Za-z]", name):
        return None
    return name


def canonical_ttl(shards: list[tuple[str, str]]) -> tuple[str, dict]:
    """Merge (label, fleet-turtle-text) shards into ONE canonical,
    synth-readable document: stable @prefix block + sorted unique qname
    fact lines. Merge-order-independent BY CONSTRUCTION — same facts, any
    order/rules, same sha256 (the ttl@h identity law, KB-LANE §3).

    Identity normalization: doc entities (<#e/slug> under the per-deploy
    @base) and the loopback-host ex: vocab namespace collapse to the
    stable urn:kb namespaces; registry IRIs (w3id.org DiCon) keep their
    canonical namespace named from the IRI itself; prov:/@base plumbing
    is DROPPED (KB-LANE D2). Two shards colliding on one prefix name
    are counted, never absorbed silently (L3 drift visible).

    Returns (text, stats)."""
    all_stmts: list[tuple[str, str, str, str, str]] = []  # base,s,p,k,o
    hints: dict[str, str] = {}
    bases: list[str] = []
    skipped = 0
    for _label, text in shards:
        stmts, decl, errs = parse_turtle(text)
        m = re.search(r"^@base\s+<([^>]*)>", text, re.M | re.I)
        b = m.group(1) if m else ""
        if b:
            bases.append(b)
        for _s, _p, _k, _o in stmts:
            all_stmts.append((b, _s, _p, _k, _o))
        for ns, pfx in decl.items():
            hints.setdefault(ns, pfx)
        skipped += errs

    def _netloc(v: str) -> str:
        m = re.match(r"^[A-Za-z][\w+.-]*://([^/]+)", v)
        return m.group(1) if m else ""

    dep_hosts = {_netloc(b) for b in bases} - {""}

    def is_deployment(ns: str) -> bool:
        """The IRI family that identifies WHERE it was extracted, not
        WHAT it says: under the shard @base (doc entities), the fleet
        vocab face (*/vocab.ttl#), or the same host as the base (the
        dav:/ex: declarations). These collapse to urn:kb — the same
        facts minted behind any host yield the same ttl@h."""
        return ns.endswith("/vocab.ttl#") or any(
            ns == b or ns == b + "#" or ns.startswith(b + "/")
            or ns.startswith(b + "#") for b in bases) or _netloc(ns) in dep_hosts

    namespaces: set[str] = set()
    for _b, s, p, o_kind, o in all_stmts:
        for kind, v in (("iri", s), ("iri", p), (o_kind, o)):
            if kind == "iri" and _SCHEME.match(v):
                namespaces.add(_split_iri(v)[0])

    prefixes: dict[str, str] = {}    # ns → prefix name (no colon)
    taken: set[str] = set()
    renames = 0

    def assign(ns: str, want: str) -> None:
        nonlocal renames
        cand, k = re.sub(r"^\d", "n-", want) or "p", 1
        while cand in taken:
            cand = f"{want}{k}"
            k += 1
            renames += 1
        taken.add(cand)
        prefixes[ns] = cand

    # claim the stable urn:kb names FIRST: every folded qname (deployment
    # entities/vocab) then resolves through the same map, so the emitted
    # @prefix block ALWAYS declares what the fact lines use — the IR
    # checker's E1_UNDECLARED_PREFIX is a hard law, not a suggestion
    # (measured 2026-12-01: first fleet graphs preflight-FAILED 0/4
    # families until exactly this was fixed).
    assign(_NS_ENT, "kb")
    assign(_NS_VOCAB, "kbv")

    for ns in sorted(namespaces):
        if ns in (_NS_ENT, _NS_VOCAB):
            continue
        if ns == _NS_RDF:
            assign(ns, "rdf")
        elif ns == _NS_RDFS:
            assign(ns, "rdfs")
        elif ns in _DROP_NS or is_deployment(ns):
            continue
        elif ns.startswith(("https://w3id.org/", "http://purl.org/")):
            assign(ns, _registry_name(ns) or hints.get(ns, "") or "reg")
        else:
            assign(ns, hints.get(ns) or "p")

    def qname(v: str, default_ns: str = _NS_ENT) -> str | None:
        for d in _DROP_NS:
            if v.startswith(d):
                return None
        ns, local = _split_iri(v)
        if not _SCHEME.match(v):
            ns, local = default_ns, v          # bare term: entity space
        pfx = prefixes.get(ns)
        if pfx is None:
            # deployment family (base/dav/ex-host IRIs) or undeclared:
            # fold to the stable urn:kb space — host and file name
            # NEVER enter the identity bytes
            fold = prefixes[_NS_VOCAB] if default_ns == _NS_VOCAB \
                else prefixes[_NS_ENT]
            return fold + ":" + _local(local or v)
        return pfx + ":" + _local(local)

    facts: set[tuple[str, str, str]] = set()
    dropped = 0
    dropped_meta = 0
    for b, s, p, o_kind, o in all_stmts:
        if any(v.startswith(d) for d in _DROP_NS for v in (s, p,
                                                           o if o_kind == "iri" else "")):
            dropped += 1
            continue
        if b and (s == b or s.startswith(b + "#gen") or s == b + "#"
                  or s.startswith(b + "#rule")):
            # fleet per-run SUMMARY block (ex:triples/ex:dropped keyed on
            # the @base's #gen node) AND the #rule SoftwareAgent node
            # (pack label): metadata keyed on rule text, not facts —
            # never enters the identity bytes (measured 2026-12-01: one
            # kb:rule label triple leaked into every canonical graph,
            # ~14 quiz-the-rule rows in the first construction bundle)
            dropped_meta += 1
            continue
        sq, pq = qname(s), qname(p, _NS_VOCAB)
        if o_kind == "iri":
            oq = qname(o)
            if oq is None:
                dropped += 1
                continue
            o_ir = oq
        elif o_kind == "num" or o_kind == "bool":
            o_ir = o
        else:
            o_ir = '"' + o.replace("\\", "\\\\").replace('"', '\\"') + '"'
        if sq is None or pq is None:
            dropped += 1
            continue
        facts.add((sq, pq, o_ir))

    collisions = renames          # same qname, different namespace (L3-visible)
    if not facts:
        return "", {"triples": 0, "prefixes": 0, "skipped": skipped,
                    "dropped": dropped, "prefix_collisions": collisions}
    inv = {p: ns for ns, p in prefixes.items()}
    lines = [f"@prefix {p}: <{inv[p]}> ." for p in sorted(inv)]
    lines += sorted(f"{s} {p} {o} ." for s, p, o in facts)
    text = "\n".join(lines) + "\n"
    return text, {"triples": len(facts), "prefixes": len(inv),
                  "skipped": skipped, "dropped": dropped,
                  "prefix_collisions": collisions}


# ------------------------------------------------------------------ verbs


def _sem_verdict(entry) -> tuple[str, str]:
    """(.info sem entry) → (verdict, artifact_path). Defensive parsing:
    the TS/Rust shapes carry artifact.path on success and error/note
    text on failure; only a present artifact path makes a shard real."""
    if not isinstance(entry, dict):
        return "malformed", ""
    status = entry.get("status")
    art = (entry.get("artifact") or {}).get("path") if isinstance(
        entry.get("artifact"), dict) else entry.get("artifact")
    if status and status != "ok":
        return str(status), str(art or "")
    if art:
        return "ok", str(art)
    return "failed", ""


def put_file(local_path: str | Path, domain: str, name: str | None = None,
             dav: Dav | None = None, store: str | None = None,
             hook: bool = False, flow: str = "unset") -> dict:
    """Ingest one source document (KB-LANE §3 flow). The DAV PUT is the
    trigger — rmcp-files fans the write event to the extract sidecar
    itself. hook=True ALSO posts the event directly (same-node only;
    for dev boxes without the hub). flow records the KB-LANE L5
    classification (kb|rag|weights|forbidden) on the receipt: only
    `weights` sources may later reach dataset.build — merged adapters
    inherit their sources' classification (merge is a copy, not a link)."""
    load_dotenv()
    src = Path(local_path)
    data = src.read_bytes()
    store = store or os.environ.get("KB_STORE", "vault")
    target = f"{store}/{domain.strip('/')}/{name or src.name}"
    d = dav or Dav()
    code = d.put(target, data)
    if code not in (200, 201, 204):
        raise IngestError(f"DAV PUT {target} → {code}")
    receipt: dict = {"source": target, "bytes": len(data),
                     "sha256": hashlib.sha256(data).hexdigest()[:16],
                     "status": code, "flow": flow}
    if hook:
        receipt["hooked"] = Extract().hook(target)
    return receipt


def status(source: str, dav: Dav | None = None) -> dict:
    """Funnel truth for one source via its `.info` twin. state:
    pending (no twin yet) | stale (source etag moved) | <info.status>."""
    d = dav or Dav()
    base = twin_base(source)
    code, raw = d.get(f"{base}.info")
    if code == 404:
        return {"source": source, "twin": base, "state": "pending"}
    if code not in (200, 204):
        raise IngestError(f"DAV GET {base}.info → {code}")
    info = json.loads(raw)
    s_code, etag, _size = d.head(source)
    stale = bool(etag) and bool(info.get("sourceEtag")) \
        and etag != info["sourceEtag"]
    rules = {}
    for rule, entry in sorted((info.get("sem") or {}).items()):
        verdict, path = _sem_verdict(entry)
        rules[rule] = {"verdict": verdict, "artifact": path,
                       "detail": entry.get("error") or entry.get("note")
                       or ""}
    return {"source": source, "twin": base,
            "state": "stale" if stale else info.get("status", "done"),
            "extractedAt": info.get("extractedAt", ""),
            "extractor": info.get("extractor", ""),
            "artifacts": sorted((info.get("artifacts") or {}).keys()),
            "rules": rules, "note": info.get("note", ""),
            "etag_comparable": bool(etag)}


def pull(source: str, domain: str, dav: Dav | None = None,
         include_prov: bool = False, get_fn=None, put_fn=None,
         index: Path | None = None) -> dict:
    """vault.meta sem twins → canonical ttl@h in the kernel (S3) +
    index line. Idempotent: content-addressed, re-pull of unchanged
    bytes returns created=false without touching S3. KB-LANE D2: the
    provenance twin is EXCLUDED by default — WORLD blocks carry facts,
    not extraction metadata.

    get_fn/put_fn/index are the test seam (default _kernel_lane + INDEX)."""
    d = dav or Dav()
    if get_fn is None or put_fn is None:
        kget, kput = _kernel_lane()
        get_fn = get_fn or kget
        put_fn = put_fn or kput
    index = index or INDEX
    base = twin_base(source)
    code, raw = d.get(f"{base}.info")
    if code != 200:
        return {"source": source, "error": f"no .info (DAV {code}) — "
                "not extracted yet? (bin/ingest status for truth)"}
    info = json.loads(raw)
    rules: dict[str, str] = {}
    shards: list[tuple[str, str]] = []
    for rule, entry in sorted((info.get("sem") or {}).items()):
        verdict, path = _sem_verdict(entry)
        rules[rule] = verdict
        if verdict != "ok" or not path:
            continue                       # visible in the report, never merged
        t_code, ttl = d.get(path)
        if t_code == 200:
            shards.append((rule, ttl.decode("utf-8", "replace")))
        else:
            rules[rule] = f"missing({t_code})"
    if include_prov:
        p_code, prov = d.get(f"{base}.ttl")
        if p_code == 200:
            shards.append(("prov", prov.decode("utf-8", "replace")))
    if not shards:
        return {"source": source, "error":
                "no ok sem shards — nothing verified to merge (gap report, "
                "not an artifact). Check bin/ingest status rules verdicts."}
    text, stats = canonical_ttl(shards)
    if stats["triples"] == 0:
        return {"source": source, "error": f"zero facts after canonicalize "
                f"(skipped={stats['skipped']}, dropped={stats['dropped']}) "
                "— refuses to mint an empty ttl@h", "rules": rules}
    sha16 = hashlib.sha256(text.encode()).hexdigest()[:16]
    key = graph_key(domain, sha16)
    ttl_h = f"{domain}@{sha16}"
    created = get_fn(key) is None
    if created:
        put_fn(key, text.encode(), content_type="text/turtle")
    line = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": source, "domain": domain, "ttl_h": ttl_h, "key": key,
            "created": created, "include_prov": include_prov, **stats,
            "rules": rules}
    index.parent.mkdir(parents=True, exist_ok=True)
    with index.open("a") as f:
        f.write(json.dumps(line, sort_keys=True) + "\n")
    return line


def list_graphs(domain: str | None = None,
                index: Path | None = None) -> list[dict]:
    """Newest row per ttl@h from the index (the index is regenerable
    truth-about-identity; the bytes are the truth-about-content)."""
    index = index or INDEX
    if not index.is_file():
        return []
    by_h: dict[str, dict] = {}
    for line in index.read_text().splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        if domain and g["domain"] != domain:
            continue
        by_h[g["ttl_h"]] = g          # last write wins (append-only order)
    return sorted(by_h.values(), key=lambda g: g["at"], reverse=True)


def _resolve_key(ttl_h: str, index: Path | None = None) -> str:
    for g in list_graphs(index=index):
        if g["ttl_h"] == ttl_h:
            return g["key"]
    raise IngestError(f"ttl@h {ttl_h!r} not in the kernel index — pull it "
                      f"first (bin/ingest pull) or pass domain@sha16 exactly")


def load_graph(ttl_h: str, get_fn=None, index: Path | None = None) -> bytes:
    get_fn = get_fn or _kernel_lane()[0]
    data = get_fn(_resolve_key(ttl_h, index))
    if data is None:
        raise IngestError(f"index says {ttl_h} exists but the object "
                          "is gone — kernel inconsistency, do not guess")
    return data


# ------------------------------------------------------------- ASK matcher

_TERMS = re.compile(r'"[^"]*"|\S+')


def _pattern(line: str) -> tuple[str, str, str]:
    terms = _TERMS.findall(line)
    if len(terms) != 3:
        raise IngestError(f"ASK pattern needs 3 terms (s p o): {line!r}")
    return tuple(terms)


def ask(text: str, patterns: list[str]) -> dict:
    """Closed-world BGP ASK over canonical/Synth-readable turtle: every
    pattern is a triple with ?vars, qnames, literals, or `a`. A graph
    that cannot answer is NOT-DERIVABLE — the exact shape of the P12
    abstain gold; that is why the matcher is honest-subset and NOT a
    general SPARQL engine (KB-LANE §3)."""
    _pl, facts, _sk, _rdf = _synth().parse_ttl(text)

    def term_cmp(pat: str, fact_term: str, sol: dict) -> dict | None:
        if pat.startswith("?"):
            had = sol.get(pat)
            if had is not None:
                return sol if had == fact_term else None
            return {**sol, pat: fact_term}
        return sol if pat == fact_term else None

    solutions: list[dict] = [{}]
    for line in patterns:
        s_p, p_p, o_p = _pattern(line)
        if p_p == "a":
            p_p = "rdf:type"
        nxt: list[dict] = []
        for sol in solutions:
            for s, p, o, _n in facts:
                r1 = term_cmp(s_p, s, sol)
                if r1 is None:
                    continue
                r2 = term_cmp(p_p, p, r1)
                if r2 is None:
                    continue
                r3 = term_cmp(o_p, o, r2)
                if r3 is not None and len(nxt) < _SOLUTIONS_CAP:
                    nxt.append(r3)
        solutions = nxt
        if not solutions:
            return {"answer": False, "solutions": [], "triples": len(facts)}
    return {"answer": True, "solutions": solutions, "triples": len(facts),
            "capped": len(solutions) >= _SOLUTIONS_CAP}


def query(ttl_h: str, patterns: list[str], get_fn=None,
          index: Path | None = None) -> dict:
    text = load_graph(ttl_h, get_fn=get_fn, index=index).decode()
    res = ask(text, patterns)
    res["ttl_h"] = ttl_h
    return res


_SYNTH = None


def _synth():
    """Lazy-load src/synth.py for parse_ttl — the SAME turtle reader the
    graph bridge uses, so pull and synth graph can never disagree on
    what a fact is."""
    global _SYNTH
    if _SYNTH is None:
        import importlib.machinery
        import importlib.util
        path = ROOT / "src" / "synth.py"
        spec = importlib.util.spec_from_file_location(
            "synth", str(path),
            loader=importlib.machinery.SourceFileLoader("synth", str(path)))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SYNTH = mod
    return _SYNTH


# --------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="ingest", description="KB lane (docs/KB-LANE.md §3)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("put", help="DAV PUT a source into the vault")
    p.add_argument("domain")
    p.add_argument("paths", nargs="+")
    p.add_argument("--name")
    p.add_argument("--flow", default="unset",
                   choices=["kb", "rag", "weights", "unset"],
                   help="KB-LANE L5 classification (weights-only reach train)")
    p.add_argument("--hook", action="store_true",
                   help="also POST /hooks/vault directly (same-node only)")

    p = sub.add_parser("status", help="funnel truth for a vault source")
    p.add_argument("source")

    p = sub.add_parser("pull", help="sem twins → canonical ttl@h → kernel")
    p.add_argument("source")
    p.add_argument("--domain", default="construction")
    p.add_argument("--include-prov", action="store_true",
                   help="merge the provenance twin too (debug; KB-LANE D2)")

    p = sub.add_parser("query", help="BGP ASK over a ttl@h")
    p.add_argument("ttl_h")
    p.add_argument("--ask", action="append", required=True,
                   metavar="S P O")

    p = sub.add_parser("list", help="kernel index")
    p.add_argument("--domain")

    sub.add_parser("health", help="extract sidecar healthz + rules")

    a = ap.parse_args(argv)
    try:
        if a.cmd == "put":
            out = [put_file(f, a.domain, name=a.name, hook=a.hook,
                            flow=a.flow) for f in a.paths]
            out = out if len(out) > 1 else out[0]
        elif a.cmd == "status":
            out = status(a.source)
        elif a.cmd == "pull":
            out = pull(a.source, a.domain, include_prov=a.include_prov)
        elif a.cmd == "query":
            out = query(a.ttl_h, a.ask)
        elif a.cmd == "list":
            out = list_graphs(a.domain)
        else:
            ex = Extract()
            out = {"configured": ex.configured,
                   "healthz": ex.healthz() if ex.configured else None,
                   "rules": (ex.rules().get("rules") if ex.configured
                             else None)}
    except (IngestError, OSError, json.JSONDecodeError) as e:
        print(json.dumps({"error": str(e)}, indent=2))
        return 1
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0
