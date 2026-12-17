"""RustFS/S3 pre-signed URL lane (SPEC §5/§8, P1).

The pod never holds S3 credentials: the orchestrator mints pre-signed GETs
(job payload + dataset) and PUTs (artifacts + manifest). Path-style against
any SigV4-compatible endpoint (rustfs). Stdlib-only signing.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import os
import shlex
import subprocess
import urllib.parse
from pathlib import Path

SERVICE = "s3"
ALGO = "AWS4-HMAC-SHA256"


class StorageError(RuntimeError):
    pass


def _cfg(public: bool = False) -> dict:
    # env contract: caller loads .env (cli main / tests set os.environ).
    endpoint = os.environ.get("S3_ENDPOINT", "http://192.168.20.222:30910").rstrip("/")
    if public:
        endpoint = os.environ.get("S3_PUBLIC_ENDPOINT", endpoint).rstrip("/")
    key = os.environ.get("S3_ACCESS_KEY", "")
    secret = os.environ.get("S3_SECRET_KEY", "")
    if not key or not secret:
        raise StorageError(
            "S3_ACCESS_KEY/S3_SECRET_KEY unset — for local dev these come from "
            "the s3-credentials secret in quadra/infra (SOPS), never committed.")
    return {"endpoint": endpoint, "key": key, "secret": secret,
            "region": os.environ.get("S3_REGION", "us-east-1"),
            "bucket": os.environ.get("S3_BUCKET", "quadra-ml")}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(chunk):
            h.update(data)
    return h.hexdigest()


def _sign(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def presign(method: str, object_key: str, expires: int = 48 * 3600,
            extra_headers: dict[str, str] | None = None,
            public: bool = False) -> str:
    """Pre-signed URL for GET/PUT of bucket/object_key (path-style).
    public=True signs against S3_PUBLIC_ENDPOINT (URLs handed to pods).
    RUNPOD LANE CANNOT USE THIS: the gateway answers query-auth with
    401 'missing Authorization header' (measured 2026-11-30) — it
    supports NO presign at all (s3_request docstring law, re-proven the
    hard way when vol_presign looked elegant). Cross-host lane pulls
    ride a header-signed relay instead: tmp/fetch-merge.py shape."""
    return _presign_cfg(_cfg(public=public), method, object_key,
                        expires, extra_headers)


def _presign_cfg(c: dict, method: str, object_key: str,
                 expires: int, extra_headers: dict[str, str] | None
                 ) -> str:
    now = dt.datetime.now(dt.UTC)
    date = now.strftime("%Y%m%dT%H%M%SZ")
    day = now.strftime("%Y%m%d")
    scope = f"{day}/{c['region']}/{SERVICE}/aws4_request"
    host = urllib.parse.urlsplit(c["endpoint"]).netloc
    path = f"/{c['bucket']}/{object_key.lstrip('/')}"

    headers = {"host": host}
    headers.update({k.lower(): v for k, v in (extra_headers or {}).items()})
    signed = ";".join(sorted(headers))
    canon_headers = "".join(f"{k}:{headers[k].strip()}\n" for k in sorted(headers))
    payload_hash = "UNSIGNED-PAYLOAD"

    query = {
        "X-Amz-Algorithm": ALGO,
        "X-Amz-Credential": f"{c['key']}/{scope}",
        "X-Amz-Date": date,
        "X-Amz-Expires": str(expires),
        "X-Amz-SignedHeaders": signed,
    }
    canon_query = "&".join(f"{urllib.parse.quote(k, safe='')}="
                           f"{urllib.parse.quote(v, safe='')}"
                           for k, v in sorted(query.items()))
    canon_req = "\n".join([method.upper(), urllib.parse.quote(path, safe="/"),
                           canon_query, canon_headers, signed, payload_hash])
    to_sign = "\n".join([ALGO, date, scope,
                         hashlib.sha256(canon_req.encode()).hexdigest()])
    k_date = _sign(("AWS4" + c["secret"]).encode(), day)
    k_region = _sign(k_date, c["region"])
    k_service = _sign(k_region, SERVICE)
    k_signing = _sign(k_service, "aws4_request")
    sig = hmac.new(k_signing, to_sign.encode(), hashlib.sha256).hexdigest()
    return (f"{c['endpoint']}{urllib.parse.quote(path, safe='/')}"
            f"?{canon_query}&X-Amz-Signature={sig}")


def mint_job_urls(run_id: str, dataset_key: str | None = None,
                  hours: int = 48,
                  holdout_key: str | None = None) -> dict[str, str]:
    """The standard credential bundle handed to a pod (SPEC §5). All URLs
    are PUBLIC-endpoint-signed: only the pod consumes them."""
    base = f"runs/{run_id}"
    return {
        "payload_get": presign("GET", f"{base}/payload.json", hours * 3600,
                               public=True),
        "dataset_get": (presign("GET", dataset_key, hours * 3600, public=True)
                        if dataset_key else ""),
        "holdout_get": (presign("GET", holdout_key, hours * 3600,
                                public=True) if holdout_key else ""),
        "artifacts_put": presign("PUT", f"{base}/artifacts.tar.gz",
                                 hours * 3600, public=True),
        "manifest_put": presign("PUT", f"{base}/manifest.json", hours * 3600,
                                public=True),
        "status_put": presign("PUT", f"{base}/status.json", hours * 3600,
                             public=True),
        "log_put": presign("PUT", f"{base}/run.log", hours * 3600, public=True),
    }


# -- orchestrator-side object ops (LAN endpoint, presign + httpx) -----------

import httpx  # noqa: E402  (kept below to minimize diff noise)


def put_object(key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
    url = presign("PUT", key, 600, extra_headers={"content-type": content_type})
    r = httpx.put(url, content=data, headers={"content-type": content_type},
                  timeout=300)
    r.raise_for_status()


def get_object(key: str) -> bytes | None:
    """None when the object does not exist yet."""
    url = presign("GET", key, 600)
    r = httpx.get(url, timeout=120)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.content


def s3_request(method: str, endpoint: str, region: str, access_key: str,
               secret_key: str, path: str, body: bytes = b"",
               timeout: float = 300.0,
               query: dict | None = None,
               payload_hash: str | None = None,
               content=None, content_length: int | None = None
               ) -> httpx.Response:
    """Header-signed SigV4 request (path begins with '/'; RunPod's S3 API
    supports NO presign, so the orchestrator side signs headers).
    `query` params (SPEC 13ao lane tooling: ListObjectsV2 paging) ride
    the canonical request string — an unsigned query = SignatureDoesNotMatch.

    (ba)/(bc) streaming path: `payload_hash` may be precomputed (chunked
    sha256 of a file) and `content` may be an open file object with an
    explicit `content_length` (S3 rejects chunked-encoding PUTs without
    one) — a 1.2 GB tar then never exists in RAM anywhere."""
    now = dt.datetime.now(dt.UTC)
    date, day = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    scope = f"{day}/{region}/{SERVICE}/aws4_request"   # 5-part credential
    host = urllib.parse.urlsplit(endpoint).netloc
    if payload_hash is None:
        payload_hash = hashlib.sha256(body).hexdigest()
    canon_uri = urllib.parse.quote(path, safe="/")
    qstr = "&".join(f"{urllib.parse.quote(k, safe='')}="
                    f"{urllib.parse.quote(str(v), safe='')}"
                    for k, v in sorted((query or {}).items()))
    signed = "host;x-amz-content-sha256;x-amz-date"
    canon_headers = (f"host:{host}\nx-amz-content-sha256:{payload_hash}\n"
                     f"x-amz-date:{date}\n")
    canon_req = "\n".join([method.upper(), canon_uri, qstr, canon_headers,
                           signed, payload_hash])
    to_sign = "\n".join([ALGO, date, scope,
                         hashlib.sha256(canon_req.encode()).hexdigest()])
    k = _sign(_sign(_sign(_sign(b"AWS4" + secret_key.encode(), day), region),
                    SERVICE), "aws4_request")
    sig = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    url = f"{endpoint}{canon_uri}" + (f"?{qstr}" if qstr else "")
    headers = {"Host": host, "x-amz-date": date,
               "x-amz-content-sha256": payload_hash,
               "Authorization":
               f"{ALGO} Credential={access_key}/{scope}, "
               f"SignedHeaders={signed}, Signature={sig}"}
    if content is not None:
        if content_length is None:
            raise StorageError("streamed content needs content_length")
        headers["content-length"] = str(content_length)
        return httpx.request(method, url, content=content,
                             timeout=timeout, headers=headers)
    return httpx.request(method, url, content=body,
                         timeout=timeout, headers=headers)


# -- host lane (local provider): workdir files on cluster machines -------
# Inside the mcp-trainer pod the same tree is mounted, so reads/writes are
# plain filesystem ops; from any box WITHOUT the mount (workstation) they
# ride ssh cat. LOCAL_WORKDIR = the real host path (docker -v source);
# LOCAL_LANE_DIR = orchestrator's view of it (/app inside the pod).

def _lane_dir() -> str | None:
    d = os.environ.get("LOCAL_LANE_DIR") or os.environ.get(
        "LOCAL_WORKDIR", "/srv/mcps/trainer")
    return d if Path(d).is_dir() else None


def _default_host() -> str:
    return os.environ.get("LOCAL_SSH_HOST", "me@192.168.20.222")


def host_put(key: str, data: bytes) -> None:
    direct = _lane_dir()
    if direct:
        p = Path(direct) / key
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(p)
        return
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=10",
                        "-o", "BatchMode=yes", _default_host(),
                        f"mkdir -p $(dirname {shlex.quote(key_path(key))}) && "
                        f"cat > {shlex.quote(key_path(key))}"],
                       input=data, capture_output=True, timeout=300)
    if r.returncode != 0:
        raise StorageError(f"host_put {key}: {r.stderr[:200]!r}")


def key_path(key: str) -> str:
    wd = os.environ.get("LOCAL_WORKDIR", "/srv/mcps/trainer")
    return f"{wd.rstrip('/')}/{key.lstrip('/')}"


def host_get(key: str) -> bytes | None:
    direct = _lane_dir()
    if direct:
        p = Path(direct) / key
        return p.read_bytes() if p.is_file() else None
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=10",
                        "-o", "BatchMode=yes", _default_host(),
                        f"cat {shlex.quote(key_path(key))}"],
                       capture_output=True, timeout=300)
    return r.stdout if r.returncode == 0 else None


def host_exists(key: str) -> bool:
    """Existence WITHOUT byte transfer — the stage preflight witness
    (07bea4 law: refuse a pod launch whose input tar was GC'd from the
    lane; reading 1.5 GB through host_get to answer a yes/no is not an
    option). Symmetric with host_get: direct lane stat, else ssh stat."""
    direct = _lane_dir()
    if direct:
        return (Path(direct) / key).is_file()
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=10",
                        "-o", "BatchMode=yes", _default_host(),
                        f"test -f {shlex.quote(key_path(key))}"],
                       capture_output=True, timeout=60)
    return r.returncode == 0


def ensure_bucket() -> None:
    c = _cfg()
    r = s3_request("PUT", c["endpoint"], c["region"], c["key"], c["secret"],
                   f"/{c['bucket']}/")
    if r.status_code not in (200, 409):
        raise StorageError(f"ensure_bucket: HTTP {r.status_code} {r.text[:200]}")


# -- RunPod network-volume lane ----------------------------------------------
# Pods mount the volume (zero credentials in-pod, no public route needed);
# the orchestrator reads/writes the same bytes through the per-DC S3 API.

def vol_cfg() -> dict | None:
    """RunPod S3-API config from RUNPOD_S3_* / RUNPOD_VOLUME_ID; None when
    unset = volume lane off (presign lane stays the portable default)."""
    vid = os.environ.get("RUNPOD_VOLUME_ID", "")
    ak = os.environ.get("RUNPOD_S3_ACCESS_KEY", "")
    if not (vid and ak):
        return None
    return {"bucket": vid, "key": ak,
            "secret": os.environ.get("RUNPOD_S3_SECRET_KEY", ""),
            "endpoint": os.environ.get("RUNPOD_S3_ENDPOINT", "").rstrip("/"),
            "region": os.environ.get("RUNPOD_S3_REGION", "EU-RO-1"),
            "dc": os.environ.get("RUNPOD_VOLUME_DC",
                                 os.environ.get("RUNPOD_S3_REGION", "EU-RO-1")),
            "mount": os.environ.get("RUNPOD_VOLUME_MOUNT", "/data")}


def vol_put(key: str, data: bytes) -> None:
    c = vol_cfg()
    r = s3_request("PUT", c["endpoint"], c["region"], c["key"], c["secret"],
                   f"/{c['bucket']}/{key}", data)
    if r.status_code != 200:
        raise StorageError(f"vol_put {key}: HTTP {r.status_code} {r.text[:200]}")


def vol_head(key: str) -> int:
    """HTTP status of HEAD on a volume object — the verify-after-delete
    witness (SPEC 13ao/(ar)): a delete is not done until this says 404."""
    c = vol_cfg()
    if not c:
        return 0
    r = s3_request("HEAD", c["endpoint"], c["region"], c["key"], c["secret"],
                   f"/{c['bucket']}/{key}")
    return r.status_code


def vol_size(key: str) -> int | None:
    """Content-Length via HEAD — None if absent/unreadable. (ba)/(bc):
    existence never buys a body download, and the durable verdict on a
    restore is SIZE, not just status. Measured 2026-12-02: the raw
    header-signed HEAD through the Cloudflare front returns a bare
    status with NO content-length header — so size rides boto3's
    head_object (which the gateway answers with headers), and
    vol_head keeps the cheap raw path for status checks."""
    c = vol_cfg()
    if not c:
        return None
    try:
        s3 = s3_client()
        return int(s3.head_object(Bucket=c["bucket"],
                                  Key=key)["ContentLength"])
    except Exception:                                  # noqa: BLE001
        return None



def s3_client():
    """Boto3 client from vol_cfg — the streaming path (multipart upload/
    download) that never holds an object in RAM: the (ba) memory law for
    GB-scale evidence. Tests monkeypatch this seam."""
    import boto3
    c = vol_cfg()
    if not c:
        raise StorageError("volume lane not configured")
    return boto3.client("s3", endpoint_url=c["endpoint"],
                        aws_access_key_id=c["key"],
                        aws_secret_access_key=c["secret"],
                        region_name=c["region"])


def vol_put_file(key: str, path) -> bool:
    """Disk-to-lane restore, streamed, verified — the (ba) law made
    real after measurement (2026-12-02): a single PUT >=1.2 GB dies at
    the Cloudflare front (413 Payload Too Large; 524 past ~256 MB),
    multipart with 8 MiB chunks SUCCEEDS (live probe: create -> part
    200 -> complete 200 -> HEAD 200; the raw signer trips the
    gateway's weak ETags, boto3's transfer manager does not). Streams
    from disk in chunks (no body ever in RAM), then CONFIRMS via
    vol_size: a 200 whose content-length disagrees is a FAILED restore
    — the caller keeps its only local copy. (2026-12-02 live: all four
    no-op-era restores failed QuotaExceeded — the VOLUME itself is the
    ceiling (18.97/20 GB); the audit verb's restore_first class needs
    lane headroom before it is actionable.)"""
    c = vol_cfg()
    if not c:
        raise StorageError("volume lane not configured")
    src = Path(path)
    if not src.is_file():
        raise StorageError(f"vol_put_file: no such file {path}")
    from boto3.s3.transfer import TransferConfig
    s3 = s3_client()
    s3.upload_file(str(src), c["bucket"], key, Config=TransferConfig(
        multipart_threshold=8 * 1024 * 1024,
        multipart_chunksize=8 * 1024 * 1024, max_concurrency=2))
    size = src.stat().st_size
    return vol_size(key) == size



def vol_del(key: str) -> bool:
    """DELETE one volume-object (SPEC 13ao lane hygiene). Returns True on
    success. Retention policy is deliberate: only objects proven junk
    (no-op base-clone merges, superseded failed-stage payloads) get here
    — the lane is the family's evidence locker, not a scratch disk.
    Callers must VERIFY (vol_head == 404) — orchestrator.hygiene does."""
    c = vol_cfg()
    if not c:
        return False
    r = s3_request("DELETE", c["endpoint"], c["region"], c["key"],
                   c["secret"], f"/{c['bucket']}/{key}")
    return r.status_code in (204, 200)


def vol_probe(nbytes: int = 1 << 20) -> str | None:
    """Write-probe the volume lane (quota-wall guard, e0ecdf/522b89
    law 2026-12-04): a full lane 403s the AGENT's artifact upload
    MID-RUN — the pod dies rich with unharvestable bytes and hours of
    wall. A 1 MiB controller-side PUT costs one round trip and refuses
    the launch BEFORE the pod bills. Returns None when the lane
    accepts writes, else the refusal text. Any failure counts: a lane
    that cannot be proven writable must not be trusted with a pod.
    Probe object lives under runs/_preflight/ — hygiene's target if a
    crash orphans it."""
    key = "runs/_preflight/probe"
    try:
        vol_put(key, b"\0" * nbytes)
    except Exception as e:                          # noqa: BLE001
        return str(e)[:200]
    try:
        vol_del(key)
    except Exception:                               # noqa: BLE001
        pass
    return None


def vol_get(key: str) -> bytes | None:
    c = vol_cfg()
    r = s3_request("GET", c["endpoint"], c["region"], c["key"], c["secret"],
                   f"/{c['bucket']}/{key}")
    if r.status_code == 404:
        return None
    if r.status_code != 200:
        raise StorageError(f"vol_get {key}: HTTP {r.status_code} {r.text[:200]}")
    return r.content


def vol_list(prefix: str = "") -> list[tuple[str, int]]:
    """(key, size) face of vol_list_dated — SPEC (ar) hygiene."""
    return [(k, s) for k, s, _m in vol_list_dated(prefix)]


def vol_list_dated(prefix: str = "") -> list[tuple[str, int, float]]:
    """List volume-lane objects as (key, size, last-modified epoch) —
    vol_list proves objects EXIST; staleness needs a CLOCK. Same
    ListObjectsV2 pager; query params ride the signature (unsigned =
    SignatureDoesNotMatch, 13ao tooling law)."""
    import xml.etree.ElementTree as ET
    from datetime import datetime
    c = vol_cfg()
    if not c:
        return []
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        r = s3_request("GET", c["endpoint"], c["region"], c["key"],
                       c["secret"], f"/{c['bucket']}", query=q)
                       # PROBED 2026-11-29/30: the gateway accepts
                       # /{vid} + signed query ONLY. Trailing slash
                       # (/{vid}/) 400s "Invalid object path"; path-
                       # form prefix (/{vid}/runs) 400s "requested
                       # object is a directory" — a 400 from either
                       # looks like an empty lane, which kept the
                       # hygiene sweep dead for its whole life. The
                       # prefix rides the QUERY (verified: runs/ 701
                       # keys, datasets/ 32, root 733 — totals add).
                       # Paging is real: max-keys probes return
                       # IsTruncated=true + continuation token, which
                       # the loop below follows.
        if r.status_code != 200:
            raise StorageError(f"vol_list: HTTP {r.status_code} "
                               f"{r.text[:200]}")
        root = ET.fromstring(r.content)
        ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""
        for o in root.findall(f"{ns}Contents"):
            k = o.findtext(f"{ns}Key") or ""
            mt = o.findtext(f"{ns}LastModified") or ""
            try:
                m = datetime.fromisoformat(mt.replace("Z", "+00:00")).timestamp()
            except ValueError:
                m = 0.0     # age UNKNOWN, not ancient: stale policy must
                            # treat 0 as "no clock proof" and never delete
            out.append((k, int(o.findtext(f"{ns}Size") or 0), m))
        if root.findtext(f"{ns}IsTruncated") != "true":
            return out
        token = root.findtext(f"{ns}NextContinuationToken")
        if not token:
            return out
