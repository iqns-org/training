"""GPU.ai provider — REST v1 jobs lane (orchestrator CloudProvider).

API: https://api.gpu.ai/v1 (production; demo shares the shape at
api.demo.gpu.ai — the account key here verified LIVE 2026-12-02:
catalog 200 on both hosts, ssh key 'surface-7' registered on the
account, job create passed validation and stopped only at the wallet:
insufficient_balance — the account is unfunded). Docs: gpu.ai/docs/api
(envelope {data, next_cursor}, RFC7807 problem errors, Idempotency-Key
on writes).

Shape notes (live-probed against the deployed API, which is AHEAD of
the linked OpenAPI — the spec nests `docker.*` for instances; the
deployed jobs endpoint wants FLAT fields and 400s on nesting):

  POST /jobs {name, image, gpu_type, command: [argv], env: {}, ...}
  GET  /jobs/{id}  -> Job {id, name, status, image, gpu_type, exit_code,
                           attributed_cost_usd, created_at, finished_at}
  POST /jobs/{id}/cancel      GET /jobs/{id}/logs      GET /jobs
  GET  /pricing {gpu_type, gpu_count, region, price_per_hour, available,
                 community, capacity_class}            GET /gpu-types
  GET  /billing/balance

Jobs expose NO http url and NO port mapping — legit for this lane: the
agent self-boots from JOB_PAYLOAD_URL (joblane.boot_from_env) and the
watch loop's truth is the lane manifest, never pod HTTP. base_url="" is
therefore honest (the agent needs no POST; cmd_launch-style smoke with
--provider gpuai will honestly wait forever on readiness — documented
below in launch()).

Presign lane ONLY: gpu.ai cannot mount the RunPod network volume, and
staging must be reachable BY THE POD from outside the LAN — set
S3_ACCESS_KEY/S3_SECRET_KEY (+ S3_PUBLIC_ENDPOINT, from quadra/infra's
s3-credentials secret) before submitting here.

Status normalization: gpu.ai 'assigned' is provisioning; 'succeeded'
maps to 'stopped' (alive=False) — with no ingress there is nothing to
keep: billing ends when the container exits, and the machine tears down
by itself minutes later (jobs guide).
"""
from __future__ import annotations

import json
import os
import time
import uuid

import httpx

from ..config import require_env
from ..models import Instance, Offer, ProviderError

API = "https://api.gpu.ai/v1"

# Live enum (docs §04.5): queued|assigned|running|succeeded|failed|
# cancelled (+ retrying between attempts).
_STATUS = {"queued": "queued", "assigned": "provisioning",
           "running": "running", "succeeded": "stopped",
           "failed": "failed", "cancelled": "terminated",
           "retrying": "restarting"}

# images/trainer/Dockerfile:22 — jobs REQUIRE an explicit command, so
# the default mirrors the image CMD (uvicorn boots the agent; the agent
# self-fetches JOB_PAYLOAD_URL).
DEFAULT_COMMAND = ["python", "-m", "trainer_agent.app"]


def normalize_job(job: dict) -> Instance:
    status = _STATUS.get(str(job.get("status", "")).lower(),
                         str(job.get("status", "unknown")).lower())
    return Instance(
        provider="gpuai",
        id=str(job.get("id", "")),
        status=status,
        name=job.get("name", ""),
        gpu_type=job.get("gpu_type", ""),
        price_hr=job.get("max_price_per_hour") or None,
        base_url="",                       # jobs have no ingress (by design)
        raw=job)


class GpuAiProvider:
    name = "gpuai"

    def __init__(self, api_key: str | None = None,
                 base: str | None = None, timeout: float = 30.0):
        self.api_key = api_key or require_env("GPUAI_API_KEY")
        self.base = (base or os.environ.get("GPUAI_API_BASE") or API).rstrip("/")
        self.timeout = timeout

    # -- http ------------------------------------------------------------
    def _req(self, method: str, path: str, *, body=None, params=None,
             idem: bool = False):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if idem:
            headers["Idempotency-Key"] = str(uuid.uuid4())
        try:
            r = httpx.request(method, f"{self.base}{path}", headers=headers,
                              json=body, params=params, timeout=self.timeout)
        except httpx.HTTPError as e:
            raise ProviderError(f"gpuai {method} {path}: {e}") from e
        if r.status_code >= 400:
            code = detail = ""
            try:
                p = r.json()
                code, detail = str(p.get("code", "")), str(p.get("detail", ""))[:160]
            except Exception:                              # noqa: BLE001
                detail = r.text[:160]
            raise ProviderError(f"gpuai {method} {path} → HTTP "
                                f"{r.status_code} {code or 'error'}: {detail}")
        if not r.content:
            return {}
        return r.json()

    def _page(self, path: str, params: dict | None = None) -> list[dict]:
        """Cursor-paginate a list endpoint (1-200 per page)."""
        out, cursor = [], (params or {}).get("cursor")
        while True:
            q = {**(params or {}), "limit": 200}
            if cursor:
                q["cursor"] = cursor
            d = self._req("GET", path, params=q)
            out += d.get("data") or []
            cursor = d.get("next_cursor")
            if not cursor:
                return out

    # -- lifecycle --------------------------------------------------------
    def launch(self, name: str, image: str, gpu_id: str, *,
               gpu_count: int = 1, cloud: str = "COMMUNITY",
               env: dict[str, str] | None = None,
               ports: tuple[str, ...] = ("8000/http",),
               disk_gb: int = 30, args: str | None = None,
               volume_id: str | None = None, volume_path: str = "",
               data_center: str | None = None, ssh: bool = False,
               **_: object) -> Instance:
        if volume_id:
            raise ProviderError(
                "gpuai: volume lane unsupported (jobs cannot mount the "
                "RunPod network volume) — use --lane presign")
        body: dict = {
            "name": name, "image": image, "gpu_type": gpu_id,
            "command": (args.split() if args else json.loads(
                os.environ.get("GPUAI_JOB_COMMAND")
                or json.dumps(DEFAULT_COMMAND))),
            "env": dict(env or {}),
            "wait_for_capacity": True,
        }
        if cap := os.environ.get("GPUAI_MAX_PRICE_HR"):
            body["max_price_per_hour"] = float(cap)
        # NO retry on a lost response — a retry could strand a duplicate
        # billable machine (protocol law, same as the runpod adapter).
        resp = self._req("POST", "/jobs", body=body, idem=True)
        if resp.get("id"):
            return normalize_job(resp)
        if op := resp.get("operation_id"):                  # 202 envelope
            deadline = time.time() + 90
            while time.time() < deadline:
                o = self._req("GET", f"/operations/{op}")
                if rid := o.get("resource_id"):
                    return self.poll(str(rid))
                if str(o.get("state")) in {"failed", "cancelled"}:
                    raise ProviderError(
                        f"gpuai launch op {op}: {json.dumps(o.get('error') or {})}")
                time.sleep(2.0)
            raise ProviderError(f"gpuai launch op {op} unresolved in 90s")
        # fallback: the deployed API is eventually consistent on echoes —
        # find by name (names carry the run-8 suffix the attach contract
        # depends on)
        for j in self._page("/jobs"):
            if j.get("name") == name:
                return normalize_job(j)
        raise ProviderError("gpuai launch: no job id in response")

    def poll(self, instance_id: str) -> Instance:
        try:
            job = self._req("GET", f"/jobs/{instance_id}")
        except ProviderError as e:
            if "404" in str(e) or "not_found" in str(e):
                raise ProviderError(f"gpuai job {instance_id} not found (404)") \
                    from e
            raise
        if not job or not job.get("id"):
            raise ProviderError(f"gpuai job {instance_id} not found (404)")
        return normalize_job(job)

    def terminate(self, instance_id: str) -> bool:
        """POST /cancel + CONFIRM not-alive. 404 anywhere = gone = True;
        a blip during confirmation is NOT proof — return False and let
        the caller (and reap) retry."""
        try:
            self._req("POST", f"/jobs/{instance_id}/cancel",
                      body={}, idem=True)
        except ProviderError as e:
            if "404" in str(e) or "not_found" in str(e):
                return True
            raise
        for _ in range(5):
            try:
                rec = self.poll(instance_id)
            except ProviderError as e:
                if "404" in str(e) or "not found" in str(e):
                    return True
                return False                    # unreachable != gone
            if not rec.alive:
                return True
            time.sleep(2.0)
        return False

    # -- discovery ----------------------------------------------------------
    def catalog(self, gpu_ids: list[str] | None = None,
                tier: str | None = None) -> list[Offer]:
        types = {g.get("gpu_type"): g for g in self._page("/gpu-types")}
        offers = []
        for row in self._page("/pricing"):
            gid = row.get("gpu_type", "")
            if row.get("gpu_count", 1) != 1 or not row.get("available"):
                continue                       # single-card lane (pairs co-tenant)
            if gpu_ids and not any(w.lower() in gid.lower() for w in gpu_ids):
                continue
            secure = (row.get("capacity_class") != "community") \
                if "capacity_class" in row else not row.get("community", False)
            if tier == "secure" and not secure:
                continue
            if tier == "community" and secure:
                continue
            n = int(row.get("available") or 0)
            offers.append(Offer(
                provider="gpuai", gpu_id=gid,
                vram_gb=int((types.get(gid) or {}).get("vram_gb") or 0),
                price_hr=float(row.get("price_per_hour") or 0.0),
                secure=secure,
                availability=("HIGH" if n >= 5 else
                              "MEDIUM" if n >= 2 else "LOW")))
        return sorted(offers, key=lambda o: o.price_hr)

    def logs(self, instance_id: str, tail: int = 100) -> list[str]:
        d = self._req("GET", f"/jobs/{instance_id}/logs",
                      params={"limit": tail})
        items = d.get("data") if isinstance(d, dict) else d
        return [str(x) for x in (items or [])]

    def list_instances(self) -> list[Instance]:
        return [normalize_job(j) for j in self._page("/jobs")]

    def balance(self) -> float:
        d = self._req("GET", "/billing/balance")
        if isinstance(d, dict):
            v = d.get("balance_usd", d.get("balance_cents", d.get("balance")))
            if isinstance(v, (int, float)):
                return float(v) / (100.0 if "cents" in str(
                    [k for k in d if d[k] is v][0] if v else "usd") else 1.0)
            inner = d.get("data")
            if isinstance(inner, dict):
                return float(inner.get("balance_usd") or inner.get("balance") or 0.0)
        return 0.0
