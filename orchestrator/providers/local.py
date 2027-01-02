"""Local provider — $0 on-site jobs as K8s Jobs on the cluster itself.

A "pod" is a batch Job (one pod, RestartPolicy Never) created in the
trainer's own namespace. Two kube transport modes:

  * in-cluster REST (default inside mcp-model-trainer): the pod's
    service-account token + CA talk directly to the Kubernetes API over
    HTTPS. No kubectl, no SSH, no external binary — the trainer pod's
    RBAC Role grants only batch Jobs + pod read/log in `quadra`.
  * SSH + `k3s kubectl` (workstation/dev outside the cluster): legacy
    path, kept for tests and local runs.

Storage lane: by default the Job mounts the trainer's own data PVC
(LOCAL_LANE_PVC, default when present in-cluster is mcp-model-trainer-data)
at /data; the trainer pod mounts the same PVC at LOCAL_LANE_DIR so both
sides see the same runs/ tree with zero sync and zero credentials. When no
PVC is configured (workstation), the legacy hostPath lane
(/srv/mcps/trainer) is used.

GPU jobs claim via DRA (deviceclass gpu.nvidia.com — the cluster runs
the nvidia DRA driver; `nvidia.com/gpu` limits DON'T EXIST here, they
would schedule forever). Jobs land on daddy.quadra (the 3x RTX 3090
node) by default; LOCAL_NODE overrides.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shlex
import ssl
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

from ..models import Instance, Offer, ProviderError, pod_is_ours

NS = os.environ.get("LOCAL_NAMESPACE", "quadra")
LANE_PATH = os.environ.get("LOCAL_WORKDIR", "/srv/mcps/trainer")
SA_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")

_JOB_TMPL = """apiVersion: batch/v1
kind: Job
metadata:
  name: {name}
  namespace: {ns}
  labels:
    quadra.iq/managed-by: iq-fleet
    quadra.iq/component: trainer-job
    quadra.iq/workload: {name}
spec:
  backoffLimit: 0
  activeDeadlineSeconds: {deadline}
  template:
    spec:
      restartPolicy: Never
      terminationGracePeriodSeconds: 60
      tolerations:
        - key: nvidia.com/gpu
          operator: Exists
          effect: NoSchedule
      nodeSelector: {{kubernetes.io/hostname: {node}}}
      containers:
        - name: job
          image: {image}
          imagePullPolicy: {pull_policy}
          {command_block}
          {gpu_block}
          env:
{env_block}
          volumeMounts:
            - {{name: lane, mountPath: /data}}
      volumes:
        - name: lane
          {lane_volume}
{resource_claims}"""


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


class LocalProvider:
    name = "local"

    def __init__(self, ssh_host: str | None = None):
        self.host = (ssh_host or os.environ.get("LOCAL_SSH_HOST",
                                                "me@192.168.20.222"))
        # Explicit override; otherwise node comes from in-cluster discovery
        # (lane PVC binding node + free DRA GPU slices).
        self._explicit_node = os.environ.get("LOCAL_NODE", "")
        self.node = self._explicit_node or "daddy.quadra"
        self.namespace = os.environ.get("LOCAL_NAMESPACE", NS)
        self.api = os.environ.get(
            "LOCAL_K8S_API", "https://kubernetes.default.svc").rstrip("/")
        self.token_path = Path(os.environ.get("LOCAL_SA_TOKEN",
                                              str(SA_DIR / "token")))
        self.ca_path = Path(os.environ.get("LOCAL_SA_CA",
                                           str(SA_DIR / "ca.crt")))

    # -- kube transport ---------------------------------------------------
    @property
    def in_cluster(self) -> bool:
        return self.token_path.is_file() and self.ca_path.is_file()

    def _api(self, method: str, path: str, *, body: bytes | None = None,
             content_type: str = "application/json",
             timeout: int = 120) -> bytes:
        url = f"{self.api}{path}"
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = content_type
        if self.in_cluster:
            tok = self.token_path.read_text().strip()
            headers["Authorization"] = f"Bearer {tok}"
            ctx = ssl.create_default_context(cafile=str(self.ca_path))
        else:
            ctx = ssl.create_default_context()
        req = urllib.request.Request(url, data=body, headers=headers,
                                     method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout,
                                        context=ctx) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            raise ProviderError(
                f"local k8s {method} {path}: HTTP {e.code} {detail}") from None
        except urllib.error.URLError as e:
            raise ProviderError(
                f"local k8s {method} {path}: {e.reason}") from None

    def _rest_kctl(self, args: list[str]) -> str:
        """Translate the kubectl-shaped calls this provider makes onto the
        Kubernetes REST API (stdlib urllib only — no kubectl binary)."""
        ns = self.namespace
        while args[:1] == ["-n"] and len(args) >= 2:
            ns = args[1]
            args = args[2:]
        if args[:2] == ["apply", "-f"]:
            raw_manifest = _STDIN_HOLDER[0]
            manifest = (yaml.safe_load(raw_manifest) if raw_manifest
                        else yaml.safe_load(args[args.index("-f") + 1]))
            kind = manifest.get("kind", "")
            api_version = manifest.get("apiVersion", "")
            if kind == "Job" and api_version == "batch/v1":
                out = self._api("POST", f"/apis/batch/v1/namespaces/{ns}/jobs",
                                body=json.dumps(manifest).encode())
                return out.decode()
            if kind == "ModelLease" and api_version.startswith("quadra.iq/"):
                lname = manifest.get("metadata", {}).get("name", "")
                if self._get_modellease(ns, lname) is not None:
                    return "unchanged"
                out = self._api(
                    "POST",
                    f"/apis/quadra.iq/v1/namespaces/{ns}/modelleases",
                    body=json.dumps(manifest).encode())
                return out.decode()
            raise ProviderError(f"local apply: unsupported {api_version}/{kind}")
        if len(args) >= 2 and args[0] == "get" and args[1] == "job":
            name = args[2]
            return self._api(
                "GET", f"/apis/batch/v1/namespaces/{ns}/jobs/{name}").decode()
        if len(args) >= 2 and args[0] == "get" and args[1] == "jobs":
            return self._api(
                "GET", f"/apis/batch/v1/namespaces/{ns}/jobs").decode()
        if len(args) >= 2 and args[0] == "get" and args[1] == "pods":
            selector = ""
            if "-l" in args:
                selector = args[args.index("-l") + 1]
                want = args[args.index("-l") + 2] if args.index("-l") + 2 < len(args) else ""
            else:
                want = ""
            q = ("?labelSelector=" + urllib.parse.quote(selector)) if selector else ""
            raw = self._api("GET",
                            f"/api/v1/namespaces/{ns}/pods{q}").decode()
            if "jsonpath" in " ".join(args):
                items = json.loads(raw).get("items", [])
                phase = ""
                if items:
                    phase = items[0].get("status", {}).get("phase", "") or ""
                return phase
            return raw
        if len(args) >= 3 and args[0] == "delete" and args[1] == "job":
            name = args[2]
            return self._api(
                "DELETE", f"/apis/batch/v1/namespaces/{ns}/jobs/{name}"
                "?propagationPolicy=Background").decode()
        if args[:2] == ["get", "modellease"]:
            name = args[2]
            raw = self._get_modellease(ns, name)
            if raw is None:
                raise ProviderError(f"modellease {name} not found")
            return json.dumps(raw)
        if args[:2] == ["get", "modelleases"]:
            return self._api("GET",
                             f"/apis/quadra.iq/v1/namespaces/{ns}/modelleases").decode()
        if args[:2] == ["delete", "modellease"]:
            name = args[2]
            try:
                return self._api(
                    "DELETE",
                    f"/apis/quadra.iq/v1/namespaces/{ns}/modelleases/{name}").decode()
            except ProviderError as e:
                if "HTTP 404" in str(e):
                    return ""
                raise
        if args and args[0] == "logs":
            ref = args[1]
            name = ref.split("/", 1)[1] if "/" in ref else ref
            tail = "100"
            if "--tail" in args:
                tail = args[args.index("--tail") + 1]
            q = "?labelSelector=" + urllib.parse.quote(f"job-name={name}")
            raw = self._api(
                "GET", f"/api/v1/namespaces/{ns}/pods{q}").decode()
            items = json.loads(raw).get("items", [])
            if not items:
                raise ProviderError(f"local logs: no pod for job {name}")
            pod = items[0]["metadata"]["name"]
            out = self._api(
                "GET", f"/api/v1/namespaces/{ns}/pods/{pod}/log"
                f"?tailLines={tail}")
            return out.decode(errors="replace")
        raise ProviderError(f"local kubectl: unsupported args {args!r}")

    def _kctl(self, remote_args: list[str], stdin: bytes | None = None,
              timeout: int = 120) -> str:
        if self.in_cluster:
            _STDIN_HOLDER[0] = stdin or b""
            return self._rest_kctl(remote_args)
        cmd = ["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes",
               self.host, shlex.join(["k3s", "kubectl", *remote_args])]
        r = subprocess.run(cmd, input=stdin, capture_output=True,
                           timeout=timeout)
        if r.returncode != 0:
            raise ProviderError(
                f"local kubectl {' '.join(remote_args[:2])}: "
                f"rc={r.returncode} {r.stderr.decode()[:200]}")
        return r.stdout.decode()

    # -- in-cluster discovery -------------------------------------------------
    def _json(self, method: str, path: str) -> dict:
        return json.loads(self._api(method, path).decode())

    def _lane_node(self) -> str:
        """Node that owns the local-path lane PVC (in-cluster discovery).
        Empty when no PVC lane / no binding annotation (then any GPU node
        can host the Job)."""
        pvc = os.environ.get("LOCAL_LANE_PVC", "")
        if not pvc or not self.in_cluster:
            return ""
        try:
            body = self._json(
                "GET", f"/api/v1/namespaces/{self.namespace}"
                "/persistentvolumeclaims/" + pvc)
        except ProviderError:
            return ""
        ann = (body.get("metadata", {}).get("annotations") or {})
        return ann.get("volume.kubernetes.io/selected-node", "") or ""

    @staticmethod
    def _gi(v: str | int | float | None) -> int:
        if isinstance(v, (int, float)):
            return int(v)
        m = re.match(r"\s*(\d+(?:\.\d+)?)\s*([KMGTP]i?)?", str(v or ""))
        if not m:
            return 0
        num = float(m.group(1))
        unit = (m.group(2) or "").upper()
        mult = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3,
                "T": 1024**4, "P": 1024**5}.get(unit.rstrip("I"), 1)
        if unit.endswith("I"):
            pass
        return int(num * mult / (1024**3)) if unit else int(num)

    @staticmethod
    def _mem_mb(v) -> int:
        """Parse a Kubernetes memory quantity into MiB."""
        m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(Ki|Mi|Gi|Ti|K|M|G|T)?", str(v or ""))
        if not m:
            return 0
        num = float(m.group(1))
        unit = m.group(2) or ""
        mult = {"": 1.0 / (1024 * 1024), "Ki": 1 / 1024, "Mi": 1,
                "Gi": 1024, "Ti": 1024 * 1024, "K": 1000 / 1024 / 1024,
                "M": 1000 * 1000 / 1024 / 1024, "G": 1000**3 / 1024 / 1024,
                "T": 1000**4 / 1024 / 1024}.get(unit, 1)
        return int(num * mult)

    def _discover_gpus(self) -> list[dict]:
        """Discover GPUs from Kubernetes DRA ResourceSlices, minus devices
        already allocated in ResourceClaims. Returns per-node dicts:
        {node, free, total, vram_gb, product, class}."""
        if not self.in_cluster:
            if self._explicit_node:
                return [{"node": self._explicit_node, "free": 1, "total": 1,
                         "vram_gb": int(os.environ.get("LOCAL_VRAM_GB", "24")),
                         "product": os.environ.get("LOCAL_GPU_NAME", "gpu"),
                         "class": os.environ.get("LOCAL_GPU_CLASS",
                                                 "gpu.nvidia.com")}]
            return []
        gpu_class = os.environ.get("LOCAL_GPU_CLASS", "gpu.nvidia.com")
        try:
            slices = self._json(
                "GET", "/apis/resource.k8s.io/v1/resourceslices")
            claims = self._json(
                "GET", f"/apis/resource.k8s.io/v1/namespaces/"
                f"{self.namespace}/resourceclaims")
        except ProviderError:
            return []
        nodes: dict[str, dict] = {}
        for sl in slices.get("items", []):
            spec = sl.get("spec") or {}
            if spec.get("driver") != gpu_class:
                continue
            node = spec.get("nodeName") or ""
            if not node:
                continue
            rec = nodes.setdefault(node, {"node": node, "devices": set(),
                                          "vram_gb": 0, "product": gpu_class})
            rec.setdefault("devices_detail", [])
            for dev in spec.get("devices") or []:
                rec["devices"].add(dev.get("name", ""))
                rec["devices_detail"].append(dev)
                attrs = dev.get("attributes") or {}
                prod = (attrs.get("productName") or {}).get("string", "")
                if prod:
                    rec["product"] = prod
                mem = ((dev.get("capacity") or {}).get("memory") or {})
                rec["vram_gb"] = max(rec["vram_gb"],
                                     self._gi(mem.get("value", "0")))
        # Track consumed memory per (pool, device). Claims without a memory
        # capacity (whole-card exclusive) consume the whole device; sliced
        # claims consume only their reservation, so a card with free capacity
        # still advertises free (co-tenancy aware).
        consumed: dict[tuple[str, str], int] = {}
        for cl in claims.get("items", []):
            results = (((cl.get("status") or {}).get("allocation") or {})
                       .get("devices") or {}).get("results") or []
            for r in results:
                pool = r.get("pool", "")
                dev = r.get("device", "")
                cap = (((r.get("consumedCapacity") or {}).get("memory")
                        if isinstance(r.get("consumedCapacity"), dict) else None))
                if cap is None:
                    # whole-card / unknown reservation
                    consumed[(pool, dev)] = 10**12
                else:
                    consumed[(pool, dev)] = (consumed.get((pool, dev), 0)
                                             + self._mem_mb(cap))

        def dev_mb(dev: dict) -> int:
            mem = ((dev.get("capacity") or {}).get("memory") or {})
            return self._mem_mb(mem.get("value", "0")) or 24 * 1024

        out = []
        for node, rec in nodes.items():
            devs = rec.get("devices_detail") or []
            total = len(rec["devices"])
            free = 0
            max_vram_gb = rec["vram_gb"] or 24
            for dev in devs:
                dname = dev.get("name", "")
                cap_mb = dev_mb(dev)
                max_vram_gb = max(max_vram_gb, cap_mb // 1024)
                if consumed.get((node, dname), 0) < cap_mb:
                    free += 1
            if not devs:
                # fallback when details were not captured
                free = total - len([
                    d for (p, d), c in consumed.items() if p == node and c >= 10**9
                ])
            out.append({"node": node, "free": free,
                        "total": total,
                        "vram_gb": max_vram_gb,
                        "product": rec["product"], "class": gpu_class})
        return sorted(out, key=lambda r: (-r["free"], r["node"]))

    def _node_for_job(self, gpu_id: str) -> str:
        if self._explicit_node:
            return self._explicit_node
        lane = self._lane_node()
        if lane:
            return lane
        if gpu_id.startswith("local-gpu-"):
            return gpu_id[len("local-gpu-"):]
        gpus = self._discover_gpus()
        return gpus[0]["node"] if gpus else self.node

    def _get_modellease(self, ns: str, name: str) -> dict | None:
        try:
            return json.loads(self._api(
                "GET",
                f"/apis/quadra.iq/v1/namespaces/{ns}/modelleases/{name}").decode())
        except ProviderError as e:
            if "HTTP 404" in str(e):
                return None
            raise

    def _lease_name(self, job: str, idx: int) -> str:
        return f"{job}-gpu-{idx}"

    def _ensure_lease_group(self, job: str, gpu_count: int, deadline_s: int) -> list[dict]:
        """Request the fleet's GPU allocation plane: one ModelLease per GPU
        under a shared `spec.workload` group (all-or-nothing batch admission).
        The fleet controller owns the claims; we only ask for leases and wait
        for each `status.claimRef` to be published before creating the Job."""
        ns = self.namespace
        n = max(1, int(gpu_count))
        leases = []
        for i in range(n):
            lname = self._lease_name(job, i)
            spec = {
                "apiVersion": "quadra.iq/v1",
                "kind": "ModelLease",
                "metadata": {
                    "name": lname,
                    "namespace": ns,
                    "annotations": {"quadra.iq/controller": "iq-fleet"},
                    "labels": {
                        "quadra.iq/controller": "iq-fleet",
                        "quadra.iq/component": "trainer-lease",
                        "quadra.iq/workload": job,
                        "quadra.iq/role": f"gpu-{i}",
                    },
                },
                "spec": {
                    "grantee": {"model": lname, "zoo_ref": ""},
                    "provisioner": "in-cluster",
                    "pool": "big-gpu-pool",
                    "shape": {"kind": "exclusive", "count": 1},
                    "carrier": "trainer",
                    "priority": {"tier": "train"},
                    "profile": {"weights_mb": 24000, "kv_mb": 0, "ctx_mb": 0,
                                "rss_mb": 0},
                    "residency": {"min_ttl_s": 0, "idle_evict_s": 0},
                    "tenancy": {"owner": "model-trainer"},
                    "budget": {"wallclock_s": max(60, int(deadline_s))},
                    "preemptible": True,
                    "workload": job,
                    "role": f"gpu-{i}",
                },
            }
            self._kctl(["apply", "-f", "-"], stdin=json.dumps(spec).encode())
            leases.append({"name": lname, "spec": spec,
                           "claim": ""})
        # Wait for the controller to render+publish each claim name.
        wait_s = float(os.environ.get("LOCAL_LEASE_WAIT_S", "60"))
        import time as _time
        deadline = _time.time() + wait_s
        while True:
            pending = [l for l in leases if not l["claim"]]
            if not pending:
                break
            for l in pending:
                try:
                    raw = self._kctl(["-n", ns, "get", "modellease", l["name"]],
                                     timeout=30)
                    obj = json.loads(raw) if raw.strip().startswith("{") else {}
                except ProviderError:
                    obj = {}
                status = obj.get("status") or {}
                cref = status.get("claimRef") or ""
                if cref:
                    l["claim"] = cref
            pending = [l for l in leases if not l["claim"]]
            if not pending:
                break
            if _time.time() >= deadline:
                names = ", ".join(l["name"] for l in pending)
                # Clean up the queued leases we created: a failed submit must
                # not leave ghost lease requests in the fleet queue.
                self._release_lease_group(job, n)
                raise ProviderError(
                    f"local GPU group {job!r} still queued after {int(wait_s)}s "
                    f"(no claim for {names}) — fleet batch admission waits for "
                    f"capacity; queued leases cleaned up, retry when a card frees")
            _time.sleep(2)
        return leases

    def _release_lease_group(self, job: str, gpu_count: int) -> None:
        for i in range(max(1, int(gpu_count))):
            try:
                self._kctl(["-n", self.namespace, "delete", "modellease",
                            self._lease_name(job, i), "--wait=false"], timeout=30)
            except ProviderError as e:
                import sys
                print(f"local: warning: lease release {job}-gpu-{i} failed: {e}",
                      file=sys.stderr)

    def _release_lease_group_by_job(self, job: str) -> None:
        try:
            raw = self._kctl(["-n", self.namespace, "get", "modelleases"],
                             timeout=30)
            items = json.loads(raw).get("items", [])
        except Exception as e:
            import sys
            print(f"local: warning: could not list modelleases for {job}: {e}",
                  file=sys.stderr)
            items = []
        for it in items:
            meta = it.get("metadata") or {}
            labels = meta.get("labels") or {}
            spec = it.get("spec") or {}
            if (labels.get("quadra.iq/workload") == job
                    or spec.get("workload") == job
                    or meta.get("name", "").startswith(f"{job}-gpu-")):
                try:
                    self._kctl(["-n", self.namespace, "delete", "modellease",
                                meta.get("name", ""), "--wait=false"], timeout=30)
                except ProviderError:
                    pass

    # -- lifecycle -----------------------------------------------------------
    def launch(self, name: str, image: str, gpu_id: str, *, gpu_count: int = 1,
               cloud: str = "COMMUNITY", env: dict[str, str] | None = None,
               args: str | None = None, deadline_seconds: int = 14400,
               **_ignored) -> Instance:
        want_gpu = "gpu" in gpu_id
        env_items = dict(env or {})
        if want_gpu:
            # Checkpoint-drain watcher identity: the trainer agent polls its
            # own Job annotation `quadra.iq/drain=true` and acknowledges via
            # `quadra.iq/drain-ack=true` once the training process stops.
            env_items.setdefault("QUADRA_JOB_NAME", name)
            env_items.setdefault("QUADRA_NAMESPACE", self.namespace)
        env_block = "\n".join(
            f"            - name: {k}\n              value: {json.dumps(str(v))}"
            for k, v in env_items.items())
        # Phase A: GPU allocation goes through the fleet's ModelLease plane
        # (single allocator). One lease per GPU inside a `spec.workload` group;
        # the fleet controller owns the ResourceClaims. The Job references the
        # published claim names directly — no direct ResourceClaimTemplate.
        leases: list[dict] = []
        claim_entries: list[tuple[str, str]] = []
        if want_gpu:
            leases = self._ensure_lease_group(name, int(gpu_count),
                                              int(deadline_seconds))
            for i, l in enumerate(leases):
                cname = f"gpu{i}" if len(leases) > 1 else "gpu"
                claim_entries.append((cname, l["claim"]))
        if claim_entries:
            gpu_block = ("resources:\n            claims:\n" +
                         "".join(f"              - name: {c}\n"
                                 for c, _ in claim_entries)).rstrip("\n")
            resource_claims = ("      resourceClaims:\n" +
                               "".join(f"        - name: {c}\n"
                                       f"          resourceClaimName: {r}\n"
                                       for c, r in claim_entries))
        else:
            gpu_block = ""
            resource_claims = ""
        command_block = (f"command: {json.dumps(['sh', '-c', args])}"
                         if args else "")
        node = self._node_for_job(gpu_id) if want_gpu else self._node_for_job(gpu_id)
        pvc = os.environ.get("LOCAL_LANE_PVC", "")
        if pvc:
            lane_volume = f"persistentVolumeClaim:\n            claimName: {pvc}"
        else:
            lane_volume = (f"hostPath:\n            path: {LANE_PATH}\n"
                           "            type: DirectoryOrCreate")
        pod_spec = _JOB_TMPL.format(
            name=name, ns=self.namespace, deadline=deadline_seconds,
            node=node, image=image,
            pull_policy=os.environ.get("LOCAL_PULL_POLICY", "IfNotPresent"),
            gpu_block=gpu_block, env_block=env_block,
            command_block=command_block, lane_volume=lane_volume,
            resource_claims=resource_claims)
        self._kctl(["apply", "-f", "-"], stdin=pod_spec.encode())
        return Instance(provider="local", id=f"{self.host}/{name}",
                        status="provisioning", name=name, gpu_type=gpu_id,
                        raw={"leases": [l["name"] for l in leases],
                             "claims": [l["claim"] for l in leases],
                             "gpu_count": max(1, int(gpu_count)) if want_gpu else 0})

    def poll(self, instance_id: str) -> Instance:
        host, _, name = instance_id.partition("/")
        try:
            raw = self._kctl(["-n", self.namespace, "get", "job", name,
                              "-o", "json"], timeout=30)
        except ProviderError:
            return Instance(provider="local", id=instance_id,
                            status="terminated")        # gone is gone
        j = json.loads(raw)
        st = j.get("status", {})
        if st.get("succeeded"):
            status = "succeeded"          # container exited 0 (rare: agent
        elif st.get("failed"):            # never exits normally)
            status = "failed"
        else:
            pods = self._kctl(
                ["-n", self.namespace, "get", "pods",
                 "-l", f"job-name={name}",
                 "-o", "jsonpath={.items[0].status.phase}"], timeout=30)
            status = {"Running": "running", "Pending": "provisioning",
                      "Succeeded": "succeeded",
                      "Failed": "failed"}.get(pods.strip(), "unknown")
        return Instance(provider="local", id=instance_id, status=status,
                        name=name)

    def terminate(self, instance_id: str) -> bool:
        host, _, name = instance_id.partition("/")
        try:
            self._kctl(["-n", self.namespace, "delete", "job", name,
                        "--wait=false"], timeout=60)
        except ProviderError:
            pass                          # already gone = success
        self._release_lease_group_by_job(name)
        return True

    # -- discovery -------------------------------------------------------------
    def catalog(self, gpu_ids: list[str] | None = None,
                tier: str | None = None) -> list[Offer]:
        offers: list[Offer] = []
        # On-site GPU first (DRA discovery in-cluster, env fallback on a
        # workstation): training must pick a GPU, not the $0 CPU sentinel.
        # LOCAL_GPU_OFFER=0 hides it (e.g. CPU-only boards).
        if os.environ.get("LOCAL_GPU_OFFER", "1") == "1":
            lane = self._lane_node()
            for g in self._discover_gpus():
                if lane and g["node"] != lane:
                    continue
                if g["free"] <= 0:
                    continue                    # allocated: capacity-wait
                offers.append(Offer(
                    "local", f"local-gpu-{g['node']}", int(g["vram_gb"]),
                    0.0, True, "HIGH"))
        offers.append(Offer("local", f"local-cpu-{self.host}", 0, 0.0, True,
                            "HIGH"))
        if gpu_ids:
            offers = [o for o in offers
                      if any(g.lower() in o.gpu_id.lower() for g in gpu_ids)]
        return offers

    def logs(self, instance_id: str, tail: int = 100) -> list[str]:
        _, _, name = instance_id.partition("/")
        try:
            return self._kctl(["-n", self.namespace, "logs", f"job/{name}",
                               "--tail", str(tail)], timeout=60).splitlines()
        except ProviderError as e:
            return [str(e)]

    def list_instances(self) -> list[Instance]:
        try:
            raw = self._kctl(["-n", self.namespace, "get", "jobs",
                              "-o", "json"], timeout=30)
        except ProviderError:
            return []
        out = []
        for j in json.loads(raw).get("items", []):
            name = j["metadata"]["name"]
            if not pod_is_ours(name):
                continue
            st = j.get("status", {})
            status = ("succeeded" if st.get("succeeded") else
                      "failed" if st.get("failed") else "running")
            out.append(Instance(provider="local", id=f"{self.host}/{name}",
                                status=status, name=name, gpu_type="local"))
        return out


# single-threaded control-plane helper: apply carries the manifest on stdin
# in the kubectl-shaped API; the REST translator reads it from here.
_STDIN_HOLDER: list[bytes] = [b""]
