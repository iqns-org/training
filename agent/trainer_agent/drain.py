"""Checkpoint-drain watcher: consume the fleet controller's drain signal.

The iq-fleet controller annotates a preempted trainer Job with
``quadra.iq/drain=true`` and waits ``drain_grace_s`` (default 30s) before
deleting the Job. This watcher polls the Job, requests a graceful stop of the
training process (SIGTERM to the process group, giving the trainer a chance
to flush a checkpoint), and writes ``quadra.iq/drain-ack=true`` once the
process has stopped. It is best-effort: in non-cluster environments (no SA
token / no QUADRA_JOB_NAME) it is a no-op.
"""

from __future__ import annotations

import json
import os
import ssl
import threading
import time
import urllib.request
from pathlib import Path


def drain_requested(job: dict) -> bool:
    ann = ((job.get("metadata") or {}).get("annotations") or {})
    return str(ann.get("quadra.iq/drain", "")).lower() == "true"


def drain_acknowledged(job: dict) -> bool:
    ann = ((job.get("metadata") or {}).get("annotations") or {})
    return str(ann.get("quadra.iq/drain-ack", "")).lower() == "true"


class DrainWatcher:
    """Polls one Job object via the in-cluster Kubernetes API."""

    def __init__(self, runner, *, job_name: str | None = None,
                 namespace: str | None = None, interval: float = 2.0,
                 stop_wait_s: float = 45.0):
        self.runner = runner
        self.job_name = job_name or os.environ.get("QUADRA_JOB_NAME", "")
        self.namespace = namespace or os.environ.get("QUADRA_NAMESPACE", "quadra")
        self.interval = interval
        self.stop_wait_s = stop_wait_s
        self.api = os.environ.get(
            "LOCAL_K8S_API", "https://kubernetes.default.svc").rstrip("/")
        sa = Path("/var/run/secrets/kubernetes.io/serviceaccount")
        self.token_path = Path(os.environ.get("LOCAL_SA_TOKEN", str(sa / "token")))
        self.ca_path = Path(os.environ.get("LOCAL_SA_CA", str(sa / "ca.crt")))
        self._thread: threading.Thread | None = None
        self._acked = False

    @property
    def enabled(self) -> bool:
        return bool(self.job_name) and self.token_path.is_file() and self.ca_path.is_file()

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _req(self, method: str, body: bytes | None = None) -> dict:
        url = (f"{self.api}/apis/batch/v1/namespaces/{self.namespace}"
               f"/jobs/{self.job_name}")
        headers = {"Accept": "application/json",
                   "Authorization": f"Bearer {self.token_path.read_text().strip()}"}
        if body is not None:
            headers["Content-Type"] = "application/merge-patch+json"
        ctx = ssl.create_default_context(cafile=str(self.ca_path))
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        with urllib.request.urlopen(req, context=ctx, timeout=10) as r:
            return json.loads(r.read().decode() or "{}")

    def _loop(self) -> None:
        while True:
            try:
                job = self._req("GET")
                if drain_requested(job) and not self._acked:
                    self._handle()
                    self._acked = True
                elif drain_acknowledged(job):
                    self._acked = True
            except Exception:  # noqa: BLE001 - watcher must never kill the job
                pass
            time.sleep(self.interval)

    def _handle(self) -> None:
        active = getattr(self.runner, "active", False)
        if active:
            try:
                self.runner.cancel()
            except Exception:  # noqa: BLE001
                pass
            deadline = time.time() + self.stop_wait_s
            while getattr(self.runner, "active", False) and time.time() < deadline:
                time.sleep(0.5)
        patch = json.dumps({
            "metadata": {"annotations": {
                "quadra.iq/drain-ack": "true",
                "quadra.iq/drain-ack-at": str(int(time.time())),
            }}
        }).encode()
        try:
            self._req("PATCH", patch)
        except Exception:  # noqa: BLE001
            pass
