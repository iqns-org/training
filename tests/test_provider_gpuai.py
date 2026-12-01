"""GPU.ai jobs provider — offline contract tests (the live probe is gated
GPUAI_LIVE_TESTS=1; unfunded account = validation-only, honest failure).
"""
import os

import pytest

from orchestrator.config import load_dotenv
from orchestrator.models import ProviderError
from orchestrator.providers.gpuai import DEFAULT_COMMAND, GpuAiProvider, normalize_job


def test_normalize_job_states():
    assert normalize_job({"id": "j", "status": "queued"}).status == "queued"
    assert normalize_job({"id": "j", "status": "assigned"}).status == "provisioning"
    inst = normalize_job({"id": "j", "name": "train-x-8-abc",
                          "status": "running", "gpu_type": "rtx_4000_sfv"})
    assert (inst.provider, inst.status, inst.gpu_type) == ("gpuai", "running",
                                                           "rtx_4000_sfv")
    assert inst.base_url == "" and not inst.ready       # jobs: no ingress
    assert not normalize_job({"id": "j", "status": "succeeded"}).alive
    assert not normalize_job({"id": "j", "status": "cancelled"}).alive
    assert normalize_job({"id": "j", "status": "weird"}).status == "weird"


def _stub(mode="found"):
    class Stub(GpuAiProvider):
        def __init__(self):
            super().__init__(api_key="x")
            self.seen = []

        def _req(self, method, path, *, body=None, params=None, idem=False):
            self.seen.append((method, path, body))
            if self.mode == "raise404":
                raise ProviderError("gpuai GET /jobs/gone → HTTP 404 "
                                    "not_found: Job not found")
            if path == "/jobs" and method == "POST":
                return {"id": "job-1", "status": "queued",
                        "name": (body or {}).get("name", "")}
            if path.endswith("/cancel"):
                return {}
            if path == "/jobs/j1":
                return {"id": "j1", "name": "n",
                        "status": "cancelled" if self.mode == "dead"
                        else "running"}
            if path.startswith("/jobs"):
                return {"data": [{"id": "j1", "status":
                                  "cancelled" if self.mode == "dead" else
                                  "running", "name": "n"}]}
            return {}
    s = Stub()
    s.mode = mode
    return s


def test_launch_body_flat_and_volume_refused():
    p = _stub()
    inst = p.launch("n1", "ghcr.io/iqns-org/trainer@sha", "rtx_4000_sfv",
                    env={"JOB_PAYLOAD_URL": "https://x/payload.json"})
    method, path, body = p.seen[0]
    assert (method, path) == ("POST", "/jobs")
    assert body["image"] == "ghcr.io/iqns-org/trainer@sha"
    assert body["gpu_type"] == "rtx_4000_sfv"
    assert body["command"] == DEFAULT_COMMAND      # = image CMD, jobs require it
    assert body["env"] == {"JOB_PAYLOAD_URL": "https://x/payload.json"}
    assert inst.id == "job-1" and inst.status == "queued"
    with pytest.raises(ProviderError, match="volume lane unsupported"):
        p.launch("n", "img", "a40", volume_id="vol1")


def test_poll_definite_absence_and_blips():
    assert _stub().poll("j1").status == "running"
    with pytest.raises(ProviderError, match="not found"):
        _stub("raise404").poll("gone")


def test_terminate_confirms_gone(monkeypatch):
    monkeypatch.setattr("orchestrator.providers.gpuai.time.sleep", lambda s: None)
    assert _stub("dead").terminate("j1") is True    # cancelled == not alive


def test_terminate_false_on_blip(monkeypatch):
    monkeypatch.setattr("orchestrator.providers.gpuai.time.sleep", lambda s: None)
    p = _stub()                       # mode 'found': stays running after cancel
    assert p.terminate("j1") is False


def test_catalog_maps_pricing(monkeypatch):
    p = GpuAiProvider(api_key="x")
    pages = {
        "/pricing": [{"data": [
            {"gpu_type": "rtx_4000_sfv", "gpu_count": 1, "available": 9,
             "price_per_hour": 0.11, "capacity_class": "secure"},
            {"gpu_type": "a16", "gpu_count": 1, "available": 1,
             "price_per_hour": 0.17, "capacity_class": "community"},
            {"gpu_type": "a100_40gb", "gpu_count": 2, "available": 1,
             "price_per_hour": 1.30, "capacity_class": "community"},
            {"gpu_type": "v100", "gpu_count": 1, "available": 0,
             "price_per_hour": 0.08, "capacity_class": "community"}]}],
        "/gpu-types": [{"data": [
            {"gpu_type": "rtx_4000_sfv", "vram_gb": 16},
            {"gpu_type": "a16", "vram_gb": 16},
            {"gpu_type": "a100_40gb", "vram_gb": 40},
            {"gpu_type": "v100", "vram_gb": 16}]}],
    }

    def fake(method, path, *, body=None, params=None, idem=False):
        return pages[path][0]
    p._req = fake
    offers = p.catalog()
    assert [o.gpu_id for o in offers] == ["rtx_4000_sfv", "a16"]  # sorted, dead rows dropped
    assert offers[0].price_hr == 0.11 and offers[0].secure and offers[0].vram_gb == 16
    assert offers[0].availability == "HIGH" and offers[1].availability == "LOW"
    assert offers[1].secure is False
    assert [o.gpu_id for o in p.catalog(tier="secure")] == ["rtx_4000_sfv"]
    assert [o.gpu_id for o in p.catalog(gpu_ids=["A16"])] == ["a16"]


@pytest.mark.skipif(not os.environ.get("GPUAI_LIVE_TESTS"),
                    reason="set GPUAI_LIVE_TESTS=1 to hit the live API "
                           "(unfunded account reaches the wallet gate)")
def test_live_catalog_and_balance():
    load_dotenv()
    p = GpuAiProvider()
    offers = p.catalog()
    assert offers == sorted(offers, key=lambda o: o.price_hr)
    assert isinstance(p.list_instances(), list)
    p.balance()
