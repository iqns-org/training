import json

import yaml

import pytest

from orchestrator import storage
from orchestrator.models import ProviderError
from orchestrator.providers.local import LocalProvider


@pytest.fixture()
def prov(monkeypatch):
    p = LocalProvider(ssh_host="me@mac00.quadra")
    calls = []

    def fake_kctl(remote_args, stdin=None, timeout=120):
        calls.append((remote_args, stdin))
        if remote_args[:2] == ["apply", "-f"]:
            return "job.batch/trainer-x created\n"
        if "job" in remote_args and "trainer-x" in remote_args:
            return json.dumps({"status": {}})
        if "pods" in remote_args:
            return "Running"
        return ""
    monkeypatch.setattr(p, "_kctl", fake_kctl)
    return p, calls


def test_launch_builds_job_manifest(prov):
    p, calls = prov
    inst = p.launch("trainer-x", "ghcr.io/iqns-org/postproc:p-v0.1.0",
                    "local-cpu-me@mac00.quadra",
                    env={"JOB_PAYLOAD_PATH": "/data/runs/r/payload.json"},
                    args="echo hi")
    assert inst.status == "provisioning"
    _, stdin = calls[0]
    text = stdin.decode()
    job = yaml.safe_load(text)
    assert job["kind"] == "Job" and job["metadata"]["name"] == "trainer-x"
    c = job["spec"]["template"]["spec"]["containers"][0]
    assert {"name": "JOB_PAYLOAD_PATH",
            "value": "/data/runs/r/payload.json"} in c["env"]
    assert c["command"] == ["sh", "-c", "echo hi"]
    assert "/srv/mcps/trainer" in text          # lane hostPath
    assert "resourceClaims" not in text         # cpu offer, no gpu block
    assert "resources" not in c


def test_env_values_are_strings(prov):
    p, calls = prov
    p.launch("trainer-ints", "img@sha256:x", "local-cpu-x",
             env={"DEADMAN_GRACE_S": 600, "N": "42"})
    job = yaml.safe_load(calls[-1][1].decode())
    env = {e["name"]: e["value"] for e in
           job["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert env == {"DEADMAN_GRACE_S": "600", "N": "42"}


def test_poll_maps_pod_phase(prov):
    p, _ = prov
    inst = p.poll("me@mac00.quadra/trainer-x")
    assert inst.status == "running"


def test_poll_gone_is_terminated(monkeypatch):
    p = LocalProvider(ssh_host="me@mac00.quadra")

    def boom(*a, **k):
        raise ProviderError("not found")
    monkeypatch.setattr(p, "_kctl", boom)
    assert p.poll("me@mac00.quadra/nope").status == "terminated"


def test_catalog_on_site_gpu_default(monkeypatch):
    monkeypatch.delenv("LOCAL_GPU_OFFER", raising=False)
    p = LocalProvider(ssh_host="me@mac00.quadra")
    p._discover_gpus = lambda: [{"node": "daddy.quadra", "free": 1,
                                 "total": 3, "vram_gb": 24,
                                 "product": "RTX 3090",
                                 "class": "gpu.nvidia.com"}]
    offers = p.catalog()
    # On-site GPU is the default compute (discovered DRA slice on daddy),
    # listed before the CPU sentinel so training picks the GPU.
    assert len(offers) == 2 and offers[0].price_hr == 0.0
    assert offers[0].gpu_id == "local-gpu-daddy.quadra"
    assert offers[0].vram_gb == 24
    assert offers[1].gpu_id.startswith("local-cpu-")
    assert p.catalog(["nano"]) == []


def test_catalog_gpu_offer_can_be_disabled(monkeypatch):
    monkeypatch.setenv("LOCAL_GPU_OFFER", "0")
    p = LocalProvider(ssh_host="me@mac00.quadra")
    offers = p.catalog()
    assert len(offers) == 1 and offers[0].gpu_id.startswith("local-cpu-")


def test_catalog_skips_allocated_gpus(monkeypatch):
    monkeypatch.delenv("LOCAL_GPU_OFFER", raising=False)
    p = LocalProvider(ssh_host="me@mac00.quadra")
    p._discover_gpus = lambda: [{"node": "daddy.quadra", "free": 0,
                                 "total": 3, "vram_gb": 24,
                                 "product": "RTX 3090",
                                 "class": "gpu.nvidia.com"}]
    offers = p.catalog()
    assert [o.gpu_id for o in offers] == ["local-cpu-me@mac00.quadra"]


def test_discover_gpus_reads_slices_and_claims(monkeypatch):
    p = LocalProvider(ssh_host="me@mac00.quadra")
    monkeypatch.setenv("LOCAL_GPU_CLASS", "gpu.nvidia.com")
    slices = {"items": [{"spec": {
        "driver": "gpu.nvidia.com", "nodeName": "daddy.quadra",
        "devices": [
            {"name": "gpu-0", "attributes": {
                "productName": {"string": "NVIDIA GeForce RTX 3090"}},
             "capacity": {"memory": {"value": "24Gi"}}},
            {"name": "gpu-1", "attributes": {
                "productName": {"string": "NVIDIA GeForce RTX 3090"}},
             "capacity": {"memory": {"value": "24Gi"}}}]}}]}
    claims = {"items": [{"status": {"allocation": {"devices": {
        "results": [{"pool": "daddy.quadra", "device": "gpu-0"}]}}}}]}
    monkeypatch.setattr(LocalProvider, "in_cluster",
                        property(lambda self: True))
    p._json = lambda method, path: (slices if "resourceslices" in path
                                    else claims)
    gpus = p._discover_gpus()
    assert len(gpus) == 1
    g = gpus[0]
    assert g["node"] == "daddy.quadra" and g["total"] == 2 and g["free"] == 1
    assert g["vram_gb"] == 24
    assert "RTX 3090" in g["product"]


def test_lane_pvc_node_wins_over_worker(monkeypatch):
    p = LocalProvider(ssh_host="me@mac00.quadra")
    monkeypatch.setenv("LOCAL_LANE_PVC", "mcp-model-trainer-data")
    monkeypatch.setattr(LocalProvider, "in_cluster",
                        property(lambda self: True))
    p._json = lambda method, path: {"metadata": {"annotations": {
        "volume.kubernetes.io/selected-node": "daddy.quadra"}}}
    assert p._lane_node() == "daddy.quadra"
    assert p._node_for_job("local-gpu-other.quadra") == "daddy.quadra"


def test_host_lane_direct_fs(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_LANE_DIR", str(tmp_path))
    storage.host_put("runs/r1/manifest.json", b"{}")
    assert (tmp_path / "runs/r1/manifest.json").read_bytes() == b"{}"
    assert not list((tmp_path / "runs/r1").glob("*.part"))
    assert storage.host_get("runs/r1/missing.json") is None
    assert storage.host_get("runs/r1/manifest.json") == b"{}"


def test_gpu_offer_claims_dra_not_nvidia_limits(prov, monkeypatch):
    """DRA law (pi00-decommission sweep, 2026-12-18): daddy's 3090s are
    advertised by the nvidia DRA driver — `nvidia.com/gpu` LIMITS DO NOT
    EXIST in this cluster; a Job requesting them sits Pending forever.
    The manifest must carry pod-level resourceClaims (inline template,
    dies with the Job -> device auto-returns to the pool) + the
    container's resources.claims reference, class gpu.nvidia.com."""
    p, calls = prov
    monkeypatch.setenv("LOCAL_GPU_OFFER", "1")
    monkeypatch.delenv("LOCAL_NODE", raising=False)
    monkeypatch.delenv("LOCAL_GPU_CLASS", raising=False)
    inst = p.launch("trainer-gpu", "img@sha256:x", "local-gpu-daddy.quadra",
                    gpu_count=2, env={})
    assert inst.status == "provisioning"
    # First apply is the ResourceClaimTemplate (DRA v1 requires a named
    # template; inline templates are rejected by the API).
    rct = json.loads(calls[0][1].decode())
    assert rct["kind"] == "ResourceClaimTemplate"
    assert rct["spec"]["spec"]["devices"]["requests"][0]["exactly"] == {
        "deviceClassName": "gpu.nvidia.com",
        "allocationMode": "ExactCount", "count": 2}
    # Second apply is the Job referencing that template.
    job = yaml.safe_load(calls[1][1].decode())
    assert job["kind"] == "Job"
    psp = job["spec"]["template"]["spec"]
    assert psp["resourceClaims"] == [{
        "name": "gpu", "resourceClaimTemplateName": rct["metadata"]["name"]}]
    assert psp["nodeSelector"]["kubernetes.io/hostname"] == "daddy.quadra"
    assert {"key": "nvidia.com/gpu", "operator": "Exists",
            "effect": "NoSchedule"} in psp["tolerations"]
    assert psp["containers"][0]["resources"]["claims"] == [{"name": "gpu"}]
    # No legacy nvidia.com/gpu *limit* (the dead shape); the only mention
    # is the tolerated GPU node taint.
    assert "resources" in psp["containers"][0]
    assert "limits" not in psp["containers"][0]["resources"]
    assert psp["containers"][0]["resources"].get("claims") == [{"name": "gpu"}]


def test_pvc_lane_mounts_trainer_data_pvc(prov, monkeypatch):
    monkeypatch.setenv("LOCAL_LANE_PVC", "mcp-model-trainer-data")
    p, calls = prov
    p.launch("trainer-pvc", "img@sha256:x", "local-gpu-daddy",
             env={"JOB_PAYLOAD_PATH": "/data/runs/r/payload.json"})
    _, stdin = calls[-1]     # last apply is the Job (first = DRA template)
    text = stdin.decode()
    assert "persistentVolumeClaim:" in text
    assert "claimName: mcp-model-trainer-data" in text
    assert "hostPath:" not in text
    assert "mountPath: /data" in text
