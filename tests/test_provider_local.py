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
            text = (stdin or b"").decode()
            doc = yaml.safe_load(text)
            if doc.get("kind") == "ModelLease":
                return f"modellease.quadra.iq/{doc['metadata']['name']} created\n"
            return "job.batch/trainer-x created\n"
        if "modellease" in remote_args and "get" in remote_args:
            name = remote_args[-1]
            return json.dumps({"metadata": {"name": name},
                               "status": {"claimRef": f"{name}-claim"}})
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
    """Phase A single allocator: the trainer no longer mints its own
    ResourceClaimTemplate — it requests a grouped ModelLease set from the
    fleet control plane and the Job consumes the published claim names
    (resourceClaimName). No nvidia.com/gpu limits; toleration retained."""
    p, calls = prov
    monkeypatch.setenv("LOCAL_GPU_OFFER", "1")
    monkeypatch.delenv("LOCAL_NODE", raising=False)
    monkeypatch.delenv("LOCAL_GPU_CLASS", raising=False)
    monkeypatch.setenv("LOCAL_LEASE_WAIT_S", "0.1")
    inst = p.launch("trainer-gpu", "img@sha256:x", "local-gpu-daddy.quadra",
                    gpu_count=2, env={})
    assert inst.status == "provisioning"
    lease_calls = [c for c in calls if c[0][:2] == ["apply", "-f"] and
                   yaml.safe_load(c[1].decode()).get("kind") == "ModelLease"]
    leases = [yaml.safe_load(c[1].decode()) for c in lease_calls]
    assert len(leases) == 2
    for i, l in enumerate(leases):
        sp = l["spec"]
        assert sp["workload"] == "trainer-gpu"
        assert sp["role"] == f"gpu-{i}"
        assert sp["carrier"] == "trainer"
        assert sp["priority"]["tier"] == "train"
        assert sp["shape"] == {"kind": "exclusive", "count": 1}
        assert l["metadata"]["annotations"]["quadra.iq/controller"] == "iq-fleet"
    job = yaml.safe_load(calls[-1][1].decode())
    assert job["kind"] == "Job"
    psp = job["spec"]["template"]["spec"]
    assert psp["resourceClaims"] == [
        {"name": "gpu0", "resourceClaimName": "trainer-gpu-gpu-0-claim"},
        {"name": "gpu1", "resourceClaimName": "trainer-gpu-gpu-1-claim"}]
    assert psp["nodeSelector"]["kubernetes.io/hostname"] == "daddy.quadra"
    assert {"key": "nvidia.com/gpu", "operator": "Exists",
            "effect": "NoSchedule"} in psp["tolerations"]
    assert psp["containers"][0]["resources"]["claims"] == [
        {"name": "gpu0"}, {"name": "gpu1"}]
    assert "resources" in psp["containers"][0]
    assert "limits" not in psp["containers"][0]["resources"]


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


def test_queued_lease_group_is_cleaned_up_on_timeout(monkeypatch):
    """A submit that finds only a queued group (no claimRef) must not leave
    ghost ModelLease requests behind."""
    p = LocalProvider(ssh_host="me@mac00.quadra")
    calls = []

    def fake_kctl(remote_args, stdin=None, timeout=120):
        calls.append((remote_args, stdin))
        if remote_args[:2] == ["apply", "-f"]:
            doc = yaml.safe_load((stdin or b"").decode())
            return f"modellease.quadra.iq/{doc['metadata']['name']} created\n"
        if "modellease" in remote_args and "get" in remote_args:
            return json.dumps({"metadata": {}, "status": {}})  # still queued
        return ""

    monkeypatch.setattr(p, "_kctl", fake_kctl)
    monkeypatch.setenv("LOCAL_LEASE_WAIT_S", "0")
    with pytest.raises(ProviderError, match="still queued"):
        p.launch("trainer-q", "img@sha256:x", "local-gpu-daddy.quadra",
                 gpu_count=2, env={})
    deletes = [c[0] for c in calls if c[0][:2] == ["-n", "quadra"] and "delete" in c[0]]
    names = sorted(c[-2] for c in deletes)
    assert names == ["trainer-q-gpu-0", "trainer-q-gpu-1"]


def test_discover_gpus_counts_consumed_slice_memory(monkeypatch):
    p = LocalProvider(ssh_host="me@mac00.quadra")
    monkeypatch.setenv("LOCAL_GPU_CLASS", "gpu.nvidia.com")
    slices = {"items": [{"spec": {
        "driver": "gpu.nvidia.com", "nodeName": "daddy.quadra",
        "devices": [{"name": "gpu-0", "attributes": {
            "productName": {"string": "NVIDIA GeForce RTX 3090"}},
            "capacity": {"memory": {"value": "24Gi"}}}]}}]}
    claims = {"items": [
        {"status": {"allocation": {"devices": {"results": [
            {"pool": "daddy.quadra", "device": "gpu-0",
             "consumedCapacity": {"memory": "6Gi"}}]}}}},
        {"status": {"allocation": {"devices": {"results": [
            {"pool": "daddy.quadra", "device": "gpu-0",
             "consumedCapacity": {"memory": "18Gi"}}]}}}},
        {"status": {"allocation": {"devices": {"results": [
            {"pool": "daddy.quadra", "device": "gpu-0",
             "consumedCapacity": {"memory": "1Gi"}}]}}}},
    ]}
    monkeypatch.setattr(LocalProvider, "in_cluster",
                        property(lambda self: True))
    p._json = lambda method, path: (slices if "resourceslices" in path
                                    else claims)
    gpus = p._discover_gpus()
    # 6 + 18 + 1 GiB > 24 GiB consumed -> no free capacity on the card.
    assert gpus[0]["free"] == 0


def test_gpu_job_carries_fleet_labels_and_drain_identity(monkeypatch):
    p = LocalProvider(ssh_host="me@mac00.quadra")
    calls = []

    def fake_kctl(remote_args, stdin=None, timeout=120):
        calls.append((remote_args, stdin))
        if remote_args[:2] == ["apply", "-f"]:
            doc = yaml.safe_load((stdin or b"").decode())
            if doc.get("kind") == "ModelLease":
                return "created\n"
            return "job created\n"
        if "modellease" in remote_args and "get" in remote_args:
            name = remote_args[-1]
            return json.dumps({"metadata": {"name": name},
                               "status": {"claimRef": f"{name}-claim"}})
        return ""
    monkeypatch.setattr(p, "_kctl", fake_kctl)
    p.launch("train-gpu-y", "img@sha256:x", "local-gpu-daddy.quadra",
             gpu_count=1, args="echo hi")
    job_docs = [yaml.safe_load((b or b"").decode()) for _, b in calls
                if b and yaml.safe_load(b.decode()).get("kind") == "Job"]
    job = job_docs[0]
    labels = job["metadata"]["labels"]
    assert labels["quadra.iq/managed-by"] == "iq-fleet"
    assert labels["quadra.iq/component"] == "trainer-job"
    assert labels["quadra.iq/workload"] == "train-gpu-y"
    env = {e["name"]: e["value"] for e in
           job["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert env["QUADRA_JOB_NAME"] == "train-gpu-y"
    assert env["QUADRA_NAMESPACE"] == "quadra"
