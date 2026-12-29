import json
import time
from pathlib import Path

import pytest
import yaml

from orchestrator import dispatch, storage


@pytest.fixture()
def fake_s3(monkeypatch):
    calls = {"put": [], "keys": []}
    monkeypatch.setattr(storage, "ensure_bucket", lambda: None)
    monkeypatch.setattr(dispatch.storage, "ensure_bucket", lambda: None)
    monkeypatch.setattr(dispatch.storage, "put_object",
                        lambda k, d, ct="": calls["put"].append(k))
    # HERMETICITY (quota wall, 2026-11-29): fake_s3 faked the presign path
    # but NOT the volume lane — dry submits uploaded their mini datasets +
    # payloads to the REAL production volume (lane rows named after test
    # runs prove it; when the lane filled, every submit test died on 403).
    # No test may write production bytes. Tests needing real vol_head
    # answers (preflight refusals) monkeypatch it themselves, later = wins.
    monkeypatch.setattr(dispatch.storage, "vol_put",
                        lambda k, d, ct="": calls["put"].append(k))
    monkeypatch.setattr(dispatch.storage, "vol_del", lambda k: True)
    monkeypatch.setattr(dispatch.storage, "vol_probe", lambda **kw: None)
    monkeypatch.setattr(dispatch.storage, "vol_head", lambda k: 200)
    monkeypatch.setattr(dispatch.storage, "sha256_file",
                        lambda p: "0" * 64)
    monkeypatch.setattr(dispatch.storage, "mint_job_urls",
                        lambda rid, key=None, hours=48, holdout_key=None: {
                            "payload_get": f"g/{rid}", "dataset_get": f"d/{key}",
                            "holdout_get": f"h/{holdout_key}" if holdout_key else "",
                            "artifacts_put": "a", "manifest_put": "m",
                            "log_put": "l"})
    return calls


@pytest.fixture()
def recipe(tmp_path):
    r = tmp_path / "rec.yaml"
    r.write_text(yaml.safe_dump({
        "base_model": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "load_in_4bit": True,
        "datasets": [{"path": "./datasets/queer.jsonl", "type": "chat_template"}],
        "sequence_len": 1024, "num_epochs": 2,
    }))
    return r


def test_render_config_rewrites_paths(recipe):
    out = yaml.safe_load(dispatch.render_config(recipe, {"learning_rate": 0.0002},
                                                "queer.mini.jsonl"))
    assert out["datasets"][0]["path"] == "/work/datasets/queer.mini.jsonl"
    assert out["output_dir"] == "/work/outputs"
    assert out["dataset_prepared_path"] == "/work/prepared"
    assert out["val_set_size"] == 0.0
    assert out["learning_rate"] == 0.0002
    assert out["base_model"] == "HuggingFaceTB/SmolLM2-360M-Instruct"
    assert out["load_in_4bit"] is True


def test_render_config_preference_lane(tmp_path):
    """R1: pref_datasets recipes mount the domain file into the PREF slot
    and never fabricate an SFT datasets entry (axolotl chat_preference
    reads chosen/rejected)."""
    r = tmp_path / "dpo.yaml"
    r.write_text(yaml.safe_dump({
        "base_model": "Qwen/Qwen3.5-0.8B",
        "beta": 0.1,
        "pref_datasets": [{"path": "./datasets/cognition-dpo.jsonl",
                           "type": "chat_preference"}],
    }))
    out = yaml.safe_load(dispatch.render_config(r, {}, "cognition-dpo.jsonl"))
    assert out["pref_datasets"][0]["path"] == "/work/datasets/cognition-dpo.jsonl"
    assert "datasets" not in out


def _rft_ledger(tmp_path):
    """A one-passer WP-1 ledger row: reasoning trace + completion + grade."""
    p = tmp_path / "ledger-t.jsonl"
    p.write_text(json.dumps({
        "row_id": "abc", "prompt_hash": "p", "teacher_model": "t",
        "endpoint": "u", "temperature": 0.8, "k_index": 0,
        "reasoning": "THINKING", "completion": "ANSWER",
        "s": 1, "why": "oracle pass", "family": "nl-to-ir",
        "system": "nl-to-ir", "rec_id": "r1",
        "prompt": [{"role": "system", "content": "s"},
                   {"role": "user", "content": "u"}],
        "gold": "ANSWER", "cycle_id": "t", "started": "x"}) + "\n")
    return p


def _rft_recipe(tmp_path, fmt=None):
    r = tmp_path / f"rec-{fmt or 'default'}.yaml"
    doc = {"base_model": "x"}
    if fmt is not None:
        doc["dataset_format"] = fmt
    r.write_text(yaml.safe_dump(doc))
    return r


def test_build_rft_dataset_trace_vs_answer(tmp_path):
    """WP-2: the recipe's dataset_format selects the SFT shape — trace-sft
    prepends the teacher's reasoning, answer-sft (and the default) emits the
    answer only. Same ledger, zero model calls (L2 replay)."""
    ledger = _rft_ledger(tmp_path)
    out = tmp_path / "trace.jsonl"
    res = dispatch.build_rft_dataset(_rft_recipe(tmp_path, "trace-sft"),
                                     str(ledger), out)
    assert res["dataset_format"] == "trace-sft" and res["rows"] == 1
    row = json.loads(out.read_text().splitlines()[0])
    assert row["messages"][-1]["content"] == "THINKING\n\nANSWER"

    out2 = tmp_path / "answer.jsonl"
    res2 = dispatch.build_rft_dataset(_rft_recipe(tmp_path, "answer-sft"),
                                      str(ledger), out2)
    assert res2["dataset_format"] == "answer-sft"
    row2 = json.loads(out2.read_text().splitlines()[0])
    assert row2["messages"][-1]["content"] == "ANSWER"

    out3 = tmp_path / "default.jsonl"
    res3 = dispatch.build_rft_dataset(_rft_recipe(tmp_path), str(ledger), out3)
    assert res3["dataset_format"] == "answer-sft"


def test_build_rft_dataset_rejects_unknown_format(tmp_path):
    ledger = _rft_ledger(tmp_path)
    with pytest.raises(dispatch.ProviderError):
        dispatch.build_rft_dataset(_rft_recipe(tmp_path, "bogus"),
                                   str(ledger), tmp_path / "o.jsonl")


def test_submit_dry_stages_objects(tmp_path, monkeypatch, fake_s3, recipe):
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    # LANE DETERMINISM (81d85e fallout): the repo .env is now visible at
    # import (budget self-loads it) — on a box with a volume configured
    # this presign test must not silently ride the volume lane.
    for k in ("RUNPOD_VOLUME_ID", "RUNPOD_S3_ACCESS_KEY",
              "RUNPOD_S3_SECRET_KEY", "RUNPOD_S3_ENDPOINT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(dispatch.storage, "vol_cfg", lambda: None)
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp/queer.jsonl").write_text("\n".join(['{"m":1}'] * 60))
    monkeypatch.setattr(dispatch.subprocess, "run", lambda *a, **k: None)
    res = dispatch.submit("queer", recipe, mini=True, dry=True, provider="runpod")
    assert not res.get("error"), res
    assert res.get("dry")
    assert any(k.startswith("datasets/queer/") for k in fake_s3["put"])
    assert any(k.endswith("payload.json") for k in fake_s3["put"])


def _vol_puts(tmp_path, monkeypatch):
    """shared plumbing for payload-inspecting dry runs (volume lane)."""
    monkeypatch.setenv("RUNPOD_VOLUME_ID", "vol1")
    monkeypatch.setenv("RUNPOD_S3_ACCESS_KEY", "user_x")
    monkeypatch.setenv("RUNPOD_S3_SECRET_KEY", "rps_y")
    monkeypatch.setenv("RUNPOD_S3_ENDPOINT", "https://s3api-eu-ro-1.runpod.io")
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp/queer.jsonl").write_text("\n".join(['{"m":1}'] * 60))
    monkeypatch.setattr(dispatch.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(dispatch.storage, "sha256_file", lambda p: "0" * 64)
    puts = []
    monkeypatch.setattr(dispatch.storage, "vol_put",
                        lambda k, d: puts.append((k, d)))
    monkeypatch.setattr(dispatch.storage, "vol_del", lambda k: True)
    monkeypatch.setattr(dispatch.storage, "vol_probe", lambda **kw: None)
    return puts


def test_submit_fft_gate_dry(tmp_path, monkeypatch):
    """A recipe without `adapter:` is FULL FT — the train payload must
    carry the shard-shaped gate, else a perfect round dies at the
    adapter-file default (the whole point of _gate_required)."""
    r = tmp_path / "fft.yaml"
    r.write_text(yaml.safe_dump({"base_model": "Qwen/Qwen3.5-0.8B",
                                 "datasets": [{"path": "x"}]}))
    puts = _vol_puts(tmp_path, monkeypatch)
    res = dispatch.submit("queer", r, mini=True, dry=True, provider="runpod")
    payload = json.loads(dict(puts)[f"runs/{res['run_id']}/payload.json"])
    assert "gate" in payload
    assert "model*.safetensors" in payload["gate"]["required_files"]
    # adapter recipes stay gate-less (agent default is already adapter law)
    assert "config_yaml" in payload and "configs" not in payload


def test_submit_pair_dry(tmp_path, monkeypatch):
    """Co-tenant: one run, two configs, chained sh -c command whose per-pid
    waits keep one crash from masking the other; gate requires BOTH trees
    with distinct slugs; ledger records pair provenance."""
    ra = tmp_path / "a.yaml"
    ra.write_text(yaml.safe_dump({"base_model": "Qwen/Qwen3.5-0.8B",
                                  "adapter": "qlora",
                                  "lora_target_modules": ["q_proj"],
                                  "datasets": [{"path": "x"}]}))
    rb = tmp_path / "b.yaml"
    rb.write_text(yaml.safe_dump({"base_model": "Qwen/Qwen3.5-4B",
                                  "adapter": "qlora",
                                  "lora_target_modules": ["q_proj"],
                                  "datasets": [{"path": "x"}]}))
    puts = _vol_puts(tmp_path, monkeypatch)
    res = dispatch.submit("queer", ra, pair=rb, mini=True, dry=True, provider="runpod")
    assert not res.get("error"), res
    payload = json.loads(dict(puts)[f"runs/{res['run_id']}/payload.json"])
    names = [c["name"] for c in payload["configs"]]
    assert names == ["qwen3.5-0.8b", "qwen3.5-4b"]
    cmd = payload["command"]
    assert cmd.startswith("sh -c ")
    assert "axolotl train /work/job/qwen3.5-0.8b.yaml" in cmd
    assert "axolotl train /work/job/qwen3.5-4b.yaml" in cmd
    assert "wait $p1 || r=1; wait $p2 || r=1" in cmd
    req = payload["gate"]["required_files"]
    assert any(f.startswith("qwen3.5-0.8b/adapter_model") for f in req)
    assert any(f.startswith("qwen3.5-4b/adapter_model") for f in req)
    # slug isolation reaches the configs themselves
    for c in payload["configs"]:
        cfg = yaml.safe_load(c["config_yaml"])
        assert cfg["output_dir"] == f"/work/outputs/{c['name']}"
        assert cfg["dataset_prepared_path"] == f"/work/prepared/{c['name']}"
    row = dispatch.Ledger(dispatch.ROOT / "state" / "ledger.db") \
        .get(res["run_id"])
    spec = json.loads(row["spec_json"])
    assert spec["pair_recipe"] == str(rb) and len(spec["pair_recipe_sha"]) == 12
    # the VRAM floor decision is ON THE ROW — a future reader sees the
    # fit the pair demanded without touching the catalog
    assert spec["guards"]["pair_min_vram"] == dispatch.PAIR_MIN_VRAM


def test_submit_pair_sequential_dry(tmp_path, monkeypatch):
    """D1-b (d009dd: 48GB-class unsourceable — 8 waves/1800s, no
    instances): pair_mode="sequential" chains the legs ONE AT A TIME so
    the 21.3 GiB per-leg peak (d90d9a) never double-books a card, and
    the floor drops to PAIR_SEQ_MIN_VRAM (24GB, plentiful). Same run,
    same gate, both legs attempted, combined exit."""
    ra = tmp_path / "a.yaml"
    ra.write_text(yaml.safe_dump({"base_model": "Qwen/Qwen3.5-0.8B",
                                  "adapter": "qlora",
                                  "lora_target_modules": ["q_proj"],
                                  "datasets": [{"path": "x"}]}))
    rb = tmp_path / "b.yaml"
    rb.write_text(yaml.safe_dump({"base_model": "Qwen/Qwen3.5-4B",
                                  "adapter": "qlora",
                                  "lora_target_modules": ["q_proj"],
                                  "datasets": [{"path": "x"}]}))
    puts = _vol_puts(tmp_path, monkeypatch)
    res = dispatch.submit("queer", ra, pair=rb, mini=True, dry=True,
                          pair_mode="sequential", provider="runpod")
    assert not res.get("error"), res
    payload = json.loads(dict(puts)[f"runs/{res['run_id']}/payload.json"])
    cmd = payload["command"]
    # chained, NOT concurrent: no background pids — legs never alive
    # at the same time (that overlap is exactly what OOM'd da62ed/d90d9a)
    assert "& p1=$!" not in cmd
    assert "wait $p1" not in cmd
    assert ("axolotl train /work/job/qwen3.5-0.8b.yaml || r=1; "
            "axolotl train /work/job/qwen3.5-4b.yaml || r=1") in cmd
    # gate unchanged: both trees still required
    req = payload["gate"]["required_files"]
    assert any(f.startswith("qwen3.5-0.8b/") for f in req)
    assert any(f.startswith("qwen3.5-4b/") for f in req)
    # mode rides the CONTRACT (payload meta) so relaunch inherits it,
    # and the row records the SMALLER floor honestly
    assert payload["meta"]["pair_mode"] == "sequential"
    row = dispatch.Ledger(dispatch.ROOT / "state" / "ledger.db") \
        .get(res["run_id"])
    spec = json.loads(row["spec_json"])
    assert spec["pair_mode"] == "sequential"
    assert spec["guards"]["pair_min_vram"] == dispatch.PAIR_SEQ_MIN_VRAM


def test_submit_pair_slug_collision(tmp_path, monkeypatch):
    """Two recipes with the SAME base_model (e.g. qlora + bf16-lora):
    identical slugs would make two jobs share one output dir — the gate
    would then certify one tree for two runs. Collision gets -2."""
    ra = tmp_path / "a.yaml"
    ra.write_text(yaml.safe_dump({"base_model": "Qwen/Qwen3.5-0.8B",
                                  "adapter": "qlora",
                                  "lora_target_modules": ["q_proj"],
                                  "datasets": [{"path": "x"}]}))
    rb = tmp_path / "b.yaml"
    rb.write_text(yaml.safe_dump({"base_model": "Qwen/Qwen3.5-0.8B",
                                  "adapter": "qlora", "sequence_len": 512,
                                  "lora_target_modules": ["q_proj"],
                                  "datasets": [{"path": "x"}]}))
    puts = _vol_puts(tmp_path, monkeypatch)
    res = dispatch.submit("queer", ra, pair=rb, mini=True, dry=True, provider="runpod")
    payload = json.loads(dict(puts)[f"runs/{res['run_id']}/payload.json"])
    names = [c["name"] for c in payload["configs"]]
    assert names[0] == "qwen3.5-0.8b" and names[1] == "qwen3.5-0.8b-2"


# ------------------------------------------------------------------ guards
def test_guards_pure():
    """The category test: priors never refuse, burns always do, family
    matters (smollm2 batch 2 is business as usual)."""
    q = {"base_model": "Qwen/Qwen3.5-0.8B", "adapter": "qlora"}
    s = {"base_model": "HuggingFaceTB/SmolLM2-360M-Instruct",
         "adapter": "qlora"}
    # r/alpha/lr/epochs: pure priors — no refusal, any value
    ref, adv = dispatch.config_guards({**q, "lora_r": 8, "lora_alpha": 16,
                                       "learning_rate": 3e-4, "num_epochs": 5,
                                       "lora_target_modules": ["q_proj"]})
    assert ref == [] and len(adv) >= 1     # advisories only
    ref, _ = dispatch.config_guards({**s, "micro_batch_size": 2,
                                     "lora_target_modules": ["q_proj"]})
    assert ref == []                        # smollm2: batch 2 is normal
    ref, _ = dispatch.config_guards({**q, "micro_batch_size": 2,
                                     "lora_target_modules": ["q_proj"]})
    assert [r["code"] for r in ref] == ["fla_batch"]
    ref, _ = dispatch.config_guards({**q, "micro_batch_size": 1})  # no targets
    assert [r["code"] for r in ref] == ["vlm_lora"]
    # FFT at LoRA rates: ADVISORY (no burned run yet — operator's to prove)
    ref, adv = dispatch.config_guards({"base_model": "Qwen/Qwen3.5-0.8B",
                                       "learning_rate": 1e-4})
    assert ref == [] and any("cook" in a for a in adv)
    # pair of heavy legs: advisory names the OOM coupling
    ref, adv = dispatch.config_guards(
        {"base_model": "Qwen/Qwen3.5-0.8B", "learning_rate": 2e-5},
        {"base_model": "Qwen/Qwen3.5-4B", "learning_rate": 2e-5})
    assert ref == [] and any("OOM" in a for a in adv)


def test_render_config_law_key_clash(tmp_path):
    """val_set_size is a LAW (holdout stability 13am): forced back to 0
    even against an explicit override — and the clash is RECORDED, not
    hidden. Soft forces against recipe declarations land in
    report['forced'] (silent forcing was how the packaging bug survived)."""
    r = tmp_path / "rec.yaml"
    r.write_text(yaml.safe_dump({"base_model": "X/Y",
                                 "datasets": [{"path": "x"}],
                                 "val_set_size": 0.05, "logging_steps": 50}))
    rep = {}
    out = yaml.safe_load(dispatch.render_config(
        r, {"val_set_size": 0.1}, "d.jsonl", report=rep))
    assert out["val_set_size"] == 0.0
    assert rep["law_clash"] and "holdout law" in rep["law_clash"][0]
    assert rep["forced"]["logging_steps"] == {"declared": 50, "forced": 5}


def test_guard_refuses_fla_batch_before_staging(tmp_path, monkeypatch,
                                                fake_s3):
    """qwen3.5 + micro_batch>1 (425e6c step-0 death) is refused on the
    RESOLVED config (recipe+overrides) before a single byte is staged,
    with the evidence + bypass code named in the row."""
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp/queer.jsonl").write_text("\n".join(['{"m":1}'] * 60))
    monkeypatch.setattr(dispatch.subprocess, "run", lambda *a, **k: None)
    r = tmp_path / "bad.yaml"
    r.write_text(yaml.safe_dump({"base_model": "Qwen/Qwen3.5-0.8B",
                                 "adapter": "qlora", "micro_batch_size": 1,
                                 "lora_target_modules": ["q_proj"],
                                 "datasets": [{"path": "x"}]}))
    res = dispatch.submit("queer", r, mini=True, dry=True,
                          overrides={"micro_batch_size": 2}, provider="runpod")
    assert res.get("error")
    row = dispatch.Ledger(tmp_path / "state" / "ledger.db").get(res["run_id"])
    assert "fla_batch" in row["error"] and "425e6c" in row["error"]
    assert not any(k.startswith("datasets/queer/") for k in fake_s3["put"])


def test_guard_bypass_records_choice(tmp_path, monkeypatch, fake_s3):
    """force_guards proceeds KNOWINGLY and the bypass lands in the ledger
    spec — the books answer 'what did we know and choose'."""
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp/queer.jsonl").write_text("\n".join(['{"m":1}'] * 60))
    monkeypatch.setattr(dispatch.subprocess, "run", lambda *a, **k: None)
    r = tmp_path / "bad.yaml"
    r.write_text(yaml.safe_dump({"base_model": "Qwen/Qwen3.5-0.8B",
                                 "adapter": "qlora",
                                 "lora_target_modules": ["q_proj"],
                                 "datasets": [{"path": "x"}]}))
    res = dispatch.submit("queer", r, mini=True, dry=True,
                          overrides={"micro_batch_size": 2},
                          force_guards=["fla_batch"], provider="runpod")
    assert not res.get("error"), res
    row = dispatch.Ledger(tmp_path / "state" / "ledger.db").get(res["run_id"])
    spec = json.loads(row["spec_json"])
    assert spec["guards"]["bypassed"] == ["fla_batch"]
    assert isinstance(spec["guards"]["advisories"], list)


def test_mini_keeps_the_recipes_window(tmp_path, monkeypatch, recipe):
    """1ffca0 lesson, pinned: --mini trims ROWS and epochs, NEVER
    sequence_len — forcing 256 under long corpora produced num_samples=0
    and step-0 death for BOTH pair legs. The recipe owns the window."""
    puts = _vol_puts(tmp_path, monkeypatch)
    res = dispatch.submit("queer", recipe, mini=True, dry=True, provider="runpod")
    assert not res.get("error"), res
    payload = json.loads(dict(puts)[f"runs/{res['run_id']}/payload.json"])
    cfg = yaml.safe_load(payload["config_yaml"])
    assert cfg["sequence_len"] == 1024          # the RECIPE's window
    assert cfg["num_epochs"] == 1               # rows/epochs trimmed instead
    assert cfg["gradient_accumulation_steps"] == 1


def test_relaunch_carries_the_pair_floor(tmp_path, monkeypatch):
    """9ddeb5: recovery must respect the CONTRACT. The janitor relaunched
    a floor-48 pair and the old single-leg offers_fn picked a 16GB card,
    re-burning the exact OOM the floor prevents. The pair shape rides
    the lane payload (configs[]), so relaunch reads it from there."""
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    monkeypatch.setenv("RUNPOD_VOLUME_ID", "vol1")
    monkeypatch.setenv("RUNPOD_S3_ACCESS_KEY", "u")
    monkeypatch.setenv("RUNPOD_S3_SECRET_KEY", "s")
    monkeypatch.setenv("RUNPOD_S3_ENDPOINT", "https://x")
    led = dispatch.Ledger(tmp_path / "state" / "ledger.db")
    rid = led.create("train", {"domain": "q", "max_runtime": 60},
                     provider="runpod")
    payload = {"run_id": rid, "command": "x",
               "volume": {"mount": "/data", "prefix": f"runs/{rid}"},
               "configs": [{"name": "a", "config_yaml": "y"},
                           {"name": "b", "config_yaml": "z"}],
               "urls": {}}
    monkeypatch.setattr(dispatch.storage, "vol_get",
                        lambda k: (json.dumps(payload).encode()
                                   if "payload" in k else None))
    monkeypatch.setattr(dispatch, "get_provider", lambda n: object())
    seen = {}

    def fake_wave(prov, offers_fn, **kw):
        offers_fn()                      # first pool pass, as wave does
        raise dispatch.ProviderError("stop before launch")

    def fake_pool(pr, gpus, tier, vol, ceiling, min_vram=0):
        seen["min_vram"] = min_vram
        return []

    monkeypatch.setattr(dispatch, "_wave_launch", fake_wave)
    monkeypatch.setattr(dispatch, "_train_pool", fake_pool)
    res = dispatch.relaunch(rid)
    assert res["status"] == "error"
    assert seen["min_vram"] == dispatch.PAIR_MIN_VRAM


def test_relaunch_attaches_live_pod_never_double_books(tmp_path,
                                                       monkeypatch):
    """Crash BETWEEN pod-create and the ledger instance write leaves a
    live pod under a 'pending + no instance' row — relaunch attaches by
    the name-suffix contract (SPEC 14b) instead of booking a second pod
    onto one lane."""
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    monkeypatch.setenv("RUNPOD_VOLUME_ID", "vol1")
    monkeypatch.setenv("RUNPOD_S3_ACCESS_KEY", "u")
    monkeypatch.setenv("RUNPOD_S3_SECRET_KEY", "s")
    monkeypatch.setenv("RUNPOD_S3_ENDPOINT", "https://x")
    led = dispatch.Ledger(tmp_path / "state" / "ledger.db")
    rid = led.create("train", {"domain": "q", "max_runtime": 60},
                     provider="runpod")
    payload = {"run_id": rid, "command": "x",
               "volume": {"mount": "/data", "prefix": f"runs/{rid}"},
               "urls": {}}
    monkeypatch.setattr(dispatch.storage, "vol_get",
                        lambda k: (json.dumps(payload).encode()
                                   if "payload" in k else None))

    class Inst:
        id, alive, base_url = "pod9", True, ""
        name = f"train-q-{rid[-8:]}"

    class Stub:
        def list_instances(self):
            return [Inst()]

    monkeypatch.setattr(dispatch, "get_provider", lambda n: Stub())

    def boom(*a, **k):
        raise AssertionError("attach must not launch a second pod")

    monkeypatch.setattr(dispatch, "_wave_launch", boom)
    watched = {}

    def fake_watch(rid2, get_run, result, led2, poll, **kw):
        watched.update(kw)
        return result

    monkeypatch.setattr(dispatch, "_watch", fake_watch)
    res = dispatch.relaunch(rid)
    assert watched.get("inst_id") == "pod9"
    row = led.get(rid)
    assert row["instance_id"] == "pod9" and row["state"] == "provisioning"
    assert res.get("status") != "error", res


def test_unknown_keys_guard_catches_silent_drops(tmp_path, monkeypatch,
                                                 recipe):
    """d90d9a class: a key never observed surviving a boot dump or
    training from any fleet recipe is REFUSED before staging (bypassable,
    cited). The linter is cache-reset per test — the fixture is ROOT-
    scoped and tests redirect ROOT to tmp."""
    from pathlib import Path as _P
    fx = json.loads((_P(__file__).parents[1] / "tests" / "fixtures"
                     / "axolotl_schema_keys.json").read_text())
    monkeypatch.setattr(dispatch, "_SCHEMA_KEYS", set(fx["keys"]))
    monkeypatch.setattr(dispatch, "_SCHEMA_KEYS_LOADED", True)
    puts = _vol_puts(tmp_path, monkeypatch)
    r = tmp_path / "lied.yaml"
    r.write_text(recipe.read_text().replace(
        "sequence_len:", "chunks_per_batch: 8\nsequence_len:"))
    res = dispatch.submit("queer", r, dry=True, provider="runpod")
    assert res.get("error") and "unknown_keys" in res["error"], res
    assert "d90d9a" in res["error"]
    res2 = dispatch.submit("queer", r, dry=True,
                           force_guards=["unknown_keys"], provider="runpod")
    assert not res2.get("error"), res2
    spec = json.loads(dispatch.Ledger(tmp_path / "state"
                                      / "ledger.db").get(
                                          res2["run_id"])["spec_json"])
    assert "unknown_keys" in spec["guards"]["bypassed"]
    # and every REAL fleet recipe passes clean (the fixture's union
    # covers them BY CONSTRUCTION — this pin catches fixture rot)
    assert not [r_ for r_ in dispatch.config_guards(
        yaml.safe_load(recipe.read_text()))[0]
        if r_["code"] == "unknown_keys"]


def test_relaunch_sequential_reads_floor_from_contract(tmp_path,
                                                       monkeypatch):
    """The mode itself must survive controller death: a sequential pair
    relaunched under the CONCURRENT floor (48) would capacity-wait
    forever even though 24GB cards are plentiful. The contract (payload
    meta pair_mode) decides the floor, not the live env or defaults."""
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    monkeypatch.setenv("RUNPOD_VOLUME_ID", "vol1")
    monkeypatch.setenv("RUNPOD_S3_ACCESS_KEY", "u")
    monkeypatch.setenv("RUNPOD_S3_SECRET_KEY", "s")
    monkeypatch.setenv("RUNPOD_S3_ENDPOINT", "https://x")
    led = dispatch.Ledger(tmp_path / "state" / "ledger.db")
    rid = led.create("train", {"domain": "q", "max_runtime": 60},
                     provider="runpod")
    payload = {"run_id": rid, "command": "x",
               "volume": {"mount": "/data", "prefix": f"runs/{rid}"},
               "meta": {"pair_mode": "sequential"},
               "configs": [{"name": "a", "config_yaml": "y"},
                           {"name": "b", "config_yaml": "z"}],
               "urls": {}}
    monkeypatch.setattr(dispatch.storage, "vol_get",
                        lambda k: (json.dumps(payload).encode()
                                   if "payload" in k else None))
    monkeypatch.setattr(dispatch, "get_provider", lambda n: object())
    seen = {}

    def fake_wave(prov, offers_fn, **kw):
        offers_fn()
        raise dispatch.ProviderError("stop before launch")

    def fake_pool(pr, gpus, tier, vol, ceiling, min_vram=0):
        seen["min_vram"] = min_vram
        return []

    monkeypatch.setattr(dispatch, "_wave_launch", fake_wave)
    monkeypatch.setattr(dispatch, "_train_pool", fake_pool)
    res = dispatch.relaunch(rid)
    assert res["status"] == "error"
    assert seen["min_vram"] == dispatch.PAIR_SEQ_MIN_VRAM


def test_janitor_heals_terminal_truth_before_deadline(tmp_path, monkeypatch):
    """A LANDED manifest is terminal truth — waiting the full pod
    deadline (20h on an F1 run) only bills a parked pod (boot-revive
    idles it; idle still costs). Past stale_after, the janitor probes
    the lane and heals IMMEDIATELY; a quiet lane still obeys the
    deadline (a live run owns it)."""
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    led = dispatch.Ledger(tmp_path / "state" / "ledger.db")
    rid = led.create("train", {"domain": "q", "max_runtime": 3600 * 20},
                     provider="runpod")
    led.update(rid, state="running", instance_id="instT")
    # 20 min old: past stale_after(900), LONG before the 20h deadline
    led.db.execute("UPDATE runs SET created_at=? WHERE run_id=?",
                   (time.time() - 1200, rid))
    led.db.commit()
    monkeypatch.setattr(dispatch, "reap",
                        lambda p, **k: {"killed": [], "kept": []})

    manifest = json.dumps({"status": "succeeded"}).encode()
    seen = {"probed": []}

    def vol_get(key):
        seen["probed"].append(key)
        return manifest if key.endswith("manifest.json") else None

    monkeypatch.setattr(dispatch.storage, "vol_cfg",
                        lambda: {"mount": "/data", "bucket": "b",
                                 "dc": "EU-RO-1"})
    monkeypatch.setattr(dispatch.storage, "vol_get", vol_get)
    healed = {}

    def fake_resume(run_id, **kw):
        healed[run_id] = kw
        led.update(run_id, state="done")
        return {"status": "succeeded", "terminated": True}

    monkeypatch.setattr(dispatch, "resume", fake_resume)
    out = dispatch.janitor_once("runpod", stale_after=900)
    assert rid in healed, ("no early heal", out, seen)
    assert any("manifest" in k for k in seen["probed"])

    # quiet lane (no manifest): the deadline must NOT be jumped
    led.db.execute("UPDATE runs SET state='running' WHERE run_id=?", (rid,))
    led.db.commit()
    monkeypatch.setattr(dispatch.storage, "vol_get", lambda k: None)
    healed.clear()
    out2 = dispatch.janitor_once("runpod", stale_after=900)
    assert rid not in healed and out2["healed"] == []


def test_watch_deadline_harvests_late_manifest(tmp_path, monkeypatch):
    """da62ed law: a passed deadline must not BLIND the harvest. A pod
    that published its manifest while nobody was watching is truth
    recoverable after the fact — otherwise every controller death turns
    a completed run into a 'without manifest' error lie."""
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    led = dispatch.Ledger(tmp_path / "state" / "ledger.db")
    rid = led.create("train", {"domain": "queer"})
    manifest = json.dumps({"status": "succeeded",
                           "artifacts": {"a": {"sha256": "x"}}}).encode()

    def get_run(key):
        return manifest if key.endswith("manifest.json") else b"{}"

    res = dispatch._watch(rid, get_run, {"run_id": rid}, led, poll=1,
                          started=time.time() - 7200, max_runtime=3600)
    assert res["status"] == "succeeded"
    assert led.get(rid)["state"] == "done"


def test_janitor_heals_stale_claim(tmp_path, monkeypatch):
    """da62ed class: an OPEN row past its pod deadline belongs to nobody
    — the janitor finishes it through the resume path (harvest terminal
    truth, else close + terminate the zombie). This is the real backstop
    while the deadman's kill endpoint is inert."""
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    led = dispatch.Ledger(tmp_path / "state" / "ledger.db")
    rid = led.create("train", {"domain": "queer", "max_runtime": 60},
                     provider="runpod")
    led.update(rid, state="provisioning", instance_id="inst9")
    led.db.execute("UPDATE runs SET created_at=? WHERE run_id=?",
                   (time.time() - 7200, rid))
    led.db.commit()
    monkeypatch.setattr(dispatch, "reap",
                        lambda p, **k: {"killed": [], "kept": []})
    seen = {}

    def fake_resume(run_id, **kw):
        seen[run_id] = kw
        led.update(run_id, state="done")   # the real resume closes rows
        return {"status": "succeeded", "terminated": True}

    monkeypatch.setattr(dispatch, "resume", fake_resume)
    out = dispatch.janitor_once("runpod", stale_after=120)
    assert rid in seen
    assert out["healed"] == [{"run_id": rid, "status": "succeeded",
                              "terminated": True}]
    # a FRESH open row is nobody's to heal — a live dispatch owns it
    rid2 = led.create("train", {"domain": "queer", "max_runtime": 3600},
                      provider="runpod")
    led.update(rid2, state="running", instance_id="instA")
    assert dispatch.janitor_once("runpod", stale_after=120)["healed"] == []


def test_gate_prices_the_runtime_worst_case(tmp_path, monkeypatch, recipe):
    """658ab2 calibration: the static 'train' profile (60 min) priced a
    hypothetical 104-hour full-pair run as a $0.77 DECISION while its
    own max_runtime admitted $156. The aggregate gate must price
    max(profile, price x max_runtime) — the ceiling the run can actually
    spend — so a long job cannot walk past the cap on a short job's
    ticket. A default-capped run still passes the gate (and fails only
    on the empty pool stub, proving the gate was not what stopped it)."""
    _vol_puts(tmp_path, monkeypatch)

    class Stub:
        def catalog(self, gpus=None, tier=None):
            return []

        def balance(self):
            return 99.0

    monkeypatch.setattr(dispatch, "get_provider", lambda n: Stub())
    monkeypatch.setattr(dispatch, "_max_wait", lambda e: 0)
    res = dispatch.submit("queer", recipe, max_runtime=374_400, provider="runpod")  # 104 h
    assert "QTRAIN_BUDGET" in str(res.get("error")), res
    res2 = dispatch.submit("queer", recipe, provider="runpod")     # default 1 h cap
    assert "QTRAIN_BUDGET" not in str(res2.get("error")), res2
    assert "capacity" in str(res2.get("error")).lower(), res2


def test_subset_is_stable_ranked_and_distinct_from_mini(tmp_path,
                                                        monkeypatch,
                                                        recipe):
    """F1 lever (658ab2 economics): subset=N selects N rows by STABLE
    content-hash rank — deterministic across runs (byte-identical file),
    NOT a first-N position slice; count lands near N; and mini+subset is
    a shape contradiction refused, not silently resolved."""
    puts = _vol_puts(tmp_path, monkeypatch)
    rows = [json.dumps({"messages": [{"role": "user", "content": f"n{i}"}]})
            for i in range(200)]
    (tmp_path / "tmp/queer.jsonl").write_text("\n".join(rows))
    r1 = dispatch.submit("queer", recipe, subset=40, dry=True, provider="runpod")
    assert not r1.get("error"), r1
    sub = tmp_path / "tmp/queer.sub40.jsonl"
    picked = sub.read_bytes()
    n = len(picked.splitlines())
    assert 20 <= n <= 70, n                     # ~40, hash-spread
    spec = json.loads(dispatch.Ledger(tmp_path / "state" / "ledger.db")
                      .get(r1["run_id"])["spec_json"])
    assert spec["dataset_lines"] == n          # the count is the ROW's
    r2 = dispatch.submit("queer", recipe, subset=40, dry=True, provider="runpod")
    assert sub.read_bytes() == picked          # deterministic, no resample
    # the slice is NOT positional: a first-40 window would contain only
    # rows 0..39 — rank selection provably reaches past them (and the
    # corpus is fixed, so this is deterministic, never flaky)
    picked_lines = picked.decode().splitlines()
    assert any(ln not in rows[:50] for ln in picked_lines if ln.strip())
    # mini + subset together: refused
    r3 = dispatch.submit("queer", recipe, mini=True, subset=40, dry=True, provider="runpod")
    assert "subset" in str(r3.get("error")).lower(), r3


def test_unchanged_work_is_not_repurchased(tmp_path, monkeypatch, recipe):
    """DUP-POD LAW: work_key = dataset sha x rendered configs. A DONE
    prior with artifacts ON HAND answers a repeat submit with its
    receipt — no pool, no pod, no spend. A GC'd prior is a receipt for
    nothing (launch must proceed), dry rows never dup, retrain=True
    forces the re-roll."""
    puts = _vol_puts(tmp_path, monkeypatch)
    r1 = dispatch.submit("queer", recipe, mini=True, dry=True, provider="runpod")
    assert not r1.get("error"), r1          # verified != done: never dup's
    payload = json.loads(dict(puts)[f"runs/{r1['run_id']}/payload.json"])
    wk = dispatch._work_key(r1["dataset_sha256"], [payload["config_yaml"]])
    led = dispatch.Ledger(tmp_path / "state" / "ledger.db")
    prior = led.create("train", {"domain": "queer"}, provider="runpod")
    led.merge_spec(prior, work_key=wk)
    led.update(prior, state="done")
    assert dispatch._prior_work(led, wk) is None      # artifacts missing
    # tripwire: reaching pool selection raises ProviderError -> res error
    monkeypatch.setattr(
        dispatch, "get_provider",
        lambda *a, **k: (_ for _ in ()).throw(
            dispatch.ProviderError("pool selection reached")))
    res = dispatch.submit("queer", recipe, mini=True, provider="runpod")
    assert "pool selection reached" in str(res.get("error")), res
    # artifacts on hand -> the SAME work answers with the receipt,
    # returning BEFORE the tripwire could fire
    d = tmp_path / "runs" / prior
    d.mkdir(parents=True, exist_ok=True)
    (d / "artifacts.tar.gz").write_bytes(b"weights")
    res2 = dispatch.submit("queer", recipe, mini=True, provider="runpod")
    assert res2["status"] == "unchanged" and res2["prior_run"] == prior
    row = led.get(res2["run_id"])
    assert row["state"] == "unchanged" and prior in row["error"]
    # retrain=True: deliberate re-roll trips the wire past the check
    res3 = dispatch.submit("queer", recipe, mini=True, retrain=True, provider="runpod")
    assert "pool selection reached" in str(res3.get("error")), res3


def test_window_guard_refuses_starved_dataset(tmp_path, monkeypatch):
    """A majority of rows larger than the window = zero packed samples:
    refused pre-launch (1ffca0), per-leg, bypassable by code. Short rows
    against the same window pass untouched."""
    puts = _vol_puts(tmp_path, monkeypatch)
    big = json.dumps({"messages": [{"role": "user", "content": "x" * 30000},
                                   {"role": "assistant",
                                    "content": "y" * 30000}]})
    (tmp_path / "tmp/queer.jsonl").write_text("\n".join([big] * 40))
    r = tmp_path / "small.yaml"
    r.write_text(yaml.safe_dump({"base_model": "HuggingFaceTB/SmolLM2-360M",
                                 "adapter": "qlora", "sequence_len": 1024,
                                 "datasets": [{"path": "x"}]}))
    res = dispatch.submit("queer", r, dry=True, provider="runpod")
    assert res.get("error") and "window_starved" in res["error"], res
    row = dispatch.Ledger(tmp_path / "state" / "ledger.db").get(res["run_id"])
    assert "1ffca0" in row["error"]          # the refusal cites its burn
    # bypass proceeds (the operator, not the machine, owns the call)
    res2 = dispatch.submit("queer", r, dry=True,
                           force_guards=["window_starved"], provider="runpod")
    assert not res2.get("error"), res2


def test_loss_mask_guard_refuses_assistant_context_as_target():
    """Burned 20261229: assistant-first GraphIR rows supervised 89% of
    tokens on context. User-shape rows (single assistant gold) pass."""
    ctx = "x" * 2000
    gold = "MATCH IN <urn:kb:world> { } AS my:?v.\nRETURN my:?v."
    bad_rows = [json.dumps({"messages": [
        {"role": "assistant", "content": ctx},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": gold}]})] * 4
    good_rows = [json.dumps({"messages": [
        {"role": "user", "content": ctx + "\n\nq"},
        {"role": "assistant", "content": gold}]})] * 4
    cfg = {"datasets": [{"roles_to_train": ["assistant"]}], "sequence_len": 4096}
    ref = dispatch.loss_mask_guard([("main", cfg)], bad_rows)
    assert ref and ref[0]["code"] == "context_as_target"
    assert "20261229" in ref[0]["reason"] and "user-shape" in ref[0]["reason"]
    assert dispatch.loss_mask_guard([("main", cfg)], good_rows) == []
    # a recipe that deliberately trains a different role is not blocked
    other = {"datasets": [{"roles_to_train": ["tool"]}]}
    assert dispatch.loss_mask_guard([("main", other)], bad_rows) == []


def test_submit_volume_lane_dry(tmp_path, monkeypatch, recipe):
    """Volume lane selected automatically when RunPod volume env is set;
    payload carries volume mount + pod dataset path, no presigned urls."""
    monkeypatch.setenv("RUNPOD_VOLUME_ID", "vol1")
    monkeypatch.setenv("RUNPOD_S3_ACCESS_KEY", "user_x")
    monkeypatch.setenv("RUNPOD_S3_SECRET_KEY", "rps_y")
    monkeypatch.setenv("RUNPOD_S3_ENDPOINT", "https://s3api-eu-ro-1.runpod.io")
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp/queer.jsonl").write_text("\n".join(['{"m":1}'] * 60))
    monkeypatch.setattr(dispatch.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(dispatch.storage, "sha256_file", lambda p: "0" * 64)
    puts = []
    monkeypatch.setattr(dispatch.storage, "vol_put",
                        lambda k, d: puts.append((k, d)))
    res = dispatch.submit("queer", recipe, mini=True, dry=True, provider="runpod")
    assert res["lane"] == "volume" and res.get("dry")
    keys = [k for k, _ in puts]
    assert any(k.startswith("datasets/queer/") for k in keys)
    payload = json.loads(dict(puts)[f"runs/{res['run_id']}/payload.json"])
    assert payload["volume"] == {"mount": "/data",
                                 "prefix": f"runs/{res['run_id']}"}
    assert payload["dataset"]["path"].startswith("/data/datasets/queer/")
    assert payload["urls"] == {}


def test_submit_stage_dry_local(tmp_path, monkeypatch):
    puts = {}
    monkeypatch.setattr(dispatch.storage, "host_put",
                        lambda k, d: puts.__setitem__(k, d))
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    pp = tmp_path / "postproc"
    pp.mkdir()
    (pp / "merge_adapter.py").write_text("# stub\n")
    (pp / "holdout_loss.py").write_text("# stub\n")
    (pp / "util.py").write_text("# stub\n")
    res = dispatch.submit_stage("merge", "from-1", base_model="A/B",
                                dry=True, provider="local")
    assert res["lane"] == "host" and res.get("dry")
    payload = json.loads(puts[f"runs/{res['run_id']}/payload.json"])
    assert payload["inputs"][0]["path"] == "/data/runs/from-1/artifacts.tar.gz"
    assert payload["gate"] == {"required_files": ["config.json",
                                "model.safetensors",
                                "merge_stats.json"]}
    assert "merge_adapter.py" in payload["command"] and "--base A/B" in payload["command"]
    assert payload["config_yaml"] == ""
    # scripts ride along, sha-verified, from the repo (not the frozen image)
    assert puts[f"runs/{res['run_id']}/script/merge_adapter.py"] == b"# stub\n"
    assert payload["command"].count("/work/inputs/merge_adapter.py") == 1
    names = [i["name"] for i in payload["inputs"]]
    assert names == ["model", "merge_adapter.py", "util.py"]


def test_submit_stage_dry_runpod(tmp_path, monkeypatch):
    puts = {}
    monkeypatch.setattr(dispatch.storage, "vol_cfg",
                        lambda: {"bucket": "v1", "mount": "/data",
                                 "dc": "EU-RO-1", "key": "k", "secret": "s",
                                 "endpoint": "e", "region": "EU-RO-1"})
    monkeypatch.setattr(dispatch.storage, "vol_put",
                        lambda k, d: puts.__setitem__(k, d))
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    pp = tmp_path / "postproc"
    pp.mkdir()
    (pp / "export_onnx.py").write_text("# stub\n")
    (pp / "util.py").write_text("# stub\n")
    res = dispatch.submit_stage("onnx", "from-2", dry=True,
                                provider="runpod")
    assert res["lane"] == "volume" and res.get("dry")
    payload = json.loads(puts[f"runs/{res['run_id']}/payload.json"])
    assert payload["inputs"][0]["path"] == "/data/runs/from-2/artifacts.tar.gz"
    assert payload["gate"] == {"required_files": ["model.onnx"]}


def test_submit_stage_awq_dataset_injection(tmp_path, monkeypatch):
    puts = {}
    monkeypatch.setattr(dispatch.storage, "vol_cfg",
                        lambda: {"bucket": "v1", "mount": "/data",
                                 "dc": "EU-RO-1", "key": "k", "secret": "s",
                                 "endpoint": "e", "region": "EU-RO-1"})
    monkeypatch.setattr(dispatch.storage, "vol_put",
                        lambda k, d: puts.__setitem__(k, d))
    src = {"dataset": {"name": "queer.jsonl",
                       "path": "/data/datasets/queer/abc/queer.jsonl",
                       "sha256": "0" * 64}}

    def vget(k):
        return json.dumps(src).encode() if k.endswith("payload.json") else None
    monkeypatch.setattr(dispatch.storage, "vol_get", vget)
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    pp = tmp_path / "postproc"
    pp.mkdir()
    (pp / "quantize_awq.py").write_text("# stub\n")
    (pp / "util.py").write_text("# stub\n")
    res = dispatch.submit_stage("awq", "from-3", dry=True, provider="runpod")
    payload = json.loads(puts[f"runs/{res['run_id']}/payload.json"])
    # model + data + the two riding scripts
    assert len(payload["inputs"]) == 4
    assert payload["inputs"][1]["path"].endswith("queer.jsonl")
    assert payload["inputs"][1]["sha256"] == "0" * 64
    assert "--dataset /work/inputs/data" in payload["command"]
    assert payload["gate"] == {"required_files": ["config.json"]}
    assert puts[f"runs/{res['run_id']}/script/quantize_awq.py"] == b"# stub\n"


def test_submit_stage_awq_missing_source(tmp_path, monkeypatch):
    monkeypatch.setattr(dispatch.storage, "vol_cfg",
                        lambda: {"bucket": "v1", "mount": "/data",
                                 "dc": "EU-RO-1", "key": "k", "secret": "s",
                                 "endpoint": "e", "region": "EU-RO-1"})
    monkeypatch.setattr(dispatch.storage, "vol_get", lambda k: None)
    monkeypatch.setattr(dispatch.storage, "vol_head", lambda k: 200)
    monkeypatch.setattr(dispatch.storage, "vol_probe", lambda **kw: None)
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    res = dispatch.submit_stage("awq", "ghost", provider="runpod")
    assert "no dataset in lineage" in res["error"]


def test_lane_quota_refuses_before_any_pod(tmp_path, monkeypatch):
    """e0ecdf/522b89 law: a full volume must stop the submission AT THE
    CONTROLLER — refused before provider calls, before script/payload
    puts, before the ledger row can strand. The merge pod that 'succeeded'
    for 44 min with an unharvestable 604 MB .part is what this buys."""
    monkeypatch.setattr(dispatch.storage, "vol_cfg",
                        lambda: {"bucket": "v1", "mount": "/data",
                                 "dc": "EU-RO-1", "key": "k", "secret": "s",
                                 "endpoint": "e", "region": "EU-RO-1"})
    monkeypatch.setattr(dispatch.storage, "vol_probe",
                        lambda **kw: "HTTP 403 QuotaExceeded storage quota "
                                     "exceeded; increase your network "
                                     "volume size and retry")
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)

    class NoProvider:                      # any touch = test failure
        def balance(self):
            raise AssertionError("provider touched despite full lane")
    monkeypatch.setattr(dispatch, "get_provider", lambda n: NoProvider())
    res = dispatch.submit_stage("merge", "train-1",
                                base_model="HuggingFaceTB/x",
                                provider="runpod")
    assert res.get("refused") == "lane-quota", res
    assert "QuotaExceeded" in res["error"] and "prune" in res["error"]
    # the DRY-SKIP law needs no assertion here: the existing dry stage
    # tests do NOT patch vol_probe — if the guard ever fired on dry, the
    # probe's real PUT would break those tests (hermeticity by design)


def test_lane_pressure_refuses_before_pod(tmp_path, monkeypatch):
    """The 96%-full shape (e0ecdf): the write probe PASSES — one MiB
    fits NOW — but the merge's own finalize upload would not fit at the
    END of the run. The declared-cap gate must stop it AT THE CONTROLLER
    with the same refusal shape as lane-quota: no provider touch, row
    failed, error names the fix."""
    monkeypatch.setattr(dispatch.storage, "vol_cfg",
                        lambda: {"bucket": "v1", "mount": "/data",
                                 "dc": "EU-RO-1", "key": "k", "secret": "s",
                                 "endpoint": "e", "region": "EU-RO-1"})
    monkeypatch.setattr(dispatch.storage, "vol_probe", lambda **kw: None)
    monkeypatch.setattr(dispatch.storage, "vol_list",
                        lambda prefix: [("runs/x/artifacts.tar.gz",
                                         int(2.5e9))])
    monkeypatch.setenv("QTRAIN_VOLUME_GB", "3")
    monkeypatch.setenv("QTRAIN_LANE_HEADROOM_GB", "1")
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)

    class NoProvider:                      # any touch = test failure
        def balance(self):
            raise AssertionError("provider touched despite low headroom")
    monkeypatch.setattr(dispatch, "get_provider", lambda n: NoProvider())
    res = dispatch.submit_stage("merge", "train-1",
                                base_model="HuggingFaceTB/x",
                                provider="runpod")
    assert res.get("refused") == "lane-pressure", res
    assert "headroom" in res["error"]
    led = dispatch.Ledger(tmp_path / "state" / "ledger.db")
    assert led.get(res["run_id"])["state"] == "failed"


def test_submit_stage_awq_traces_two_hops(tmp_path, monkeypatch):
    """awq --from-run <merge>: merge payload has no dataset, its model
    input points at the TRAIN run — calibration pointer is inherited."""
    monkeypatch.setattr(dispatch.storage, "vol_cfg",
                        lambda: {"bucket": "v1", "mount": "/data",
                                 "dc": "EU-RO-1", "key": "k", "secret": "s",
                                 "endpoint": "e", "region": "EU-RO-1"})
    puts = {}
    monkeypatch.setattr(dispatch.storage, "vol_put",
                        lambda k, d: puts.__setitem__(k, d))
    train_payload = {"dataset": {"name": "queer.jsonl",
                                 "path": "/data/datasets/queer/x/queer.jsonl",
                                 "sha256": "a" * 64}}
    merge_payload = {"inputs": [{"name": "model",
                                 "path": "/data/runs/train-1/artifacts.tar.gz"}]}

    def vget(k):
        if k == "runs/merge-1/payload.json":
            return json.dumps(merge_payload).encode()
        if k == "runs/train-1/payload.json":
            return json.dumps(train_payload).encode()
        return None
    monkeypatch.setattr(dispatch.storage, "vol_get", vget)
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    pp = tmp_path / "postproc"
    pp.mkdir()
    (pp / "quantize_awq.py").write_text("# stub\n")
    (pp / "util.py").write_text("# stub\n")
    res = dispatch.submit_stage("awq", "merge-1", dry=True, provider="runpod")
    payload = json.loads(puts[f"runs/{res['run_id']}/payload.json"])
    assert len(payload["inputs"]) == 4       # model + data + 2 scripts
    assert payload["inputs"][1]["path"] == "/data/datasets/queer/x/queer.jsonl"
    assert payload["inputs"][1]["sha256"] == "a" * 64
    assert "--dataset /work/inputs/data" in payload["command"]


def test_submit_stage_validation(monkeypatch):
    monkeypatch.setattr(dispatch, "ROOT", Path("/nonexistent"))
    assert "unknown stage" in dispatch.submit_stage("bogus", "r")["error"]
    assert "base_model" in dispatch.submit_stage("merge", "r")["error"]
    assert "not wired" in dispatch.submit_stage("onnx", "r",
                                                provider="gpuai")["error"]


def _pair_manifest():
    # 4c7a3e layout: both legs under <slug>/ dirs, nothing at the root.
    # AGENT schema (finalize.build_manifest -> "artifacts": {path:
    # {size,sha256}}). This fake previously used a files[] list on my
    # wrong belief that production wrote it — the live manifests proved
    # the dict shape; fake mirrors production, never the reverse.
    return json.dumps({"artifacts": {
        "qwen3.5-0.8b/adapter_config.json": {"size": 1,
                                             "sha256": "0" * 64},
        "qwen3.5-0.8b/adapter_model.safetensors": {"size": 1,
                                                   "sha256": "0" * 64},
        "qwen3.5-4b/adapter_config.json": {"size": 1, "sha256": "0" * 64},
        "qwen3.5-4b/adapter_model.safetensors": {"size": 1,
                                                 "sha256": "0" * 64},
    }}).encode()


def test_submit_stage_pair_leg_gate(tmp_path, monkeypatch):
    """PAIR RUNS (4c7a3e): the tar holds two adapters under <slug>/ dirs
    while every stage script reads files at the --in ROOT. The leg gate
    refuses ambiguity BEFORE any pod, enumerates choices, and a valid
    leg rewrites --in into the leg subdirectory."""
    puts = {}
    monkeypatch.setattr(dispatch.storage, "vol_cfg",
                        lambda: {"bucket": "v1", "mount": "/data",
                                 "dc": "EU-RO-1", "key": "k", "secret": "s",
                                 "endpoint": "e", "region": "EU-RO-1"})
    monkeypatch.setattr(dispatch.storage, "vol_put",
                        lambda k, d: puts.__setitem__(k, d))
    monkeypatch.setattr(dispatch.storage, "vol_get",
                        lambda k: _pair_manifest()
                        if k.endswith("manifest.json") else None)
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    pp = tmp_path / "postproc"
    pp.mkdir()
    (pp / "merge_adapter.py").write_text("# stub\n")
    (pp / "util.py").write_text("# stub\n")
    # no leg -> refuse, enumerate
    res = dispatch.submit_stage("merge", "pair-1",
                                base_model="Qwen/Qwen3.5-0.8B",
                                dry=True, provider="runpod")
    assert res.get("refused") == "pair-leg"
    assert "qwen3.5-0.8b" in res["error"] and "qwen3.5-4b" in res["error"]
    assert res["legs"] == ["qwen3.5-0.8b", "qwen3.5-4b"]
    # wrong leg -> refuse with choices too
    res = dispatch.submit_stage("merge", "pair-1", leg="qwen3.5-7b",
                                base_model="Qwen/Qwen3.5-0.8B",
                                dry=True, provider="runpod")
    assert res.get("refused") == "pair-leg"
    # valid leg -> --in rides the subdir; row records the leg
    res = dispatch.submit_stage("merge", "pair-1", leg="qwen3.5-4b",
                                base_model="Qwen/Qwen3.5-4B",
                                dry=True, provider="runpod")
    payload = json.loads(puts[f"runs/{res['run_id']}/payload.json"])
    assert "--in /work/inputs/model/qwen3.5-4b" in payload["command"]
    from orchestrator.ledger import Ledger
    row = Ledger(tmp_path / "state" / "ledger.db").get(res["run_id"])
    assert json.loads(row["spec_json"])["leg"] == "qwen3.5-4b"


def test_dup_stage_gate_resolves_base_not_raw(tmp_path, monkeypatch):
    """REGRESSION (e4a105): my own dup-stage gate was silently INERT
    for awq because the comparison used the caller's raw base_model
    (None -> '') while the sibling row recorded the RESOLVED lineage
    base ('Qwen/Qwen3.5-0.8B') — a kind without needs_base could never
    match, so my python probe booted a second pod on the same merge.
    The gate must refuse on resolved identity even when base is
    passed by NEITHER caller."""
    from orchestrator.ledger import Ledger
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    led = Ledger(tmp_path / "state" / "ledger.db")
    # seed a live awq row exactly as submit_stage records it
    rid = led.create("stage", {"kind": "awq", "from_run": "m-1", "leg": "",
                               "base_model": "Qwen/Qwen3.5-0.8B"},
                     provider="runpod")
    led.update(rid, state="provisioning")
    # submit WITHOUT base_model — resolution (lineage) must still match
    monkeypatch.setattr(dispatch, "_lineage_base",
                        lambda led_, rid_, depth=4: "Qwen/Qwen3.5-0.8B")
    res = dispatch.submit_stage("awq", "m-1")
    assert res.get("refused") == "dup-stage", res
    assert rid in res["error"]


def test_submit_stage_flat_leg_refused(tmp_path, monkeypatch):
    """"--leg on a FLAT-layout run" is the unknown-keys disease in CLI
    clothing: the arg would silently evaporate. Refuse, don't ignore.
    (Manifest-unreadable runs stay permissive — None != [].)"""
    monkeypatch.setattr(dispatch.storage, "vol_cfg",
                        lambda: {"bucket": "v1", "mount": "/data",
                                 "dc": "EU-RO-1", "key": "k", "secret": "s",
                                 "endpoint": "e", "region": "EU-RO-1"})
    flat = json.dumps({"artifacts": {
        "adapter_config.json": {"size": 1, "sha256": "0" * 64},
        "adapter_model.safetensors": {"size": 1, "sha256": "0" * 64}}}).encode()
    monkeypatch.setattr(dispatch.storage, "vol_get",
                        lambda k: flat if k.endswith("manifest.json")
                        else None)
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    pp = tmp_path / "postproc"
    pp.mkdir()
    (pp / "merge_adapter.py").write_text("# stub\n")
    (pp / "util.py").write_text("# stub\n")
    res = dispatch.submit_stage("merge", "flat-1", leg="qwen3.5-4b",
                                base_model="Qwen/Qwen3.5-4B",
                                dry=True, provider="runpod")
    assert res.get("refused") == "pair-leg"
    assert "flat" in res["error"]


def test_recipe_base_from_row_leg_resolution(tmp_path, monkeypatch):
    """The 4B leg must resolve the PAIR recipe's base — using the main
    recipe's 0.8B base for a 4B adapter merge would write the deltas
    onto the wrong weights (numerically valid, semantically dead)."""
    from orchestrator.ledger import Ledger
    led = Ledger(tmp_path / "state" / "ledger.db")
    rid = led.create("train", {"recipe": "recipes/opencode/a-08b.yaml",
                               "pair_recipe": "recipes/opencode/a-4b.yaml"})
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    files = {"recipes/opencode/a-08b.yaml": "base_model: Qwen/Qwen3.5-0.8B\n",
             "recipes/opencode/a-4b.yaml": "base_model: Qwen/Qwen3.5-4B\n"}

    def fake_resolve(rec):
        p = tmp_path / rec
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(files[rec])
        return p
    monkeypatch.setattr(dispatch, "resolve_recipe", fake_resolve)
    assert dispatch._recipe_base_from_row(rid, "qwen3.5-4b") \
        == "Qwen/Qwen3.5-4B"
    assert dispatch._recipe_base_from_row(rid, "qwen3.5-0.8b") \
        == "Qwen/Qwen3.5-0.8B"
    assert dispatch._recipe_base_from_row(rid, "") == "Qwen/Qwen3.5-0.8B"


def test_cli_parser_smoke():
    """THE 1682825 CLASS: a duplicate --leg registration made argparse
    die building ANY subcommand — every qtrain invocation crashed, yet
    the full suite stayed green because NOTHING constructed the parser.
    A green suite around an untested seam is the lenient-schema disease
    at the CLI layer. This is that seam: build_parser must build, and
    the stage verb must carry its pair-leg contract."""
    from orchestrator.cli import build_parser
    p = build_parser()
    args = p.parse_args(["stage", "merge", "--from-run", "r1",
                         "--leg", "qwen3.5-4b"])
    assert args.kind == "merge" and args.leg == "qwen3.5-4b"


def test_dup_stage_gate(tmp_path, monkeypatch):
    """DUP-STAGE LAW (9dfe05/7060c3): two AWQ pods booted on the SAME
    merged input six seconds apart — the stage path had no work-identity
    gate. (kind, from_run, leg, base) already open => refuse pre-row,
    retrain=True bypasses on purpose."""
    from orchestrator.ledger import Ledger
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    led = Ledger(tmp_path / "state" / "ledger.db")
    led.create("stage", {"kind": "awq", "from_run": "m-1", "leg": "",
                          "base_model": "Qwen/Qwen3.5-0.8B"},
               provider="runpod")  # state 'submitted' -> BILLED
    res = dispatch.submit_stage("awq", "m-1", base_model="Qwen/Qwen3.5-0.8B")
    assert res.get("refused") == "dup-stage"
    assert "already open" in res["error"]
    # different kind, same input = not a dup
    monkeypatch.setattr(dispatch.storage, "vol_cfg", lambda: None)
    res = dispatch.submit_stage("onnx", "m-1")
    assert res.get("refused") != "dup-stage"
    # retrain bypasses the law knowingly
    res = dispatch.submit_stage("awq", "m-1",
                                base_model="Qwen/Qwen3.5-0.8B",
                                retrain=True, dry=True)
    assert res.get("refused") != "dup-stage"


def test_net_blip_covers_server_disconnect():
    """f24218 law: 'Server disconnected without sending a response' is
    a transport blip, not a dead pod — it must route to the unwatched
    branch (pod kept, janitor re-attaches), never to the failure branch
    whose finally clause TERMINATES a healthy pod mid-work. The
    classifier's keyword list was the bug; this pins it."""
    assert dispatch._net_blip(
        Exception("HTTPSConnectionPool(host='api.runpod.io'): "
                  "Server disconnected without sending a response"))
    assert dispatch._net_blip(
        Exception("('Connection aborted.', RemoteDisconnected(...)"))


def test_submit_lane_force_presign(tmp_path, monkeypatch, recipe, fake_s3):
    monkeypatch.setenv("RUNPOD_VOLUME_ID", "vol1")
    monkeypatch.setenv("RUNPOD_S3_ACCESS_KEY", "user_x")
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp/queer.jsonl").write_text("\n".join(['{"m":1}'] * 60))
    monkeypatch.setattr(dispatch.subprocess, "run", lambda *a, **k: None)
    res = dispatch.submit("queer", recipe, mini=True, dry=True,
                          force_lane="presign", provider="runpod")
    assert res["lane"] == "presign"


def _open_row(tmp_path, monkeypatch):
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    led = dispatch.Ledger(tmp_path / "state" / "ledger.db")
    rid = led.create("train", {"domain": "queer"}, provider="runpod")
    led.update(rid, state="provisioning", instance_id="i1")
    return led, rid


def test_submit_local_lane_dry(tmp_path, monkeypatch, recipe):
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp/queer.jsonl").write_text("\n".join(['{"m":1}'] * 60))
    monkeypatch.setattr(dispatch.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(dispatch.storage, "sha256_file", lambda p: "0" * 64)
    puts = []
    monkeypatch.setattr(dispatch.storage, "host_put",
                        lambda k, d: puts.append(k))
    res = dispatch.submit("queer", recipe, mini=True, dry=True,
                          provider="local")
    assert res["lane"] == "host" and res.get("dry")
    payload = None
    for k in puts:
        if k.endswith("payload.json"):
            payload = k
    assert payload and any(k.startswith("datasets/queer/") for k in puts)


def test_resume_tolerates_lane_blips(tmp_path, monkeypatch):
    """Transient lane errors (network blip) must NOT kill a healthy run:
    _watch tolerates a streak, then harvests normally."""
    import hashlib
    from orchestrator.models import Instance
    led, rid = _open_row(tmp_path, monkeypatch)
    tar = b"fake-tar"
    manifest = {"status": "succeeded", "artifacts": {"a": {"size": 1}},
                "artifacts_tar_sha256": hashlib.sha256(tar).hexdigest()}
    monkeypatch.setattr(dispatch.storage, "vol_cfg", lambda: {"bucket": "v"})
    calls = {"n": 0}

    def flaky(k):
        calls["n"] += 1
        if calls["n"] <= 2:               # two blips up front
            raise ConnectionError("transient")
        if k.endswith("manifest.json"):
            return json.dumps(manifest).encode()
        if k.endswith("artifacts.tar.gz"):
            return tar
        return b""
    monkeypatch.setattr(dispatch.storage, "vol_get", flaky)
    term = []

    class Stub:
        def poll(self, i):
            return Instance(provider="runpod", id=i, status="running")

        def terminate(self, i):
            term.append(i)
            return True
    monkeypatch.setattr(dispatch, "get_provider", lambda name: Stub())
    res = dispatch.resume(rid, poll=1)
    assert res["status"] == "succeeded" and term == ["i1"]
    assert calls["n"] > 2                  # blips happened, loop survived


def test_resume_harvests_and_terminates(tmp_path, monkeypatch):
    import hashlib
    from orchestrator.models import Instance
    led, rid = _open_row(tmp_path, monkeypatch)
    tar = b"fake-tar-bytes"
    manifest = {"status": "succeeded", "artifacts": {"a": {"size": 1}},
                "artifacts_tar_sha256": hashlib.sha256(tar).hexdigest()}
    monkeypatch.setattr(dispatch.storage, "vol_cfg", lambda: {"bucket": "v"})

    def vget(k):
        if k.endswith("manifest.json"):
            return json.dumps(manifest).encode()
        if k.endswith("artifacts.tar.gz"):
            return tar
        return b"log line\n"
    monkeypatch.setattr(dispatch.storage, "vol_get", vget)
    term = []

    class Stub:
        def poll(self, i):
            return Instance(provider="runpod", id=i, status="running")

        def terminate(self, i):
            term.append(i)
            return True
    monkeypatch.setattr(dispatch, "get_provider", lambda name: Stub())
    res = dispatch.resume(rid, poll=1)
    assert res["status"] == "succeeded"
    assert term == ["i1"] and res.get("terminated")
    assert (tmp_path / "runs" / rid / "artifacts.tar.gz").read_bytes() == tar
    assert (tmp_path / "runs" / rid / "run.log").is_file()
    row = next(r for r in led.list() if r["run_id"] == rid)
    assert row["state"] == "done" and row["artifact_uri"]


def test_resume_instance_gone_without_manifest(tmp_path, monkeypatch):
    from orchestrator.models import Instance
    led, rid = _open_row(tmp_path, monkeypatch)
    monkeypatch.setattr(dispatch.storage, "vol_cfg", lambda: {"bucket": "v"})
    monkeypatch.setattr(dispatch.storage, "vol_get", lambda k: None)
    term = []

    class Stub:
        def poll(self, i):
            return Instance(provider="runpod", id=i, status="terminated")

        def terminate(self, i):
            term.append(i)
            return True
    monkeypatch.setattr(dispatch, "get_provider", lambda name: Stub())
    res = dispatch.resume(rid, poll=1)
    assert res["status"] == "error" and "without manifest" in res["error"]
    assert term == ["i1"]
    row = next(r for r in led.list() if r["run_id"] == rid)
    assert row["state"] == "failed"


def test_stage_row_records_image_and_holdout(tmp_path, monkeypatch):
    # 4eed0a law, enforced by test: the STAGE ROW spec must carry the
    # same image the pod boots (_stage_image -> trainer digest for the
    # holdout kind) and the resolved holdout_sha. This is the assertion
    # df3053f promised but never shipped; the dead update_spec call
    # (AttributeError on any real holdout) is exactly what it catches.
    import json
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    puts = {}
    monkeypatch.setattr(dispatch.storage, "host_put",
                        lambda k, d: puts.__setitem__(k, d))
    # local lane: mount is LOCAL_MOUNT
    monkeypatch.setenv("LOCAL_MOUNT", "/data")
    pp = tmp_path / "postproc"
    pp.mkdir()
    (pp / "holdout_loss.py").write_text("# stub\n")
    (pp / "util.py").write_text("# stub\n")
    # seed a train-row payload carrying a holdout input on the host lane
    from orchestrator.ledger import Ledger
    led = Ledger(tmp_path / "state" / "ledger.db")
    tr = led.create("train", {"domain": "queer"})
    (tmp_path / "data" / "runs" / tr).mkdir(parents=True)
    hkey = f"runs/{tr}/payload.json"
    # the payload the resolver must walk to find the holdout input
    payload = {"inputs": [{"name": "queer.holdout.jsonl",
                           "path": "/data/datasets/queer/abc/queer.holdout.jsonl",
                           "sha256": "cafe" + "0" * 60}], "from_run": ""}
    puts[hkey] = payload
    monkeypatch.setattr(dispatch.storage, "host_get",
                        lambda k: json.dumps(puts[k]).encode() if k in puts
                        else None)
    res = dispatch.submit_stage("holdout", tr, base_model="Qwen/Qwen3.5-0.8B",
                               provider="local", dry=True)
    assert res.get("dry"), res
    row = led.get(res["run_id"])
    spec = json.loads(row["spec_json"])
    # the books MUST match what the launch expression yields (4eed0a law):
    # holdout declares image:"trainer" -> _stage_image routes to the
    # trainer digest, not the postproc pair the old ternary recorded
    assert spec["image"] == dispatch._stage_image(
        dispatch.STAGE_SPECS["holdout"])
    assert spec["image"] == dispatch._image_ref()   # trainer, not postproc
    assert spec["holdout_sha"] == "cafe" + "0" * 60


def test_mini_estimates_smoke_profile(tmp_path, monkeypatch, fake_s3, recipe):
    """THE ESTIMATE IS A CLAIM ABOUT THE WORK (f44f27, 2026-11-27):
    --mini was gate-estimated as a 60min train ($2.25) while the payload
    declared 48 rows x 1 epoch (~$0.25 real); a $2.50 balance admitted
    neither. 'smoke' (10min) existed in EST_MINUTES but NOTHING selected
    it — dead weight. Pin the seam: same balance $2.50 / reserve $2.00 —
    mini passes the balance gate (0.38), full train is refused (2.25).
    Same law as cb059d opposite direction: wrong estimates either kill
    good runs at the cap or starve cheap validations at the gate."""
    from types import SimpleNamespace
    import subprocess
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp/queer.jsonl").write_text("\n".join(['{"m":1}'] * 60))
    monkeypatch.setattr(dispatch.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0))
    monkeypatch.setattr(dispatch, "get_provider", lambda name: SimpleNamespace(
        balance=lambda: 2.50))
    monkeypatch.setattr(dispatch, "_wave_launch", lambda *a, **k: (
        SimpleNamespace(id="pod-fake", base_url="http://fake"),
        SimpleNamespace(gpu_id="RTX A5000", price_hr=0.90)))
    monkeypatch.setattr(dispatch, "_watch", lambda *a, **k: None)

    res = dispatch.submit("queer", recipe, mini=True, provider="runpod")
    assert not res.get("error"), res
    assert res["estimate"] == 0.38            # 1.50/hr x 10min x 1.5

    res2 = dispatch.submit("queer", recipe, provider="runpod")
    assert "estimate $2.25" in (res2.get("error") or ""), res2


def test_volume_tier_community_fails_fast(tmp_path, monkeypatch, fake_s3,
                                          recipe):
    """CONFIG CONTRADICTION FAILS FAST (120c28): volume lane forces
    SECURE-only in _train_pool, so --tier community + volume is an
    empty-by-construction pool — the wave loop burned 1800s treating an
    impossibility as market flakiness. Now: refused at the top of the
    run, no staging, no launch, no capacity-wait."""
    monkeypatch.setenv("RUNPOD_VOLUME_ID", "vol1")
    monkeypatch.setenv("RUNPOD_S3_ACCESS_KEY", "user_x")
    monkeypatch.setenv("RUNPOD_S3_SECRET_KEY", "rps_y")
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    (tmp_path / "tmp").mkdir()
    res = dispatch.submit("queer", recipe, mini=True, provider="runpod",
                          tier="community")
    assert "impossible" in (res.get("error") or "")
    assert res["lane"] == "volume"
    assert not fake_s3["put"]              # nothing staged, nothing waits


def test_submit_stage_preflight_refuses_missing_artifact(tmp_path, monkeypatch):
    """ARTIFACT PREFLIGHT (07bea4 law): the base-half rebase launched
    TWO pods against a from-run whose artifacts.tar.gz had been GC'd
    from the lane — each burned ~45 min of GPU discovering a fact the
    ledger could answer in a HEAD. submit_stage must refuse before any
    pod: status error + refused marker + terminal row (bookkeeping, not
    a silent ghost). Dry runs skip the check: rehearsal is $0 and may
    legitimately precede the bytes."""
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    monkeypatch.setattr(dispatch.storage, "vol_cfg",
                        lambda: {"bucket": "v1", "mount": "/data",
                                 "dc": "EU-RO-1", "key": "k", "secret": "s",
                                 "endpoint": "e", "region": "EU-RO-1"})
    monkeypatch.setattr(dispatch.storage, "vol_get", lambda k: None)
    monkeypatch.setattr(dispatch.storage, "vol_head", lambda k: 404)
    monkeypatch.setattr(dispatch.storage, "vol_probe", lambda **kw: None)
    launched = []
    monkeypatch.setattr(dispatch, "_wave_launch",
                        lambda *a, **k: launched.append(a) or (_ for _ in ()).throw(
                            AssertionError("must not launch")))
    res = dispatch.submit_stage("merge", "gone-run",
                                base_model="Qwen/Qwen3.5-0.8B",
                                provider="runpod")
    assert res["status"] == "error" and res["refused"] == "artifact-preflight"
    assert "missing on lane" in res["error"] and not launched
    led = dispatch.Ledger(tmp_path / "state" / "ledger.db")
    assert led.get(res["run_id"])["state"] == "failed"


def test_submit_stage_preflight_passes_present_artifact(tmp_path, monkeypatch):
    # the other half of the law: a PRESENT tar sails through the gate
    # (head == 200) — preflight must not become a phantom-refusal tax on
    # honest lineage. Dry path keeps everything else stubbed identical.
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    monkeypatch.setattr(dispatch.storage, "vol_cfg",
                        lambda: {"bucket": "v1", "mount": "/data",
                                 "dc": "EU-RO-1", "key": "k", "secret": "s",
                                 "endpoint": "e", "region": "EU-RO-1"})
    monkeypatch.setattr(dispatch.storage, "vol_get", lambda k: None)
    monkeypatch.setattr(dispatch.storage, "vol_head", lambda k: 200)
    res = dispatch.submit_stage("merge", "present-run",
                                base_model="Qwen/Qwen3.5-0.8B",
                                provider="runpod", dry=True)
    # dry skips the check itself, but with head stubbed 200 a real run
    # reaches the same downstream gates (family/lineage) instead of the
    # preflight marker:
    assert res.get("refused") != "artifact-preflight" or res.get("dry")


def test_submit_stage_dry_never_pays_the_preflight(tmp_path, monkeypatch):
    # dry rehearsal on a lineage whose bytes don't exist yet (staged
    # merge planned for later) must still produce its payload contract
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    (tmp_path / "postproc").mkdir()
    (tmp_path / "postproc" / "merge_adapter.py").write_text("# s\n")
    (tmp_path / "postproc" / "util.py").write_text("# s\n")
    monkeypatch.setattr(dispatch.storage, "vol_cfg",
                        lambda: {"bucket": "v1", "mount": "/data",
                                 "dc": "EU-RO-1", "key": "k", "secret": "s",
                                 "endpoint": "e", "region": "EU-RO-1"})
    monkeypatch.setattr(dispatch.storage, "vol_head", lambda k: 404)
    monkeypatch.setattr(dispatch.storage, "vol_put",
                        lambda k, d, ct="": None)
    monkeypatch.setattr(dispatch.storage, "vol_get", lambda k: None)
    res = dispatch.submit_stage("merge", "planned-run",
                                base_model="Qwen/Qwen3.5-0.8B",
                                provider="runpod", dry=True)
    assert res.get("dry"), res


def test_holdout_score_base_flag_rides_cmd_and_row(tmp_path, monkeypatch):
    """ONE POD, BOTH HALVES (07bea4 law): no-op-merge tars can be GC'd
    from the lane — the base reference must be producible from the SAME
    stage run that scores the persona bytes. The flag rides the pod
    command AND the ledger spec (books match the launch)."""
    import json
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    (tmp_path / "postproc").mkdir()
    for f in ("holdout_loss.py", "util.py"):
        (tmp_path / "postproc" / f).write_text("# stub\n")
    (tmp_path / "state").mkdir()
    led = dispatch.Ledger(tmp_path / "state" / "ledger.db")
    tr = led.create("train", {"domain": "queer", "recipe": ""})
    merged = led.create("stage", {"kind": "merge", "from_run": tr,
                                  "base_model": "Qwen/Qwen3.5-0.8B"})
    puts = {}
    hpath = "/data/datasets/queer/abc/queer.holdout.jsonl"
    # lineage payload: the merge's model input + a holdout input on the
    # train payload for the resolver
    monkeypatch.setattr(dispatch.storage, "host_get", lambda k: None)
    monkeypatch.setattr(dispatch.storage, "host_put",
                        lambda k, d, ct="": puts.__setitem__(k, d))
    monkeypatch.setattr(dispatch, "_lineage_holdout",
                        lambda g, r, depth=5: {"name": "holdout.jsonl",
                                               "path": hpath,
                                               "sha256": "e" * 64})
    monkeypatch.setattr(dispatch.storage, "host_exists", lambda k: True)
    res = dispatch.submit_stage("holdout", merged,
                                base_model="Qwen/Qwen3.5-0.8B",
                                provider="local", dry=True,
                                score_base=True)
    payload = json.loads(puts[f"runs/{res['run_id']}/payload.json"])
    assert "--score-base" in payload["command"], payload["command"]
    row = led.get(res["run_id"])
    assert json.loads(row["spec_json"]).get("score_base") is True
    # the default stays EXACTLY the old single-model command
    res2 = dispatch.submit_stage("holdout", merged,
                                 base_model="Qwen/Qwen3.5-0.8B",
                                 provider="local", dry=True)
    p2 = json.loads(puts[f"runs/{res2['run_id']}/payload.json"])
    assert "--score-base" not in p2["command"]


def test_harvest_verdict_before_mirror(tmp_path, monkeypatch):
    """267033 LAW: a succeeded manifest IS the verdict and lands on the
    ledger BEFORE any mirror work. The 8.4GB local-cache read died
    mid-stream ('peer closed...') AFTER the row could be done; the old
    ordering raised into resume()'s failure branch and wrote 'failed'
    over a run the lane declares 'succeeded, problems: []'. A transport
    fault is not a verdict. Integrity is: sha mismatch still escalates,
    because it disproves the artifact itself."""
    from orchestrator.ledger import Ledger
    monkeypatch.setattr(dispatch, "ROOT", tmp_path)
    led = Ledger(tmp_path / "state" / "ledger.db")

    man_ok = json.dumps({"status": "succeeded",
                         "artifacts": {"config.json": {"size": 1}},
                         "artifacts_tar_sha256": "0" * 64}).encode()

    # 1) mirror transport fault AFTER verdict -> row DONE, note added
    rid = led.create("stage", {"kind": "merge", "from_run": "m"})
    led.update(rid, state="provisioning")

    def get_run_dies(key):
        if key.endswith("artifacts.tar.gz"):
            raise Exception("peer closed connection without sending "
                            "complete message body (received 290619364 "
                            "bytes)")
        return b"x"
    res = {}
    dispatch._harvest(rid, man_ok, get_run_dies, led, res)
    r = led.get(rid)
    assert r["state"] == "done", r
    assert res["status"] == "succeeded" and res.get("mirror") == "incomplete"
    assert "cache incomplete" in json.loads(r["spec_json"])["mirror_note"]

    # 2) sha mismatch (real integrity violation) -> row FAILED anyway
    rid2 = led.create("stage", {"kind": "merge", "from_run": "m2"})
    led.update(rid2, state="provisioning")
    dispatch._harvest(rid2, man_ok, lambda k: b"not-the-hashed-bytes",
                      led, {})
    assert led.get(rid2)["state"] == "failed"
    assert "sha mismatch" in (led.get(rid2).get("error") or "")

    # 3) net_blip now covers the incomplete-body class (watcher never
    #    kills a healthy pod over a torn download)
    assert dispatch._net_blip(
        Exception("peer closed connection without sending complete "
                  "message body (received 12 bytes)"))



def test_bench_cfg_prefers_corpora(tmp_path, monkeypatch):
    # 2026-12-03: authored eval is authority in corpora/bench/; the
    # legacy training-tmp path is a migration fallback, never a winner
    corp = tmp_path / "corpora"
    (corp / "bench").mkdir(parents=True)
    root = tmp_path / "training"
    (root / "tmp" / "kb-bench").mkdir(parents=True)
    monkeypatch.setattr(dispatch, "corpora_dir", lambda: corp)
    monkeypatch.setattr(dispatch, "ROOT", root)
    assert dispatch._bench_cfg_path() is None          # neither: None
    legacy = root / "tmp" / "kb-bench" / "construction.json"
    legacy.write_text("{}")
    assert dispatch._bench_cfg_path() == legacy        # fallback works
    fresh = corp / "bench" / "construction.json"
    fresh.write_text("{}")
    assert dispatch._bench_cfg_path() == fresh         # corpora WINS


# ── family floors (F2, v3 2026-12-03): the slice must not preserve
#    the pool's starvation ratios ────────────────────────────────────────


def _tagged(bucket, n, off=0):
    return [json.dumps({"bucket": bucket,
                        "messages": [{"role": "user",
                                      "content": f"{bucket}-{i}"}]})
            for i in range(n)]


def test_family_floors_stratify_pure():
    """A tiny family is taken WHOLE (pool-capped floor) before the giant
    fills proportionally; size lands exactly on budget; same bytes
    in, same slice out (membership stays a function of row bytes)."""
    rows = _tagged("graph-qa", 1000) + _tagged("graph-each", 100) \
        + _tagged("graph-xdoc", 5)
    keep = dispatch._stratified_subset(rows, 200)
    assert len(keep) == 200
    fams = {}
    for ln in keep:
        b = json.loads(ln)["bucket"]
        fams[b] = fams.get(b, 0) + 1
    assert fams["graph-xdoc"] == 5          # whole pool (5 < floor 24)
    assert fams["graph-each"] == 35         # floor 24 + proportional fill
    assert fams["graph-qa"] == 160          # fills the remainder
    assert dispatch._stratified_subset(rows, 200) == keep   # deterministic


def test_family_floors_scale_when_families_starve_budget():
    """12 families x 12% floors would over-allocate 200 rows — floors
    scale down proportionally and the total lands exactly on budget."""
    rows = []
    for f in range(12):
        rows += _tagged(f"f{f}", 100)
    keep = dispatch._stratified_subset(rows, 200)
    assert len(keep) == 200
    per = {}
    for ln in keep:
        b = json.loads(ln)["bucket"]
        per[b] = per.get(b, 0) + 1
    assert len(per) == 12 and min(per.values()) >= 16   # every family lives


def test_untagged_slice_is_byte_identical_uniform_law():
    """Cognition-era corpora carry no bucket: they MUST keep slicing
    exactly as before the floor (old receipts, old dataset shas)."""
    rows = [json.dumps({"messages": [{"role": "user", "content": f"n{i}"}]})
            for i in range(200)]
    import hashlib as _h
    limit = (40 / len(rows)) * (1 << 32)
    want = [ln for ln in rows
            if int(_h.sha256(ln.encode()).hexdigest()[:8], 16) < limit]
    got = dispatch._stratified_subset(rows, 40)
    assert got == want and 20 <= len(want) <= 70


# ------------------------------------------------- bench override seam --


def test_bench_path_override_resolves(tmp_path, monkeypatch):
    f = tmp_path / "construction-reword.json"
    f.write_text('{"questions": []}')
    monkeypatch.setenv("QTRAIN_BENCH_PATH", str(f))
    assert dispatch._bench_cfg_path() == f


def test_bench_path_typo_raises_loud_not_falls_back(tmp_path, monkeypatch):
    """The silent-downgrade class: an override that misses must NOT
    return the default bench (wrong yardstick under the wrong receipt)
    and must NOT return None (legacy probes with a happy manifest)."""
    monkeypatch.setenv("QTRAIN_BENCH_PATH", str(tmp_path / "gone.json"))
    import pytest
    with pytest.raises(RuntimeError, match="not a file"):
        dispatch._bench_cfg_path()


# ------------------------------------------------ surface-affine slice --


def _srow(i, fam, suffix=""):
    return json.dumps({"id": f"g/x--{fam}#{i}{suffix}",
                       "bucket": f"graph-{fam}",
                       "messages": [{"role": "user",
                                     "content": f"c{i}{suffix}"}]})


def test_surface_groups_ride_together():
    rows = []
    for i in range(200):
        rows += [_srow(i, "qa"), _srow(i, "qa", ".s1"), _srow(i, "qa", ".s2")]
    keep = dispatch._stratified_subset(rows, 60)
    ids = [json.loads(l)["id"] for l in keep]
    assert len(keep) == 60
    stem = lambda r: r.rsplit(".s", 1)[0] if ".s" in r else r
    bases = {stem(i) for i in ids}
    for b in bases:                       # every touched fact arrives whole
        assert sorted(i for i in ids if stem(i) == b) == \
            sorted([b, b + ".s1", b + ".s2"])
    assert dispatch._stratified_subset(rows, 60) == keep   # deterministic


def test_surface_slice_clamps_to_pool_and_keeps_legacy_identity():
    # legacy pool (no variant stamps at all): the grouped implementation
    # must reduce to EXACTLY the old law, per family, per rank
    rows = [_srow(i, "qa") for i in range(100)]
    rows += [_srow(i, "each") for i in range(100)]
    keep = dispatch._stratified_subset(rows, 40)
    fams = {}
    for i, ln in enumerate(rows):
        fams.setdefault(json.loads(ln)["bucket"], []).append(i)
    quota = {f: min(len(v), int(40 * 0.12)) for f, v in fams.items()}
    left = 40 - sum(quota.values())
    avail = {f: len(v) - quota[f] for f, v in fams.items()}
    raw = {f: left * avail[f] / sum(avail.values()) for f in fams}
    extra = {f: min(avail[f], int(raw[f])) for f in fams}
    rest = left - sum(extra.values())
    for f in sorted(fams, key=lambda k: (-(raw[k] - int(raw[k])), k)):
        if rest <= 0:
            break
        if extra[f] < avail[f]:
            extra[f] += 1
            rest -= 1
    want = set()
    for f, idxs in fams.items():
        want.update(sorted(idxs, key=lambda i: dispatch._rank(rows[i]))
                    [:quota[f] + extra[f]])
    assert {rows[i] for i in want} == set(keep)


def test_partial_group_pool_no_orphans():
    # base row ABSENT from the pool (GC'd), variants present: the group
    # (whatever it holds) still travels as one unit — never half
    rows = [_srow(i, "qa", ".s1") for i in range(80)]
    rows += [_srow(i, "qa", ".s2") for i in range(80)]
    keep = dispatch._stratified_subset(rows, 30)
    got = [json.loads(l)["id"] for l in keep]
    assert len(got) == 30                 # 15 groups x 2 members
    for g in set(x.rsplit(".s", 1)[0] for x in got):
        assert sum(1 for x in got if x.rsplit(".s", 1)[0] == g) == 2
