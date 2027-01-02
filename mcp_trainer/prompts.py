"""Lifecycle prompts for mcp-trainer (onboarding -> pipeline -> diagnosis).

Extracted from mcp_trainer/server.py; prompt text is unchanged.
"""
from __future__ import annotations

import json

from .instance import mcp


def _server():
    from . import server as s
    return s

# ------------------------------------------------------------- prompts ---
# The on-ramp (2026-12-04): tools say WHAT, laws say WHAT NOT, prompts
# say HOW — ordered paths through the surface for each stage of an
# agent's life here, from "what even is this fleet" to running a full
# train->merge->bench->ship pipeline with receipts. They embed live
# state (ledger/budget/lane math — the skip_network flavor: prompts
# fetch often, pod censuses belong to the resource path) so orientation
# is never stale boilerplate.

@mcp.prompt(title="Orientation")
def orientation() -> str:
    """Orient to the fleet: map, live state, and first moves before any spend."""
    st = _server()._live_state(skip_network=True)
    bud = st.get("budget", {})
    opens = st["runs"]["open"]
    return f"""\
You are looking at quadra's training control plane (mcp-trainer).

RIGHT NOW: cap $bud_total / open-projected $proj / lane $lane_gb of \
$lane_cap GB. Open runs: {len(opens)} \
({', '.join(o['run_id'][-6:] + ':' + o['state'] for o in opens) or 'none'}).

THE MAP:
- Tools do the work: list_recipes -> recipe_report -> preflight_report ->
  submit_training / submit_stage -> run_progress / job_status -> verify.
  Stages chain via from_run: train -> merge -> (awq|fp8) -> serve-bench.
- Resources are the truth to READ: trainer://laws (the operational law
  book — every rule cites the run that paid for it), trainer://state
  (money/jobs/pods/lane now), trainer://capacity (GPU classes + prices),
  trainer://budget, trainer://lane (storage pressure + stale map),
  trainer://runs/<id>/progress + /log, trainer://versions.
- Other prompts walk the lifecycle: plan_training, run_pipeline,
  status_report, troubleshooting.

NON-NEGOTIABLES before you touch anything:
1. Read trainer://laws in full. It is not documentation, it is the
   money-and-safety contract (deadman, holdout, pair memory, window law).
2. Nothing launches without a budget cap you chose deliberately
   (max_cost + max_runtime + max_price). Defaults derive from history;
   overriding them is allowed once you've READ pipeline_report.
3. Pilot mini=True (or dry=True) before ANY real spend. The dup-pod law
   makes unchanged re-submits $0 — pilot mistakes are cheap only if you
   pilot.
4. Results exist when they are ON DISK: artifacts + manifest + receipt.
   A running job's optimism is not a result; never narrate numbers
   before job_status says done and the bytes are harvested.
5. If your controller/session restarts mid-run, RE-ATTACH with the
   reconcile tool (it feeds the pod's deadman ping). Watching/reading
   state without reconcile STARVES the pod — a live job self-kills on
   silence (~600 s grace) and you pay for a corpse.

Tell me what you're trying to achieve (train a domain? stage a quant?
bench a model? clear a failure?) and I'll route you through the matching
prompt or tool chain.

LIVE STATE (ledger/budget/lane, no provider calls):
{json.dumps(st, indent=1, default=str)}\
""".replace("$bud_total", str(bud.get("cap_total"))) \
   .replace("$proj", str(bud.get("open_projected"))) \
   .replace("$lane_gb", str(st.get("lane", {}).get("used_gb"))) \
   .replace("$lane_cap", str(st.get("lane", {}).get("cap_gb")))


@mcp.prompt(title="Plan Training")
def plan_training(domain: str = "") -> str:
    """Plan a safe training run from recipe selection and guards through pilot and real submit."""
    return f"""\
Plan a training run on this fleet — one ladder, no skipping:

1. DATA EXISTS? corpora checkout = the authority (list_recipes shows
   what's trained-able{f' for {domain!r}' if domain else ''}). New corpus?
   KB lane: ingest_put -> ingest_status -> ingest_pull (ttl@h) ->
   synth_graph / synth_fuse -> synth_bench / synth_bundle ->
   prepare-domain via submit's expansion. The bundle's ROW CONTRACT
   (stamped id+bucket, family floors) is KB-LANE 11 — unstamped corpora
   fall back to legacy uniform slicing silently; stamp when you can.
2. CONFIG IS HONEST? recipe_report(recipe[, pair, overrides]) — reads
   the resolved config, which knobs are priors vs burned refusals, and
   the exact bypass codes. Then families(base_model) for serving targets.
3. WHAT WOULD IT COST? preflight_report(kind="train") — fitting cards,
   price, kill thresholds, budget gate, estimate BASIS (observed-median /
   static-prior / FALLBACK-30). The estimate must name its basis; if
   it says FALLBACK-30 for your kind you are guessing — pilot anyway
   (mini) and let budget_report observe.
4. CHECK THE MONEY + LANE first: trainer://budget (balance vs cap —
   concurrent caps gate BEFORE launch) and trainer://lane (pressure gate
   refuses when free < headroom; the lane also carries other lanes'
   bytes — prune with lane_hygiene or CLI `qtrain space --apply`).
5. PILOT: submit_training(mini=True, dry=True) reads the exact payload
   without billing; then mini=True for real — it validates data shape +
   template rendering ($0.20-$1.50 class). A tool-calling domain must
   show template tool-call TOKENS in the preprocess debug before any
   real run (the prose-ABOUT-tools failure class, in the laws).
6. SHIP THE REAL RUN with deliberate caps: submit_training(mini=False,
   max_runtime=<measured x 2>, max_cost, subset? ). subset=N is the
   cheap slice anchor (stable hash-rank + family floors). Record the
   run_id.
7. TEND IT: run_progress polls cheap; wait_for_events long-polls. If
   THIS process restarts, reconcile the run (see troubleshooting).
8. PROVE IT: verify(run_id) cross-checks pod-attested bytes vs ledger
   vs corpora; trend(domain) reads holdout NLL by SPLIT SHA (cross-sha
   comparison is refused by law, not averaged); eval_history for bench
   scores.

Laws that bite at this stage: holdout (val_set_size forced 0 — eval is
post-train, served-bytes), Qwen3.5 lora_target/micro_batch, pair-mode
memory floors (concurrent 48 GB / sequential 28 — sequential is the
mode that ships), window belongs to data (mini never trims sequence_len)."""


@mcp.prompt(title="Run Pipeline")
def run_pipeline(from_run: str = "", domain: str = "") -> str:
    """Walk the train, merge, quantize, bench, and ship pipeline with gates and cost guidance."""
    ctx = f"source run: {from_run}" if from_run else \
          "no source run yet — start at plan_training"
    return f"""\
Pipeline doctrine ({ctx}{f', domain {domain}' if domain else ''}):

The chain is STAGES, each its own ledger row + budget gate, chained by
from_run. Quants are children of the MERGED model, never of a train run
(QLoRA's 4-bit base is training math, not a product).

train -> merge: submit_stage("merge", from_run=<train>) — needs the base
model (auto-resolves from the train row's recipe; pass --base only to
override). Measured: ~$0.05 on 24 GB, minutes. manifest problems must
be [] before downstream trust.
merge -> (awq|fp8): submit_stage("awq", <merge>, ...) calibrates on the
source lineage's dataset (the lineage trace is why leg/from_run exist);
fp8 similar, kernels need Ada/Hopper (families() is the registry).
any -> bench: submit_stage("serve-bench", <train-or-merge>) boots ONE
vLLM pod serving base + the LoRA side-by-side, grades 227 (or your
synth_bench file) exec questions with the CLOSED-WORLD fixture that
minted the golds — adapter AND base score on identical bytes, same
engine, same messages shape as training rows. Measured shape:
RTX PRO 4000 Blackwell $0.57/hr, ~72 min wall incl ~4.6 min boot,
--max-cost 1.50 --max-price 0.60. Card-clean McNemar pairs require the
SAME card CLASS on BOTH sides of a comparison (receipts record the gpu).
The bench config swaps via QTRAIN_BENCH_PATH (typo = loud refusal, and
the staged bench.json sha lands in the row's inputs — verify it).
bench -> register: only the QUANTIZED/SERVED product benches before
traffic flips (adapter holdout NLL does NOT certify a quant). Register
via qtrain register / the models tooling with digests, pin the family.
register -> ship: artifacts land on the lane + local mirror; evidence:
evidence_audit() HEADs every artifact-claiming row (ok / RESTORE-FIRST =
lane lost but local mirror alive, restore NOW / missing = the (ay)
class — no claim may depend on it). The fleet consumer reads through
rmcp-models (catalog entry at the deploy digest; licensed-provenance
weights = egress fleet-only).

Orchestration rules for a long session:
- One verb owns the watch per run (submit/stage/reconcile). Two watchers
  court the corpse; a viewer (watch/status) WITHOUT a feeder starves the
  live one. After a restart: reconcile. Always.
- Harvest = disk: runs/<id>/artifacts.tar.gz + manifest.json + ledger
  state done, sha-matched. Numbers come from the extracted artifact.
- Receipts per hop: the compare/serve JSONs are the memory; keep them
  in corpora provenance with the yardstick sha + card + cost (the v3
  night's pattern: serve-<run>.json raw + compare-*.json with McNemar
  math + per-family tables + lineage).
- Failure classes you WILL meet (see troubleshooting): lane-pressure,
  artifact-preflight, budget gate, deadman starvation, finalize_error,
  dup-pod unchanged (a $0 answer, not a bug)."""


@mcp.prompt(title="Status Report")
def status_report() -> str:
    """Interpret live fleet state across ledger, heartbeat, and manifest truth layers."""
    st = _server()._live_state(skip_network=True)
    return f"""\
Live state (ledger/budget/lane):
{json.dumps(st, indent=1, default=str)}

The three truth layers, in rising authority:
1. LEDGER (list_runs / job_status): the controller's book. States:
   pending -> provisioning -> running -> done|failed|killed. A row can
   be stale (watcher died); the ledger alone never declares success
   alone.
2. HEARTBEAT (runs/<id>/status.json + progress.jsonl on the lane):
   in-pod truth while running — step/loss/cost ticks. progress.jsonl is
   the trail; cost there is live billed-dollars.
3. MANIFEST (runs/<id>/manifest.json, written LAST): terminal truth —
   artifact sha256s, training exit, problems[]. No manifest = no
   completion, whatever the pod says. job_status shows it when landed.

Reading state like an operator:
- provisioning for 15-30 min can be NORMAL (pip installs inside the
  pod image lane, queue waits); check the lane marks (payload.json +
  ping + progress.jsonl appearing) before panic. A run with ZERO lane
  objects and a fresh row = staging-side problem; objects but no ticks
  = pod-side.
- A FROZEN cost column or a step that stops advancing while the ledger
  still says running = the corpse tells (finalize died / pod gone);
  the janitor heals open rows past their pod deadline, but reconcile
  is the fast path.
- budget_report's open_projected vs balance: the gate refuses BEFORE
  launch when projection+reserve can't cover; soft-kill watches during.
- Lane pressure lives in trainer://lane (used/cap/headroom + stale
  verdicts). The pre-pod gate refuses when free < headroom; the probe
  refuses hard-full. Both name the fix.
- "done" is: manifest on lane + artifacts harvested + sha verified +
  row terminal. Anything earlier is optimism (see the laws' receipts
  section — and tonight's standing lesson: never narrate numbers
  before the bytes)."""


@mcp.prompt(title="Troubleshooting")
def troubleshooting(run_id: str = "") -> str:
    """Diagnose common refusal and failure classes with their named fixes."""
    live = ""
    if run_id:
        try:
            live = "\nLIVE for that run:\n" + json.dumps(_server().job_status(run_id),
                                                          indent=1,
                                                          default=str)
        except Exception as e:                            # noqa: BLE001
            live = f"\n(job_status unreachable: {e})"
    return f"""\
Refusal / failure taxonomy — each row: signature -> meaning -> fix.
{live or ''}
- refused:"lane-quota" (pre-pod): volume write probe failed — lane is
  FULL. Fix: lane_hygiene tool or `qtrain space --apply`, or grow the
  volume, then resubmit.
- refused:"lane-pressure": fits NOW but not the run's artifacts at the
  END (free < QTRAIN_LANE_HEADROOM_GB). Fix: same prune, or
  QTRAIN_VOLUME_GB is stale vs the dashboard — the refusal quotes the
  declared cap.
- refused:"artifact-preflight": the stage's from-run artifacts.tar.gz is
  not on the lane. Booting a pod to fetch nothing = the full-runtime
  burn (07bea4). Fix: point from_run at a run whose bytes exist
  (evidence_audit shows the class), or rebuild the hop.
- refused: config-guard / "window_starved" / batch>1 on qwen3.5: burned
  footguns, each cites its run. Fix the config, or proceed KNOWINGLY:
  force_guards=["<code>"] records the bypass on the row.
- refused: budget gate (estimate vs balance-reserve): waiting beats
  overbuying. Fix: cheaper card class (preflight lists fits), shorter
  max_runtime, or top up.
- status "unchanged" + prior_run: the DUP-POD law — identical
  dataset-sha x configs already DONE with artifacts on hand. That is a
  $0 SUCCESS, not a bug. retrain=True to re-roll deliberately.
- watch verb after a restart: qtrain watch (and read-only polling) never
  writes runs/<id>/ping; the pod's deadman self-kills healthy work ~600
  s into silence. The re-attach verb is reconcile (feeds the ping).
  Symptom of the mistake: fresh progress then nothing; frozen cost.
- manifest missing but row terminal/failed: read runs/<id>/status.json
  — a finalize_error stamp means the agent DIED POST-work (the disk/
  upload class, e0ecdf), not that training failed. The work may be
  resumable from the lane; the fast-fail watch raises one tick after the
  stamp.
- EDQUOT / 403 on any lane write: the RunPod volume is quota-full (S3
  face) — NOT the workstation's disk. Prune the lane.
- pod "running" but nothing on the lane + no ping: pre-agent death
  (image/boot failure). logs on the provider; the row will time out at
  max_runtime — reconcile or janitor closes it.
- OOM at step 0 (pair): memory is the constraint — concurrent pair
  needs 48 GB, sequential 28+ (micro_batch 1 is a kernel law too).
  pair_mode="sequential" is the mode that ships.
- revived pod re-billing after a restart: RunPod revives exited
  containers; the agent IDLES when a terminal manifest is on the lane,
  and the deadman route ends in a real kill (r2 law: exit != stop).
  If in doubt: doctor() finds orphans, reap_pods (dry first) reaps them.
- result looks impossible (base scores 0 while you expect 30%?): check
  the SCORER's view of the bytes before blaming the model — tonight's
  1/227 was a grammar-shape collapse, and yardstick/gold mismatches
  announce themselves as silence. Read the rows, not the headline."""


@mcp.prompt(title="Diagnose Dataset")
def diagnose_dataset(domain: str = "", recipe: str = "") -> str:
    """Terse pre-training dataset audit: loss-mask verdict, trainable share, shape counts, next action."""
    return f"""\
Before any training submit ({domain or 'domain?'}{', recipe ' + recipe if recipe else ''}):
1. Call dataset_metrics(domain="{domain}", recipe="{recipe or ''}").
2. GO only if loss_mask.verdict == "ok", context_as_target_rows == 0,
   assistant_turns per row is 1, and estimate.trainable_share_pct is low
   (answer-only user-shape ≈ 3-15%; assistant-context ≈ 85-95% = REFUSE).
3. If verdict is context_as_target: do NOT submit or bypass the guard.
   Repackage rows user-shape [user(ctx + blank line + question),
   assistant(gold)] with tools/build_coach_corpus.py, rebuild, rerun
   dataset_metrics.
4. Then recipe_report -> preflight_report -> submit_training(dry=True)
   -> submit_training(mini=True) -> real run.
Exact tokens/trainable appears only after launch: call training_metrics(run_id)."""


@mcp.prompt(title="Diagnose Run")
def diagnose_run(run_id: str = "") -> str:
    """Terse run triage: tokens/trainable share, loss/grad, stuck step, exact next tool."""
    return f"""\
Triage run {run_id or '<run_id>'} in this order:
1. _server().job_status(run_id) + training_metrics(run_id).
2. If tokens.trainable_share_pct >= 50: code context_as_target_suspected —
   context is being supervised (20261229: 89% => exec 5/50). Stop spending;
   rebuild user-shape dataset, then retrain.
   If <= 20: answer-only mask likely — keep going.
3. Check loss/grad_norm: non_finite_loss or repeated last_gt_2x_min -> stop
   and read job_logs; no verbose guessing.
4. Step frozen with ping stale -> reconcile(run_id); manifest missing on a
   terminal row -> job_logs(run_id) (finalize error, not training failure).
5. Done only when job_status.state == "done" and manifest.status == "succeeded".
Never narrate loss/quality from heartbeat alone."""


@mcp.prompt(title="Diagnose Pod")
def diagnose_pod(pod: str = "", namespace: str = "quadra") -> str:
    """Terse stuck-pod triage: phase/waiting/hostPath/events and remediation."""
    return f"""\
Stuck pod triage ({namespace}/{pod or 'all non-Running'}):
1. Call pod_diagnose(pod="{pod}", namespace="{namespace}").
2. ContainerCreating/Pending > 5 min is broken, not slow. Read waiting.reason
   and events:
   - FailedMount / hostPath missing on node -> fix scheduler nodeSelector or
     volume path; delete the stuck pod; do not wait hours.
   - ImagePullBackOff/ErrImagePull -> check image digest + pull secret.
   - CrashLoopBackOff -> read previous container logs before restarting.
   - Pending with cannot allocate claims -> free the DRA/GPU claim or scale
     down the holder.
3. If events are RBAC-forbidden, report that missing capability instead of
   guessing; use kubectl describe pod from a client with access.
4. Remediate: apply manifest fix -> delete/recreate pod -> verify Ready 1/1.
Report the evidence line (reason/message) for any fix."""



