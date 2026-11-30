#!/usr/bin/env bash
# nano0 one-shot serve validation for a REGISTERED model (SPEC 13v).
# The Orin hosts one vLLM engine at a time (~6 GiB of 7.7 GiB unified
# memory); the standing engine is the quadra/vllm-qwen3-05 deployment.
# This pauses it, boots YOUR artifact with the SAME image the cluster
# already caches (vllm/vllm-openai:latest — just changed config: model
# path, served name, Qwen-specific parsers dropped), curls a completion,
# then restores qwen regardless of the outcome.
#
#   MODEL=queer-360m-awq ./scripts/nano0-serve-test.sh
#   MODEL=foo SERVED=foo MAXLEN=8192 ./scripts/nano0-serve-test.sh
#   PROMPT="..." ./scripts/nano0-serve-test.sh
#
# Prereqs: ssh me@pi00.local kubectl works; the artifact is registered on
# nano0 at /home/me/models/<MODEL> (qtrain register).
# NOTE 2026-11-30: hostnames are .local (mDNS) — the .lan zone went dark
# ~Nov 29; see AS-BUILT §7 erratum.
set -euo pipefail

MODEL="${MODEL:?set MODEL to the /home/me/models/<dir> name}"
SERVED="${SERVED:-$MODEL}"
MAXLEN="${MAXLEN:-4096}"
GPUMEM="${GPUMEM:-0.5}"
PORT="${PORT:-8000}"
PROMPT="${PROMPT:-Describe in one sentence what makes a community kitchen welcoming.}"
# IPs, not .local names: this script chains ~10 separate ssh sessions and
# strands qwen PAUSED if one fails mid-run. mDNS (nsswitch:
# files mdns4_minimal [NOTFOUND=return] dns — no DNS fallback) is active
# but blips transiently under memory pressure; the router-pinned IPs
# never lie. Names kept in .env for human single-ssh commands.
K="ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new me@192.168.20.181 k3s kubectl"

restore() {
  $K -n quadra delete pod serve-test --ignore-not-found --wait=false || true
  $K -n quadra scale deploy vllm-qwen3-05 --replicas=1 || true
  echo "[serve-test] qwen restore issued (verify: $K -n quadra get pods)"
}
trap restore EXIT

echo "[serve-test] pausing qwen..."
$K -n quadra scale deploy vllm-qwen3-05 --replicas=0
for _ in $(seq 1 20); do
  rdy=$($K -n quadra get deploy vllm-qwen3-05 -o jsonpath='{.status.readyReplicas}' 2>/dev/null || true)
  [ -z "${rdy:-}" ] && break; sleep 6
done
sleep 8
ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new me@192.168.20.139 'free -m | head -2'

echo "[serve-test] booting $SERVED on the cluster-cached image..."
$K apply -f - <<YAML
apiVersion: v1
kind: Pod
metadata:
  name: serve-test
  namespace: quadra
spec:
  nodeName: nano0
  restartPolicy: Never
  runtimeClassName: nvidia
  hostNetwork: true
  dnsPolicy: ClusterFirstWithHostNet
  terminationGracePeriodSeconds: 0
  automountServiceAccountToken: false
  tolerations:
  - {key: nano-worker, operator: Exists, effect: NoSchedule}
  containers:
  - name: vllm
    image: vllm/vllm-openai:latest
    imagePullPolicy: IfNotPresent
    args:
    - /models/$MODEL
    - --served-model-name=$SERVED
    - --max-model-len=$MAXLEN
    - --gpu-memory-utilization=$GPUMEM
    - --max-num-seqs=8
    - --allowed-origins=["*"]
    env: [{name: VLLM_PORT, value: "$PORT"}]
    volumeMounts:
    - {name: models, mountPath: /models}
    - {name: hf-cache, mountPath: /root/.cache/huggingface}
    - {name: vllm-cache, mountPath: /root/.cache/vllm}
    resources:
      requests: {cpu: 500m, memory: 1Gi}
      limits: {cpu: "4", memory: 5Gi}
    startupProbe:
      httpGet: {path: /health, port: $PORT}
      failureThreshold: 120
      periodSeconds: 5
    readinessProbe:
      httpGet: {path: /health, port: $PORT}
      periodSeconds: 5
      timeoutSeconds: 3
  volumes:
  - name: models
    hostPath: {path: /home/me/models, type: Directory}
  - name: hf-cache
    hostPath: {path: /home/me/.cache/huggingface, type: Directory}
  - name: vllm-cache
    hostPath: {path: /home/me/.cache/vllm, type: DirectoryOrCreate}
YAML

$K -n quadra wait --for=condition=Ready pod/serve-test --timeout=660s
curl -s -m 8 "http://192.168.20.139:$PORT/v1/models" | head -c 300; echo
echo "=== completion ==="
curl -s -m 60 "http://192.168.20.139:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\": \"$SERVED\", \"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}], \"max_tokens\": 60, \"temperature\": 0.6}" \
  | head -c 900; echo

# HOLD=1: leave the endpoint UP for a full harness run (e.g. `qtrain bench`)
# against it. The EXIT trap still restores qwen, so the release is just a
# file the caller touches when done — teardown-on-exit is never caller-owned.
if [ "${HOLD:-0}" = "1" ]; then
  STOP="${HOLD_STOP:-/tmp/qtrain-hold-stop}"
  echo "[serve-test] HOLD=1: endpoint live at http://192.168.20.139:$PORT (model=$SERVED); touch $STOP to release (capped at 1h — a dead caller must never strand qwen paused)"
  for _ in $(seq 720); do [ -f "$STOP" ] && break; sleep 5; done
  echo "[serve-test] hold released (file or 1h cap)"
fi

# restore happens via trap (delete pod + scale back)
echo "[serve-test] validation done; restoring qwen"
