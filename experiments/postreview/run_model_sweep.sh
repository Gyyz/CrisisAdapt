#!/bin/bash
# Run the post-review evaluation for a list of models, one after another, on
# the given GPUs (several GPUs = tensor parallel). Several copies can share one
# job list: each job is claimed with a lock directory before it runs, so a job
# runs once. A job whose server fails to start keeps its lock (marked failed).
#   run_model_sweep.sh <gpus> <port> <job> [<job> ...]
#   gpus: "0" or "3,4"        job: <hf_id>[:<seed>[:<dtype>[:<quantization>]]]
#   (seed 1, $DEFAULT_DTYPE or float16, and no quantization by default; e.g. Qwen/Qwen3.8-27B:1:bfloat16:fp8)
# Models with a thinking mode (Qwen3 and later) are served with it switched off;
# multimodal checkpoints (Qwen3.5 and later) are served as text-only models.
# Whitespace in constrained JSON is disabled (see run_online_eval.py). The context is
# 16384 tokens: the client reserves 4096 output tokens, and with 8192 some prompts
# (long for tokenizers other than Qwen's) were rejected by the server.
# Results: $RESULTS_DIR (default eval/results_models)/<model>[_seed<n>].json, plus
# <same>.server.json describing how the model was served. A job whose result file
# exists is skipped, so give a new RESULTS_DIR to rerun on changed code.
# Set VLLM_BIN to use another vLLM build.
set -u
GPUS=$1; PORT=$2; shift 2
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
LOG=${SWEEP_LOG_DIR:-/tmp}; VLLM=${VLLM_BIN:-$HOME/.local/bin/vllm}
TP=$(echo "$GPUS" | tr ',' '\n' | wc -l)
RES=${RESULTS_DIR:-eval/results_models}
for JOB in "$@"; do
  IFS=: read -r MODEL SEED DTYPE QUANT <<< "$JOB"; SEED=${SEED:-1}; DTYPE=${DTYPE:-${DEFAULT_DTYPE:-float16}}
  SHORT=$(basename "$MODEL"); NAME=$SHORT; [ "$SEED" != 1 ] && NAME=${SHORT}_seed$SEED
  OUT=$RES/$NAME.json
  [ -f "$OUT" ] && { echo "$NAME: already done"; continue; }
  mkdir -p $RES/.locks
  mkdir "$RES/.locks/$NAME" 2>/dev/null || { echo "$NAME: claimed by another worker"; continue; }
  echo "gpus $GPUS" > "$RES/.locks/$NAME/owner"
  while [ -f "$LOG/dl_$SHORT.pending" ]; do sleep 15; done
  [ -f "$LOG/dl_$SHORT.failed" ] && { echo "$NAME: download failed, skipped"; continue; }
  # wait until the GPUs are free (the previous server may still be releasing memory)
  until [ "$(/usr/bin/nvidia-smi -i "$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 2000 ]; do sleep 5; done
  EXTRA=()
  [ -n "${QUANT:-}" ] && EXTRA+=(--quantization "$QUANT")
  case "$SHORT" in Qwen3*|Qwen4*) EXTRA+=(--default-chat-template-kwargs '{"enable_thinking": false}');; esac
  case "$SHORT" in Qwen3.[5-9]*|Qwen4*|gemma-3*) EXTRA+=(--language-model-only);; esac
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPUS "$VLLM" serve "$MODEL" --host 127.0.0.1 --port "$PORT" \
      --dtype "$DTYPE" --tensor-parallel-size "$TP" --max-model-len 16384 \
      --structured-outputs-config.backend xgrammar --structured-outputs-config.disable_any_whitespace true \
      "${EXTRA[@]}" > "$LOG/server_$NAME.log" 2>&1 &
  SRV=$!
  until curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
    kill -0 $SRV 2>/dev/null || { echo "$NAME: server failed to start"; touch "$RES/.locks/$NAME/failed"; continue 2; }
    sleep 5
  done
  VER=$("$VLLM" --version 2>/dev/null | tail -1)
  printf '{"model": "%s", "seed": %s, "dtype": "%s", "tensor_parallel": %s, "max_model_len": 16384, "vllm": "%s", "extra_args": "%s"}\n' \
      "$MODEL" "$SEED" "$DTYPE" "$TP" "$VER" "${EXTRA[*]//\"/\\\"}" > "$RES/$NAME.server.json"
  LLM_SEED=$SEED LLM_BASE_URL="http://127.0.0.1:$PORT/v1" LLM_MODEL="$MODEL" LLM_TIMEOUT=900 \
      python3 experiments/postreview/run_online_eval.py --out "$OUT" --workers 8 > "$LOG/eval_$NAME.log" 2>&1
  RC=$?; echo "$NAME: eval exit $RC"; [ $RC -ne 0 ] && touch "$RES/.locks/$NAME/failed"
  kill $SRV; wait $SRV 2>/dev/null
done
