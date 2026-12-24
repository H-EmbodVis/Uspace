#!/usr/bin/env bash
# Uspace spatial-understanding evaluation: every number of the Uspace rows of paper Tab. 2 and of the per-category
# supplementary tables, for one checkpoint (docs/EVAL.md). Resumable: finished predictions are kept.
#
#   CKPT=<checkpoint> bash scripts/eval_spatial.sh [TASK ...]
#
# TASK (default: all, in this order)
#   prepare    one-time CPU step: VSI-Bench frames + prompts, MindCube-Tiny prompts (scene_recon/semantic/prep_offline_full.py)
#   ost        OST-Bench, official multi-round protocol (1,386 scans / 9,528 questions), official JSON answers + evaluator
#   vsibench   VSI-Bench, official offline protocol (5,130 questions, 32 frames)
#   mindcube   MindCube-Tiny, official raw_qa protocol (1,050 questions)
#   stream3d   Stream3D-Bench, streaming protocol (10,000 questions): NA / MCA + answer-timing accuracy (ATA)
#   judge      Stream3D-Bench open-ended answers, GPT-4o judge with the "fallback" template (needs OPENAI_API_KEY)
#   collect    print the Tab. 2 row and the supplementary columns (always last)
# Env:
#   CKPT                 required: a release directory / HF id (Catalan258/Uspace-4B) or a training checkpoint
#                        (<step dir> or its camera_head.pt); see eval/resolve_ckpt.py
#   USPACE_BASE_MODEL     base MLLM (HF id or local dir), default Qwen/Qwen3.5-4B (Qwen/Qwen3.5-9B for Uspace-9B)
#   OUT                  output dir, default outputs/spatial
#   NUM_GPUS             one inference process per GPU, default 1
#   USPACE_SPATIAL_DATA   benchmark data, default data/spatial; USPACE_OFFICIAL_CODE official repositories, default
#                        third_party; USPACE_STREAM3D_FRAMES Stream3D-Bench frames, default $USPACE_SPATIAL_DATA/Stream3D-Bench/frames
#   OPENAI_API_KEY / OPENAI_BASE_URL / JUDGE_MODEL (default gpt-4o)   for the judge task
#   EXPECT               4b | 9b: compare with the paper rows
#   LIMIT                >0: smoke test (first LIMIT items per offline benchmark, a stratified subset of LIMIT
#                        Stream3D-Bench questions); scores are not comparable with the paper
#   PYTHON               default python
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"
TASKS="${*:-prepare ost vsibench mindcube stream3d judge collect}"
OUT="$(mkdir -p "${OUT:-outputs/spatial}" && cd "${OUT:-outputs/spatial}" && pwd)"
NG="${NUM_GPUS:-1}"
LIMIT="${LIMIT:-0}"
USER_BASE="${USPACE_BASE_MODEL:-${USPACE_BASE_CKPT:-}}"
export USPACE_BASE_CKPT="${USER_BASE:-Qwen/Qwen3.5-4B}"
export SE_CODE_DIR="$REPO/eval"
export PYTHONPATH="$REPO/scene_recon:$REPO/eval${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error PYTHONUNBUFFERED=1
mkdir -p "$OUT/logs"
log() { echo "[eval_spatial] $(date '+%F %T') $*"; }
CKPT_PT=""
if [[ " $TASKS " =~ \ (ost|vsibench|mindcube|stream3d)\  ]]; then
    : "${CKPT:?set CKPT=<release dir | HF id | training step dir | camera_head.pt>}"
    CKPT_PT="$("$PY" "$REPO/eval/resolve_ckpt.py" "$CKPT")"
    read -r BASE_MODE BASE_REC <<<"$("$PY" "$REPO/eval/resolve_ckpt.py" --base "$CKPT")"
    if [ "$BASE_MODE" = forced ]; then
        # merged full-weights release: its llm/ IS the LLM (LoRA merged, trained ViT baked in)
        if [ -n "$USER_BASE" ]; then log "merged full-weights checkpoint: ignoring USPACE_BASE_MODEL / USPACE_BASE_CKPT"; fi
        export USPACE_BASE_CKPT="$BASE_REC"
    elif [ -z "$USER_BASE" ] && [ -n "$BASE_REC" ]; then
        export USPACE_BASE_CKPT="$BASE_REC"   # the base recorded in the checkpoint (e.g. Qwen/Qwen3.5-9B)
    fi
    log "checkpoint $CKPT_PT | base $USPACE_BASE_CKPT | out $OUT"
fi
cd "$REPO/scene_recon"

PREFLIGHT_DONE=0
offline() {  # offline <bench>: NUM_GPUS shards, check, official score
    local b=$1 pids=() i
    if [ $PREFLIGHT_DONE = 0 ]; then   # environment + one prepared input per benchmark, before any model is loaded
        "$PY" -m semantic.eval_offline_full preflight --out_dir "$OUT" --benches "$b" > "$OUT/logs/preflight_$b.log" 2>&1 \
            || { log "preflight failed (see $OUT/logs/preflight_$b.log)"; return 3; }
        PREFLIGHT_DONE=1
    fi
    for i in $(seq 0 $((NG - 1))); do
        CUDA_VISIBLE_DEVICES=$i "$PY" -m semantic.eval_offline_full infer --bench "$b" --model uspace_offline \
            --ckpt "$CKPT_PT" --out_dir "$OUT" --shard "$i/$NG" --limit "$LIMIT" > "$OUT/logs/${b}_s$i.log" 2>&1 &
        pids+=($!)
    done
    for i in "${pids[@]}"; do wait "$i" || true; done
    "$PY" -m semantic.eval_offline_full check --bench "$b" --out_dir "$OUT" --limit "$LIMIT" \
        || { log "$b: missing / failed predictions (see $OUT/logs/${b}_s*.log; rerun to resume)"; return 4; }
    "$PY" -m semantic.eval_offline_full score --bench "$b" --out_dir "$OUT" > "$OUT/logs/${b}_score.log" 2>&1
    tail -n 1 "$OUT/logs/${b}_score.log" | cut -c1-400
}

for t in $TASKS; do
    log "task $t"
    case $t in
    prepare)
        PREP="${USPACE_SPATIAL_PREPARED:-${USPACE_SPATIAL_DATA:-$REPO/data/spatial}/prepared}"
        if [ -s "$PREP/vsibench_full_v1.jsonl" ] && [ -s "$PREP/mindcube_tiny_v1.jsonl" ]; then
            log "prepared inputs found in $PREP"
        else
            "$PY" "$REPO/scene_recon/semantic/prep_offline_full.py" > "$OUT/logs/prepare.log" 2>&1
            tail -n 1 "$OUT/logs/prepare.log"
        fi ;;
    ost|vsibench|mindcube) offline "$t" ;;
    stream3d)
        pids=()
        for i in $(seq 0 $((NG - 1))); do
            CUDA_VISIBLE_DEVICES=$i "$PY" -m semantic.eval_stream infer --bench stream3d --ckpt "$CKPT_PT" \
                --run_dir "$OUT/stream3d" --shard "$i/$NG" --subset "$LIMIT" --code_root "$REPO" \
                > "$OUT/logs/stream3d_s$i.log" 2>&1 &
            pids+=($!)
        done
        for i in "${pids[@]}"; do wait "$i" || { log "stream3d shard failed (see $OUT/logs/stream3d_s*.log)"; exit 4; }; done
        "$PY" -m semantic.eval_stream score --bench stream3d --run_dir "$OUT/stream3d" > "$OUT/logs/stream3d_score.log" 2>&1
        grep -E '"(Overall|ATA_alpha0.5)"' "$OUT/logs/stream3d_score.log" || true ;;
    judge)
        if [ -z "${OPENAI_API_KEY:-}" ]; then log "judge: OPENAI_API_KEY not set, skipped"; continue; fi
        ( cd "$REPO/eval" && "$PY" -m spatial_eval.stream3d_judge --run_dir "$OUT/stream3d" --template fallback \
            --model "${JUDGE_MODEL:-gpt-4o}" ) > "$OUT/logs/stream3d_judge.log" 2>&1
        tail -n 16 "$OUT/logs/stream3d_judge.log" ;;
    collect)
        "$PY" "$REPO/eval/spatial_eval/collect.py" --out_dir "$OUT" ${EXPECT:+--expect "$EXPECT"} ;;
    *) echo "unknown task $t"; exit 2 ;;
    esac
done
log "done -> $OUT"
