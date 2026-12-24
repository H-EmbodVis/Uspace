#!/usr/bin/env bash
# Uspace geometry evaluation: every number of the Uspace rows of paper Tab. 1 and of the supplementary video-geometry
# table, for one checkpoint (docs/EVAL.md). Inference on GPU, scoring on CPU (the depth metrics run on CUDA inside the
# harness unless SCORE_CPU=1). Resumable: finished predictions are kept.
#
#   CKPT=<checkpoint> bash scripts/eval_geometry.sh [TASK ...]
#
# TASK (default: all, in this order)
#   mono       monocular depth, Sintel + NYU-v2 (one image per forward, per-image scale alignment)
#   pointmap   point maps, ETH3D (keyframe every 5) + 7-Scenes (every 40): predicted cameras + depth, causal scale
#   co3d51     camera pose, Co3Dv2 all 51 categories (2,508 sequences, frozen seed-42 map of 10 views)
#   videopose  video pose, Sintel + TUM-dynamics (all frames in temporal order, Sim(3) ATE / RPE)
#   sintel     video depth, Sintel (one scale-and-shift per sequence)
#   kitti      video depth, KITTI (MonST3R preprocessing, 13 drives / 1,269 frames)
#   scannet    video depth + video pose, ScanNet-v2 test (100 scenes x 90 frames)
#   collect    gather everything into <OUT>/scores/<NAME>_paper_geometry.tsv (always run last)
# Env:
#   CKPT                 required: a release directory / HF id (Catalan258/Uspace-4B) or a training checkpoint
#                        (<step dir> or its camera_head.pt); see eval/resolve_ckpt.py
#   USPACE_BASE_MODEL     base MLLM (HF id or local dir), default Qwen/Qwen3.5-4B (Qwen/Qwen3.5-9B for Uspace-9B)
#   NAME                 model name in the output files, default uspace
#   OUT                  output dir, default outputs/geometry
#   G2VLM_RECONS_ROOT    the G2VLM harness with the Uspace overlay (eval/geometry/install_harness.sh),
#                        default third_party/G2VLM/eval_code/recons
#   USPACE_GEO_DATA       benchmark data in the harness layout, default $G2VLM_RECONS_ROOT/datas (if set elsewhere,
#                        $G2VLM_RECONS_ROOT/datas is created as a symlink to it)
#   CO3D_ANNOTATIONS     Co3Dv2 test annotations of all 51 categories, default $USPACE_GEO_DATA/co3dv2/annotations_all51
#   NUM_GPUS             GPUs for the sharded tasks (co3d51 sintel kitti scannet), default 1
#   EXPECT               4b | 9b: compare the collected row with the paper row
#   LIMIT                >0: smoke test, inference only on the first LIMIT sequences / images (no scoring)
#   SCORE_CPU            1: depth metrics on CPU (default: CUDA, as the paper runs)
#   SCORE_THREADS        CPU threads per scorer, default 8
#   PYTHON               default python
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"
: "${CKPT:?set CKPT=<release dir | HF id | training step dir | camera_head.pt>}"
CKPT_PT="$("$PY" "$REPO/eval/resolve_ckpt.py" "$CKPT")"
NAME="${NAME:-uspace}"
OUT="$(mkdir -p "${OUT:-outputs/geometry}" && cd "${OUT:-outputs/geometry}" && pwd)"
R="$(cd "${G2VLM_RECONS_ROOT:-$REPO/third_party/G2VLM/eval_code/recons}" 2>/dev/null && pwd)" || {
    echo "G2VLM harness not found (run eval/geometry/install_harness.sh, then set G2VLM_RECONS_ROOT)"; exit 2; }
[ -d "$R/configs" ] || { echo "$R is not the G2VLM eval_code/recons directory"; exit 2; }
if [ -n "${USPACE_GEO_DATA:-}" ]; then
    DATA="$(cd "$USPACE_GEO_DATA" && pwd)"
    if [ ! -e "$R/datas" ]; then ln -s "$DATA" "$R/datas"; fi
    [ "$(cd "$R/datas" && pwd -P)" = "$(cd "$DATA" && pwd -P)" ] || {
        echo "$R/datas exists and is not USPACE_GEO_DATA=$DATA (the harness configs read datas/)"; exit 2; }
fi
DATA="$R/datas"
[ -d "$DATA" ] || { echo "no benchmark data at $DATA (docs/EVAL.md, or set USPACE_GEO_DATA)"; exit 2; }
[ -e "$R/data" ] || ln -s datas "$R/data"   # the harness video-pose config reads data/, the others datas/
CO3D_ANN="${CO3D_ANNOTATIONS:-$DATA/co3dv2/annotations_all51}"
NG="${NUM_GPUS:-1}"
LIMIT="${LIMIT:-0}"
ST="${SCORE_THREADS:-8}"
CPU=(); [ "${SCORE_CPU:-0}" = 1 ] && CPU=(--cpu)
USER_BASE="${USPACE_BASE_MODEL:-${USPACE_BASE_CKPT:-}}"
read -r BASE_MODE BASE_REC <<<"$("$PY" "$REPO/eval/resolve_ckpt.py" --base "$CKPT")"
if [ "$BASE_MODE" = forced ]; then
    # merged full-weights release: its llm/ IS the LLM (LoRA merged, trained ViT baked in)
    if [ -n "$USER_BASE" ]; then echo "[eval_geometry] merged full-weights checkpoint: ignoring USPACE_BASE_MODEL / USPACE_BASE_CKPT"; fi
    export USPACE_BASE_CKPT="$BASE_REC"
elif [ -z "$USER_BASE" ] && [ -n "$BASE_REC" ]; then
    export USPACE_BASE_CKPT="$BASE_REC"   # the base recorded in the checkpoint (e.g. Qwen/Qwen3.5-9B)
else
    export USPACE_BASE_CKPT="${USER_BASE:-Qwen/Qwen3.5-4B}"
fi
export G2VLM_RECONS_ROOT="$R" USPACE_GEO_DATA="$DATA"
export SCENE_RECON_IMAGE_RESAMPLE=bicubic SCENE_RECON_DEPTH_INTERP=bilinear   # the checkpoint's training setting
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
TASKS="${*:-mono pointmap co3d51 videopose sintel kitti scannet collect}"
WRAP=("$PY" "$REPO/scene_recon/run_qwen35.py")
G="$REPO/eval/geometry"
mkdir -p "$OUT/logs" "$OUT/scores"
log() { echo "[eval_geometry] $(date '+%F %T') $*"; }
log "checkpoint $CKPT_PT | base $USPACE_BASE_CKPT | harness $R | out $OUT"
LIM_SEQ=(); LIM_IMG=()
if [ "$LIMIT" -gt 0 ]; then LIM_SEQ=(--limit_seqs "$LIMIT"); LIM_IMG=(--limit_imgs "$LIMIT"); fi

sharded() {  # sharded <task>: infer_suite.py on NUM_GPUS processes
    local t=$1 pids=() i lim=()
    [ "$LIMIT" -gt 0 ] && lim=(--limit "$LIMIT")
    for i in $(seq 0 $((NG - 1))); do
        CUDA_VISIBLE_DEVICES=$i "${WRAP[@]}" "$G/infer_suite.py" --ckpt "$CKPT_PT" --task "$t" --name "$NAME" \
            --out_dir "$OUT" --recons_root "$R" --shard "$i/$NG" ${lim[@]+"${lim[@]}"} > "$OUT/logs/infer_${t}_s$i.log" 2>&1 &
        pids+=($!)
    done
    for i in "${pids[@]}"; do wait "$i" || { log "$t inference failed (see $OUT/logs/infer_${t}_s*.log)"; return 1; }; done
}
scorer() { OMP_NUM_THREADS=$ST MKL_NUM_THREADS=$ST OPENBLAS_NUM_THREADS=$ST "$@"; }
harness() { scorer "$PY" "$G/run_harness.py" --recons_root "$R" "$@"; }
smoke() { [ "$LIMIT" -gt 0 ] && log "$1: LIMIT=$LIMIT smoke run, inference only (the scorers need every sequence)"; }

for t in $TASKS; do
    log "task $t"
    case $t in
    mono)
        CUDA_VISIBLE_DEVICES=0 "${WRAP[@]}" "$REPO/scene_recon/bench/infer_monodepth_g2vlm.py" --ckpt "$CKPT_PT" \
            --recons_root "$R" --datasets sintel,nyu-v2 --model_name "$NAME" --out_root "$OUT/monodepth" \
            ${LIM_SEQ[@]+"${LIM_SEQ[@]}"} ${LIM_IMG[@]+"${LIM_IMG[@]}"} > "$OUT/logs/infer_mono.log" 2>&1
        smoke $t && continue
        harness ${CPU[@]+"${CPU[@]}"} monodepth/eval.py evaluation=monodepth "++eval_models=[$NAME]" \
            "++eval_datasets=[sintel,nyu-v2]" "++output_dir=$OUT/monodepth" > "$OUT/logs/score_mono.log" 2>&1 ;;
    pointmap)
        CUDA_VISIBLE_DEVICES=0 "${WRAP[@]}" "$G/mv_predpose.py" --ckpt "$CKPT_PT" --recons_root "$R" --name "$NAME" \
            --out_root "$OUT/mv_recon_pred" --datasets ETH3D,7scenes-dense --limit "$LIMIT" > "$OUT/logs/infer_pointmap.log" 2>&1
        smoke $t && continue
        MV_RECON_PRED_ROOT="$OUT/mv_recon_pred" harness mv_recon/eval.py evaluation=mv_recon \
            "++eval_models=[${NAME}_predpose_causal]" "++eval_datasets=[ETH3D,7scenes-dense]" \
            "++output_dir=$OUT/mv_recon" > "$OUT/logs/score_pointmap.log" 2>&1 ;;
    co3d51)
        sharded co3d51
        smoke $t && continue
        scorer "$PY" "$G/score_co3d51.py" --pred_root "$OUT/relpose_pred" --name "$NAME" --annotations "$CO3D_ANN" \
            --recons_root "$R" --out_dir "$OUT/scores" > "$OUT/logs/score_co3d51.log" 2>&1 ;;
    videopose)
        CUDA_VISIBLE_DEVICES=0 "${WRAP[@]}" "$REPO/scene_recon/bench/infer_relpose_distance.py" --ckpt "$CKPT_PT" \
            --recons_root "$R" --datasets sintel,tum --model_name "$NAME" --out_root "$OUT/relpose_pred" \
            ${LIM_SEQ[@]+"${LIM_SEQ[@]}"} > "$OUT/logs/infer_videopose.log" 2>&1
        smoke $t && continue
        rm -rf "$OUT/relpose-distance/$NAME"   # eval_dist.py appends per-sequence rows there
        RELPOSE_PRED_ROOT="$OUT/relpose_pred" harness relpose/eval_dist.py evaluation=relpose-distance \
            "++eval_models=[$NAME]" "++eval_datasets=[sintel,tum]" "++output_dir=$OUT/relpose-distance" \
            > "$OUT/logs/score_videopose.log" 2>&1 ;;
    sintel|kitti|scannet)
        sharded $t
        smoke $t && continue
        ds=$t; [ $t = scannet ] && ds=scannetv2
        for al in "scale&shift" scale; do
            scorer "$PY" "$G/score_video_depth.py" --pred_root "$OUT/videodepth" --name "$NAME" --dataset $ds \
                --align "$al" --recons_root "$R" --out_dir "$OUT/scores/videodepth" ${CPU[@]+"${CPU[@]}"} \
                > "$OUT/logs/score_vd_${t}_${al/&/_}.log" 2>&1
        done
        if [ $t = scannet ]; then
            OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 "$PY" "$G/score_scannet_pose.py" --pred_root "$OUT/scannet_poses" \
                --name "$NAME" --recons_root "$R" --out_dir "$OUT/scores" \
                > "$OUT/logs/score_scannet_pose.log" 2>&1
        fi ;;
    collect)
        "$PY" "$G/collect.py" --out_dir "$OUT" --name "$NAME" ${EXPECT:+--expect "$EXPECT"} ;;
    *) echo "unknown task $t"; exit 2 ;;
    esac
done
log "done -> $OUT/scores"
