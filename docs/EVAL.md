# Evaluation

This page reproduces every Uspace number of the paper: Tab. 1 (depth, point map and camera pose), the supplementary
video-geometry table, Tab. 2 (spatial understanding) and the per-category supplementary spatial tables. One script per
table family runs inference (GPU), scoring (CPU, plus CUDA for the depth metrics) and prints the row next to the
published one:

```bash
CKPT=Catalan258/Uspace-4B EXPECT=4b bash scripts/eval_geometry.sh      # Tab. 1 + supplementary video geometry
CKPT=Catalan258/Uspace-4B EXPECT=4b bash scripts/eval_spatial.sh       # Tab. 2 + supplementary spatial tables
```

`CKPT` is a release directory or Hugging Face id (`Catalan258/Uspace-4B`, `Catalan258/Uspace-9B`), or a training checkpoint
(`checkpoints/step_N/` or its `camera_head.pt`). A release directory is rebuilt once into the training layout that
the evaluation loaders read (`eval/resolve_ckpt.py`, cache `$USPACE_CACHE`, default `~/.cache/uspace`). Set
`EXPECT=9b` for Uspace-9B. The published weights are self-contained (LLM with the LoRA merged in `llm/`), so
`USPACE_BASE_MODEL` is not needed and is ignored; only a *training* checkpoint of Uspace-9B needs
`USPACE_BASE_MODEL=Qwen/Qwen3.5-9B` (Uspace-4B default: `Qwen/Qwen3.5-4B`). The paper numbers were produced with the
unmerged fp32 LoRA; the published merged weights reproduce them up to rounding noise. In the `--expect` comparison
the geometry table (3 decimals, Co3Dv2 2) may show single `NO` cells in the last decimal; the spatial table rounds
to one decimal and is expected to match -- investigate a spatial `NO` rather than dismissing it.
Every task can be run on its own (`bash scripts/eval_geometry.sh co3d51 collect`), is resumable (finished predictions
are kept), and runs `NUM_GPUS` shards in parallel where the benchmark allows it. `LIMIT=<n>` runs a smoke test on the
first `n` items (geometry: inference only; spatial: scores are not comparable).

The numbers in this document were re-scored with the released scorers from the prediction dumps of the paper run;
see "Verification" at the end.

## Environment

```bash
pip install -r requirements-eval.txt           # core pins (transformers 5.2.0, peft 0.19.1, qwen-vl-utils 0.0.14) + the packages below
```

The model code needs the pinned stack of `requirements.txt` (`transformers==5.2.0 tokenizers==0.22.2 peft==0.19.1`).
`requirements-eval.txt` adds:

| Purpose | Packages |
|---|---|
| geometry scorers (G2VLM harness) | `hydra-core omegaconf rootutils opencv-python pandas scipy`, `evo==1.31.0` (video pose), `open3d` (point maps) |
| spatial inference | `qwen_vl_utils==0.0.14` (the version with `image_patch_size`), `flash-linear-attention==0.4.2` (Qwen3.5 linear-attention kernels; the paper runs used them), `decord` |
| spatial scorers | `loguru pyyaml pandas datasets` (VSI-Bench utils), `openai tenacity` (Stream3D-Bench judge) |

All runs of the paper used one NVIDIA 80 GB GPU per process, bf16 weights with the unmerged fp32 LoRA adapter, `sdpa`
attention and greedy decoding. Every image is resized to at most 512 x 512 = 262,144 pixels as in training
(`SCENE_RECON_IMAGE_RESAMPLE=bicubic`, `SCENE_RECON_DEPTH_INTERP=bilinear`, set by the scripts).

## Geometry (Tab. 1, supplementary video geometry)

### Harness

All geometry metrics are computed by the reconstruction-evaluation harness of
[G2VLM](https://github.com/InternRobotics/G2VLM) (`eval_code/recons`, commit `bb37153`), with a small overlay that
lets it score predictions dumped to disk by Uspace instead of calling a model inline. No metric, alignment or
data-loading code is changed; [the overlay README](../eval/geometry/g2vlm_overlay/README.md) lists the changes. The reconstruction harness and adapted files use [CC BY-NC-SA 4.0](../eval/geometry/g2vlm_overlay/LICENSE).

```bash
bash eval/geometry/install_harness.sh third_party/G2VLM        # clone, pin, copy the overlay, data -> datas link
export G2VLM_RECONS_ROOT=$PWD/third_party/G2VLM/eval_code/recons
```

Benchmark data go to `$G2VLM_RECONS_ROOT/datas/` (or set `USPACE_GEO_DATA=<dir>`; the script then links
`datas -> <dir>`). The harness configs resolve every dataset relative to the harness root.

### Data

Run the harness download / preparation scripts from `$G2VLM_RECONS_ROOT` (they write to `data/`, which links to
`datas/`):

| Benchmark | Preparation | Layout under `datas/` |
|---|---|---|
| Sintel (mono depth, video depth, video pose) | `bash datasets/preprocess/prepare_sintel.sh` (training images + depth + cameras) | `sintel/training/{final,depth,camdata_left}/<seq>/` |
| NYU-v2 (mono depth) | `bash datasets/preprocess/prepare_nyuv2.sh` (654 val images) | `nyu-v2/val/{nyu_images,nyu_depths}/` |
| ETH3D (point map) | `bash datasets/preprocess/prepare_eth3d.sh` | `eth3d/<scene>/...` |
| 7-Scenes (point map) | `bash datasets/preprocess/prepare_7scenes.sh` (also `scene_recon/bench/prep_7scenes_projdepth.py --root datas/7scenes`, the same projected depth `*.depth.proj.png` without skimage) | `7scenes/<scene>/seq-XX/` |
| TUM-dynamics (video pose) | `bash datasets/preprocess/prepare_tum.sh` (8 fr3 sitting / walking sequences, `rgb_90`) | `tum/<seq>/{rgb_90,groundtruth_90.txt}` |
| KITTI (video depth) | `bash datasets/preprocess/prepare_kitti.sh` (MonST3R preprocessing: 13 annotated validation drives, the first 110 depth frames of `image_02`, 1,269 frames, uncropped) | `kitti/depth_selection/val_selection_cropped/{image_gathered,groundtruth_depth_gathered}/<drive>_02/` |
| Co3Dv2 (camera pose) | download the official [Co3Dv2](https://github.com/facebookresearch/co3d) (all 51 categories, single-sequence subsets are not enough) to `datas/co3dv2/data/`, then `python datasets/preprocess/prepare_co3dv2.py --category all --co3d_v2_dir datas/co3dv2/data --output_dir datas/co3dv2/annotations_all51` (test split of `set_lists_fewview_dev.json`, min quality 0.5) | `co3dv2/data/<category>/<seq>/images/frameXXXXXX.jpg`, `co3dv2/annotations_all51/<category>_test.jgz` |
| ScanNet-v2 (video depth, video pose) | official [ScanNet](http://www.scan-net.org/) `scans_test` (`.sens`), then `python eval/geometry/prepare_scannet.py --sens_root <ScanNet>/scans_test --out datas/scannetv2` (or `--sens_tar scans_test.tar`) | `scannetv2/<scene>/{color_90,depth_90,pose_90.txt}` |

Frozen inputs shipped in the repository (paths relative to `datas/`):

| File | Content |
|---|---|
| `eval/geometry/manifests/co3d51.json` | Co3Dv2 all 51 categories: 2,508 test sequences, ten randomly ordered views per sequence (seed 42) |
| `eval/geometry/manifests/{sintel,kitti}_video.json` | video-depth frame lists (Sintel 14 sequences / 643 frames, KITTI 13 / 1,269) in temporal order |
| `eval/geometry/manifests/scannet_video.json` | ScanNet-v2 scene0707_00 ... scene0806_00, frames 0, 3, ..., 267 (90 per scene) |
| `eval/geometry/manifests/mv.json` | ETH3D and 7-Scenes views of every point-map sequence, in harness order |
| `eval/geometry/g2vlm_overlay/datasets/seq-id-maps/` | `ETH3D_mv-recon_seq-id-map-kf5.json` (13 sequences), `7scenes_mv-recon_seq-id-map-kf40.json` (18 sequences, 13-25 views) |

### Commands, protocol and expected numbers

`bash scripts/eval_geometry.sh <task>`; all outputs under `$OUT` (default `outputs/geometry`), the collected row in
`$OUT/scores/<NAME>_paper_geometry.tsv`. Runtimes are for Uspace-4B on one 80 GB GPU.

| Task | Inference | Scoring | Protocol | Uspace-4B (paper) |
|---|---|---|---|---|
| `mono` | ~5 min | ~1 min (CUDA) | one image per forward (`scene_recon/bench/infer_monodepth_g2vlm.py`), harness `monodepth/eval.py`: per-image scale fit (IRLS) | Tab. 1 Mono depth, Sintel AbsRel / δ1 **0.326 / 0.568**, NYU-v2 **0.083 / 0.928** |
| `pointmap` | ~4 min | ~30 min (CPU, open3d) | one forward over the keyframes (ETH3D every 5th image, 7-Scenes every 40th), point maps from the predicted cameras and depth, causal per-frame scale (`eval/geometry/mv_predpose.py`); harness `mv_recon/eval.py`: Umeyama Sim(3) + ICP, mean over sequences | Tab. 1 Point map, ETH3D Acc / Comp **0.817 / 0.847**, 7-Scenes **0.042 / 0.029** |
| `co3d51` | ~30 min | ~1 min (CPU) | one forward over the ten views of the frozen map (`eval/geometry/infer_suite.py`), all 51 categories; `eval/geometry/score_co3d51.py`: harness `relpose.metric`, per pair max(rotation, translation-direction) angle, 45 pairs per sequence, pooled over all 112,860 pairs, AUC at 30° | Tab. 1 Camera pose, Co3Dv2 RRA@30 / RTA@30 / AUC@30 **97.93 / 94.11 / 75.80** |
| `videopose` | ~2 min | ~1 min (CPU) | every frame in temporal order, one causal forward per sequence (`scene_recon/bench/infer_relpose_distance.py`); harness `relpose/eval_dist.py`: evo Sim(3)-aligned ATE and rotational RPE (degrees), mean over sequences | Tab. 1 Video pose, Sintel ATE / RPE_r **0.168 / 0.699**; supplementary table, TUM-dynamics **0.056 / 0.669** |
| `sintel` | ~5 min | ~1 min (CUDA) | every frame in temporal order, one causal forward per sequence, depth of frame t with its own predicted scale (`infer_suite.py`); harness `videodepth/eval.py` through `eval/geometry/score_video_depth.py`: ONE scale-and-shift per sequence, metrics weighted by valid pixels | supplementary video-depth table, Sintel AbsRel / δ1 **0.322 / 0.590** |
| `kitti` | ~6 min | ~2 min (CUDA) | as `sintel` | Tab. 1 Video depth, KITTI **0.077 / 0.944** |
| `scannet` | ~12 min | ~10 min | one causal forward per scene gives depth and pose; depth as `sintel` (ScanNet depth in mm, 0 = invalid, max 70 m); pose with `eval/geometry/score_scannet_pose.py` (the same evo ATE / RPE; frames whose GT pose is invalid, e.g. 3 frames of scene0711_00, are removed from both trajectories after inference) | Tab. 1 Video depth ScanNet **0.056 / 0.964**; Video pose ScanNet ATE / RPE_r **0.065 / 0.767** |
| `collect` | | | gathers all columns, `EXPECT=4b\|9b` adds the paper row and a match flag | |

Uspace-9B (paper): Sintel mono 0.365 / 0.568, NYU-v2 0.085 / 0.923, ScanNet video depth 0.057 / 0.967, Sintel video
depth 0.314 / 0.567, KITTI 0.076 / 0.941, Co3Dv2 97.67 / 93.88 / 74.78, ScanNet video pose 0.064 / 0.772, Sintel
0.179 / 0.699, TUM-dynamics 0.051 / 0.625, ETH3D 0.790 / 0.718, 7-Scenes 0.044 / 0.028.

Notes that matter for exact numbers:

* The depth metrics run on CUDA inside the harness (`use_gpu: True`), as in the paper. `SCORE_CPU=1` uses the
  harness's CPU path; it gives identical video-depth and NYU-v2 numbers but Sintel mono depth moves from 0.326 / 0.568
  to 0.328 / 0.567 (the per-image IRLS scale fit is sensitive to float32 reduction order on some Sintel frames).
* Video depth uses `scale&shift` (the harness default, the paper setting); `score_video_depth.py` also writes the
  `scale`-only control. Depth predictions are the causal metric depth: frame t uses only frames up to t.
* The point-map numbers use the predicted cameras (no GT camera is used anywhere at inference), with the scale of each
  frame from that frame (`--modes causal`, the default; `offline` = last-frame scale, a diagnostic).
* All Co3Dv2 rows of the paper share the frozen ten-view map in `manifests/co3d51.json`; the harness's own
  10-category Co3Dv2 run (`relpose/eval_angle.py`) is not the paper protocol.

## Spatial understanding (Tab. 2, supplementary spatial tables)

### Data and official code

Set `USPACE_SPATIAL_DATA` (default `data/spatial`) and `USPACE_OFFICIAL_CODE` (default `third_party`):

| Benchmark | Download (Hugging Face dataset @ revision used) | Layout under `$USPACE_SPATIAL_DATA` |
|---|---|---|
| VSI-Bench | `nyu-visionx/VSI-Bench` @ `3a6a1cf9`; unzip `arkitscenes.zip scannet.zip scannetpp.zip` | `VSI-Bench/{test.jsonl,test_debiased.parquet,<dataset>/<scene>.mp4}` |
| MindCube-Tiny | `MLL-Lab/MindCube` (`data.zip`: `raw/MindCube_tinybench.jsonl`, sha256 `0289eb82...`, and the images) | `MindCube/{raw,other_all_image,...}` |
| OST-Bench | `rbler/OST-Bench` @ `88dbc156`; unzip `img.zip` | `OST-Bench/{OST_bench.json,image_upload/<scan_id>/...}` |
| Stream3D-Bench | `JonnyYu828/Stream3D-Bench` @ `35d05074` (`stream3d_bench.json`, 10,000 questions) | `Stream3D-Bench/stream3d_bench.json`, frames in `Stream3D-Bench/frames/` (or `USPACE_STREAM3D_FRAMES`) |

Official repositories, cloned into `$USPACE_OFFICIAL_CODE` (their prompt builders, evaluators and metric scripts are
imported unchanged):

```bash
git clone https://github.com/vision-x-nyu/thinking-in-space   && git -C thinking-in-space checkout 51e089c3
git clone https://github.com/mll-lab-nu/MindCube             && git -C MindCube checkout b8b7062a
git clone https://github.com/OpenRobotLab/OST-Bench          && git -C OST-Bench checkout d393d393
git clone https://github.com/hanxunyu/Stream3D-VLM           && git -C Stream3D-VLM checkout 6a7929a1
```

One-time preparation:

1. MindCube-Tiny raw-QA prompts with the official pipeline (from `$USPACE_OFFICIAL_CODE/MindCube`, with its `data/raw`
   pointing at the downloaded data):
   ```bash
   python scripts/data_processing.py --input data/raw/MindCube_tinybench.jsonl --task full_pipeline
   python scripts/generate_prompts.py --input data/scaffold/all/MindCube_tinybench.jsonl --task raw_qa \
       --output data/prompts/general/MindCube_tinybench_raw_qa.jsonl
   mkdir -p $USPACE_SPATIAL_DATA/prepared/mindcube
   cp data/prompts/general/MindCube_tinybench_raw_qa.jsonl $USPACE_SPATIAL_DATA/prepared/mindcube/
   ```
   (1,050 lines; the file of the paper runs has sha256 `fa6d1eeb58110dd483b163e8535e854e6a08361e120ad9ccdf7aed7e500cc222`.)
2. `bash scripts/eval_spatial.sh prepare` (CPU, `scene_recon/semantic/prep_offline_full.py`): decodes the 32 VSI-Bench
   frames of every video (`np.linspace(0, n-1, 32, dtype=int)`, decord) to lossless PNG and writes the official
   prompts of both offline benchmarks to `$USPACE_SPATIAL_DATA/prepared/`.
3. Stream3D-Bench frames at 1 fps (39,652 frames: ScanNet `.sens` color frames, ScanNet++ iPhone video frames, CA-1M
   validation images):
   ```bash
   python eval/spatial_eval/prepare_stream3d_frames.py --bench_json $USPACE_SPATIAL_DATA/Stream3D-Bench/stream3d_bench.json \
       --out_root $USPACE_SPATIAL_DATA/Stream3D-Bench/frames --scannet_scans <ScanNet-v2>/scans \
       --scannetpp_root <ScanNet++>/data --ca1m_dir <dir with ca1m-val-<video>.tar>
   ```
   It writes `frames/VERIFY.json` (`complete: true` when every referenced frame is present).

### Commands, protocol and expected numbers

`bash scripts/eval_spatial.sh <task>`; outputs under `$OUT` (default `outputs/spatial`), the collected row in
`$OUT/uspace_tab2.json`. GPU-hours are for Uspace-4B (80 GB GPUs; the paper runs used 8 shards).

| Task | GPU time | Protocol | Uspace-4B (paper) |
|---|---|---|---|
| `ost` | ~5 GPU-h | OST-Bench official multi-round protocol (`eval/spatial_eval/bench/ostbench.py`): one dialogue per scan, every round appends its new images (128-256 visual tokens each) and question, the model's own earlier answers stay in the history, `add_vision_id`; the official `OST_evaluator.py` parses the official `{answer, reason}` JSON answers of all 9,528 questions | Tab. 2 OST-Bench Avg / State / Info / AO **65.9 / 64.4 / 80.6 / 54.0**; supplementary JUD. / TEMP. / CNT. / EST. **77.4 / 51.7 / 76.8 / 52.7** |
| `vsibench` | ~2.5 GPU-h | official offline protocol: 32 uniformly sampled frames with their timestamps, official thinking-in-space prompts, max 16 new tokens; official `vsibench_process_results` / `vsibench_aggregate_results` (Rel. Dir. = mean of its three levels; Num. = mean of the 4 numerical tasks, MC = mean of the 4 multiple-choice tasks) | Tab. 2 VSI-Bench Avg / Num. / MC **74.2 / 74.5 / 74.0**; supplementary: debiased 68.2, Obj. Count 76.2, Abs. Dist. 63.9, Obj. Size 77.3, Room Size 80.7, Rel. Dist. 75.8, Rel. Dir. 88.7, Route Plan 45.4, Appr. Order 86.1 |
| `mindcube` | ~0.2 GPU-h | MindCube-Tiny, 1,050 questions, official raw-QA prompts, views 1..N at most 480 x 480 pixels, max 1,024 new tokens; official `src/evaluation/evaluator.py` | Tab. 2 MindCube-Tiny Avg / Rot. / Among / Around **88.8 / 67.5 / 95.2 / 90.4** |
| `stream3d` | ~6 GPU-h | streaming protocol (`scene_recon/semantic/eval_stream.py`): each question is one stream with frames at 1 fps from t = 0, the question is attached to the frame at its query time; Silence before it; from the query frame on Uspace decides at every frame whether to respond (a response is forced at the last frame if it is still silent); questions of one video share the stream prefix. NA and MCA with the official `compute_score-NA+MCA.py`, ATA with the official `compute_answer-timing-accuracy.py` (β = 0.5) | Tab. 2 Stream3D-Bench ATA **96.1**; supplementary NA / MCA: Bwd. 57.0 / 78.8, RT 66.7 / 71.2, Fwd. 61.8 / 83.3 |
| `judge` | API, ~4 min | open-ended answers (3,468) judged by GPT-4o with the official `compute_score-OEA.py` (temperature 0, max 200 tokens) and its default inline template (`--template fallback`; the strict `scripts/eval/promp4eval.txt` is `--template shipped`); needs `OPENAI_API_KEY` (and `OPENAI_BASE_URL` for any OpenAI-compatible endpoint); judgements are cached in `stream3d/oea_judge/` | supplementary OEA Bwd. / RT / Fwd. **57.1 / 64.3 / 67.7**; Tab. 2 Stream3D-Bench Avg (9 cells) / Bwd. / RT / Fwd. (3 cells each) **67.5 / 64.3 / 67.4 / 70.9** |
| `collect` | | prints all columns, `EXPECT=4b\|9b` adds the paper rows and a match flag | |

Uspace-9B (paper Tab. 2): OST-Bench 66.3 / 62.6 / 82.4 / 54.9, Stream3D-Bench 67.2 / 63.6 / 68.7 / 69.3, ATA 96.1,
VSI-Bench 74.0 / 74.0 / 74.1, MindCube-Tiny 92.5 / 82.5 / 95.8 / 92.4.

Notes that matter for exact numbers:

* Offline benchmarks (VSI-Bench, MindCube-Tiny, OST-Bench) run through `scene_recon/semantic/offline_chat.py`: the
  Qwen3.5 chat template in non-thinking mode, the checkpoint's LoRA (the paper runs: unmerged fp32; the published
  weights: merged), trained vision encoder and StreamLink,
  and its training input format (video frames are fed as per-frame images, each followed by one `<camera>` token).
  The question follows the last frame. Generation stops at `<|im_end|>`.
* Stream3D-Bench uses the streaming engine `scene_recon/semantic/engine.py` with the checkpoint's state head
  (`sem_state.pt`), max 512 new tokens per answer.
* The OEA judge is the only step that depends on an external service: the paper run judged all 3,468 answers with
  GPT-4o (no failures); a different GPT-4o snapshot can move the three OEA cells slightly. Report the template
  (`fallback`) with any Stream3D-Bench average.

## Verification on the paper predictions

The released scorers were run on CPU on the prediction dumps of the Uspace-4B paper run (no inference), and give the
published values (Sintel mono depth needs the CUDA scorer, see the geometry notes; ETH3D / 7-Scenes were not re-scored
because the point-map dumps were not kept):

| Benchmark | Released scorer | Paper |
|---|---|---|
| Co3Dv2 all 51 | 97.926 / 94.111 / 75.797 (identical to the paper run's score file) | 97.93 / 94.11 / 75.80 |
| ScanNet video pose | 0.06501 / 0.7670 (per-sequence differences < 1e-15) | 0.065 / 0.767 |
| Sintel / TUM-dynamics video pose | 0.16753 / 0.6986, 0.05609 / 0.6694 (identical) | 0.168 / 0.699, 0.056 / 0.669 |
| NYU-v2 mono depth (CPU path) | 0.0825 / 0.9278 | 0.083 / 0.928 |
| Sintel video depth (CPU path) | 0.3219 / 0.5896 (equal to the CUDA run to 1e-8) | 0.322 / 0.590 |
| KITTI video depth (CPU path) | 0.0769 / 0.9441 (equal to the CUDA run to 1e-8) | 0.077 / 0.944 |
| ScanNet video depth (CPU path, 3 of 100 scenes) | per-sequence metrics equal to the CUDA run | 0.056 / 0.964 |
| VSI-Bench | 74.25 (Num. 74.51, MC 73.99), debiased 68.19 | 74.2 / 74.5 / 74.0, 68.2 |
| MindCube-Tiny | 88.76 / 67.5 / 95.17 / 90.4 | 88.8 / 67.5 / 95.2 / 90.4 |
| OST-Bench | 65.88 / 64.42 / 80.63 / 53.98 | 65.9 / 64.4 / 80.6 / 54.0 |
| Stream3D-Bench (cached judgements) | Avg 67.53, Bwd. 64.29, RT 67.38, Fwd. 70.91, ATA 96.06 | 67.5 / 64.3 / 67.4 / 70.9 / 96.1 |
