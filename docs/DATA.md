# Training data

Uspace is trained in one stage on two kinds of data:

* **Geometry**: video windows with per-frame camera poses and depth from 36 public datasets (43 training lists,
  190.8K unique sequences, 1.80M weighted entries per epoch).
* **Language**: a fixed corpus of 995K spatial and general instruction samples, each used exactly once.

Every scene of the evaluation benchmarks is removed from both (see [Test-scene exclusion](#test-scene-exclusion)).

The trainer never reads raw dataset files directly through hard-coded locations. It reads *index files* (one JSON
line per training sample) whose entries point at image / depth files under one data root, `$USPACE_DATA_ROOT`.
The training indexes used in the paper are not bundled or available for download here. Obtain images and depth maps from the original datasets under their respective licenses. Most sources also require the extractors in `data_process/`.

**Reproduction limits.** The original filtered indexes, quality scans, some depth packs and their builders are unavailable. Rebuilding the data can change sample selection and order.

## Directory layout

```
$USPACE_DATA_ROOT/
├── uspace_index/                     # training indexes (see below)
│   ├── eval_blocklist_v1.json        # evaluation scenes removed from training
│   ├── covis/<Dataset>/<dir>/        # co-visibility graphs, one <scene>.covis.npz per sequence
│   └── language/
│       ├── corpus/main1m_v3.jsonl    # the 995K-sample corpus (+ main1m_v3.stats.json)
│       ├── index/*.jsonl             # one index per language source (+ <name>.offsets.npy)
│       └── joint_geo/*.jsonl         # ground-truth geometry of language samples (joint supervision)
├── scene_recon/                      # geometry lists and the packs the extractors write
│   ├── <source>_split/scene_recon_<source>_train*.jsonl
│   ├── derived_v14/q0/*.jsonl  derived_noeval/...  derived_mix1/...
│   └── <source>_scene_recon/         # per-scene .npz packs of some sources (extractor output)
├── <Dataset>/...                     # raw downloads and the other extractor outputs, named as in the tables
├── stream3d_frames/  VSI-590K_f32/  main1m_frames/   # frames extracted for the language sources
└── VSI-590K/  SPAR-7M-RGBD/  MindCube/  OST-Bench/  Stream3D-1M-Dataset/  FineVision/ ...
```

`scripts/train.sh` substitutes `${USPACE_DATA_ROOT}` in `configs/train/geometry_mix.txt`, `source_sampling.json` and
`semantic_mix.json`; the language image roots can also be moved individually with `USPACE_S3D_FRAMES`,
`USPACE_OST_IMG`, `USPACE_VSI_ROOT`, `USPACE_VSI_F32`, `USPACE_SPAR_ROOT` and `USPACE_MINDCUBE_ROOT`
(`scene_recon/semantic/data.py`).

If you already have an older data tree, link `uspace_index/` to your existing index directory. Do the same
for renamed dataset and co-visibility directories (`uspace_v12`, `uspace_v13`, `uspace_v14` and their suffixes)
where needed. Keep the original paths available to existing JSONL records and preserve list filenames and order.

## Training index format

For an existing index bundle with paths beginning with `${USPACE_DATA_ROOT}/`, use the following command. Replace `Uspace-train-index` with your local index directory.

```bash
python data_process/relocate_index.py --src Uspace-train-index --dst $USPACE_DATA_ROOT \
    --map '${USPACE_DATA_ROOT}'=$USPACE_DATA_ROOT --check
```

`relocate_index.py` keeps the line order and every record field except the paths (the sampler depends on both) and rebuilds the
`*.offsets.npy` byte-offset files of the language indexes. The list file names must not change either: the
fractional part of a list weight selects a fixed subset of records seeded by the file name.

| Files | Count | Size (uncompressed) |
|---|---|---|
| geometry lists `scene_recon/**.jsonl` (`configs/train/geometry_mix.txt`) | 43 | 16.5 GB |
| co-visibility graphs `uspace_index/covis/` (13 sources, `configs/train/source_sampling.json`) | 39.2K files | 20.9 GB |
| language corpus manifest `main1m_v3.jsonl` + stats | 2 | 46 MB |
| language indexes `uspace_index/language/index/` (12 sources incl. offsets) | 22 | 2.0 GB |
| joint-geometry lookups `uspace_index/language/joint_geo/*.jsonl` | 9 | 0.34 GB |
| evaluation blocklist `eval_blocklist_v1.json` | 1 | 0.4 MB |

Additional files outside the repository include the record-index cache of `scene_recon/record_store.py` (built automatically on the first start, see
`USPACE_RECORD_INDEX_DIR`), and the depth packs the joint-geometry lookups refer to
(`joint_geo/npz_*`, 48 GB, derived from ScanNet / ScanNet++ / CA-1M depth; rebuild them from the original data).

## Geometry data

### Record format

Each line of a geometry list is one sequence (`scene_recon/dataset_scene_recon.py`, `SceneReconDataset`):

```json
{"scene": "scene0000_00__seg00", "source": "scannet", "num_frames": 40,
 "prompt": "...", "solution": "...",
 "is_metric": true,
 "npz": "${USPACE_DATA_ROOT}/scene_recon/scannet_scene_recon/scene0000_00.npz",
 "frames": [
   {"frame": "0",
    "image": "<path>.jpg | <npz>::rgb_jpeg::<i>",
    "depth_path": "<path>.png | <path>.npy | <npz>::depth_mm::<i>",
    "depth_scale": 1000.0, "depth_format": "co3d_f16 | tartanair_rgba | pfm (optional)",
    "width": 1296, "height": 968,
    "intrinsics": [fx, fy, cx, cy],
    "extrinsics_w2c": [[r11, r12, r13, t1], [r21, r22, r23, t2], [r31, r32, r33, t3]]}
 ]}
```

* `source` selects the per-source sampling settings (`dataset_scene_recon.py`, sampling profile `v11`, overridden
  by `configs/train/source_sampling.json`) and the metric flag; `is_metric` (optional) overrides the per-source
  default (`SOURCE_IS_METRIC`; Co3Dv2, uCO3D, Kubric, BlendedMVS, MegaDepth, MegaDepth-X, AerialMegaDepth,
  MatrixCity aerial, MVS-Synth and DL3DV are up to scale).
* Frames are in capture order. Intrinsics are at the native `width` x `height`; extrinsics are OpenCV world-to-camera.
* `<npz>::<key>::<i>` reads entry `i` of array `key` of an `.npz` pack (JPEG bytes for `rgb_jpeg`, uint16 depth for
  `depth_mm`, divided by `depth_scale`). Plain PNG depth is divided by `depth_scale`, `.npy` depth is in metres.
* Relative paths resolve against the list's directory (images also against its parent).
* Optional fields: `covis` (path of the sequence's co-visibility graph; otherwise
  `<covis_dir>/<scene>.covis.npz` from `source_sampling.json`), `split`, `category`, and bookkeeping fields that the
  loader ignores (`q0_med`, `type`).

Co-visibility graphs are built with `scene_recon/tools/precompute_covis.py` (depth reprojection, COLMAP tracks or the
MegaDepth overlap matrices).

### Sources and weights

`configs/train/geometry_mix.txt` lists `<list>@<weight>`: `floor(w)` copies of every record plus a fixed subset of
`round(frac(w) * n)` records (`scene_recon/record_store.py`). The weight of a source is set per group and distributed
within the group in proportion to the square root of its number of unique sequences. *Share* is the resulting share of
sampled sequences. The **list order is part of the recipe** (it fixes the dataset indices of the sampler).

| # | Source (`source`) | Dataset | List under `scene_recon/` | Seqs | Weight | Share | Frames read from | Built with (`data_process/nuscenes_scene_recon/`) |
|---|---|---|---|---|---|---|---|---|
| 1 | co3dv2 | Co3Dv2 | `derived_v14/q0/derived_v14__co3dv2_full41cat_train_all.jsonl` | 21,883 | 13.72 | 16.70% | `Co3Dv2/archives/` (raw) | `extract_co3dv2` + `make_co3dv2_train_index` (train split) + quality filter |
| 2 | wildrgbd | WildRGB-D | `derived_v14/q0/derived_v13__wildrgbd_train_noeval_v2.jsonl` | 22,709 | 6.22 | 7.85% | `scene_recon/wildrgbd_scene_recon/` | `extract_wildrgbd` + `make_v11_new_sources` + eval filter + quality filter |
| 3 | scannetpp | ScanNet++ (iPhone) | `scannetpp_scene_recon_full16/scene_recon_train.jsonl` | 6,943 | 16.94 | 6.54% | `scene_recon/scannetpp_scene_recon_full16/` | `extract_scannetpp` |
| 4 | dl3dv | DL3DV | `derived_v14/q0/dl3dv_split__scene_recon_dl3dv_train.jsonl` | 9,984 | 11.56 | 6.42% | `DL3DV/uspace_v13_da3/` | poses from DL3DV, Depth Anything 3 pseudo depth (builder not released) |
| 5 | uco3d | uCO3D | `uco3d_split/scene_recon_uco3d_train.jsonl` | 3,933 | 24.92 | 5.45% | `uCO3D/extracted/` | `extract_uco3d` + `make_splits_v14` |
| 6 | ca1m | CA-1M | `ca1m_split/scene_recon_ca1m_train_noeval.jsonl` | 3,058 | 25.52 | 4.34% | `scene_recon/ca1m_scene_recon/` | `extract_ca1m` + `make_v11_new_sources` + `make_eval_blocklist` |
| 7 | megadepthx | MegaDepth-X | `megadepthx_split/scene_recon_megadepthx_train.jsonl` | 3,510 | 19.52 | 3.81% | `MegaDepthX/uspace_v14/` | `extract_megadepthx` + `make_splits_v14` |
| 8 | taskonomy | Taskonomy (tiny) | `taskonomy_split/scene_recon_taskonomy_train.jsonl` | 2,134 | 30.50 | 3.62% | `Taskonomy/uspace_v14/` | `extract_taskonomy` + `make_splits_v14` |
| 9 | flyingindoors | Infinigen FlyingIndoors | `flyingindoors_split/scene_recon_flyingindoors_train.jsonl` | 7,102 | 8.03 | 3.17% | `InfinigenFlyingIndoors/uspace_v14/` | `extract_flyingindoors` + `make_splits_v14` |
| 10 | scenenet | SceneNet RGB-D | `derived_v14/q0/scenenet_split__scene_recon_scenenet_train.jsonl` | 16,865 | 3.12 | 2.93% | `SceneNetRGBD/uspace_v13/` | `extract_scenenet` + quality filter |
| 11 | arkitscenes | ARKitScenes | `arkitscenes_split/scene_recon_arkitscenes_train.jsonl` | 1,309 | 39.01 | 2.84% | `ARKitScenes/extracted/` | `extract_cut3r --dataset arkit_highres/arkit_lowres` + `make_splits_v14` |
| 12 | 3rscan | 3RScan | `3rscan_split/scene_recon_3rscan_train.jsonl` | 1,277 | 39.43 | 2.80% | `3RScan/uspace_v14/` | `extract_3rscan` + `make_splits_v14` |
| 13 | scannet | ScanNet | `scannet_split/scene_recon_scannet_train_noeval.jsonl` | 1,107 | 42.40 | 2.61% | `scene_recon/scannet_scene_recon/` | `extract_scannet` + `make_scannet_split` + `make_eval_blocklist` |
| 14 | hm3d | HM3D | `derived_v14/q0/hm3d_scene_recon_split30__scene_recon_train.jsonl` | 41,178 | 1.00 | 2.29% | `hm3d_render/` | habitat-sim renders + `extract_hm3d` + quality filter |
| 15 | scannetpp_dslr | ScanNet++ (DSLR) | `scannetpp_dslr_split/scene_recon_scannetpp_dslr_train.jsonl` | 824 | 49.10 | 2.25% | `scannetppv2/uspace_v12/` | `extract_scannetpp_dslr` + `make_v12_new_sources` |
| 16 | ase | Aria Synthetic Env. | `ase_split/scene_recon_ase_train.jsonl` | 3,269 (both lists) | 11.83 | 2.15% (both) | `ASE/extracted/` | `extract_cut3r --dataset ase` + `make_splits_v14` |
| 17 | ase | Aria Synthetic Env. | `ase_full_split/scene_recon_ase_full_train.jsonl` | | 11.83 | | `ASE_full/uspace_v14/` | `extract_ase_raw` + `make_splits_v14` |
| 18 | tartanground | TartanGround | `tartanground_split/scene_recon_tartanground_train.jsonl` | 13,024 | 2.78 | 2.01% | `TartanGround/uspace_v14/` | `extract_tartanground` + `make_splits_v14` |
| 19 | mp3d | Matterport3D | `derived_noeval/mp3d_habitat_scene_recon/scene_recon_train_noeval.jsonl` | 2,587 | 13.28 | 1.91% | `mp3d_render/` | habitat-sim renders + `extract_mp3d` + `make_eval_blocklist` |
| 20 | mapfree | Map-free | `mapfree_split/scene_recon_mapfree_train.jsonl` | 880 | 39.03 | 1.91% | `MapFree/uspace_v13_da3/` | poses from Map-free, Depth Anything 3 pseudo depth (builder not released) |
| 21 | omniworld | OmniWorld-Game | `omniworld_split/scene_recon_omniworld_train_noeval.jsonl` | 10,317 | 3.19 | 1.83% | `OmniWorld/uspace_v14/` | `extract_omniworld` + `make_splits_v14` + eval filter |
| 22 | tartanair2mc | TartanAir V2 (6 cameras) | `tartanair2mc_split/scene_recon_tartanair2mc_train.jsonl` | 2,368 | 12.99 | 1.71% | `TartanAirV2/uspace_v13/` | `extract_tartanair2` |
| 23 | tartangroundmc | TartanGround (6 cameras) | `tartangroundmc_split/scene_recon_tartangroundmc_train.jsonl` | 2,209 | 13.43 | 1.65% | `TartanGround/uspace_v14/` | `extract_tartanground` + `make_splits_v14` |
| 24 | infinigentraj | Infinigen (trajectory videos) | `infinigentraj_split/scene_recon_infinigentraj_train.jsonl` | 1,822 | 15.89 | 1.61% | `InfinigenTraj2k/extracted/` | `extract_infinigen_traj` + `make_splits_v14` |
| 25 | aerialmegadepth | AerialMegaDepth | `aerialmegadepth_split/scene_recon_aerialmegadepth_train.jsonl` | 581 | 47.97 | 1.55% | `AerialMegaDepth/uspace_v14/` | `extract_aerialmegadepth` + `make_splits_v14` |
| 26 | kubric | Kubric MOVi-F | `kubric_split/scene_recon_kubric_train.jsonl` | 1,630 | 15.67 | 1.42% | `Kubric/uspace_v14/` | `extract_kubric` + `make_splits_v14` |
| 27 | tartanair | TartanAir | `tartanair_split/scene_recon_tartanair_train.jsonl` | 990 | 20.16 | 1.11% | `TartanAir/extracted/` | `extract_tartanair` + `make_heldout_splits` |
| 28 | megadepth | MegaDepth | `megadepth_split/scene_recon_megadepth_train.jsonl` | 342 | 51.00 | 0.97% | `MegaDepth/uspace_v13/` | `extract_megadepth` |
| 29 | matrixcity | MatrixCity (street) | `matrixcity_split/scene_recon_matrixcity_train.jsonl` | 1,678 | 10.07 | 0.94% | `MatrixCity/uspace_v14/` | `extract_matrixcity` + `make_splits_v14` |
| 30 | hypersim | Hypersim | `hypersim_split/scene_recon_hypersim_train.jsonl` | 611 | 27.37 | 0.93% | `Hypersim/uspace_v12/` | `extract_hypersim` + `make_v12_new_sources` |
| 31 | dynreplica | Dynamic Replica | `dynreplica_split/scene_recon_dynreplica_train_full483.jsonl` | 483 | 28.67 | 0.77% | `scene_recon/dynreplica_scene_recon/` | `extract_dynreplica` + `make_v11_new_sources` |
| 32 | waymo | Waymo Open | `waymo_scene_recon/scene_recon_train.jsonl` | 798 | 14.65 | 0.65% | `scene_recon/waymo_scene_recon/` | `extract_waymo` |
| 33 | nuscenes | nuScenes | `derived_mix1/nuscenes_train_3cam.jsonl` | 2,100 | 5.22 | 0.61% | `nuScenes/samples/` + `scene_recon/nuscenes_scene_recon_6cam/` | `extract_nuscenes` + `split_nuscenes_official` (3 cameras) |
| 34 | argoverse2 | Argoverse 2 | `argoverse2_scene_recon/scene_recon_train_fixed.jsonl` | 442 | 19.53 | 0.48% | `scene_recon/argoverse2_scene_recon/` | `extract_argoverse2` |
| 35 | vkitti2 | Virtual KITTI 2 | `vkitti2_split/scene_recon_vkitti2_train.jsonl` | 172 | 48.09 | 0.46% | `VKITTI2/extracted/` | `extract_vkitti2` + `make_splits_v14` |
| 36 | mvssynth | MVS-Synth | `mvssynth_split/scene_recon_mvssynth_train.jsonl` | 114 | 50.47 | 0.32% | `MVS-Synth/uspace_v13/` | `extract_mvssynth` |
| 37 | kitti360 | KITTI-360 | `kitti360_split/scene_recon_kitti360_train.jsonl` | 200 | 28.77 | 0.32% | `KITTI-360/extracted/` | `extract_kitti360` + `make_splits_v14` |
| 38 | blendedmvs | BlendedMVS | `blendedmvs_split/scene_recon_blendedmvs_train.jsonl` | 101 | 51.63 | 0.29% | `BlendedMVS/extracted/` | `extract_blendedmvs` + `make_heldout_splits` |
| 39 | pointodyssey | PointOdyssey | `pointodyssey_split/scene_recon_pointodyssey_train.jsonl` | 102 | 51.12 | 0.29% | `PointOdyssey/extracted/` | `extract_pointodyssey` + `make_splits_v14` |
| 40 | infinigensv | Infinigen (stereo video) | `infinigensv_split/scene_recon_infinigensv_train.jsonl` | 79 | 50.08 | 0.22% | `InfinigenSV/uspace_v14/` | `extract_infinigensv` + `make_splits_v14` |
| 41 | unreal4k | UnrealStereo4K | `unreal4k_split/scene_recon_unreal4k_train.jsonl` | 36 | 49.95 | 0.10% | `UnrealStereo4K/cut3r/` | `extract_cut3r --dataset unreal4k` + `make_splits_v14` |
| 42 | spring | Spring | `spring_split/scene_recon_spring_train.jsonl` | 33 | 49.04 | 0.09% | `Spring/extracted/` | `extract_cut3r --dataset spring` + `make_splits_v14` |
| 43 | matrixcityaerial | MatrixCity (aerial) | `matrixcityaerial_split/scene_recon_matrixcityaerial_train.jsonl` | 21 | 51.38 | 0.06% | `MatrixCity/uspace_v14/` | `extract_matrixcity` + `make_splits_v14` |

Total 190,805 unique sequences, 1,797,807 weighted entries. The 36 datasets of the paper count ScanNet++ iPhone /
DSLR, TartanAir V1 / V2 (incl. TartanGround), Infinigen FlyingIndoors / trajectory / stereo videos and MatrixCity
street / aerial as one dataset each where the paper does.

Notes:

* Every extractor documents its inputs, conventions (pose frames, depth units, invalid-depth handling, held-out
  scenes) and command line in its docstring. Paths default to `$USPACE_DATA_ROOT/<Dataset>/...`; packs of the
  `scene_recon/` sources are written with `--out_dir $USPACE_DATA_ROOT/scene_recon/<source>_scene_recon`.
* `extract_cut3r` reads the CUT3R-preprocessed releases (ARKitScenes, ASE, Spring, UnrealStereo4K); `extract_megadepthx`
  needs COLMAP's `read_write_model.py` (`COLMAP_SCRIPTS_DIR`); HM3D and Matterport3D frames are rendered with
  habitat-sim before `extract_hm3d` / `extract_mp3d` index them (the renderer is not part of this repository).
* *Quality filter* (`make_q0_filtered_v14.py`) drops sequences with inconsistent poses, no overlap, too few or static
  frames, and removes frames with bad poses / low valid depth / duplicates, from a per-list scan that is not released;
  the original lists are already filtered.
* DL3DV and Map-free have no ground-truth depth; their packs carry Depth Anything 3 predictions with the SfM poses
  (pose-conditioned and up to scale for DL3DV, metric for Map-free). The pack builder is not included.
  uCO3D uses the VGGT-Omega pseudo poses and depth shipped with the dataset.
* Rebuilding a list from scratch reproduces its records but not necessarily byte-identical files (dataset versions,
  quality scan). The original lists would be required for exact reproduction.

## Language data

### Corpus

`uspace_index/language/corpus/main1m_v3.jsonl` holds 995,000 rows `{"uid", "src", "line"}`: row `uid` is line
`line` of source `src`'s index. The trainer traverses it once in a seeded permutation; the geometry / language mix
per step follows `--sem_mix_schedule 0.95:0.3` (`ScheduledMixBatchSampler`).

| Source (`src`) | Data | Rows | Index (`uspace_index/language/index/`) | Index rows |
|---|---|---|---|---|
| s3d | Stream3D-1M streaming spatial QA (ScanNet / ScanNet++ / CA-1M streams) | 343,786 | `s3d_train_noeval_v3.jsonl` | 964,820 |
| ost | OST-Bench train split, streaming format | 3,177 | `ost_train_noeval_v1.jsonl` | 6,353 |
| ost_chat | OST-Bench train split, official multi-round chat format | 3,176 | `ost_train_noeval_v1.jsonl` (same index) | 6,353 |
| vsi | VSI-590K | 326,597 | `vsi_train_noeval_v4.jsonl` | 539,803 |
| spar | SPAR-7M (multi-view rows) | 120,325 | `spar_train_noeval_v3.jsonl` | 300,000 |
| mindcube | MindCube train split | 7,990 | `mindcube_train_noeval_v4.jsonl` | 7,990 |
| img_qa | Honey-Data-1M + FineVision image instructions | 95,682 | `img_qa_v1.jsonl` | 95,682 |
| vid_llava | LLaVA-Video QA | 31,999 | `vid_llava_v1.jsonl` | 31,999 |
| vid_cinepile | CinePile QA | 8,072 | `vid_cinepile_v1.jsonl` | 8,072 |
| os_pm | OneStreamer-1M (multi-turn video QA) | 34,196 | `os_pm_v2.jsonl` | 34,196 |
| os_pqa | OneStreamer-1M (proactive QA, event format) | 10,950 | `os_pqa_v1.jsonl` | 10,950 |
| os_pint | OneStreamer-1M (proactive interaction, event format) | 9,050 | `os_pint_v1.jsonl` | 9,050 |

In the s3d and vsi indexes half of the two- and three-option multiple-choice rows answer with the option text
instead of the letter. Streaming samples hold up to 64 frames (`max_frames` in `semantic_mix.json`).

### Index formats

Each index line is one sample; `scene_recon/semantic/data.py` turns it into the model input (one reader per `src`).
Image paths of the spatial sources are relative to their image roots; the general sources store full paths.

| Source | Fields | Image root |
|---|---|---|
| s3d | `ds, scene, n, q, a, qt, at, fps, mode, qtype, ttype, qid, imgs[]` (frames of the stream up to the answer time) | `stream3d_frames/` (`USPACE_S3D_FRAMES`) |
| ost / ost_chat | `scan, system, turns[{imgs[], ...}]` | `OST-Bench/img_train/` (`USPACE_OST_IMG`) |
| vsi | `src, sub, kind (video / image), media, q, a, qt` | `VSI-590K/`, video frames in `VSI-590K_f32/<media>/` (32 frames) |
| spar | `src, sub, qa_type, fmt, images[], q, a, id` | `SPAR-7M-RGBD/` |
| mindcube | `src, images[], prompt, ...` (official raw-QA prompts) | `MindCube/data/` |
| img_qa | `src, dataset, id, cat, images[] (1-8), q, a` | full paths (`FineVision/`, Honey-Data-1M) |
| vid_llava / vid_cinepile | `src, id, group, kind, frames_dir, q, a, video` | full paths (`main1m_frames/vid/...`) |
| os_pm | `id, video_path, source, task, turns[{imgs[], ...}]` | full paths (`main1m_frames/os/...`) |
| os_pqa / os_pint | `fmt: "events", id, video_path, source, task, imgs[], events` | full paths (`main1m_frames/os/...`) |

### Joint geometry supervision

Samples of s3d, spar and vsi whose scene has ground truth (ScanNet, ScanNet++, CA-1M, Structured3D, Hypersim) also
supervise the camera and depth of their frames. The lookups `uspace_index/language/joint_geo/{s3d,spar,vsi}_gt_*.jsonl`
map `(ds, scene)` to per-frame `image, depth_path, depth_scale, width, height, intrinsics, extrinsics_w2c, frame`
(the geometry record format); `scene_recon/semantic/joint_geo.py` describes the matching. Their depth comes from
the dataset's own depth maps (SPAR-7M-RGBD and Hypersim directly, ScanNet / ScanNet++ / CA-1M through per-scene
`joint_geo/npz_<ds>/<scene>.npz` packs that are not published).

### Rebuilding

The training corpus was assembled from per-source indexes in several passes, including source quotas, evaluation-scene exclusion and answer formatting. The following tools build new corpora. They do not recreate the original manifest exactly.

* `scene_recon/semantic/build_index.py` (Stream3D-1M and OST-Bench streaming indexes, eval filter applied) and
  `build_index_offline.py` (VSI-590K, SPAR-7M, MindCube offline indexes);
* `scene_recon/semantic/build_sem_corpus.py` (a fixed corpus manifest from per-source quotas);
* `data_process/stream3d/extract_{scannet,scannetpp}_stream3d_frames.py` (the Stream3D-1M frames from the original
  ScanNet `.sens` / ScanNet++ captures).

## Test-scene exclusion

`data_process/make_eval_blocklist.py` collects the scenes of VSI-Bench, MindCube-Tiny, OST-Bench, OVO-S-Bench and
Stream3D-Bench, maps them to the scene identities the training data uses (ScanNet room incl. all rescans, ARKitScenes
visit incl. all videos, which also covers CA-1M, Matterport3D house, ScanNet++ scene, WildRGB-D scene) and writes
`uspace_index/eval_blocklist_v1.json` plus `*_noeval` copies of the affected lists. The original lists and indexes
are already filtered (the `_noeval` names). For the geometry benchmarks, the Co3Dv2 evaluation sequences and the
ScanNet-v2 test scenes do not occur in any list, the Virtual KITTI 2 clone of a KITTI evaluation drive is excluded at
extraction, and Sintel, NYU-v2, ETH3D, 7-Scenes and TUM-dynamics are not used for training.

## Smoke subset

`data_process/make_smoke_subset.py` cuts a few records of four geometry lists and 200 corpus rows into
`$USPACE_DATA_ROOT/uspace_index/smoke/` for `configs/train/uspace_smoke.yaml` (docs/TRAINING.md).
