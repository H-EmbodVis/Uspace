# G2VLM evaluation-harness overlay

Uspace scores its geometry benchmarks with the reconstruction-evaluation harness of
[G2VLM](https://github.com/InternRobotics/G2VLM) (`eval_code/recons`), at upstream commit
`bb3715316996421afcab9ece53a8df9b6d7423d5` ("update evaluation code for reconstruction", the last commit that touches
`eval_code/recons`). This folder holds every file we changed or added there; `install_harness.sh` (one level up)
clones the harness and copies these files over it. The adapted evaluation files retain the
[CC BY-NC-SA 4.0 license](LICENSE) of the upstream reconstruction directory.
See [Third-party notices](../../../THIRD_PARTY_NOTICES.md).

No metric, alignment or data-loading code is changed. The patches only let the harness score predictions that were
dumped to disk by the Uspace inference scripts, without instantiating a model inside the scorer.

| File | Change | Why |
|---|---|---|
| `mv_recon/eval.py` | (1) `sys.path.append("/path/to/G2VLM")` placeholder -> the repo root derived from the file location. (2) New env `MV_RECON_PRED_ROOT`: when set, no model is instantiated and the per-sequence point map `(N,H,W,3)` is loaded from `<MV_RECON_PRED_ROOT>/<model>/<dataset>/<seq>.npy`. Umeyama Sim(3), ICP and Acc / Comp / NC are unchanged. | Decoupled scoring of the native point maps (`eval/geometry/mv_predpose.py`). |
| `relpose/eval_angle.py` | Same `sys.path` fix; env `RELPOSE_PRED_ROOT` loads `(N,4,4)` w2c per sequence (cast to the GT dtype / device); sequences missing from the seq-id map are skipped; `model.eval()` / `del model` guarded. | Decoupled scoring (not used for the paper Co3Dv2 numbers, which use `eval/geometry/score_co3d51.py`). |
| `relpose/eval_dist.py` (video pose) | Same `sys.path` fix; env `RELPOSE_PRED_ROOT`: `<root>/<model>/<dataset>/<seq>.npy` is a finite `(N,4,4)` w2c whose row i is the i-th image of `list_imgs_a_sequence(...)[::pose_eval_stride]`, inverted in closed form to the c2w that `infer_cameras_c2w` returns. TUM-format trajectories, evo Sim(3) ATE / RPE and the CSVs are unchanged; `<dataset>-metric.csv` gains `n_seqs` / `n_skipped` (the harness skips sequences whose Umeyama alignment is degenerate). | Decoupled scoring of Sintel / TUM-dynamics video pose (`scene_recon/bench/infer_relpose_distance.py`). |
| `datasets/{dtu,eth3d,sevenscenes}.py` | `get_data` also returns `extrs`, `intrs` (commented out upstream) and the GT `depths`, at `load_img_size`. | Used by the GT-camera depth diagnostic of `scene_recon/bench/infer_mv_pointclouds_dtu.py`; the native point maps do not read them. |
| `datasets/__init__.py` | New empty file. | Without it the local `datasets/` is a namespace package and the pip-installed HuggingFace `datasets` wins the import (`_target_: datasets.eth3d...` then fails). |
| `configs/evaluation/{monodepth,mv_recon,relpose-angular}.yaml` | Default `eval_models` renamed. | Cosmetic; the scripts always pass `++eval_models=[...]`. |
| `configs/evaluation/{relpose-distance,videodepth}.yaml` | Identical to upstream. | Mirrored for completeness. |
| `configs/data/relpose-angular.yaml` | CO3Dv2 `categories: all` -> `test`. | Only for the 10-category harness CO3D run, not used for the paper numbers. |

## Sequence-id maps (`datasets/seq-id-maps/`, generated, not upstream)

| File | Content |
|---|---|
| `ETH3D_mv-recon_seq-id-map-kf5.json` | ETH3D point maps, a keyframe every 5 images (13 sequences). Paper setting. |
| `7scenes_mv-recon_seq-id-map-kf40.json` | 7-Scenes "dense", a keyframe every 40 images (18 sequences, 13-25 views; the G2VLM paper setting). Paper setting. |
| `7scenes_mv-recon_seq-id-map-kf200.json`, `DTU_mv-recon_seq-id-map-kf5.json` | Harness defaults (`mv_recon/sampling.py`), not used in the paper. |
| `CO3Dv2_relpose_seq-id-map_seed42.json` | 428 sequences of the 10 harness TEST_CATEGORIES, seed 42. Not used in the paper (Co3Dv2 is evaluated on all 51 categories, `eval/geometry/manifests/co3d51.json`). |

All maps were produced by the unmodified `mv_recon/sampling.py` / `relpose/sampling.py`; they are shipped so that
every run uses exactly the same views.

## Data layout expected under `<recons>/datas/`

`configs/data/relpose-distance.yaml` (video pose) reads `data/...` while every other config reads `datas/...`;
`install_harness.sh` creates the symlink `data -> datas`. The harness's own download scripts
(`datasets/preprocess/prepare_*.sh`, run from `<recons>`) also write to `data/`, i.e. into `datas/` through that link.

See `docs/EVAL.md` for downloads. The harness configs resolve every dataset relative to the recons root:
`datas/sintel/training/{final,depth,camdata_left}`, `datas/nyu-v2/val/{nyu_images,nyu_depths}`,
`datas/eth3d/<scene>/...`, `datas/7scenes/<scene>/<seq>/...`, `datas/tum/<seq>/{rgb_90,groundtruth_90.txt}`,
`datas/co3dv2/data/<category>/<seq>/images/...`, `datas/kitti/depth_selection/val_selection_cropped/...`, and (ours)
`datas/scannetv2/<seq>/{color_90,depth_90,pose_90.txt}`. The harness's own `datasets/preprocess/prepare_*.py`
scripts produce the first seven; 7-Scenes test-split projected depth (`*.depth.proj.png`) can also be made with
`scene_recon/bench/prep_7scenes_projdepth.py`.

## Sanity check without a model (CPU)

`scene_recon/bench/infer_relpose_distance.py --oracle gt|noisy_gt|identity --out_root <dir>` writes GT-derived poses
through the same pose-encoding round trip as the model path; score them with `RELPOSE_PRED_ROOT=<dir>` and a scratch
`++output_dir`. Expected: `gt` ATE / RPE ~ 1e-7, `noisy_gt` (1 deg) RPE-rot ~ 1.4 deg, `identity` every sequence
skipped (n_seqs 0).
