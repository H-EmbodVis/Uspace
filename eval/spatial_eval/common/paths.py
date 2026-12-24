"""Locations of the spatial-understanding benchmarks and of the official benchmark code (env-configurable).

  USPACE_SPATIAL_DATA   benchmark data root, default <repo>/data/spatial:
                         VSI-Bench/        HF nyu-visionx/VSI-Bench (test.jsonl, test_debiased.parquet, <dataset>/<scene>.mp4)
                         MindCube/         HF MLL-Lab/MindCube data dir (raw/MindCube_tinybench.jsonl, other_all_image/, ...)
                         OST-Bench/        HF rbler/OST-Bench (OST_bench.json, image_upload/<scan_id>/...)
                         Stream3D-Bench/   HF JonnyYu828/Stream3D-Bench (stream3d_bench.json)
                         Stream3D-Bench/frames/   frames extracted by eval/spatial_eval/prepare_stream3d_frames.py
                         prepared/         inputs written by scene_recon/semantic/prep_offline_full.py and the MindCube
                                           raw_qa prompts (prepared/mindcube/MindCube_tinybench_raw_qa.jsonl)
  USPACE_OFFICIAL_CODE  clones of the official benchmark repositories, default <repo>/third_party:
                         thinking-in-space/ MindCube/ OST-Bench/ Stream3D-VLM/   (commits in docs/EVAL.md)
"""
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SE_DATA = os.environ.get("USPACE_SPATIAL_DATA", os.path.join(REPO, "data", "spatial"))
OFFICIAL = os.environ.get("USPACE_OFFICIAL_CODE", os.path.join(REPO, "third_party"))
PREPARED = os.environ.get("USPACE_SPATIAL_PREPARED", os.path.join(SE_DATA, "prepared"))

VSI_DIR = os.path.join(SE_DATA, "VSI-Bench")
OST_DIR = os.path.join(SE_DATA, "OST-Bench")
S3D_DIR = os.path.join(SE_DATA, "Stream3D-Bench")
S3D_FRAMES = os.environ.get("USPACE_STREAM3D_FRAMES", os.path.join(S3D_DIR, "frames"))
MINDCUBE_DIR = os.path.join(SE_DATA, "MindCube")
