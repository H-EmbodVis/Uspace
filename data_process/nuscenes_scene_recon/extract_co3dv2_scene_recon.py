#!/usr/bin/env python
"""
Extract a multi-frame scene-reconstruction dataset from CO3Dv2 object-centric
captures, emitting the SAME `scene_recon.jsonl` schema as extract_scannetpp so
SceneReconDataset can jointly train on it.

WHY CO3Dv2 for scene-recon:
    Real-world turntable-style multi-view captures of objects (apple, microwave,
    etc.) with PyTorch3D camera calibration. Complements indoor walking (ScanNet++)
    and outdoor driving (nuScenes/Waymo) with dense object-centric multi-view.

DATA LAYOUT (official CO3Dv2 archives/<cat>_NNN.zip, already extracted under
             data/Co3Dv2/g2vlm/data/<cat>/):
    <cat>/<seq>/images/frameNNNNNN.jpg           RGB images (various sizes)
    <cat>/<seq>/depths/frameNNNNNN.jpg.geometric.png  depth: uint16 payload but
                                                 float16-encoded (see decode below)
    <cat>/<seq>/depth_masks/frameNNNNNN.png      depth validity mask (0=invalid)
    <cat>/<seq>/masks/frameNNNNNN.png            object segmentation mask
    <cat>/frame_annotations.jgz                  per-frame R,T,focal,pp (PyTorch3D NDC)
    <cat>/sequence_annotations.jgz               per-sequence quality score

KEY DESIGN:
  * FRAMES = all frames in a sequence with both image+depth+annotation present.
    No keyframe sampling; these are turntable sequences (~100-300 frames/seq).
  * POSE = PyTorch3D NDC -> OpenCV world->cam (3x4). The conversion helper
    opencv_from_cameras_projection(R,T,focal,p0,image_size) comes from G2VLM
    eval_code (VGGT/RayDiffusion lineage), ported here.
  * INTRINSICS = PyTorch3D NDC focal/principal_point -> pixel-space fx,fy,cx,cy
    via the same conversion (accounts for min(W,H) scale + image center).
  * DEPTH = float16-in-uint16: raw uint16 PNG -> reinterpret as float16 -> cast
    to float32 -> multiply by scale_adjustment (typically 1.0). Then mask with
    depth_masks/*.png and exclude zeros. Units: metric meters. Depth is sparse
    (only object region, typically 5-10% of pixels valid).
  * OUTPUT = ONE .npz per sequence (NOT loose frames): rgb JPEG bytes + depth
    uint16 mm stack + w2c poses + intrinsics. Each jsonl record is one full
    sequence (no pre-segmentation; training uses variable-frame windowing).

Usage:
    python extract_co3dv2_scene_recon.py \
        --co3d_dir $USPACE_DATA_ROOT/Co3Dv2/archives \
        --categories apple microwave \
        --out_dir ./co3dv2_scene_recon \
        --min_quality 0.5 \
        --min_frames 8 \
        --limit 5
"""
import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
from PIL import Image

PROMPT = (
    "These are frames from a multi-view object capture. Estimate the metric "
    "depth of every pixel and the camera pose of each frame."
)
SOLUTION = "OK, I will reconstruct the scene from these frames."


# ----------------------------------------------------------------------------- CO3D NDC -> OpenCV
def opencv_from_cameras_projection(R, T, focal, p0, image_size):
    """Convert PyTorch3D NDC camera to OpenCV pixel-space camera.

    Args:
        R: (3,3) rotation matrix (PyTorch3D convention)
        T: (3,) translation vector (PyTorch3D convention)
        focal: (2,) focal lengths in NDC units
        p0: (2,) principal point in NDC units
        image_size: (2,) [H, W] image dimensions

    Returns:
        R_w2c: (3,3) OpenCV rotation (world->camera)
        tvec: (3,) OpenCV translation
        camera_matrix: (3,3) OpenCV intrinsic matrix [[fx,0,cx],[0,fy,cy],[0,0,1]]

    Reference: G2VLM/eval_code/recons/datasets/co3d_v2.py (VGGT/RayDiffusion lineage)
    """
    # PyTorch3D -> OpenCV convention: negate first two columns of R and first two of T
    R_opencv = R.copy()
    T_opencv = T.copy()
    T_opencv[:2] *= -1
    R_opencv[:, :2] *= -1
    # transpose R to get world->camera
    R_w2c = R_opencv.T
    tvec = T_opencv

    # NDC -> pixel space: min(W,H)/2 scale + image center
    image_size_wh = image_size[::-1]  # [H,W] -> [W,H]
    scale = np.min(image_size_wh) / 2.0
    c0 = image_size_wh / 2.0

    cx, cy = -p0 * scale + c0
    fx, fy = focal * scale

    camera_matrix = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1.0]
    ], dtype=np.float32)

    return R_w2c, tvec, camera_matrix


# ----------------------------------------------------------------------------- depth
def decode_co3d_depth(png_path, scale_adjustment, mask_path):
    """Decode CO3Dv2 depth from float16-in-uint16 encoding.

    Args:
        png_path: path to *.geometric.png (uint16 payload, float16 semantic)
        scale_adjustment: per-frame scale from annotation (typically 1.0)
        mask_path: path to depth_masks/*.png (0=invalid)

    Returns:
        depth_m: (H,W) float32 metric depth in meters; 0=invalid
    """
    raw = np.array(Image.open(png_path)).astype(np.uint16)
    depth = np.frombuffer(raw.tobytes(), dtype=np.float16).astype(np.float32).reshape(raw.shape)
    depth = depth * scale_adjustment

    # apply mask
    if os.path.exists(mask_path):
        mask = np.array(Image.open(mask_path))
        depth = np.where(mask > 0, depth, 0.0)
    # exclude raw zeros
    depth = np.where(depth > 0, depth, 0.0)

    return depth


# ----------------------------------------------------------------------------- per sequence
def build_sequence(cat, seq_name, co3d_dir, ann_frames, out_dir, min_frames):
    """Build ONE lightweight jsonl index record for a CO3Dv2 sequence.

    VGGT-style: no npz packing, no pixel/depth decode. We only verify each frame's
    original image+depth files exist on disk, convert the PyTorch3D-NDC camera to
    an OpenCV world->cam pose + pixel-space intrinsics, and record the ORIGINAL
    absolute file paths. The dataloader reads the raw files at train time
    (depth_format='co3d_f16' triggers the float16-in-uint16 decode).

    Args:
        cat: category name (e.g., "apple")
        seq_name: sequence name (e.g., "110_13065_24309")
        co3d_dir: root dir containing <cat>/frame_annotations.jgz and <cat>/<seq>/...
        ann_frames: list of frame annotation dicts for this sequence
        out_dir: unused for output files now (kept for signature compat)
        min_frames: minimum number of aligned frames required

    Returns:
        (seq_name, status, record_or_None)
    """
    seq_dir = os.path.join(co3d_dir, cat, seq_name)
    if not os.path.isdir(seq_dir):
        return seq_name, "seq-dir-missing", None

    # sort by frame_number for temporal order
    ann_frames = sorted(ann_frames, key=lambda x: x["frame_number"])

    frames_meta = []
    for fr in ann_frames:
        img_path = os.path.join(co3d_dir, fr["image"]["path"])
        depth_path = os.path.join(co3d_dir, fr["depth"]["path"])

        # index-only: just require the original files to exist (no decode)
        if not (os.path.exists(img_path) and os.path.exists(depth_path)):
            continue

        # image size from annotation (avoids opening the jpeg): annotation stores
        # image.size as [H, W]; opencv_from_cameras_projection wants [H, W] too.
        try:
            h, w = int(fr["image"]["size"][0]), int(fr["image"]["size"][1])
        except Exception:
            continue

        # convert pose + intrinsics (PyTorch3D NDC -> OpenCV pixel space)
        try:
            R = np.array(fr["viewpoint"]["R"])
            T = np.array(fr["viewpoint"]["T"])
            focal = np.array(fr["viewpoint"]["focal_length"])
            p0 = np.array(fr["viewpoint"]["principal_point"])
            image_size = np.array([h, w])

            R_w2c, tvec, K = opencv_from_cameras_projection(R, T, focal, p0, image_size)
            w2c = np.hstack([R_w2c, tvec[:, None]]).astype(np.float32)  # (3,4)
            fx, fy = float(K[0, 0]), float(K[1, 1])
            cx, cy = float(K[0, 2]), float(K[1, 2])
        except Exception:
            continue

        # CO3D scale_adjustment is ~1.0; carry it so the loader can multiply if
        # ever non-unit (depth decode itself yields metric meters).
        scale_adj = float(fr["depth"].get("scale_adjustment", 1.0))

        frames_meta.append({
            "image": img_path,                       # ORIGINAL jpg absolute path
            "depth_path": depth_path,                # ORIGINAL geometric.png path
            "depth_format": "co3d_f16",              # loader: float16-in-uint16 decode
            "depth_scale": scale_adj,
            "width": w,
            "height": h,
            "intrinsics": [round(fx, 3), round(fy, 3), round(cx, 3), round(cy, 3)],
            "extrinsics_w2c": [[round(float(x), 6) for x in row] for row in w2c],
            "frame": f"frame{fr['frame_number']:06d}",
        })

    if len(frames_meta) < min_frames:
        return seq_name, f"too-few-frames:{len(frames_meta)}", None

    record = {
        "scene": f"{cat}_{seq_name}",
        "source": "co3dv2",
        "num_frames": len(frames_meta),
        "prompt": PROMPT,
        "solution": SOLUTION,
        "frames": frames_meta,
    }
    return seq_name, "ok", record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co3d_dir", required=True,
                    help="root dir containing <cat>/frame_annotations.jgz + <cat>/<seq>/images/... (e.g., data/Co3Dv2/g2vlm/data)")
    ap.add_argument("--categories", nargs="+", default=["apple"],
                    help="category names to process (e.g., apple microwave)")
    ap.add_argument("--out_dir", default="./co3dv2_scene_recon")
    ap.add_argument("--min_quality", type=float, default=0.5,
                    help="minimum viewpoint_quality_score from sequence_annotations")
    ap.add_argument("--min_frames", type=int, default=8,
                    help="minimum aligned frames per sequence")
    ap.add_argument("--limit", type=int, default=0,
                    help="max sequences per category (0=all); use small for validation")
    ap.add_argument("--max_seqs_per_cat", type=int, default=0,
                    help="cap sequences per category AFTER quality+disk filter, via "
                         "seeded random sampling (0=no cap). Balances categories and "
                         "keeps Co3D from swamping other sources in the training mix.")
    ap.add_argument("--sample_seed", type=int, default=42,
                    help="seed for --max_seqs_per_cat random sampling (reproducible)")
    ap.add_argument("--num_workers", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    for cat in args.categories:
        print(f"\n=== category {cat} ===")

        # load annotations
        frame_ann_path = os.path.join(args.co3d_dir, cat, "frame_annotations.jgz")
        seq_ann_path = os.path.join(args.co3d_dir, cat, "sequence_annotations.jgz")

        if not os.path.exists(frame_ann_path):
            print(f"[skip] {frame_ann_path} not found")
            continue

        with gzip.open(frame_ann_path) as f:
            frame_data = json.loads(f.read())

        # group by sequence
        from collections import defaultdict
        by_seq = defaultdict(list)
        for fr in frame_data:
            by_seq[fr["sequence_name"]].append(fr)

        # filter by quality score
        good_seqs = set(by_seq.keys())
        if os.path.exists(seq_ann_path):
            with gzip.open(seq_ann_path) as f:
                seq_data = json.loads(f.read())
            good_seqs = {s["sequence_name"] for s in seq_data
                         if s.get("viewpoint_quality_score", 1.0) > args.min_quality}

        # filter seqs that exist on disk
        disk_seqs = set(d for d in os.listdir(os.path.join(args.co3d_dir, cat))
                        if os.path.isdir(os.path.join(args.co3d_dir, cat, d)))
        seqs_to_proc = sorted(good_seqs & disk_seqs & set(by_seq.keys()))

        # per-category cap via seeded shuffle (balance classes, avoid in-class bias
        # from taking the lexicographically-first N)
        if args.max_seqs_per_cat > 0 and len(seqs_to_proc) > args.max_seqs_per_cat:
            import random as _rnd
            rng = _rnd.Random(f"{args.sample_seed}:{cat}")
            seqs_to_proc = sorted(rng.sample(seqs_to_proc, args.max_seqs_per_cat))

        if args.limit > 0:
            seqs_to_proc = seqs_to_proc[:args.limit]

        print(f"[{cat}] {len(seqs_to_proc)} sequences to process (quality>{args.min_quality}, limit={args.limit or 'all'})")

        out_path = os.path.join(args.out_dir, f"scene_recon_{cat}.jsonl")
        n_ok = n_frames = 0
        reasons = {}
        done = 0
        batch_size = max(args.num_workers * 4, args.num_workers)

        with open(out_path, "w") as w:
            for b0 in range(0, len(seqs_to_proc), batch_size):
                batch = seqs_to_proc[b0:b0 + batch_size]
                with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
                    futs = {ex.submit(build_sequence, cat, seq, args.co3d_dir,
                                      by_seq[seq], args.out_dir, args.min_frames): seq
                            for seq in batch}
                    for fut in as_completed(futs):
                        done += 1
                        seq = futs[fut]
                        try:
                            seq_name, status, rec = fut.result()
                        except Exception as e:
                            status, rec = f"worker-exception:{type(e).__name__}:{e}", None

                        reasons[status.split(":")[0]] = reasons.get(status.split(":")[0], 0) + 1
                        if rec:
                            n_ok += 1
                            n_frames += rec["num_frames"]
                            w.write(json.dumps(rec, ensure_ascii=False) + "\n")

                        if done % 10 == 0 or done == len(seqs_to_proc):
                            print(f"[{cat}] {done}/{len(seqs_to_proc)} seqs, "
                                  f"{n_ok} ok, {n_frames} frames", flush=True)

        print(f"[{cat}] DONE: {n_ok} sequences, {n_frames} frames -> {out_path}")
        print(f"[{cat}] status breakdown: {reasons}")


if __name__ == "__main__":
    main()
