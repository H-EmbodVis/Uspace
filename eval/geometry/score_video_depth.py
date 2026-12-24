"""Video depth scoring (paper Tab. 1 "Video depth", supplementary video-geometry table): the unmodified G2VLM harness
videodepth/eval.py. Predictions are bicubic-resized to the GT size; ONE alignment per sequence (align "scale&shift" =
the harness absolute_value_scaling2 L1 fit, the paper setting; "scale" = IRLS scale-only, a control); AbsRel and
delta<1.25 are aggregated over sequences weighted by valid pixels. The only addition is the ScanNet entry of
EVAL_DEPTH_METADATA (run_harness.py).

  python eval/geometry/score_video_depth.py --pred_root outputs/geometry/videodepth --name uspace \
      --dataset sintel|kitti|scannetv2 --out_dir outputs/geometry/scores/videodepth [--align "scale&shift"] [--cpu]

Reads <pred_root>/<name>/<dataset>/<seq>/frame_XXXX.npy (+ _time.json), written by infer_suite.py.
Writes <out_dir>/<dataset>-metric-<align>-<name>.csv (columns "Abs Rel", "δ < 1.25", ...; rewritten on every run)
and the harness's per-sequence logs under <out_dir>/_work/. The harness scores on CUDA (use_gpu: True); --cpu uses its
CPU path (same metrics up to float rounding).
"""
import argparse
import os
import os.path as osp
import sys

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)
import geo_common as C  # noqa: E402
import run_harness  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pred_root", required=True, help="<pred_root>/<name>/<dataset>/<seq>/frame_XXXX.npy")
    ap.add_argument("--name", required=True)
    ap.add_argument("--dataset", required=True, choices=["sintel", "kitti", "scannetv2"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--align", default="scale&shift", choices=["scale&shift", "scale"])
    ap.add_argument("--recons_root", default=None)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    R = C.recons_root(a.recons_root)
    root = C.data_root(a.data_root, R)
    pred_root, out_dir = osp.abspath(a.pred_root), osp.abspath(a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    # the harness reads <output_dir>/<model>/<dataset>/ and writes its csv into <output_dir>: run it on a private
    # output dir that links this model's predictions
    work = osp.join(out_dir, "_work")
    os.makedirs(osp.join(work, a.name), exist_ok=True)
    link = osp.join(work, a.name, a.dataset)
    src_pred = osp.join(pred_root, a.name, a.dataset)
    if not osp.isdir(src_pred):
        raise SystemExit(f"no predictions in {src_pred}")
    if osp.islink(link) and os.readlink(link) != src_pred:
        os.remove(link)
    if not osp.lexists(link):
        os.symlink(src_pred, link)

    hy = ["evaluation=videodepth", f"++eval_models=[{a.name}]", f"++eval_datasets=[{a.dataset}]",
          f"++output_dir={work}", f"++align='{a.align}'", f"++save_suffix={a.name}"]
    if a.dataset == "sintel":
        hy += [f"++data.sintel.root_path={root}/sintel/training"]
    elif a.dataset == "kitti":
        hy += [f"++data.kitti.root_path={root}/kitti/depth_selection/val_selection_cropped"]
    else:
        D = f"{root}/scannetv2"
        hy += ["++data.scannetv2.type=video", f"++data.scannetv2.root_path='{D}'", f"++data.scannetv2.ls_all_seqs='{D}'",
               f"++data.scannetv2.img.path='{D}/{{seq}}/color_90'", "++data.scannetv2.img.ext=jpg",
               f"++data.scannetv2.depth.path='{D}/{{seq}}/depth_90'", "++data.scannetv2.depth.ext=png"]
    csv_name = f"{a.dataset}-metric-{a.align}-{a.name}.csv"     # videodepth/eval.py: <ds>-metric-<align>-<suffix>.csv
    stale = osp.join(work, csv_name)
    if osp.exists(stale):
        os.remove(stale)
    run_harness.run(R, "videodepth/eval.py", hy, cpu=a.cpu)
    src = osp.join(work, csv_name)
    if not osp.exists(src):
        raise SystemExit(f"the harness wrote no {src}")
    dst = osp.join(out_dir, csv_name)
    os.replace(src, dst)
    print("wrote", dst, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
