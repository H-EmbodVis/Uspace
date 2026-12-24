"""Run one scoring script of the G2VLM evaluation harness unchanged, from the harness root, on predictions that the
Uspace dumpers wrote to disk (no model is instantiated by the harness).

  python eval/geometry/run_harness.py [--recons_root R] [--cpu] <script> <hydra overrides ...>
    <script>  monodepth/eval.py | videodepth/eval.py | mv_recon/eval.py | relpose/eval_dist.py (relative to R)

Two additions, neither of which changes a metric:
  --cpu   sets the harness's own `use_gpu=False` flag of every depth-metric entry (utils/depth.EVAL_DEPTH_METADATA),
          so mono / video depth score without CUDA (same formulas, float32 on CPU instead of CUDA);
  ScanNet adds the "scannetv2" entry to EVAL_DEPTH_METADATA (16-bit PNG depth in mm, 0 = invalid, max depth 70 m as the
          harness's Bonn RGB-D entry), which the harness does not ship.
Hydra logging is switched to the default handlers (the harness's colorlog plugin is optional).
"""
import os
import os.path as osp
import runpy
import sys

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)
import geo_common as C  # noqa: E402


def depth_read_scannet(filename):
    import numpy as np
    from PIL import Image
    png = np.asarray(Image.open(filename))
    assert png.dtype == np.uint16 and png.max() > 255
    d = png.astype(np.float64) / 1000.0
    d[png == 0] = -1.0
    return d


def prepare(recons_root, cpu):
    """chdir to the harness root, put it on sys.path, register ScanNet, optionally force the CPU depth metrics."""
    sys.path.insert(0, recons_root)
    os.chdir(recons_root)
    from utils.depth import EVAL_DEPTH_METADATA
    EVAL_DEPTH_METADATA.setdefault("scannetv2", dict(depth_read_func=depth_read_scannet,
                                                     depth_evaluation_kwargs=dict(max_depth=70, use_gpu=True)))
    if cpu:
        for meta in EVAL_DEPTH_METADATA.values():
            meta["depth_evaluation_kwargs"]["use_gpu"] = False


def run(recons_root, script, overrides, cpu=False):
    prepare(recons_root, cpu)
    hy = list(overrides)
    for k in ("hydra/hydra_logging=default", "hydra/job_logging=default"):
        if k not in hy:
            hy.append(k)
    sys.argv = [osp.join(recons_root, script)] + hy
    runpy.run_path(osp.join(recons_root, script), run_name="__main__")


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    recons, cpu = None, False
    while argv and argv[0].startswith("--"):
        a = argv.pop(0)
        if a == "--cpu":
            cpu = True
        elif a == "--recons_root":
            recons = argv.pop(0)
        elif a.startswith("--recons_root="):
            recons = a.split("=", 1)[1]
        else:
            raise SystemExit(f"unknown option {a}")
    if not argv:
        raise SystemExit("missing <script>")
    run(C.recons_root(recons), argv[0], argv[1:], cpu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
