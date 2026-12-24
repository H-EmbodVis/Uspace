"""ScanNet video pose (paper Tab. 1 "Video pose / ScanNet", ATE and RPE_r): the same evo Sim(3) ATE / RPE (delta 1
frame) as the harness Sintel / TUM rows (G2VLM relpose/evo_utils.eval_metrics), GT = pose_90.txt read by
load_traj(traj_format="replica"); mean over the 100 sequences, none skipped. ScanNet marks lost-tracking frames with
-inf GT poses (e.g. 3 frames of scene0711_00): the model still sees all 90 frames, and those frames are removed from
both trajectories before scoring (counted per sequence).

  python eval/geometry/score_scannet_pose.py --pred_root outputs/geometry/scannet_poses --name uspace \
      --out_dir outputs/geometry/scores
CPU only; needs evo==1.31.0 (the harness requirements). Expects <pred_root>/<name>/scannetv2/<seq>.npy, (90, 4, 4)
w2c (infer_suite.py --task scannet).
"""
import argparse
import contextlib
import csv
import importlib.util
import json
import os
import os.path as osp
import sys

import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)
import geo_common as C  # noqa: E402


def load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def quiet(fn, *a, **k):
    with open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
        return fn(*a, **k)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pred_root", required=True)
    ap.add_argument("--name", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--recons_root", default=None)
    ap.add_argument("--data_root", default=None)
    a = ap.parse_args()
    R = C.recons_root(a.recons_root)
    root = C.data_root(a.data_root, R)
    U = osp.abspath(a.out_dir)
    g = load(osp.join(R, "relpose/evo_utils.py"), "g2_pose_score")
    man = C.scannet_items(root)

    def valid_gt(it):
        """(boolean mask over the 90 frames, path of a pose file holding only the finite GT rows)"""
        raw = np.loadtxt(it["gt_path"])
        assert raw.shape == (it["n_frames"], 16)
        ok = np.isfinite(raw).all(1)
        path = osp.join(U, "scannet_gt_valid", it["seq"] + ".txt")
        os.makedirs(osp.dirname(path), exist_ok=True)
        np.savetxt(path, raw[ok])
        return ok, path

    # GT oracle: GT scored against itself must give ~0
    for it in man[:3]:
        ok, gp = valid_gt(it)
        gt = g.load_traj(gp, traj_format="replica")
        assert len(gt[0]) == ok.sum()
        m = quiet(g.eval_metrics, [gt[0].copy(), gt[1].copy()], [gt[0].copy(), gt[1].copy()],
                  filename=osp.join(U, "scannet_gt_valid", it["seq"] + "_oracle.txt"))
        assert m[0] < 1e-6 and m[1] < 1e-6 and m[2] < 1e-4, m
    rows, agg = [], []
    for model in a.name:
        vals = []
        for it in man:
            w = np.load(osp.join(a.pred_root, model, "scannetv2", it["seq"] + ".npy"))
            n = it["n_frames"]
            assert w.shape == (n, 4, 4) and np.isfinite(w).all(), (model, it["seq"])
            r = w[:, :3, :3]
            np.testing.assert_allclose(r @ r.transpose(0, 2, 1), np.broadcast_to(np.eye(3), (n, 3, 3)), atol=1e-4)
            np.testing.assert_allclose(np.linalg.det(r), 1, atol=1e-4)
            rt = r.transpose(0, 2, 1)
            c2w = np.concatenate([rt, -rt @ w[:, :3, 3:4]], axis=2)
            ok, gp = valid_gt(it)
            pred = g.get_tum_poses(c2w[ok])
            gt = g.load_traj(gp, traj_format="replica")
            assert len(gt[0]) == ok.sum() == len(pred[0])
            out = osp.join(U, "scannet_pose_logs", model)
            os.makedirs(out, exist_ok=True)
            m = quiet(g.eval_metrics, [pred[0].copy(), pred[1].copy()], [gt[0].copy(), gt[1].copy()],
                      filename=osp.join(out, it["seq"] + ".txt"))
            assert np.isfinite(m).all()
            rec = dict(model=model, dataset="scannetv2", seq=it["seq"], n_frames=n, n_frames_scored=int(ok.sum()),
                       ATE=float(m[0]), RPE_trans=float(m[1]), RPE_rot=float(m[2]))
            vals.append(rec)
            rows.append(rec)
        ag = dict(model=model, dataset="scannetv2", n_sequences=len(vals), n_frames=sum(x["n_frames"] for x in vals),
                  n_frames_scored=sum(x["n_frames_scored"] for x in vals), n_skipped=0,
                  **{k: float(np.mean([x[k] for x in vals])) for k in ["ATE", "RPE_trans", "RPE_rot"]})
        agg.append(ag)
        print(json.dumps(ag), flush=True)
    tag = "_".join(a.name)
    os.makedirs(U, exist_ok=True)
    with open(osp.join(U, f"scannet_pose_{tag}.json"), "w") as f:
        json.dump(dict(aggregates=agg, sequences=rows, gt_oracle_passed=True), f, indent=1)
    with open(osp.join(U, f"scannet_pose_{tag}.csv"), "w") as f:
        wr = csv.DictWriter(f, fieldnames=list(agg[0]))
        wr.writeheader()
        wr.writerows(agg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
