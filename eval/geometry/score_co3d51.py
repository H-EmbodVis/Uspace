"""Co3Dv2 camera pose, all 51 categories (paper Tab. 1 "Camera pose", RRA@30 / RTA@30 / AUC@30).

Ground truth: the unmodified G2VLM harness Co3dDataset (datasets/co3d_v2.py) on test annotations of ALL 51
categories (<annotations>/<category>_test.jgz, made by the harness's datasets/preprocess/prepare_co3dv2.py run with
every category); pair errors from the harness relpose.metric (se3_to_relative_pose_error = max(rotation,
translation-direction) angle per view pair, 45 pairs per sequence; calculate_auc_np at 30 deg). Metrics are pooled
over all 112,860 pairs of the 2,508 sequences of the frozen seed-42 map (manifests/co3d51.json).

  python eval/geometry/score_co3d51.py --pred_root outputs/geometry/relpose_pred --name uspace \
      --annotations <dir with {category}_test.jgz> [--recons_root ...] [--data_root ...] --out_dir outputs/geometry/scores
CPU only. Expects <pred_root>/<name>/CO3Dv2/<seq>.npy, (10, 4, 4) w2c (infer_suite.py --task co3d51).
"""
import argparse
import csv
import hashlib
import json
import os
import os.path as osp
import sys

import numpy as np
import torch

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)
import geo_common as C  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pred_root", required=True)
    p.add_argument("--name", nargs="+", required=True)
    p.add_argument("--annotations", required=True, help="dir with the {category}_test.jgz of all 51 categories")
    p.add_argument("--recons_root", default=None)
    p.add_argument("--data_root", default=None, help="harness data root; images under co3dv2/data/")
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    R = C.recons_root(a.recons_root)
    root = C.data_root(a.data_root, R)
    ann = osp.abspath(a.annotations)
    pred_root = osp.abspath(a.pred_root)
    out_dir = osp.abspath(a.out_dir)
    sys.path.insert(0, R)
    os.chdir(R)
    from datasets.co3d_v2 import Co3dDataset
    from relpose.metric import se3_to_relative_pose_error, calculate_auc_np

    items = C.load_manifest("co3d51.json")["items"]
    ds = Co3dDataset(osp.join(root, "co3dv2", "data"), ann, categories="all")
    assert set(ds.sequence_list) == {x["seq"] for x in items}, "annotations do not cover exactly the 2,508 sequences"
    gts = {it["seq"]: ds.get_data(sequence_name=it["seq"], ids=it["ids"])["extrs"] for it in items}

    def metrics(r, t):
        return dict(rra30=float(np.mean(r < 30) * 100), rta30=float(np.mean(t < 30) * 100),
                    auc30=float(calculate_auc_np(r, t, 30)[0] * 100))

    os.makedirs(out_dir, exist_ok=True)
    man_sha = hashlib.sha256(open(osp.join(C.MANIFESTS, "co3d51.json"), "rb").read()).hexdigest()
    for name in a.name:
        d = osp.join(pred_root, name, "CO3Dv2")
        have = {osp.splitext(q)[0] for q in os.listdir(d) if q.endswith(".npy")} if osp.isdir(d) else set()
        miss = [x["seq"] for x in items if x["seq"] not in have]
        if miss:
            print(name, "INCOMPLETE", len(items) - len(miss), "/", len(items))
            continue
        rs, ts, rows = [], [], []
        for it in items:
            x = np.load(osp.join(d, it["seq"] + ".npy"))
            assert x.shape == (10, 4, 4) and np.isfinite(x).all(), it["seq"]
            gt = gts[it["seq"]]
            r, t = se3_to_relative_pose_error(torch.from_numpy(x).to(gt), gt, 10)
            r, t = r.numpy(), t.numpy()
            assert np.isfinite(r).all() and np.isfinite(t).all()
            rs.append(r)
            ts.append(t)
            rows.append(dict(seq=it["seq"], category=it["category"], **metrics(r, t)))
        res = dict(model=name, n_sequences=len(items), n_pairs=int(sum(x.size for x in rs)),
                   metrics=metrics(np.concatenate(rs), np.concatenate(ts)), manifest_sha256=man_sha)
        with open(osp.join(out_dir, f"{name}_co3d51.json"), "w") as f:
            json.dump(res, f, indent=1)
        with open(osp.join(out_dir, f"{name}_co3d51_per_sequence.csv"), "w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name, json.dumps(res["metrics"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
