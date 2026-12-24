"""Shared paths for the geometry evaluation (no model / torch imports here).

Roots (CLI flags win over environment variables, which win over the defaults):
  G2VLM_RECONS_ROOT   the G2VLM evaluation harness, <G2VLM clone>/eval_code/recons, with the Uspace overlay applied
                      (eval/geometry/install_harness.sh). Default: <repo>/third_party/G2VLM/eval_code/recons
  USPACE_GEO_DATA      benchmark data in the harness layout (sintel/, nyu-v2/, eth3d/, 7scenes/, co3dv2/, tum/,
                      kitti/, scannetv2/). Default: <G2VLM_RECONS_ROOT>/datas
The frozen input manifests (frame lists / view ids / order) ship in eval/geometry/manifests/ with paths relative to
the data root.
"""
import json
import os
import os.path as osp

HERE = osp.dirname(osp.abspath(__file__))
REPO = osp.abspath(osp.join(HERE, "..", ".."))
MANIFESTS = osp.join(HERE, "manifests")


def recons_root(arg=None):
    r = arg or os.environ.get("G2VLM_RECONS_ROOT") or osp.join(REPO, "third_party", "G2VLM", "eval_code", "recons")
    return osp.abspath(r)


def data_root(arg=None, recons=None):
    d = arg or os.environ.get("USPACE_GEO_DATA") or osp.join(recons_root(recons), "datas")
    return osp.abspath(d)


def load_manifest(name):
    with open(osp.join(MANIFESTS, name)) as f:
        return json.load(f)


def shard(items, spec):
    """items i with i % n == k for spec "k/n"."""
    k, n = map(int, spec.split("/"))
    assert 0 <= k < n, spec
    return [it for i, it in enumerate(items) if i % n == k]


def co3d51_items(root):
    """All-51-category Co3Dv2 test sequences (2,508), seed-42 frozen map of ten randomly ordered views each."""
    m = load_manifest("co3d51.json")
    out = []
    for it in m["items"]:
        imgs = [osp.join(root, m["image_path"].format(category=it["category"], seq=it["seq"], frame=f))
                for f in it["frames"]]
        out.append(dict(it, imgs=imgs))
    return out


def video_items(dataset, root):
    """sintel / kitti: full sequences in temporal (sorted file-name) order with their GT depth files."""
    m = load_manifest(f"{dataset}_video.json")
    out = []
    for s in m["sequences"]:
        imgs = [osp.join(root, m["image_path"].format(seq=s["seq"], frame=f)) for f in s["frames"]]
        gts = [osp.join(root, m["gt_path"].format(seq=s["seq"], frame=f)) for f in s["gt_frames"]]
        out.append(dict(seq=s["seq"], n_frames=s["n_frames"], imgs=imgs, gts=gts))
    return out


def scannet_items(root):
    """ScanNet-v2 test scenes scene0707_00..scene0806_00, 90 frames each (frames 0, 3, .., 267)."""
    m = load_manifest("scannet_video.json")
    out = []
    for s in m["sequences"]:
        n = s["n_frames"]
        out.append(dict(seq=s["seq"], n_frames=n,
                        imgs=[osp.join(root, m["image_path"].format(seq=s["seq"], k=k)) for k in range(n)],
                        gts=[osp.join(root, m["gt_depth_path"].format(seq=s["seq"], k=k)) for k in range(n)],
                        gt_path=osp.join(root, m["gt_pose_path"].format(seq=s["seq"]))))
    return out


def mv_manifest(root):
    """ETH3D (keyframe every 5) / 7-Scenes dense (every 40): the harness views of every sequence, in harness order."""
    m = load_manifest("mv.json")
    for ds in m:
        for it in m[ds]["items"]:
            it["imgs"] = [osp.join(root, p) for p in it["imgs"]]
    return m
