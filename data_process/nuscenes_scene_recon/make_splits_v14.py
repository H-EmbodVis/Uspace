"""Train / val splits of the v14 sources from their Q0-filtered lists (derived_v14/q0/).
Val = a small held-out set for the diagnostics manifests (build_manifests *_val), never trained on:
  tartanground(mc)  record "split" field (extractor VAL_ENVS, TartanAirV2's 10 val environments)
  pointodyssey      6 scenes, first by sha1(scene name with trailing _/f variants stripped) -> whole families
  spring            3 sequences by sha1(seq)
  ase               10 scenes by sha1(seq)
  arkitscenes       videos of the first 15 visits by sha1(visit) (raw_train_val_splits.csv; visit NA -> the video)
  megadepthx        record "split" field (extractor: 10 scenes by sha1(scene) -> val)
  infinigentraj     record "split" field (official layout-level split)
  uco3d             20 sequences by sha1(seq)
  vkitti2           2 (scene, variation) groups by sha1 -> both cameras of those groups
  kitti360          1 drive by sha1(drive) -> all chunks of that drive (adjacent chunks overlap, so whole drive)
  kubric            20 scenes by sha1(seq) (one record per scene)
  flyingindoors     10 scenes by sha1(seq = scene id) -> all 4 trajectories of each
  ase_full          10 scenes by sha1(seq) (raw ASE release, CUT3R scene ids excluded at extraction)
  3rscan            record "split" field (extractor: 10 VALIDATION references by sha1 + all their rescans; TEST excluded)
  taskonomy         1 building by sha1(building) -> all its room records (tiny split, 34 buildings)
  omniworld         3 scenes by sha1(seq = uid) -> all their splits (official test splits dropped at extraction)
  unreal4k          1 scene by sha1(seq = <scene>_cam0) -> all its chunks (9 scenes, left camera)
  aerialmegadepth   3 scenes by sha1(seq = MegaDepth scene id) -> all their records
  infinigensv       record "split" field (official val -> val; official train + test -> train; left camera)
  matrixcity        10 street chunks by sha1(scene) (one UE5 city pair; chunks = road segments)
  matrixcityaerial  1 aerial block by sha1(scene) (10 small_city blocks, one record each)
Outputs <ds>_split/scene_recon_<ds>_{train,val}.jsonl under $USPACE_DATA_ROOT/scene_recon (the CUT3R sets and PointOdyssey
share the extractor output name; that unfiltered list is kept as *_raw.jsonl).

usage: python3 make_splits_v14.py <ds> [...]   (ds in tartanground tartangroundmc pointodyssey spring ase arkitscenes)"""
import csv, hashlib, json, os, re, sys

P = os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "scene_recon")
Q = P + "/derived_v14/q0"
ARKIT_CSV = os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "ARKitScenes", "tools", "raw", "raw_train_val_splits.csv")
SRC = {
    "tartanground": ["uspace_v14__scene_recon_tartanground"],
    "tartangroundmc": ["uspace_v14__scene_recon_tartangroundmc"],
    "pointodyssey": ["pointodyssey_split__scene_recon_pointodyssey_train"],
    "spring": ["spring_split__scene_recon_spring_train"],
    "ase": ["ase_split__scene_recon_ase_train"],
    "arkitscenes": ["arkitscenes_split__scene_recon_arkitscenes_highres_train",
                    "arkitscenes_split__scene_recon_arkitscenes_lowres_train"],
    "megadepthx": ["uspace_v14__scene_recon_megadepthx_all"],
    "infinigentraj": ["infinigentraj_split__scene_recon_infinigentraj_all"],
    "uco3d": ["uco3d_split__scene_recon_uco3d_all"],
    "vkitti2": ["vkitti2_split__scene_recon_vkitti2_all"],
    "kitti360": ["kitti360_split__scene_recon_kitti360_all"],
    "kubric": ["kubric_split__scene_recon_kubric_all"],
    "flyingindoors": ["flyingindoors_split__scene_recon_flyingindoors_all"],
    "3rscan": ["3rscan_split__scene_recon_3rscan_all"],
    "ase_full": ["ase_full_split__scene_recon_ase_full_all"],
    "taskonomy": ["taskonomy_split__scene_recon_taskonomy_all"],
    "omniworld": ["omniworld_split__scene_recon_omniworld_all"],
    "unreal4k": ["unreal4k_split__scene_recon_unreal4k_all"],
    "aerialmegadepth": ["aerialmegadepth_split__scene_recon_aerialmegadepth_all"],
    "infinigensv": ["infinigensv_split__scene_recon_infinigensv_all"],
    "matrixcity": ["matrixcity_split__scene_recon_matrixcity_all"],
    "matrixcityaerial": ["matrixcityaerial_split__scene_recon_matrixcityaerial_all"],
}
N_VAL = {"pointodyssey": 6, "spring": 3, "ase": 10, "arkitscenes": 15, "uco3d": 20, "vkitti2": 2, "kitti360": 1, "kubric": 20, "flyingindoors": 10, "ase_full": 10, "taskonomy": 1, "omniworld": 3, "unreal4k": 1, "aerialmegadepth": 3, "matrixcity": 10, "matrixcityaerial": 1}
FIELD_SPLIT = ("tartanground", "tartangroundmc", "megadepthx", "infinigentraj", "3rscan", "infinigensv")


def h(s):
    return hashlib.sha1(s.encode()).hexdigest()


def group_key(ds, r):
    if ds == "pointodyssey":
        return re.sub(r"(_f\d*|_)+$", "", r["scene"].split("pointodyssey_train_", 1)[-1])
    if ds == "arkitscenes":
        return VISIT.get(r["seq"], r["seq"])
    if ds == "vkitti2":
        return r["vkitti_scene"] + "/" + r["variation"]
    if ds == "kitti360":
        return r["drive"]
    if ds == "taskonomy":
        return r["building"]
    if ds in ("matrixcity", "matrixcityaerial"):
        return r["scene"]
    return r["seq"]


VISIT = {}


def main():
    for row in csv.DictReader(open(ARKIT_CSV)):
        if row["visit_id"] not in ("", "NA"):
            VISIT[row["video_id"]] = "visit_" + row["visit_id"]
    for ds in sys.argv[1:]:
        recs = []
        for n in SRC[ds]:
            recs += [json.loads(l) for l in open(os.path.join(Q, n + ".jsonl"))]
        if ds in FIELD_SPLIT:
            val = {i for i, r in enumerate(recs) if r.get("split") == "val"}
        else:
            groups = sorted({group_key(ds, r) for r in recs}, key=h)
            vg = set(groups[:N_VAL[ds]])
            val = {i for i, r in enumerate(recs) if group_key(ds, r) in vg}
        d = os.path.join(P, f"{ds}_split")
        os.makedirs(d, exist_ok=True)
        for split, sel in (("train", lambda i: i not in val), ("val", lambda i: i in val)):
            out = os.path.join(d, f"scene_recon_{ds}_{split}.jsonl")
            if os.path.exists(out) and not os.path.exists(out[:-6] + "_raw.jsonl") and split == "train" \
                    and ds in ("spring", "ase", "pointodyssey"):
                os.replace(out, out[:-6] + "_raw.jsonl")  # keep the unfiltered extractor list
            n_r = n_f = 0
            with open(out + ".tmp", "w") as f:
                for i, r in enumerate(recs):
                    if sel(i):
                        r["split"] = split
                        f.write(json.dumps(r) + "\n")
                        n_r += 1
                        n_f += r["num_frames"]
            os.replace(out + ".tmp", out)
            print(f"{ds:15s} {split:5s} records {n_r:6d} frames {n_f:8d} -> {out}", flush=True)


if __name__ == "__main__":
    main()
