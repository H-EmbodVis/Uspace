#!/usr/bin/env python
"""
Split the extracted nuScenes scene-recon jsonl into TRAIN / VAL using the
*official* nuScenes devkit split (700 train / 150 val scenes) — the canonical
division every nuScenes paper reports on.

WHY: the joint scene-recon eval previously ran on the same jsonl the model
trained on (train-on-test leakage). MP3D already has a proper held-out split;
this gives nuScenes the same treatment without re-extracting, by routing each
already-extracted (scene,cam) sequence to train/val by its scene id.

The 150 VAL scene ids below are copied verbatim from the nuScenes devkit
`nuscenes/utils/splits.py` (`val` list, v1.0-trainval). Embedding them as a
literal keeps this script dependency-free (the devkit pulls tensorflow/sklearn/
matplotlib at import time, none of which we need just to split a jsonl).

Each emitted record also gets `"source": "nuscenes"` added — the original
extractor omits it, so eval was bucketing these as "unknown". MP3D/Waymo already
carry `source`, so this aligns the per-source reporting.

Usage:
    python split_nuscenes_official.py \
        --jsonl nuscenes_scene_recon_6cam/scene_recon.jsonl
    # writes scene_recon_train.jsonl + scene_recon_val.jsonl alongside it
"""
import argparse
import json
import os

# Official nuScenes v1.0-trainval VAL split (150 scenes), from devkit
# nuscenes/utils/splits.py. Train = the remaining 700 trainval scenes.
NUSC_VAL_SCENES = {
    "scene-0003", "scene-0012", "scene-0013", "scene-0014", "scene-0015", "scene-0016",
    "scene-0017", "scene-0018", "scene-0035", "scene-0036", "scene-0038", "scene-0039",
    "scene-0092", "scene-0093", "scene-0094", "scene-0095", "scene-0096", "scene-0097",
    "scene-0098", "scene-0099", "scene-0100", "scene-0101", "scene-0102", "scene-0103",
    "scene-0104", "scene-0105", "scene-0106", "scene-0107", "scene-0108", "scene-0109",
    "scene-0110", "scene-0221", "scene-0268", "scene-0269", "scene-0270", "scene-0271",
    "scene-0272", "scene-0273", "scene-0274", "scene-0275", "scene-0276", "scene-0277",
    "scene-0278", "scene-0329", "scene-0330", "scene-0331", "scene-0332", "scene-0344",
    "scene-0345", "scene-0346", "scene-0519", "scene-0520", "scene-0521", "scene-0522",
    "scene-0523", "scene-0524", "scene-0552", "scene-0553", "scene-0554", "scene-0555",
    "scene-0556", "scene-0557", "scene-0558", "scene-0559", "scene-0560", "scene-0561",
    "scene-0562", "scene-0563", "scene-0564", "scene-0565", "scene-0625", "scene-0626",
    "scene-0627", "scene-0629", "scene-0630", "scene-0632", "scene-0633", "scene-0634",
    "scene-0635", "scene-0636", "scene-0637", "scene-0638", "scene-0770", "scene-0771",
    "scene-0775", "scene-0777", "scene-0778", "scene-0780", "scene-0781", "scene-0782",
    "scene-0783", "scene-0784", "scene-0794", "scene-0795", "scene-0796", "scene-0797",
    "scene-0798", "scene-0799", "scene-0800", "scene-0802", "scene-0904", "scene-0905",
    "scene-0906", "scene-0907", "scene-0908", "scene-0909", "scene-0910", "scene-0911",
    "scene-0912", "scene-0913", "scene-0914", "scene-0915", "scene-0916", "scene-0917",
    "scene-0919", "scene-0920", "scene-0921", "scene-0922", "scene-0923", "scene-0924",
    "scene-0925", "scene-0926", "scene-0927", "scene-0928", "scene-0929", "scene-0930",
    "scene-0931", "scene-0962", "scene-0963", "scene-0966", "scene-0967", "scene-0968",
    "scene-0969", "scene-0971", "scene-0972", "scene-1059", "scene-1060", "scene-1061",
    "scene-1062", "scene-1063", "scene-1064", "scene-1065", "scene-1066", "scene-1067",
    "scene-1068", "scene-1069", "scene-1070", "scene-1071", "scene-1072", "scene-1073",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="nuscenes_scene_recon_6cam/scene_recon.jsonl",
                    help="extracted nuScenes scene_recon.jsonl (all 850 scenes)")
    args = ap.parse_args()

    assert len(NUSC_VAL_SCENES) == 150, f"val list corrupted: {len(NUSC_VAL_SCENES)}"
    src_path = args.jsonl
    out_dir = os.path.dirname(os.path.abspath(src_path))
    train_path = os.path.join(out_dir, "scene_recon_train.jsonl")
    val_path = os.path.join(out_dir, "scene_recon_val.jsonl")

    n_total = 0
    train_scenes, val_scenes = set(), set()
    n_train, n_val = 0, 0
    with open(src_path) as fin, \
         open(train_path, "w") as ftr, open(val_path, "w") as fva:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec["source"] = "nuscenes"  # additive: extractor omits it -> eval saw "unknown"
            n_total += 1
            scene = rec["scene"]
            if scene in NUSC_VAL_SCENES:
                fva.write(json.dumps(rec, ensure_ascii=False) + "\n")
                val_scenes.add(scene); n_val += 1
            else:
                ftr.write(json.dumps(rec, ensure_ascii=False) + "\n")
                train_scenes.add(scene); n_train += 1

    print(f"[split] read {n_total} sequences from {src_path}")
    print(f"[split] TRAIN: {n_train} seqs / {len(train_scenes)} scenes -> {train_path}")
    print(f"[split]   VAL: {n_val} seqs / {len(val_scenes)} scenes -> {val_path}")

    # fail loud if the extracted set ever drifts from the canonical 850 = 700+150
    overlap = train_scenes & val_scenes
    assert not overlap, f"train/val scene overlap (leakage!): {sorted(overlap)[:5]}"
    assert n_train + n_val == n_total, "sequence count mismatch"
    if len(val_scenes) != 150:
        print(f"[split] WARNING: {len(val_scenes)}/150 official val scenes present "
              f"(extracted set is a subset of trainval)")
    if len(train_scenes) != 700:
        print(f"[split] WARNING: {len(train_scenes)}/700 train scenes present")
    print("[split] OK — disjoint train/val by official nuScenes scene split")


if __name__ == "__main__":
    main()
