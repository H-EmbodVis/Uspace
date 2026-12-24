"""Apply the Q0 / QS scan (<scan dir>/<dir>__<name>.jsonl) to a scene_recon list.
Record dropped iff scan fail is set (low_consistency / no_overlap / too_few_frames / static / error) or the record
has no scan line; otherwise the scan's `drop` frame indices (bad pose, low valid depth, QS duplicates) are removed.
Writes derived_v14/q0/<dir>__<name>.jsonl and appends one stats line to derived_v14/q0/stats.jsonl.

usage: python3 data_process/nuscenes_scene_recon/make_q0_filtered_v14.py <list.jsonl> [...]"""
import json, os, sys

SCAN = os.environ.get("USPACE_Q0_SCAN_DIR", os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "scene_recon", "quality_scan"))   # per-list scan files (not released)
OUT = os.path.join(os.environ.get("USPACE_DATA_ROOT", "data"), "scene_recon", "derived_v14", "q0")


def main():
    os.makedirs(OUT, exist_ok=True)
    for lst in sys.argv[1:]:
        lst = os.path.abspath(lst)
        n = os.path.basename(os.path.dirname(lst)) + "__" + os.path.basename(lst)[:-6]
        scan = {}
        for ln in open(os.path.join(SCAN, n + ".jsonl")):
            o = json.loads(ln)
            scan[o["scene"]] = o
        st = dict(list=lst, name=n, rec_in=0, rec_out=0, fr_in=0, fr_out=0, no_scan=0, fail={})
        tmp = os.path.join(OUT, n + ".jsonl.tmp")
        with open(lst) as f, open(tmp, "w") as g:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                st["rec_in"] += 1
                st["fr_in"] += len(r["frames"])
                o = scan.get(r["scene"])
                if o is None:
                    st["no_scan"] += 1
                    continue
                if o.get("fail"):
                    st["fail"][o["fail"]] = st["fail"].get(o["fail"], 0) + 1
                    continue
                drop = set(o.get("drop") or [])
                if drop:
                    r["frames"] = [fr for i, fr in enumerate(r["frames"]) if i not in drop]
                    r["num_frames"] = len(r["frames"])
                r["q0_med"] = round(o["q_med"], 4) if o.get("q_med") is not None else None
                st["rec_out"] += 1
                st["fr_out"] += len(r["frames"])
                g.write(json.dumps(r) + "\n")
        os.replace(tmp, os.path.join(OUT, n + ".jsonl"))
        with open(os.path.join(OUT, "stats.jsonl"), "a") as h:
            h.write(json.dumps(st) + "\n")
        print(f"{n:60s} rec {st['rec_in']:6d} -> {st['rec_out']:6d}  frames {st['fr_in']:8d} -> {st['fr_out']:8d}  "
              f"fail {st['fail']} no_scan {st['no_scan']}", flush=True)


if __name__ == "__main__":
    main()
