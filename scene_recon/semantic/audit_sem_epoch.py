"""Audit an epoch-mode semantic run: was every corpus record trained exactly once?

Reads <run_dir>/sem_trace/rank*.tsv (one line per optimizer step and rank, written by
SemanticTrainer.trace) and the corpus manifest; a resume re-runs the steps after its checkpoint, so the
LAST line per (rank, step) counts. Reports per source: corpus size, trained once, trained more than once
(duplicates), skipped (unreadable / over-long, never trained), not reached; plus geometry slots and step gaps.
Writes <run_dir>/sem_trace/audit.json. A run resumed into a NEW dir: pass the earlier dir(s) with
--prev_run_dir (read first, so the resumed run's lines win).

    cd scene_recon && python3 -m semantic.audit_sem_epoch --run_dir <out> [--corpus <manifest.jsonl>]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from semantic.data import load_corpus  # noqa: E402


def corpus_from_run(run_dir):
    info = json.load(open(os.path.join(run_dir, "run_info.json")))
    argv = info.get("argv") or []
    cfg = argv[argv.index("--semantic_cfg") + 1]
    return json.load(open(cfg))["corpus"]


def read_traces(trace_dir, prev_dirs=()):
    last = {}                      # (rank, step) -> (status, uid, src, gi, tries, err)
    paths = [p for d in list(prev_dirs) + [trace_dir] for p in sorted(glob.glob(os.path.join(d, "rank*.tsv")))]
    for path in paths:
        rank = int(re.search(r"rank(\d+)\.tsv$", path).group(1))
        for line in open(path):
            if not line.strip() or line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            last[(rank, int(f[0]))] = (f[1], int(f[2]), f[3], int(f[4]), int(f[5]), f[6] if len(f) > 6 else "")
    return last


def audit(manifest, last, total_steps=None):
    man = load_corpus(manifest)
    n_sem = len(man["line"])
    src_of = man["src"]
    ok = collections.Counter()
    skipped = set()
    errs = collections.Counter()
    n_geom = 0
    steps = collections.defaultdict(set)
    for (rank, step), (status, uid, src, gi, tries, err) in last.items():
        steps[rank].add(step)
        if status == "geom":
            n_geom += 1
            continue
        if not 0 <= uid < n_sem or src_of[uid] != src:
            raise SystemExit(f"rank {rank} step {step}: uid {uid} / {src} does not match the manifest")
        if status == "ok":
            ok[uid] += 1
        elif status == "skip":
            skipped.add(uid)
            errs[err.split(":")[0]] += 1
    skipped -= set(ok)
    per = {}
    for name in man["stats"]["sources"]:
        uids = [u for u in range(n_sem) if src_of[u] == name]
        once = sum(1 for u in uids if ok[u] == 1)
        multi = [u for u in uids if ok[u] > 1]
        sk = sum(1 for u in uids if u in skipped)
        per[name] = {"corpus": len(uids), "trained_once": once, "trained_multi": len(multi),
                     "extra_draws": int(sum(ok[u] - 1 for u in multi)), "skipped": sk,
                     "not_reached": len(uids) - once - len(multi) - sk}
    tot = {k: sum(v[k] for v in per.values()) for k in next(iter(per.values()))}
    gaps = {}
    for rank, st in steps.items():
        hi = (total_steps - 1) if total_steps else max(st)
        miss = sorted(set(range(0, hi + 1)) - st)
        if miss:
            gaps[rank] = {"n": len(miss), "first": miss[:10]}
    if tot["trained_multi"]:
        verdict = f"FAIL: {tot['trained_multi']} records trained more than once"
    elif tot["not_reached"]:
        verdict = f"INCOMPLETE: {tot['not_reached']} records not reached (run unfinished?)"
    elif tot["skipped"]:
        verdict = f"PASS with skips: no record trained twice, {tot['skipped']} skipped"
    else:
        verdict = "PASS: every record trained exactly once"
    return {"manifest": os.path.abspath(manifest), "manifest_sha256": man["sha256"], "n_sem": n_sem,
            "ranks": len(steps), "steps_logged": len(last), "geometry_slots": n_geom, "per_source": per,
            "total": tot, "skip_errors": dict(errs), "step_gaps": gaps, "verdict": verdict}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--corpus", default=None, help="manifest (default: the run's semantic_cfg 'corpus')")
    ap.add_argument("--total_steps", type=int, default=None, help="check for missing steps up to this count")
    ap.add_argument("--prev_run_dir", action="append", default=[], help="earlier run dir(s) of a resume chain")
    a = ap.parse_args()
    manifest = a.corpus or corpus_from_run(a.run_dir)
    rep = audit(manifest, read_traces(os.path.join(a.run_dir, "sem_trace"),
                                      [os.path.join(d, "sem_trace") for d in a.prev_run_dir]), a.total_steps)
    out = os.path.join(a.run_dir, "sem_trace", "audit.json")
    json.dump(rep, open(out, "w"), indent=1)
    print(f"{'source':<10} {'corpus':>8} {'once':>8} {'multi':>6} {'skip':>6} {'unreached':>9}")
    for name, v in list(rep["per_source"].items()) + [("TOTAL", rep["total"])]:
        print(f"{name:<10} {v['corpus']:>8} {v['trained_once']:>8} {v['trained_multi']:>6} {v['skipped']:>6} "
              f"{v['not_reached']:>9}")
    print(f"geometry slots {rep['geometry_slots']} | ranks {rep['ranks']} | step gaps {rep['step_gaps'] or 'none'}"
          f" | skip errors {rep['skip_errors'] or 'none'}")
    print(rep["verdict"], "->", out)


if __name__ == "__main__":
    main()
