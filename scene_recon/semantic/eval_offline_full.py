"""Official benchmark protocols on the FULL sets, sharded over processes (paper Tab. 2: OST-Bench, VSI-Bench,
MindCube-Tiny; driver: scripts/eval_spatial.sh):
  vsibench   official offline VSI-Bench (5,130 Q): 32 frames np.linspace(0, n-1, 32, dtype=int), thinking-in-space
             prompts, greedy, max_new_tokens 16; inputs from prep_offline_full.py (official prompts + lossless frames)
  mindcube   MindCube-Tiny (1,050 Q), official raw_qa prompts, views 1..N, image max_pixels 480^2, greedy
  ost        official OST-Bench multi-round protocol (1,386 scans / 9,528 scored turns; spatial_eval ostbench.run_item:
             every round appends its new images, the history keeps the model's own answers, add_vision_id, official
             prompts; scored with the official OST_evaluator on the official {answer, reason} JSON answers)
The model is the same for every bench: semantic/offline_chat.py (Qwen3.5 chat adapter, sdpa, greedy, non-thinking,
+ the checkpoint's LoRA / ViT / <camera> rows / StreamLink).

  python -m semantic.eval_offline_full infer   --bench B --model uspace_offline --ckpt C --out_dir D --shard k/n [--limit N]
  python -m semantic.eval_offline_full check   --bench B --out_dir D        (exit 4 if predictions are missing)
  python -m semantic.eval_offline_full score   --bench B --out_dir D        (official scorers, CPU)
  python -m semantic.eval_offline_full summary --out_dir D                  -> D/summary.json
(run from scene_recon/; the spatial_eval package is found through SE_CODE_DIR, default <repo>/eval)
Outputs: D/<bench>/{pred_shard*.jsonl, run_meta.json, score.json, official intermediate files}.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import socket
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SR = os.path.dirname(HERE)
if SR not in sys.path:
    sys.path.insert(0, SR)
REPO = os.path.dirname(SR)
SE = os.environ.get("SE_CODE_DIR") or os.path.join(REPO, "eval")
if SE not in sys.path:
    sys.path.insert(0, SE)
from spatial_eval.common.paths import PREPARED  # noqa: E402

PREP = {"vsibench": os.path.join(PREPARED, "vsibench_full_v1.jsonl"),
        "mindcube": os.path.join(PREPARED, "mindcube_tiny_v1.jsonl")}
BLINE = ("ost",)          # benches run through the spatial_eval run_item (not from prepared inputs)


def load_prepared(bench, limit=0):
    rows = [json.loads(line) for line in open(PREP[bench])]
    return rows[:limit] if limit else rows


def bline_module(bench):
    if bench == "ost":
        from spatial_eval.bench import ostbench as B
    elif bench == "vsibench":
        from spatial_eval.bench import vsibench as B
    elif bench == "mindcube":
        from spatial_eval.bench import mindcube as B
    else:
        raise SystemExit(f"unknown bench {bench}")
    return B


def bline_units(bench, limit=0):
    """(B, opts, items, units): units = lists of items run by one shard together."""
    B = bline_module(bench)
    opts = B.default_opts()
    items = B.load_items(opts)
    if limit:
        items = items[:limit]
    units = [[it] for it in items]
    return B, opts, items, units


def _done_qids(out):
    done = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                r = json.loads(line)
                if "error" not in r:
                    done.add(r["qid"])
            except Exception:  # noqa: BLE001
                pass
    return done


def cmd_infer_bline(a):
    B, opts, items, units = bline_units(a.bench, a.limit)
    k, n = map(int, a.shard.split("/"))
    mine = [it for i, u in enumerate(units) if i % n == k for it in u]
    d = os.path.join(a.out_dir, a.bench)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"pred_shard{k:02d}of{n:02d}.jsonl")
    done = _done_qids(out)
    todo = [it for it in mine if it["qid"] not in done]
    print(f"[offline-full] {a.bench} {a.model} shard {k}/{n}: {len(mine)} items, {len(todo)} to run | "
          f"{socket.gethostname()}", flush=True)
    if todo:
        from semantic.offline_chat import build_uspace_offline_chat
        budgets = {kk: opts.get(kk) for kk in ("image_max_pixels", "video_max_pixels", "video_total_pixels")}
        model = build_uspace_offline_chat(a.ckpt if a.model == "uspace_offline" else None, **budgets, bench=a.bench)
        if k == 0:
            meta = {"bench": a.bench, "model": a.model, "ckpt": a.ckpt, "model_info": getattr(model, "info", {}),
                    "opts": opts, "limit": a.limit, "num_shards": n, "cmd": " ".join(sys.argv),
                    "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "protocol": "official OST-Bench multi-round (spatial_eval ostbench.run_item)"}
            json.dump(meta, open(os.path.join(d, "run_meta.json"), "w"), indent=1, default=str)
        t0 = time.time()
        with open(out, "a") as f:
            for i, it in enumerate(todo):
                t1 = time.time()
                try:
                    rec = B.run_item(model, it, opts)
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    rec = {"qid": it["qid"], "error": f"{type(e).__name__}: {e}"}
                    import torch
                    torch.cuda.empty_cache()
                rec["sec"] = round(time.time() - t1, 3)
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                f.flush()
                if i < 2 or (i + 1) % 25 == 0 or i + 1 == len(todo):
                    print(f"[offline-full] {a.bench} {k}/{n} {i + 1}/{len(todo)} {(time.time() - t0) / 60:.1f} min | "
                          f"{str(rec.get('pred', rec.get('error')))[:50]!r}", flush=True)
    print(f"[offline-full] DONE {a.bench} shard {k}/{n}", flush=True)
    return 0


def cmd_infer(a):
    if a.bench in BLINE:
        return cmd_infer_bline(a)
    rows = load_prepared(a.bench, a.limit)
    k, n = map(int, a.shard.split("/"))
    mine = [r for i, r in enumerate(rows) if i % n == k]
    d = os.path.join(a.out_dir, a.bench)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"pred_shard{k:02d}of{n:02d}.jsonl")
    done = _done_qids(out)
    todo = [r for r in mine if r["qid"] not in done]
    print(f"[offline-full] {a.bench} {a.model} shard {k}/{n}: {len(mine)} items, {len(todo)} to run | "
          f"{socket.gethostname()}", flush=True)
    if todo:
        from semantic.offline_chat import build_uspace_offline_chat
        budgets = todo[0]["budgets"]
        model = build_uspace_offline_chat(a.ckpt if a.model == "uspace_offline" else None, **budgets, bench=a.bench)
        if k == 0:
            meta = {"bench": a.bench, "model": a.model, "ckpt": a.ckpt, "model_info": getattr(model, "info", {}),
                    "prepared": PREP[a.bench], "limit": a.limit, "num_shards": n, "cmd": " ".join(sys.argv),
                    "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "protocol": "official offline (Qwen3.5 chat adapter, sdpa, greedy)"}
            json.dump(meta, open(os.path.join(d, "run_meta.json"), "w"), indent=1, default=str)
        t0 = time.time()
        with open(out, "a") as f:
            for i, r in enumerate(todo):
                t1 = time.time()
                try:
                    pred = model.generate(r["messages"], max_new_tokens=r["max_new_tokens"])
                    rec = {"qid": r["qid"], "pred": pred, **r["rec"]}
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    rec = {"qid": r["qid"], "error": f"{type(e).__name__}: {e}"}
                    import torch
                    torch.cuda.empty_cache()
                rec["sec"] = round(time.time() - t1, 3)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if i < 2 or (i + 1) % 50 == 0 or i + 1 == len(todo):
                    print(f"[offline-full] {a.bench} {k}/{n} {i + 1}/{len(todo)} {(time.time() - t0) / 60:.1f} min | "
                          f"{str(rec.get('pred', rec.get('error')))[:50]!r}", flush=True)
    print(f"[offline-full] DONE {a.bench} shard {k}/{n}", flush=True)
    return 0


def load_recs(d):
    recs = {}
    for p in sorted(glob.glob(os.path.join(d, "pred_shard*.jsonl"))):
        for line in open(p):
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if "error" in r and r["qid"] in recs:
                continue
            recs[r["qid"]] = r
    return recs


def cmd_score(a):
    B = bline_module(a.bench)
    d = os.path.join(a.out_dir, a.bench)
    meta = json.load(open(os.path.join(d, "run_meta.json")))
    opts = B.default_opts()
    items = B.load_items(opts)
    if meta.get("limit"):
        items = items[: meta["limit"]]
    recs = load_recs(d)
    ok = [recs[it["qid"]] for it in items if it["qid"] in recs and "error" not in recs[it["qid"]]]
    res = B.score(ok, opts, d, items=items)
    out = {"bench": a.bench, "n_items": len(items), "n_scored": len(ok),
           "n_missing": sum(1 for it in items if it["qid"] not in recs),
           "n_errors": sum(1 for r in recs.values() if "error" in r), "summary": res.get("summary", res),
           "model": meta.get("model"), "ckpt": meta.get("ckpt"), "model_info": meta.get("model_info"),
           "scored": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(out, open(os.path.join(d, "score.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "model_info"}, default=str)[:1500])
    return 0


def cmd_preflight(a):
    """Environment check BEFORE any model is loaded (exit 3 on failure): qwen_vl_utils with fetch_video /
    fetch_image accepting image_patch_size (0.0.14), and one prepared VSI + MindCube sample must turn into model
    inputs (processor, chat template, video / image pathways)."""
    import inspect
    try:
        from semantic.offline_format import _ensure_qvu, build_offline_inputs
        q = _ensure_qvu()
        for fn in ("fetch_video", "fetch_image"):
            if "image_patch_size" not in inspect.signature(getattr(q, fn)).parameters:
                raise RuntimeError(f"qwen_vl_utils.{fn} has no image_patch_size ({q.__file__})")
        from transformers import AutoProcessor
        import transformers
        proc = AutoProcessor.from_pretrained(os.environ.get("USPACE_BASE_CKPT", "Qwen/Qwen3.5-4B"))
        info = {"qwen_vl_utils": q.__file__, "transformers": transformers.__version__}
        for b in (a.benches or "vsibench mindcube").split():
            if b in BLINE:
                _, _, items, units = bline_units(b)
                info[b] = {"items": len(items), "units": len(units)}
                continue
            r = load_prepared(b, 1)[0]
            inp, L0, _ = build_offline_inputs(proc, r["messages"], None, **r["budgets"])
            info[b] = {"tokens": L0, "keys": sorted(k for k in inp if not k.startswith("_"))}
        print("[offline-full] PREFLIGHT OK " + json.dumps(info), flush=True)
        return 0
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print(f"[offline-full] PREFLIGHT FAILED: {type(e).__name__}: {e}", flush=True)
        return 3


def cmd_check(a):
    """Exit 0 only if every item of the bench has a prediction without error (<= --max_err_frac errors) and
    run_meta.json exists; prints the counts."""
    d = os.path.join(a.out_dir, a.bench)
    n_items = len(bline_units(a.bench, a.limit)[2]) if a.bench in BLINE else len(load_prepared(a.bench, a.limit))
    recs = load_recs(d) if os.path.isdir(d) else {}
    n_err = sum(1 for r in recs.values() if "error" in r)
    n_ok = len(recs) - n_err
    has_meta = os.path.exists(os.path.join(d, "run_meta.json"))
    ok = has_meta and n_ok >= n_items * (1.0 - a.max_err_frac) and len(recs) >= n_items
    print(f"[offline-full] CHECK {a.bench}: items {n_items} preds {len(recs)} errors {n_err} run_meta {has_meta} "
          f"-> {'OK' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 4


def cmd_summary(a):
    s = {"name": os.path.basename(os.path.normpath(a.out_dir)), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    for b in ("vsibench", "mindcube", "ost"):
        if not os.path.isdir(os.path.join(a.out_dir, b)):
            continue
        p = os.path.join(a.out_dir, b, "score.json")
        if os.path.exists(p):
            sc = json.load(open(p))
            s[b] = {k: sc[k] for k in ("n_items", "n_scored", "n_missing", "n_errors", "summary", "model", "ckpt")}
        else:
            s[b] = None
    json.dump(s, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps(s, default=str)[:2000])
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["infer", "score", "summary", "preflight", "check"])
    ap.add_argument("--bench", choices=["vsibench", "mindcube", "ost"])
    ap.add_argument("--benches", default="", help="preflight: space-separated benches to check")
    ap.add_argument("--model", default="uspace_offline", choices=["qwen35_base", "uspace_offline"])
    ap.add_argument("--ckpt", default=None, help="<checkpoint>/camera_head.pt (uspace_offline)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0, help=">0: first N items only (smoke test)")
    ap.add_argument("--max_err_frac", type=float, default=0.0)
    a = ap.parse_args()
    return {"infer": cmd_infer, "score": cmd_score, "summary": cmd_summary, "preflight": cmd_preflight,
            "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
