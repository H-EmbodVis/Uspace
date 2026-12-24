#!/usr/bin/env python3
"""Per-frame latency of the Uspace streaming engine, and the equivalence check of the graph engine.

Protocol (the one behind the latency figure of the paper): every sequence is one stream in the "turn" layout with no
question pending, so each frame costs the vision encoder, StreamLink, one language-model pass over the frame's turn
(the committed Silence token folded into it), depth, camera pose and the state decision. Frames are decoded and
preprocessed before the stream starts; the timer covers the model only and synchronises the GPU after every frame.
The first sequence is a warm-up (kernel compilation, graph capture) and is not reported; the reported value at frame
k is the median over the other sequences.

    python tools/time_stream.py --ckpt <ckpt> --seqs seqs.json --out timing.json            # graph engine
    python tools/time_stream.py --ckpt <ckpt> --seqs seqs.json --out eager.json --no_graph  # fast=True, no graphs
    python tools/time_stream.py --ckpt <ckpt> --frames_dir <dir> --check --check_qa "Where is the door?@8"

  --seqs        JSON list of {"seq": name, "files": [image paths in temporal order]}
  --frames_dir  one sequence = the images of a folder, in name order (repeated --repeat times: warm-up + timed runs)
  --check       sequence 0 through the standard path and through the graph engine: state probabilities, depth and
                camera of every frame are compared
  --check_qa    "question@frame": the same question through pipe.run_video with both paths (forks the stream, decodes
                an answer); answers, answer frames and decisions are compared
"""
import argparse
import json
import os
import os.path as osp
import platform
import statistics
import sys
import time

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, REPO)

REPORT = (1, 2, 8, 16, 32, 64, 90, 180, 270, 360)


class FrameTimer:
    """Wall time, peak and current allocated memory per frame. With `runtime` (graph engine) also the bytes held by
    the CUDA-graph private pools: a replay writes its intermediates into its pool, which max_memory_allocated does
    not count, so the per-frame memory of the graph engine is peak allocated + pool bytes. Pool bytes = reserved -
    allocated right after empty_cache (an upper bound, it includes allocator fragmentation); measured outside the
    timed region and only when a graph was captured or dropped."""

    def __init__(self, torch, runtime=None, pools=False):
        self.torch, self.rt, self.pools = torch, runtime, pools and runtime is not None
        self.t, self.peak, self.alloc, self.pool = [], [], [], []
        self.ver, self.cur = None, 0.0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()

    def mark(self):
        torch = self.torch
        torch.cuda.synchronize()
        self.t.append(time.perf_counter() - self.t0)
        self.peak.append(torch.cuda.max_memory_allocated() / 2 ** 20)
        self.alloc.append(torch.cuda.memory_allocated() / 2 ** 20)
        if self.pools:
            ver = self.rt.pool_versions
            if ver != self.ver:
                torch.cuda.empty_cache()
                self.cur = (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2 ** 20
                self.ver = ver
            self.pool.append(self.cur)
        torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()


def leaves(x, prefix=""):
    import torch
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            out.update(leaves(v, f"{prefix}{k}."))
    elif torch.is_tensor(x):
        out[prefix.rstrip(".")] = x.detach().float().cpu()
    return out


def run_seq(pipe, imgs, pre, keep=False, pools=False):
    """One stream at the engine level: preprocessing replaced by the precomputed tensors, Silence committed (folded
    into the next frame's turn, as StreamSession does with fast=True)."""
    eng, torch = pipe.engine, pipe.engine.torch
    lay = eng.layout
    silence = [lay.state_ids[0]] + list(lay.after_state)
    it = iter(pre)
    orig_pre = eng.preprocess
    eng.preprocess = lambda pil, rep2=False: next(it)
    try:
        pipe._fold.clear()
        with torch.no_grad():
            eng.reset()
        timer = FrameTimer(torch, pipe.graph, pools)
        ntok, kept = [], []
        for t, im in enumerate(imgs):
            ev = eng.observe(im, t=float(t), question=None)
            pipe._fold[:] = silence
            timer.mark()
            ntok.append(int(eng.n_tok))
            if keep:
                kept.append({"probs": list(ev["probs"]), "geom": leaves(ev["geom"])})
            del ev
    finally:
        eng.preprocess = orig_pre
        pipe._fold.clear()
    return timer, ntok, kept


def compare(ref, new, torch):
    dp = max(max(abs(x - y) for x, y in zip(r["probs"], f["probs"])) for r, f in zip(ref, new))
    same = sum(int(max(range(3), key=lambda i: r["probs"][i]) == max(range(3), key=lambda i: f["probs"][i]))
               for r, f in zip(ref, new))
    geo = {}
    for k in ref[0]["geom"]:
        diffs, refs = [], []
        for r, f in zip(ref, new):
            if k in r["geom"] and k in f["geom"] and r["geom"][k].shape == f["geom"][k].shape:
                diffs.append((r["geom"][k] - f["geom"][k]).abs().flatten())
                refs.append(r["geom"][k].abs().flatten())
        if diffs:
            d, n = torch.cat(diffs), torch.cat(refs)
            geo[k] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()), "mean_abs_ref": float(n.mean())}
    return {"max_prob_diff": dp, "same_argmax_state": f"{same}/{len(ref)}", "geometry": geo}


def qa_run(pipe, files, question, frame, graph_on):
    """The benchmark protocol of pipe.run_video (the question's stream is a fork of the shared prefix)."""
    if pipe.graph is not None:
        pipe.graph.set_enabled(graph_on)

    from uspace_infer.pipeline import StreamSession

    class _Sess(StreamSession):              # a session that keeps the wrappers as set above
        def reset(self):
            rt, self.pipe.graph = self.pipe.graph, None
            try:
                super().reset()
            finally:
                self.pipe.graph = rt

    orig = pipe.session
    pipe.session = lambda **kw: _Sess(pipe, **kw)
    try:
        res = pipe.run_video(list(files), fps=1.0, questions=[(float(frame), question)], isolate_questions=True)
    finally:
        pipe.session = orig
    rec = res.qa[0]
    return {"answer": rec.answer, "answer_frame": rec.answer_frame, "forced": rec.forced,
            "decisions": [list(d) for d in rec.decisions],
            "c2w_last": res.frames[-1].c2w.tolist(), "n_frames": len(res.frames)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None, help="release directory / Hugging Face id / training checkpoint")
    ap.add_argument("--base_model", default=None)
    ap.add_argument("--seqs", default=None)
    ap.add_argument("--frames_dir", default=None)
    ap.add_argument("--repeat", type=int, default=3, help="--frames_dir: number of passes (the first is the warm-up)")
    ap.add_argument("--max_frames", type=int, default=0, help="use only the first N frames of every sequence")
    ap.add_argument("--limit_seqs", type=int, default=0)
    ap.add_argument("--no_graph", action="store_true", help="fast=True without CUDA graphs (the standard path)")
    ap.add_argument("--attn", default="auto", choices=("auto", "flash", "matmul"))
    ap.add_argument("--no_fused", action="store_true", help="no liger-kernel RMSNorm / SwiGLU kernels")
    ap.add_argument("--bucket", type=int, default=8192)
    ap.add_argument("--vis_bucket", type=int, default=384)
    ap.add_argument("--cam_bucket", type=int, default=384)
    ap.add_argument("--mem_pools", action="store_true", help="record the CUDA-graph pool bytes per frame")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--check_qa", action="append", default=[], metavar="QUESTION@FRAME")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if not a.seqs and not a.frames_dir:
        ap.error("give --seqs or --frames_dir")
    if (a.check or a.check_qa) and a.no_graph:
        ap.error("--check / --check_qa compare the graph engine with the standard path; drop --no_graph")

    import importlib.util
    import torch
    from PIL import Image
    from uspace_infer import UspacePipeline
    from uspace_infer.video import list_images

    if a.seqs:
        seqs = [(r["seq"], list(r["files"])) for r in json.load(open(a.seqs))]
    else:
        files = list_images(a.frames_dir)
        seqs = [(f"{osp.basename(osp.normpath(a.frames_dir))}#{i}", files) for i in range(max(1, a.repeat))]
    if a.max_frames:
        seqs = [(s, f[: a.max_frames]) for s, f in seqs]
    if a.limit_seqs:
        seqs = seqs[: a.limit_seqs]

    log = lambda *x, **k: print(*x, flush=True, **k)  # noqa: E731
    want_fused = not a.no_fused and importlib.util.find_spec("liger_kernel") is not None
    gk = dict(attn=a.attn, fused=False, bucket=a.bucket, vis_bucket=a.vis_bucket, cam_bucket=a.cam_bucket, log=log)
    pipe = UspacePipeline.from_pretrained(a.ckpt, base_model=a.base_model, fast=True, graph=not a.no_graph,
                                          graph_kwargs=gk)
    eng = pipe.engine
    gpu = torch.cuda.get_device_name(0)
    weights_mib = torch.cuda.memory_allocated() / 2 ** 20
    log(f"[time] {gpu} | weights {weights_mib:.0f} MiB | graph {pipe.info.get('graph')}")
    vdt = eng.m.model.visual.dtype

    def load(files):
        imgs = [Image.open(f).convert("RGB") for f in files]
        pre = [eng.preprocess(im, rep2=eng.stream_rep2) for im in imgs]
        return imgs, [(pv.to(eng.dev, vdt), g) for pv, g in pre]

    rep = {}
    rt = pipe.graph
    fused_done = False

    def fuse():
        nonlocal fused_done
        if rt is not None and want_fused and not fused_done:
            from uspace_infer.graph import llm as L
            rep["fused"] = L.apply_fused(eng, log=log)
            rt.info["fused"] = True
            fused_done = True

    if a.check:
        imgs, pre = load(seqs[0][1])
        rt.set_enabled(False)
        run_seq(pipe, imgs, pre)                                    # warm-up
        _, _, ref = run_seq(pipe, imgs, pre, keep=True)
        _, _, ref2 = run_seq(pipe, imgs, pre, keep=True)
        rep["standard_vs_standard"] = compare(ref, ref2, torch)     # run-to-run noise floor of the standard path
        fuse()
        rt.set_enabled(True)
        run_seq(pipe, imgs, pre)                                    # captures
        _, _, new = run_seq(pipe, imgs, pre, keep=True)
        rep["graph_vs_standard"] = compare(ref, new, torch)
        rep["graph_stats_after_check"] = rt.stats()
        log("[time] check", json.dumps(rep)[:3000])
        del imgs, pre, ref, ref2, new
    if a.check_qa:
        rep["qa"] = []
        for spec in a.check_qa:
            q, _, fr = spec.rpartition("@")
            ref = qa_run(pipe, seqs[0][1], q, int(fr), graph_on=False)
            fuse()
            new = qa_run(pipe, seqs[0][1], q, int(fr), graph_on=True)
            import numpy as np
            row = {"question": q, "frame": int(fr), "standard": {k: ref[k] for k in ("answer", "answer_frame", "forced")},
                   "graph": {k: new[k] for k in ("answer", "answer_frame", "forced")},
                   "same_answer": ref["answer"] == new["answer"], "same_answer_frame": ref["answer_frame"] == new["answer_frame"],
                   "max_p_response_diff": max((abs(x[2] - y[2]) for x, y in zip(ref["decisions"], new["decisions"])), default=0.0),
                   "last_c2w_max_abs_diff": float(np.abs(np.asarray(ref["c2w_last"]) - np.asarray(new["c2w_last"])).max())}
            rep["qa"].append(row)
            log("[time] check_qa", json.dumps(row))
        rep["graph_stats_after_qa"] = rt.stats()
        rt.set_enabled(True)
    fuse()

    rows = []
    for k, (seq, files) in enumerate(seqs):
        imgs, pre = load(files)
        timer, ntok, _ = run_seq(pipe, imgs, pre, pools=a.mem_pools)
        rows.append({"seq": seq, "n_frames": len(imgs), "frame_s": timer.t, "frame_peak_mib": timer.peak,
                     "frame_alloc_mib": timer.alloc, "n_tok": ntok, "order": k})
        if timer.pool:
            rows[-1]["frame_pool_mib"] = timer.pool
        ms = lambda i: f"{1e3 * timer.t[i]:.1f}" if len(timer.t) > i else "-"  # noqa: E731
        log(f"[time] {seq}: frame1 {ms(0)} ms | frame2 {ms(1)} ms | frame32 {ms(31)} ms | frame90 {ms(89)} ms | last "
            f"{1e3 * timer.t[-1]:.1f} ms | mean {1e3 * sum(timer.t) / len(timer.t):.1f} ms | alloc "
            f"{timer.alloc[-1] / 1024:.2f} GiB | tokens {ntok[-1]}" + (f" | {rt.stats()}" if rt is not None else ""))
        del imgs, pre
        torch.cuda.empty_cache()
    use = rows[1:] if len(rows) > 1 else rows
    summ = {"graph": dict(rt.info) if rt is not None else None, "fold": True, "merge_lora": True, "gpu": gpu, "n_seqs": len(use),
            "warmup_seqs": len(rows) - len(use), "weights_mib": weights_mib}
    for t in REPORT:
        sel = [r for r in use if len(r["frame_s"]) >= t]
        if sel:
            summ[f"frame{t}_ms"] = 1e3 * statistics.median([r["frame_s"][t - 1] for r in sel])
            summ[f"frame{t}_peak_mib"] = statistics.median([r["frame_peak_mib"][t - 1] for r in sel])
            if all("frame_pool_mib" in r for r in sel):
                summ[f"frame{t}_pool_mib"] = statistics.median([r["frame_pool_mib"][t - 1] for r in sel])
    summ["mean_frame_ms"] = 1e3 * statistics.median([sum(r["frame_s"]) / len(r["frame_s"]) for r in use])
    summ["seq_peak_mib"] = max(max(r["frame_peak_mib"]) for r in use)
    if rt is not None:
        summ["graph_stats"] = rt.stats()
    log(json.dumps(summ, indent=1))
    if a.out:
        os.makedirs(osp.dirname(osp.abspath(a.out)) or ".", exist_ok=True)
        json.dump({"summary": summ, "check": rep, "args": vars(a), "host": platform.node(),
                   "info": {k: str(v) for k, v in pipe.info.items()}, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
