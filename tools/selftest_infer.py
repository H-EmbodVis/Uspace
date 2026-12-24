#!/usr/bin/env python3
"""CPU self-test of uspace_infer without model weights (synthetic engine, uspace_infer/testing.py).

    python tools/selftest_infer.py [--out /tmp/uspace_selftest]

Checks: (1) fusion geometry: depth + predicted-style poses (cam9 encoding, w2c, intrinsics from FoV) unprojected to a
cloud that lies on the synthetic room's surfaces; (2) .ply / .glb writers (re-parsed; with trimesh if installed);
(3) the streaming-session protocol: teacher-forced Silence without a question, the model's own state after one,
answers with their times, forced answer at the end, per-question forks (benchmark protocol), the shared stream,
and the folded-state-token mode; (4) save_outputs file set.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from uspace_infer import testing as T  # noqa: E402
from uspace_infer.export import save_outputs  # noqa: E402
from uspace_infer.pointcloud import fuse, write_glb, write_ply  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def dist_to_scene(p):
    """Distance of world points to the nearest surface of the stub room / centre box."""
    lo, hi = T.ROOM
    d_room = np.min(np.abs(np.concatenate([p - lo, hi - p], 1)), 1)
    blo, bhi = np.array([-0.5, 0.3, -0.5]), np.array([0.5, 1.2, 0.5])
    q = np.maximum(np.maximum(blo - p, p - bhi), 0)
    outside = np.linalg.norm(q, axis=1)
    inside = np.min(np.abs(np.concatenate([p - blo, bhi - p], 1)), 1)
    inbox = np.all((p >= blo) & (p <= bhi), 1)
    d_box = np.where(inbox, inside, outside)
    return np.minimum(d_room, d_box)


def parse_glb(path):
    with open(path, "rb") as f:
        b = f.read()
    magic, ver, total = struct.unpack("<III", b[:12])
    jl, jt = struct.unpack("<II", b[12:20])
    js = json.loads(b[20:20 + jl])
    return magic == 0x46546C67 and ver == 2 and total == len(b) and jt == 0x4E4F534A, js


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/uspace_selftest")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    imgs = T.synthetic_frames(10)

    print("[1] geometry: plain layout, fused cloud vs synthetic room")
    pipe = T.stub_pipeline()
    res = pipe.run_video(imgs, fps=1.0)
    check(len(res.frames) == 10 and res.info["layout"] == "plain", "10 frames, plain layout without questions")
    f0 = res.frames[0]
    check(np.allclose(f0.c2w, np.eye(4), atol=1e-5), "frame 0 camera = world origin")
    P, C, F = fuse(res.frames, voxel=0.01, clean_kmin=0, edge_thr=0)
    R0, c0 = pipe.engine.T0
    Pw = P.astype(np.float64) @ R0.T + c0
    d = dist_to_scene(Pw)
    check(len(P) > 10000, f"fused {len(P)} points from {len(res.frames)} frames")
    check(float(np.percentile(d, 99)) < 0.02, f"99% of points within 2 cm of a true surface "
                                              f"(p50 {np.median(d) * 100:.2f} cm, p99 {np.percentile(d, 99) * 100:.2f} cm)")
    P2, C2, F2 = fuse(res.frames, voxel=0.05)
    check(0 < len(P2) < len(P), f"voxel 5 cm downsampling: {len(P2)} < {len(P)}")

    print("[2] writers")
    ply = os.path.join(args.out, "t.ply")
    glb = os.path.join(args.out, "t.glb")
    from uspace_infer.export import build_scene
    P3, C3, _, lines = build_scene(res.frames, voxel=0.03)
    write_ply(ply, P3, C3)
    write_glb(glb, P3, C3, lines=lines)
    with open(ply, "rb") as f:
        head = f.read(300).split(b"end_header\n")[0].decode()
    check(f"element vertex {len(P3)}" in head and os.path.getsize(ply) == len(head) + 11 + 15 * len(P3),
          f".ply header + size ({len(P3)} vertices, 15 B each)")
    ok, js = parse_glb(glb)
    prims = js["meshes"][0]["primitives"]
    check(ok and [p["mode"] for p in prims] == [0, 1], ".glb container valid, POINTS + LINES primitives")
    check(js["accessors"][0]["count"] == len(P3), ".glb point count")
    try:
        import trimesh
        sc = trimesh.load(glb)
        n = sum(len(g.vertices) for g in sc.geometry.values())
        check(n >= len(P3), f"trimesh loads the .glb ({n} vertices incl. lines)")
    except ImportError:
        print("  skip trimesh not installed")

    print("[3] streaming protocol (turn layout)")
    qs = [(2.0, "Q-A at 2 s"), (5.0, "Q-B at 5 s")]
    res_iso = pipe.run_video(imgs, fps=1.0, questions=qs, isolate_questions=True)
    a, b = res_iso.qa
    check(res_iso.info["layout"] == "turn" and len(res_iso.frames) == 10, "turn layout, 10 main-stream frames")
    check((a.asked_t, a.answer_t, b.asked_t, b.answer_t) == (2.0, 4.0, 5.0, 7.0),
          f"forks: Q-A 2 s -> {a.answer_t} s, Q-B 5 s -> {b.answer_t} s (stub waits 2 frames)")
    check([x[1] for x in a.decisions] == ["standby", "standby", "response"], f"Q-A decisions {a.decisions}")
    check(all(f.committed == "silence" and f.question is None for f in res_iso.frames),
          "main stream: Silence committed on every frame, no question in it")
    res_sh = pipe.run_video(imgs, fps=1.0, questions=[(2.0, "Q-A"), (3.0, "Q-B")], isolate_questions=False)
    a, b = res_sh.qa
    check((a.answer_t, b.asked_t, b.answer_t) == (4.0, 5.0, 7.0),
          f"shared stream: Q-B waits until Q-A is answered (asked {b.asked_t} s, answered {b.answer_t} s)")
    res_end = pipe.run_video(imgs[:4], fps=1.0, questions=[(3.0, "late")], isolate_questions=True)
    check(res_end.qa[0].forced and res_end.qa[0].answer_t == 3.0, "pending question at the end -> forced answer")
    sess = pipe.session(max_wait_s=1.0)
    sess.add_frame(imgs[0], 0.0, question="wait-capped")
    fr = sess.add_frame(imgs[1], 1.0)
    check(fr.answer is not None and sess.qa[0].forced, "max_wait_s forces a Response")
    log0 = list(pipe.engine.log)
    pipe_f = T.stub_pipeline(fast=True)
    res_f = pipe_f.run_video(imgs, fps=1.0, questions=qs, isolate_questions=True)
    check([(q.asked_t, q.answer_t) for q in res_f.qa] == [(2.0, 4.0), (5.0, 7.0)] and pipe_f.engine.log.count(0) == 0,
          "fold mode: same answers, Silence / Standby never sent as a separate pass")
    del log0
    res_off = pipe.run_video(imgs[:4], fps=2.0, questions=[(3.0, "offset")], start_s=2.0, isolate_questions=False)
    check([f.time for f in res_off.frames] == [2.0, 2.5, 3.0, 3.5] and pipe.engine.seen_t == [0.0, 0.5, 1.0, 1.5]
          and res_off.qa[0].asked_t == 3.0,
          f"start_s: frames at video times {[f.time for f in res_off.frames]}, model timestamps {pipe.engine.seen_t}")

    print("[4] save_outputs")
    paths = save_outputs(res_iso, os.path.join(args.out, "run"))
    want = {"depth", "poses", "trajectory", "ply", "glb", "answers"}
    check(want <= set(paths) and all(os.path.exists(p) for p in paths.values()), f"files {sorted(paths)}")
    with open(paths["answers"]) as f:
        ans = json.load(f)
    check(len(ans["qa"]) == 2 and len(ans["states"]) == 10, "answers.json: 2 QA records, 10 state rows")
    with open(paths["trajectory"]) as f:
        check(len(f.readlines()) == 10, "trajectory_tum.txt: 10 poses")

    print(f"\n{'ALL OK' if not FAILS else str(len(FAILS)) + ' FAILED'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
