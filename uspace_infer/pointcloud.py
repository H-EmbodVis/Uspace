"""Point-cloud fusion and export (numpy only).

Fusion follows the rules used for the paper's qualitative figures: metric depth of every frame is unprojected with
the predicted intrinsics and camera-to-world pose, flying pixels are removed with a 3x3 depth-range rule (8 % of
the depth), points beyond a depth cap are dropped, isolated points are removed (voxel neighbourhood count), and the
cloud is voxel-downsampled keeping the first frame that filled a voxel. No pose or depth is refined: the cloud is
the model's causal output.

Exports: binary ``.ply`` (xyz + rgb), ``.glb`` (point cloud + camera trajectory and frustums as line primitives,
viewable in any glTF viewer and ``gradio.Model3D``), and trajectories as JSON / TUM text.
"""
from __future__ import annotations

import json
import struct

import numpy as np


# ------------------------------------------------------------------------------------------------ geometry
def unproject(depth, K, c2w):
    """depth (H, W) metric, K (3, 3), c2w (4, 4) -> world points (H, W, 3) float32."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    d = depth.astype(np.float64)
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
    return (cam @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)


def edge_mask(depth, thr=0.08):
    """Flying pixels: the 3x3 depth range exceeds thr * depth."""
    d = depth.astype(np.float32)
    p = np.pad(d, 1, mode="edge")
    H, W = d.shape
    sh = [p[1 + a:1 + a + H, 1 + b:1 + b + W] for a in (-1, 0, 1) for b in (-1, 0, 1)]
    return (np.max(sh, 0) - np.min(sh, 0)) > thr * np.maximum(d, 1e-6)


def remove_isolated(p, c=None, vox=0.03, kmin=6):
    """Keep a point if the 3x3x3 voxel neighbourhood of its voxel holds >= kmin points."""
    if len(p) == 0:
        return (p, c) if c is not None else p
    k = np.floor(p / vox).astype(np.int64)
    k -= k.min(0)
    dims = k.max(0) + 3
    key = (k[:, 0] + 1) * dims[1] * dims[2] + (k[:, 1] + 1) * dims[2] + (k[:, 2] + 1)
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    tot = np.zeros(len(u), np.int64)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for d in (-1, 0, 1):
                q = u + a * dims[1] * dims[2] + b * dims[2] + d
                i = np.clip(np.searchsorted(u, q), 0, len(u) - 1)
                tot += np.where(u[i] == q, cnt[i], 0)
    m = tot[inv.reshape(-1)] >= kmin
    return (p[m], c[m]) if c is not None else p[m]


def voxel_downsample(p, *attrs, voxel=0.02):
    """Keep the first point per voxel (input order = frame order, so earlier frames win)."""
    if len(p) == 0 or not voxel:
        return (p, *attrs)
    key = np.floor(p / voxel).astype(np.int64)
    key -= key.min(0)
    span = key.max(0) + 1
    flat = (key[:, 0] * span[1] + key[:, 1]) * span[2] + key[:, 2]
    _, first = np.unique(flat, return_index=True)
    first.sort()
    return (p[first], *[a[first] for a in attrs])


def fuse(frames, voxel=0.02, max_depth=None, edge_thr=0.08, clean_vox=0.03, clean_kmin=6, stride=1,
         max_points=None):
    """Fuse per-frame results into one colored cloud.

    frames: iterable of objects / dicts with ``depth`` (H, W) metric, ``intrinsics`` (3, 3), ``c2w`` (4, 4) and
    ``image`` (H, W, 3) uint8 at the depth resolution. Returns (points (N, 3) float32, colors (N, 3) uint8,
    frame index (N,) int32)."""
    P, C, F = [], [], []
    for i, fr in enumerate(frames):
        g = (lambda k: fr[k]) if isinstance(fr, dict) else (lambda k: getattr(fr, k))
        depth = np.asarray(g("depth"), np.float32)
        img = np.asarray(g("image"))
        m = np.isfinite(depth) & (depth > 1e-3)
        if max_depth:
            m &= depth < max_depth
        if edge_thr:
            m &= ~edge_mask(depth, edge_thr)
        if stride > 1:
            sm = np.zeros_like(m)
            sm[::stride, ::stride] = True
            m &= sm
        pts = unproject(depth, np.asarray(g("intrinsics"), np.float64), np.asarray(g("c2w"), np.float64))
        P.append(pts[m])
        C.append(img[m][:, :3].astype(np.uint8))
        F.append(np.full(int(m.sum()), i, np.int32))
    if not P:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), np.zeros((0,), np.int32)
    P, C, F = np.concatenate(P), np.concatenate(C), np.concatenate(F)
    if clean_kmin and len(P):
        P, idx = remove_isolated(P, np.arange(len(P)), vox=clean_vox, kmin=clean_kmin)
        C, F = C[idx], F[idx]
    P, C, F = voxel_downsample(P, C, F, voxel=voxel)
    if max_points and len(P) > max_points:
        sel = np.sort(np.random.default_rng(0).choice(len(P), max_points, replace=False))
        P, C, F = P[sel], C[sel], F[sel]
    return P.astype(np.float32), C.astype(np.uint8), F.astype(np.int32)


# ------------------------------------------------------------------------------------------------ exports
def write_ply(path, points, colors=None):
    points = np.asarray(points, np.float32)
    n = len(points)
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
            "property float x", "property float y", "property float z"]
    if colors is not None:
        head += ["property uchar red", "property uchar green", "property uchar blue"]
    head.append("end_header")
    with open(path, "wb") as f:
        f.write(("\n".join(head) + "\n").encode())
        if colors is None:
            f.write(points.tobytes())
        else:
            rec = np.zeros(n, dtype=[("p", "<f4", 3), ("c", "u1", 3)])
            rec["p"], rec["c"] = points, np.asarray(colors, np.uint8)[:, :3]
            f.write(rec.tobytes())


def camera_lines(c2ws, K=None, image_hw=None, scale=0.1, every=1):
    """Line segments (M, 2, 3) of the trajectory polyline and of camera frustums (every k-th + the last)."""
    c2ws = np.asarray(c2ws, np.float64)
    segs = [np.stack([c2ws[i, :3, 3], c2ws[i + 1, :3, 3]]) for i in range(len(c2ws) - 1)]
    idx = sorted(set(list(range(0, len(c2ws), max(1, every))) + [len(c2ws) - 1])) if len(c2ws) else []
    for i in idx:
        if K is not None and image_hw is not None:
            Ki = np.asarray(K[i] if np.ndim(K) == 3 else K, np.float64)
            H, W = image_hw
            hx, hy = W / 2.0 / Ki[0, 0], H / 2.0 / Ki[1, 1]
        else:
            hx, hy = 0.5, 0.375
        corners = np.array([[-hx, -hy, 1], [hx, -hy, 1], [hx, hy, 1], [-hx, hy, 1]]) * scale
        R, t = c2ws[i, :3, :3], c2ws[i, :3, 3]
        cw = corners @ R.T + t
        for k in range(4):
            segs.append(np.stack([t, cw[k]]))
            segs.append(np.stack([cw[k], cw[(k + 1) % 4]]))
    return np.asarray(segs, np.float32).reshape(-1, 2, 3)


def write_glb(path, points, colors=None, lines=None, line_color=(255, 105, 0), opencv_to_gltf=True):
    """Minimal glTF 2.0 binary: one POINTS primitive (POSITION + COLOR_0) and optionally one LINES primitive.

    opencv_to_gltf: the model's world frame is OpenCV-style (x right, y down, z forward); glTF viewers are y-up, so
    y and z are flipped for display (a rotation by 180 deg about x, no mirroring)."""
    flip = np.array([1, -1, -1], np.float32) if opencv_to_gltf else np.ones(3, np.float32)
    prims = []
    blobs = []
    accessors, views = [], []

    def add(arr, target, comp, typ, normalized=False, minmax=False):
        arr = np.ascontiguousarray(arr)
        off = sum(len(b) for b in blobs)
        data = arr.tobytes()
        pad = (-len(data)) % 4
        blobs.append(data + b"\0" * pad)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
        acc = {"bufferView": len(views) - 1, "componentType": comp, "count": int(arr.shape[0]), "type": typ}
        if normalized:
            acc["normalized"] = True
        if minmax:
            acc["min"] = arr.min(0).astype(float).tolist()
            acc["max"] = arr.max(0).astype(float).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    points = np.asarray(points, np.float32).reshape(-1, 3) * flip
    if len(points):
        attrs = {"POSITION": add(points, 34962, 5126, "VEC3", minmax=True)}
        if colors is not None:
            c = np.asarray(colors, np.uint8)[:, :3]
            c4 = np.concatenate([c, np.full((len(c), 1), 255, np.uint8)], 1)
            attrs["COLOR_0"] = add(c4, 34962, 5121, "VEC4", normalized=True)
        prims.append({"attributes": attrs, "mode": 0, "material": 0})
    if lines is not None and len(lines):
        lv = np.asarray(lines, np.float32).reshape(-1, 3) * flip
        lc = np.tile(np.array(list(line_color) + [255], np.uint8), (len(lv), 1))
        prims.append({"attributes": {"POSITION": add(lv, 34962, 5126, "VEC3", minmax=True),
                                     "COLOR_0": add(lc, 34962, 5121, "VEC4", normalized=True)},
                      "mode": 1, "material": 0})
    buf = b"".join(blobs)
    gltf = {"asset": {"version": "2.0", "generator": "uspace_infer"},
            "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": prims}],
            "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0,
                                                    "roughnessFactor": 1.0},
                           "extensions": {"KHR_materials_unlit": {}}}],
            "extensionsUsed": ["KHR_materials_unlit"],
            "accessors": accessors, "bufferViews": views,
            "buffers": [{"byteLength": len(buf)}]}
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + 8 + len(buf)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A))
        f.write(js)
        f.write(struct.pack("<II", len(buf), 0x004E4942))
        f.write(buf)


def rotmat_to_quat_xyzw(R):
    R = np.asarray(R, np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def write_tum(path, times, c2ws):
    """TUM trajectory: ``t tx ty tz qx qy qz qw`` (camera-to-world)."""
    with open(path, "w") as f:
        for t, T in zip(times, c2ws):
            T = np.asarray(T, np.float64)
            q = rotmat_to_quat_xyzw(T[:3, :3])
            f.write(f"{float(t):.6f} " + " ".join(f"{x:.6f}" for x in list(T[:3, 3]) + list(q)) + "\n")
