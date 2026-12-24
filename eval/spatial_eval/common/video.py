"""Frame sampling helpers shared by the runners (decord, the same reader the official VSI/OVO-S code paths use)."""
from __future__ import annotations

import numpy as np
from PIL import Image


def video_info(path):
    import decord
    vr = decord.VideoReader(path, num_threads=1)
    return len(vr), float(vr.get_avg_fps())


def read_frames(path, indices, num_threads: int = 4):
    """Decode frames `indices` of `path` -> list of PIL RGB images."""
    import decord
    vr = decord.VideoReader(path, num_threads=num_threads)
    arr = vr.get_batch(list(map(int, indices))).asnumpy()
    return [Image.fromarray(a) for a in arr]


def uniform_indices(total_frames: int, n: int):
    """np.linspace(0, total-1, n) rounded down -- lmms-eval / thinking-in-space `load_video` convention."""
    return np.linspace(0, total_frames - 1, n, dtype=int).tolist()
