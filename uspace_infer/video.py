"""Frame sources: a video file sampled at a fixed rate, a directory of images, or a list of images."""
from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def to_pil(img):
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, (str, os.PathLike)):
        with Image.open(img) as im:
            return im.convert("RGB")
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = np.clip(a * (255.0 if a.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    return Image.fromarray(a[..., :3]).convert("RGB")


def video_duration(path):
    import cv2
    cap = cv2.VideoCapture(path)
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.release()
    return float(n / fps) if fps > 0 else None


def sample_video(path, fps=1.0, max_frames=None, start_s=0.0, max_side=None):
    """Yield (t_seconds, PIL RGB) at times start_s + k / fps (nearest decoded frame at or after each time)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    k = 0
    idx = 0
    try:
        while True:
            if max_frames and k >= max_frames:
                break
            want = start_s + k / float(fps)
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / src_fps
            idx += 1
            if t + 0.5 / src_fps < want:
                continue
            im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if max_side and max(im.size) > max_side:
                s = max_side / float(max(im.size))
                im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.BICUBIC)
            yield round(want, 6), im
            k += 1
    finally:
        cap.release()


def list_images(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS))


def iter_frames(source, fps=1.0, max_frames=None, start_s=0.0):
    """(t, PIL) pairs from a video path, an image directory (frame k at k / fps) or a list of images."""
    if isinstance(source, (str, os.PathLike)) and os.path.isdir(source):
        source = list_images(source)
    if isinstance(source, (list, tuple)):
        for k, x in enumerate(source[: max_frames or None]):
            yield round(start_s + k / float(fps), 6), to_pil(x)
        return
    yield from sample_video(source, fps=fps, max_frames=max_frames, start_s=start_s)


def question_frame(t_q, fps, n_frames, start_s=0.0):
    """Index of the frame a question asked at t_q seconds is attached to (the frame shown at that time)."""
    k = int(math.floor((float(t_q) - start_s) * fps + 1e-6))
    return min(max(k, 0), max(n_frames - 1, 0))
