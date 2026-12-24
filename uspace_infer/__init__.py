"""Uspace inference API: streaming per-frame depth / camera pose / spatial QA with silence-or-respond decisions.

    from uspace_infer import UspacePipeline
    pipe = UspacePipeline.from_pretrained("Catalan258/Uspace-4B")
    sess = pipe.session()
    out = sess.add_frame(img, t=0.0)     # FrameResult: depth (metres), c2w, intrinsics, state, answer
    sess.ask("How far is the door from me?")
    ...
See docs/INFERENCE.md. The model itself (scene_recon/, model/) is imported lazily by UspacePipeline.from_pretrained,
so the point-cloud / export helpers work without torch.
"""
from .pointcloud import camera_lines, fuse, unproject, voxel_downsample, write_glb, write_ply, write_tum

__all__ = ["UspacePipeline", "StreamSession", "FrameResult", "QARecord", "VideoResult", "run_video", "iter_video",
           "fuse", "unproject", "voxel_downsample", "camera_lines", "write_ply", "write_glb", "write_tum",
           "save_outputs", "colorize_depth", "build_scene"]


def __getattr__(name):
    if name in ("UspacePipeline", "StreamSession", "FrameResult", "QARecord", "VideoResult", "run_video", "iter_video"):
        from . import pipeline
        return getattr(pipeline, name)
    if name in ("save_outputs", "colorize_depth", "build_scene", "side_by_side"):
        from . import export
        return getattr(export, name)
    raise AttributeError(name)
