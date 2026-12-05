"""Other frozen geometry models, behind one interface, for the cross-model experiments.

run_model(name, image) -> dict with any of:
  depth      (H, W) depth up to an affine transform (scored with scale + shift, as VGGT)
  disparity  (H, W) inverse depth up to an affine transform (Depth Anything V2; scored by
             aligning to GT inverse depth, then inverting: the standard protocol for this model)
  normals    (H, W, 3) OpenCV camera frame, facing the camera; if absent, derived from depth
             using the GT intrinsics

Models:
  vggt     facebook/VGGT-1B (polar3d.vggt_runner)
  da2      depth-anything/Depth-Anything-V2-Large-hf (transformers)
  moge2    Ruicheng/moge-2-vitl-normal (MoGe-2: affine point map, depth, normals)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

_CACHE: dict = {}


def _dev():
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def _resize(a: torch.Tensor, H: int, W: int) -> np.ndarray:
    """(h, w) or (h, w, C) tensor -> numpy at (H, W)."""
    t = a.float()
    if t.ndim == 2:
        return F.interpolate(t[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return F.interpolate(t.permute(2, 0, 1)[None], size=(H, W), mode="bilinear",
                         align_corners=False)[0].permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def run_model(name: str, image: np.ndarray, device: str | None = None) -> dict:
    dev = device or _dev()
    H, W = image.shape[:2]
    if name == "vggt":
        from .vggt_runner import run_vggt
        return run_vggt(image, device=dev)
    if name == "da2":
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        if "da2" not in _CACHE:
            rid = "depth-anything/Depth-Anything-V2-Large-hf"
            _CACHE["da2"] = (AutoImageProcessor.from_pretrained(rid), AutoModelForDepthEstimation.from_pretrained(rid).to(dev).eval())
        proc, model = _CACHE["da2"]
        inp = proc(images=(np.clip(image, 0, 1) * 255).astype(np.uint8), return_tensors="pt").to(dev)
        disp = model(**inp).predicted_depth[0]  # relative inverse depth
        return {"disparity": _resize(disp, H, W)}
    if name == "moge2":
        from moge.model.v2 import MoGeModel
        if "moge2" not in _CACHE:
            _CACHE["moge2"] = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(dev).eval()
        out = _CACHE["moge2"].infer(torch.from_numpy(np.ascontiguousarray(image)).float().permute(2, 0, 1).to(dev))
        n = out["normal"].float().cpu().numpy()
        z = out["depth"].float().cpu().numpy()
        n = np.nan_to_num(n)
        # MoGe normals: OpenCV frame; make sure they face the camera (n_z < 0), as GT does
        if np.nanmedian(n[..., 2][np.isfinite(z)]) > 0:
            n = -n
        z = np.where(np.isfinite(z), z, np.nanmedian(z))
        return {"depth": z, "normals": n}
    raise ValueError(name)


def score_any(pred: dict, gt: dict) -> dict:
    """Same metrics as paper_eval.score, for any model's output."""
    from .eval import align_scale_shift, depth_metrics, normal_metrics, normals_from_points, unproject_depth
    m = gt["mask"]
    if "disparity" in pred:  # align inverse depth to GT inverse depth, then invert
        d = align_scale_shift(pred["disparity"], 1.0 / np.where(m, gt["depth"], 1.0), m)
        z = 1.0 / np.clip(d, 1e-3, None)
    else:
        z = pred["depth"]
    n = pred.get("normals")
    if n is None:
        n = normals_from_points(unproject_depth(z, gt["K"]))
    r = normal_metrics(n, gt["normals"], m)
    r.update(depth_metrics(z, gt["depth"], m))
    za = align_scale_shift(z, gt["depth"], m)
    r["depth_absrel"] = float(np.mean(np.abs(za[m] - gt["depth"][m]) / gt["depth"][m]) * 100)
    return r
