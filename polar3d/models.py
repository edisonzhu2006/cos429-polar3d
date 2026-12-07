# GenAI: implemented with GenAI assistance; we specified the design and reviewed the code.
"""Uniform wrapper around the off-the-shelf monocular geometry models we benchmark.

`run_model(name, image)` runs one of VGGT, Depth Anything V2 (``da2``) or MoGe-2
(``moge2``) on a single linear-RGB image and returns a dict holding whatever that
model natively predicts (``disparity``, ``depth`` and/or ``normals``), resized to the
input resolution. `score_any` turns any of those outputs into depth and normal
metrics against Mitsuba ground truth, so `scripts/paper_eval.py` can compare
models that predict different quantities on the same footing.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

# Loaded models keyed by name, so repeated calls in an eval loop load weights once.
_CACHE: dict = {}


def _dev():
    """Pick the best available torch device: CUDA, then Apple MPS, then CPU."""
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def _resize(a: torch.Tensor, H: int, W: int) -> np.ndarray:
    """Bilinearly resize an (h, w) or (h, w, C) tensor to (H, W[, C]) and return it as numpy."""
    t = a.float()
    if t.ndim == 2:
        return F.interpolate(t[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return F.interpolate(t.permute(2, 0, 1)[None], size=(H, W), mode="bilinear",
                         align_corners=False)[0].permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def run_model(name: str, image: np.ndarray, device: str | None = None) -> dict:
    """Run a monocular geometry model on one image.

    Args:
        name: ``"vggt"``, ``"da2"`` or ``"moge2"``.
        image: (H, W, 3) float image in [0, 1].
        device: torch device; auto-selected when None.

    Returns:
        ``vggt``: whatever `run_vggt` returns (points, depth, conf, ...).
        ``da2``: ``{"disparity": (H, W)}`` relative inverse depth, unknown scale and shift.
        ``moge2``: ``{"depth": (H, W), "normals": (H, W, 3)}`` with normals in the
        OpenCV camera frame, oriented to face the camera (z < 0).
    """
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
        # The HF processor expects 8-bit images; it does its own resize and normalization.
        inp = proc(images=(np.clip(image, 0, 1) * 255).astype(np.uint8), return_tensors="pt").to(dev)
        # DA2's "predicted_depth" is actually relative disparity (larger = closer).
        disp = model(**inp).predicted_depth[0]
        return {"disparity": _resize(disp, H, W)}
    if name == "moge2":
        from moge.model.v2 import MoGeModel
        if "moge2" not in _CACHE:
            _CACHE["moge2"] = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(dev).eval()
        out = _CACHE["moge2"].infer(torch.from_numpy(np.ascontiguousarray(image)).float().permute(2, 0, 1).to(dev))
        n = out["normal"].float().cpu().numpy()
        z = out["depth"].float().cpu().numpy()
        n = np.nan_to_num(n)
        # Our GT normals point toward the camera (negative z in the OpenCV frame).
        # If MoGe's normals mostly point away, flip them all to match that convention.
        if np.nanmedian(n[..., 2][np.isfinite(z)]) > 0:
            n = -n
        # MoGe marks invalid pixels (e.g. sky) as inf/nan depth; fill them with the median
        # so downstream least-squares alignment and gradients stay finite.
        z = np.where(np.isfinite(z), z, np.nanmedian(z))
        return {"depth": z, "normals": n}
    raise ValueError(name)


# Decision: disparity is fitted with a positive scale, so an inverted disparity map scores as inverted
# (negative r) like an inverted depth map from the other models. A plain least-squares fit returns a
# negative scale for it, which turns it the right way up before scoring.
def align_positive_scale(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Least-squares scale and shift of ``pred`` onto ``gt`` over ``mask``; if the scale comes out
    negative, match mean and standard deviation instead, so the sign is kept."""
    m = mask & np.isfinite(pred) & np.isfinite(gt)
    A = np.stack([pred[m], np.ones(m.sum())], axis=1)
    (s, t), *_ = np.linalg.lstsq(A, gt[m], rcond=None)
    if not s > 0:
        s = np.std(gt[m]) / max(np.std(pred[m]), 1e-12)
        t = np.mean(gt[m]) - s * np.mean(pred[m])
    return s * pred + t


def score_any(pred: dict, gt: dict) -> dict:
    """Score a `run_model` prediction against ground truth from `render_gt`.

    Disparity predictions are first scale/shift aligned to GT inverse depth inside the
    mask and then inverted to depth. Models without a normal head get normals from
    finite differences of the unprojected depth. Returns the `normal_metrics` and
    `depth_metrics` dicts merged, plus ``depth_absrel`` (percent, after scale/shift
    alignment to GT depth).
    """
    from .eval import align_scale_shift, depth_metrics, normal_metrics, normals_from_points, unproject_depth
    m = gt["mask"]
    if "disparity" in pred:
        # Affine-invariant disparity can only be compared after fitting scale+shift in
        # inverse-depth space; outside the mask GT depth is nan, so use 1.0 as a dummy.
        d = align_positive_scale(pred["disparity"], 1.0 / np.where(m, gt["depth"], 1.0), m)
        # Clip to keep depth bounded where the aligned disparity goes to or below zero.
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
