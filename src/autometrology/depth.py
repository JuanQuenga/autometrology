"""Depth adapters return relative fields. Register to known camera-Z anchors before fusion."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from .polar import sample


def align(field, camera, points, inverse=False):
    if len(points) < 2 or field.shape != tuple(camera.size[::-1]):
        raise ValueError("Supply two or more anchors and a full-resolution depth field")
    uv = camera.project(points)
    z = camera.local(points)[:, 2]
    v = map_coordinates(np.asarray(field, float), uv[:, ::-1].T, order=1, cval=np.nan)
    keep = np.isfinite(v) & (z > 0)
    v = v[keep]
    z = z[keep]
    if len(v) < 2 or np.ptp(z) < 1e-6 or np.ptp(v) < 1e-10:
        raise ValueError("Need visible depth anchors at different distances")
    target = 1 / z if inverse else z
    fit = least_squares(
        lambda p: (p[0] * v + p[1] - target) / np.median(target),
        np.polyfit(v, target, 1),
        loss="soft_l1",
        f_scale=0.01,
    )
    d = field * fit.x[0] + fit.x[1]
    d = np.where(d > 0, d, np.nan)
    return 1 / d if inverse else d


def cloud(d, c, stride=8):
    if stride <= 0:
        raise ValueError("Expected positive stride")
    if d.shape != tuple(c.size[::-1]):
        raise ValueError("Depth must match camera resolution")
    y, x = np.mgrid[: d.shape[0] : stride, : d.shape[1] : stride]
    p = c.eye + c.rays(np.stack([x, y], -1)) * d[y, x, None]
    return p[np.isfinite(p).all(-1) & (d[y, x] > 0)]


def depth_pro(im, checkpoint):
    try:
        import torch
        from transformers import AutoImageProcessor, DepthProForDepthEstimation
    except ImportError:
        raise RuntimeError("Install autometrology[depth] for Depth Pro") from None
    proc = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = DepthProForDepthEstimation.from_pretrained(
        checkpoint, local_files_only=True
    ).eval()
    with torch.inference_mode():
        d = model(**proc(images=im, return_tensors="pt")).predicted_depth
        return (
            torch.nn.functional.interpolate(
                d[:, None], size=im.size[::-1], mode="bilinear", align_corners=False
            )[0, 0]
            .cpu()
            .numpy()
        )


def da3(model, images, cameras):
    """Pass a loaded DepthAnything3 API model. Return depth in original distorted grids."""
    frames = []
    poses = []
    ks = []
    maps = []
    for im, c in zip(images, cameras, strict=True):
        y, x = np.indices(im.size[::-1])
        uv = np.stack([x, y], -1)
        frames.append(sample(im, c.pixels((uv - c.center) / c.scale)))
        pose = np.eye(4)
        pose[:3, :3] = c.R
        pose[:3, 3] = -c.R @ c.eye / 1000
        poses.append(pose)
        ks.append(c.K)
        maps.append((c.rays(uv) @ c.R.T)[..., :2] * c.scale + c.center)
    out = model.inference(
        image=frames, extrinsics=np.array(poses), intrinsics=np.array(ks)
    )
    result = []
    for d, q in zip(out.depth, maps, strict=True):
        xy = (q + 0.5) * np.array(d.shape[::-1]) / q.shape[1::-1] - 0.5
        result.append(
            map_coordinates(d, xy[..., ::-1].transpose(2, 0, 1), order=1, cval=np.nan)
        )
    return result
