import numpy as np
from PIL import Image
from scipy import ndimage as nd


def extract(im, bg, tolerance=30):
    mask = np.linalg.norm(np.asarray(im, float) - bg, axis=-1) > tolerance
    return nd.binary_closing(mask, border_value=0)


def edge(m):
    return m & ~nd.binary_erosion(m)


def audit(im, m):
    rgb = np.asarray(im, float)
    bright = 255 * (rgb / 255) ** 0.4
    tint = rgb.copy()
    tint[~m] = 0.45 * rgb[~m] + [110, 0, 80]
    for a in (bright, tint):
        a[edge(m)] = [0, 255, 180]
    return Image.fromarray(np.hstack([bright, tint]).astype("uint8"))


def score(ref, pred, zones=None):
    """Predicted edge distance to observed edge, positive outside. Zones are xyxy."""
    ref = np.asarray(ref, bool)
    pred = np.asarray(pred, bool)
    if ref.shape != pred.shape:
        raise ValueError("Mask size mismatch")
    dist = nd.distance_transform_edt(~edge(ref)) * np.where(ref, -1, 1)
    boundary = edge(pred)
    result = {}
    for k, (x, y, r, b) in {**(zones or {}), "all": [0, 0, *ref.shape[::-1]]}.items():
        box = np.s_[y:b, x:r]
        u = (ref | pred)[box].sum()
        e = dist[box][boundary[box]] if ref.any() else []
        result[k] = {
            "iou": float((ref & pred)[box].sum() / u) if u else 1.0,
            "signed_px": float(np.mean(e)) if len(e) else None,
            "mae_px": float(np.mean(np.abs(e))) if len(e) else None,
            "samples": len(e),
        }
    return result


def difference(image, ref, pred):
    """Coverage check on the same grid. Orange missing, cyan extra, white shared edge."""
    if ref.shape != pred.shape or ref.shape != image.size[::-1]:
        raise ValueError("Image and mask sizes must match")
    a = np.array(image, dtype=float) * 0.52
    a[edge(ref) & edge(pred)] = [247, 245, 229]
    a[ref & ~pred] = [255, 142, 40]
    a[pred & ~ref] = [33, 235, 221]
    return Image.fromarray(a.astype("uint8"))
