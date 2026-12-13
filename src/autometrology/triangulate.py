from itertools import combinations

import numpy as np
from scipy.optimize import least_squares

from .optics import unit


def triangulate(cameras, track, tolerance=3, min_angle=2):
    """Two-view hypotheses, consensus and pixel refinement. None for weak tracks."""
    cams = [cameras[k] for k in track]
    uv = np.array(list(track.values()))
    rays = [unit(c.rays(q)) for c, q in zip(cams, uv)]

    def err(p):
        return np.array([c.project(p) for c in cams]) - uv

    best = None
    for i, j in combinations(range(len(cams)), 2):
        if abs(rays[i] @ rays[j]) > np.cos(np.radians(min_angle)):
            continue
        a = np.array([np.eye(3) - np.outer(rays[k], rays[k]) for k in (i, j)])
        p = np.linalg.solve(a.sum(0), a[0] @ cams[i].eye + a[1] @ cams[j].eye)
        mask = (np.linalg.norm(err(p), axis=1) <= tolerance) & np.array(
            [c.local(p)[2] > 0 for c in cams]
        )
        if not (mask[i] and mask[j]):
            continue
        score = (mask.sum(), -np.linalg.norm(err(p)[mask]))
        if best is None or score > best[0]:
            best = score, p, mask
    if best is None:
        return None
    _, p, mask = best
    p = least_squares(lambda q: err(q)[mask].ravel(), p).x
    if np.max(np.linalg.norm(err(p)[mask], axis=1)) > tolerance or any(
        c.local(p)[2] <= 0 for c, m in zip(cams, mask) if m
    ):
        return None
    return p.tolist()
