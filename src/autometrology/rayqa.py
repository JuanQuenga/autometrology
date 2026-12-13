"""Chunked nearest-hit rendering. Misses are NaN, camera-space Z is in mm."""

import numpy as np
import trimesh

from .masks import score


def load(path):
    return trimesh.load_scene(path, process=False, allow_remote=False).to_geometry()


class Tracer:
    def __init__(self, mesh, backend="auto"):
        self.mesh = mesh
        self.engine = None
        if backend != "numpy":
            try:
                from trimesh.ray.ray_pyembree import RayMeshIntersector

                self.engine = RayMeshIntersector(mesh)
            except ImportError:
                if backend == "embree":
                    raise RuntimeError(
                        "Install autometrology[ray] for Embree"
                    ) from None

    def hits(self, c, uv):
        rays = c.rays(uv).reshape(-1, 3)
        idx = np.full(len(rays), -1)
        d = np.full(len(rays), np.inf)
        if self.engine:
            loc, i, f = self.engine.intersects_location(
                np.broadcast_to(c.eye, rays.shape).copy(), rays, multiple_hits=False
            )
            if len(i):
                idx[i] = f
                d[i] = c.local(loc)[:, 2]
        else:
            for j, (a, b, h) in enumerate(self.mesh.triangles):
                e = b - a
                g = h - a
                s = np.subtract(c.eye, a)
                q = np.cross(s, e)
                p = np.cross(rays, g)
                det = p @ e
                with np.errstate(divide="ignore", invalid="ignore"):
                    u = p @ s / det
                    v = rays @ q / det
                    t = g @ q / det
                    keep = (
                        (abs(det) > 1e-10)
                        & (u >= 0)
                        & (v >= 0)
                        & (u + v <= 1)
                        & (t > 0)
                        & (t < d)
                    )
                idx[keep] = j
                d[keep] = t[keep]
        d[idx < 0] = np.nan
        return d, idx

    def render(self, c):
        w, h = c.size
        d = np.empty((h, w))
        for start in range(0, h, 32):
            y, x = np.mgrid[start : min(h, start + 32), :w]
            d[start : start + 32] = self.hits(c, np.stack([x, y], -1))[0].reshape(
                x.shape
            )
        return d


def audit(outer, inner=None, expected=None, zones=None):
    hit = np.isfinite(outer)
    report = {"visible": int(hit.sum())}
    if expected is not None:
        report["outline"] = score(expected, hit, zones)
        report["daylight"] = int((expected & ~hit).sum())
    if inner is not None:
        report["poke"] = int((inner < outer).sum())
        report["uncovered"] = int((np.isfinite(inner) & ~hit).sum())
    return report
