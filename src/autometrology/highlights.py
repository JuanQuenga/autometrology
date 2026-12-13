import numpy as np
import trimesh

from .optics import unit


def target(light, ray):
    return unit(unit(light) - unit(ray))


def angle(a, b):
    return np.degrees(np.arccos(np.clip((unit(a) * unit(b)).sum(axis=-1), -1, 1)))


def check(tracer, c, uv, light):
    d, f = tracer.hits(c, uv)
    ok = f >= 0
    r = c.rays(uv)
    result = [None] * len(uv)
    if ok.any():
        m = tracer.mesh
        faces = f[ok]
        p = c.eye + r[ok] * d[ok, None]
        w = trimesh.triangles.points_to_barycentric(m.triangles[faces], p)
        n = (m.vertex_normals[m.faces[faces]] * w[..., None]).sum(1)
        for i, v in zip(np.flatnonzero(ok), angle(target(light, r[ok]), n)):
            result[i] = float(v)
    return result
