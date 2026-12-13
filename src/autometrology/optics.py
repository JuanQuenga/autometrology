"""World-to-camera rotation vectors in radians. Pixel centers start at (0,0)."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(n < 1e-12):
        raise ValueError("Undefined zero direction")
    return v / n


@dataclass
class Camera:
    size: list
    eye: list
    rot: list
    focal: float
    aspect: float = 1.0
    crop: list | None = None
    radial: list | None = None

    def __post_init__(self):
        if self.crop is None:
            self.crop = [0.0, 0.0]
        if self.radial is None:
            self.radial = [0.0, 0.0]
        if min(*self.size, self.focal, self.aspect) <= 0:
            raise ValueError("Invalid camera dimensions")

    @property
    def R(self):
        return Rotation.from_rotvec(self.rot).as_matrix()

    @property
    def center(self):
        return (np.array(self.size) - 1) / 2 + self.crop

    @property
    def scale(self):
        return self.focal * np.array([1.0, self.aspect])

    @property
    def K(self):
        k = np.diag([*self.scale, 1])
        k[:2, 2] = self.center
        return k

    def local(self, p):
        return (np.asarray(p) - self.eye) @ self.R.T

    def pixels(self, q):
        r = (q * q).sum(axis=-1, keepdims=True)
        a, b = self.radial
        return self.center + self.scale * q * (1 + r * (a + b * r))

    def project(self, p):
        xyz = self.local(p)
        return self.pixels(xyz[..., :2] / xyz[..., 2:])

    def rays(self, uv):
        """World directions scaled to camera Z=1."""
        p = (np.asarray(uv) - self.center) / self.scale
        d = np.linalg.norm(p, axis=-1, keepdims=True)
        a, b = self.radial
        r = d.copy()
        for _ in range(12):
            r -= (r * (1 + a * r**2 + b * r**4) - d) / (1 + 3 * a * r**2 + 5 * b * r**4)
        q = p * (r / np.where(d == 0, 1, d))
        if not np.allclose(self.pixels(q), uv, atol=1e-5, rtol=0):
            raise ValueError("Non-invertible lens")
        return np.concatenate([q, np.ones_like(d)], axis=-1) @ self.R


def look_at(eye, target):
    z = unit(np.subtract(target, eye))
    x = unit(np.cross(z, [0, 0, 1]))
    return Rotation.from_matrix([x, np.cross(z, x), z]).as_rotvec().tolist()


def camera(data):
    d = data.copy()
    if "target" in d:
        d["rot"] = look_at(d["eye"], d.pop("target"))
    return Camera(**d)
