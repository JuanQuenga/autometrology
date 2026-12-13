"""Joint robust reprojection fit with exact dimensional constraints."""

from copy import deepcopy
from dataclasses import asdict

import numpy as np
from scipy.optimize import least_squares

from .optics import Camera, camera


def views(spec):
    for gallery, group in spec["galleries"].items():
        for key in (gallery, *group["views"]):
            if (
                not isinstance(key, str)
                or not key
                or key in (".", "..")
                or any(ch in key for ch in "/\\:")
            ):
                raise ValueError("Use simple string gallery and view IDs")
    return {
        f"{g}/{name}": v
        for g, a in spec["galleries"].items()
        for name, v in a["views"].items()
    }


def anchors(s):
    d = s["dimensions"]
    y = s.get("symmetry_y", 0)
    p = dict(s.get("landmarks", {}))
    if "wheelbase" in d:
        for axle, x in [("front", 0), ("rear", d["wheelbase"])]:
            for side, sign in [("left", -1), ("right", 1)]:
                p[axle + "_" + side] = [
                    x,
                    y + sign * d[axle + "_track"] / 2,
                    d[axle + "_od"] / 2,
                ]
    for name, src in s.get("mirrors", {}).items():
        x, b, z = p[src]
        p[name] = [x, 2 * y - b, z]
    return p


def rim(center, radius, theta, steer=0, offset=0):
    t = np.radians(theta)
    a = np.radians(steer)
    return (
        np.asarray(center)
        + offset * np.array([-np.sin(a), np.cos(a), 0])
        + radius
        * np.stack([np.cos(t) * np.cos(a), np.cos(t) * np.sin(a), np.sin(t)], axis=-1)
    )


def calibrate(spec):
    """Return a reusable spec plus residuals. Free rim phases allow unindexed ellipse marks."""
    s = deepcopy(spec)
    vs = views(s)
    x = []
    lo = []
    hi = []

    def param(obj, k, low=-np.inf, high=np.inf):
        val = obj[k]
        i = len(x)
        x.extend(np.atleast_1d(val).astype(float))
        j = len(x)
        lo.extend([low] * (j - i))
        hi.extend([high] * (j - i))

        def update(z):
            obj[k] = list(map(float, z[i:j])) if j - i > 1 else float(z[i])

        updates.append(update)

    updates = []
    for name in s.get("free", []):
        param(s["landmarks"], name)
    for g in s["galleries"].values():
        g.setdefault("steering", 0.0)
        if g.get("fit_steering"):
            param(g, "steering", -65, 65)
    for v in vs.values():
        v["camera"] = asdict(camera(v["camera"]))
        for k in v.get("fit", ["eye", "rot"]):
            if k not in ("eye", "rot", "focal", "aspect", "radial", "crop"):
                raise ValueError(k)
            param(v["camera"], k, 1e-5 if k in ("focal", "aspect") else -np.inf)
    p = anchors(s)
    for name, v in vs.items():
        c = Camera(**v["camera"])
        a = s["galleries"][name.split("/")[0]]["steering"]
        for m in v.get("rims", []):
            if "theta" not in m:
                w = m["wheel"]
                angles = np.arange(360)
                uv = c.project(
                    rim(
                        p[w],
                        m["radius"],
                        angles,
                        a if w.startswith("front") else 0,
                        m.get("offset", 0),
                    )
                )
                m["theta"] = float(np.argmin(np.linalg.norm(uv - m["uv"], axis=1)))
                m["free_phase"] = True
            if m.get("free_phase"):
                param(m, "theta")

    def errors(z):
        for update in updates:
            update(z)
        p = anchors(s)
        out = {}
        for name, v in vs.items():
            c = Camera(**v["camera"])
            a = s["galleries"][name.split("/")[0]]["steering"]
            marks = v.get("marks", {})
            xyz = [p[k] for k in marks]
            uv = list(marks.values())
            for m in v.get("rims", []):
                w = m["wheel"]
                xyz.append(
                    rim(
                        p[w],
                        m["radius"],
                        m["theta"],
                        a if w.startswith("front") else 0,
                        m.get("offset", 0),
                    )
                )
                uv.append(m["uv"])
            if xyz:
                out[name] = (c.project(xyz) - uv).ravel()
        return out

    def residual(z):
        return np.concatenate(list(errors(z).values()))

    if not errors(x) or len(residual(x)) < len(x):
        raise ValueError("Add marks or lock more parameters")
    if x:
        fit = least_squares(
            residual,
            x,
            bounds=(lo, hi),
            loss="soft_l1",
            f_scale=2,
            x_scale="jac",
            max_nfev=1000,
        )
        if not fit.success:
            raise ValueError(fit.message)
        if np.linalg.matrix_rank(fit.jac) < len(x):
            raise ValueError("Degenerate fit, lock parameters or add views")
        x = fit.x
    e = errors(x)
    for name, v in vs.items():
        c = Camera(**v["camera"])
        ids = list(v.get("marks", {})) + [m["wheel"] for m in v.get("rims", [])]
        if any(c.local(anchors(s)[k])[2] <= 0 for k in ids):
            raise ValueError(f"Behind camera in {name}")
    s["rms_px"] = {
        k: float(np.sqrt(np.mean((r.reshape(-1, 2) ** 2).sum(1)))) for k, r in e.items()
    }
    return s


def sfm(database, images, output):
    """Incremental reconstruction from a matched COLMAP database in its own frame."""
    try:
        import pycolmap
    except ImportError:
        raise RuntimeError("Install autometrology[vision] for SfM") from None
    return pycolmap.incremental_mapping(str(database), str(images), str(output))


def seed_sfm(spec, reconstruction, controls):
    """Align SfM poses to at least three non-collinear measured points by similarity.

    controls maps landmark names to SfM XYZ. Image names match view image paths.
    """
    from scipy.spatial.transform import Rotation

    s = deepcopy(spec)
    p = anchors(s)
    x = np.array(list(controls.values()), float)
    y = np.array([p[k] for k in controls], float)
    if len(x) < 3:
        raise ValueError("Need at least three controls")
    a = x - x.mean(0)
    b = y - y.mean(0)
    if min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b)) < 2:
        raise ValueError("Collinear controls")
    r, _ = Rotation.align_vectors(b, a)
    scale = np.sum(b * r.apply(a)) / np.sum(a * a)
    images = {i.name: i for i in reconstruction.images.values()}
    for v in views(s).values():
        image = images.get(v.get("image"))
        if image is None:
            continue
        c = v["camera"]
        c.pop("target", None)
        c["eye"] = (
            y.mean(0) + scale * r.apply(image.projection_center() - x.mean(0))
        ).tolist()
        pose = image.cam_from_world().rotation.matrix()
        c["rot"] = Rotation.from_matrix(pose @ r.as_matrix().T).as_rotvec().tolist()
    return s
