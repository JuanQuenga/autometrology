"""Joint robust reprojection fit with exact dimensional constraints."""

from copy import deepcopy
from dataclasses import asdict

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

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
            z = s.get("hub_heights", {}).get(axle)
            if z is None:
                z = d[axle + "_od"] / 2
            if not np.isfinite(z) or z <= 0:
                raise ValueError(f"Expected a positive {axle} hub height in mm")
            for side, sign in [("left", -1), ("right", 1)]:
                p[axle + "_" + side] = [
                    x,
                    y + sign * d[axle + "_track"] / 2,
                    z,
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


def _grouped_jacobian(fun, z, lower, upper, shared, groups):
    """Two-point differences in the same dense Jacobian used by the trust-region fit."""
    baseline = fun(z)
    result = np.zeros((len(baseline), len(z)))
    h = (
        np.sqrt(np.finfo(float).eps)
        * np.maximum(1.0, abs(z))
        * np.sign(np.where(z == 0, 1, z))
    )
    h = np.where((z + h < lower) | (z + h > upper), -h, h)
    # Match the actual floating point step even for camera positions in the thousands.
    h = z + h - z
    for j in range(shared):
        q = z.copy()
        q[j] += h[j]
        result[:, j] = (fun(q) - baseline) / h[j]
    for entries in groups.values():
        ids = [j for j, _ in entries]
        q = z.copy()
        q[ids] += h[ids]
        delta = fun(q) - baseline
        for j, rows in entries:
            result[rows, j] = delta[rows] / h[j]
    return result


@threadpool_limits.wrap(limits=1, user_api="blas")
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
    nshared = len(x)
    camera_cols = {}
    for name, v in vs.items():
        begin = len(x)
        v["camera"] = asdict(camera(v["camera"]))
        for k in v.get("fit", ["eye", "rot"]):
            if k not in ("eye", "rot", "focal", "aspect", "radial", "crop"):
                raise ValueError(k)
            param(v["camera"], k, 1e-5 if k in ("focal", "aspect") else -np.inf)
        camera_cols[name] = range(begin, len(x))
    # All measured rim samples in one batch, regardless of which wheel they lie on.
    # Keep observations in the order used by the residual vector.
    points = anchors(s)
    batches = {}
    group_rows = {}
    start = 0
    for name, v in vs.items():
        c = Camera(**v["camera"])
        g = s["galleries"][name.split("/")[0]]
        rims = v.get("rims", [])
        marks = v.get("marks", {})
        ids = [*marks, *(m["wheel"] for m in rims)]
        if not ids:
            if len(camera_cols[name]):
                raise ValueError(
                    f"No fit observations in {name}. Lock the camera with fit: []"
                )
            continue
        uv = np.asarray([*marks.values(), *(m["uv"] for m in rims)], float)
        if uv.shape != (len(ids), 2) or not np.isfinite(uv).all():
            raise ValueError(f"Invalid pixel measurements in {name}")
        stop = start + uv.size
        for column, index in enumerate(camera_cols[name]):
            group_rows.setdefault(("camera", column), []).append(
                (index, slice(start, stop))
            )
        phase = []
        for j, m in enumerate(rims):
            w = m["wheel"]
            if w not in ("front_left", "front_right", "rear_left", "rear_right"):
                raise ValueError(f"Unknown wheel {w}")
            if "theta" not in m:
                angles = np.arange(360)
                arc = rim(
                    points[w],
                    m["radius"],
                    angles,
                    g["steering"] if w.startswith("front") else 0,
                    m.get("offset", 0),
                )
                m["theta"] = float(
                    np.argmin(np.linalg.norm(c.project(arc) - m["uv"], axis=1))
                )
                m["free_phase"] = True
            if m.get("free_phase"):
                row = start + 2 * (len(marks) + j)
                group_rows.setdefault(("phase", 0), []).append(
                    (len(x), slice(row, row + 2))
                )
                phase.append((j, len(x)))
                x.append(float(m["theta"]))
                lo.append(-np.inf)
                hi.append(np.inf)
        batches[name] = (
            ids,
            uv,
            g,
            np.array([m["radius"] for m in rims], float),
            np.array([m.get("offset", 0.0) for m in rims], float),
            np.array([m["wheel"].startswith("front") for m in rims]),
            np.array([m["theta"] for m in rims], float),
            np.array(phase, int).reshape(-1, 2).T,
        )
        start = stop
    if not batches or start < len(x):
        raise ValueError("Add marks or lock more parameters")

    def errors(z):
        for update in updates:
            update(z)
        p = anchors(s)
        out = {}
        for name, (
            ids,
            uv,
            g,
            radius,
            offset,
            front,
            theta,
            indices,
        ) in batches.items():
            xyz = np.array([p[k] for k in ids], float)
            if len(radius):
                dst, src = indices
                theta[dst] = z[src]
                a = np.radians(g["steering"] * front)
                t = np.radians(theta)
                radial = radius * np.cos(t)
                xyz[-len(radius) :] += np.column_stack(
                    (
                        radial * np.cos(a) - offset * np.sin(a),
                        radial * np.sin(a) + offset * np.cos(a),
                        radius * np.sin(t),
                    )
                )
            c = Camera(**vs[name]["camera"])
            out[name] = (c.project(xyz) - uv).ravel()
        return out

    def residual(z):
        return np.concatenate(list(errors(z).values()))

    def jac(z):
        # Group only derivatives with disjoint image rows. Each view has its own
        # pose and each free phase affects one UV pair. Shared variables stay separate.
        return _grouped_jacobian(residual, z, lo, hi, nshared, group_rows)

    def refine(z):
        fit = least_squares(
            residual,
            z,
            jac=jac,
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
        return fit.x

    if x:
        x = refine(x)
        # In edge-on views a free point can get trapped on the opposite side
        # of the ellipse. Re-associate it in the solved camera and refine again.
        for _ in range(3):
            errors(x)
            p = anchors(s)
            restart = False
            for name, (_, _, g, *_, indices) in batches.items():
                c = Camera(**vs[name]["camera"])
                for j, index in indices.T:
                    m = vs[name]["rims"][j]
                    w = m["wheel"]
                    a = g["steering"] if w.startswith("front") else 0.0
                    angles = np.r_[x[index], np.arange(360.0)]
                    curve = rim(p[w], m["radius"], angles, a, m.get("offset", 0))
                    distances = np.linalg.norm(c.project(curve) - m["uv"], axis=1)
                    best = distances.argmin()
                    if distances[best] + 0.5 < distances[0]:
                        x[index] = angles[best]
                        restart = True
            if not restart:
                break
            x = refine(x)
    e = errors(np.asarray(x))
    for name, (_, _, _, _, _, _, theta, _) in batches.items():
        for m, t in zip(vs[name].get("rims", []), theta, strict=True):
            m["theta"] = float(t)

    held = {}
    p = anchors(s)
    for name, v in vs.items():
        c = Camera(**v["camera"])
        for k, uv in v.get("holdout", {}).items():
            if k in v.get("marks", {}):
                raise ValueError(f"{name}/{k} appears in marks and holdout")
            if np.shape(uv) != (2,) or not np.isfinite(uv).all():
                raise ValueError(f"Invalid holdout point {name}/{k}")
            if c.local(p[k])[2] <= 0:
                raise ValueError(f"Behind camera in {name}")
            held.setdefault(name, {})[k] = float(np.linalg.norm(c.project(p[k]) - uv))
        ids = list(v.get("marks", {})) + [m["wheel"] for m in v.get("rims", [])]
        if any(c.local(anchors(s)[k])[2] <= 0 for k in ids):
            raise ValueError(f"Behind camera in {name}")
    s.pop("holdout_px", None)
    if held:
        s["holdout_px"] = held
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
