"""Dimension checks. Read width at the body without losing the ground datum."""

import numpy as np

from . import mesh

WHEEL_IDS = ["front_left", "front_right", "rear_left", "rear_right"]


def _bounds(whole, wheel_boxes=None):
    result = dict(zip(("length", "width", "height"), (whole[1] - whole[0]).tolist()))
    if wheel_boxes is not None:
        if set(wheel_boxes) != set(WHEEL_IDS):
            raise ValueError("Supply all four wheels: " + ", ".join(WHEEL_IDS))
        centers = {k: box.mean(0) for k, box in wheel_boxes.items()}
        for axle in ("front", "rear"):
            l, r = [axle + "_" + s for s in ("left", "right")]
            result[axle + "_track"] = float(centers[r][1] - centers[l][1])
            for k in (l, r):
                result[k + "_od"] = float(wheel_boxes[k][1, 2] - wheel_boxes[k][0, 2])
        for side in ("left", "right"):
            result[side + "_wheelbase"] = float(
                centers["rear_" + side][0] - centers["front_" + side][0]
            )
    return result


def measure(mesh, wheels=None):
    """Read extents of a pre-aligned mesh and optional separate tire meshes."""
    return _bounds(
        np.asarray(mesh.bounds),
        {k: m.bounds for k, m in wheels.items()} if wheels else None,
    )


def assembly(path, spec, wheels=None):
    """Measure a named assembly once. Exclusions apply only to the width."""
    frame = spec.get("mesh_frame")
    rules = dict(spec.get("measurement", {}))
    exclude = rules.pop("width_exclude", None)
    groups = rules.pop("wheels", None)
    if rules:
        raise ValueError(f"Unknown measurement keys: {', '.join(rules)}")
    bounds = {k: m.bounds for k, m in mesh.parts(path, frame).items()}
    if wheels is not None and groups is not None:
        raise ValueError("Choose either external wheels or named assembly wheels")
    tire_boxes = None
    if wheels is not None:
        tire_boxes = {k: mesh.load(v, frame).bounds for k, v in wheels.items()}
    if groups is not None:
        picks = {
            name: mesh.select(bounds, patterns) for name, patterns in groups.items()
        }
        if sum(map(len, picks.values())) != len(set().union(*picks.values())):
            raise ValueError("Wheel groups overlap")
        tire_boxes = {name: mesh.envelope(bounds, keys) for name, keys in picks.items()}
    result = _bounds(mesh.envelope(bounds, bounds.keys()), tire_boxes)
    result["full_width"] = result["width"]
    if exclude is not None:
        b = mesh.envelope(bounds, bounds.keys() - mesh.select(bounds, exclude))
        result["width"] = float(b[1, 1] - b[0, 1])
    return result


def verify(dimensions, actual, tolerance=2):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be a nonnegative number of mm")
    if not dimensions:
        raise ValueError("Supply at least one target dimension")
    result = {}
    for name, target in dimensions.items():
        keys = [name]
        if name == "wheelbase":
            keys = [s + "_wheelbase" for s in ("left", "right")]
        if name in ("front_od", "rear_od"):
            keys = [name.split("_")[0] + "_" + s + "_od" for s in ("left", "right")]
        for k in keys:
            value = actual.get(k, actual.get(name))
            err = None if value is None else value - target
            result[k] = {
                "mm": value,
                "error_mm": err,
                "passed": err is not None and abs(err) <= tolerance,
            }
    return result
