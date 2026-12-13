def measure(mesh, wheels=None):
    result = dict(zip(("length", "width", "height"), mesh.extents.tolist()))
    if wheels:
        centers = {k: m.bounds.mean(0) for k, m in wheels.items()}
        for axle in ("front", "rear"):
            l, r = [axle + "_" + s for s in ("left", "right")]
            result[axle + "_track"] = float(centers[r][1] - centers[l][1])
            for k in (l, r):
                result[k + "_od"] = float(wheels[k].extents[2])
        for side in ("left", "right"):
            result[side + "_wheelbase"] = float(
                centers["rear_" + side][0] - centers["front_" + side][0]
            )
    return result


def verify(dimensions, actual, tolerance=2):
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
