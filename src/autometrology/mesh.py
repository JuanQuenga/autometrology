"""Load named instances into a common X-rear, Y-right, Z-up millimetre frame."""

from fnmatch import fnmatchcase

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def transform(frame=None):
    """Map source vertices to the survey in mm, applying translation last."""
    f = dict(frame or {})
    units = f.pop("units", "mm")
    up = f.pop("up", "Z")
    yaw = float(f.pop("yaw_deg", 0.0))
    shift = np.asarray(f.pop("translate_mm", [0, 0, 0]), float)
    if f:
        raise ValueError(f"Unknown mesh_frame keys: {', '.join(f)}")
    scales = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}
    if units not in scales or up not in ("Y", "Z"):
        raise ValueError("mesh_frame needs units mm, cm, m or in, and up Y or Z")
    if shift.shape != (3,) or not np.isfinite(shift).all() or not np.isfinite(yaw):
        raise ValueError(
            "Expected three finite translate_mm coordinates and finite yaw_deg"
        )
    a = np.eye(4)
    basis = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) if up == "Y" else np.eye(3)
    a[:3, :3] = (
        Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ basis
    ) * scales[units]
    a[:3, 3] = shift
    return a


def parts(path, frame=None):
    """Read triangle instances. Apply scene graph transforms before the survey frame."""
    scene = trimesh.load_scene(path, process=False, allow_remote=False)
    outer = transform(frame)
    result = {}
    for key in scene.graph.nodes_geometry:
        xf, name = scene.graph[key]
        src = scene.geometry[name]
        if not isinstance(src, trimesh.Trimesh) or not len(src.faces):
            continue
        # Separate instances may share geometry. Keep supplied split normals even
        # when a scene instance has nonuniform scale or negative determinant.
        m = src.copy(include_cache=True)
        matrix = outer @ xf
        if not np.array_equal(matrix, np.eye(4)):
            normals = m.vertex_normals @ np.linalg.inv(matrix[:3, :3])
            m.apply_transform(matrix)
            m.vertex_normals = trimesh.util.unitize(normals)
        result[key] = m
    if not result:
        raise ValueError(f"No triangle meshes found in {path}")
    return result


def combine(instances):
    geometries = list(instances.values())
    if len(geometries) == 1:
        return geometries[0]
    # Only geometry and normals are needed. Do not rasterize or merge texture atlases.
    for m in geometries:
        m.visual = trimesh.visual.ColorVisuals(mesh=m)
        _ = m.vertex_normals
    return trimesh.util.concatenate(geometries)


def load(path, frame=None):
    return combine(parts(path, frame))


def select(bounds, patterns):
    """Select node names by case-sensitive shell glob. Typos must fail loudly."""
    if not isinstance(patterns, list) or not patterns:
        raise ValueError("Supply a non-empty list of node patterns")
    chosen = set()
    for pattern in patterns:
        matched = {k for k in bounds if fnmatchcase(k, pattern)}
        if not matched:
            raise ValueError(f"No mesh nodes match {pattern!r}")
        chosen.update(matched)
    return chosen


def envelope(bounds, keys):
    """Union of axis-aligned bounds for the chosen assembly."""
    if not keys:
        raise ValueError("No instances left for measurement")
    boxes = np.array([bounds[k] for k in keys])
    return np.stack([boxes[:, 0].min(0), boxes[:, 1].max(0)])
