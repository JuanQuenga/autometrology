"""Metric GLB contract, mirrored camera coordinates and tire measurements."""

import numpy as np
import pytest
import trimesh

from autometrology import mesh, verify
from autometrology.calibrate import anchors

FRAME = {"units": "m", "up": "Y", "translate_mm": [-900, 0, 0]}


def garage(tmp_path):
    path = tmp_path / "sedan.glb"
    s = trimesh.Scene()
    for key, center, size in [
        ("sheet metal", [2.4, 0.85, 0], [4.8, 1.3, 1.8]),
        ("mirror left", [1.8, 1, 1.0], [0.1, 0.1, 0.15]),
        ("mirror right", [1.8, 1, -1.0], [0.1, 0.1, 0.15]),
        *[
            (
                "tire " + key,
                [
                    0.9 if key.startswith("front") else 3.7,
                    0.35,
                    0.8 if key.endswith("left") else -0.8,
                ],
                [0.7, 0.7, 0.2],
            )
            for key in verify.WHEEL_IDS
        ],
    ]:
        xf = trimesh.transformations.translation_matrix(center)
        s.add_geometry(trimesh.creation.box(size), node_name=key, transform=xf)
    s.export(path)
    return path


def test_transformed_instances(tmp_path):
    path = garage(tmp_path)
    raw = mesh.load(path)
    assert raw.extents == pytest.approx([4.8, 1.5, 2.15])
    parts = mesh.parts(path, FRAME)
    assert parts["tire rear_left"].centroid == pytest.approx([2800, -800, 350])
    full = mesh.combine(parts)
    assert full.extents == pytest.approx([4800, 2150, 1500])
    assert np.linalg.norm(full.vertex_normals, axis=1) == pytest.approx(1)
    assert (mesh.transform({"yaw_deg": 90}) @ [1, 0, 0, 1]) == pytest.approx(
        [0, 1, 0, 1], abs=1e-12
    )


def test_assembly_dimensions(tmp_path):
    path = garage(tmp_path)
    rules = {
        "width_exclude": ["mirror *"],
        "wheels": {k: ["tire " + k] for k in verify.WHEEL_IDS},
    }
    spec = {"mesh_frame": FRAME, "measurement": rules}
    found = verify.assembly(path, spec)
    expected = {
        "length": 4800,
        "height": 1500,
        "width": 1800,
        "full_width": 2150,
        "wheelbase": 2800,
        "front_track": 1600,
        "rear_track": 1600,
        "front_od": 700,
        "rear_od": 700,
    }
    assert all(v["passed"] for v in verify.verify(expected, found, 0.01).values())
    rules["wheels"]["front_left"] = ["tire *"]
    with pytest.raises(ValueError, match="overlap"):
        verify.assembly(path, spec)
    del rules["wheels"]
    rules["width_exclude"] = ["missing*"]
    with pytest.raises(ValueError, match="match"):
        verify.assembly(path, spec)


def test_hub_heights():
    d = {
        "wheelbase": 3048,
        "front_track": 1600.2,
        "rear_track": 1602.74,
        "rear_od": 728.5,
    }
    p = anchors({"dimensions": d, "hub_heights": {"front": 353.4}})
    assert p["front_left"] == pytest.approx([0, -800.1, 353.4])
    assert p["rear_right"] == pytest.approx([3048, 801.37, 364.25])
    with pytest.raises(ValueError):
        anchors({"dimensions": d, "hub_heights": {"front": -1}})


@pytest.mark.parametrize(
    "bad",
    [
        {"scale": 1000},
        {"up": "A"},
        {"units": "km"},
        {"translate_mm": [0.0, 1.0]},
        {"yaw_deg": np.inf},
    ],
)
def test_reject_mistyped_frames(bad):
    with pytest.raises(ValueError):
        mesh.transform(bad)
