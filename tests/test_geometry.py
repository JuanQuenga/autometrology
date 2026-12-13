from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from autometrology import board, depth, highlights, masks, polar, rayqa, studio, verify
from autometrology.calibrate import anchors, calibrate, rim, views
from autometrology.cli import read
from autometrology.optics import Camera, camera, unit
from autometrology.triangulate import triangulate

example = Path(__file__).parents[1] / "examples/vehicle.yaml"


def test_bundle():
    s = read(example)
    s["free"] = ["roof"]
    s["landmarks"]["roof"][2] -= 30
    v = views(s)["walk/side"]
    v["fit"] = ["eye", "rot", "aspect", "focal"]
    v["camera"].update(aspect=0.96, focal=1000)
    result = calibrate(s)
    assert max(result["rms_px"].values()) < 1e-4
    c = camera(views(result)["walk/side"]["camera"])
    np.testing.assert_allclose(c.eye, [-2000, -5500, 2050], atol=0.01)
    assert c.aspect == pytest.approx(1)
    assert c.focal == pytest.approx(1050)
    assert result["galleries"]["walk"]["steering"] == pytest.approx(12, abs=0.001)
    np.testing.assert_allclose(anchors(result)["roof_r"], [1200, 600, 1450], atol=0.001)
    assert s["landmarks"]["roof"][2] == 1420


def test_degenerate():
    s = read(example)
    s["galleries"]["detail"]["views"]["side"]["marks"] = {}
    with pytest.raises(ValueError):
        calibrate(s)


def test_camera():
    c = Camera([401, 301], [10, 0, 0], [0, 0, 0], 240, 1.2, [3, -5], [-0.06, 0.02])
    np.testing.assert_allclose(c.project([10, 0, 100]), [203, 145])
    uv = np.array([[0, 0], [400, 300], [100.5, 200.2], [203, 145]])
    np.testing.assert_allclose(c.project(c.eye + 55 * c.rays(uv)), uv, atol=1e-8)


def test_tracks():
    p = [50, 35, 400]
    cams = {i: Camera([501, 501], [i * 50, 0, 0], [0] * 3, 200) for i in range(4)}
    obs = {k: c.project(p) for k, c in cams.items()}
    obs[2] += [20, 70]
    np.testing.assert_allclose(triangulate(cams, obs), p)
    assert triangulate(cams, {0: [5, 5], 1: [5, 5]}) is None


def test_polar():
    c = camera(
        {"size": [201, 201], "eye": [-30, -200, 50], "target": [0, 0, 0], "focal": 160}
    )
    im = np.zeros((201, 201, 3), dtype=np.uint8)
    y, x = np.indices(im.shape[:2])
    im[:, :, 0] = x
    im[:, :, 1] = y
    disc = polar.unwrap(im, c, [0, 0, 0], 60, 15, 61, 360)
    for i, t in [(20, 0), (40, 90), (59, 233)]:
        xyz = rim([0, 0, 0], i, t, 15)
        np.testing.assert_allclose(disc[i, t, :2], c.project(xyz), atol=0.51)
        np.testing.assert_allclose(
            c.eye + c.rays(c.project(xyz)) * c.local(xyz)[2], xyz, atol=1e-8
        )


def test_mask():
    a = np.zeros((60, 60), bool)
    a[10:50, 10:50] = True
    b = a.copy()
    b[10:50, 50:53] = True
    z = {"side": [45, 15, 55, 45]}
    assert masks.score(a, b, z)["side"]["signed_px"] == 3
    assert masks.score(b, a, z)["side"]["signed_px"] == -3
    assert masks.score(a, b)["all"]["iou"] == pytest.approx(40 / 43)
    assert masks.score(a, ~np.ones_like(a))["all"]["mae_px"] is None
    assert masks.audit(Image.new("RGB", (60, 60)), a).size == (120, 60)


def test_grid():
    im = board.plate(Image.new("RGB", (100, 80)), (10, 20, 60, 50), 5, 10)
    assert im.size == (250, 150)
    assert im.getpixel((52, 80))[1] > 0
    assert board.source_pixel((52, 52), (10, 20), 5) == (20, 30)


def test_depth():
    c = Camera([21, 21], [0] * 3, [0] * 3, 10)
    _y, x = np.indices((21, 21))
    d = x + 100.0
    p = c.eye + c.rays([[0, 10], [10, 10], [20, 10]]) * np.array([[100], [110], [120]])
    for inverse, field in [(False, 2 * d + 3), (True, 1 / d)]:
        z = depth.align(field, c, p, inverse)
        np.testing.assert_allclose(z, d)
        np.testing.assert_allclose(depth.cloud(z, c, 10)[3:6], p)

    class Model:
        def inference(self, image, extrinsics, intrinsics):
            assert image[0].shape == (21, 21, 3)
            np.testing.assert_allclose(extrinsics[0], np.eye(4))
            np.testing.assert_allclose(intrinsics[0], c.K)
            return type("Prediction", (), {"depth": [d]})

    im = Image.new("RGB", (21, 21))
    np.testing.assert_allclose(depth.da3(Model(), [im], [c])[0], d)
    assert studio.redistort(im, c).size == im.size


def test_normal():
    n = unit([0.2, 0.25, -1])
    ray = unit([0.3, 0.1, 1])
    light = ray - 2 * (ray @ n) * n
    assert highlights.angle(n, highlights.target(light, ray)) < 1e-5
    assert highlights.angle([0, 1, 0], [1, 0, 0]) == pytest.approx(90)


@pytest.mark.parametrize("backend", ["numpy", "embree"])
def test_ray(backend):
    if backend == "embree":
        pytest.importorskip("embreex")
    mesh = trimesh.Trimesh(
        [[-2, -2, 10], [0, 2, 10], [2, -2, 10]], [[0, 1, 2]], process=False
    )
    tr = rayqa.Tracer(mesh, backend)
    c = Camera([11, 11], [0] * 3, [0] * 3, 10)
    d = tr.render(c)
    assert d[5, 5] == pytest.approx(10)
    assert np.isnan(d[0, 0])
    errors = highlights.check(tr, c, [[5, 5], [0, 0]], [0, 0, -1])
    assert errors == [0, None]
    data = rayqa.audit(d, np.ones_like(d), np.ones_like(d, bool))
    assert data["poke"] == data["visible"] > 0
    assert data["daylight"] == data["uncovered"] == 121 - data["poke"]


def test_dimensions():
    s = read(example)
    p = anchors(s)
    wheels = {
        k: trimesh.creation.box([650, 200, 650]).apply_translation(p[k])
        for k in ("front_left", "front_right", "rear_left", "rear_right")
    }
    actual = verify.measure(trimesh.creation.box([4300, 1800, 1450]), wheels)
    assert all(r["passed"] for r in verify.verify(s["dimensions"], actual).values())
    actual["left_wheelbase"] += 3
    assert not verify.verify(s["dimensions"], actual)["left_wheelbase"]["passed"]


def test_sfm_alignment():
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    from autometrology.calibrate import seed_sfm

    s = read(example)
    r = Rotation.from_rotvec([0.3, -0.1, 0.5])
    offset = np.array([87, 100, 600])

    def transform(x):
        return offset + 4 * r.apply(x)

    controls = {k: transform(x) for k, x in s["landmarks"].items()}
    c = camera(views(s)["walk/side"]["camera"])
    pose = SimpleNamespace(
        rotation=SimpleNamespace(matrix=lambda: c.R @ r.as_matrix().T)
    )
    image = SimpleNamespace(
        name="walk.png",
        projection_center=lambda: transform(c.eye),
        cam_from_world=lambda: pose,
    )
    fit = seed_sfm(s, SimpleNamespace(images={1: image}), controls)
    new = camera(views(fit)["walk/side"]["camera"])
    np.testing.assert_allclose(new.eye, c.eye)
    np.testing.assert_allclose(new.R, c.R, atol=1e-9)


def test_copies():
    root = example.parents[1]
    assert (
        example.read_bytes() == (root / "src/autometrology/vehicle.yaml").read_bytes()
    )
    assert (root / "SKILL.md").read_bytes() == (
        root / "skills/autometrology/SKILL.md"
    ).read_bytes()
