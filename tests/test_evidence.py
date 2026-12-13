"""A real gallery, a very narrow ellipse and independent checks of the fit."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from autometrology import masks, rayqa
from autometrology.calibrate import anchors, calibrate, rim, views
from autometrology.cli import read
from autometrology.optics import camera
from autometrology.overlay import overlay
from autometrology.triangulate import triangulate

root = Path(__file__).resolve().parents[1]


def test_real_gallery(monkeypatch):
    monkeypatch.chdir(root)
    spec = read("examples/srt8/observations.yaml")
    result = calibrate(spec)
    assert 4.7 < result["galleries"]["deck"]["steering"] < 5.9
    assert result["rms_px"]["deck/rear"] < 6.0
    assert result["rms_px"]["deck/profile"] < 4.0
    assert result["rms_px"]["deck/lamp"] > 10.0
    held = result["holdout_px"]["deck/profile"]
    assert 60 < held["hemi_rh"] < 70
    assert held["rear_handle_rh"] < 5
    assert overlay(result, "deck/profile").size == (1440, 960)
    assert "theta" not in views(spec)["deck/front"]["rims"][0]
    with pytest.raises(ValueError, match="Calibrate first"):
        overlay(spec, "deck/profile")


def test_phase_can_cross_to_other_half():
    s = read(root / "examples/srt8/calibrated.json")
    v = views(s)["deck/rear"]
    arc = v["rims"][0]
    v.update(marks={}, holdout={}, fit=[], rims=[arc])
    g = s["galleries"]["deck"]
    g.update(fit_steering=False, views={"rear": v})
    c = camera(v["camera"])
    p = anchors(s)["front_right"]
    # Start the free angle in the local minimum opposite the observed mark.
    arc.update(theta=176.0, free_phase=True)
    xyz = rim(p, arc["radius"], 4, g["steering"], arc["offset"])
    arc["uv"] = c.project(xyz).tolist()
    assert calibrate(s)["rms_px"]["deck/rear"] < 1e-5
    arc["free_phase"] = False
    assert calibrate(s)["rms_px"]["deck/rear"] > 15


def test_out_of_fit():
    s = read(root / "examples/vehicle.yaml")
    v = views(s)["walk/side"]
    v["holdout"] = {"nose": v["marks"]["nose"]}
    with pytest.raises(ValueError, match="marks and holdout"):
        calibrate(s)
    del v["marks"]["nose"]
    expected = calibrate(s)
    v["holdout"]["nose"] = [0, 0]
    moved = calibrate(s)
    assert expected["rms_px"] == moved["rms_px"]
    assert expected["holdout_px"]["walk/side"]["nose"] < 1e-4
    assert moved["holdout_px"]["walk/side"]["nose"] > 200


def test_coverage_and_outer_contour():
    image = Image.new("RGB", (12, 12))
    ref = np.zeros((12, 12), bool)
    ref[2:9, 2:9] = True
    pred = ref.copy()
    pred[4:7, 4:7] = False
    r = rayqa.audit(np.where(pred, 123.0, np.nan), expected=ref)
    assert r["outline"]["all"]["iou"] < 0.9
    assert r["exterior"]["all"]["iou"] == 1.0
    assert r["daylight"] == 9
    pred[9, 4] = True
    diff = masks.difference(image, ref, pred)
    assert diff.getpixel((4, 9)) == (33, 235, 221)
    assert diff.getpixel((5, 5)) == (255, 142, 40)


def test_wheels_without_body():
    spec = read(root / "examples/srt8/wheels-only.yaml")
    assert all(not v.get("marks") for v in views(spec).values())
    result = calibrate(spec)
    assert max(result["rms_px"].values()) < 1.1
    frames = views(result)
    cameras = {key: camera(v["camera"]) for key, v in frames.items()}
    track = {key: v["tracks"]["hemi_rh"] for key, v in frames.items()}
    x, y, z = triangulate(cameras, track, tolerance=6)
    assert (x, y, z) == pytest.approx((586, 923, 563), abs=5)


def test_depth_transect():
    example = runpy.run_path(str(root / "examples/srt8/depth_check.py"))
    compare = example["compare"]
    frame = views(read(root / "examples/srt8/calibrated.json"))["deck/profile"]
    cam = camera(frame["camera"])
    mesh = np.full((960, 1440), 7750.0)
    mask = np.ones_like(mesh, dtype=bool)
    mask[:, 0] = False
    signed, curves, stats = compare(cam, mesh + 12, mesh, mask)
    assert stats["median_abs_mm"] == stats["median_signed_mm"] == 12
    assert np.isnan(signed[520, 9]) and signed[520, 10] == 12
    assert curves["mesh"].shape == (210, 3)
    assert np.all(np.diff(curves["mesh"][:, 2]) < 0)
    assert compare(cam, mesh - 3, mesh, mask)[2]["median_signed_mm"] == -3
    mask[580, example["COLUMN"]] = False
    with pytest.raises(ValueError, match="transect"):
        compare(cam, mesh, mesh, mask)


def test_skill_and_notice():
    assert (root / "SKILL.md").read_bytes() == (
        root / "skills/autometrology/SKILL.md"
    ).read_bytes()
    assert (root / "LICENSE").read_bytes() == (
        root / "src/autometrology/NOTICE.txt"
    ).read_bytes()
