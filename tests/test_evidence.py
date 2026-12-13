"""A real gallery, a very narrow ellipse and independent checks of the fit."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from autometrology import masks, rayqa
from autometrology.calibrate import anchors, calibrate, rim, views
from autometrology.cli import read
from autometrology.optics import camera
from autometrology.overlay import overlay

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


def test_skill_and_notice():
    assert (root / "SKILL.md").read_bytes() == (
        root / "skills/autometrology/SKILL.md"
    ).read_bytes()
    assert (root / "LICENSE").read_bytes() == (
        root / "src/autometrology/NOTICE.txt"
    ).read_bytes()
