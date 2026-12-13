import json
import subprocess
import sys

import numpy as np
import pytest
import trimesh
from PIL import Image

from autometrology.cli import main, read


def cli(monkeypatch):
    def call(args):
        monkeypatch.setattr(sys, "argv", ["autometrology", *args.split()])
        return main()

    return call


def test_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = cli(monkeypatch)
    subprocess.run([sys.executable, "-m", "autometrology.cli", "init"], check=True)
    with pytest.raises(SystemExit):
        run("init")
    run("calibrate vehicle.yaml result.json")
    run("triangulate result.json points.json")
    np.testing.assert_allclose(
        read("points.json")["seam"], [1350, -890, 900], atol=0.001
    )
    Image.new("RGB", (960, 640), "white").save("walk.png")
    run("board sheet.png walk.png --box 0 0 30 30 --zoom 4")
    assert Image.open("sheet.png").size == (120, 144)
    run("overlay result.json walk/side check.png")
    assert Image.open("check.png").size == (960, 640)
    run("polar result.json walk/side front_left 300 disc.png")
    run("masks walk.png audit.png")
    run("compare compare.html walk.png walk.png")
    html = tmp_path.joinpath("compare.html").read_text()
    assert html.count("data:image/png;base64") == 2 and "Overlay" in html
    np.save("d.npy", np.indices((640, 960))[1] + 1.0)
    run("depth result.json walk/side d.npy cloud.npy")
    assert np.load("cloud.npy").shape[1] == 3


def test_mesh_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = cli(monkeypatch)
    trimesh.creation.box([2, 2, 2]).export("box.obj")
    v = {
        "camera": {"size": [21, 21], "eye": [0, 0, -10], "rot": [0, 0, 0], "focal": 30},
        "glints": [[10, 10]],
        "light": [0, 0, -1],
    }
    tmp_path.joinpath("spec.json").write_text(
        json.dumps(
            {"dimensions": {"length": 2}, "galleries": {"a": {"views": {"b": v}}}}
        )
    )
    run("rayqa spec.json box.obj out")
    assert np.load("out/a/b.npy")[10, 10] == pytest.approx(9)
    run("highlights spec.json box.obj")
    assert run("verify spec.json box.obj") == 0
    run("viewer box.obj view.html")
    html = tmp_path.joinpath("view.html").read_text()
    assert (
        "WebGLRenderer" in html and "/*DATA*/" not in html and "<script src" not in html
    )
    assert "Zebra" in html
    assert "Created with autometrology by Juan Quenga" in html


def test_init_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli(monkeypatch)("init example.json")
    spec = json.loads(tmp_path.joinpath("example.json").read_text())
    assert spec["dimensions"]["wheelbase"] == 2600
