import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from . import board, depth, highlights, masks, polar, rayqa, studio, verify, viewer
from .calibrate import anchors, calibrate, views
from .optics import camera
from .overlay import overlay
from .triangulate import triangulate


def read(path):
    return yaml.safe_load(Path(path).read_text())


def mask(path):
    return np.asarray(Image.open(path).convert("L")) >= 128


def report(data, out=None):
    text = json.dumps(data, indent=2, allow_nan=False)
    if out:
        Path(out).write_text(text + "\n")
    else:
        print(text)


def parser():
    p = argparse.ArgumentParser(prog="autometrology")
    sub = p.add_subparsers(dest="cmd", required=True)

    def command(name, help, *args):
        q = sub.add_parser(name, help=help, description=help)
        for arg in args:
            q.add_argument(arg)
        return q.add_argument

    command("init", "Write synthetic example")("out", nargs="?", default="vehicle.yaml")
    a = command("board", "Contact sheet with original pixel coordinates", "out")
    a("images", nargs="+")
    a("--box", nargs=4, type=int)
    a("--zoom", type=int, default=1)
    a("--step", type=int, default=100)
    command("calibrate", "Jointly fit all galleries", "spec", "out")
    command(
        "overlay",
        "Draw fit observations and checks on the photo",
        "spec",
        "view",
        "out",
    )("--no-legend", action="store_true")
    command("triangulate", "Reconstruct named tracks", "spec", "out")(
        "--tolerance", type=float, default=3
    )
    a = command(
        "depth",
        "Register relative depth and write XYZ .npy",
        "spec",
        "view",
        "field",
        "out",
    )
    a("--inverse", action="store_true")
    a("--stride", type=int, default=8)
    a("--depth-pro", metavar="CHECKPOINT")
    a = command(
        "masks",
        "Audit or extract masks and optionally score a prediction",
        "image",
        "out",
    )
    a("--ref")
    a("--pred")
    a("--diff", help="Save observed-only orange and predicted-only cyan pixels")
    a("--zones")
    a("--bg", nargs=3, type=int, default=[255] * 3)
    a("--tolerance", type=float, default=30)
    command("polar", "Rectify a wheel disc", "spec", "view", "wheel", "radius", "out")(
        "--offset", type=float, default=0
    )
    a = command("rayqa", "Trace all cameras to a directory", "spec", "mesh", "out")
    a("--inner")
    a(
        "--view",
        action="append",
        help="Trace only this gallery/view. Repeat for a subset.",
    )
    a("--backend", choices=["auto", "numpy", "embree"], default="auto")
    command("highlights", "Glint normal errors in degrees", "spec", "mesh")
    command(
        "render",
        "Run headless Cycles in a fresh process",
        "spec",
        "view",
        "mesh",
        "out",
    )
    command("compare", "Embed pairs in a comparison gallery", "out")(
        "images", nargs="+"
    )
    a = command("verify", "Test mesh extents and optional tire meshes", "spec", "mesh")
    a("--wheels", help="YAML map of wheel IDs to meshes")
    a("--tolerance", type=float, default=2)
    a = command("viewer", "Build a self-contained HTML viewer", "mesh", "out")
    a("--spec", help="Read mesh_frame from a project file")
    a("--colors", nargs="+", default=["#be4437", "#e3e4e6", "#345676"])
    return p


def run(a):
    cmd = a.cmd
    if cmd == "init":
        with open(a.out, "x") as f:
            example = Path(__file__).with_name("vehicle.yaml")
            f.write(
                json.dumps(read(example), indent=2)
                if a.out.endswith(".json")
                else example.read_text()
            )
        return
    if cmd == "board":
        return board.board(a.images, box=a.box, zoom=a.zoom, step=a.step).save(a.out)
    if cmd == "viewer":
        frame = read(a.spec).get("mesh_frame") if a.spec else None
        return viewer.viewer(rayqa.load(a.mesh, frame), a.out, a.colors)
    if cmd == "compare":
        if len(a.images) % 2:
            raise ValueError("Provide photo/render pairs")
        return viewer.compare(zip(a.images[::2], a.images[1::2]), a.out)
    if cmd == "masks":
        im = board.photo(a.image)
        m = mask(a.ref) if a.ref else masks.extract(im, a.bg, a.tolerance)
        if m.shape != im.size[::-1]:
            raise ValueError("Image and mask sizes must match")
        if a.diff and not a.pred:
            raise ValueError("--diff needs --pred")
        if not a.ref:
            Image.fromarray(m).save(str(Path(a.out).with_suffix(".mask.png")))
        masks.audit(im, m).save(a.out)
        if a.pred:
            pred = mask(a.pred)
            if a.diff:
                masks.difference(im, m, pred).save(a.diff)
            report(masks.score(m, pred, read(a.zones) if a.zones else None))
        return
    s = read(a.spec)
    if cmd == "calibrate":
        return report(calibrate(s), a.out)
    if cmd == "overlay":
        return overlay(s, a.view, not a.no_legend).save(a.out)
    if cmd == "verify":
        actual = verify.assembly(a.mesh, s, read(a.wheels) if a.wheels else None)
        data = verify.verify(s["dimensions"], actual, a.tolerance)
        report(data)
        return int(not all(r["passed"] for r in data.values()))
    frame = s.get("mesh_frame")
    vs = views(s)
    if cmd == "rayqa" and a.view:
        vs = {k: vs[k] for k in a.view}
    cams = {k: camera(v["camera"]) for k, v in vs.items()}
    if cmd == "triangulate":
        tracks = {}
        for k, v in vs.items():
            for n, q in v.get("tracks", {}).items():
                tracks.setdefault(n, {})[k] = q
        return report(
            {n: triangulate(cams, t, a.tolerance) for n, t in tracks.items()}, a.out
        )
    if cmd in ("highlights", "rayqa"):
        tr = rayqa.Tracer(rayqa.load(a.mesh, frame), getattr(a, "backend", "auto"))
        if cmd == "highlights":
            return report(
                {
                    k: highlights.check(tr, cams[k], v["glints"], v["light"])
                    for k, v in vs.items()
                    if v.get("glints")
                }
            )
        inner = rayqa.Tracer(rayqa.load(a.inner, frame), a.backend) if a.inner else None
        results = {}
        for k, c in cams.items():
            path = Path(a.out) / k
            if not path.resolve().is_relative_to(Path(a.out).resolve()):
                raise ValueError("Invalid view path")
            path.parent.mkdir(exist_ok=True, parents=True)
            d = tr.render(c)
            np.save(str(path) + ".npy", d)
            Image.fromarray(np.isfinite(d)).save(str(path) + ".png")
            v = vs[k]
            results[k] = rayqa.audit(
                d,
                inner.render(c) if inner else None,
                mask(v["mask"]) if v.get("mask") else None,
                v.get("zones"),
            )
        return report(results)
    v = vs[a.view]
    c = cams[a.view]
    if cmd == "render":
        return studio.render(
            rayqa.load(a.mesh, frame),
            c,
            Path(a.out).resolve(),
            v.get("rig", s.get("rig", {})),
        )
    p = anchors(s)
    if cmd == "depth":
        field = (
            depth.depth_pro(board.photo(v["image"]), a.depth_pro)
            if a.depth_pro
            else np.load(a.field)
        )
        d = depth.align(
            field,
            c,
            [p[k] for k in v.get("depth_anchors", v.get("marks", {}))],
            a.inverse or bool(a.depth_pro),
        )
        if v.get("mask"):
            d = np.where(mask(v["mask"]), d, np.nan)
        return np.save(a.out, depth.cloud(d, c, a.stride))
    steer = (
        s["galleries"][a.view.split("/")[0]].get("steering", 0)
        if a.wheel.startswith("front")
        else 0
    )
    Image.fromarray(
        polar.unwrap(
            board.photo(v["image"]),
            c,
            p[a.wheel],
            float(a.radius),
            steer,
            offset=a.offset,
        )
    ).save(a.out)


def main():
    p = parser()
    try:
        return run(p.parse_args())
    except (ValueError, KeyError, OSError, RuntimeError, yaml.YAMLError) as e:
        p.error(str(e))


if __name__ == "__main__":
    raise SystemExit(main())
