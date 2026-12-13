"""Compare a single-image Depth Pro estimate with the unmodified public GLB.

Run from the checkout root after rayqa. This example deliberately keeps the
camera fit and the set of registration anchors fixed for both comparisons.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

from autometrology import board, depth
from autometrology.calibrate import anchors, views
from autometrology.cli import read
from autometrology.optics import camera

DARK = "#101518"
WHITE = "#f5f5ef"
GRAY = "#aec1c6"
AMBER = "#ffbc55"
CYAN = "#52e1d1"
DEPTH_COLORS = ["ffedad", "ff9a56", "ca4d57", "8e3173", "592e86", "303168", "1a294f"]
ERROR_COLORS = ["27d4d6", "146b88", "30404d", "713c4d", "ff9050"]
DEPTH_RANGE = (7550, 8250)
ERROR_RANGE = (-120, 120)
BOX = (32, 332, 1408, 828)
COLUMN = 823


def ramp(data, limits, colors):
    values = np.linspace(*limits, len(colors))
    stops = np.array([list(bytes.fromhex(v)) for v in colors])
    rgb = np.stack([np.interp(data, values, channel) for channel in stops.T], axis=-1)
    rgb[~np.isfinite(data)] = [16, 21, 24]
    return Image.fromarray(np.rint(rgb).astype("uint8"))


def samples(c, z):
    # A vertical pixel transect across the right front door. The visible chrome
    # strip is part of the ray hit and has not been clipped out of the curve.
    y = np.arange(510, 720)
    q = np.column_stack([np.full(len(y), COLUMN), y])
    return np.array(c.eye) + c.rays(q) * z[y, COLUMN, None]


def compare(c, estimate, mesh, mask, border=9):
    if mesh.shape != estimate.shape or mask.shape != mesh.shape:
        raise ValueError("Use depth and mask arrays from the same full-resolution view")
    if mesh.shape != tuple(c.size[::-1]):
        raise ValueError("Expected the original camera resolution")
    valid = (
        mask & np.isfinite(mesh) & np.isfinite(estimate) & (mesh > 0) & (estimate > 0)
    )
    core = distance_transform_edt(valid) > border
    if not core.any():
        raise ValueError("No common interior samples")
    signed = np.where(core, estimate - mesh, np.nan)
    p50, p90 = np.percentile(np.abs(signed[core]), [50, 90])
    stats = {
        "pixels": int(core.sum()),
        "median_abs_mm": float(p50),
        "p90_abs_mm": float(p90),
        "median_signed_mm": float(np.median(signed[core])),
        "column": COLUMN,
    }
    if not core[510:720, COLUMN].all():
        raise ValueError("The door transect leaves the common interior")
    curves = {}
    for label, z in [("estimate", estimate), ("mesh", mesh)]:
        p = samples(c, z)
        if not np.isfinite(p).all() or np.any(np.diff(p[:, 2]) >= 0):
            raise ValueError("The door transect is missing or folds over itself")
        if p[-1, 2] > 270 or p[0, 2] < 662:
            raise ValueError("The transect does not reach both section heights")
        y = np.interp([270, 662], p[::-1, 2], p[::-1, 1])
        stats[label + "_inward_mm"] = float(y[1] - y[0])
        curves[label] = p
    return signed, curves, stats


def plate(estimate, mesh, mask, signed, curves, stats):
    im = Image.new("RGB", (2160, 1252), DARK)
    d = ImageDraw.Draw(im)

    def label(x, y, text, color=WHITE, size=30, anchor="lm"):
        d.text(
            (x, y),
            text,
            fill=color,
            anchor=anchor,
            font=ImageFont.load_default(size=size),
        )

    def panel(x, y, src, section=False):
        tile = src.crop(BOX).resize((1020, 368), Image.Resampling.LANCZOS)
        im.paste(tile, (x, y))
        if section:
            u = x + (COLUMN - BOX[0]) * tile.width / (BOX[2] - BOX[0])
            t = y + (510 - BOX[1]) * tile.height / (BOX[3] - BOX[1])
            b = y + (719 - BOX[1]) * tile.height / (BOX[3] - BOX[1])
            d.line((u, t, u, b), DARK, width=7)
            d.line((u, t, u, b), WHITE, width=3)

    def legend(x, y, width, span, colors):
        data = np.linspace(*span, width)[None, :].repeat(18, 0)
        im.paste(ramp(data, span, colors), (x, y))

    label(45, 49, "SRT8    /    Profile depth", WHITE, 44)
    label(2115, 49, "Same camera    /    1440 x 960 px", GRAY, 27, "rm")
    d.line((45, 93, 2115, 93), "#344247", 2)
    label(45, 136, "01     From one photograph", AMBER, 32)
    label(1100, 136, "02     Traced through the GLB", CYAN, 32)
    panel(
        42, 162, ramp(np.where(mask, estimate, np.nan), DEPTH_RANGE, DEPTH_COLORS), True
    )
    panel(1098, 162, ramp(mesh, DEPTH_RANGE, DEPTH_COLORS), True)
    label(566, 566, "Near   7.55 m", GRAY, 27, "rm")
    legend(591, 558, 978, DEPTH_RANGE, DEPTH_COLORS)
    label(1592, 566, "8.25 m   Far", GRAY, 27)
    label(45, 665, "03     Estimate minus mesh", WHITE, 32)
    panel(42, 700, ramp(signed, ERROR_RANGE, ERROR_COLORS))
    label(45, 1100, "-120 mm", CYAN, 25)
    legend(180, 1091, 720, ERROR_RANGE, ERROR_COLORS)
    label(930, 1100, "+120 mm", "#ff9964", 25)
    label(
        45,
        1158,
        f"Median absolute difference  {stats['median_abs_mm']:.1f} mm",
        WHITE,
        28,
    )
    label(1100, 665, "04     Front door along the white line", WHITE, 32)

    def x(v):
        return 1220 + (v - 850) * 6.7

    def y(v):
        return 1059 - (v - 250) * 0.45

    for h in [270, 450, 662, 820, 970]:
        d.line((x(850), y(h), x(950), y(h)), "#314047", 2)
        label(1201, y(h), str(h), GRAY, 23, "rm")
    for w in [850, 875, 900, 925, 950]:
        d.line((x(w), y(970), x(w), y(250)), "#314047", 2)
        label(x(w), 1081, str(w), GRAY, 23, "mm")
    label(1110, 706, "Height (mm)", GRAY, 22)
    for key, color in [("estimate", AMBER), ("mesh", CYAN)]:
        p = curves[key]
        points = [
            (x(row[1]), y(row[2]))
            for row in p
            if 250 <= row[2] <= 970 and 850 <= row[1] <= 950
        ]
        d.line(points, fill=color, width=6, joint="curve")
    label(2090, 776, "Estimate", AMBER, 26, "rm")
    label(2090, 818, "Mesh", CYAN, 26, "rm")
    label(1556, 1123, "Distance from centerline (mm)", GRAY, 24, "mm")
    d.line((45, 1193, 2115, 1193), "#344247", 2)
    label(
        45,
        1221,
        "Photo by OWS Photography, CC BY 4.0    /    Depth Pro estimate, registered to 22 controls",
        GRAY,
        22,
    )
    label(2115, 1221, "Diagram by Juan Quenga, CC BY 4.0", GRAY, 22, "rm")
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path, default=Path("examples/srt8/calibrated.json"))
    p.add_argument(
        "--mesh-depth", required=True, type=Path, help="deck/profile.npy from rayqa"
    )
    p.add_argument("--out", type=Path, default=Path("work/depth-check"))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--field",
        type=Path,
        help="Saved canonical inverse depth, original 960 x 1440 grid",
    )
    mode.add_argument(
        "--checkpoint", type=Path, help="Local DepthPro-hf checkpoint directory"
    )
    args = p.parse_args()
    s = read(args.spec)
    v = views(s)["deck/profile"]
    c = camera(v["camera"])
    args.out.mkdir(parents=True, exist_ok=True)
    if args.field:
        raw = np.load(args.field, allow_pickle=False)
    else:
        raw = depth.depth_pro(board.photo(v["image"]), args.checkpoint)
        np.save(args.out / "profile-inverse.npy", raw)
    a = anchors(s)
    controls = [a[k] for k in v["marks"]]
    if len(controls) != 22 or tuple(c.size) != (1440, 960):
        p.error("This figure is designed for the 1440 × 960 profile and 22 controls")
    estimate = depth.align(raw, c, controls, inverse=True)
    mesh = np.load(args.mesh_depth, allow_pickle=False)
    with Image.open(v["mask"]) as original:
        mask = np.array(original.convert("L")) >= 128
    signed, curves, stats = compare(c, estimate, mesh, mask)
    plate(estimate, mesh, mask, signed, curves, stats).save(
        args.out / "profile-depth.png"
    )
    np.savetxt(
        args.out / "section.csv",
        np.column_stack([curves["estimate"], curves["mesh"]]),
        delimiter=",",
        fmt="%.4f",
        comments="",
        header="estimate_X,estimate_Y,estimate_Z,mesh_X,mesh_Y,mesh_Z",
    )
    summary = json.dumps(stats, indent=2, allow_nan=False)
    (args.out / "stats.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
