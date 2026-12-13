"""Inspect measured pixels, predicted landmarks and the entire fitted rim outlines."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .board import photo
from .calibrate import anchors, rim, views
from .optics import camera


def overlay(spec, view, legend=True):
    """Return a photo-sized overlay. A segment always runs from a pick to its prediction."""
    v = views(spec)[view]
    cam = camera(v["camera"])
    im = photo(v["image"])
    if im.size != tuple(cam.size):
        raise ValueError("Photo size differs from camera")
    p = anchors(spec)
    steer = spec["galleries"][view.split("/")[0]].get("steering", 0)
    # Supersample only the transparent annotations. Untouched pixels stay unchanged.
    scale = 3
    layer = Image.new("RGBA", (im.width * scale, im.height * scale))
    d = ImageDraw.Draw(layer)
    point = "#f6f5e9"
    model = "#36ebdc"
    test = "#ffac39"
    ink = "#0e151c"

    def up(uv):
        return tuple((np.asarray(uv) + 0.5) * scale - 0.5)

    def pin(uv, projected, held=False):
        u, v = up(uv)
        x, y = up(projected)
        stroke = test if held else point
        d.line((u, v, x, y), ink, width=3 * scale)
        d.line((u, v, x, y), stroke, width=scale + 1)
        r = 4 * scale
        d.ellipse(
            (u - r - 2, v - r - 2, u + r + 2, v + r + 2), outline=ink, width=3 * scale
        )
        d.ellipse((u - r, v - r, u + r, v + r), outline=stroke, width=2 * scale)
        r = 2 * scale
        d.ellipse((x - r - 1, y - r - 1, x + r + 1, y + r + 1), model, ink, width=2)

    outlines = set()
    picks = []
    for m in v.get("rims", []):
        w = m["wheel"]
        a = steer if w.startswith("front") else 0
        radius = m["radius"]
        offset = m.get("offset", 0)
        key = (w, radius, offset)
        if key not in outlines:
            arc = rim(p[w], radius, np.linspace(0, 360, 361), a, offset)
            line = [up(x) for x in cam.project(arc)]
            d.line(line, ink, scale * 3, joint="curve")
            d.line(line, model, scale + 1, joint="curve")
            outlines.add(key)
        if "theta" not in m:
            raise ValueError("Calibrate first to assign unknown rim angles")
        xyz = rim(p[w], radius, m["theta"], a, offset)
        picks.append((m["uv"], cam.project(xyz)))
    for pick in picks:
        pin(*pick)
    for group in ("marks", "holdout"):
        for key, uv in v.get(group, {}).items():
            pin(uv, cam.project(p[key]), group == "holdout")
    if legend and im.width >= 400:
        font = ImageFont.load_default(size=14 * scale)
        items = [("Projected", model), ("Fit picks", point), ("Held out", test)]
        x = 20 * scale
        d.rounded_rectangle(
            (10 * scale, 10 * scale, 331 * scale, 45 * scale),
            radius=7 * scale,
            fill=ink,
        )
        for text, color in items:
            d.ellipse((x, 23 * scale, x + 9 * scale, 32 * scale), fill=color)
            d.text(
                (x + 15 * scale, 27 * scale), text, fill=color, font=font, anchor="lm"
            )
            x += 107 * scale
    small = layer.resize(im.size, Image.Resampling.LANCZOS)
    im.paste(small, mask=small.getchannel("A"))
    return im
