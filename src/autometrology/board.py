from PIL import Image, ImageDraw, ImageFont, ImageOps


def photo(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def source_pixel(xy, box, zoom):
    return tuple(o + (x + 0.5) / zoom - 0.5 for o, x in zip(box, xy))


def plate(im, box=None, zoom=1, step=100):
    if zoom <= 0 or step <= 0:
        raise ValueError("Positive zoom and step required")
    l, t, r, b = box or (0, 0, *im.size)
    out = im.crop((l, t, r, b)).resize(
        ((r - l) * zoom, (b - t) * zoom), Image.Resampling.BICUBIC
    )
    draw = ImageDraw.Draw(out, "RGBA")
    for start, end, horizontal in [(l, r, False), (t, b, True)]:
        for n in range(start + (-start) % step, end, step):
            x = round((n - start + 0.5) * zoom - 0.5)
            draw.line(
                (0, x, out.width, x) if horizontal else (x, 0, x, out.height),
                (0, 255, 255, 115),
            )
            draw.text(
                (2, x + 1) if horizontal else (x + 2, 1),
                str(n),
                fill="white",
                stroke_width=1,
                stroke_fill="black",
                font=ImageFont.load_default(size=13),
            )
    return out


def board(paths, columns=2, **kwargs):
    plates = [plate(photo(p), **kwargs) for p in paths]
    w = max(p.width for p in plates)
    h = max(p.height for p in plates) + 24
    columns = min(columns, len(paths))
    out = Image.new(
        "RGB", (columns * w, ((len(paths) + columns - 1) // columns) * h), "#1a2430"
    )
    for i, p in enumerate(plates):
        x = i % columns * w
        y = i // columns * h
        ImageDraw.Draw(out).text((x + 5, y + 5), str(paths[i]), fill="white")
        out.paste(p, (x, y + 24))
    return out
