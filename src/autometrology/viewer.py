import base64
import io
import json
from pathlib import Path

from .board import photo


def project_notice():
    # The generated page carries the license so it travels with the embedded JS.
    license_text = Path(__file__).with_name("NOTICE.txt").read_text()
    return "<!-- Created with autometrology by Juan Quenga\n" + license_text + "\n-->\n"


def compare(pairs, out):
    def uri(im):
        b = io.BytesIO()
        im.save(b, "PNG")
        return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

    html = """<!doctype html><meta charset=utf-8><title>Photo / render</title>
<style>body{background:#15202a;color:white;font:16px system-ui;margin:3vw}div{display:flex;position:relative}img{width:50%}.mix img{width:100%}.mix img+img{position:absolute;left:0;opacity:var(--a,.5)}</style>
<label><input type=checkbox onchange="document.body.classList.toggle('mix')"> Overlay</label>
<label>Render opacity <input type=range oninput="document.body.style.setProperty('--a',this.value/100)"></label>"""
    for i, (a, b) in enumerate(pairs):
        x, y = photo(a), photo(b)
        if x.size != y.size:
            raise ValueError("Comparison requires matching image sizes")
        html += f'<h2>View {i + 1}</h2><div><img alt="Photo" src="{uri(x)}"><img alt="Render" src="{uri(y)}"></div>'
    Path(out).write_text(
        html.replace("<!doctype html>", "<!doctype html>\n" + project_notice(), 1)
    )


def viewer(mesh, out, colors):
    js = Path(__file__).with_name("vendor").joinpath("three.min.js").read_text()

    notice = Path(__file__).with_name("vendor").joinpath("THREE-LICENSE").read_text()
    js = "/*" + notice + "*/\n" + js

    def encode(a):
        return base64.b64encode(a.tobytes()).decode()

    data = [
        encode(mesh.vertices.astype("<f4")),
        encode(mesh.vertex_normals.astype("<f4")),
        encode(mesh.faces.astype("<u4")),
        colors,
    ]
    template = (
        Path(__file__)
        .with_name("viewer.html")
        .read_text()
        .replace("<!doctype html>", "<!doctype html>\n" + project_notice(), 1)
    )
    Path(out).write_text(
        template.replace("/*THREE*/", js).replace(
            "/*DATA*/", json.dumps(data).replace("<", r"\u003c")
        )
    )
