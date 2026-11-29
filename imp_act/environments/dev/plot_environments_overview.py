"""Plot the overview of the IMP-act environments as two SVGs for the README.

``figures/environments_overview.svg`` shows the road network of every
registered map, sorted by the number of road segments.
``figures/environment_cards.svg`` shows four of the maps (Cologne-v1,
CologneBonnDusseldorf-v1, France and Spain) on top of OpenTopoMap tiles, with
their roads coloured by the initial traffic volume over capacity. The style
follows ``figures/Figure_1.svg``.

The basemap tiles are downloaded with contextily, so the script needs internet
access and the ``vis`` dependencies.

Example:
    python imp-act/imp_act/environments/dev/plot_environments_overview.py
"""

import base64
import io
import math
from pathlib import Path

import contextily as cx
from PIL import Image

import imp_act

PRESETS = Path(imp_act.__file__).parent / "environments" / "presets"
FIGURES = Path(__file__).resolve().parents[3] / "figures"

SERIF = "'Times New Roman', Times, 'Liberation Serif', 'Nimbus Roman', serif"
MONO = "'Courier New', Courier, 'Nimbus Mono PS', monospace"
INK = "#231f20"
GREY = "#8c8c8c"
BOX = "#999999"
TEAL_BG = "#edf3f2"  # pavement panel of Figure 1
PINK_BG = "#f7eeee"  # traffic panel of Figure 1
TRAFFIC = ["#fecf92", "#ed5a5f", "#8c2981"]  # fast -> slow, as in Figure 1
BASEMAP = cx.providers.OpenTopoMap
BASEMAP_WHITEN = 0.55  # blend of the tiles with white, so that the roads stand out
BASEMAP_MAX_ZOOM = 12  # highest zoom level requested from the tile server
ATTRIBUTION = (
    'Map data from <tspan font-weight="700">OpenStreetMap</tspan>, '
    'map style from <tspan font-weight="700">OpenTopoMap</tspan>'
)
LINE_WIDTHS = (1.6, 1.1)  # featured maps with at most / more than 300 segments

TOY = "ToyExample-v2"
REGIONS = ["Cologne-v1", "CologneBonnDusseldorf-v1"]
SHORT = {"Cologne-v1": "Cologne", "CologneBonnDusseldorf-v1": "CBD", TOY: "Toy"}
FEATURED = ["Cologne-v1", "CologneBonnDusseldorf-v1", "FR", "ES"]


# ---------------------------------------------------------------- data
def load_environment(name):
    """Graph, traffic and budget data of the base preset of a map."""
    env = imp_act.make(name)
    g = env.graph
    links, volume = {}, {}
    for e in g.es:
        capacity = min(s.capacity for s in e["road_edge"].segments)
        ratio = e["volume"] / capacity if capacity else 0.0
        key = tuple(sorted((e.source, e.target)))
        volume[key] = max(volume.get(key, 0.0), ratio)
        links[key] = True
    links = sorted(links)
    return {
        "nodes": g.vcount(),
        "segments": sum(len(e["road_edge"].segments) for e in g.es),
        "trips": len(env.trips),
        "pos": [(float(v["position_x"]), float(v["position_y"])) for v in g.vs],
        "links": links,
        "vol": [volume[k] for k in links],
        "budget": env.budget_amount,
        "renewal": env.budget_renewal_interval,
    }


# ---------------------------------------------------------------- geometry
def project(name, data):
    """Web Mercator in radians for geolocated maps, identity for the toy example."""
    if name == TOY:
        return [(x, -y) for x, y in data["pos"]]
    return [
        (math.radians(x), -math.log(math.tan(math.pi / 4 + math.radians(y) / 2)))
        for x, y in data["pos"]
    ]


def fit(pts, x, y, w, h):
    """Fit points into a box, keeping the aspect ratio; returns points and transform."""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    s = min(w / max(x1 - x0, 1e-9), h / max(y1 - y0, 1e-9))
    ox = x + (w - (x1 - x0) * s) / 2
    oy = y + (h - (y1 - y0) * s) / 2
    return [(ox + (px - x0) * s, oy + (py - y0) * s) for px, py in pts], (x0, y0, ox, oy, s)


# ---------------------------------------------------------------- svg helpers
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=13, color=INK, weight=400, anchor="start", style="normal", raw=False, family=SERIF):
    body = s if raw else esc(s)
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
        f'font-weight="{weight}" font-style="{style}" fill="{color}" text-anchor="{anchor}">{body}</text>'
    )


def box(x, y, w, h, fill="#ffffff", stroke=BOX, sw=0.8):
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}"/>'
    )


def panel(x, y, w, h, fill):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="14" fill="{fill}"/>'


def lerp_hex(a, b, t):
    a = [int(a[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(b[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(u + (v - u) * t):02x}" for u, v in zip(a, b))


def traffic_color(t):
    t = min(max(t, 0.0), 1.0)
    if t < 0.5:
        return lerp_hex(TRAFFIC[0], TRAFFIC[1], t * 2)
    return lerp_hex(TRAFFIC[1], TRAFFIC[2], t * 2 - 1)


def fmt_money(v):
    return f"{v / 1e9:g}B" if v >= 1e9 else f"{v / 1e6:g}M"


def network(name, data, x, y, w, h, lw=1.0, colored=False):
    """Road links of a map fitted into a box, in ink or coloured by traffic."""
    pts, tf = fit(project(name, data), x, y, w, h)
    out = []
    if colored:
        lo, hi = min(data["vol"]), max(data["vol"])
        rng = (hi - lo) or 1.0
        # draw the busiest links last, so that they stay on top
        for i in sorted(range(len(data["links"])), key=lambda i: data["vol"][i]):
            a, b = data["links"][i]
            out.append(
                f'<line x1="{pts[a][0]:.1f}" y1="{pts[a][1]:.1f}" x2="{pts[b][0]:.1f}" y2="{pts[b][1]:.1f}" '
                f'stroke="{traffic_color((data["vol"][i] - lo) / rng)}" stroke-width="{lw}" stroke-linecap="round"/>'
            )
    else:
        d = "".join(
            f"M{pts[a][0]:.1f} {pts[a][1]:.1f}L{pts[b][0]:.1f} {pts[b][1]:.1f}" for a, b in data["links"]
        )
        out.append(f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="{lw}" stroke-linecap="round"/>')
    return out, tf


def basemap(ax, ay, aw, ah, tf):
    """Basemap tiles covering a map area, lightened and embedded as a JPEG."""
    R = 6378137.0
    x0, y0, ox, oy, s = tf
    w_m = ((ax - ox) / s + x0) * R
    e_m = ((ax + aw - ox) / s + x0) * R
    n_m = -((ay - oy) / s + y0) * R
    s_m = -((ay + ah - oy) / s + y0) * R
    # about two tile pixels per figure pixel
    zoom = min(int(math.ceil(math.log2(4 * math.pi * s / 256))), BASEMAP_MAX_ZOOM)
    img, (left, right, bottom, top) = cx.bounds2img(w_m, s_m, e_m, n_m, zoom=zoom, source=BASEMAP, ll=False)
    im = Image.fromarray(img[..., :3])
    H, W = img.shape[:2]
    crop = (
        round((w_m - left) / (right - left) * W),
        round((top - n_m) / (top - bottom) * H),
        round((e_m - left) / (right - left) * W),
        round((top - s_m) / (top - bottom) * H),
    )
    im = im.crop(crop).resize((int(aw * 2), int(ah * 2)), Image.LANCZOS)
    im = Image.blend(im, Image.new("RGB", im.size, "white"), BASEMAP_WHITEN)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return (
        f'<image x="{ax:.1f}" y="{ay:.1f}" width="{aw:.1f}" height="{ah:.1f}" preserveAspectRatio="none" '
        f'href="data:image/jpeg;base64,{b64}"/>'
    )


def scale_bar(data, s, x, y):
    """Scale bar in km at the mean latitude of the map; s is pixels per Mercator radian."""
    lats = [p[1] for p in data["pos"]]
    px_per_km = s * math.cos(math.radians((min(lats) + max(lats)) / 2)) / 6371.0
    km = next((k for k in (5, 10, 20, 50, 100, 200, 500) if k * px_per_km >= 40), 1000)
    L = km * px_per_km
    return [
        f'<path d="M{x:.1f} {y - 4:.1f}V{y:.1f}H{x + L:.1f}V{y - 4:.1f}" fill="none" stroke="{INK}" stroke-width="0.8"/>',
        text(x + L + 6, y + 1, f"{km} km", 12),
    ]


# ---------------------------------------------------------------- figure
def load_all():
    names = sorted(p.name for p in PRESETS.iterdir() if p.is_dir() and p.name != "common")
    return {name: load_environment(name) for name in names}


def write_svg(path, W, H, body, defs=""):
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H:.0f}" viewBox="0 0 {W} {H:.0f}">'
        f'<defs>{defs}</defs><rect width="100%" height="100%" fill="#ffffff"/>' + "\n".join(body) + "</svg>\n"
    )
    print(f"Saved {path} ({path.stat().st_size / 1024:.0f} KB)")


def plot_environments(data, path, W=1200, M=24):
    """All maps, sorted by the number of road segments, with the featured maps outlined."""
    svg = []
    featured = set(FEATURED)
    maps = sorted(data, key=lambda k: -data[k]["segments"])
    y0, ch, cols, gx0 = 16, 96, 13, 250
    h = 3 * ch + 22
    svg.append(panel(M, y0, W - 2 * M, h, TEAL_BG))
    tx = M + 22
    svg.append(text(tx, y0 + 150, str(len(maps)), 72, INK, 700))
    svg.append(text(tx + 2, y0 + 180, "Environments", 22, INK, 700))
    # key for the grey numbers under the thumbnails
    svg.append(text(tx + 2, y0 + 270, f'<tspan fill="{GREY}">[ ]</tspan> indicates the number of', 13, raw=True))
    svg.append(text(tx + 2, y0 + 286, "agents in the environment", 13))

    cw = (W - M - 12 - gx0) / cols
    rows = [maps[i : i + n] for i, n in ((0, 13), (13, 12), (25, len(maps) - 25))]
    for r, row in enumerate(rows):
        off = (cols - len(row)) * cw / 2
        for c, name in enumerate(row):
            cx0, cy0 = gx0 + off + c * cw, y0 + 22 + r * ch
            if name in featured:
                svg.append(box(cx0 + 3, cy0 - 5, cw - 6, 83, stroke=INK))
            lines, _ = network(name, data[name], cx0 + 10, cy0 + 2, cw - 20, 44, lw=0.7)
            svg += lines
            svg.append(text(cx0 + cw / 2, cy0 + 60, SHORT.get(name, name), 13, INK, 700, "middle"))
            svg.append(text(cx0 + cw / 2, cy0 + 72, f'[{data[name]["segments"]:,}]', 11, GREY, 400, "middle"))
    write_svg(path, W, y0 + h + 16, svg)


def plot_cards(data, path, W=1200, M=24):
    """The featured maps on a basemap, with their roads coloured by traffic."""
    svg = []
    y0, gap, cardh = 16, 14, 340
    cardw = (W - 2 * M - 2 * 18 - 3 * gap) / 4
    h = cardh + 58
    svg.append(panel(M, y0, W - 2 * M, h, PINK_BG))
    for i, key in enumerate(FEATURED):
        d = data[key]
        x, y = M + 18 + i * (cardw + gap), y0 + 18
        svg.append(box(x, y, cardw, cardh))
        svg.append(text(x + 14, y + 26, SHORT.get(key, key), 17, INK, 700))
        svg.append(text(x + 14, y + 44, key, 13, family=MONO))
        ax, ay, aw, ah = x + 14, y + 54, cardw - 28, 200
        lw = LINE_WIDTHS[0] if d["segments"] <= 300 else LINE_WIDTHS[1]
        lines, tf = network(key, d, ax + 10, ay + 8, aw - 20, ah - 16, lw=lw, colored=True)
        svg.append(basemap(ax, ay, aw, ah, tf))
        svg += lines
        svg.append(box(ax, ay, aw, ah, fill="none", sw=0.5))
        svg += scale_bar(d, tf[4], x + 14, y + 268)
        svg.append(
            f'<line x1="{x + 14:.1f}" y1="{y + 276}" x2="{x + cardw - 14:.1f}" y2="{y + 276}" '
            f'stroke="{BOX}" stroke-width="0.5"/>'
        )
        stats = [
            ("nodes", f'{d["nodes"]:,}'),
            ("segments", f'{d["segments"]:,}'),
            ("trips", f'{d["trips"]:,}'),
            (f'budget\nper {d["renewal"]} years', fmt_money(d["budget"])),
        ]
        sw = (cardw - 28) / 4
        for j, (label, value) in enumerate(stats):
            svg.append(text(x + 14 + j * sw, y + 299, value, 17, INK, 700))
            for k, line in enumerate(label.split("\n")):
                svg.append(text(x + 14 + j * sw, y + 315 + 14 * k, line, 12.5))

    # traffic legend on the left, basemap attribution on the right
    yL = y0 + 18 + cardh + 24
    lx = M + 18 + 104
    svg.append(text(lx - 44, yL + 4, "Traffic:", 13, INK, 700, "end"))
    svg.append(text(lx - 8, yL + 4, "Fast", 13, anchor="end"))
    svg.append(f'<rect x="{lx}" y="{yL - 4}" width="170" height="8" fill="url(#tr)"/>')
    svg.append(text(lx + 178, yL + 4, "Slow", 13))
    svg.append(text(W - M - 18, yL + 4, ATTRIBUTION, 12, anchor="end", raw=True))
    defs = (
        '<linearGradient id="tr" x1="0" x2="1">'
        + "".join(f'<stop offset="{o}" stop-color="{c}"/>' for o, c in zip((0, 0.5, 1), TRAFFIC))
        + "</linearGradient>"
    )
    write_svg(path, W, y0 + h + 16, svg, defs)


def main():
    data = load_all()
    plot_environments(data, FIGURES / "environments_overview.svg")
    plot_cards(data, FIGURES / "environment_cards.svg")


if __name__ == "__main__":
    main()
