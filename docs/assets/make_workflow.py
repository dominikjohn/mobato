#!/usr/bin/env python3
"""Draws the README's workflow graphic. Rerun after changing anything below.

One tile per processing step, raw frames to analysis, in the logo's colours.
Stdlib only. Writes a version for light backgrounds and one for dark.
"""

import math
import random
from pathlib import Path

HERE = Path(__file__).parent

TILE_W, TILE_H = 112, 84                    # glyph area of a step
GAP = 22                                    # between tiles, holds the arrow
TOP = 8
LABEL_Y = TOP + TILE_H + 22                 # first line of a step's name
LINE = 17
WIDTH = 7 * TILE_W + 6 * GAP + 4
HEIGHT = LABEL_Y + LINE + 10

NAVY_INNER, NAVY_OUTER = "#15406A", "#0A1D33"
FRINGE = "#9BE7F2"
ACCENT = "#F3B45B"
INK = {"light": "#0A1D33", "dark": "#E8F5F8"}
FONT = "Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif"

STEPS = (   # name, one line per entry; brackets mark an optional step
    ("Load data",),
    ("Reference", "correction"),
    ("Signal", "retrieval"),
    ("(Stitching)",),
    ("Phase", "integration"),
    ("Reconstruction",),
    ("Analysis",),
)


def speckle(x0, y0, w, h, n, r=(1.6, 3.2), seed=1, shift=None):
    """Random dots in a box; `shift(x, y)` displaces each one."""
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        x, y = x0 + rnd.uniform(3, w - 3), y0 + rnd.uniform(3, h - 3)
        if shift:
            x, y = shift(x, y)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rnd.uniform(*r):.1f}"/>')
    return f'<g fill="{FRINGE}">{"".join(out)}</g>'


def frame(x, y, w, h, extra="", fill=NAVY_OUTER):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="3" '
            f'fill="{fill}" stroke="{FRINGE}" stroke-opacity="0.5" stroke-width="1"/>{extra}')


def glyph_load(cx, cy):
    """A stack of raw frames, one per modulator position."""
    w, h = 54, 42
    out = ""
    for i in range(3):
        x, y = cx - w / 2 - 12 + 12 * i, cy - h / 2 + 10 - 10 * i
        out += frame(x, y, w, h)
    out += speckle(cx - w / 2 + 12, cy - h / 2 - 10, w, h, 26, seed=2)
    return out


def glyph_flatfield(cx, cy):
    """Sample frame divided by its reference: the same pattern, displaced
    where the sample refracts."""
    w = h = 38
    sr = 10
    out = ""
    for i, sample in enumerate((True, False)):
        x0 = cx - w - 7 + i * (w + 14)
        fx, fy = x0 + w / 2, cy

        def push(x, y, fx=fx, fy=fy):
            dx, dy = x - fx, y - fy
            d = math.hypot(dx, dy) or 1
            k = 3.5 * math.exp(-((d - sr) / 6) ** 2)
            return x + dx / d * k, y + dy / d * k

        out += frame(x0, cy - h / 2, w, h)
        out += speckle(x0, cy - h / 2, w, h, 22, r=(1.3, 2.6), seed=3,
                       shift=push if sample else None)
        if sample:
            out += f'<circle cx="{fx}" cy="{fy}" r="{sr}" fill="{ACCENT}"/>'
    out += (f'<g fill="{ACCENT}"><rect x="{cx - 4.5}" y="{cy - 1}" width="9" height="2" rx="1"/>'
            f'<circle cx="{cx}" cy="{cy - 4.5}" r="1.5"/><circle cx="{cx}" cy="{cy + 4.5}" r="1.5"/></g>')
    return out


def glyph_retrieve(cx, cy):
    """Four signal maps: dx, dy, transmission, dark-field."""
    s, g = 32, 5
    out = ""
    names = ("dx", "dy", "T", "df")
    for i, name in enumerate(names):
        x = cx - s - g / 2 + (i % 2) * (s + g)
        y = cy - s - g / 2 + (i // 2) * (s + g)
        ox, oy = x + s / 2 + 3, y + s / 2 + 3
        out += frame(x, y, s, s)
        if name in ("dx", "dy"):
            gid = f"wf-{name}"
            out += (f'<circle cx="{ox}" cy="{oy}" r="9" fill="url(#{gid})"/>')
        elif name == "T":
            out += f'<circle cx="{ox}" cy="{oy}" r="9" fill="{FRINGE}" opacity="0.45"/>'
        else:
            out += f'<circle cx="{ox}" cy="{oy}" r="8" fill="{FRINGE}" filter="url(#wf-soft)"/>'
        out += (f'<text x="{x + 3}" y="{y + 9}" fill="{FRINGE}" font-family="{FONT}" '
                f'font-size="7.5" opacity="0.8">{name}</text>')
    return out


def glyph_stitch(cx, cy):
    """Two half-field projections joined into one twice as wide."""
    w, h = 36, 44
    out = ""
    for i, side in enumerate((-1, 1)):
        x = cx - w - 3 + i * (w + 6)
        out += frame(x, cy - h / 2, w, h)
        ex = x + (w if side < 0 else 0)
        out += (f'<path d="M{ex} {cy - 12}A12 12 0 0 {0 if side < 0 else 1} {ex} {cy + 12}Z" '
                f'fill="{FRINGE}" opacity="0.7"/>')
    out += (f'<path d="M{cx - 9} {cy + h / 2 + 7}H{cx + 9}" stroke="{ACCENT}" stroke-width="2"/>'
            f'<path d="M{cx + 5} {cy + h / 2 + 3}L{cx + 9} {cy + h / 2 + 7}L{cx + 5} {cy + h / 2 + 11}" '
            f'fill="none" stroke="{ACCENT}" stroke-width="2"/>')
    return out


def glyph_integrate(cx, cy):
    """The phase: a smooth map from the two gradients."""
    w, h = 76, 56
    return (frame(cx - w / 2, cy - h / 2, w, h)
            + f'<circle cx="{cx}" cy="{cy}" r="20" fill="url(#wf-phase)"/>')


def glyph_reconstruct(cx, cy):
    """A reconstructed slice."""
    r = 26
    blobs = ((-9, -6, 6), (8, -9, 4), (6, 8, 7), (-8, 10, 3))
    return (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{NAVY_OUTER}" stroke="{FRINGE}" stroke-opacity="0.5"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{r - 6}" fill="{FRINGE}" opacity="0.35"/>'
            + "".join(f'<circle cx="{cx + x}" cy="{cy + y}" r="{q}" fill="{FRINGE}"/>' for x, y, q in blobs)
            + f'<circle cx="{cx + 8}" cy="{cy - 9}" r="2" fill="{ACCENT}"/>')


def glyph_analysis(cx, cy):
    """A grey-value histogram with a threshold: two phases told apart."""
    heights = (4, 9, 18, 28, 22, 11, 6, 8, 15, 24, 17, 7, 3)
    bw = 5
    x0, base = cx - len(heights) * bw / 2, cy + 20
    out = "".join(f'<rect x="{x0 + i * bw:.1f}" y="{base - v * 1.3:.1f}" width="{bw - 1}" '
                  f'height="{v * 1.3:.1f}" fill="{FRINGE}" opacity="0.85"/>'
                  for i, v in enumerate(heights))
    tx = x0 + 6.6 * bw
    out += (f'<path d="M{x0 - 4} {base + 1}H{x0 + len(heights) * bw + 3}" stroke="{FRINGE}" '
            f'stroke-opacity="0.5" stroke-width="1"/>'
            f'<path d="M{tx:.1f} {cy - 24}V{base + 3}" stroke="{ACCENT}" stroke-width="2" '
            f'stroke-dasharray="3 2"/>')
    return out


GLYPHS = (glyph_load, glyph_flatfield, glyph_retrieve, glyph_stitch,
          glyph_integrate, glyph_reconstruct, glyph_analysis)


def draw(theme: str) -> str:
    ink = INK[theme]
    defs = f"""
  <radialGradient id="wf-bg" cx="45%" cy="40%" r="75%">
    <stop offset="0" stop-color="{NAVY_INNER}"/><stop offset="1" stop-color="{NAVY_OUTER}"/>
  </radialGradient>
  <linearGradient id="wf-dx"><stop offset="0" stop-color="{FRINGE}"/><stop offset="1" stop-color="{FRINGE}" stop-opacity="0.05"/></linearGradient>
  <linearGradient id="wf-dy" x2="0" y2="1"><stop offset="0" stop-color="{FRINGE}"/><stop offset="1" stop-color="{FRINGE}" stop-opacity="0.05"/></linearGradient>
  <radialGradient id="wf-phase"><stop offset="0" stop-color="{FRINGE}"/><stop offset="1" stop-color="{FRINGE}" stop-opacity="0.1"/></radialGradient>
  <filter id="wf-soft" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="3"/></filter>"""
    body = ""
    for i, (name, glyph) in enumerate(zip(STEPS, GLYPHS)):
        x = 2 + i * (TILE_W + GAP)
        cx, cy = x + TILE_W / 2, TOP + TILE_H / 2
        dash = (' stroke="#9BE7F2" stroke-opacity="0.6" stroke-dasharray="4 3"'
                if name[0].startswith("(") else "")
        y = LABEL_Y + (LINE / 2 if len(name) == 1 else 0)
        body += (f'\n<rect x="{x}" y="{TOP}" width="{TILE_W}" height="{TILE_H}" rx="12" '
                 f'fill="url(#wf-bg)"{dash}/>' + glyph(cx, cy)
                 + "".join(f'<text x="{cx}" y="{y + k * LINE}" fill="{ink}" font-family="{FONT}" '
                           f'font-size="14" font-weight="700" text-anchor="middle">{line}</text>'
                           for k, line in enumerate(name)))
        if i < len(STEPS) - 1:
            ax = x + TILE_W + GAP / 2
            body += (f'<path d="M{ax - 4} {cy - 6}L{ax + 3} {cy}L{ax - 4} {cy + 6}" fill="none" '
                     f'stroke="{ACCENT}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
            f'width="{WIDTH}" height="{HEIGHT}" role="img" aria-label="mobato workflow: '
            + ", ".join(" ".join(n).lower() for n in STEPS) + f'">\n<defs>{defs}</defs>{body}\n</svg>\n')


if __name__ == "__main__":
    for theme in INK:
        (HERE / f"workflow-{theme}.svg").write_text(draw(theme))
    print("written to", HERE)
