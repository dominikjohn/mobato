#!/usr/bin/env python3
"""Draws the mobato logo. Rerun after changing anything below.

An isometric cube, one face per kind of modulator mobato handles: a
stochastic spinodal structure (top), a periodic grid (left) and random
speckle (right).

Needs numpy and matplotlib (spinodal contours). Writes the square mark and two
lockups with the wordmark, one for light backgrounds and one for dark.
"""

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent

SIZE = 512
CENTRE = SIZE / 2
EDGE = 228                                  # cube edge on screen, px
FACE = 400                                  # face side in pattern units
CORNER = 26                                 # rounding of the outline's corners, px
BLEED = 2                                   # face fill overlap, hides seams

GRID_N = 5                                  # square lattice of GRID_N^2 holes
GRID_HOLE_TO_GAP = 1.5                      # hole width / gap; the border equals the gap
SPECKLE_R = (24, 40)                        # dot radii
SPECKLE_SPACING = 20                        # least edge-to-edge distance
SPINODAL_PERIOD = 110                       # characteristic length
SPINODAL_LEVEL = 0.1                        # threshold in std; sets the filled fraction
SEED = 8

NAVY_TOP, NAVY_LEFT, NAVY_RIGHT = "#1E5585", "#123657", "#0A1D33"
FRINGE = "#9BE7F2"
INK_LIGHT, INK_DARK = "#0A1D33", "#E8F5F8"


def grid() -> str:
    """Square holes on a square lattice, as far from the face's edge as
    from each other."""
    gap = FACE / (GRID_N * GRID_HOLE_TO_GAP + GRID_N + 1)
    hole = gap * GRID_HOLE_TO_GAP
    return "".join(
        f'<rect x="{gap + i * (hole + gap):.1f}" y="{gap + j * (hole + gap):.1f}" '
        f'width="{hole:.1f}" height="{hole:.1f}"/>'
        for i in range(GRID_N) for j in range(GRID_N))


def speckle(rng) -> str:
    """Random dots of mixed size, none overlapping: a diffuser's speckle."""
    dots = []
    for _ in range(6000):
        x, y = rng.uniform(-20, FACE + 20, 2)
        r = rng.uniform(*SPECKLE_R)
        if all((x - u) ** 2 + (y - v) ** 2 > (r + q + SPECKLE_SPACING) ** 2
               for u, v, q in dots):
            dots.append((x, y, r))
    return "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/>' for x, y, r in dots)


def spinodal(rng) -> str:
    """Band-passed noise, thresholded: a bicontinuous, worm-like structure
    with one characteristic length, as from spinodal decomposition."""
    step, pad = 2, 20
    n = (FACE + 2 * pad) // step
    k = np.fft.fftfreq(n, d=step)
    kk = np.hypot(*np.meshgrid(k, k, indexing="ij"))
    k0 = 1 / SPINODAL_PERIOD
    band = np.exp(-((kk - k0) / (0.22 * k0)) ** 2)
    field = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * band).real
    field /= field.std()
    c = np.arange(n) * step - pad
    X, Y = np.meshgrid(c, c)
    fig, ax = plt.subplots()
    cs = ax.contourf(X, Y, field, levels=[SPINODAL_LEVEL, 100])
    d = []
    for path in cs.get_paths():
        for poly in path.to_polygons():
            if len(poly) > 3:
                poly = poly[::2] if len(poly) > 40 else poly
                d.append("M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in poly) + "Z")
    plt.close(fig)
    return f'<path fill-rule="evenodd" d="{"".join(d)}"/>'


def outline() -> str:
    """Path of the cube's hexagonal silhouette with rounded corners."""
    c = math.cos(math.radians(30))
    pts = [(CENTRE + EDGE * c * math.cos(math.radians(a)) / c,
            CENTRE + EDGE * math.sin(math.radians(a)))
           for a in (-90, -30, 30, 90, 150, 210)]
    d = []
    for i, (x, y) in enumerate(pts):
        (px, py), (nx, ny) = pts[i - 1], pts[(i + 1) % 6]
        t = CORNER / EDGE
        a = (x + (px - x) * t, y + (py - y) * t)
        b = (x + (nx - x) * t, y + (ny - y) * t)
        d.append(f"{'M' if i == 0 else 'L'}{a[0]:.1f} {a[1]:.1f}"
                 f"Q{x:.1f} {y:.1f} {b[0]:.1f} {b[1]:.1f}")
    return "".join(d) + "Z"


def mark(prefix: str = "m") -> tuple[str, str]:
    """The cube, as (defs, body), with ids namespaced by `prefix`.

    Each face is the square [0, FACE]^2 mapped by an affine transform onto
    one rhombus of the isometric hexagon.
    """
    rng = np.random.default_rng(SEED)
    k, c, s = EDGE / FACE, math.cos(math.radians(30)), 0.5
    cx, cy = CENTRE, CENTRE
    faces = (   # (a, b, c, d, e, f) of an SVG matrix, fill, pattern
        ((k * c, k * s, -k * c, k * s, cx, cy - EDGE), NAVY_TOP, spinodal(rng)),
        ((k * c, k * s, 0, k, cx - EDGE * c, cy - EDGE * s), NAVY_LEFT, grid()),
        ((k * c, -k * s, 0, k, cx, cy), NAVY_RIGHT, speckle(rng)),
    )
    defs = (f'<clipPath id="{prefix}-face"><rect width="{FACE}" height="{FACE}"/></clipPath>'
            f'<clipPath id="{prefix}-cube"><path d="{outline()}"/></clipPath>')
    body = f'<g clip-path="url(#{prefix}-cube)">' + "".join(
        f'\n  <g transform="matrix({" ".join(f"{v:.4f}" for v in m)})">'
        f'<rect x="-{BLEED}" y="-{BLEED}" width="{FACE + 2 * BLEED}" '
        f'height="{FACE + 2 * BLEED}" fill="{fill}"/>'
        f'<g clip-path="url(#{prefix}-face)" fill="{FRINGE}">{pattern}</g></g>'
        for m, fill, pattern in faces) + "</g>"
    return defs, body


def write_mark() -> None:
    defs, body = mark()
    (HERE / "mobato-mark.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE} {SIZE}" '
        f'width="{SIZE}" height="{SIZE}" role="img" aria-label="mobato">'
        f"<defs>{defs}</defs>{body}\n</svg>\n")


def write_lockup(name: str, ink: str) -> None:
    """Mark and wordmark side by side, for the top of the README."""
    defs, body = mark()
    height, scale = 160, 160 / SIZE
    width = 590
    (HERE / name).write_text(f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="mobato">
<defs>{defs}</defs>
<g transform="scale({scale:.6f})">{body}
</g>
<text x="176" y="109" fill="{ink}" font-family="Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif"
      font-size="104" font-weight="700" letter-spacing="-2">mobato</text>
</svg>
""")


if __name__ == "__main__":
    write_mark()
    write_lockup("mobato-logo-light.svg", INK_LIGHT)
    write_lockup("mobato-logo-dark.svg", INK_DARK)
    print("written to", HERE)
