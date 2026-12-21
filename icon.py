"""The app icon: a yellow 3D brick and a magnifying glass on a blue tile.

Drawn in code (big, then scaled down) so it is sharp at every size.

    python icon.py              # writes docs/icon.png (512 px) for a quick look
"""

from __future__ import annotations

import math

from PIL import Image, ImageDraw, ImageFilter

YELLOW_TOP = (255, 214, 10)
YELLOW_LEFT = (242, 176, 0)
YELLOW_RIGHT = (214, 140, 0)
YELLOW_EDGE = (150, 95, 0)
TILE_TOP = (40, 120, 235)
TILE_BOTTOM = (12, 58, 150)


def _iso(x, y, z, s, ox, oy):
    """Isometric projection of brick units to pixels."""
    c, k = math.cos(math.radians(30)), math.sin(math.radians(30))
    return ox + (x - y) * c * s, oy + (x + y) * k * s - z * s


def _tile(W):
    """Rounded square with a top-to-bottom gradient and a soft top highlight."""
    grad = Image.new("RGBA", (1, W))
    for yy in range(W):
        t = yy / (W - 1)
        grad.putpixel((0, yy), tuple(int(a + (b - a) * t) for a, b in zip(TILE_TOP, TILE_BOTTOM)) + (255,))
    grad = grad.resize((W, W))
    mask = Image.new("L", (W, W), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, W - 1, W - 1), radius=W * 0.22, fill=255)
    tile = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    tile.paste(grad, (0, 0), mask)
    shine = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    ImageDraw.Draw(shine).ellipse((-W * 0.3, -W * 0.75, W * 1.3, W * 0.42), fill=(255, 255, 255, 34))
    tile.alpha_composite(Image.composite(shine, Image.new("RGBA", (W, W)), mask))
    return tile, mask


def _brick(d, s, ox, oy, studs=True):
    """A 2x2 brick, studs on top. Unit = one stud pitch."""
    W, D, H = 2.0, 2.0, 1.2
    P = lambda x, y, z: _iso(x, y, z, s, ox, oy)
    lw = max(1, round(s * 0.035))
    # left face (y = D), right face (x = W), top (z = H)
    left = [P(0, D, 0), P(W, D, 0), P(W, D, H), P(0, D, H)]
    right = [P(W, 0, 0), P(W, D, 0), P(W, D, H), P(W, 0, H)]
    top = [P(0, 0, H), P(W, 0, H), P(W, D, H), P(0, D, H)]
    d.polygon(left, fill=YELLOW_LEFT, outline=YELLOW_EDGE, width=lw)
    d.polygon(right, fill=YELLOW_RIGHT, outline=YELLOW_EDGE, width=lw)
    d.polygon(top, fill=YELLOW_TOP, outline=YELLOW_EDGE, width=lw)
    if not studs:
        return
    r, h = 0.30, 0.22
    for cx, cy in sorted([(0.5, 0.5), (1.5, 0.5), (0.5, 1.5), (1.5, 1.5)], key=lambda p: p[0] + p[1]):
        # stud = side band (two ellipses joined) + top ellipse
        def ell(z):
            pts = [P(cx + r * math.cos(a), cy + r * math.sin(a), z) for a in
                   [i * 2 * math.pi / 48 for i in range(48)]]
            return pts
        lo, hi = ell(H), ell(H + h)
        xs = [p[0] for p in lo]
        x0, x1 = min(xs), max(xs)
        ylo = sum(p[1] for p in lo) / len(lo)
        yhi = sum(p[1] for p in hi) / len(hi)
        rx = (x1 - x0) / 2
        ry = (max(p[1] for p in lo) - min(p[1] for p in lo)) / 2
        cxp = (x0 + x1) / 2
        d.ellipse((cxp - rx, ylo - ry, cxp + rx, ylo + ry), fill=YELLOW_RIGHT, outline=YELLOW_EDGE, width=lw)
        d.rectangle((cxp - rx, yhi, cxp + rx, ylo), fill=YELLOW_LEFT)
        d.line((cxp - rx, yhi, cxp - rx, ylo), fill=YELLOW_EDGE, width=lw)
        d.line((cxp + rx, yhi, cxp + rx, ylo), fill=YELLOW_EDGE, width=lw)
        d.ellipse((cxp - rx, yhi - ry, cxp + rx, yhi + ry), fill=YELLOW_TOP, outline=YELLOW_EDGE, width=lw)
        # small highlight on the stud top
        d.ellipse((cxp - rx * 0.55, yhi - ry * 0.55, cxp - rx * 0.05, yhi - ry * 0.05), fill=(255, 238, 140))


def _magnifier(img, W, cx, cy, R, bold=False):
    """Glass with a white ring and a dark handle pointing to the bottom right."""
    d = ImageDraw.Draw(img)
    ang = math.radians(45)
    ring = R * (0.30 if bold else 0.20)
    hx0, hy0 = cx + math.cos(ang) * (R + ring * 0.2), cy + math.sin(ang) * (R + ring * 0.2)
    hx1, hy1 = cx + math.cos(ang) * R * 2.05, cy + math.sin(ang) * R * 2.05
    hw = R * 0.40
    # handle (dark, rounded)
    d.line((hx0, hy0, hx1, hy1), fill=(32, 36, 48), width=int(hw))
    d.ellipse((hx1 - hw / 2, hy1 - hw / 2, hx1 + hw / 2, hy1 + hw / 2), fill=(32, 36, 48))
    # glass: shows what's behind it, magnified
    zoom = 1.7
    r0 = R / zoom
    box = tuple(int(v) for v in (cx - r0, cy - r0, cx + r0, cy + r0))
    lens = img.crop(box).resize((int(2 * R), int(2 * R)), Image.LANCZOS)
    m = Image.new("L", lens.size, 0)
    ImageDraw.Draw(m).ellipse((0, 0, lens.size[0] - 1, lens.size[1] - 1), fill=255)
    under = Image.new("RGBA", lens.size, (225, 240, 255, 255))   # glass is never see-through to nothing
    under.alpha_composite(lens)
    img.paste(under, (int(cx - R), int(cy - R)), m)
    glass = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glass)
    gd.ellipse((cx - R, cy - R, cx + R, cy + R), fill=(200, 230, 255, 40))
    gd.ellipse((cx - R * 0.66, cy - R * 0.74, cx - R * 0.02, cy - R * 0.30), fill=(255, 255, 255, 110))
    img.alpha_composite(glass)
    # ring
    d.ellipse((cx - R - ring / 2, cy - R - ring / 2, cx + R + ring / 2, cy + R + ring / 2),
              outline=(245, 247, 250), width=int(ring))
    d.ellipse((cx - R - ring, cy - R - ring, cx + R + ring, cy + R + ring),
              outline=(32, 36, 48), width=max(1, int(ring * (0.45 if bold else 0.28))))


def icon_image(size: int, tile: bool = True) -> Image.Image:
    """The icon at `size` px. tile=False gives only the brick and glass (for logos on a background)."""
    ss = 8 if size <= 64 else 4
    W = size * ss
    img = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    mask = None
    if tile:
        bg, mask = _tile(W)
        img.alpha_composite(bg)
    small = size <= 24
    # brick: centred a bit up and left, leaving room for the glass
    s = W * (0.19 if tile else 0.215)
    ox, oy = W * 0.44, W * (0.40 if tile else 0.33)
    shadow = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.ellipse((ox - s * 1.75, oy + s * 1.62, ox + s * 1.75, oy + s * 2.25), fill=(0, 20, 60, 70 if tile else 40))
    img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(W * 0.03)))
    _brick(ImageDraw.Draw(img), s, ox, oy, studs=True)
    if not small:
        _magnifier(img, W, W * 0.67, W * 0.65, W * (0.165 if tile else 0.18))
    else:  # at 16-24 px only a big, bold glass stays readable
        _magnifier(img, W, W * 0.66, W * 0.64, W * 0.21, bold=True)
    if mask is not None:   # keep everything inside the rounded tile
        a = img.getchannel("A")
        img.putalpha(Image.composite(a, Image.new("L", (W, W), 0), mask))
    return img.resize((size, size), Image.LANCZOS)


def save_ico(path: str):
    sizes = [16, 20, 24, 32, 40, 48, 64, 96, 128, 256]
    imgs = [icon_image(s) for s in sizes]
    imgs[-1].save(path, sizes=[(s, s) for s in sizes], append_images=imgs[:-1])


if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "docs"), exist_ok=True)
    icon_image(512).save(os.path.join(here, "docs", "icon.png"))
    print("wrote docs/icon.png")
