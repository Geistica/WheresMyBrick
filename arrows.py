"""Finds the arrows printed in a manual.

There are two kinds:
- a thin line from a callout (a small box that shows how some pieces go together) to
  the place on the model where they belong: callout_tips()
- a red or green arrow from a loose piece to its place: coloured()

Newer PDFs hold them as separate pictures, older ones as lines and scanned ones only as
pixels, so they are looked for in the page's picture, which works for all of them.
All sizes are in pixels of a picture with K pixels per point.
"""

from __future__ import annotations

import cv2
import numpy as np

K = 3.0
UP, DOWN, LEFT, RIGHT = range(4)
STEP = ((0, -1), (0, 1), (-1, 0), (1, 0))


def _far(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


# ------------------------------------------------------------ from callouts

def _starts(lab: np.ndarray, box) -> list:
    """Thin lines that leave a callout: [((x, y), direction, colour, how much it stands out)]."""
    H, W = lab.shape[:2]
    x, y, w, h = box
    out, long, r = [], int(5 * K), int(3.2 * K)
    for side in range(4):
        for d in (int(2 * K), int(5 * K), int(8 * K)):        # some callouts have a thick frame
            if side == UP:
                a, b = y - d - long, y - d
            elif side == DOWN:
                a, b = y + h + d, y + h + d + long
            elif side == LEFT:
                a, b = x - d - long, x - d
            else:
                a, b = x + w + d, x + w + d + long
            if a <= 0 or b >= (H if side < 2 else W):
                continue
            strip = lab[a:b, x:x + w] if side < 2 else lab[y:y + h, a:b].transpose(1, 0, 2)
            n = strip.shape[1]
            if n < 30:
                continue
            across = np.median(strip, 0)
            steady = np.abs(strip - across).max(2).mean(0) < 9         # the same all along
            seen = []
            for i in range(r, n - r):
                left, right = across[i - r], across[i + r]
                if steady[i] and np.abs(left - right).max() <= 14:
                    differs = float(np.abs(across[i] - (left + right) / 2).max())
                    if differs > 22:
                        seen.append((differs, i))
            before = len(out)
            while seen:
                _, i = max(seen)
                near = [j for _, j in seen if abs(j - i) <= r]
                seen = [t for t in seen if abs(t[1] - i) > r]
                if max(near) - min(near) > 1.8 * r:
                    continue                                  # too thick for a line
                c, middle = int(round(np.mean(near))), (a + b) // 2
                beside = (across[max(0, c - r)] + across[min(n - 1, c + r)]) / 2
                out.append(((x + c, middle) if side < 2 else (middle, y + c), side, across[c],
                            float(np.abs(across[c] - beside).max())))
            if len(out) > before:
                break
    return out


def _run(m: np.ndarray, i: int):
    """(start, end) of the True values around i, or None. One pixel off is fine."""
    for j in (i, i - 1, i + 1):
        if 0 <= j < len(m) and m[j]:
            a = b = j
            while a > 0 and m[a - 1]:
                a -= 1
            while b < len(m) and m[b]:
                b += 1
            return a, b
    return None


def _walk(lab, start, side, col, contrast, depth=0, seen=None) -> list:
    """Follows a level or upright line pixel by pixel, also around corners and into its
    branches: [(tip, where the head begins)] of the arrow heads at its ends."""
    H, W = lab.shape[:2]
    (dx, dy), (x, y) = STEP[side], (int(v) for v in start)
    upright = dx == 0
    seen = [] if seen is None else seen
    tolerance, dark = min(34, 0.6 * contrast), col[0] < 70
    reach_max, side_step, aside = int(9 * K), int(5 * K), int(4 * K)

    def same(px):
        ok = np.abs(px - col).max(-1) < tolerance
        if dark:                    # a thin dark line looks lighter than its solid head
            ok |= (px[..., 0] < col[0]) & (np.abs(px[..., 1:] - 128).max(-1) < 12)
        return ok
    out, line, wide, head, missing, went = [], [], [], None, 0, 0
    while 0 <= x < W and 0 <= y < H and went < 500 * K:
        at = x if upright else y
        low = max(0, at - reach_max)
        run = _run(same(lab[y, low:x + reach_max + 1] if upright else lab[low:y + reach_max + 1, x]), at - low)
        usual = float(np.median(line)) if len(line) >= 5 else None
        if run is None:
            missing += 1
            if missing > 2:
                break
        else:
            missing = 0
            a, b = run[0] + low, run[1] + low
            if usual is None or b - a <= usual + max(2, 0.5 * usual):
                if head is not None:
                    if len(wide) >= 4 and max(wide) >= max(2.2 * usual, 3.2 * K):
                        break                                        # past the tip
                    head, wide = None, []
                line.append(b - a)
                c = (a + b - 1) // 2
                if went > 2 * K and usual is not None and abs(c - at) <= 1:       # stay in the middle
                    x, y = (c, y) if upright else (x, c)
            else:
                branch = False
                for sign, reach in ((-1, at - a), (1, b - 1 - at)):
                    if len(line) <= 6 or reach <= 5.2 * K:
                        continue
                    far, mid = at + sign * side_step, y if upright else x
                    top = max(0, mid - aside)
                    other = _run(same(lab[top:mid + aside + 1, far] if upright else lab[far, top:mid + aside + 1]), mid - top)
                    if other and other[1] - other[0] <= usual + 3:       # as thin as this line
                        branch = True
                        c = top + (other[0] + other[1] - 1) // 2
                        new = (far, c) if upright else (c, far)
                        if depth < 5 and all(_far(new, s) >= 3 * K for s in seen):
                            seen.append(new)
                            out += _walk(lab, new, (LEFT if sign < 0 else RIGHT) if upright else (UP if sign < 0 else DOWN),
                                         col, contrast, depth + 1, seen)
                if branch:
                    head, wide = None, []
                else:
                    wide.append(b - a)
        x, y, went = x + dx, y + dy, went + 1
        if head is None and wide:
            head = (x, y, went)                     # wide at once, then narrower and narrower
        if head and went - head[2] > 16 * K:
            break
    if head is None or len(line) < 4 * K:
        return out
    widths, usual = wide[:int(16 * K)], float(np.median(line))
    first = int(np.argmax(widths[:int(3.5 * K)]))
    widest, body = widths[first], widths[first:first + int(2.5 * K)]
    if not max(2.2 * usual, 3.2 * K) <= widest <= 15 * K or len(body) > 4 and body[-1] > widest - 1:
        return out                                  # not the shape of an arrow head
    end = next((i for i, w in enumerate(widths[first:]) if w <= 2), None)
    long = min(first + end if end is not None else went - head[2], int(1.6 * widest + 2), went - head[2])
    return out + [((head[0] + dx * long, head[1] + dy * long), (head[0] - dx * 3 * K, head[1] - dy * 3 * K))]


def _flood(lab, block, start, col, contrast) -> list:
    """The same for lines that aren't level or upright: everything of the line's colour
    that's connected to it, and the thick ends of that."""
    (sx, sy), r, (H, W) = start, int(230 * K), lab.shape[:2]
    x0, y0 = max(0, sx - r), max(0, sy - r)
    x1, y1 = min(W, sx + r), min(H, sy + r)
    m = (np.abs(lab[y0:y1, x0:x1] - col).max(2) < min(26, 0.55 * contrast)) & ~block[y0:y1, x0:x1]
    _, comp, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    near = comp[max(0, sy - y0 - 2):sy - y0 + 3, max(0, sx - x0 - 2):sx - x0 + 3]
    near = near[near > 0]
    if not len(near):
        return []
    c = int(np.bincount(near).argmax())
    if st[c][4] > 1500 * K * K:
        return []                                   # ran into the page or the model
    line = cv2.morphologyEx((comp == c).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    size = int(3 * K)
    thick = cv2.morphologyEx(line, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    out = []
    n, comp, st, _ = cv2.connectedComponentsWithStats(thick)
    for k in range(1, n):
        x, y, w, h, area = st[k]
        if max(w, h) > 18 * K:
            return []
        if area < 9.6 * K * K:
            continue
        X, Y = max(0, x - 12), max(0, y - 12)
        cut = np.s_[Y:y + h + 12, X:x + w + 12]
        blob = (comp[cut] == k).astype(np.uint8)
        ring = cv2.dilate(blob, np.ones((7, 7), np.uint8)) & (1 - blob) & line[cut]
        nr, _, rs, middle = cv2.connectedComponentsWithStats(ring)
        if nr < 2:
            continue
        enters = middle[1 + rs[1:, 4].argmax()]
        points = np.argwhere(cv2.dilate(blob, np.ones((5, 5), np.uint8)) & line[cut])[:, ::-1]
        tip = points[np.hypot(*(points - enters).T).argmax()]
        out.append(((int(tip[0]) + X + x0, int(tip[1]) + Y + y0), (float(enters[0]) + X + x0, float(enters[1]) + Y + y0)))
    return out


def callout_tips(img: np.ndarray, panels: list, callouts: list) -> list:
    """Where the arrows of each callout point: [[((x, y), (dx, dy)), ...], ...]: tip and
    direction (length 1). panels: all boxes on the page, callouts included, [x, y, w, h]."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    block = np.zeros(lab.shape[:2], bool)
    for x, y, w, h in panels:
        block[y:y + h, x:x + w] = True
    out = []
    for box in callouts:
        tips = []
        for start, side, col, contrast in _starts(lab, box):
            for tip, before in _walk(lab, start, side, col, contrast) or _flood(lab, block, start, col, contrast):
                if all(_far(tip, o) >= 6 * K for o, _ in tips):
                    d = np.subtract(tip, before).astype(float)
                    tips.append((tip, tuple(d / max(1e-6, float(np.hypot(*d))))))
        out.append(tips)
    return out


# ------------------------------------------------------------ from loose pieces

def coloured(img: np.ndarray) -> list:
    """Red and green arrows: [((x, y) of the tip, (x, y) where it starts)]."""
    b, g, r = (img[..., k].astype(np.int16) for k in range(3))
    out = []
    for m in ((r > 150) & (r - np.maximum(g, b) > 80), (g > 130) & (g - np.maximum(r, b) > 70)):
        n, comp, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        for c in range(1, n):
            x, y, w, h, area = st[c]
            long = float(np.hypot(w, h))
            if area < 25 or not 9 * K <= long <= 200 * K or area > 3.5 * K * long:
                continue
            points = np.argwhere(comp[y:y + h, x:x + w] == c)[:, ::-1].astype(np.float32)
            middle = points.mean(0)
            _, axes = np.linalg.eigh(np.cov((points - middle).T))
            along, across = (points - middle) @ axes[:, 1], (points - middle) @ axes[:, 0]
            t0, t1 = float(along.min()), float(along.max())
            # its width all along: thin, and a head at one end
            part = ((along - t0) / 2).astype(int)
            low, high = np.full(part.max() + 1, 1e9), np.full(part.max() + 1, -1e9)
            np.minimum.at(low, part, across)
            np.maximum.at(high, part, across)
            width = np.where(high > -1e8, high - low + 1, 0)
            widest, k = float(width.max()), int(width.argmax())
            # from its widest place a head gets narrower slowly to the tip, but at once to the shaft
            some = range(2, max(4, int(0.35 * widest)))
            at_end = sum(width[k + j] if k + j < len(width) else 0 for j in some) > sum(
                width[k - j] if k >= j else 0 for j in some)
            head, rest = (width[k:], width[:k][::-1]) if at_end else (width[:k + 1][::-1], width[k + 1:])
            rest = rest[max(2, int(0.2 * widest)):]
            if len(rest) < 1.5 * K or (width == 0).mean() > 0.1:
                continue
            shaft = float(np.median(rest))
            if shaft > 3 * K or not max(2.6 * K, 1.7 * shaft) <= widest <= 13 * K \
                    or not 0.5 * widest <= 2 * len(head) <= 14 * K \
                    or np.abs(rest - shaft).mean() > 0.25 * shaft + 1 \
                    or np.abs(head - widest * np.linspace(1, 0, len(head))).mean() > 0.2 * widest:
                continue
            tip, start = (t1, t0) if at_end else (t0, t1)
            aside = float(np.median(across[np.abs(along - tip) < 4]))
            p, q = middle + axes[:, 1] * tip + axes[:, 0] * aside, middle + axes[:, 1] * start
            out.append(((float(p[0] + x), float(p[1] + y)), (float(q[0] + x), float(q[1] + y))))
    return out
