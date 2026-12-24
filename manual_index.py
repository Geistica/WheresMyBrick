"""Whole-manual index: every parts-box entry, matched to the parts list.

LEGO manuals (roughly 2005 onwards) have, as text in the PDF:
  * an "Nx" count label under every part in each step's parts box, and
  * a parts list at the end with an "Nx" label and an element ID under each part.

So instead of hunting for one picture on every page, we:
  1. cut out the part above every "Nx" label in the manual (extract_entries),
  2. compare each step entry with every parts list entry and assign it to the
     most similar one (match_all),
  3. use the parts list quantities to fix uncertain assignments (assign).
The result is saved, so after building it once every search is instant.
"""

from __future__ import annotations

import os
import pickle
import re
import tempfile
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import pymupdf

import finder
import page_text

IDX_DPI = 144                 # manuals are 72 dpi images: 2x is plenty
COUNT_RE = finder.COUNT_RE
ID_RE = finder.ID_RE


@dataclass
class Entry:
    book: int                      # index into the list of PDFs
    page: int                      # page index in that PDF
    count: int                     # the "Nx" label
    box: tuple                     # part bounding box, PDF points (x0, y0, x1, y1)
    label: tuple                   # label box, PDF points
    image: np.ndarray = field(repr=False, default=None)   # BGR crop at IDX_DPI
    mask: np.ndarray = field(repr=False, default=None)    # uint8 0/255
    element_id: Optional[str] = None                      # parts list entries only
    badge: object = field(repr=False, default=None)       # length badge (axles): the number
                                                          # as text, or its picture (np.ndarray)
    times: int = 1                 # built this many times ("2x" on a sub-model); count includes it


def _words_mask(shape, words, k, pad=1):
    m = np.zeros(shape[:2], np.uint8)
    for w in words:
        x0, y0, x1, y1 = (int(w[0] * k) - pad, int(w[1] * k) - pad,
                          int(np.ceil(w[2] * k)) + pad, int(np.ceil(w[3] * k)) + pad)
        m[max(y0, 0):y1, max(x0, 0):x1] = 255
    return m


BADGE_SIZE = (20, 14)          # (h, w) of a normalised badge number


def _badge_candidates(win: np.ndarray, k: float):
    """Length badges in an image window: (centre x, centre y, digit mask) for each.

    Older manuals print a cyan number in a white circle, as part of the picture.
    (Newer ones write the number as text on a black circle: see text_badges.)"""
    b, g, r = win[..., 0], win[..., 1], win[..., 2]
    out = []
    # style 1: cyan digits on white
    cyan = ((g - r > 70) & (b - r > 90) & (b > 150) & (g > 110)).astype(np.uint8)
    white = ((b > 215) & (g > 215) & (r > 215)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cyan, connectivity=8)
    if n > 1:                    # a blue page isn't a number, but would get into its picture
        cyan = cyan * (np.maximum(stats[:, 2], stats[:, 3]) <= 9 * k)[lab].astype(np.uint8)
    for c in range(1, n):
        x, y, cw, ch, area = stats[c]
        if not (0.6 * k <= ch <= 9 * k and area >= 4):
            continue
        pad = int(3 * k)
        ring = white[max(y - pad, 0):y + ch + pad, max(x - pad, 0):x + cw + pad]
        if ring.size == 0 or ring.mean() < 0.35:      # the number sits in a white disc
            continue
        r_ = int(max(cw, ch) * 1.2) + 2               # two-digit numbers are two blobs
        X0, Y0 = max(x + cw // 2 - r_, 0), max(y + ch // 2 - r_, 0)
        out.append((x + cw / 2, y + ch / 2, cyan[Y0:y + ch // 2 + r_, X0:x + cw // 2 + r_]))
    return out


def find_badge(img: np.ndarray, box, k: float):
    """The length badge of an axle or tube, at the part's top right.

    LEGO prints the length as a picture, so instead of reading it, badges are
    compared with each other (same number = same picture).
    Returns (normalised number shape, (x, y) centre in px, distance) or None."""
    H, W = img.shape[:2]
    x0, y0 = int(max((box[2] - 25) * k, 0)), int(max((box[1] - 28) * k, 0))
    x1, y1 = int(min((box[2] + 28) * k, W)), int(min((box[3] + 4) * k, H))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    best = None
    for cx, cy, digits in _badge_candidates(img[y0:y1, x0:x1].astype(np.int16), k):
        cx, cy = x0 + cx, y0 + cy
        if cx < (box[0] + box[2]) / 2 * k:
            continue                     # a badge belongs to the part on its left
        d = abs(cx - box[2] * k) + abs(cy - box[1] * k)
        if best is None or d < best[0]:
            best = (d, (cx, cy), digits)
    if best is None:
        return None
    dist, centre, digits = best
    ys, xs = np.nonzero(digits)
    if len(xs) < 4:
        return None
    d = digits[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    bh, bw = BADGE_SIZE
    scale = min(bh / d.shape[0], bw / d.shape[1])
    d = cv2.resize(d, (max(1, round(d.shape[1] * scale)), max(1, round(d.shape[0] * scale))),
                   interpolation=cv2.INTER_AREA)
    out = np.zeros(BADGE_SIZE, np.float32)
    oy, ox = (bh - d.shape[0]) // 2, (bw - d.shape[1]) // 2
    out[oy:oy + d.shape[0], ox:ox + d.shape[1]] = d
    return cv2.GaussianBlur(out, (0, 0), 0.7), centre, dist


def text_badges(img: np.ndarray, words, k: float) -> list:
    """Newer manuals: the badge number is text on a black disc.
    Returns [(number, (x, y) centre in px)]."""
    H, W = img.shape[:2]
    out = []
    for w in words:
        t = w[4]
        if not re.fullmatch(r"\d{1,2}", t):
            continue
        h = w[3] - w[1]
        if not 3 <= h <= 12:                       # step numbers are much bigger
            continue
        cx, cy = (w[0] + w[2]) / 2 * k, (w[1] + w[3]) / 2 * k
        r = h * 0.42 * k                           # inside the disc, around the number
        X0, Y0 = int(max(cx - r, 0)), int(max(cy - r, 0))
        X1, Y1 = int(min(cx + r, W)), int(min(cy + r, H))
        patch = img[Y0:Y1, X0:X1]
        if patch.size == 0:
            continue
        dark = (patch.max(axis=2) < 80).mean()
        if dark >= 0.45:                           # on a black disc
            out.append((t, (cx, cy)))
    return out


def _badge_areas(img: np.ndarray, centres, k: float) -> np.ndarray:
    """Mask of the discs and squares the length numbers are printed on. A badge can
    sit so close to its part that both would be cut out as one piece."""
    H, W = img.shape[:2]
    out = np.zeros((H, W), np.uint8)
    r = int(12 * k)
    for cx, cy in centres:
        x0, y0 = max(int(cx) - r, 0), max(int(cy) - r, 0)
        win = img[y0:int(cy) + r, x0:int(cx) + r]
        if min(win.shape[:2]) < r:
            continue
        for flat in (win.min(axis=2) > 215, win.max(axis=2) < 80):       # white or black
            flat = flat.astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
            best = None
            for c in range(1, n):
                x, y, w, h, a = st[c]
                if x <= cx - x0 <= x + w and y <= cy - y0 <= y + h and 4 * k < min(w, h) \
                        and max(w, h) < 18 * k and 0.75 < w / h < 1.33 \
                        and abs(x + w / 2 - (cx - x0)) < 0.3 * w and abs(y + h / 2 - (cy - y0)) < 0.3 * h \
                        and (best is None or a > st[best][4]):
                    best = c
            if best is None:
                continue
            m = (lab == best).astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if sum(cv2.contourArea(c) for c in cnts) < 0.65 * st[best][2] * st[best][3]:
                continue                                   # not a filled disc or square
            cv2.drawContours(m, cnts, -1, 1, cv2.FILLED)
            m = cv2.dilate(m, np.ones((9, 9), np.uint8))   # with its outline
            roi = out[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
            roi[m > 0] = 255
            break
    return out


class ReadLength(str):
    """The length on a badge, read from a scanned set ("?": unreadable)."""
    disc = False                  # a round badge (axles) or a square one (beams)

    @classmethod
    def of(cls, word):
        out = cls(word[4])
        out.disc = bool(word[6])
        return out


def badge_similarity(a, b) -> float:
    if isinstance(a, ReadLength) and isinstance(b, ReadLength):
        if "?" in (a, b):
            return BADGE_SAME
        return SCAN_SAME if a == b else SCAN_OTHER
    if isinstance(a, str) or isinstance(b, str):
        return 1.0 if (isinstance(a, str) and isinstance(b, str) and a == b) else 0.0
    x, y = a - a.mean(), b - b.mean()
    d = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / d) if d > 0 else 0.0


# Cap for the background tolerance. Without it, anti-aliased label text next to
# the "Nx" made it so large that only a part's dark outline counted as the part,
# and its colour got lost (42115: 199 -> 218 of 292 parts exact; 9515: 178 -> 183).
TOL_MAX = 85.0
REACH = 230                   # search window above and beside a label, in pt
FAR_REACH = 520               # the same for long pieces


FRAME = 6                     # px: the parts box outline with its soft edge


def _is_frame(comp: np.ndarray) -> bool:
    """Is this the outline of the parts box (straight top and sides, open inside)
    instead of a part? The bottom is cut off at the label, so it isn't checked."""
    h, w = comp.shape
    if h < 40 or w < 40:
        return False
    t = FRAME
    return bool(comp[:t].any(axis=0).mean() > 0.9 and comp[:, :t].any(axis=1).mean() > 0.85
                and comp[:, -t:].any(axis=1).mean() > 0.85 and comp[t:-t, t:-t].mean() < 0.4)


def _count_labels(words) -> list:
    """The "Nx" labels among a page's words, as (number, word).

    Some PDFs store a label twice at the same place, or as two words ("4", "x")."""
    out = []
    for n, w in enumerate(words):
        if w[4] == "x":              # (the number may come anywhere in the list)
            v = next((v for v in words if re.fullmatch(r"\d{1,3}", v[4]) and abs(v[1] - w[1]) < 1
                      and abs(w[0] - v[2]) < 2), None)
            if v:
                w = (v[0], v[1], w[2], w[3], v[4] + "x") + tuple(w[5:])
        if COUNT_RE.match(w[4]) and not any(
                o[4] == w[4] and abs(o[0] - w[0]) < 1.5 and abs(o[1] - w[1]) < 1.5 for _, o in out):
            out.append((n, w))
    return out


def _element_id(words, label) -> Optional[str]:
    """The element ID printed right under a parts list label."""
    h = label[3] - label[1]
    under = [(w[1], w[4]) for w in words if ID_RE.match(w[4]) and abs(w[0] - label[0]) < 4
             and 0.3 * h < w[1] - label[1] < 1.8 * h]
    return min(under)[1] if under else None


def _bag_previews(img: np.ndarray, words, labels, k: float) -> set:
    """Label numbers inside an "open bag 3 now" box. It shows the bag's biggest pieces
    next to a photo of the bag; the steps list them again, so they aren't counted here.

    The bag's number is large, printed on the photo (step numbers have a plain
    background) and in the same box as the labels."""
    if not labels:
        return set()
    H, W = img.shape[:2]
    usual = float(np.median([w[3] - w[1] for _, w in labels]))
    bags = []
    for w in words:
        if not re.fullmatch(r"\d{1,2}", w[4]) or w[3] - w[1] < 3 * usual:
            continue
        h = w[3] - w[1]
        x0, x1 = int(max((w[0] - 0.4 * h) * k, 0)), int(min((w[2] + 0.4 * h) * k, W))
        y0, y1 = int(max((w[1] - 0.1 * h) * k, 0)), int(min((w[3] + 0.1 * h) * k, H))
        patch = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        sides = np.ones(patch.shape, bool)
        sides[:, int((w[0] - 1) * k) - x0:int((w[2] + 1) * k) - x0] = False
        if sides.sum() > 50 and patch[sides].std() > 12:
            bags.append(((w[0] + w[2]) / 2 * k, (w[1] + w[3]) / 2 * k))
    out = set()
    for idx, w in labels if bags else ():
        # the box: everything connected in the label's background colour
        x, y = int(max((w[0] - 2) * k, 0)), int(min((w[1] + w[3]) / 2 * k, H - 1))
        mask = np.zeros((H + 2, W + 2), np.uint8)
        _, _, _, (bx, by, bw, bh) = cv2.floodFill(img.copy(), mask, (x, y), 0, (8,) * 3, (8,) * 3,
                                                  4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY)
        if bw * bh < 0.7 * W * H and any(bx < cx < bx + bw and by < cy < by + bh for cx, cy in bags):
            out.add(idx)
    return out


def _usual_words(page, z: float) -> list:
    """The page's words, on scanned pages (stored z times larger) in the usual size."""
    words = page_text.words(page)
    return words if z <= 1 else [(*(v / z for v in w[:4]), *w[4:]) for w in words]


def extract_entries(page: pymupdf.Page, book: int = 0, img: Optional[np.ndarray] = None,
                    words=None, scanned: bool = False) -> list[Entry]:
    """Cut out the part drawn above every "Nx" label on a page.

    Scanned pages are stored larger. Their words and the entries' boxes are in the
    usual size here, so that all pages compare; _build() converts the boxes back."""
    z = page_text.scale(page)
    words = words if words is not None else _usual_words(page, z)
    labels = _count_labels(words)
    if not labels:
        return []
    k = IDX_DPI / 72.0
    scanned = scanned or z > 1          # (a set can have scanned and other books)
    if z > 1:
        img = finder.render(page, round(IDX_DPI / z))
        img = cv2.resize(img, (round(page.rect.width / z * k), round(page.rect.height / z * k)))
    img = img if img is not None else finder.render(page, IDX_DPI)
    H, W = img.shape[:2]
    text = _words_mask(img.shape, words, k)
    tb = text_badges(img, words, k)
    if scanned:
        found = words if z > 1 else page_text.lengths(page)
        tb = [(ReadLength(t), c) for t, c in tb] + [
            (ReadLength.of(w), ((w[0] + w[2]) / 2 * k, (w[1] + w[3]) / 2 * k)) for w in found
            if w[5] == page_text.BADGE]
    badges = _badge_areas(img, [c for _, c in tb] + [(x, y) for x, y, _ in
                                                    _badge_candidates(img.astype(np.int16), k)], k)
    # Every label proposes the pictures it could belong to; afterwards each picture
    # goes to at most one label, closest pair first (two labels side by side must
    # not both claim the same part).
    def propose(idx, w, close, edges, reach=REACH) -> list:
        """[(distance, label no., picture key, build args)] for one label.
        close: gaps up to about this many px inside a part are bridged.
        reach: how far (pt) above and beside the label the picture may go."""
        proposals = []
        lx0, ly0, lx1, ly1 = w[0] * k, w[1] * k, w[2] * k, w[3] * k
        # background = colour around the label, text pixels excluded
        bx0, by0 = int(max(lx0 - 5 * k, 0)), int(max(ly0 - 2 * k, 0))
        bx1, by1 = int(min(lx1 + 5 * k, W)), int(min(ly1 + 2 * k, H))
        patch, tpatch = img[by0:by1, bx0:bx1], text[by0:by1, bx0:bx1]
        bgpx = patch[tpatch == 0]
        if len(bgpx) < 5:
            return []
        bg = np.median(bgpx, axis=0)
        off = np.abs(bgpx.astype(np.int16) - bg).max(axis=1)
        # How uneven the background is. The part itself often reaches into this patch, so
        # the 90% value alone would call a flat background uneven, and the inside of
        # white and see-through parts would be taken for background.
        bg_spread = min(float(np.percentile(off, 90)), 3 * float(np.median(off)) + 3)
        tol = min(max(26.0, bg_spread * 2 + 10), TOL_MAX)

        # search window above the label
        wx0, wx1 = int(max(lx0 - 45 * k, 0)), int(min(lx0 + reach * k, W))
        wy0, wy1 = int(max(ly0 - reach * k, 0)), int(min(ly0 + 1, H))
        win = img[wy0:wy1, wx0:wx1].astype(np.int16)
        fg = (np.abs(win - bg).max(axis=2) > tol).astype(np.uint8) * 255
        # Parts have dark outlines: strong edges count too. This keeps light parts
        # (light gray, tan, white) whole on a light, textured background.
        gray = cv2.GaussianBlur(cv2.cvtColor(img[wy0:wy1, wx0:wx1], cv2.COLOR_BGR2GRAY), (3, 3), 0)
        edge = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        if edges:
            fg[edge > 160] = 255
        fg[(text[wy0:wy1, wx0:wx1] > 0) | (badges[wy0:wy1, wx0:wx1] > 0)] = 0
        if close > 1:
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        # A part can touch the outline of its parts box: erase the outline, keep the rest
        framed = False
        for c in range(1, n):
            x, y, cw, ch, _ = stats[c]
            if _is_frame(lab[y:y + ch, x:x + cw] == c):
                roi, own = fg[y:y + ch, x:x + cw], lab[y:y + ch, x:x + cw] == c
                band = np.ones((ch, cw), bool)
                band[FRAME:, FRAME:-FRAME] = False
                roi[band & own] = 0
                framed = True
        if framed:
            n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        h_, w_ = fg.shape
        for c in range(1, n):
            x, y, cw, ch, area = stats[c]
            if area < 12:
                continue
            # leaking into the page outside the parts box: touches the window edge
            if x == 0 or y == 0 or x + cw >= w_:
                continue
            bottom = y + ch
            gap = (ly0 - wy0) - bottom              # space between part and label
            if gap < -3 * k or gap > 22 * k:
                continue
            left = wx0 + x
            if not (left - 12 * k <= lx0 <= left + cw + 4 * k):
                continue                            # label must sit under the part
            if max(cw, ch) < 16 * k and any(abs(left + cw / 2 - bx) < 2 * k and abs(wy0 + y + ch / 2 - by) < 2 * k
                                            for _, (bx, by) in tb):
                continue                            # a length badge, not a part
            d = gap + 0.4 * abs(left - lx0)
            key = (left, wy0 + y, cw, ch)
            # cut out the picture now (small), so the big label map can be dropped
            keep = lab[y:y + ch, x:x + cw] == c
            for c2 in range(1, n):
                # merge pieces inside the part's box (e.g. a separate stud highlight)
                x2, y2, w2, h2, a2 = stats[c2]
                if c2 != c and 4 <= a2 <= 0.15 * area and x2 >= x - 2 and y2 >= y - 2 \
                        and x2 + w2 <= x + cw + 2 and y2 + h2 <= y + ch + 2:
                    keep |= lab[y:y + ch, x:x + cw] == c2
            pad = 2
            X0, Y0 = max(x - pad, 0), max(y - pad, 0)
            X1, Y1 = min(x + cw + pad, w_), min(y + ch + pad, h_)
            mask = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
            mask[y - Y0:y - Y0 + ch, x - X0:x - X0 + cw] = keep.astype(np.uint8) * 255
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(mask, cnts, -1, 255, cv2.FILLED)
            crop = img[wy0 + Y0:wy0 + Y1, wx0 + X0:wx0 + X1].copy()
            box = ((wx0 + X0) / k, (wy0 + Y0) / k, (wx0 + X1) / k, (wy0 + Y1) / k)
            proposals.append((d, idx, key, (w, box, crop, mask)))
        return proposals

    def assign(proposals, taken) -> dict:
        res, used = {}, set(taken)
        for d, idx, key, args in sorted(proposals, key=lambda t: t[0]):
            if idx not in res and key not in used:
                res[idx] = (key, args)
                used.add(key)
        return res

    got = assign([q for idx, w in labels for q in propose(idx, w, 5, True)], ())
    # A label without a picture usually has a part that touches its neighbour, and the
    # neighbour's label got both. Cut those again, finer; keep it only if it helps.
    for close, edges in ((3, True), (1, True), (1, False)):
        lost = [(idx, w) for idx, w in labels if idx not in got]
        if not lost:
            break
        again = dict(lost)
        for idx, w in labels:
            if idx in got:
                x0, y0, x1, y1 = got[idx][1][1]
                if any(x0 - 4 <= v[0] <= x1 + 4 and y0 <= v[1] <= y1 + 22 for _, v in lost):
                    again[idx] = w
        new = assign([q for idx, w in again.items() for q in propose(idx, w, close, edges)],
                     [key for idx, (key, _) in got.items() if idx not in again])
        if len(new) > len(again) - len(lost) and all(idx in new for idx in again if idx in got):
            got.update(new)

    # Long plates, axles and hoses don't fit in the usual search window
    for close in (5, 1):
        lost = [(idx, w) for idx, w in labels if idx not in got]
        got.update(assign([q for idx, w in lost for q in propose(idx, w, close, True, FAR_REACH)],
                          [key for key, _ in got.values()]))

    previews = _bag_previews(img, words, labels, k) if z <= 1 else set()    # (scans are older than those)
    out = []
    for idx, (key, (w, box, crop, mask)) in got.items():
        if idx in previews:
            continue
        eid = _element_id(words, w)
        out.append(Entry(book, page.number, int(COUNT_RE.match(w[4]).group(1)),
                         box, tuple(w[:4]), crop, mask, eid))
    # length badges: each badge goes to the one part it is closest to
    owner = {}
    for n, e in enumerate(out):
        found = None
        x0, y0, x1, y1 = (v * k for v in e.box)
        for t, (cx, cy) in tb:       # number as text (newer manuals)
            if (x0 + x1) / 2 <= cx <= x1 + 28 * k and y0 - 28 * k <= cy <= y1 + 4 * k:
                d = abs(cx - x1) + abs(cy - y0)
                if found is None or d < found[2]:
                    found = (t, (cx, cy), d)
        if found is None and not scanned:
            found = find_badge(img, e.box, k)   # number as picture (older manuals)
        if found is None:
            continue
        badge, centre, d = found
        key = (round(centre[0] / 4), round(centre[1] / 4))
        if key not in owner or d < owner[key][0]:
            owner[key] = (d, n, badge)
    for _, n, badge in owner.values():
        out[n].badge = badge
    return out


def clean_picture(e: Entry) -> np.ndarray:
    """The entry's picture (BGR) without the label of the part above it, which can
    reach into the picture's upper left corner. For showing, not for matching."""
    img, own = e.image, e.mask
    if img is None or own is None or not (own == 0).any():
        return img
    bg = np.median(img[own == 0], axis=0)
    fg = (np.abs(img.astype(np.int16) - bg).max(axis=2) > 40).astype(np.uint8)
    n, lab, st, mid = cv2.connectedComponentsWithStats(fg, connectivity=8)
    near = np.bincount(lab[cv2.dilate(own, np.ones((3, 3), np.uint8)) > 0], minlength=n)
    h, w = own.shape
    loose = [c for c in range(1, n) if not near[c] and mid[c][0] < 0.7 * w and mid[c][1] < 0.6 * h]
    if not loose:
        return img
    gone = cv2.dilate(np.isin(lab, loose).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    out = img.copy()
    out[gone & (own == 0)] = bg
    return out


# ------------------------------------------------------------------ similarity

class Feat:
    """Precomputed matching features of one entry."""
    __slots__ = ("gray", "mask", "colour", "aspect", "size", "badge")

    def __init__(self, e: Entry):
        g = cv2.cvtColor(e.image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.gray = cv2.GaussianBlur(g, (0, 0), 1.0)
        self.mask = e.mask
        self.colour = finder._colour_desc(e.image, e.mask)
        h, w = e.mask.shape
        self.aspect = w / h
        self.size = np.sqrt(max(cv2.countNonZero(e.mask), 1))
        self.badge = getattr(e, "badge", None)


def _ncc(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    m = m > 0
    if m.sum() < 10:
        return 0.0
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


def _best_shift(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    """The best _ncc() of a and b with a shifted by up to 2 px, all 25 shifts at once."""
    k = (m > 0).astype(np.float32)
    n = float(k.sum())
    if n < 10:
        return 0.0
    wide = cv2.copyMakeBorder(a, 2, 2, 2, 2, cv2.BORDER_REPLICATE) - float(cv2.mean(a)[0])
    y = (b - float(cv2.mean(b, m)[0])) * k
    at_shifts = lambda im, t: cv2.matchTemplate(im, t, cv2.TM_CCORR).astype(float)
    spread = at_shifts(wide * wide, k) - at_shifts(wide, k) ** 2 / n
    d = np.sqrt(np.maximum(spread, 0) * float((y.astype(float) ** 2).sum()))
    return float(np.divide(at_shifts(wide, y), d, out=np.zeros_like(d), where=d > 1e-3).max())


def similarity(s: Feat, p: Feat) -> dict:
    """Compare a step entry `s` with a parts list entry `p` (resized onto p)."""
    h, w = p.mask.shape
    sg = cv2.resize(s.gray, (w, h), interpolation=cv2.INTER_AREA)
    sm = cv2.resize(s.mask, (w, h), interpolation=cv2.INTER_NEAREST)
    inter = cv2.countNonZero(cv2.bitwise_and(sm, p.mask))
    union = cv2.countNonZero(cv2.bitwise_or(sm, p.mask))
    iou = inter / union if union else 0.0
    # shading pattern, allowing a 1-2 px shift
    best = _best_shift(sg, p.gray, cv2.bitwise_or(sm, p.mask))
    if s.badge is not None and p.badge is not None:
        badge = badge_similarity(s.badge, p.badge)
    elif s.badge is None and p.badge is None:
        badge = None
    else:                        # only one of the two has a length badge
        badge = "step" if s.badge is not None else "plist"
    return dict(ncc=best, iou=iou,
                cdist=finder.colour_distance(s.colour, p.colour),
                aspect=abs(np.log(s.aspect / p.aspect)),
                scale=s.size / p.size, badge=badge)


# ------------------------------------------------------------------ the index

# Weights tuned on set 9515 (2 books, 234 parts: 178 get exactly the parts list
# quantity) and 42115 (2 books, 292 Technic parts: 199 exact). Length badges took
# 42115 from 182 to 199; the mirror check catches left/right mix-ups (on 9515
# the wrong-hand part's mirror image fits +0.12..+0.63 better, the right one
# -0.7..-1.1) without changing either test set.
W_COLOUR = 0.01
W_ASPECT = 0.25
MAYBE_MARGIN = 0.05           # 2nd guess this close to the 1st -> show as "maybe"
CHECK_GAP = 0.20              # runner-up this close, and the quantities disagree -> "maybe"
SETTLE_FIT = 0.3              # the counts only move a piece to its 2nd guess if the picture fits this well
CACHE_VERSION = 21


SCAN_SAME, SCAN_OTHER = 1.3, 0.4      # scanned sets: the pictures say less, and a number can be misread
W_BADGE = 1.0                 # axle length badges: same number +, other number -
BADGE_SAME = 0.82             # badge similarity above this = same number
BADGE_ONLY_STEP = 0.40        # step shows a length badge, the parts list entry doesn't
BADGE_ONLY_PLIST = 0.15       # the other way round (a badge can be hidden in a step)


W_MIRROR = 1.0                # left/right parts: the mirror image fits better -> penalty
MIRROR_MARGIN = 0.10          # ignore tiny differences (symmetric parts)
MIRROR_TOP = 4                # check this many best candidates per entry
POOL = 24                     # candidates kept per entry until size and mirror are checked


# Size: a manual draws the parts in its steps at one fixed scale compared with its
# parts list (about 1.29x in all 8 test sets), so the size tells a 1x2 tile from a
# 2x4 one, which look the same once scaled to the same size.
W_SIZE = 1.0
SIZE_FREE = 0.08              # |log| size difference that costs nothing
SIZE_CAP = 0.30               # most a wrong size can cost (a cut-out can go wrong)


def _diag(e: "Entry") -> float:
    return float(np.hypot(e.box[2] - e.box[0], e.box[3] - e.box[1]))


def drawing_scale(steps, plist, pools) -> Optional[float]:
    """log(size in the steps / size in the parts list), from the clear matches.
    None if there are too few of them or the manual doesn't use one scale."""
    r = [np.log(_diag(steps[i]) / _diag(plist[c[0][1]])) for i, c in enumerate(pools)
         if c and c[0][0] > 0.5 and (len(c) < 2 or c[0][0] - c[1][0] > 0.15)]
    if len(r) < 20:
        return None
    lo, mid, hi = np.percentile(r, [25, 50, 75])
    return float(mid) if hi - lo < 0.12 else None


def size_penalty(step, part, scale) -> float:
    off = abs(np.log(_diag(step) / _diag(part)) - scale)
    return min(SIZE_CAP, W_SIZE * max(0.0, off - SIZE_FREE))


def mirror_gain(s: "Feat", p: "Feat") -> float:
    """How much better the step picture matches the parts list picture mirrored.
    Clearly positive: p is probably the opposite-hand version of the real part."""
    flipped = Feat.__new__(Feat)
    flipped.gray, flipped.mask = cv2.flip(p.gray, 1), cv2.flip(p.mask, 1)
    flipped.colour, flipped.aspect, flipped.size, flipped.badge = p.colour, p.aspect, p.size, p.badge
    return similarity(s, flipped)["ncc"] - similarity(s, p)["ncc"]


def pair_score(f: dict) -> float:
    score = f["ncc"] - W_COLOUR * f["cdist"] - W_ASPECT * f["aspect"]
    b = f.get("badge")
    if b == "step":
        score -= BADGE_ONLY_STEP
    elif b == "plist":
        score -= BADGE_ONLY_PLIST
    elif b is not None:
        score += W_BADGE * (b - BADGE_SAME)
    return score


@dataclass
class Index:
    paths: list
    plist: list                    # parts list entries (have element_id)
    steps: list                    # parts-box entries in the building steps
    cands: list                    # per step entry: [(score, plist index), ...] best first
    checks: dict = field(default_factory=dict)   # step entry -> look-alike it may really be
    fixed: dict = field(default_factory=dict)    # step entry -> part set by hand (-1: none of them)
    group: list = field(default_factory=list)    # per step entry: number of its group of identical pictures
    similar: dict = field(default_factory=dict)  # group -> [(difference, group)] of nearly identical pictures

    learned: dict = field(default_factory=dict)  # doubtful step entry -> part, from corrected look-alikes
    step_numbers: dict = field(default_factory=dict)  # (book, page) -> step numbers printed on it
    models: list = field(default_factory=list)   # (book, page) where each model starts, if the set
                                                 # builds several from the same pieces (3-in-1)
    scan_words: dict = field(default_factory=dict)   # (book, page) -> what was read on a scanned page
    scales: dict = field(default_factory=dict)       # (book, page) -> how much larger than usual a
                                                     # scanned page is stored (see page_text)

    # -------------------------------------------------- several models from one set
    def model_of(self, book: int, page: int) -> int:
        return _model_of(self.models, book, page)

    def model_counts(self, entries) -> list:
        """Pieces in these step entries, for each model of the set."""
        out = [0] * max(1, len(self.models))
        for e in entries:
            out[self.model_of(e.book, e.page)] += e.count
        return out

    def pieces(self, entries) -> int:
        """Pieces needed for these step entries. Models built from the same pieces
        aren't added up: the one that needs the most counts."""
        return max(self.model_counts(entries))

    # -------------------------------------------------- corrections by hand
    def key_of(self, e: Entry) -> str:
        """entry_key for a step entry itself."""
        return (f"{os.path.basename(self.paths[e.book]).lower()}:{e.page}:"
                f"{round(e.label[0])}:{round(e.label[1])}")

    def entry_key(self, i: int) -> str:
        """Names a step entry by book file, page and label position, so a correction
        still fits after the index is rebuilt or the books change order."""
        return self.key_of(self.steps[i])

    def set_corrections(self, corrections: dict):
        """corrections: {entry_key: element ID, or "" for "not in the parts list"}."""
        by_id: dict = {}
        for j, pe in enumerate(self.plist):
            by_id.setdefault(pe.element_id, j)
        self.fixed = {}
        for i in range(len(self.steps)) if corrections else ():
            eid = corrections.get(self.entry_key(i))
            if eid == "":
                self.fixed[i] = -1
            elif eid in by_id:
                self.fixed[i] = by_id[eid]
        self.learned = {}
        self.compute_checks()
        if self.fixed:
            self.learned = self._learn()
            self.compute_checks()

    def _members(self) -> dict:
        out: dict = {}
        for i, g in enumerate(self.group):
            out.setdefault(g, []).append(i)
        return out

    def copies(self, i: int) -> list:
        """The other step entries that show the same piece as entry i and are matched
        the same way: identical pictures, then nearly identical ones (on the test sets
        97-100% of those were the same part)."""
        if not self.group:
            return []
        members, now = self._members(), sorted(self._entry_parts(i))
        near = [self.group[i]] + [g for _, g in sorted(self.similar.get(self.group[i], []))]
        return [k for g in near for k in members.get(g, []) if k != i and sorted(self._entry_parts(k)) == now]

    def corrected_copies(self, i: int) -> list:
        """The other entries corrected together with entry i, whichever of them was
        clicked: follows similar pictures as long as they were set to the same part."""
        if not self.group or i not in self.fixed:
            return []
        members, seen, todo, out = self._members(), {self.group[i]}, [self.group[i]], []
        while todo:
            g = todo.pop()
            same = [k for k in members[g] if self.fixed.get(k) == self.fixed[i]]
            out += [k for k in same if k != i]
            if same:
                new = [h for _, h in self.similar.get(g, []) if h not in seen]
                seen.update(new)
                todo += new
        return out

    def _learn(self) -> dict:
        """Doubtful entries that look nearly the same as a piece corrected by hand, and
        may be that part: {entry: part}. The closest corrected picture decides. A group
        only counts when all of it was corrected to one part."""
        members, taught = self._members(), {}
        for g in {self.group[i] for i in self.fixed} if self.group else ():
            parts = {self.fixed.get(i) for i in members[g]}
            if len(parts) == 1 and min(parts) >= 0:
                taught[g] = parts.pop()
        best: dict = {}
        for g, j in taught.items():
            for d, h in self.similar.get(g, []):
                if h not in taught and (h not in best or d < best[h][0]):
                    best[h] = (d, j)
        return {i: j for h, (_, j) in best.items() for i in members[h]
                if i not in self.fixed and (j, False) in self._entry_parts(i)}

    def step_at(self, book: int, page: int, x: float, y: float, pad: float = 4) -> Optional[int]:
        """The step entry whose picture or "Nx" label is at a point (PDF points)."""
        best = None
        for i, e in enumerate(self.steps):
            if e.book != book or e.page != page:
                continue
            for x0, y0, x1, y1 in (e.box, e.label):
                if x0 - pad <= x <= x1 + pad and y0 - pad <= y <= y1 + pad:
                    d = abs(x - (x0 + x1) / 2) / (x1 - x0 + 1) + abs(y - (y0 + y1) / 2) / (y1 - y0 + 1)
                    if best is None or d < best[0]:
                        best = (d, i)
        return best[1] if best else None

    def compute_checks(self, gap: float = None):
        """Use the parts list quantities to find doubtful matches.

        When part A is found more often than the parts list says and a look-alike B
        (a close runner-up) less often, the entries between them are marked "check":
        shown as "maybe" for both. Nothing is moved from A to B just because it
        brings the totals closer: that was wrong more often than not. Only if
        everything adds up exactly, _settle() decides."""
        gap = CHECK_GAP if gap is None else gap
        found = {}                    # (part, model) -> pieces
        fixed = {**self.learned, **self.fixed}
        model = [self.model_of(e.book, e.page) for e in self.steps]
        for i, c in enumerate(self.cands):
            if i in fixed:
                if fixed[i] >= 0:
                    key = (fixed[i], model[i])
                    found[key] = found.get(key, 0) + self.steps[i].count
            elif c and (len(c) < 2 or c[0][0] - c[1][0] >= MAYBE_MARGIN):
                key = (c[0][1], model[i])
                found[key] = found.get(key, 0) + self.steps[i].count
        surplus = {(j, m): n - self.plist[j].count for (j, m), n in found.items() if n > self.plist[j].count}
        models = range(max(1, len(self.models)))
        # one of several models may well leave a part over: only parts short in all of them count
        deficit = {(j, m): pe.count - found.get((j, m), 0) for j, pe in enumerate(self.plist)
                   if all(found.get((j, k), 0) < pe.count for k in models) for m in models}
        options = []
        for i, c in enumerate(self.cands):
            if i in fixed or not c or (c[0][1], model[i]) not in surplus or (len(c) > 1 and c[0][0] - c[1][0] < MAYBE_MARGIN):
                continue
            for sc, k in c[1:]:
                if (k, model[i]) in deficit and c[0][0] - sc < gap:
                    options.append((c[0][0] - sc, i, c[0][1], k))
                    break
        self.checks = {}
        for g, i, a, k in sorted(options):
            n, a, b = self.steps[i].count, (a, model[i]), (k, model[i])
            if surplus.get(a, 0) >= n and deficit.get(b, 0) >= 1:
                self.checks[i] = k
                surplus[a] -= n
                deficit[b] -= n
        self.settled = self._settle()
        return self.checks

    def _settle(self) -> dict:
        """{step entry: part} for "maybe" entries that the parts list decides: one of the
        two parts has all its pieces without them, and the other is short of exactly
        these. If it doesn't add up exactly, or the entry isn't a near-tie and the
        picture hardly fits, they stay "maybe"."""
        self.settled = {}
        sure, open_ = {}, {}
        for i in range(len(self.cands)):
            parts = self._entry_parts(i)
            for j, ok in parts:
                (sure if ok else open_).setdefault(j, []).append(i)
        found = lambda entries: self.pieces([self.steps[i] for i in entries]) if entries else 0
        full = lambda j: found(sure.get(j, [])) >= self.plist[j].count
        out = {}
        for j, entries in open_.items():
            if any(self.checks.get(i) == j and next(sc for sc, k in self.cands[i] if k == j) < SETTLE_FIT
                   for i in entries):
                continue
            others = {k for i in entries for k, _ in self._entry_parts(i)} - {j}
            if not full(j) and all(full(k) for k in others) \
                    and found(sure.get(j, []) + entries) == self.plist[j].count:
                out.update((i, j) for i in entries)
        return out

    def entry_at(self, book: int, page: int, rect) -> Optional[tuple]:
        """The entry a selection points at: ("plist", j) or ("step", i)."""
        x0, y0, x1, y1 = rect
        best = None
        for kind, lst in (("plist", self.plist), ("step", self.steps)):
            for n, e in enumerate(lst):
                if e.book != book or e.page != page:
                    continue
                bx0, by0, bx1, by1 = e.box
                ix = max(0, min(x1, bx1) - max(x0, bx0))
                iy = max(0, min(y1, by1) - max(y0, by0))
                cover = ix * iy / max((bx1 - bx0) * (by1 - by0), 1e-6)   # share of the part inside
                spill = ix * iy / max((x1 - x0) * (y1 - y0), 1e-6)       # share of the box on the part
                s = cover + 0.5 * spill
                if cover >= 0.5 and (best is None or s > best[0]):
                    best = (s, kind, n)
        return best[1:] if best else None

    def part_for(self, kind: str, n: int) -> Optional[int]:
        if kind == "plist":
            return n
        if n in self.fixed:
            return self.fixed[n] if self.fixed[n] >= 0 else None
        if n in self.learned:
            return self.learned[n]
        c = self.cands[n]
        return c[0][1] if c else None

    def _entry_parts(self, i):
        """[(parts list index, sure)] that step entry i may show."""
        if i in self.fixed:
            return [(self.fixed[i], True)] if self.fixed[i] >= 0 else []
        if i in self.learned:
            return [(self.learned[i], True)]
        if i in getattr(self, "settled", {}):
            return [(self.settled[i], True)]
        c = self.cands[i]
        if not c:
            return []
        margin = c[0][0] - c[1][0] if len(c) > 1 else 1.0
        if margin < MAYBE_MARGIN:
            return [(c[0][1], False), (c[1][1], False)]
        alt = getattr(self, "checks", {}).get(i)
        if alt is not None:
            return [(c[0][1], False), (alt, False)]
        return [(c[0][1], True)]

    def all_uses(self) -> dict:
        """uses() for every part at once: {parts list index: [(entry, sure), ...]}."""
        out: dict = {}
        for i in range(len(self.cands)):
            for j, sure in self._entry_parts(i):
                out.setdefault(j, []).append((self.steps[i], sure))
        return out

    def uses(self, j: int) -> list[tuple[Entry, bool]]:
        """Step entries showing parts list entry j: (entry, sure). 'Not sure' means
        another part was a near-tie, or the parts list quantities say one of the two
        is wrong (shown as 'maybe')."""
        return [(self.steps[i], sure) for i in range(len(self.cands))
                for k, sure in self._entry_parts(i) if k == j]


def _extract_job(args):
    path, book, pages, scanned = args
    doc = pymupdf.open(path)
    out, marks, sizes, read = [], {}, {}, {}
    for p in pages:
        page = doc[p]
        z = page_text.scale(page)
        if z > 1:
            sizes[(book, p)] = z
            read[(book, p)] = page_text.words(page)
        words = _usual_words(page, z)
        marks[(book, p)] = _page_marks(words)
        if _count_labels(words):
            out += extract_entries(page, book, words=words, scanned=scanned)
    return out, marks, sizes, read


_PL, _PL_FILE = None, None


def _one_thread():
    """In every worker process: they share the processor, so OpenCV shouldn't start threads."""
    cv2.setNumThreads(1)


def _init_pairs(plist):
    global _PL
    _PL = [Feat(e) for e in plist]


def _use_parts(path):
    """Read the parts list from a file, once per worker process: that's quicker than
    starting new processes with it."""
    global _PL_FILE
    if _PL_FILE != path:
        with open(path, "rb") as f:
            _init_pairs(pickle.load(f))
        _PL_FILE = path


def _pairs_job(steps, parts_file=None):
    """First pass: the best POOL parts for each step entry, by picture."""
    if parts_file:
        _use_parts(parts_file)
    res = []
    for s in steps:
        sf = Feat(s)
        cands = []
        for j, pf in enumerate(_PL):
            if not (0.3 < sf.size / pf.size < 3.3) or abs(np.log(sf.aspect / pf.aspect)) > 0.7:
                continue
            if finder.colour_distance(sf.colour, pf.colour) > 45:
                continue
            cands.append((pair_score(similarity(sf, pf)), j))
        cands.sort(reverse=True)
        res.append(cands[:POOL])
    return res


def _mirror_job(items, parts_file=None):
    """Second pass: left/right versions of a part look alike, so check the best few
    mirrored. items: [(step entry, candidates best first)]."""
    if parts_file:
        _use_parts(parts_file)
    res = []
    for s, cands in items:
        sf, top = Feat(s), []
        for sc, j in cands[:MIRROR_TOP]:
            g = mirror_gain(sf, _PL[j])
            if g > MIRROR_MARGIN:
                sc -= W_MIRROR * (g - MIRROR_MARGIN)
            top.append((sc, j))
        top += cands[MIRROR_TOP:MIRROR_TOP + 4]
        top.sort(reverse=True)
        res.append(top)
    return res


# ------------------------------------------------------------------ look-alikes

# A manual prints the same piece almost identically every time, so identical step
# pictures are grouped and matched together. Two look-alike parts are then compared
# only where they differ, and the group's total must fit the parts list: 400 times
# the same pin can't be the axle the list has 20 of.
SAME_PICTURE = 8.0            # mean Lab difference; the same part is 2-11, others 16+
SIMILAR_PICTURE = 16.0        # up to here two groups are remembered as similar
NEAR = 0.30                   # candidates this close to the best are compared in detail
W_DUEL = 0.3
DUEL_AGAINST = -0.1           # a piece whose own picture says this leaves its group
MIN_SURE = 0.5                # poorer matches never go from "maybe" to sure
_GREY = (128, 128, 128)


def _tight(e: Entry, size=None, sigma=0.8) -> tuple:
    """The entry's picture cut to its outline, as (Lab image, mask); grey outside."""
    ys, xs = np.nonzero(e.mask)
    if not len(ys):
        return np.full((4, 4, 3), 128, np.float32), np.zeros((4, 4), bool)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    im, m = e.image[y0:y1, x0:x1], e.mask[y0:y1, x0:x1]
    if size:
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA if size[0] < im.shape[1] else cv2.INTER_LINEAR)
        m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), sigma), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[m == 0] = _GREY
    return lab, m > 0


def _picture_diff(a, b) -> float:
    """Mean colour difference of two pictures of nearly the same size."""
    (x, mx), (y, my) = a, b
    h, w = max(x.shape[0], y.shape[0]) + 2, max(x.shape[1], y.shape[1]) + 2
    X, MX = np.full((h, w, 3), 128, np.float32), np.zeros((h, w), bool)
    X[1:1 + x.shape[0], 1:1 + x.shape[1]], MX[1:1 + x.shape[0], 1:1 + x.shape[1]] = x, mx
    best = 1e9
    for dy in range(h - y.shape[0] + 1):
        for dx in range(w - y.shape[1] + 1):
            Y, U = np.full((h, w, 3), 128, np.float32), MX.copy()
            Y[dy:dy + y.shape[0], dx:dx + y.shape[1]] = y
            U[dy:dy + y.shape[0], dx:dx + y.shape[1]] |= my
            best = min(best, float(np.abs(X - Y).sum(2)[U].mean()))
    return best


def _group_job(steps) -> tuple:
    """(groups of step entries (as indices) that show the same picture,
    [(group, group, difference)] for groups that look nearly the same)."""
    groups, reps, size, mean = [], [], np.zeros((len(steps), 2)), np.zeros((len(steps), 3))
    for i, e in enumerate(steps):
        t = _tight(e, sigma=0.6)
        sz, mn = np.array(t[0].shape[:2]), t[0][t[1]].mean(0) if t[1].any() else np.zeros(3)
        k = len(reps)
        near = np.nonzero((np.abs(size[:k] - sz).max(1) <= 2) & (np.abs(mean[:k] - mn).max(1) < SAME_PICTURE))[0]
        d, g = min(((_picture_diff(reps[g], t), g) for g in near), default=(1e9, -1))
        if d < SAME_PICTURE:
            groups[g].append(i)
        else:
            size[k], mean[k] = sz, mn
            reps.append(t)
            groups.append([i])
    links = []
    for a in range(len(reps)):
        rest = slice(a + 1, len(reps))
        near = np.nonzero((np.abs(size[rest] - size[a]).max(1) <= 2)
                          & (np.abs(mean[rest] - mean[a]).max(1) < SIMILAR_PICTURE))[0] + a + 1
        for b in near:
            d = _picture_diff(reps[a], reps[b])
            if d < SIMILAR_PICTURE:
                links.append((a, int(b), d))
    return groups, links


def _place(step: np.ndarray, part: Entry, scale: float) -> tuple:
    """The part's picture at the step's drawing scale, put where it fits best."""
    ys, xs = np.nonzero(part.mask)
    k = np.exp(scale)
    p = _tight(part, (max(4, round((np.ptp(xs) + 1) * k)), max(4, round((np.ptp(ys) + 1) * k))))[0]
    (H, W), (h, w), pad = step.shape[:2], p.shape[:2], 6
    big = np.full((max(H, h) + 2 * pad, max(W, w) + 2 * pad, 3), 128, np.float32)
    big[pad:pad + H, pad:pad + W] = step
    x, y = cv2.minMaxLoc(cv2.matchTemplate(big, p, cv2.TM_SQDIFF))[2]
    out = np.full(big.shape, 128, np.float32)
    out[y:y + h, x:x + w] = p
    return big, out


def _duel_job(args) -> list:
    """For (step entry, [part, ...]): {(a, b): v}, judged only where a and b differ.
    v > 0: it looks like a, v < 0: like b, about +-0.3 when clear."""
    plist, scale, items = args
    res = []
    for e, parts in items:
        s, out = _tight(e)[0], {}
        placed = {j: _place(s, plist[j], scale) for j in parts}
        for n, a in enumerate(parts):
            for b in parts[n + 1:]:
                h = max(placed[a][0].shape[0], placed[b][0].shape[0])
                w = max(placed[a][0].shape[1], placed[b][0].shape[1])
                S, A, B = (cv2.copyMakeBorder(z, 0, h - z.shape[0], 0, w - z.shape[1], cv2.BORDER_CONSTANT, value=_GREY)
                           for z in (placed[a][0], placed[a][1], placed[b][1]))
                d = A - B
                n2 = float((d * d).sum())
                out[(a, b)] = float(((S - (A + B) / 2) * d).sum() / n2) if n2 > 1 else 0.0
        res.append(out)
    return res


def _group_scores(members, cands) -> list:
    """Candidates of a group: the median score of each part, best first."""
    v: dict = {}
    for i in members:
        for sc, j in cands[i]:
            v.setdefault(j, []).append(sc)
    return sorted(((float(np.median(x)), j) for j, x in v.items() if len(x) >= 0.6 * len(members)), reverse=True)


def _near(ranked) -> list:
    return [j for sc, j in ranked[:5] if ranked[0][0] - sc < NEAR]


def _duel(d: dict, a: int, b: int) -> float:
    return d[(a, b)] if (a, b) in d else -d.get((b, a), 0.0)


def _rank(members, ranked, duels) -> list:
    """Re-rank a group's near candidates with their duels: [(score, part)] best first."""
    near = _near(ranked)
    score = {j: sc for sc, j in ranked}

    def lead(a, b):
        return score[a] - score[b] + W_DUEL * float(np.median([_duel(duels[i], a, b) for i in members]))
    a = ranked[0][1]
    for _ in range(4):
        worst = min(((lead(a, b), b) for b in near if b != a), default=(0.0, a))
        if worst[0] >= 0:
            break
        a = worst[1]
    rest = [(score[a] - max(0.0, lead(a, b)), b) if b in near else (min(score[a], sc), b)
            for sc, b in ranked if b != a]
    return [(score[a], a)] + sorted(rest, reverse=True)


MODELS_FROM = 1.3     # steps with this many times the set's pieces: several models
MODEL_COST = 0.05     # each model has to save this share of the pieces in over-counts


def _model_of(models: list, book: int, page: int) -> int:
    return max(0, sum(m <= (book, page) for m in models) - 1)


def find_models(steps, plist, cands, numbers: list) -> list:
    """Where each model starts, for sets that build several from the same pieces
    (3-in-1): [(book, page), ...], or [] for a normal set.

    numbers: [(book, page, highest step number)] in page order. Step numbers also
    restart for sub-models and new books, so restarts only count when the steps need
    far more pieces than the set has. Then the cuts are chosen so that no model needs
    more of a part than the parts list says."""
    have = sum(p.count for p in plist)
    if not have or sum(e.count for e in steps) < MODELS_FROM * have:
        return []
    starts, prev, book = [], 0, None
    for b, q, n in numbers:
        if book != b or (n < 0.6 * prev and prev - n > 8):
            starts.append((b, q))
        prev, book = n, b
    if len(starts) < 2:
        return []
    need = np.zeros((len(starts), len(plist)), int)
    for e, c in zip(steps, cands):
        if c:
            need[_model_of(starts, e.book, e.page), c[0][1]] += e.count
    count = np.array([p.count for p in plist])
    # best[i]: (cost, starts) for everything before restart i
    best = [(0.0, [])]
    for i in range(1, len(starts) + 1):
        options = []
        for k in range(i):
            over = np.maximum(need[k:i].sum(0) - count, 0).sum()
            same_book = k > 0 and starts[k][0] == starts[k - 1][0]
            options.append((best[k][0] + over + have * (MODEL_COST + 0.02 * same_book), best[k][1] + [starts[k]]))
        best.append(min(options))
    single = np.maximum(need.sum(0) - count, 0).sum() + have * MODEL_COST
    cost, cuts = best[-1]
    return cuts if len(cuts) > 1 and single - cost > 0.2 * have else []


SWAP_GAP = 0.35                # a runner-up this close may win if both quantities then fit,
SWAP_COLOUR = 16.0             # unless its colour is this much further off
SWAP_SHAPE = 0.12              # or its shape fits this much worse
SWAP_POOR = -0.2               # nothing fits this picture: leave it


def _swap_by_count(steps, plist, cands, ranked) -> None:
    """One part has too many pieces and a similar one too few: move the pieces that make
    the first exactly right, if the second then doesn't get too many."""
    feats: dict = {}

    def feat(e):
        return feats.setdefault(id(e), Feat(e))

    def looks_wrong(i, a, j) -> bool:
        old, new = (similarity(feat(steps[i]), feat(plist[p])) for p in (a, j))
        return new["cdist"] > old["cdist"] + SWAP_COLOUR or new["ncc"] < old["ncc"] - SWAP_SHAPE
    have: dict = {}
    for g, r in ranked:
        if r:
            have[r[0][1]] = have.get(r[0][1], 0) + sum(steps[i].count for i in g)
    moves = []
    for k, (g, r) in enumerate(ranked):
        if not r or r[0][0] < SWAP_POOR or have[r[0][1]] <= plist[r[0][1]].count:
            continue
        for part in ([g] if len(g) == 1 else [g] + [[i] for i in g]):
            n = sum(steps[i].count for i in part)
            if have[r[0][1]] - n != plist[r[0][1]].count:
                continue
            best: dict = {}
            for i in part:
                for sc, j in cands[i]:
                    best.setdefault(j, []).append(cands[i][0][0] - sc)
            for j, gaps in best.items():
                if j != r[0][1] and len(gaps) == len(part) and max(gaps) < SWAP_GAP \
                        and have.get(j, 0) + n <= plist[j].count:
                    exact = have.get(j, 0) + n == plist[j].count
                    moves.append((not exact, float(np.mean(gaps)), k, j, part, n))
    for not_exact, _, k, j, part, n in sorted(moves, key=lambda m: m[:4]):
        g, r = ranked[k]
        a = r[0][1] if r else None
        if a is None or not set(part) <= set(g) or have[a] - n != plist[a].count or have.get(j, 0) + n > plist[j].count:
            continue
        if any(looks_wrong(i, a, j) for i in part):
            continue
        have[a] -= n
        have[j] = have.get(j, 0) + n
        top = r[0][0]
        moved = [(top, j)] + [(min(sc, top - CHECK_GAP), q) for sc, q in r if q != j]
        ranked[k] = ([i for i in g if i not in part], r)
        ranked.append((part, moved))


def resolve_lookalikes(steps, plist, cands, groups, duels, models=()) -> tuple:
    """(new candidates per step entry, from its group, the duels and the quantities;
    the entries that turned out not to belong to their group)."""
    left: set = set()
    ranked = []                       # (members, [(score, part)] best first)
    for g in groups:
        r = _group_scores(g, cands)
        if not r:
            ranked += [([i], cands[i]) for i in g]
            continue
        r2 = _rank(g, r, duels)
        near = _near(r)
        # a printed tile among plain ones: its own picture disagrees with the group
        odd = [i for i in g if len(g) > 1 and any(_duel(duels[i], r2[0][1], b) < DUEL_AGAINST
                                                  for b in near if b != r2[0][1])]
        ranked += [([i], _rank([i], cands[i], duels)) for i in odd if cands[i]]
        left.update(odd)
        if len(odd) < len(g):
            ranked.append(([i for i in g if i not in odd], r2))
    # quantities: a doubtful group can only be a part with enough pieces left
    total = [sum(steps[i].count for i in g) for g, _ in ranked]
    need: list = [{} for _ in ranked]                 # the same for each model of the set
    for d, (g, _) in zip(need, ranked):
        for i in g:
            m = _model_of(models, steps[i].book, steps[i].page)
            d[m] = d.get(m, 0) + steps[i].count
    used: dict = {}                                   # (part, model) -> pieces

    def use(j, k):
        for m, n in need[k].items():
            used[(j, m)] = used.get((j, m), 0) + n
    doubtful = []
    for k, (g, r) in enumerate(ranked):
        if r and (len(r) < 2 or r[0][0] - r[1][0] >= MAYBE_MARGIN):
            use(r[0][1], k)
        elif r:
            doubtful.append(k)
    for k in sorted(doubtful, key=lambda k: -total[k]):
        g, r = ranked[k]
        top = r[0][0]
        if top < MIN_SURE:
            continue
        close = [j for sc, j in r if top - sc < MAYBE_MARGIN]
        for free in (used, {}):       # with what's left; else with the whole quantity
            fit = [j for j in close if all(free.get((j, m), 0) + n <= plist[j].count for m, n in need[k].items())]
            if fit:
                break
        if len(fit) == 1:
            j = fit[0]
            use(j, k)
            ranked[k] = (g, [(top, j)] + sorted(((min(sc, top - CHECK_GAP), q) for sc, q in r if q != j), reverse=True))
    if len(models) < 2:
        _swap_by_count(steps, plist, cands, ranked)
    out = [[] for _ in steps]
    for g, r in ranked:
        poor = r and r[0][0] < MIN_SURE
        for i in g:
            c = cands[i]
            # a poor match that was a near-tie stays one
            if poor and len(c) > 1 and c[0][0] - c[1][0] < MAYBE_MARGIN:
                out[i] = c[:3]
            else:
                out[i] = r[:3]
    return out, left


def cache_path(paths: list, cache_dir: str) -> str:
    import hashlib
    h = hashlib.sha1(str(CACHE_VERSION).encode())
    for p in paths:
        st = os.stat(p)
        h.update(f"{os.path.abspath(p)}|{st.st_size}|{int(st.st_mtime)}".encode())
    return os.path.join(cache_dir, f"index_{h.hexdigest()[:16]}.pkl")


# ------------------------------------------------- sub-models built several times

# A very large "2x" ends a sub-model that is built twice. If it's one step with small
# sub-steps, its parts box lists the pieces for both. If it has several steps with their
# own parts boxes, those list the pieces for one, and have to be multiplied.
END_MARK = 3.5                # height of that "2x", in part labels (it's about 5)
START_MARK = 1.4              # the "2x" next to the sub-model's picture where it starts (2 to 3)
MAX_SUBMODEL = 60             # steps


def _page_marks(page_words) -> tuple:
    """(large numbers, large "Nx" labels) of a page as (value, height, x0, y0, x1, y1)."""
    nums = {(int(w[4]), round(w[3] - w[1], 1), *(round(v) for v in w[:4])) for w in page_words
            if re.fullmatch(r"\d{1,4}", w[4]) and w[3] - w[1] >= 14}
    labels = {(int(COUNT_RE.match(w[4]).group(1)), round(w[3] - w[1], 1), *(round(v) for v in w[:4]))
              for _, w in _count_labels(page_words)}
    return sorted(nums), sorted(labels)


def find_steps(marks: dict, book: int, others: bool = False) -> list:
    """The numbered steps of a book in building order: [(page, number mark)].
    others: instead, a list of them for every other size of number that counts up.
    Older manuals number the steps of a sub-model in smaller figures."""
    pages = sorted(q for b, q in marks if b == book)
    # the step numbers: the size of number that counts up most steadily
    seen: dict = {}
    for q in pages:
        for n in marks[(book, q)][0]:
            seen.setdefault(round(n[1]), set()).add(n[0])
    runs = {h: sum(n + 1 in ns for n in ns) for h, ns in seen.items()}
    size = max(runs, key=lambda h: (runs[h], h)) if runs else None
    if not size or not runs[size]:
        return []
    sizes = [h for h in runs if runs[h] >= 3 and abs(h - size) > 1.5] if others else [size]
    found = [[(q, n) for q in pages for n in marks[(book, q)][0] if abs(n[1] - s) <= 1.5] for s in sizes]
    return found if others else found[0]


def find_submodels(entries, marks: dict) -> list:
    """Sub-models of several steps that are built more than once:
    [(times, [indices of their step entries], (book, page of the end mark))].
    marks: {(book, page): _page_marks}."""
    out = []
    for book in sorted({b for b, _ in marks}):
        pages = sorted(q for b, q in marks if b == book)
        heights = [l[1] for q in pages for l in marks[(book, q)][1]]
        if not heights:
            continue
        usual = float(np.median(heights))
        done = set()
        numbers = [(q, n) for q in pages for n in marks[(book, q)][0]]
        for small, found in enumerate([find_steps(marks, book), *find_steps(marks, book, others=True)]):
            # steps in building order, each with the entries of its parts box
            steps = [(q, n, []) for q, n in found]
            for i, e in enumerate(entries):
                if e.book != book:
                    continue
                near = [(np.hypot(e.box[0] - n[2], e.box[3] - n[3]), k) for k, (q, n, _) in enumerate(steps)
                        if q == e.page and e.box[3] <= n[3] + 5]
                # (smaller numbers: only the boxes that aren't next to another number)
                if near and not (small and any(
                        np.hypot(e.box[0] - n[2], e.box[3] - n[3]) < min(near)[0] - 1
                        for q, n in numbers if q == e.page and e.box[3] <= n[3] + 5)):
                    steps[min(near)[1]][2].append(i)
            for q in pages:
                for times, h, x0, y0, x1, y1 in marks[(book, q)][1]:
                    if h < END_MARK * usual or times < 2 or (q, x0, y0) in done:
                        continue
                    before = [k for k, (p, n, _) in enumerate(steps) if p == q and n[2] <= x1 and n[3] <= y1]
                    if not before:
                        continue
                    end = max(before)
                    last = steps[end][1]
                    substeps = {1, 2} <= {n[0] for n in marks[(book, q)][0] if n[1] < last[1] - 2
                                          and n[2] >= last[2] - 10 and n[3] > last[3]}
                    # back to where it starts: the same "2x" next to its picture, above the
                    # first step's number, or where the numbers start again at 1
                    start = None
                    for k in range(end, max(-1, end - MAX_SUBMODEL), -1):
                        p, n, _ = steps[k]
                        if k < end and steps[k + 1][1][0] != n[0] + 1:
                            break                                # another run of numbers
                        first = min(j for j, st in enumerate(steps) if st[0] == p)
                        opens = any(t == times and START_MARK * usual <= lh < END_MARK * usual and ly < n[3]
                                    and n[2] - 10 <= lx <= n[2] + 220
                                    and not any(st[0] == p and st[1][3] > ly - 5 and st[1][3] < n[3]
                                                and abs(st[1][2] - n[2]) < 40 for st in steps[first:k])
                                    for t, lh, lx, ly, _, _ in marks[(book, p)][1])
                        # (numbers starting at 1 count only for a short run of plain steps: the
                        # manual itself starts at 1 too, and a single step may have sub-steps)
                        if opens or (n[0] == 1 and q - p <= 2 and not substeps):
                            start = k
                            break
                    if start is None:
                        continue
                    boxes = [k for k in range(start, end + 1) if steps[k][2]]
                    if len(boxes) >= 2:
                        done.add((q, x0, y0))
                        out.append((times, [i for k in boxes for i in steps[k][2]], (book, q)))
    return out


LOOSE_END = 3.1                # an end "2x" can be a bit smaller; then the parts list has to agree
LOOSE_PAGES = 15


def _possible_submodels(steps, marks: dict) -> list:
    """Places where steps might be built more than once, going only by a "2x" that opens
    and one that ends: [(times, [step entry numbers])]. Many are wrong; see check_submodels."""
    out = []
    for (book, q), (_, labels) in sorted(marks.items()):
        heights = [l[1] for (b, _), m in marks.items() if b == book for l in m[1]]
        usual = float(np.median(heights)) if heights else 0
        for times, h, x0, y0, x1, y1 in labels:
            if times < 2 or h < LOOSE_END * usual:
                continue
            for p in range(q, max(-1, q - LOOSE_PAGES), -1):
                for t, lh, lx, ly, _, _ in marks.get((book, p), ((), ()))[1]:
                    if t != times or not START_MARK * usual <= lh < h - 1 or (p == q and ly >= y0):
                        continue
                    members = [i for i, e in enumerate(steps) if e.book == book and p <= e.page <= q
                               and (e.page > p or (e.box[0] >= lx - 200 and e.box[1] >= ly - 30))
                               and (e.page < q or (e.box[0] <= x1 and e.box[1] <= y1))]
                    if members and (times, members) not in out:
                        out.append((times, members))
    return out


def check_submodels(steps, plist, cands, marks, submodels, models) -> None:
    """Let the parts list decide which steps are built more than once.

    Some manuals print the total in such steps, others the pieces for one. The layout
    can't tell; but only one of the two adds up to the parts list."""
    sure = [c[0][1] if c and c[0][0] >= MIN_SURE and (len(c) < 2 or c[0][0] - c[1][0] >= MAYBE_MARGIN) else None
            for c in cands]

    def found(parts) -> dict:
        n: dict = {}
        for e, j in zip(steps, sure):
            if j in parts:
                m = _model_of(models, e.book, e.page)
                n[(j, m)] = n.get((j, m), 0) + e.count
        return {j: max([v for (k, _), v in n.items() if k == j], default=0) for j in parts}

    def compare(members, change) -> tuple:
        """(parts that become exact, parts no longer exact, parts with too many) after the change."""
        parts = {sure[i] for i in members} - {None}
        before = found(parts)
        change(members)
        after = found(parts)
        need = {j: plist[j].count for j in parts}
        return (sum(after[j] == need[j] != before[j] for j in parts),
                sum(before[j] == need[j] != after[j] for j in parts),
                sum(after[j] > need[j] and after[j] > before[j] for j in parts))

    def times_by(t):
        def change(members):
            for i in members:
                steps[i].count = steps[i].count // steps[i].times * t
                steps[i].times = t
        return change
    for times, members, _ in submodels:
        members = [i for i in members if steps[i].times == times]
        better, worse, _ = compare(members, times_by(1))
        if better < 2 or better <= 2 * worse:
            times_by(times)(members)                 # it was right
    options = []
    for times, members in _possible_submodels(steps, marks):
        members = [i for i in members if steps[i].times == 1]
        better, worse, over = compare(members, times_by(times))
        times_by(1)(members)
        if better >= 2 and not worse and not over:
            options.append((better, -len(members), times, members))
    for _, _, times, members in sorted(options, reverse=True):
        if all(steps[i].times == 1 for i in members):
            if compare(members, times_by(times))[1:] != (0, 0):
                times_by(1)(members)


SUBBUILD_LABEL = 1.4           # "2x" on a sub-build is printed twice as tall as a part's


def _check_lengths(plist) -> None:
    """Scanned parts lists: work out unreadable length numbers, and correct misread ones.

    Axles are all drawn to the same scale there, and so are beams: every unit makes the
    picture wider by the same amount."""
    for disc in (True, False):
        rows = []                              # (width, entry) of long, thin parts
        for e in plist:
            w, h = e.box[2] - e.box[0], e.box[3] - e.box[1]
            if isinstance(e.badge, ReadLength) and e.badge.disc == disc and h < 0.65 * w:
                rows.append((w, e))
        known = [(w, int(e.badge)) for w, e in rows if e.badge.isdigit()]
        best = (0, 0.0, 1.0, 0.0)
        for w1, n1 in known:
            for w2, n2 in known:
                if n2 <= n1 or w2 <= w1:
                    continue
                unit = (w2 - w1) / (n2 - n1)
                start = w1 - unit * n1
                if not 0 <= start <= 2.5 * unit:
                    continue
                off = [abs((w - start) / unit - n) for w, n in known]
                fit = [o for o in off if o < 0.3]
                best = max(best, (len(fit), -sum(fit), unit, start))
        fits, _, unit, start = best
        if fits < 3 or fits < 0.6 * len(known):
            continue
        for w, e in rows:
            n = (w - start) / unit
            if abs(n - round(n)) < 0.3 and round(n) >= 2 and str(round(n)) != e.badge:
                e.badge = ReadLength(round(n))
                e.badge.disc = disc


def _split_entries(entries) -> tuple:
    """(parts list entries, step entries). Left out: "build this twice" labels, which
    aren't parts, and leftovers on the parts list pages."""
    plist = [e for e in entries if e.element_id]
    pages: dict = {}
    for e in plist:
        pages[(e.book, e.page)] = pages.get((e.book, e.page), 0) + 1
    steps = [e for e in entries if not e.element_id and pages.get((e.book, e.page), 0) < 10]
    if steps:
        usual = float(np.median([e.label[3] - e.label[1] for e in steps]))
        steps = [e for e in steps if e.label[3] - e.label[1] < SUBBUILD_LABEL * usual]
    return plist, steps


def build_index(paths: list, workers: int = 8, **kw) -> Optional[Index]:
    """_build() with worker processes and a folder for what they share."""
    from concurrent.futures import ProcessPoolExecutor
    with tempfile.TemporaryDirectory(prefix="brick_", ignore_cleanup_errors=True) as shared, \
            ProcessPoolExecutor(workers, initializer=_one_thread) as ex:
        return _build(paths, ex, os.path.join(shared, "parts"), **kw)


def _build(paths: list, ex, parts_file: str, progress=None, cancelled=None,
           page_counts: Optional[list] = None) -> Optional[Index]:
    """Read all PDFs of a set and match every parts-box entry to the parts list.
    progress(done, total) is called along the way. Returns None if cancelled."""
    jobs = []
    scanned = any(page_text.has_scans(pymupdf.open(p)) for p in paths)
    for b, path in enumerate(paths):
        n = page_counts[b] if page_counts else pymupdf.open(path).page_count
        jobs += [(path, b, list(range(p, min(p + 8, n))), scanned) for p in range(0, n, 8)]
    entries, marks, sizes, read = [], {}, {}, {}
    futs = [ex.submit(_extract_job, j) for j in jobs]
    for k, f in enumerate(futs):
        if cancelled and cancelled():
            ex.shutdown(cancel_futures=True)
            return None
        found, page_marks, page_sizes, page_words = f.result()
        read.update(page_words)
        entries += found
        marks.update(page_marks)
        sizes.update(page_sizes)
        if progress:
            progress(k + 1, 2 * len(jobs))
    plist, steps = _split_entries(entries)
    if scanned:
        _check_lengths(plist)
    submodels = find_submodels(steps, marks)
    for times, members, _ in submodels:
        for i in members:
            if steps[i].times == 1:
                steps[i].times = times
                steps[i].count *= times
    numbers = {}
    for b in range(len(paths)):
        for q, n in find_steps(marks, b):
            numbers.setdefault((b, q), []).append(n[0])
    models: list = []
    cands: list = []
    group, similar = list(range(len(steps))), {}
    if plist and steps:
        chunks = [steps[i:i + 12] for i in range(0, len(steps), 12)]
        with open(parts_file, "wb") as fh:
            pickle.dump(plist, fh)
        futs = [ex.submit(_pairs_job, c, parts_file) for c in chunks]
        for k, f in enumerate(futs):
            if cancelled and cancelled():
                ex.shutdown(cancel_futures=True)
                return None
            cands += f.result()
            if progress:
                progress(len(jobs) + int(0.95 * len(jobs) * (k + 1) / len(chunks)), 2 * len(jobs))
        scale = drawing_scale(steps, plist, cands)
        if scale is not None:
            cands = [sorted(((sc - size_penalty(e, plist[j], scale), j) for sc, j in c), reverse=True)
                     for e, c in zip(steps, cands)]
        items = list(zip(steps, cands))
        cands = []
        for f in [ex.submit(_mirror_job, items[i:i + 24], parts_file) for i in range(0, len(items), 24)]:
            cands += f.result()
        models = find_models(steps, plist, cands, [(*k, max(v)) for k, v in sorted(numbers.items())])
        check_submodels(steps, plist, cands, marks, submodels, models)
        if scale is not None:
            groups, links = ex.submit(_group_job, steps).result()
            near = [[] for _ in steps]
            for g in groups:
                shared = _near(_group_scores(g, cands))
                for i in g:
                    near[i] = list(dict.fromkeys(shared + _near(cands[i])))
            items, duels = list(zip(steps, near)), []
            for f in [ex.submit(_duel_job, (plist, scale, items[i:i + 100])) for i in range(0, len(items), 100)]:
                duels += f.result()
            cands, left = resolve_lookalikes(steps, plist, cands, groups, duels, models)
            for n, g in enumerate(groups):
                for i in g:
                    group[i] = n
            for n, i in enumerate(sorted(left), len(groups)):
                group[i] = n                # shown to be a different part: on its own
            for a, b, d in links:
                similar.setdefault(a, []).append((d, b))
                similar.setdefault(b, []).append((d, a))
        cands = [c[:3] for c in cands]
        if progress:
            progress(2 * len(jobs), 2 * len(jobs))
    for e in steps:          # step crops aren't needed after matching
        e.image = e.mask = None
    for e in plist + steps:
        z = sizes.get((e.book, e.page), 1.0)
        if z > 1:
            e.box, e.label = tuple(v * z for v in e.box), tuple(v * z for v in e.label)
    idx = Index(list(paths), plist, steps, cands, group=group, similar=similar,
                step_numbers=numbers, models=models, scan_words=read, scales=sizes)
    _share_words(idx)
    idx.compute_checks()
    return idx


def _share_words(idx):
    """Scanned pages are read only once: everything else gets the words from here."""
    for (b, p), words in getattr(idx, "scan_words", {}).items():
        page_text.remember(idx.paths[b], p, words)


def load_or_build(paths: list, cache_dir: str, **kw) -> Optional[Index]:
    cp = cache_path(paths, cache_dir)
    if os.path.exists(cp):
        try:
            with open(cp, "rb") as f:
                idx = pickle.load(f)
            idx.paths = list(paths)
            # Saved before the app could read scanned manuals?
            if idx.plist and idx.steps or hasattr(idx, "scales") and idx.scales or not any(
                    page_text.has_scans(pymupdf.open(p)) for p in paths):
                _share_words(idx)
                return idx
        except Exception:
            pass
    idx = build_index(paths, **kw)
    if idx is not None:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cp, "wb") as f:
            pickle.dump(idx, f)
    return idx
