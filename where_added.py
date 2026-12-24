"""Where was a piece added? An estimate, from comparing a step's model picture
with an earlier step's.

LEGO manuals usually draw the model from the same angle and at the same size in
consecutive steps, so what changed between the two pictures is where that step's
pieces went. Within the changed area, each piece of the step's parts box is
looked for by its colour.

When the view turned or too much changed at once, a small trained model looks for the
pieces on the whole drawing. When it isn't sure, nothing is returned: no box is better
than a wrong one. Tested on twelve sets: about 70% of the pieces get a box, and in
samples checked by eye about 4 in 5 boxes were right.

Some manuals print a thin red outline around the new pieces. Where a manual does that,
the outlines are used instead of comparing pictures: clearly more pieces get a
box, also when the view turned.

Manuals differ in page, parts box and callout colours, so nothing here
assumes a colour.
"""

from __future__ import annotations

import copy
import os
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import cv2
import numpy as np
import pymupdf

import arrows
import page_text

try:
    import spot_model                # weights, written by train_spots.py
except ImportError:                  # not trained yet
    spot_model = None

NET_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spot_net.onnx")   # image network, see README

Z = 1.5                       # render zoom, pixels per PDF point
MIN_NCC = 0.88                # previous picture must line up at least this well
MIN_SHAPE = 0.35              # how well a piece's picture must fit its spot, if others have its colour
MIN_SURE = 0.67               # how sure the trained models must be to show a spot
MIN_MAYBE = 0.35              # and to offer it as "maybe here"
SAME_SIZE = 0.4               # boxes of two pieces only rule each other out if about this similar in size
MIN_SURE_SUB, MIN_MAYBE_SUB = 0.98, 0.9    # the same in sub-steps: several drawings, more false hits
SCALES = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.45, 1.6)    # model compared with the parts box
TRUE_SIZE = (1.5, 1.55, 1.6)  # most manuals draw the model this much bigger than the parts box:
TRUE_SIZE_BONUS = 0.2         # prefer spots that fit at that size
MIRRORED_NEEDS = 0.1          # a mirrored picture (piece turned a quarter) must fit this much better
LOOK_BACK = 6                 # earlier steps to compare with
ALL_NEW = 1.8                 # drawing at most this much bigger than the step's pieces: a new sub-model
MIN_DETAILS = 15              # small details that must agree when lining up by them
MAX_CHANGED = 0.25            # more of the model changed than this: view changed
MAX_CHANGED_BIG = 0.65        # up to here if the change is about as big as the pieces:
FITS_PIECES = 1.6             # at most this many times their size
ALL_NEW_FIRST = 4.0           # like ALL_NEW, for the very first step
COLOUR_TOL = 16               # Lab distance for "same colour as the piece"
OUTLINE_SCALE = 1.2           # model compared with the parts box, in manuals with outlines
IN_CALLOUT = 0.5              # a piece is drawn in a callout if the model is this sure
DRAWING_FITS = 1.0            # a callout's whole drawing was found on the model
DRAWN_AT = (0.72, 0.8, 0.9, 1.0, 1.1, 1.22, 1.35)     # its size there
MIN_SURE_AT_TIP = 0.35        # near an arrow's tip there aren't many other places
MIN_SURE_LOOSE = 0.5
MIN_SURE_ARROW = 0.15         # below this, the app only shows about where the arrow points, as "maybe here"
FAR_FROM_TIP = 0.6            # how much less sure a spot is if it's a whole drawing away from the tip
NUM_RE = re.compile(r"^\d{1,3}$")


def _render(page: pymupdf.Page, z: float = Z) -> np.ndarray:
    z = z / page_text.scale(page)              # scanned pages are stored larger
    pix = page.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False, colorspace=pymupdf.csRGB)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _lab(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


def _dist2(a, b, weight=(1, 1, 1)) -> np.ndarray:
    """Squared colour distance per pixel. (Much faster than .sum(axis=2) over 3 values.)"""
    d = (a - b) ** 2
    if weight != (1, 1, 1):
        d = d * np.float32(weight)
    return d[..., 0] + d[..., 1] + d[..., 2]


class _Stop(Exception):
    """Another page is wanted more urgently."""


def _fill_holes(m):
    f = m.copy()
    cv2.floodFill(f, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 255)
    return m | cv2.bitwise_not(f)


# what the model judges a possible spot by, in the order of _possible()
TIP_FEATURES = ("own", "drawn", "best", "both", "away", "best_away", "fits", "at_drawing", "at_drawing_fits", "before",
                "patch", "alike", "alike_best", "new", "on_model", "size", "pieces", "recognised", "side", "off",
                "best_margin", "away_margin", "at_drawing_margin", "alike_margin")    # see _tip_spots()
FEATURES = ("fit", "edge", "new", "colour", "margin", "mix", "side", "area", "others", "texture", "pieces",
            "changed", "change_fits", "light", "copies", "spots", "rank", "scale", "side_fit", "fit_edge",
            "on_model", "shade", "tint", "lines", "ring", "not_compared",
            # from _alike(), over the cells the piece covers: worst, quarter, middle, three quarters, best
            "alike_0", "alike_25", "alike_50", "alike_75", "alike_100", "shade_50", "shade_75", "shade_100",
            "tint_25", "tint_50", "tint_75", "tint_100", "alike", "edge_drawn", "edge_weakest",
            "around_l", "around_a", "around_b", "alike_mean", "shade_diff", "filled")


def model_input(X, mean, spread) -> np.ndarray:
    """Rows of measurements as the model takes them: scaled, plus every pair multiplied,
    so that it can weigh combinations (a good fit says more for a big piece, say)."""
    Z = np.clip((np.atleast_2d(X) - np.asarray(mean)) / np.asarray(spread), -3, 3)
    a, b = np.triu_indices(Z.shape[1])
    return np.c_[Z, Z[:, a] * Z[:, b], np.ones(len(Z))]


def _look(C_img, C_m, box, p, m) -> list:
    """How a piece's picture p (mask m) compares with what is drawn in the box."""
    x, y, w, h = box
    there, model = C_img[y:y + h, x:x + w], C_m[y:y + h, x:x + w] > 0
    t = cv2.resize(p, (w, h))
    k = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    a, b = np.median(_lab(t)[k], axis=0), np.median(_lab(there)[k], axis=0)
    # the lines, blurred so that being a pixel off doesn't matter
    la, lb = (cv2.GaussianBlur(_edges(i), (0, 0), 2)[k] for i in (t, there))
    lines = float(np.corrcoef(la, lb)[0, 1]) if la.std() > 0 and lb.std() > 0 else 0.0
    # the piece's outline should be a line in the model too
    ring = (k ^ (cv2.erode(np.pad(k, 1).astype(np.uint8), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0))
    strong = cv2.dilate(_edges(there), np.ones((3, 3), np.uint8)) > 60
    return [float(model[k].mean()), min(abs(float(a[0] - b[0])) / 30, 3),
            min(float(np.hypot(*(a[1:] - b[1:]))) / 20, 3), lines, float(strong[ring].mean())]


SIDE, CELLS = 48, 6            # _alike() compares pictures of this size, in 6 x 6 cells


def _per_cell(a: np.ndarray) -> np.ndarray:
    n = SIDE // CELLS
    return a.reshape(CELLS, n, CELLS, n, *a.shape[2:]).sum((1, 3))


def _directions(img: np.ndarray, k: np.ndarray) -> tuple:
    """(how much line there is in each of 8 directions, per cell; line strength)"""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    m, a = np.hypot(x, y), ((np.arctan2(y, x) % np.pi) / np.pi * 8).astype(int) % 8
    return np.dstack([_per_cell(m * k * (a == d)) for d in range(8)]), m


def _alike(p, m, there) -> list:
    """Does the drawing show the piece's picture p (mask m)? Compared cell by cell, so
    that one part that doesn't match shows, even when most of it does."""
    p, there = (cv2.resize(i, (SIDE, SIDE), interpolation=cv2.INTER_AREA) for i in (p, there))
    k = (cv2.resize(m, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
    n = _per_cell(k)
    share = n / (SIDE // CELLS) ** 2
    on = share > 0.4
    if on.sum() < 3:
        on = share >= np.sort(share.ravel())[-3]
    near = cv2.dilate(k, np.ones((5, 5), np.uint8))
    (a, _), (b, strong) = _directions(p, near), _directions(there, near)
    alike = (a * b).sum(2) / (np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2) + 200)
    la, lb = _lab(p), _lab(there)
    d = _per_cell((lb - la) * k[..., None]) / np.maximum(n, 1)[..., None]
    diff = float(np.median(d[..., 0][on]))
    shade, tint = np.abs(d[..., 0] - diff), np.hypot(d[..., 1], d[..., 2])
    # the piece's edge should be a line, and what's around it something else
    edge = strong[cv2.dilate(k, np.ones((3, 3), np.uint8)) > cv2.erode(np.pad(k, 1), np.ones((3, 3), np.uint8))[1:-1, 1:-1]]
    ring = cv2.dilate(k, np.ones((7, 7), np.uint8)) > k
    around = np.abs(lb[ring].mean(0) - lb[k > 0].mean(0)) / 20 if ring.any() else np.zeros(3)
    return [float(v) for v in (
        *np.quantile(alike[on], (0, .25, .5, .75, 1)), *np.quantile(shade[on], (.5, .75, 1)),
        *np.quantile(tint[on], (.25, .5, .75, 1)),
        (a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-3),
        (edge > 40).mean() if len(edge) else 0, np.quantile(edge, .25) / 50 if len(edge) else 0, *around,
        (alike * share)[on].sum() / share[on].sum(), diff / 30, k.mean())]


def _edges(img: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    return np.minimum(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), 200)


def _overlap(a, b) -> float:
    """Shared part of two (x, y, w, h) boxes, relative to the smaller one."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h) / max(1, min(a[2] * a[3], b[2] * b[3]))


def _distance(point, box) -> float:
    """From a point to a box (x, y, w, h); 0 inside it."""
    (px, py), (x, y, w, h) = point, box
    return float(np.hypot(max(x - px, 0, px - x - w), max(y - py, 0, py - y - h)))


def _same_spot(a, b) -> bool:
    """Do two (x, y, w, h) boxes claim the same place? Not if one is much smaller: small
    pieces often sit on a bigger one from the same step."""
    small, big = sorted((a[2] * a[3], b[2] * b[3]))
    return _overlap(a, b) > 0.5 and small > SAME_SIZE * big


def _layout(lab: np.ndarray) -> tuple:
    """(background colour in Lab, panels) of a page. The panels are found first: on a
    textured page a big callout can cover more area than any one shade of the page."""
    found = _panels(lab)
    free = np.ones(lab.shape[:2], bool)
    for (x, y, w, h), _ in found:
        free[y:y + h, x:x + w] = False
    px = lab[::3, ::3][free[::3, ::3]]
    if len(px) < 500:
        px = lab[::3, ::3].reshape(-1, 3)
    q = (px / 8).astype(np.int32)
    keys = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    bg = np.median(px[keys == vals[counts.argmax()]], axis=0)
    # a big area in the page's own colour is a framed step, not a panel
    size = lab.shape[0] * lab.shape[1]
    return bg, [box for box, col in found if np.abs(col - bg).max() >= 8 or box[2] * box[3] <= 0.2 * size]


def _panels(lab: np.ndarray) -> list:
    """Parts boxes and sub-build callouts: flat areas with straight, upright sides.
    (The model is drawn at an angle, so its faces never look like that.)
    Returns [(box, colour)]."""
    lab = np.ascontiguousarray(lab[::2, ::2])        # half size is plenty
    H, W = lab.shape[:2]
    small = lab[::2, ::2].reshape(-1, 3)
    q = (small / 6).astype(np.int32)
    keys = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    out, seen = [], []
    for v in vals[np.argsort(-counts)][:30]:
        here = keys == v
        if here.mean() < 0.003:
            break                                    # the rest is rarer still
        col = np.median(small[here], axis=0)
        if any(np.abs(col - c).max() < 4 for c in seen):
            continue
        seen.append(col)
        # less than 7 apart in every channel (Lab values are whole, a median can end in .5)
        sel = cv2.inRange(lab, *(tuple(float(c) + s for c in col) for s in (-6.5, 6.5))) & 1
        # drop thin lines: a callout's pointer has the callout's colour
        sel = cv2.morphologyEx(sel, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, comp, st, _ = cv2.connectedComponentsWithStats(sel, connectivity=4)
        for c in range(1, n):
            x, y, w, h, area = st[c]
            if w < 20 or h < 15 or area < 0.3 * w * h or w * h > 0.6 * W * H \
                    or min(x, y, W - x - w, H - y - h) < 2:
                continue
            own = comp[y:y + h, x:x + w] == c
            r = min(7, w // 5, h // 5)              # rounded corners
            sides = (own[:3, r:w - r].any(0).mean(), own[-3:, r:w - r].any(0).mean(),
                     own[r:h - r, :3].any(1).mean(), own[r:h - r, -3:].any(1).mean())
            if min(sides) > 0.8:
                out.append(((2 * x, 2 * y, 2 * w, 2 * h), col))
    return out


def _is_turn_icon(img: np.ndarray, box) -> bool:
    """The "turn the model" sign: a small square panel with two arrows, which looks
    the same upside down."""
    x, y, w, h = box
    if not (22 * Z < w < 60 * Z and 0.8 < w / h < 1.25):
        return False
    g = cv2.cvtColor(img[y + 4:y + h - 4, x + 4:x + w - 4], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    a, b = g - g.mean(), cv2.flip(g, -1) - g.mean()
    d = float((a * a).sum())
    return d > 100 * g.size and float((a * b).sum()) / d > 0.75


def _frame(lab: np.ndarray, bg) -> tuple:
    """Width of a coloured page frame at the top, bottom, left and right (0: none)."""
    out = []
    for side in (lab, lab[::-1], lab.transpose(1, 0, 2), lab[:, ::-1].transpose(1, 0, 2)):
        rows = side[:side.shape[0] // 8, ::4]
        n = len(rows)
        col = np.median(rows[n // 8], axis=0)         # a little inside: the very edge can be cut
        if np.abs(col - bg).max() < 12:
            out.append(0)
            continue
        same = (np.abs(rows - col).max(axis=2) < 10).mean(axis=1) > 0.9
        same[:n // 8] = True
        out.append(int(n if same.all() else same.argmin()))
        if out[-1] == n:                              # as wide as we look: not a frame
            out[-1] = 0
    return tuple(out) if min(out) > 0 else (0, 0, 0, 0)    # one side alone: a shaded page


def _drop_dividers(m: np.ndarray) -> np.ndarray:
    """Without the long thin upright or level lines that part the steps of a page (also
    dashed ones). Drawings are solid, so their own long edges stay."""
    out = m.copy()
    for img, res in ((m, out), (m.T, out.T)):          # upright, then level
        img = np.ascontiguousarray(img)
        long = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((31, 1), np.uint8))
        long = cv2.morphologyEx(long, cv2.MORPH_OPEN, np.ones((int(0.3 * len(img)), 1), np.uint8))
        thick = cv2.morphologyEx(img, cv2.MORPH_OPEN, np.ones((1, 11), np.uint8))
        line = long & ~cv2.dilate(thick, np.ones((1, 5), np.uint8))
        res[cv2.dilate(line, np.ones((1, 5), np.uint8)) & ~thick > 0] = 0
    return out


def _model_mask(img: np.ndarray, page: pymupdf.Page, entries, lab, bg, panels) -> np.ndarray:
    """Pixels that belong to drawings (not the page background, text, parts boxes
    or sub-build callouts). Colours differ per manual, so they are measured."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 60, 140) > 0
    m = ((np.sqrt(_dist2(lab, bg)) > 34) | edges).astype(np.uint8) * 255
    for x, y, w, h in panels:
        m[max(0, y - 6):y + h + 6, max(0, x - 6):x + w + 6] = 0
    for e in entries:            # the parts box pictures themselves, in any case
        x0, y0, x1, y1 = (int(v * Z) for v in e.box)
        m[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6] = 0
    z = Z / page_text.scale(page)
    for w in page_text.words(page):
        x0, y0, x1, y1 = (int(v * z) for v in w[:4])
        m[max(0, y0 - 3):y1 + 3, max(0, x0 - 3):x1 + 3] = 0
    top, bottom, left, right = (max(int(14 * Z), f + 6 if f else 0)    # bleed from the next page
                                for f in _frame(lab, bg))
    m[:top], m[-bottom:], m[:, :left], m[:, -right:] = 0, 0, 0, 0
    return _drop_dividers(m)


# ------------------------------------------------------------ printed outlines
# Some manuals draw a thin red line around the pieces a step adds.

def _red_lines(img: np.ndarray, panels) -> np.ndarray:
    """Thin red lines outside parts boxes and callouts (0/1). Red pieces are left out."""
    b, g, r = (img[..., k].astype(np.int16) for k in range(3))
    red = ((r > 120) & (r - np.maximum(g, b) > 60) & (np.abs(g - b) < 45)).astype(np.uint8)
    solid = cv2.dilate(cv2.erode(red, np.ones((5, 5), np.uint8)), np.ones((11, 11), np.uint8))
    thin = red & (1 - solid)
    for x, y, w, h in panels:
        thin[max(0, y - 4):y + h + 4, max(0, x - 4):x + w + 4] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(thin, np.ones((3, 3), np.uint8)))
    big = np.maximum(st[:, 2], st[:, 3]) >= 9
    big[0] = False
    return thin & big[lab].astype(np.uint8)


def _outlined(lines: np.ndarray) -> tuple:
    """Areas inside the outlines, small gaps bridged: (closed ones, open ones), 0/1.
    An outline stays open where another piece covers it; its convex shape is used then."""
    closed, left, pad = np.zeros_like(lines), lines.copy(), 40
    for k in (3, 7, 13, 21, 31):
        c = cv2.morphologyEx(np.pad(left, pad), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        f = (_fill_holes(c * 255)[pad:-pad, pad:-pad] > 0).astype(np.uint8)
        f = cv2.morphologyEx(f, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(f)
        big = st[:, 4] >= 150
        big[0] = False
        closed |= big[lab].astype(np.uint8)
        left &= 1 - cv2.dilate(closed, np.ones((9, 9), np.uint8))
    openn = np.zeros_like(lines)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(left, np.ones((13, 13), np.uint8)))
    for c in range(1, n):
        x, y, w, h, _ = st[c]
        pts = cv2.findNonZero(((lab[y:y + h, x:x + w] == c) & (left[y:y + h, x:x + w] > 0)).astype(np.uint8))
        if pts is None or len(pts) < 12:
            continue
        if min(cv2.minAreaRect(pts)[1]) < 8:           # straight: an arrow
            continue
        cv2.fillConvexPoly(openn, cv2.convexHull(pts) + np.int32([[x, y]]), 1)
    return closed, openn & (1 - closed)


def _net_input(C_img, box, p, m) -> np.ndarray:
    """What the image network looks at: the piece's picture, its mask, what is drawn in
    the box, and the same with a quarter of the box around it (SIDE x SIDE x 10)."""
    x, y, w, h = box
    mx, my, (H, W) = w // 4, h // 4, C_img.shape[:2]
    y0, y1, x0, x1 = y - my, y + h + my, x - mx, x + w + mx
    wide = cv2.copyMakeBorder(C_img[max(0, y0):y1, max(0, x0):x1], max(0, -y0), max(0, y1 - H),
                              max(0, -x0), max(0, x1 - W), cv2.BORDER_REPLICATE)
    small = lambda a: cv2.resize(a, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(m, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST) > 0
    return np.dstack([small(p), mask.astype(np.uint8) * 255, small(C_img[y:y + h, x:x + w]), small(wide)])


class WhereAdded:
    """Estimates, per page, where each parts-box entry's piece went on the model.
    Thread-safe; opens its own copies of the PDFs."""

    def __init__(self, paths: list[str], entries, threads: int = 0, scales: Optional[dict] = None):
        """scales: {(book, page): how much larger than usual that page is stored} for
        scanned pages. Everything in here is in the usual size; page() converts back."""
        self.paths = paths
        self._docs = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max(1, min(4, threads or (os.cpu_count() or 2) - 1)))
        self._wanted = None               # the page asked for last, while it waits
        self._working = None              # the page being worked on
        self._ahead = 0                   # counts look_ahead() calls: only the latest goes on
        self._pages = {}                  # (book, page) -> (img, mask, numbers)
        self._arrows = {}                 # (book, page) -> what _read_arrows() found
        self._turns = {}                  # (book, page) -> "turn the model" signs (px)
        self._outlines = {}               # (book, page) -> areas in printed outlines
        self._has_outlines = {}           # book -> does it print them?
        self._num_size = {}               # book -> font sizes of step numbers
        self._step_nums = {}              # (book, page) -> step numbers on it
        self._by_page = {}
        self._scales = scales or {}
        self._real_id = {}                # id(usual size copy) -> id(entry)
        for e in entries:
            z = self._scales.get((e.book, e.page), 1.0)
            if z > 1:
                own = copy.copy(e)
                own.box, own.label = tuple(v / z for v in e.box), tuple(v / z for v in e.label)
                self._real_id[id(own)] = id(e)
                e = own
            self._by_page.setdefault((e.book, e.page), []).append(e)
        self.cache = {}                   # (book, page) -> {id(entry): [boxes in pt]}
        self.maybe = {}                   # the same for spots the model isn't sure about
        self._net = None                  # the image network, once it's needed (False: there is none)
        self._unsure = {}                 # those of the step being worked on, in its picture
        self._areas = set()               # ids of entries where that's the area around all of a callout's pieces

    # ------------------------------------------------------------ pages
    def _doc(self, book):
        if book not in self._docs:
            self._docs[book] = pymupdf.open(self.paths[book])
        return self._docs[book]

    def _step_sizes(self, book) -> list:
        """Font sizes of the step numbers: the big number size that counts up most
        steadily over the pages with parts boxes, and the similar one of sub-models
        with steps of their own. (Sub-steps have no parts box above their number.)"""
        if book not in self._num_size:
            doc, seen, boxed = self._doc(book), {}, Counter()
            self._scan_heights(book)
            pages = sorted(i for b, i in self._by_page if b == book)
            for i in pages[::max(1, len(pages) // 120)] if len(pages) > 240 else pages:
                for n, size, bb in self._numbers(doc[i], None):
                    if size >= 14:
                        seen.setdefault(round(size), []).append(n)
                        boxed[round(size)] += any(-5 < bb[1] - e.box[3] < 30 and -30 < e.box[0] - bb[0] < 150
                                                  for e in self._by_page[(book, i)])
            runs = {z: sum(n + 1 in set(ns) for n in set(ns)) for z, ns in seen.items()}
            best = max(runs, key=lambda z: (runs[z], z)) if runs else None
            self._num_size[book] = [z for z in runs if 0.7 * best <= z <= 1.45 * best and runs[z] >= 1
                                    and (z == best or boxed[z] >= max(5, 0.2 * len(seen[z])))] if best and runs[best] else []
        return self._num_size[book]

    def _steps_on(self, book, i) -> list:
        """The step numbers on a page: [(number, bbox)]."""
        key = (book, i)
        if key not in self._step_nums:
            page, sizes = self._doc(book)[i], self._step_sizes(book)
            self._step_nums[key] = [(n, bb) for n, size, bb in self._numbers(page, None)
                                    if any(abs(size - z) < 1.01 for z in sizes)]
        return self._step_nums[key]

    def _scan_heights(self, book):
        """On scanned pages the height of a number is only measured: 34, 35 or 36 is the
        same print size. {book: [(from, to, size)]}"""
        heights = sorted({w[3] - w[1] for b, i in self._scales if b == book
                          for w in self._scan_numbers(self._doc(b)[i])})
        groups = []
        for h in heights:
            if groups and h < 1.05 * groups[-1][-1] and h < 1.25 * groups[-1][0]:
                groups[-1].append(h)
            else:
                groups.append([h])
        self._heights = {**getattr(self, "_heights", {}), book: [(g[0], g[-1], float(np.mean(g))) for g in groups]}

    @staticmethod
    def _scan_numbers(page) -> list:
        z = page_text.scale(page)
        return [(*(v / z for v in w[:4]), w[4]) for w in page_text.words(page)
                if NUM_RE.match(w[4]) and w[5] != page_text.BADGE]

    def _numbers(self, page, size):
        out = []
        if page_text.is_scan(page):
            sizes = [s for groups in getattr(self, "_heights", {}).values() for s in groups]
            for *bb, text in self._scan_numbers(page):
                h = bb[3] - bb[1]
                h = min((s for a, b, s in sizes if a - 0.01 <= h <= b + 0.01), key=lambda s: abs(s - h), default=h)
                if size is None or abs(h - size) < 1.01:
                    out.append((int(text), h, tuple(bb)))
            return out
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                for s in line["spans"]:
                    if NUM_RE.match(s["text"].strip()) and (size is None or abs(s["size"] - size) < 1.01):
                        out.append((int(s["text"]), s["size"], s["bbox"]))
        return out

    def _page(self, book, i):
        key = (book, i)
        if key not in self._pages:
            page = self._doc(book)[i]
            nums = self._steps_on(book, i)
            img = _render(page)
            lab = _lab(img)
            bg, panels = _layout(lab)
            self._pages[key] = (img, _model_mask(img, page, self._by_page.get(key, ()), lab, bg, panels), nums)
            self._turns[key] = [p for p in panels if _is_turn_icon(img, p)]
            if self._prints_outlines(book):
                self._outlines[key] = _outlined(_red_lines(img, panels))
            if len(self._pages) > 12:          # keep memory small
                old = next(iter(self._pages))
                self._pages.pop(old)
                self._outlines.pop(old, None)     # always together with its page
        return self._pages[key]

    def _prints_outlines(self, book) -> bool:
        """Does this manual outline the new pieces in red? Red arrows and red pieces
        are in many manuals, so it has to be so on most of the sampled pages."""
        if book not in self._has_outlines:
            pages = sorted(i for b, i in self._by_page if b == book)
            if any(b == book for b, _ in self._scales):
                pages = []                      # scanned: older than the outlines
            sample = [pages[int((k + 0.5) * len(pages) / 12)] for k in (3, 8, 5, 10, 1, 6, 9, 2, 7, 4, 11, 0)] \
                if len(pages) >= 12 else pages
            yes = seen = 0
            for i in sample:
                img = _render(self._doc(book)[i])
                closed, _ = _outlined(_red_lines(img, _layout(_lab(img))[1]))
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                red = ((hsv[..., 0] < 8) | (hsv[..., 0] > 172)) & (hsv[..., 1] > 130)
                n, lab, st, _ = cv2.connectedComponentsWithStats(closed)
                share = np.bincount(lab[red], minlength=n) / np.maximum(st[:, 4], 1)
                yes += int(st[1:, 4][share[1:] < 0.35].sum() > 300)
                seen += 1
                if seen >= 5 and (yes <= seen // 5 or yes >= 0.8 * seen):
                    break                       # clear enough
            self._has_outlines[book] = seen > 0 and yes > 0.5 * seen
        return self._has_outlines[book]

    def _in_outlines(self, book, i, n, ents, region) -> dict:
        """Spots of a step's pieces from the outlines printed around them."""
        x0, y0, x1, y1 = region
        closed, openn = (a[y0:y1, x0:x1] for a in self._outlines[(book, i)])
        img = self._page(book, i)[0]
        if len(ents) == 1:                      # everything outlined is this piece
            e, areas = ents[0], []
            for a in (closed, openn):
                k, _, st, _ = cv2.connectedComponentsWithStats(a)
                areas += [tuple(int(v) for v in st[c][:4]) for c in range(1, k) if st[c][4] >= 150]
            _, _, (ph, pw) = self._piece(img, e)
            areas = [b for b in areas if np.hypot(b[2], b[3]) >= 0.4 * np.hypot(ph, pw)]
            areas.sort(key=lambda b: -b[2] * b[3])
            return {id(e): areas[:e.count // e.times]} if areas else {}
        area = (closed | openn) * 255
        return self._spots(img, ents, img[y0:y1, x0:x1], self._page(book, i)[1][y0:y1, x0:x1], area,
                           OUTLINE_SCALE, x0, y0, False)

    def _region(self, book, i, n):
        """Bounding box (px) of step n's model picture: the drawings right of and
        below its number that are closer to it than to any other step number."""
        img, m, nums = self._page(book, i)
        num = next(bb for k, bb in nums if k == n)
        k = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        cnt, lab, st, _ = cv2.connectedComponentsWithStats(k)
        keep = np.zeros_like(m)

        def dist(bb, cx, cy):
            nx, ny = bb[0] * Z, bb[1] * Z
            return np.hypot(cx - nx, cy - ny) if cx >= nx - 20 and cy >= ny - 20 else 1e9
        for smallest in (3000, 700):         # tiny drawings only if there's nothing else
            for c in range(1, cnt):
                x, y, w, h, a = st[c]
                if a < smallest:
                    continue
                cx, cy = x + w / 2, y + h / 2
                mine = dist(num, cx, cy)
                if mine < 1e9 and all(mine <= dist(bb, cx, cy) for kk, bb in nums if kk != n):
                    keep[lab == c] = 255
            if keep.any():
                break
        if not keep.any():
            return None
        ys, xs = np.nonzero(keep)
        pad = 40
        H, W = m.shape
        return (max(0, xs.min() - pad), max(0, ys.min() - pad),
                min(W, xs.max() + 1 + pad), min(H, ys.max() + 1 + pad))

    # ------------------------------------------------------------ matching
    @staticmethod
    def _align(prev_m, cur_m):
        """Best scale + shift of the previous picture inside the current one."""
        half = lambda m: cv2.resize(cv2.GaussianBlur(m, (0, 0), 2), None, fx=0.5, fy=0.5,
                                    interpolation=cv2.INTER_AREA).astype(np.float32)
        pe, ce = half(prev_m), half(cur_m)          # half size: several times faster
        best = None
        for s in (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3):
            t = cv2.resize(pe, None, fx=s, fy=s)
            if t.shape[0] >= ce.shape[0] + 100 or t.shape[1] >= ce.shape[1] + 100:
                continue
            pad = 60
            big = cv2.copyMakeBorder(ce, pad + t.shape[0], pad + t.shape[0], pad + t.shape[1],
                                     pad + t.shape[1], cv2.BORDER_CONSTANT, 0)
            r = cv2.matchTemplate(big, t, cv2.TM_CCORR_NORMED)
            _, v, _, loc = cv2.minMaxLoc(r)
            if best is None or v > best[0]:
                best = (v, s, 2 * (loc[0] - pad - t.shape[1]), 2 * (loc[1] - pad - t.shape[0]))
        return best

    @staticmethod
    def _align_details(P_img, C_img, P_m, C_m):
        """Line up two pictures by many small details (stud patterns, corners), which
        also works when the model is shifted, zoomed or cut off by the page.
        Returns (share of details that agree, scale, dx, dy) or None."""
        grey = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        near = lambda m: cv2.dilate(m, np.ones((5, 5), np.uint8))
        sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.02)
        kp, dp = sift.detectAndCompute(grey(P_img), near(P_m))
        kc, dc = sift.detectAndCompute(grey(C_img), near(C_m))
        if dp is None or dc is None or len(kp) < 20 or len(kc) < 20:
            return None
        pairs = cv2.BFMatcher().knnMatch(dc, dp, k=2)
        good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.8 * m[1].distance
                and abs((kc[m[0].queryIdx].angle - kp[m[0].trainIdx].angle + 180) % 360 - 180) < 12]
        if len(good) < MIN_DETAILS:
            return None
        a = np.float32([kp[m.trainIdx].pt for m in good])
        b = np.float32([kc[m.queryIdx].pt for m in good])
        M, ok = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.5,
                                            maxIters=5000, confidence=0.999)
        if M is None:
            return None
        s, turn, n = float(np.hypot(M[0, 0], M[1, 0])), np.degrees(np.arctan2(M[1, 0], M[0, 0])), int(ok.sum())
        if n < MIN_DETAILS or n < 0.3 * len(good) or abs(turn) > 1.5 or not 0.4 < s < 2.5:
            return None
        return n / len(good), s, float(M[0, 2]), float(M[1, 2])

    @staticmethod
    def _changed(P_img, C_img, P_m, C_m, s, dx, dy):
        H, W = C_m.shape
        M = np.float32([[s, 0, dx], [0, s, dy]])
        wp = cv2.warpAffine(P_img, M, (W, H), borderValue=tuple(float(v) for v in np.median(C_img[C_m == 0], axis=0)) if (C_m == 0).any() else 0)
        closed = lambda m: _fill_holes(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)))
        support = closed(C_m) & cv2.dilate(cv2.warpAffine(closed(P_m), M, (W, H)), np.ones((61, 61), np.uint8))
        a, b = _lab(cv2.GaussianBlur(C_img, (3, 3), 0)), _lab(cv2.GaussianBlur(wp, (3, 3), 0))
        best = None
        for oy in (-2, 0, 2):                 # tolerate a little misalignment
            for ox in (-2, 0, 2):
                sh = np.roll(np.roll(b, oy, 0), ox, 1)
                d = _dist2(a, sh, (0.6, 1, 1))
                best = d if best is None else np.minimum(best, d)
        new = ((np.sqrt(best) > 28) & (support > 0)).astype(np.uint8) * 255
        new = cv2.morphologyEx(new, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        new = cv2.morphologyEx(new, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(new)
        out = np.zeros_like(new)
        for c in range(1, n):
            if st[c][4] >= 150:
                out[lab == c] = 255
        return out

    @staticmethod
    def _piece(page_img, e):
        """The piece's colour (Lab) and size in pixels, cut from its parts box.
        (The saved index keeps no pictures, so this reads the page.)"""
        x0, y0, x1, y1 = (int(round(v * Z)) for v in e.box)
        crop = page_img[max(0, y0):y1, max(0, x0):x1]
        if crop.size == 0:
            return None, 0, (1, 1)
        lab = _lab(crop)
        border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        bg = np.median(border, axis=0)                     # the parts box's light blue
        piece = np.sqrt(((lab - bg) ** 2).sum(2)) > 22
        px = lab[piece]
        if len(px) < 10:
            return None, 0, (1, 1)
        L = px[:, 0]
        return np.median(px[L <= np.percentile(L, 85)], axis=0), int(piece.sum()), crop.shape[:2]   # without stud highlights

    def _candidates(self, C_img, changed, e, scale, page_img):
        """Spots in the changed area with the piece's colour: (expected size, [(box, size)])."""
        col, area, (ph, pw) = self._piece(page_img, e)
        if col is None:
            return 0, []
        d = np.sqrt((((_lab(C_img) - col) / np.float32([1.8, 1, 1])) ** 2).sum(2))
        raw = (d < COLOUR_TOL) & (changed > 0)
        m = raw.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        filled = np.bincount(lab[raw], minlength=n)       # pixels that really have the colour
        longer = max(ph, pw) / max(1, min(ph, pw)) * 2.2   # an arrow's shaft is much thinner
        expected = area * scale * scale
        return expected, [(tuple(st[c][:4]), int(st[c][2] * st[c][3])) for c in range(1, n)
                          if st[c][4] >= 120 and st[c][2] * st[c][3] >= 0.25 * expected
                          and min(st[c][2], st[c][3]) >= 0.35 * scale * min(ph, pw)       # slivers
                          and max(st[c][2], st[c][3]) <= longer * min(st[c][2], st[c][3])
                          and filled[c] >= 0.12 * expected
                          # black outlines of a light piece aren't a dark piece
                          and filled[c] >= 0.25 * area / (ph * pw) * st[c][2] * st[c][3]
                          and np.hypot(st[c][2], st[c][3]) >= 0.45 * scale * np.hypot(ph, pw)]

    @staticmethod
    def _assign(ents, cands):
        """Give each spot to one piece. Pieces of the same colour share spots, so a
        spot goes to the piece whose size fits it best; spots much bigger than the
        pieces could fill are dropped."""
        owner = {}
        for k, (expected, spots) in enumerate(cands):
            for box, size in spots:
                fit = abs(np.log(size / max(expected, 1)))
                if box not in owner or fit < owner[box][1]:
                    owner[box] = (k, fit)
        out = {}
        for k, e in enumerate(ents):
            expected, spots = cands[k]
            mine = [(box, size) for box, size in spots if owner[box][0] == k
                    and size <= expected * max(1, e.count // e.times) * 2.5]
            if not mine or len(spots) > max(2, 2 * (e.count // e.times)):    # that colour is all over: unsure
                continue
            mine.sort(key=lambda bs: -bs[1])
            out[id(e)] = [box for box, _ in mine[:max(1, e.count // e.times)]]
        return out

    @staticmethod
    def _cutout(img, e):
        """(picture, mask) of the piece alone, cut from its parts box; None if unclear."""
        x0, y0, x1, y1 = (int(round(v * Z)) for v in e.box)
        p = img[max(0, y0):y1, max(0, x0):x1]
        lab = _lab(p)
        border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        m = (np.sqrt(((lab - np.median(border, axis=0)) ** 2).sum(2)) > 14).astype(np.uint8)
        m = (_fill_holes(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) * 255) > 0).astype(np.uint8)
        n, comp, st, _ = cv2.connectedComponentsWithStats(m)
        if n < 2:
            return None
        c = 1 + int(st[1:, 4].argmax())
        x, y, w, h = st[c][:4]
        return p[y:y + h, x:x + w], (comp[y:y + h, x:x + w] == c).astype(np.uint8)

    def _possible(self, C_img, C_m, changed, e, ents, scale, img, compared=True, cut=None) -> list:
        """Possible spots of a piece, best first: [(box in C_img, measurements, pictures
        for the image network)]. Its own
        picture is slid over the changed area at every likely size, as it is and mirrored:
        that's about how a piece looks when it's placed a quarter turn from there."""
        cut, (col, area, _) = cut or self._cutout(img, e), self._piece(img, e)
        on = np.argwhere(changed > 0)
        if cut is None or col is None or min(cut[0].shape[:2]) < 8 or not len(on):
            return []
        pics = [cut, tuple(np.ascontiguousarray(a[:, ::-1]) for a in cut)]
        p, m = cut
        w3, copies = np.float32([1.8, 1, 1]), max(1, e.count // e.times)
        (ya, xa), (yb, xb) = np.maximum(on.min(0) - 14, 0), on.max(0) + 14
        win = C_img[ya:yb, xa:xb]
        def near(im):
            d = ((_lab(im) - col) / w3) ** 2
            return (np.sqrt(d[..., 0] + d[..., 1] + d[..., 2]) < COLOUR_TOL).astype(np.float32)
        new, same_col = (changed[ya:yb, xa:xb] > 0).astype(np.float32), near(win)
        edges, winf = _edges(win), win.astype(np.float32)

        def search(z, side):
            found = []
            t = cv2.resize(pics[side][0], None, fx=z, fy=z)
            k = cv2.resize(pics[side][1], (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.float32)
            h, w = k.shape
            if h >= win.shape[0] or w >= win.shape[1] or min(h, w) < 8:
                return found
            size = k.sum()
            fit = cv2.matchTemplate(winf, t.astype(np.float32), cv2.TM_CCOEFF_NORMED, mask=np.dstack([k] * 3))
            edge = cv2.matchTemplate(edges, _edges(t), cv2.TM_CCOEFF_NORMED, mask=k)
            fit[~np.isfinite(fit)] = 0
            edge[~np.isfinite(edge)] = 0
            isnew = cv2.matchTemplate(new, k, cv2.TM_CCORR) / size
            colour = cv2.matchTemplate(same_col, k, cv2.TM_CCORR) / size
            colour = np.minimum(colour / max(float(near(t)[k > 0].mean()), 0.05), 1.5)
            mix = fit + 0.6 * edge + 0.5 * np.minimum(colour, 1) + 0.4 * isnew
            if z in TRUE_SIZE:
                mix += TRUE_SIZE_BONUS
            mix -= MIRRORED_NEEDS * side
            mix[isnew < 0.25] = -9
            for _ in range(3):
                _, v, _, (x, y) = cv2.minMaxLoc(mix)
                if v < 0.5:
                    break
                found.append((v, z, (int(x + xa), int(y + ya), w, h),
                              [float(a[y, x]) for a in (fit, edge, isnew, colour)], pics[side]))
                mix[max(0, y - h // 2):y + h // 2 + 1, max(0, x - w // 2):x + w // 2 + 1] = -9
            return found
        tries = [(z, s) for z in sorted({*SCALES, *TRUE_SIZE}) for s in (0, 1)]
        found = [f for fs in self._pool.map(lambda t: search(*t), tries) for f in fs]
        found.sort(key=lambda f: -f[0])
        best = []
        for f in found:
            if not any(_overlap(f[2], o[2]) > 0.5 for o in best):
                best.append(f)
        best = best[:copies + 3]
        if not best:
            return []
        log = lambda v: float(np.log(max(v, 1e-3)))
        others = sum(1 for o in ents if o is not e and (c := self._piece(img, o)[0]) is not None
                     and np.linalg.norm((c - col) / w3) < COLOUR_TOL)
        g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(float)
        inner = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
        n_new = float((changed > 0).sum())
        out = []
        for r, (v, z, box, (fit, edge, isnew, colour), pic) in enumerate(best):
            rest = [o[0] for o in best[copies:]] if r < copies else [best[0][0]]
            short = min(box[2:])
            out.append((box, [
                fit, edge, isnew, colour, v - (max(rest) if rest else 0.5), v, log(short),
                log(float(m.sum()) * z * z), min(others, 3), float(g[inner].std()) / 50 if inner.any() else 0.0,
                log(len(ents)), min(n_new / max(1, int((C_m > 0).sum())), 1),
                min(max(log(n_new / max(1, self._pieces_size(img, ents) * scale * scale)), -2), 2),
                float(col[0]) / 100, log(copies), min(len(best), 5) / 5, float(r < copies),
                abs(log(z) - 0.1), log(short) * fit, fit * edge,
                *_look(C_img, C_m, box, *pic), float(not compared),
                *_alike(*pic, C_img[box[1]:box[1] + box[3], box[0]:box[0] + box[2]])],
                _net_input(C_img, box, *pic)))
        return out

    def _not_compared(self, img, ents, C_img, C_m) -> dict:
        """Like _spots(), for a step that can't be compared with an earlier one (the model
        was turned, say): the trained model judges spots on the whole drawing."""
        out = {}
        for e in ents if spot_model else []:
            boxes = self._learned(C_img, C_m, C_m, e, ents, 1.0, img,
                                  [b for v in out.values() for b in v], compared=False)
            if boxes:
                out[id(e)] = boxes
        return out

    def _judged(self, C_img, C_m, changed, e, ents, scale, img, compared=True, cut=None) -> list:
        """_possible() spots with how sure the trained model is: [(box, 0 to 1)].
        cut: another (picture, mask) of the piece than the one in its parts box."""
        self._check()
        spots = self._possible(C_img, C_m, changed, e, ents, scale, img, compared, cut)
        if not spots:
            return []
        score = model_input([f for _, f, _ in spots], spot_model.MEAN, spot_model.SPREAD) @ spot_model.WEIGHTS
        seen = self._seen([pics for _, _, pics in spots])
        if seen is not None:            # the two judge by different things: together they're right more often
            score = (np.clip(score, -9, 9) + seen) / 2
        return [(box, float(1 / (1 + np.exp(-v)))) for (box, _, _), v in zip(spots, score)]

    def _seen(self, pics) -> Optional[np.ndarray]:
        """What the image network thinks of possible spots (over 0: right), or None without one."""
        if self._net is None:
            try:
                with open(NET_FILE, "rb") as fh:
                    self._net = cv2.dnn.readNetFromONNX(np.frombuffer(fh.read(), np.uint8))
            except (OSError, cv2.error):
                self._net = False
        if not self._net:
            return None
        x = np.stack(pics).transpose(0, 3, 1, 2).astype(np.float32) / 255
        out = []
        for a in x:                     # as it is and mirrored
            self._net.setInput(np.stack([a, a[:, :, ::-1]]))
            out.append(float(self._net.forward().mean()))
        return np.array(out)

    def _sub_steps(self, book, i, nums) -> Optional[tuple]:
        """(step, its sub-steps) if the page has one step with all the parts above its big
        number, and only smaller numbers 1, 2, 3... with drawings. Else None."""
        ents = self._by_page.get((book, i), [])
        if len(nums) < 3 or not ents:
            return None
        n, bb = max(nums, key=lambda t: t[1][3] - t[1][1])
        subs = [t for t in nums if t[1] is not bb]
        if sorted(k for k, _ in subs) != list(range(1, len(subs) + 1)) \
                or max(b[3] - b[1] for _, b in subs) > 0.95 * (bb[3] - bb[1]) \
                or any(e.box[3] > bb[1] + 5 or any(b[1] < e.box[3] and b[0] < e.box[0] for _, b in subs) for e in ents) \
                or n in dict(subs) or self._region(book, i, n):
            return None
        return n, sorted(k for k, _ in subs)

    def _in_sub_steps(self, book, i, ents, nums, subs) -> list:
        """A step's pieces when only its sub-steps have drawings: each piece is looked for
        in what every sub-step adds. [(region, {id(entry): boxes}, the same less sure)]"""
        img, m, _ = self._page(book, i)
        found = {id(e): [] for e in ents}
        for n in subs:
            b = self._region(book, i, n)
            if not b:
                continue
            C_img, C_m = img[b[1]:b[3], b[0]:b[2]], m[b[1]:b[3], b[0]:b[2]]
            new = (C_m, 1.0) if n == 1 else None if self._turned(book, i, n, nums) else \
                self._compare(book, i, n, C_img, C_m, self._pieces_size(img, ents))
            compared, new = new is not None, new or (C_m, 1.0)
            for e in ents:
                copies = max(1, e.count // e.times)
                found[id(e)] += [(sure, b, box) for box, sure in
                                 self._judged(C_img, C_m, new[0], e, [e], new[1], img, compared)[:copies]]
        out, taken = [], []
        # the surest first: a spot can only be one piece
        for sure, e, b, box in sorted(((s, e, b, o) for e in ents for s, b, o in found[id(e)]), key=lambda t: -t[0]):
            mine = [t for t in out if t[1] is e]
            if sure < MIN_MAYBE_SUB or len(mine) >= max(1, e.count // e.times) or sure < MIN_SURE_SUB and mine \
                    or any(b == tb and _overlap(box, o) > 0.5 for tb, o in taken):
                continue
            out.append((sure, e, b, box))
            taken.append((b, box))
        return [(b, {id(e): [box]}, {}) if s >= MIN_SURE_SUB else (b, {}, {id(e): [box]}) for s, e, b, box in out]

    def _learned(self, C_img, C_m, changed, e, ents, scale, img, taken, compared=True, have=()) -> list:
        """Spots the trained model is sure about, for a piece the rules found no spot for,
        or not enough of them (have: those they found).
        If it's less sure about its first guess, that goes to self._unsure."""
        out, copies = [], max(1, e.count // e.times) - len(have)
        for k, (box, sure) in enumerate(self._judged(C_img, C_m, changed, e, ents, scale, img, compared)):
            if sure < MIN_MAYBE or any(_same_spot(box, o) for o in taken) or any(_overlap(box, o) > 0.5 for o in [*out, *have]):
                continue
            if sure >= MIN_SURE:        # the next guesses count, too, if a better one is taken
                if len(out) == copies:
                    break
                out.append(box)
            elif k == 0 and not have:   # only first guesses were checked to be right often enough
                self._unsure[id(e)] = [box]
        return out

    def _spots(self, img, ents, C_img, C_m, changed, scale, x0, y0, overrule=True) -> dict:
        """{id(entry): [boxes in C_img]} for the pieces of a step. x0, y0: C_img on the page."""
        cands = [self._candidates(C_img, changed, e, scale, img) for e in ents]
        out = self._confirm(img, ents, self._assign(ents, cands), x0, y0)
        # A single piece can only be in one place. If the trained model is sure about another
        # one and doubts this one, it's right more often than the rules. (With several copies
        # both can be right.)
        for e in ents if overrule and spot_model else []:
            if id(e) not in out or e.count // e.times > 1:
                continue
            o = out[id(e)][0]
            judged = self._judged(C_img, C_m, changed, e, ents, scale, img)
            box, sure = max(judged, key=lambda j: j[1], default=(None, 0))
            here = max((s for b, s in judged if _overlap(b, o) > 0.6
                        and 0.45 < b[2] * b[3] / max(1, o[2] * o[3]) < 2.2), default=0)
            if sure >= MIN_SURE and here < 0.5 and _overlap(box, o) < 0.3 \
                    and not any(_overlap(box, b) > 0.5 for k, v in out.items() if k != id(e) for b in v):
                out[id(e)] = [box]
        for e in ents:
            if id(e) not in out and spot_model:
                boxes = self._learned(C_img, C_m, changed, e, ents, scale, img,
                                      [b for v in out.values() for b in v])
                if boxes:
                    out[id(e)] = boxes
        # the rules often find only some of a piece's copies
        for e in ents if spot_model else []:
            have = out.get(id(e), [])
            if have and len(have) < e.count // e.times:
                out[id(e)] = have + self._learned(C_img, C_m, changed, e, ents, scale, img,
                                                  [b for k, v in out.items() if k != id(e) for b in v], have=have)
        return out

    def _shape_fit(self, img, e, box) -> float:
        """How well the piece's own picture fits somewhere around a spot (px), at any
        likely scale. Low when the piece is placed the other way round, too."""
        cut = self._cutout(img, e)
        if cut is None:
            return 0.0
        p, m = cut
        bx, by, bw, bh = box
        cx, cy, r, best = bx + bw // 2, by + bh // 2, 12 + max(bw, bh) // 3, 0.0
        for z in SCALES:
            t = cv2.resize(p, None, fx=z, fy=z).astype(np.float32)
            k = cv2.resize(m, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.float32)
            h, w = k.shape
            win = img[max(0, cy - h // 2 - r):cy + h // 2 + r, max(0, cx - w // 2 - r):cx + w // 2 + r].astype(np.float32)
            if min(h, w) < 6 or win.shape[0] <= h or win.shape[1] <= w:
                continue
            fit = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED, mask=np.dstack([k] * 3))
            best = max(best, float(fit[np.isfinite(fit)].max(initial=0)))
        return best

    def _confirm(self, img, ents, found: dict, x0, y0) -> dict:
        """Where a step adds several pieces of nearly the same colour, keep only the
        spots that also have the piece's shape. x0, y0: where the spots' picture starts."""
        cols = [self._piece(img, e)[0] for e in ents]
        out = {}
        for k, e in enumerate(ents):
            boxes = found.get(id(e), [])
            if boxes and any(j != k and c is not None and np.linalg.norm((c - cols[k]) / np.float32([1.8, 1, 1]))
                             < COLOUR_TOL for j, c in enumerate(cols)):
                boxes = [b for b in boxes if self._shape_fit(img, e, (b[0] + x0, b[1] + y0, b[2], b[3])) >= MIN_SHAPE]
            if boxes:
                out[id(e)] = boxes
        return out

    # ------------------------------------------------------------ arrows
    def _read_arrows(self, book, i) -> tuple:
        """(callouts with arrows, coloured arrows outside callouts) of a page, in its pixels.
        A callout is (box, [(tip, direction)], (picture, mask), its main drawing or None);
        that's the drawing of the last sub-step, and what the arrow's end looks like."""
        key = (book, i)
        if key in self._arrows:
            return self._arrows[key]
        page, (img, _, _) = self._doc(book)[i], self._page(book, i)
        panels = _layout(_lab(img))[1]
        ents = [((e.box[0] + e.box[2]) / 2 * Z, (e.box[1] + e.box[3]) / 2 * Z) for e in self._by_page.get(key, [])]
        inside = lambda p, b, more=0: b[0] - more < p[0] < b[0] + b[2] + more and b[1] - more < p[1] < b[1] + b[3] + more
        boxes = [p for p in panels if not _is_turn_icon(img, p) and not any(inside(e, p, 3) for e in ents)]
        big, q = _render(page, arrows.K), arrows.K / Z
        larger = lambda b: tuple(int(v * q) for v in b)
        callouts = []
        if boxes:
            z = Z / page_text.scale(page)
            words = [(*(v * z for v in w[:4]), w[4]) for w in page_text.words(page)]
            for box, tips in zip(boxes, arrows.callout_tips(big, [larger(p) for p in panels], [larger(p) for p in boxes])):
                tips = [((t[0] / q, t[1] / q), d) for t, d in tips]
                tips = [t for t in tips if not any(inside(t[0], p) for p in panels)]     # a callout in a callout
                if tips:
                    mine = [w for w in words if inside(((w[0] + w[2]) / 2, (w[1] + w[3]) / 2), box)]
                    callouts.append((box, tips, *self._drawings(img, box, mine)))
        loose = [(np.array(t) / q, np.array(a) / q) for t, a in arrows.coloured(big)]
        loose = [(t, a) for t, a in loose if not any(inside(a, p, 3) for p in panels)]
        if len(self._arrows) > 12:
            self._arrows.pop(next(iter(self._arrows)))
        self._arrows[key] = callouts, loose
        return self._arrows[key]

    @staticmethod
    def _drawings(img, box, words) -> tuple:
        """((picture, mask), main drawing) of a callout. The drawing is (box, picture, mask)."""
        x, y, w, h = box
        pic = img[y:y + h, x:x + w]
        lab = _lab(pic)
        px = lab[::2, ::2].reshape(-1, 3)
        q = (px / 6).astype(np.int32)
        keys = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
        vals, counts = np.unique(keys, return_counts=True)
        m = (np.sqrt(((lab - np.median(px[keys == vals[counts.argmax()]], axis=0)) ** 2).sum(2)) > 14).astype(np.uint8)
        for x0, y0, x1, y1, _ in words:
            m[max(0, int(y0 - y) - 2):int(y1 - y) + 3, max(0, int(x0 - x) - 2):int(x1 - x) + 3] = 0
        m[:4], m[-4:], m[:, :4], m[:, -4:] = 0, 0, 0, 0
        m = (_fill_holes(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) * 255) > 0).astype(np.uint8)
        n, comp, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((3, 3), np.uint8)))
        found = []
        for c in range(1, n):
            a, b, cw, ch, area = st[c]
            if area >= 90 and min(cw, ch) >= 7:
                cut = np.s_[b:b + ch, a:a + cw]
                found.append(((int(a), int(b), int(cw), int(ch)), pic[cut], ((comp[cut] == c) & (m[cut] > 0)).astype(np.uint8)))
        steps = [(w[0] - x, w[1] - y, int(w[4])) for w in words if w[4] in "123456789"]
        if len(steps) > 1:
            def step_of(d):
                cx, cy = d[0][0] + d[0][2] / 2, d[0][1] + d[0][3] / 2
                return min(((np.hypot(cx - a, cy - b), n) for a, b, n in steps if cx > a - 5 and cy > b - 8), default=(0, 0))[1]
            last = max(n for _, _, n in steps)
            found = [d for d in found if step_of(d) == last] or found
        return (pic, m), max(found, key=lambda d: d[2].sum(), default=None)

    @staticmethod
    def _find_drawing(C_img, changed, drawing, tip, direction) -> tuple:
        """Looks for a callout's drawing where its arrow points: (how well it fits, box)."""
        (_, _, w0, h0), p, m = drawing
        (tx, ty), (H, W) = tip, C_img.shape[:2]
        cx, cy = tx + direction[0] * w0 / 2, ty + direction[1] * h0 / 2
        rx, ry = 1.45 * w0 + 14, 1.45 * h0 + 14
        xa, xb, ya, yb = int(max(0, cx - rx)), int(min(W, cx + rx)), int(max(0, cy - ry)), int(min(H, cy + ry))
        win, best = C_img[ya:yb, xa:xb], (0.0, None)
        if min(win.shape[:2]) < 10:
            return best
        edges, winf, new = _edges(win), win.astype(np.float32), (changed[ya:yb, xa:xb] > 0).astype(np.float32)
        for z in DRAWN_AT:
            t = cv2.resize(p, None, fx=z, fy=z)
            k = cv2.resize(m, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.float32)
            h, w = k.shape
            if h >= win.shape[0] or w >= win.shape[1] or min(h, w) < 7:
                continue
            fit = cv2.matchTemplate(winf, t.astype(np.float32), cv2.TM_CCOEFF_NORMED, mask=np.dstack([k] * 3))
            edge = cv2.matchTemplate(edges, _edges(t), cv2.TM_CCOEFF_NORMED, mask=k)
            fit[~np.isfinite(fit)] = 0
            edge[~np.isfinite(edge)] = 0
            ys, xs = np.mgrid[:fit.shape[0], :fit.shape[1]]
            away = np.hypot(np.maximum(np.maximum(xs + xa - tx, tx - xs - xa - w), 0),
                            np.maximum(np.maximum(ys + ya - ty, ty - ys - ya - h), 0))      # tip to drawing
            mix = fit + 0.6 * edge + 0.3 * cv2.matchTemplate(new, k, cv2.TM_CCORR) / k.sum() \
                + (0.12 if z == 1 else 0) - 0.02 * np.maximum(away - 4, 0)
            _, v, _, (x, y) = cv2.minMaxLoc(mix)
            if v > best[0]:
                best = float(v), (int(x + xa), int(y + ya), w, h)
        return best

    def _in_callout(self, img, ents, pic, m) -> dict:
        """{id(entry): [(how sure, box)]} of the pieces drawn in a callout, surest first."""
        pad = 20
        pic = cv2.copyMakeBorder(pic, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        m = cv2.copyMakeBorder(m * 255, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        seen, lab = [], _lab(pic)
        for e in ents:
            same, filled = self._same_colour(img, e, lab)
            spots = [(sure, id(e), (int(b[0]) - pad, int(b[1]) - pad, *b[2:]))
                     for b, sure in self._judged(pic, m, m, e, ents, 1.0, img, compared=False)
                     if same[b[1]:b[1] + b[3], b[0]:b[0] + b[2]].mean() >= 0.3 * filled]
            if len(ents) == 1 and spots and max(spots)[0] < IN_CALLOUT:
                seen.append(max(spots))                          # it can't be anything else
            seen += [s for s in spots if s[0] >= IN_CALLOUT]
        out, taken = {}, []
        for sure, k, box in sorted(seen, key=lambda s: -s[0]):   # each drawing is only one piece
            if not any(_overlap(box, o) > 0.5 for o in taken):
                taken.append(box)
                out.setdefault(k, []).append((sure, box))
        return out

    def _follow_callouts(self, img, ents, callouts, C_img, C_m, changed, scale, b, spots) -> set:
        """Pieces shown in a callout go where its arrow points: changes the spots (boxes in
        C_img, which is the part b of the page) and returns the ids of these entries."""
        H, W = C_m.shape
        got, zones, drawn, guessed, doubted = {}, {}, Counter(), {}, {}
        lab, judged_here = _lab(C_img), {}
        for box, tips, (pic, m), drawing in callouts:
            tips = [((t[0] - b[0], t[1] - b[1]), d) for t, d in tips
                    if b[0] - 10 < t[0] < b[2] + 10 and b[1] - 10 < t[1] < b[3] + 10]
            shown = self._in_callout(img, ents, pic, m) if tips and drawing else {}
            if not shown:
                continue
            (fx, fy, fw, fh), _, fm = drawing
            for tip, d in tips:
                self._check()
                fits, whole = self._find_drawing(C_img, changed, drawing, tip, d)
                there = whole
                if fits >= DRAWING_FITS:
                    zone = (there[0] - 6, there[1] - 6, there[2] + 12, there[3] + 12)
                else:
                    there = None
                    cx, cy, zw, zh = tip[0] + d[0] * fw / 2, tip[1] + d[1] * fh / 2, 0.8 * fw + 12, 0.8 * fh + 12
                    zone = (int(cx - zw), int(cy - zh), int(2 * zw), int(2 * zh))
                near = np.zeros_like(C_m)
                near[max(0, zone[1]):max(0, zone[1] + zone[3]), max(0, zone[0]):max(0, zone[0] + zone[2])] = 255
                new = changed & near
                if (new > 0).sum() <= 0.15 * fm.sum():
                    new = C_m & near
                pw, ph = (max(o[k] for v in shown.values() for _, o in v) for k in (2, 3))
                about = self._area(C_m, there if there and there[2] * there[3] >= 0.5 * pw * ph else None,
                                   tip, d, max(fw, pw), max(fh, ph))
                for e in ents:                         # about: where all that's drawn in the callout goes
                    if id(e) not in shown:
                        continue
                    zones.setdefault(id(e), []).append(zone)
                    drawn[id(e)] += len(shown[id(e)])
                    x, y, w, h = shown[id(e)][0][1]
                    same, filled = self._same_colour(img, e, lab)
                    mine, spot = got.setdefault(id(e), []), None
                    if there and fx - 4 <= x and fy - 4 <= y and x + w <= fx + fw + 4 and y + h <= fy + fh + 4:
                        z = there[2] / fw              # the whole drawing was found, so the piece is, too
                        spot = (int(there[0] + (x - fx) * z), int(there[1] + (y - fy) * z), int(w * z), int(h * z))
                        x0, y0 = max(0, spot[0]), max(0, spot[1])
                        there_too = C_m[y0:spot[1] + spot[3], x0:spot[0] + spot[2]] > 0
                        if not there_too.size or there_too.mean() < 0.3:
                            spot = None                # beside the model
                    before = [o for o in spots.get(id(e), []) if zone[0] <= o[0] + o[2] / 2 <= zone[0] + zone[2]
                              and zone[1] <= o[1] + o[3] / 2 <= zone[1] + zone[3]
                              and not any(_overlap(o, g) > 0.5 for g in mine)]
                    away = [_distance(tip, o) for o in before]
                    if spot is None and before and min(away) < 10 * Z:     # found there already
                        spot = before[int(np.argmin(away))]
                    if spot is None:                   # look for its two pictures near the tip
                        cut = np.s_[max(0, y):y + h, max(0, x):x + w]
                        judged = self._judged_once(judged_here, C_img, C_m, new, e, ents, scale, img)
                        if m[cut].any() and min(m[cut].shape) >= 8:
                            judged = judged + self._judged_once(judged_here, C_img, C_m, new, e, ents, scale, img,
                                                                cut=(pic[cut], m[cut]))
                        judged = [(sure - FAR_FROM_TIP * max(0, _distance(tip, o) - 6) / max(fw, fh, 30), o)
                                  for o, sure in judged if not any(_overlap(o, g) > 0.5 for g in mine)
                                  and same[o[1]:o[1] + o[3], o[0]:o[0] + o[2]].mean() >= 0.3 * filled]
                        sure, o = max(judged, default=(0, None))
                        if sure >= MIN_SURE_LOOSE:
                            spot = o
                        else:                          # only part of it can be seen, but its colour stands out?
                            spot = self._stands_out(same & ((C_m & near) > 0), filled, (w, h), tip, mine,
                                                     0.6 * max(fw, fh) + 10) \
                                or (before[0] if before else there if len(shown) == 1 else None)
                        if spot is None and sure >= MIN_SURE_AT_TIP:
                            if len(shown) > 1:
                                guessed.setdefault(id(e), []).append(about)
                                continue
                            spot = o
                    if spot is None:                   # the arrow ends at the piece, so it's about there
                        w, h = min(w, 1.5 * h), min(h, 1.5 * w)       # a long piece may lie any way
                        spot = there or (int(np.clip(tip[0] + d[0] * w * 0.45 - w / 2, 0, W - 5)),
                                int(np.clip(tip[1] + d[1] * h * 0.45 - h / 2, 0, H - 5)), int(w), int(h))
                        if len(shown) > 1:             # but it might be any of these pieces
                            guessed.setdefault(id(e), []).append(about)
                            continue
                    if any(_overlap(spot, g) > 0.5 for g in mine):
                        continue
                    if self._sure_at_tip(spot, self._tip_spots(
                            img, ents, e, shown, pic, m, drawing, (fits, whole), tip, d, C_img, C_m, changed, scale,
                            same, filled, spots.get(id(e), []), mine, judged_here)) < MIN_SURE_ARROW:
                        doubted.setdefault(id(e), []).append(spot)
                        guessed.setdefault(id(e), []).append(about)
                    else:
                        mine.append(spot)
        for e in ents:
            if id(e) not in got:
                continue
            copies = max(1, e.count // e.times)
            mine = got[id(e)][:copies]
            for o in spots.get(id(e), []):             # found without the arrow: a copy that isn't in a callout?
                cx, cy = o[0] + o[2] / 2, o[1] + o[3] / 2
                if len(mine) < copies and not any(_overlap(o, g) > 0.5 for g in mine + doubted.get(id(e), [])) and (
                        drawn[id(e)] < copies or any(x <= cx <= x + w and y <= cy <= y + h for x, y, w, h in zones[id(e)])):
                    mine.append(o)
            self._unsure.pop(id(e), None)
            if mine:
                spots[id(e)] = mine
            else:
                spots.pop(id(e), None)
                self._unsure[id(e)] = list(dict.fromkeys(guessed[id(e)]))[:copies]
                self._areas.add(id(e))
        return set(got)

    @staticmethod
    def _area(C_m, there, tip, d, w, h) -> tuple:
        """About where a drawing of this size goes: where it was found, or else at the
        arrow's tip. Without what's beside the model."""
        H, W = C_m.shape
        x, y, w, h = there or (int(np.clip(tip[0] + d[0] * w * 0.45 - w / 2, 0, max(0, W - w))),
                               int(np.clip(tip[1] + d[1] * h * 0.45 - h / 2, 0, max(0, H - h))), int(w), int(h))
        x0, y0 = max(0, x), max(0, y)
        on = C_m[y0:y + h, x0:x + w] > 0
        cols, rows = np.flatnonzero(on.sum(0) > 2), np.flatnonzero(on.sum(1) > 2)
        if len(cols) < 12 or len(rows) < 12:
            return x, y, w, h
        return x0 + int(cols[0]), y0 + int(rows[0]), int(cols[-1] - cols[0]) + 1, int(rows[-1] - rows[0]) + 1

    def _judged_once(self, done, C_img, C_m, new, e, ents, scale, img, cut=None) -> list:
        """_judged(), but the same question is only worked out once (done: the answers so far)."""
        key = (id(e), new.tobytes(), cut and (cut[0].shape, cut[0].tobytes()))
        if key not in done:
            done[key] = self._judged(C_img, C_m, new, e, ents, scale, img, cut=cut)
        return done[key]

    def _sure_at_tip(self, spot, judged) -> float:
        """How sure the model trained on arrows is of a spot (judged: _tip_spots())."""
        alike, f = max(((_overlap(spot, o), f) for o, f in judged), key=lambda v: v[0], default=(0, None))
        if spot_model is None:
            return 1.0
        if alike <= 0.5:
            return 0.0
        z = (np.array(f) - spot_model.ARROW_MEAN) / spot_model.ARROW_SPREAD
        return float(1 / (1 + np.exp(-np.append(z, 1.0) @ spot_model.ARROW_WEIGHTS)))

    def _tip_spots(self, img, ents, e, shown, pic, m, drawing, found, tip, d, C_img, C_m, changed, scale,
                   same, filled, before, taken, judged) -> list:
        """Every possible spot of a piece at the arrow of the callout that shows it:
        [(box in C_img, TIP_FEATURES)]. found: what _find_drawing() says, judged: see _judged_once()."""
        (fx, fy, fw, fh), _, fm = drawing
        (fits, there), (seen, (x, y, w, h)) = found, shown[id(e)][0]
        H, W = C_m.shape
        size = max(fw, fh, 30)
        cx, cy, zw, zh = tip[0] + d[0] * fw / 2, tip[1] + d[1] * fh / 2, 0.8 * fw + 12, 0.8 * fh + 12
        near = np.zeros_like(C_m)
        zone = (int(cx - zw), int(cy - zh), int(2 * zw), int(2 * zh))    # the same as in _follow_callouts()
        near[max(0, zone[1]):max(0, zone[1] + zone[3]), max(0, zone[0]):max(0, zone[0] + zone[2])] = 255
        new = changed & near
        if (new > 0).sum() <= 0.15 * fm.sum():
            new = C_m & near
        part = None                                    # where it is if the whole drawing is there
        if there and fx - 4 <= x and fy - 4 <= y and x + w <= fx + fw + 4 and y + h <= fy + fh + 4:
            z = there[2] / fw
            part = (int(there[0] + (x - fx) * z), int(there[1] + (y - fy) * z), int(w * z), int(h * z))
        cut = np.s_[max(0, y):y + h, max(0, x):x + w]
        own = self._judged_once(judged, C_img, C_m, new, e, ents, scale, img)
        drawn = self._judged_once(judged, C_img, C_m, new, e, ents, scale, img, cut=(pic[cut], m[cut])) \
            if m[cut].any() and min(m[cut].shape) >= 8 else []
        patch = self._stands_out(same & ((C_m & near) > 0), filled, (w, h), tip, taken, 0.8 * size + 10)
        before = [o for o in before if zw * 1.2 > abs(o[0] + o[2] / 2 - cx) and zh * 1.2 > abs(o[1] + o[3] / 2 - cy)]
        out = []
        for o in [part, *before, *(o for o, _ in own[:4]), *(o for o, _ in drawn[:4]), patch]:
            if o is None or o[0] + o[2] <= 0 or o[1] + o[3] <= 0 or o[0] >= W or o[1] >= H \
                    or any(_overlap(o, g) > 0.5 for g in taken) or any(_overlap(o, g) > 0.7 for g, _ in out):
                continue
            here = np.s_[max(0, o[1]):o[1] + o[3], max(0, o[0]):o[0] + o[2]]
            a, b = (max((s for g, s in j if _overlap(o, g) > 0.5), default=0.02) for j in (own, drawn))
            away = _distance(tip, o) / size
            alike = min(float(same[here].mean()) / max(filled, 0.05), 1.5)
            at_part = _overlap(o, part) if part else 0.0
            out.append((o, [
                a, b, max(a, b), a * b, min(away, 1.5), max(a, b) * min(away, 1.5),
                fits, at_part, at_part * fits, float(bool(before) and max(_overlap(o, g) for g in before) > 0.5),
                float(bool(patch) and _overlap(o, patch) > 0.3), alike, alike * max(a, b),
                float((changed[here] > 0).mean()), float((C_m[here] > 0).mean()),
                abs(float(np.log(o[2] * o[3] / max(1, w * h)))), float(np.log(len(shown))), seen,
                float(np.log(max(8, min(w, h)))), float(np.hypot(o[0] + o[2] / 2 - cx, o[1] + o[3] / 2 - cy)) / size]))
        # how it compares with the others
        for k in (2, 4, 8, 11):
            v = [f[k] for _, f in out]
            for n, (_, f) in enumerate(out):
                rest = v[:n] + v[n + 1:]
                f.append(f[k] - (max(rest) if k != 4 else min(rest)) if rest else 0.3 * (1 if k != 4 else -1))
        return out

    def _same_colour(self, img, e, lab) -> tuple:
        """(where a picture has a piece's colour, how much of the piece's own box has it)"""
        col = self._piece(img, e)[0]
        if col is None:
            return np.ones(lab.shape[:2], bool), 0.0
        x0, y0, x1, y1 = (max(0, int(round(v * Z))) for v in e.box)
        near = lambda a: np.sqrt((((a - col) / np.float32([1.8, 1, 1])) ** 2).sum(2)) < COLOUR_TOL
        return near(lab), float(near(_lab(img[y0:y1, x0:x1])).mean())

    @staticmethod
    def _stands_out(same, filled, size, tip, taken, reach) -> Optional[tuple]:
        """The patch of a piece's colour nearest to an arrow's tip, if there isn't much else of it.
        filled: how much of the piece's own box has its colour; reach: how far away it may be."""
        expected = filled * size[0] * size[1]
        if same.sum() > 2.5 * expected:
            return None
        n, comp, st, _ = cv2.connectedComponentsWithStats(
            cv2.morphologyEx(same.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
        real = np.bincount(comp[same], minlength=n)
        most = 1.4 * max(size)
        boxes = [tuple(int(v) for v in s[:4]) for s, px in zip(st[1:n], real[1:n])
                 if s[4] >= max(40, 0.2 * expected) and px >= 0.4 * filled * s[2] * s[3]
                 and max(s[2], s[3]) <= most and min(s[2], s[3]) >= 5]
        return min((o for o in boxes if _distance(tip, o) <= reach and not any(_overlap(o, g) > 0.5 for g in taken)),
                   default=None, key=lambda o: _distance(tip, o))

    def _follow_loose(self, img, ents, moves, C_img, C_m, scale, b, spots):
        """A piece drawn loose, with a coloured arrow to its place, is where the arrow starts."""
        moves = [(t - b[:2], a - b[:2]) for t, a in moves if b[0] < a[0] < b[2] and b[1] < a[1] < b[3]]
        if not moves or not ents or len(moves) > 12:
            return
        free = (C_m > 0).astype(np.uint8)              # the drawings without the arrows
        for t, a in moves:
            cv2.line(free, tuple(int(v) for v in t), tuple(int(v) for v in a), 0, 7)
            cv2.circle(free, tuple(int(v) for v in t), 9, 0, -1)
        n, comp, st, _ = cv2.connectedComponentsWithStats(free)
        starts = {}
        for t, a in moves:
            x, y = (a + 5 * (a - t) / max(1, np.hypot(*(a - t)))).astype(int)
            near = comp[max(0, y - 9):y + 10, max(0, x - 9):x + 10]
            near = near[near > 0]
            if len(near) > 5:
                c = int(np.bincount(near).argmax())
                starts[c] = [int(v) for v in st[c]]
        found = []
        for e in ents:
            col, area, (ph, pw) = self._piece(img, e)
            if col is None:
                continue
            for x, y, w, h, size in starts.values():
                wide, high = w / (pw * scale), h / (ph * scale)      # often drawn bigger than in the parts box
                if not 0.7 < wide < 1.8 or not 0.65 < high < 1.8 or not 0.7 < wide / high < 1.45 \
                        or not 0.5 < size / (area * scale * scale) / (wide * high) < 2:
                    continue
                # of two similar pieces, the one with the right length
                off = 0.5 * min(abs(np.log(np.sqrt(wide * high) / z)) for z in (1, TRUE_SIZE[1]))
                alike = np.sqrt((((_lab(C_img[y:y + h, x:x + w]) - col) / np.float32([1.8, 1, 1])) ** 2).sum(2)) < COLOUR_TOL
                if alike.sum() < 0.25 * area * scale * scale:
                    continue
                only = np.zeros_like(C_m)
                only[max(0, y - 6):y + h + 6, max(0, x - 6):x + w + 6] = 255
                sure = max((s for o, s in self._judged(C_img, C_m, C_m & only, e, ents, scale, img)
                            if _overlap(o, (x, y, w, h)) > 0.4), default=0)
                if sure >= MIN_SURE_LOOSE:
                    found.append((sure - off, e, (x, y, w, h)))
        got, taken = {}, []
        for _, e, box in sorted(found, key=lambda f: -f[0]):
            if len(got.get(id(e), [])) < max(1, e.count // e.times) and box not in taken:
                taken.append(box)
                got.setdefault(id(e), []).append(box)
        for e in ents:
            if id(e) in got:
                mine = got[id(e)]
                mine += [o for o in spots.get(id(e), []) if not any(_overlap(o, g) > 0.3 for g in mine)][
                    :max(1, e.count // e.times) - len(mine)]
                spots[id(e)] = mine
                self._unsure.pop(id(e), None)

    def _entries_of_step(self, book, i, n, nums):
        """Parts-box entries above step n's number (nearest number wins)."""
        mine = next(bb for k, bb in nums if k == n)
        out = []
        for e in self._by_page.get((book, i), []):
            def dist(bb):
                return np.hypot(e.box[0] - bb[0], e.box[3] - bb[1]) if e.box[3] <= bb[1] + 5 else 1e9
            d = dist(mine)
            if d < 1e9 and all(d <= dist(bb) for k, bb in nums if k != n):
                out.append(e)
        return out

    def _turned(self, book, i, n, nums):
        """Does step n tell you to turn the model? Then the pictures don't compare."""
        def dist(bb, x, y):
            nx, ny = bb[0] * Z, bb[1] * Z
            return np.hypot(x - nx, y - ny) if x >= nx - 20 and y >= ny - 60 else 1e9
        mine = next(bb for k, bb in nums if k == n)
        return any(dist(mine, x, y) < 1e9 and all(dist(mine, x, y) <= dist(bb, x, y) for k, bb in nums if k != n)
                   for x, y, _, _ in self._turns.get((book, i), []))

    def page(self, book: int, i: int) -> dict:
        """{id(entry): [(x0, y0, x1, y1) in PDF points]} for the entries on a page
        whose spot on the model could be found. Cached. self.maybe has the same for
        less sure spots of entries without a sure one."""
        self._wanted = (book, i)
        return self._work_out(book, i)

    def look_ahead(self, keys):
        """Work out these pages in the background, unless page() or another look_ahead()
        is called: they're the ones probably needed next."""
        self._ahead += 1
        me, keys = self._ahead, [k for k in keys if k not in self.cache]

        def run():
            for key in keys:
                if self._ahead != me or self._wanted:
                    return
                self._work_out(*key)
        if keys:
            threading.Thread(target=run, daemon=True).start()

    def warm_up(self):
        """Read what is needed once per book (in the background), so that the first page
        doesn't have to wait for it."""
        def run():
            for book in sorted({b for b, _ in self._by_page}):
                for read in (self._step_sizes, self._prints_outlines):
                    with self._lock:
                        try:
                            read(book)
                        except Exception:       # page() will run into it, too, and cope
                            return
        threading.Thread(target=run, daemon=True).start()

    def _check(self):
        """Stops the work on a page when another one was asked for meanwhile."""
        if self._wanted not in (None, self._working):
            raise _Stop

    def _work_out(self, book, i) -> dict:
        key = (book, i)
        with self._lock:
            self._working = key
            if self._wanted == key:
                self._wanted = None
            if key in self.cache:
                return self.cache[key]
            out, maybe = {}, {}
            try:
                if self._by_page.get(key):
                    self._check()
                    out, maybe = self._compute(book, i)
            except _Stop:
                return {}               # not cached: it's worked out when it's shown again
            except Exception:           # an estimate: never break the app over it
                out, maybe = {}, {}
            self.maybe[key] = maybe     # first: whoever finds the page in cache may read both
            self.cache[key] = out
            return out

    def _compare(self, book, i, n, C_img, C_m, pieces=0):
        """(what a step changed, scale), from the closest earlier step that shows the
        same model from the same side. The step just before may show a sub-model.
        pieces: size of the step's pieces in their parts box, in pixels."""
        page = i
        for back in range(1, LOOK_BACK + 1):
            self._check()
            k = n - back
            page = next((j for j in range(page, max(-1, page - 13), -1)
                         if any(x == k for x, _ in self._steps_on(book, j))), None)
            if page is None or k < 1:
                return None
            a = self._region(book, page, k)
            if not a:
                continue
            P_img, P_m = self._page(book, page)[0], self._page(book, page)[1]
            P_img, P_m = P_img[a[1]:a[3], a[0]:a[2]], P_m[a[1]:a[3], a[0]:a[2]]
            al = self._align_details(P_img, C_img, P_m, C_m)
            sure = al is not None
            if al is None and back == 1:
                al = self._align(P_m, C_m)
                if al is not None and al[0] < MIN_NCC:
                    al = None
            if al is None:
                continue
            _, s, dx, dy = al
            changed = self._changed(P_img, C_img, P_m, C_m, s, dx, dy)
            size, model = (changed > 0).sum(), max(1, (C_m > 0).sum())
            if size <= MAX_CHANGED * model:
                return changed, s
            # big pieces on a small sub-model: fine if the change is about as big as they are
            if sure and size <= MAX_CHANGED_BIG * model and size <= FITS_PIECES * pieces * s * s:
                return changed, s
            if back == 1:
                return None
        return None

    def _pieces_size(self, img, ents) -> int:
        return sum(self._piece(img, e)[1] * (e.count // e.times) for e in ents)

    def _all_new(self, img, C_m, ents, n) -> Optional[float]:
        """The drawing's scale if it can only show this step's pieces, else None: it's
        about as big as they are, or a bit bigger in the first step of a sub-model."""
        pieces = self._pieces_size(img, ents)
        k = cv2.morphologyEx(C_m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        size = (_fill_holes(k) > 0).sum()
        if 0 < size <= ALL_NEW * pieces:
            return 1.0
        if n == 1 and pieces and size <= ALL_NEW_FIRST * pieces:
            return float(np.sqrt(size / pieces))
        return None

    def _compute(self, book, i):
        z = self._scales.get((book, i), 1.0)
        both = self._compute_usual(book, i)
        return both if z <= 1 else tuple(
            {self._real_id.get(eid, eid): [tuple(v * z for v in b) for b in boxes] for eid, boxes in found.items()}
            for found in both)

    def _compute_usual(self, book, i):
        """(spots, spots that are less sure) of a page, both as page() returns them."""
        out, maybe = {}, {}
        img, m, nums = self._page(book, i)

        def add(b, spots):
            sure = [o for boxes in spots.values() for o in boxes]
            unsure = {eid: [o for o in boxes if eid in self._areas or not any(_overlap(o, s) > 0.5 for s in sure)]
                      for eid, boxes in self._unsure.items() if eid not in spots}
            for to, found in ((out, spots), (maybe, unsure)):
                for eid, boxes in found.items():
                    if boxes:
                        to[eid] = to.get(eid, []) + [
                            ((b[0] + x) / Z, (b[1] + y) / Z, (b[0] + x + w) / Z, (b[1] + y + h) / Z)
                            for x, y, w, h in boxes]
        sub = self._sub_steps(book, i, nums) if spot_model else None
        if sub:
            for b, sure, self._unsure in self._in_sub_steps(book, i, self._by_page[(book, i)], nums, sub[1]):
                add(b, sure)
            return out, maybe
        regions = {}

        def step_at(tips):
            """The step whose drawing the arrows of a callout point at (drawings can overlap)."""
            hit = [((r[2] - r[0]) * (r[3] - r[1]), k) for k, r in regions.items() if r and any(
                r[0] - 10 < t[0] < r[2] + 10 and r[1] - 10 < t[1] < r[3] + 10 for t, _ in tips)]
            return min(hit, default=(0, None))[1]
        if spot_model:
            regions = {n: self._region(book, i, n) for n, _ in nums}
        for n, _ in nums:
            ents = self._entries_of_step(book, i, n, nums)
            if not ents:
                continue
            b = self._region(book, i, n)
            self._unsure, self._areas = {}, set()
            if not b:
                continue
            if self._prints_outlines(book):
                add(b, self._in_outlines(book, i, n, ents, b))
                continue
            C_img, C_m = img[b[1]:b[3], b[0]:b[2]], m[b[1]:b[3], b[0]:b[2]]
            found = None if self._turned(book, i, n, nums) else self._compare(
                book, i, n, C_img, C_m, self._pieces_size(img, ents))
            if found is None:
                new = self._all_new(img, C_m, ents, n)
                if new:
                    found = C_m, new         # a sub-model starts: all of it is new
            if found is None:
                spots = self._not_compared(img, ents, C_img, C_m)
            else:
                spots = self._spots(img, ents, C_img, C_m, *found, b[0], b[1])
            if spot_model:
                callouts, moves = self._read_arrows(book, i)
                callouts = [c for c in callouts if step_at(c[1]) == n]
                changed, scale = found or (C_m, 1.0)
                done = self._follow_callouts(img, ents, callouts, C_img, C_m, changed, scale, b, spots)
                self._follow_loose(img, [e for e in ents if id(e) not in done], moves, C_img, C_m, scale, b, spots)
            add(b, spots)
        return out, maybe
