"""Where was a piece added? An estimate, from comparing a step's model picture
with the previous step's.

LEGO manuals usually draw the model from the same angle and at the same size in
consecutive steps, so what changed between the two pictures is where that step's
pieces went. Within the changed area, each piece of the step's parts box is
looked for by its colour.

When the view turned or zoomed, a sub-build starts, or too much changed at once,
nothing is returned: no box is better than a wrong one. Tested on eight sets:
10-25% of the pieces get a box, and in samples checked by eye about 5 in 6 boxes
were right. Manuals differ in page, parts box and callout colours, so nothing here
assumes a colour.
"""

from __future__ import annotations

import re
import threading
from collections import Counter

import cv2
import numpy as np
import pymupdf

Z = 1.5                       # render zoom, pixels per PDF point
MIN_NCC = 0.88                # previous picture must line up at least this well
MAX_CHANGED = 0.25            # more of the model changed than this: view changed
COLOUR_TOL = 16               # Lab distance for "same colour as the piece"
NUM_RE = re.compile(r"^\d{1,3}$")


def _render(page: pymupdf.Page) -> np.ndarray:
    pix = page.get_pixmap(matrix=pymupdf.Matrix(Z, Z), alpha=False, colorspace=pymupdf.csRGB)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _lab(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


def _fill_holes(m):
    f = m.copy()
    cv2.floodFill(f, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 255)
    return m | cv2.bitwise_not(f)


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
    lab = lab[::2, ::2]                              # half size is plenty
    H, W = lab.shape[:2]
    small = lab[::2, ::2].reshape(-1, 3)
    q = (small / 6).astype(np.int32)
    keys = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    out, seen = [], []
    for v in vals[np.argsort(-counts)][:30]:
        col = np.median(small[keys == v], axis=0)
        if (keys == v).mean() < 0.003 or any(np.abs(col - c).max() < 4 for c in seen):
            continue
        seen.append(col)
        sel = (np.abs(lab - col).max(axis=2) < 7).astype(np.uint8)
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


def _model_mask(img: np.ndarray, page: pymupdf.Page, entries, lab, bg, panels) -> np.ndarray:
    """Pixels that belong to drawings (not the page background, text, parts boxes
    or sub-build callouts). Colours differ per manual, so they are measured."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 60, 140) > 0
    m = ((np.sqrt(((lab - bg) ** 2).sum(2)) > 34) | edges).astype(np.uint8) * 255
    for x, y, w, h in panels:
        m[max(0, y - 6):y + h + 6, max(0, x - 6):x + w + 6] = 0
    for e in entries:            # the parts box pictures themselves, in any case
        x0, y0, x1, y1 = (int(v * Z) for v in e.box)
        m[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6] = 0
    for w in page.get_text("words"):
        x0, y0, x1, y1 = (int(v * Z) for v in w[:4])
        m[max(0, y0 - 3):y1 + 3, max(0, x0 - 3):x1 + 3] = 0
    e = int(14 * Z)              # page edges: frames and bleed from the next page
    m[:e], m[-e:], m[:, :e], m[:, -e:] = 0, 0, 0, 0
    return m


class WhereAdded:
    """Estimates, per page, where each parts-box entry's piece went on the model.
    Thread-safe; opens its own copies of the PDFs."""

    def __init__(self, paths: list[str], entries):
        self.paths = paths
        self._docs = {}
        self._lock = threading.Lock()
        self._pages = {}                  # (book, page) -> (img, mask, numbers)
        self._turns = {}                  # (book, page) -> "turn the model" signs (px)
        self._num_size = {}               # book -> font size of step numbers
        self._by_page = {}
        for e in entries:
            self._by_page.setdefault((e.book, e.page), []).append(e)
        self.cache = {}                   # (book, page) -> {id(entry): [boxes in pt]}

    # ------------------------------------------------------------ pages
    def _doc(self, book):
        if book not in self._docs:
            self._docs[book] = pymupdf.open(self.paths[book])
        return self._docs[book]

    def _step_size(self, book):
        """Font size of the step numbers: the big number size that counts up most
        steadily over the pages with parts boxes."""
        if book not in self._num_size:
            doc, seen = self._doc(book), {}
            pages = sorted(i for b, i in self._by_page if b == book)
            k = max(0, len(pages) // 2 - 40)
            for i in pages[k:k + 80]:
                for n, size, _ in self._numbers(doc[i], None):
                    if size >= 14:
                        seen.setdefault(round(size), set()).add(n)
            runs = {z: sum(n + 1 in ns for n in ns) for z, ns in seen.items()}
            best = max(runs, key=lambda z: (runs[z], z)) if runs else None
            self._num_size[book] = best if best and runs[best] else None
        return self._num_size[book]

    @staticmethod
    def _numbers(page, size):
        out = []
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
            size = self._step_size(book)
            nums = [(n, bb) for n, _, bb in self._numbers(page, size)] if size else []
            img = _render(page)
            lab = _lab(img)
            bg, panels = _layout(lab)
            self._pages[key] = (img, _model_mask(img, page, self._by_page.get(key, ()), lab, bg, panels), nums)
            self._turns[key] = [p for p in panels if _is_turn_icon(img, p)]
            if len(self._pages) > 8:          # keep memory small
                self._pages.pop(next(iter(self._pages)))
        return self._pages[key]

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
        for c in range(1, cnt):
            x, y, w, h, a = st[c]
            if a < 3000:
                continue
            cx, cy = x + w / 2, y + h / 2
            mine = dist(num, cx, cy)
            if mine < 1e9 and all(mine <= dist(bb, cx, cy) for kk, bb in nums if kk != n):
                keep[lab == c] = 255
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
                d = np.sqrt(((a - sh) ** 2 * np.float32([0.6, 1, 1])).sum(2))
                best = d if best is None else np.minimum(best, d)
        new = ((best > 28) & (support > 0)).astype(np.uint8) * 255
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

    def _previous(self, book, i, n):
        for j in (i, i - 1, i - 2):
            if j >= 0 and any(k == n - 1 for k, _ in self._page(book, j)[2]):
                return j
        return None

    def page(self, book: int, i: int) -> dict:
        """{id(entry): [(x0, y0, x1, y1) in PDF points]} for the entries on a page
        whose spot on the model could be found. Cached."""
        key = (book, i)
        with self._lock:
            if key in self.cache:
                return self.cache[key]
            out = {}
            try:
                if self._by_page.get(key):
                    out = self._compute(book, i)
            except Exception:           # an estimate: never break the app over it
                out = {}
            self.cache[key] = out
            return out

    def _compute(self, book, i):
        out = {}
        img, m, nums = self._page(book, i)
        for n, _ in nums:
            ents = self._entries_of_step(book, i, n, nums)
            if not ents:
                continue
            j = None if self._turned(book, i, n, nums) else self._previous(book, i, n)
            if j is None:
                continue
            a, b = self._region(book, j, n - 1), self._region(book, i, n)
            if not a or not b:
                continue
            P_img, P_m = self._page(book, j)[0], self._page(book, j)[1]
            P_img, P_m = P_img[a[1]:a[3], a[0]:a[2]], P_m[a[1]:a[3], a[0]:a[2]]
            C_img, C_m = img[b[1]:b[3], b[0]:b[2]], m[b[1]:b[3], b[0]:b[2]]
            al = self._align(P_m, C_m)
            if al is None or al[0] < MIN_NCC:
                continue
            _, s, dx, dy = al
            changed = self._changed(P_img, C_img, P_m, C_m, s, dx, dy)
            if (changed > 0).sum() > MAX_CHANGED * max(1, (C_m > 0).sum()):
                continue
            cands = [self._candidates(C_img, changed, e, s, img) for e in ents]
            for eid, boxes in self._assign(ents, cands).items():
                out[eid] = [((b[0] + x) / Z, (b[1] + y) / Z, (b[0] + x + w) / Z, (b[1] + y + h) / Z)
                            for x, y, w, h in boxes]
        return out
