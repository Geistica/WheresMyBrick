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

import re
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import pymupdf

import finder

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


def _words_mask(shape, words, k, pad=1):
    m = np.zeros(shape[:2], np.uint8)
    for w in words:
        x0, y0, x1, y1 = (int(w[0] * k) - pad, int(w[1] * k) - pad,
                          int(np.ceil(w[2] * k)) + pad, int(np.ceil(w[3] * k)) + pad)
        m[max(y0, 0):y1, max(x0, 0):x1] = 255
    return m


def extract_entries(page: pymupdf.Page, book: int = 0, img: Optional[np.ndarray] = None,
                    words=None) -> list[Entry]:
    """Cut out the part drawn above every "Nx" label on a page."""
    words = words if words is not None else page.get_text("words")
    labels = [(k, w) for k, w in enumerate(words) if COUNT_RE.match(w[4])]
    if not labels:
        return []
    k = IDX_DPI / 72.0
    img = img if img is not None else finder.render(page, IDX_DPI)
    H, W = img.shape[:2]
    text = _words_mask(img.shape, words, k)
    # Every label proposes the pictures it could belong to; afterwards each picture
    # goes to at most one label, closest pair first (two labels side by side must
    # not both claim the same part).
    proposals = []        # (distance, label no., picture key, build args)
    for idx, w in labels:
        lx0, ly0, lx1, ly1 = w[0] * k, w[1] * k, w[2] * k, w[3] * k
        # background = colour around the label, text pixels excluded
        bx0, by0 = int(max(lx0 - 5 * k, 0)), int(max(ly0 - 2 * k, 0))
        bx1, by1 = int(min(lx1 + 5 * k, W)), int(min(ly1 + 2 * k, H))
        patch, tpatch = img[by0:by1, bx0:bx1], text[by0:by1, bx0:bx1]
        bgpx = patch[tpatch == 0]
        if len(bgpx) < 5:
            continue
        bg = np.median(bgpx, axis=0)
        bg_spread = float(np.percentile(np.abs(bgpx.astype(np.int16) - bg).max(axis=1), 90))
        tol = max(26.0, bg_spread * 2 + 10)

        # search window above the label
        wx0, wx1 = int(max(lx0 - 45 * k, 0)), int(min(lx0 + 230 * k, W))
        wy0, wy1 = int(max(ly0 - 230 * k, 0)), int(min(ly0 + 1, H))
        win = img[wy0:wy1, wx0:wx1].astype(np.int16)
        fg = (np.abs(win - bg).max(axis=2) > tol).astype(np.uint8) * 255
        # Parts have dark outlines: strong edges count too. This keeps light parts
        # (light gray, tan, white) whole on a light, textured background.
        gray = cv2.GaussianBlur(cv2.cvtColor(img[wy0:wy1, wx0:wx1], cv2.COLOR_BGR2GRAY), (3, 3), 0)
        edge = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        fg[edge > 160] = 255
        fg[text[wy0:wy1, wx0:wx1] > 0] = 0
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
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

    out = []
    used_labels, used_pics = set(), set()
    for d, idx, key, (w, box, crop, mask) in sorted(proposals, key=lambda t: t[0]):
        if idx in used_labels or key in used_pics:
            continue
        used_labels.add(idx)
        used_pics.add(key)
        eid = None
        nxt = words[idx + 1] if idx + 1 < len(words) else None
        if nxt and ID_RE.match(nxt[4]) and abs(nxt[0] - w[0]) < 4:
            eid = nxt[4]
        out.append(Entry(book, page.number, int(COUNT_RE.match(w[4]).group(1)),
                         box, tuple(w[:4]), crop, mask, eid))
    return out


# ------------------------------------------------------------------ similarity

class Feat:
    """Precomputed matching features of one entry."""
    __slots__ = ("gray", "mask", "colour", "aspect", "size")

    def __init__(self, e: Entry):
        g = cv2.cvtColor(e.image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.gray = cv2.GaussianBlur(g, (0, 0), 1.0)
        self.mask = e.mask
        self.colour = finder._colour_desc(e.image, e.mask)
        h, w = e.mask.shape
        self.aspect = w / h
        self.size = np.sqrt(max(cv2.countNonZero(e.mask), 1))


def _ncc(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    m = m > 0
    if m.sum() < 10:
        return 0.0
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


def similarity(s: Feat, p: Feat) -> dict:
    """Compare a step entry `s` with a parts list entry `p` (resized onto p)."""
    h, w = p.mask.shape
    sg = cv2.resize(s.gray, (w, h), interpolation=cv2.INTER_AREA)
    sm = cv2.resize(s.mask, (w, h), interpolation=cv2.INTER_NEAREST)
    inter = cv2.countNonZero(cv2.bitwise_and(sm, p.mask))
    union = cv2.countNonZero(cv2.bitwise_or(sm, p.mask))
    iou = inter / union if union else 0.0
    # shading pattern, allowing a 1-2 px shift
    best = -1.0
    both = cv2.bitwise_or(sm, p.mask)
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(sg, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            best = max(best, _ncc(shifted, p.gray, both))
    return dict(ncc=best, iou=iou,
                cdist=finder.colour_distance(s.colour, p.colour),
                aspect=abs(np.log(s.aspect / p.aspect)),
                scale=s.size / p.size)


# ------------------------------------------------------------------ the index

# Weights tuned on set 9515 (2 books, 235 parts): 71% of parts get exactly the
# parts list quantity; a hand check of 30 random assignments found 28 right.
W_COLOUR = 0.01
W_ASPECT = 0.25
MAYBE_MARGIN = 0.05           # 2nd guess this close to the 1st -> show as "maybe"
CACHE_VERSION = 3


def pair_score(f: dict) -> float:
    return f["ncc"] - W_COLOUR * f["cdist"] - W_ASPECT * f["aspect"]


@dataclass
class Index:
    paths: list
    plist: list                    # parts list entries (have element_id)
    steps: list                    # parts-box entries in the building steps
    cands: list                    # per step entry: [(score, plist index), ...] best first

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
        c = self.cands[n]
        return c[0][1] if c else None

    def uses(self, j: int) -> list[tuple[Entry, bool]]:
        """Step entries showing parts list entry j: (entry, sure). 'Not sure' means
        another part was a near-tie (shown as 'maybe')."""
        out = []
        for i, c in enumerate(self.cands):
            if not c:
                continue
            margin = c[0][0] - c[1][0] if len(c) > 1 else 1.0
            if c[0][1] == j:
                out.append((self.steps[i], margin >= MAYBE_MARGIN))
            elif len(c) > 1 and c[1][1] == j and margin < MAYBE_MARGIN:
                out.append((self.steps[i], False))
        return out


def _extract_job(args):
    path, book, pages = args
    doc = pymupdf.open(path)
    out = []
    for p in pages:
        page = doc[p]
        words = page.get_text("words")
        if not any(COUNT_RE.match(w[4]) for w in words):
            continue
        out += extract_entries(page, book, words=words)
    return out


_PL = None


def _init_pairs(plist):
    global _PL
    _PL = [Feat(e) for e in plist]


def _pairs_job(steps):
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
        res.append(cands[:3])
    return res


def cache_path(paths: list, cache_dir: str) -> str:
    import hashlib
    import os
    h = hashlib.sha1(str(CACHE_VERSION).encode())
    for p in paths:
        st = os.stat(p)
        h.update(f"{os.path.abspath(p)}|{st.st_size}|{int(st.st_mtime)}".encode())
    return os.path.join(cache_dir, f"index_{h.hexdigest()[:16]}.pkl")


def build_index(paths: list, workers: int = 8, progress=None, cancelled=None,
                page_counts: Optional[list] = None) -> Optional[Index]:
    """Read all PDFs of a set and match every parts-box entry to the parts list.
    progress(done, total) is called along the way. Returns None if cancelled."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = []
    for b, path in enumerate(paths):
        n = page_counts[b] if page_counts else pymupdf.open(path).page_count
        jobs += [(path, b, list(range(p, min(p + 8, n)))) for p in range(0, n, 8)]
    entries = []
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_extract_job, j) for j in jobs]
        for k, f in enumerate(futs):
            if cancelled and cancelled():
                ex.shutdown(cancel_futures=True)
                return None
            entries += f.result()
            if progress:
                progress(k + 1, 2 * len(jobs))
    plist = [e for e in entries if e.element_id]
    steps = [e for e in entries if not e.element_id]
    cands: list = []
    if plist and steps:
        chunks = [steps[i:i + 12] for i in range(0, len(steps), 12)]
        with ProcessPoolExecutor(workers, initializer=_init_pairs, initargs=(plist,)) as ex:
            futs = [ex.submit(_pairs_job, c) for c in chunks]
            for k, f in enumerate(futs):
                if cancelled and cancelled():
                    ex.shutdown(cancel_futures=True)
                    return None
                cands += f.result()
                if progress:
                    progress(len(jobs) + int(len(jobs) * (k + 1) / len(chunks)), 2 * len(jobs))
    for e in steps:          # step crops aren't needed after matching
        e.image = e.mask = None
    return Index(list(paths), plist, steps, cands)


def load_or_build(paths: list, cache_dir: str, **kw) -> Optional[Index]:
    import os
    import pickle
    cp = cache_path(paths, cache_dir)
    if os.path.exists(cp):
        try:
            with open(cp, "rb") as f:
                idx = pickle.load(f)
            idx.paths = list(paths)
            return idx
        except Exception:
            pass
    idx = build_index(paths, **kw)
    if idx is not None:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cp, "wb") as f:
            pickle.dump(idx, f)
    return idx
