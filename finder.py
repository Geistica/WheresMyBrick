"""Core matching engine: find where a LEGO part picture appears in an instruction PDF.

How it works
------------
1. You give it a picture of the part, usually cut from the parts list at the back
   of the manual. The page background around the part is detected and masked out,
   so only the part's own pixels count.
2. Every page is rendered and searched with multi-scale template matching, because
   the parts box of each step can draw the part a bit larger or smaller.
3. Each candidate is checked on colour: its whole light-to-dark shading range is
   compared, so dark red doesn't pass as red and black doesn't pass as dark gray.
   This check can be turned off.
4. A candidate must be a whole part, not a piece of a bigger one: the area just
   around it has to be background ("isolation").
5. In LEGO manuals every part in a step's parts box has an "Nx" count label as
   text. If the PDF has those labels, only hits with a label count, and the labels
   are added up so you can compare with the parts list ("found 6 of 6").

Can also be used from the command line:
    python finder.py --part part.png book1.pdf [book2.pdf ...] [--threshold 0.8] [--any-colour]
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np
import pymupdf

SEARCH_DPI = 150                     # resolution pages are searched at
DEFAULT_SCALES = tuple(np.geomspace(0.55, 1.8, 15))
DEFAULT_THRESHOLD = 0.90             # shape similarity 0..1 (tuned on a real 2-book manual)
DEFAULT_COLOUR_TOLERANCE = 12.0      # max colour difference (CIE Lab units)
DEFAULT_MIN_ISOLATION = 0.0          # min share of the surrounding ring that is background
MAX_HITS_PER_PAGE = 40
COUNT_RE = re.compile(r"^(\d{1,3})x$")
ID_RE = re.compile(r"^\d{6,7}$")


@dataclass
class Hit:
    x: float          # PDF points, top-left
    y: float
    w: float
    h: float
    score: float
    colour_dist: float = 0.0
    isolation: float = 1.0
    count: Optional[int] = None   # the "Nx" label next to the hit, if any
    maybe: bool = False           # not sure: another part looks almost the same
    times: int = 1                # in a sub-model built this many times (count includes it)


@dataclass
class PageResult:
    page: int                     # 0-based page index
    hits: list[Hit] = field(default_factory=list)

    @property
    def best(self) -> float:
        return max(h.score for h in self.hits)

    @property
    def pieces(self) -> int:
        """Pieces used on this page according to the count labels (1 if unlabeled)."""
        return sum(h.count or 1 for h in self.hits)


@dataclass
class Template:
    image: np.ndarray             # BGR, tightly cropped around the part
    mask: np.ndarray              # uint8 0/255, part pixels
    colour: np.ndarray            # colour descriptor, see _colour_desc
    source_doc: Optional[str] = None  # which PDF the part was picked from
    source_page: Optional[int] = None
    source_rect: Optional[tuple[float, float, float, float]] = None  # PDF points


# --------------------------------------------------------------------- rendering

def render(page: pymupdf.Page, dpi: int = SEARCH_DPI,
           clip: Optional[pymupdf.Rect] = None) -> np.ndarray:
    """Render a page (or part of it) to a BGR numpy image."""
    pix = page.get_pixmap(dpi=dpi, alpha=False, clip=clip,
                          colorspace=pymupdf.csRGB)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------- template

def _colour_desc(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Colour descriptor of a part: [L 10%, L 50%, L 90%, a median, b median].

    Manual drawings shade each part from dark to light. Comparing the whole
    lightness range (not one average) separates black from dark gray, and
    red from dark red.
    """
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    inner = cv2.erode(mask, np.ones((3, 3), np.uint8))
    if cv2.countNonZero(inner) < 12:
        inner = mask
    px = lab[inner > 0]
    if len(px) == 0:
        return np.zeros(5)
    L = np.percentile(px[:, 0], [10, 50, 90])
    return np.array([*L, np.median(px[:, 1]), np.median(px[:, 2])])


def colour_distance(d1: np.ndarray, d2: np.ndarray) -> float:
    dl = d1[:3] - d2[:3]
    return float(np.sqrt(np.mean(dl ** 2) + (d1[3] - d2[3]) ** 2 + (d1[4] - d2[4]) ** 2))


def prepare_template(crop_bgr: np.ndarray) -> Template:
    """Separate the part from the page background and crop tightly around it."""
    h, w = crop_bgr.shape[:2]
    if h < 4 or w < 4:
        raise ValueError("Selection is too small.")

    # Background colour = median of the selection's outer border.
    b = 2
    border = np.concatenate([crop_bgr[:b].reshape(-1, 3), crop_bgr[-b:].reshape(-1, 3),
                             crop_bgr[:, :b].reshape(-1, 3), crop_bgr[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    diff = np.linalg.norm(crop_bgr.astype(np.float32) - bg, axis=2)
    fg = (diff > 30).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    # Fill the outline so light-coloured parts (white, tan) keep their inside.
    mask = np.zeros_like(fg)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= 4]
    cv2.drawContours(mask, contours, -1, 255, thickness=cv2.FILLED)

    if cv2.countNonZero(mask) < 0.03 * h * w:
        # Could not tell part from background: use the whole selection.
        mask = np.full((h, w), 255, np.uint8)
        return Template(crop_bgr.copy(), mask, _colour_desc(crop_bgr, mask))

    ys, xs = np.nonzero(mask)
    pad = 2
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, h)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, w)
    img, mask = crop_bgr[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1].copy()
    return Template(img, mask, _colour_desc(img, mask))


def template_from_pdf(doc: pymupdf.Document, page_index: int,
                      rect: tuple[float, float, float, float],
                      doc_id: Optional[str] = None) -> Template:
    """Build a template from a rectangle (PDF points) on a page of the manual."""
    clip = pymupdf.Rect(*rect)
    crop = render(doc[page_index], SEARCH_DPI, clip=clip)
    t = prepare_template(crop)
    t.source_doc, t.source_page, t.source_rect = doc_id, page_index, tuple(rect)
    return t


def template_from_image(path: str, image_dpi: float = SEARCH_DPI) -> Template:
    """Build a template from an image file (assumed to be drawn at `image_dpi`)."""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Can't read image: {path}")
    if image_dpi != SEARCH_DPI:
        f = SEARCH_DPI / image_dpi
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return prepare_template(img)


# ---------------------------------------------------------------------- matching

def _overlaps(a, b) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    return ix * iy > 0.3 * min(aw * ah, bw * bh)


def _prep_gray(bgr: np.ndarray, sigma: float) -> np.ndarray:
    """Grayscale + blur: shape matching tolerant of small size/offset differences."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(g, (0, 0), sigma)


def _match(img: np.ndarray, timg: np.ndarray, tmask: np.ndarray) -> np.ndarray:
    res = cv2.matchTemplate(img, timg, cv2.TM_CCOEFF_NORMED, mask=tmask)
    res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(res, -1, 1)


def _scaled(t_gray: np.ndarray, t_mask: np.ndarray, s: float):
    tw = int(round(t_gray.shape[1] * s))
    th = int(round(t_gray.shape[0] * s))
    if tw < 6 or th < 6:
        return None
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return (cv2.resize(t_gray, (tw, th), interpolation=interp),
            cv2.resize(t_mask, (tw, th), interpolation=cv2.INTER_NEAREST))


def _isolation(page_img: np.ndarray, x: int, y: int, w: int, h: int, mask: np.ndarray) -> float:
    """How clearly the hit stands on its own: the weakest side of a ring around it.

    For each side (left/right/top/bottom) the share of ring pixels that look like
    background (close to the ring's most common colour). A 1x2 plate "found" inside
    a 1x6 plate fails on the side where the bigger plate continues.
    """
    ph, pw = page_img.shape[:2]
    gap, width = max(2, int(0.04 * max(w, h))), max(3, int(0.10 * max(w, h)))
    pad = gap + width
    X0, Y0 = max(x - pad, 0), max(y - pad, 0)
    X1, Y1 = min(x + w + pad, pw), min(y + h + pad, ph)
    region = page_img[Y0:Y1, X0:X1].astype(np.int16)
    big = np.zeros(region.shape[:2], np.uint8)
    big[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = mask
    inner = cv2.dilate(big, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8))
    outer = cv2.dilate(big, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    ring = (outer > 0) & (inner == 0)
    if ring.sum() < 20:
        return 1.0
    px = region[ring]
    # background colour = the most common (quantised) colour in the ring
    q = (px // 16).astype(np.int32)
    keys = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
    mode = np.bincount(keys).argmax()
    bg = px[keys == mode].mean(axis=0)
    is_bg = np.abs(region - bg).max(axis=2) <= 24
    ys, xs = np.nonzero(ring)
    cx, cy = (x - X0) + w / 2, (y - Y0) + h / 2
    sides = [xs < cx - w / 2 + gap, xs > cx + w / 2 - gap, ys < cy - h / 2 + gap, ys > cy + h / 2 - gap]
    worst = 1.0
    for sel in sides:
        if sel.sum() >= 6:
            worst = min(worst, float(is_bg[ys[sel], xs[sel]].mean()))
    return worst


def search_page(page_img: np.ndarray, t: Template,
                scales=DEFAULT_SCALES,
                threshold: float = DEFAULT_THRESHOLD,
                match_colour: bool = True,
                colour_tolerance: float = DEFAULT_COLOUR_TOLERANCE) -> list[tuple]:
    """Return hits as (x, y, w, h, score, colour_dist, isolation) in page-image pixels.

    Pass 1 (coarse): half resolution, a spread of sizes, loose threshold -> candidates.
    Pass 2 (fine):   full resolution around each candidate, tightly spaced sizes.
    """
    ph, pw = page_img.shape[:2]
    # Slightly widen the mask so the part's dark outline is always included.
    mask = cv2.dilate(t.mask, np.ones((5, 5), np.uint8))
    t_full = _prep_gray(t.image, 1.2)
    p_full = _prep_gray(page_img, 1.2)

    # ---- pass 1: coarse
    f = 0.4
    p_small = cv2.resize(_prep_gray(page_img, 2.0), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    t_small = cv2.resize(_prep_gray(t.image, 2.0), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    m_small = cv2.resize(mask, (t_small.shape[1], t_small.shape[0]), interpolation=cv2.INTER_NEAREST)
    coarse_thr = max(threshold - 0.25, 0.3)
    candidates = []  # (score, scale, cx, cy) centre in full-res pixels
    for s in scales:
        st = _scaled(t_small, m_small, s)
        if st is None:
            continue
        timg, tmask = st
        th, tw = timg.shape
        if tw >= p_small.shape[1] or th >= p_small.shape[0] or cv2.countNonZero(tmask) < 12:
            continue
        res = _match(p_small, timg, tmask)
        for _ in range(MAX_HITS_PER_PAGE * 2):
            _, score, _, (x, y) = cv2.minMaxLoc(res)
            if score < coarse_thr:
                break
            candidates.append((score, s, (x + tw / 2) / f, (y + th / 2) / f))
            res[max(y - th // 2, 0):y + th // 2 + 1, max(x - tw // 2, 0):x + tw // 2 + 1] = -1

    # Keep one candidate per spot (the best scoring scale).
    candidates.sort(key=lambda c: -c[0])
    spots = []
    for c in candidates:
        _, s, cx, cy = c
        w, h = t.image.shape[1] * s, t.image.shape[0] * s
        if all(abs(cx - o[2]) > w / 3 or abs(cy - o[3]) > h / 3 for o in spots):
            spots.append(c)
        if len(spots) >= MAX_HITS_PER_PAGE * 2:
            break

    # ---- pass 2: fine
    hits: list[tuple] = []
    for _, s0, cx, cy in spots:
        best = None
        for s in s0 * np.geomspace(0.92, 1.08, 9):
            st = _scaled(t_full, mask, s)
            if st is None:
                continue
            timg, tmask = st
            th, tw = timg.shape
            # search window: template size + some slack around the candidate centre
            slack = int(max(tw, th) * 0.25) + 4
            x0 = int(max(cx - tw / 2 - slack, 0)); y0 = int(max(cy - th / 2 - slack, 0))
            x1 = int(min(cx + tw / 2 + slack, pw)); y1 = int(min(cy + th / 2 + slack, ph))
            if x1 - x0 < tw or y1 - y0 < th:
                continue
            res = _match(p_full[y0:y1, x0:x1], timg, tmask)
            _, score, _, (x, y) = cv2.minMaxLoc(res)
            if best is None or score > best[0]:
                best = (score, x0 + x, y0 + y, tw, th, tmask)
        if best is None or best[0] < threshold:
            continue
        score, x, y, w, h, m = best
        if any(_overlaps((x, y, w, h), hb[:4]) for hb in hits):
            continue
        # compare colour only on the part itself (undilated mask)
        core = cv2.resize(t.mask, (w, h), interpolation=cv2.INTER_NEAREST)
        cdist = colour_distance(_colour_desc(page_img[y:y + h, x:x + w], core), t.colour)
        if match_colour and cdist > colour_tolerance:
            continue
        iso = _isolation(page_img, x, y, w, h, core)
        hits.append((x, y, w, h, float(score), cdist, iso))
        if len(hits) >= MAX_HITS_PER_PAGE:
            break
    hits.sort(key=lambda hb: -hb[4])
    return hits


_has_labels_cache: dict[str, bool] = {}


def has_count_labels(doc: pymupdf.Document) -> bool:
    """True if the PDF has "Nx" count labels as text (most LEGO manuals since ~2005)."""
    key = doc.name or str(id(doc))
    if key not in _has_labels_cache:
        n = doc.page_count
        sample = range(0, n, max(1, n // 20))
        with_labels = sum(1 for i in sample
                          if any(COUNT_RE.match(w[4]) for w in doc[i].get_text("words")))
        _has_labels_cache[key] = with_labels >= max(2, 0.25 * len(sample))
    return _has_labels_cache[key]


def is_parts_list(words) -> bool:
    """Parts list pages carry element IDs (6-7 digit numbers) as text."""
    return sum(1 for w in words if ID_RE.match(w[4])) >= 10


def count_label(words, x: float, y: float, w: float, h: float) -> Optional[int]:
    """The "Nx" label of a part in a parts box: just below its left edge."""
    best = None
    for wd in words:
        m = COUNT_RE.match(wd[4])
        if not m:
            continue
        lx, ly = wd[0], wd[1]
        if x - 0.5 * w - 4 <= lx <= x + 0.6 * w and y + 0.4 * h <= ly <= y + h + max(10, 0.4 * h):
            d = abs(ly - (y + h)) + 0.3 * abs(lx - x)
            if best is None or d < best[0]:
                best = (d, int(m.group(1)))
    return best[1] if best else None


def find_part(doc: pymupdf.Document, t: Template,
              threshold: float = DEFAULT_THRESHOLD,
              match_colour: bool = True,
              pages: Optional[range] = None,
              doc_id: Optional[str] = None,
              colour_tolerance: float = DEFAULT_COLOUR_TOLERANCE,
              min_isolation: float = DEFAULT_MIN_ISOLATION,
              require_label: Optional[bool] = None,
              skip_parts_list: bool = True,
              progress: Optional[Callable[[int, int], None]] = None,
              cancelled: Optional[Callable[[], bool]] = None) -> list[PageResult]:
    """Search the whole manual. Returns pages that contain the part, in page order.

    require_label: only keep hits that have an "Nx" count label next to them.
    None = automatic (yes if the PDF has such labels).
    skip_parts_list: don't report the parts list pages (it's not where a part is used).
    """
    pages = pages if pages is not None else range(doc.page_count)
    to_pt = 72.0 / SEARCH_DPI
    if require_label is None:
        require_label = has_count_labels(doc)
    results: list[PageResult] = []

    for n, i in enumerate(pages):
        if cancelled and cancelled():
            break
        words = doc[i].get_text("words")
        if skip_parts_list and is_parts_list(words):
            if progress:
                progress(n + 1, len(pages))
            continue
        img = render(doc[i], SEARCH_DPI)
        found = []
        for x, y, w, h, score, cdist, iso in search_page(img, t, threshold=threshold,
                                                         match_colour=match_colour,
                                                         colour_tolerance=colour_tolerance):
            if iso < min_isolation:
                continue
            hit = Hit(x * to_pt, y * to_pt, w * to_pt, h * to_pt, score, cdist, iso)
            hit.count = count_label(words, hit.x, hit.y, hit.w, hit.h)
            if require_label and hit.count is None:
                continue
            # Skip the very spot the part was picked from.
            if (t.source_doc == doc_id and t.source_page == i
                    and t.source_rect is not None and _overlaps(
                    (hit.x, hit.y, hit.w, hit.h),
                    (t.source_rect[0], t.source_rect[1],
                     t.source_rect[2] - t.source_rect[0],
                     t.source_rect[3] - t.source_rect[1]))):
                continue
            found.append(hit)
        if found:
            results.append(PageResult(i, found))
        if progress:
            progress(n + 1, len(pages))
    return results


# --------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Find the pages of a LEGO manual that show a part.")
    ap.add_argument("pdfs", nargs="+", help="instruction manual PDF(s); give all books of a set")
    ap.add_argument("--part", required=True,
                    help="image of the part (crop it from the manual's parts list)")
    ap.add_argument("--image-dpi", type=float, default=SEARCH_DPI,
                    help=f"resolution the part image was cut at (default {SEARCH_DPI})")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help=f"shape similarity needed, 0-1 (default {DEFAULT_THRESHOLD})")
    ap.add_argument("--any-colour", action="store_true", help="ignore colour, match shape only")
    a = ap.parse_args(argv)

    t = template_from_image(a.part, a.image_dpi)
    found = 0
    for path in a.pdfs:
        doc = pymupdf.open(path)
        name = path if len(a.pdfs) > 1 else None
        res = find_part(doc, t, a.threshold, not a.any_colour,
                        progress=lambda d, n: print(f"\rSearching {path}: page {d}/{n}",
                                                    end="", file=sys.stderr))
        print(file=sys.stderr)
        for r in res:
            prefix = f"{name}, page" if name else "Page"
            print(f"{prefix} {r.page + 1}: {r.pieces} piece(s) in {len(r.hits)} spot(s), best {r.best:.2f}")
        found += len(res)
    if not found:
        print("Part not found. Try a lower --threshold or --any-colour.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
