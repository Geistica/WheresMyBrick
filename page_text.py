"""The words on a manual page, also for scanned manuals.

Most PDFs from lego.com contain their text. Some from about 2008 to 2010 only have a
picture of every page. words() reads the numbers on those with a small network
(digits.onnx, trained on the digits of manuals that do have text): the "2x" labels, the
element IDs in the parts list, and the step numbers. Other text isn't read.
"""

import os
import re
import sys
import threading

import cv2
import numpy as np
import pymupdf

HERE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
NET_FILE = os.path.join(HERE, "digits.onnx")
CHARS = "0123456789x?"      # what the network tells apart ("?": something else)
UP = 3                      # the page is enlarged this much to separate the characters
BADGE = -7                  # "block number" of a word that is a length badge
BATCH = 64                  # always this many pictures at once: cv2.dnn can crash if it changes
USUAL_WIDTH = 575.0         # pt; scanned pages are stored larger than the printed ones
MIN_SCAN_WIDTH = 700        # px; less than that and the small text can't be read

_local = threading.local()
_cache: dict = {}
_lock = threading.Lock()


def is_scan(page: pymupdf.Page) -> bool:
    """A page that is one big picture without any text."""
    pics = page.get_image_info()
    if not pics or len(pics) > 4:
        return False
    big = max(pics, key=lambda p: p["width"] * p["height"])
    x0, y0, x1, y1 = big["bbox"]
    return big["width"] >= MIN_SCAN_WIDTH and (x1 - x0) * (y1 - y0) >= 0.8 * abs(page.rect) \
        and not page.get_text("words")


def scale(page: pymupdf.Page) -> float:
    """How much larger than usual the page is stored (1 for pages with text)."""
    return max(1.0, page.rect.width / USUAL_WIDTH) if is_scan(page) else 1.0


def words(page: pymupdf.Page) -> list:
    """page.get_text("words"), or what can be read on a scanned page."""
    found = page.get_text("words")
    if found or not is_scan(page):
        return found
    key = (page.parent.name, page.number)
    with _lock:
        if page.parent.name and key in _cache:
            return _cache[key]
    found = _read(page)
    with _lock:
        _cache[key] = found
    return found


def lengths(page: pymupdf.Page) -> list:
    """The length badges of a page that has text otherwise, as words."""
    if _net() is None:
        return []
    z = 144 / 72
    pix = page.get_pixmap(dpi=144, alpha=False, colorspace=pymupdf.csRGB)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
    return [(*(v / z for v in w[:4]), w[4], BADGE, w[5], 0) for w in _badges(rgb)]


def has_scans(doc: pymupdf.Document) -> bool:
    n = doc.page_count
    return sum(is_scan(doc[p]) for p in {n // 4, n // 2, 3 * n // 4}) >= 2


def known(page: pymupdf.Page) -> list:
    """words(), but a scanned page that hasn't been read yet isn't read now (that takes
    about half a second)."""
    found = page.get_text("words")
    if found:
        return found
    with _lock:
        return _cache.get((page.parent.name, page.number), found)


def remember(path: str, number: int, found: list):
    """Keep what another process has read."""
    with _lock:
        _cache[(path, number)] = found


# ------------------------------------------------------------------ the network
def _net():
    if not hasattr(_local, "net"):
        try:
            with open(NET_FILE, "rb") as fh:
                _local.net = cv2.dnn.readNetFromONNX(np.frombuffer(fh.read(), np.uint8))
        except (OSError, cv2.error):
            _local.net = None
    return _local.net


def _sure(pics) -> np.ndarray:
    """For every character picture how likely it is each of CHARS."""
    net, out = _net(), []
    for i in range(0, len(pics), BATCH):
        part = pics[i:i + BATCH]
        b = np.zeros((BATCH, 1, 20, 20), np.float32)
        b[:len(part), 0] = part
        net.setInput(b)
        out.append(net.forward()[:len(part)].copy())
    y = np.vstack(out)
    y = np.exp(y - y.max(1, keepdims=True))
    return y / y.sum(1, keepdims=True)


def _char(q: np.ndarray, s: int = 20) -> np.ndarray:
    """A character (dark = 1) as the network wants it: 20 px high, centred."""
    q = np.clip(q / max(float(q.max()), 0.1), 0, 1)
    h, w = q.shape
    nw = max(2, min(s, round(w * s / h)))
    out = np.zeros((s, s), np.float32)
    x = (s - nw) // 2
    out[:, x:x + nw] = cv2.resize(q, (nw, s), interpolation=cv2.INTER_AREA)
    return out


# ------------------------------------------------------------------ reading a page
def _read(page) -> list:
    if _net() is None:
        return []
    width = max(p["width"] for p in page.get_image_info())
    dpi = max(36, round(72 * width / page.rect.width))
    pix = page.get_pixmap(dpi=dpi, alpha=False, colorspace=pymupdf.csRGB)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    found: list = []
    # The second pass is stricter about what is dark: it finds labels that touch a drawing
    for w in _pass(gray, 0.62) + _pass(gray, 0.42):
        hit = [o for o in found if min(o[2], w[2]) > max(o[0], w[0])
               and min(o[3], w[3]) - max(o[1], w[1]) > 0.3 * (w[3] - w[1])]
        if not hit:
            found.append(w)
        elif w[4].endswith("x") > max(o[4].endswith("x") for o in hit) or (
                len(w[4]) > max(len(o[4]) for o in hit) and re.fullmatch(r"\d{6,7}|\d+x", w[4])):
            found = [o for o in found if o not in hit] + [w]
    # The large step numbers, on a smaller picture of the page
    third = cv2.resize(gray, None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA)
    for w in _pass(third, 0.62):
        w = (*(v * 3 for v in w[:4]), w[4])
        if w[3] - w[1] >= 18 and len(w[4]) <= 4 and w[4][0] != "0" and not any(
                min(o[2], w[2]) > max(o[0], w[0]) and min(o[3], w[3]) > max(o[1], w[1]) for o in found):
            found.append(w)
    z, out = dpi / 72, []
    badges = _badges(rgb)
    found = [w for w in found if not any(b[0] - 3 < (w[0] + w[2]) / 2 < b[2] + 3
                                         and b[1] - 3 < (w[1] + w[3]) / 2 < b[3] + 3 for b in badges)]
    for block, words_ in ((0, found), (BADGE, badges)):
        for x0, y0, x1, y1, text, *more in words_:
            pad = 0 if block else 0.2 * (y1 - y0)      # words in a PDF are a little higher than their digits
            out.append((x0 / z, (y0 - pad) / z, x1 / z, (y1 + pad) / z, text, block, *(more or [0]), 0))
    return sorted(out, key=lambda w: (w[1], w[0]))


def _badges(rgb) -> list:
    """The length numbers of axles and beams: light blue digits in a small white disc or box.
    "?": there is a number, but it's too blurred to read. The last value: 1 for a disc
    (axles), 0 for a box (beams)."""
    big = cv2.resize(rgb, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    r, g, b = (big[..., i].astype(np.int16) for i in range(3))
    white = (r > 200).astype(np.uint8)
    blue = np.clip((np.minimum(g, b) - r) / 150.0, 0, 1).astype(np.float32)
    # JPEG blurs the colour, not the brightness: light blue is about 75 darker than white
    dark = np.clip((248 - cv2.cvtColor(big, cv2.COLOR_RGB2GRAY).astype(np.float32)) / 95.0, 0, 1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    boxes, disc, pics, owner = [], [], [], []
    for c in range(1, n):
        x, y, w, h, area = st[c]
        if not (8 * UP <= w <= 30 * UP and 8 * UP <= h <= 30 * UP and 0.7 < w / h < 1.4 and area > 0.35 * w * h):
            continue
        own = (lab[y:y + h, x:x + w] == c).astype(np.uint8)
        cnts, _ = cv2.findContours(own, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(own, cnts, -1, 1, cv2.FILLED)
        ink = blue[y:y + h, x:x + w] * cv2.erode(own, np.ones((5, 5), np.uint8))
        on = ink > 0.45
        cols, rows = np.flatnonzero(on.any(0)), np.flatnonzero(on.any(1))
        if len(cols) < 4 or own.mean() < 0.65 or not 0.25 * h < rows[-1] - rows[0] + 1 < 0.85 * h:
            continue
        x0, x1, y0, y1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
        if abs((x0 + x1) / 2 - w / 2) > 0.2 * w or abs((y0 + y1) / 2 - h / 2) > 0.2 * h:
            continue
        part, tall, n_ = (dark[y:y + h, x:x + w] * own)[y0:y1, x0:x1], y1 - y0, len(boxes)
        edge = 2 * UP                   # the whole disc with its outline, so that it isn't cut out with the part
        disc.append(int(own.mean() < 0.9))
        boxes.append((x - edge, y - edge, x + w + edge, y + h + edge))
        if x1 - x0 <= 0.95 * tall:
            pics.append(_char(part))
            owner.append((n_, 0, 1))
        if x1 - x0 > 0.55 * tall:                       # two digits: try the thin places between them
            total = part.sum(0)
            for cut in range(max(2, int(0.2 * len(total))), min(len(total) - 2, int(0.8 * len(total)) + 1)):
                if total[cut] <= total[cut - 1] and total[cut] <= total[cut + 1] and total[cut] < 0.35 * tall:
                    for k, q in enumerate((part[:, :cut], part[:, cut:])):
                        pics.append(_char(q))
                        owner.append((n_, cut, k))
    if not pics:
        return []
    q, best = _sure(pics)[:, :10], {}           # it's certainly a number
    q = q / q.sum(1, keepdims=True)
    options: dict = {}
    for (n_, cut, k), row in zip(owner, q):
        t = int(row.argmax())
        options.setdefault((n_, cut), []).append((k, CHARS[t], float(row[t])))
    for (n_, _), chars in options.items():
        low = min(c[2] for c in chars)
        text = "".join(c[1] for c in sorted(chars))
        if low > 0.6 and text[0] != "0" and low > best.get(n_, (0,))[0]:
            best[n_] = (low, text)
    return [(*(float(v) / UP for v in b), best.get(n_, (0, "?"))[1], disc[n_]) for n_, b in enumerate(boxes)]


def _blobs(gray, dark):
    """Dark spots that could be characters: boxes, enlarged page, its background, labels, sizes."""
    g = cv2.resize(gray, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    small = cv2.resize(g, None, fx=1 / 6, fy=1 / 6, interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.medianBlur(small, 21), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
    mask = (g.astype(np.float32) < bg.astype(np.float32) * dark).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    w, h, area = st[:, 2], st[:, 3], st[:, 4]
    ok = (h >= 4 * UP) & (h <= 32 * UP) & (w <= 7 * h) & (area >= 0.15 * w * h)
    ok[0] = False
    return [tuple(int(v) for v in st[i][:4]) for i in np.flatnonzero(ok)], g, bg, lab, st


def _darkness(g, bg, y0, y1, x0, x1):
    base = np.maximum(bg[y0:y1, x0:x1].astype(np.float32), 1)
    return np.clip((base - g[y0:y1, x0:x1]) / base, 0, 1)


def _rows(boxes, char, sure) -> list:
    """Spots next to each other on one line: [(spot numbers, has a sure character)]."""
    n = len(boxes)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    order = sorted(range(n), key=lambda i: boxes[i][0])
    for a, i in enumerate(order):
        x, y, w, h = boxes[i]
        for j in order[a + 1:]:
            x2, y2, _, h2 = boxes[j]
            if x2 > x + w + 0.6 * 32 * UP:
                break
            big = max(h, h2)
            if x2 <= x + w + 0.6 * big and min(h, h2) > 0.55 * big and abs(y + h - y2 - h2) < 0.25 * big:
                parent[root(j)] = root(i)
    groups: dict = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    out = []
    for m in groups.values():
        w = max(boxes[i][0] + boxes[i][2] for i in m) - min(boxes[i][0] for i in m)
        h = max(boxes[i][3] for i in m)
        if any(char[i] < 11 and sure[i] > 0.8 for i in m):
            out.append((m, True))
        elif 5 * UP <= h <= 14 * UP and h < w < 3.5 * h:    # touching characters: only as "2x"
            out.append((m, False))
    return out


def _pass(gray, dark) -> list:
    """[(x0, y0, x1, y1, text)] in px of the page picture."""
    boxes, g, bg, lab, st = _blobs(gray, dark)
    if not boxes:
        return []
    q = _sure([_char(_darkness(g, bg, y, y + h, x, x + w)) for x, y, w, h in boxes])
    char, sure = q.argmax(1), q.max(1)
    jobs, pics = [], []
    for m, certain in _rows(boxes, char, sure):
        heights = [boxes[i][3] for i in m if char[i] < 11 and boxes[i][2] < 1.1 * boxes[i][3]]
        h = max(heights or [boxes[m[0]][3]])
        x0, x1 = min(boxes[i][0] for i in m), max(boxes[i][0] + boxes[i][2] for i in m)
        y1 = int(np.median([boxes[i][1] + boxes[i][3] for i in m]))
        y0 = max(0, min(boxes[i][1] for i in m), y1 - round(1.25 * h))
        y1 = min(g.shape[0], y1 + 1)
        if x1 - x0 > 9 * h:
            continue
        strip = _darkness(g, bg, y0, y1, x0, x1)
        part = lab[y0:y1, x0:x1]
        for c in np.unique(part[part > 0]):     # what sticks out of the line belongs to a drawing
            if st[c][1] < y0 - 0.15 * h or st[c][1] + st[c][3] > y1 + 0.15 * h:
                strip[cv2.dilate((part == c).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
        ink, total = strip.max(0), strip.sum(0)
        cut = [0] + [c for c in range(1, len(total) - 1) if total[c] <= total[c - 1]
                     and total[c] < total[c + 1] and ink[c] < 0.75] + [len(total)]
        pieces = []                             # (from cut, to cut, picture number / None: empty / -1: a speck)
        for a in range(len(cut)):
            for b in range(a + 1, len(cut)):
                if cut[b] - cut[a] > h:
                    break
                on = strip[:, cut[a]:cut[b]] > 0.33
                c, r = np.flatnonzero(on.any(0)), np.flatnonzero(on.any(1))
                if not len(c):
                    pieces.append((a, b, None))
                elif r[-1] - r[0] + 1 < 0.5 * h or c[-1] - c[0] + 1 < 0.12 * h:
                    pieces.append((a, b, -1))
                else:
                    pieces.append((a, b, len(pics)))
                    pics.append(_char(strip[r[0]:r[-1] + 1, cut[a] + c[0]:cut[a] + c[-1] + 1]))
        jobs.append((x0, y0, y1, h, cut, pieces, certain))
    out = []
    if pics:
        q = _sure(pics)
        for job in jobs:
            w = _best_split(job, q)
            if w:
                out.append(w)

    def in_label(b):
        x, y = b[0] + b[2] / 2, b[1] + b[3] / 2
        return any(o[4].endswith("x") and o[0] - 2 <= x <= o[2] + 2 and o[1] - 2 <= y <= o[3] + 2 for o in out)
    alone = [b for b, c, s in zip(boxes, char, sure) if c == 10 and s > 0.8 and not in_label(b)]
    out += _before_x(g, bg, alone)
    return [(*(v / UP for v in o[:4]), o[4]) for o in out]


def _best_split(job, q) -> tuple:
    """The most likely way to split a line into characters, or None."""
    x0, y0, y1, h, cut, pieces, certain = job
    best = {0: (0.0, None, "", 1.0)}
    for end in range(1, len(cut)):
        options = []
        for a, b, i in pieces:
            if b != end or a not in best:
                continue
            w = (cut[b] - cut[a]) / h
            if i is None:
                score, ch, s = -0.02, " " if w > 0.3 else "", 1.0
            elif i < 0:
                score, ch, s = -2.0 * w - 0.6, "", 1.0
            else:
                t = int(q[i][:11].argmax())
                score, ch, s = float(np.log(q[i][t] + 1e-6)) - 0.15, CHARS[t], float(q[i][t])
            options.append((best[a][0] + score, a, ch, s))
        if options:
            best[end] = max(options)
    end = len(cut) - 1
    if end not in best:
        return None
    chars = []
    while end:
        _, a, ch, s = best[end]
        chars.append((cut[a], cut[end], ch, s))
        end = a
    chars = chars[::-1]
    text = "".join(c[2] for c in chars).strip()
    seen = [c for c in chars if c[2].strip()]
    if not seen or not re.fullmatch(r"\d{1,3}x|\d+", text):
        return None
    low = min(c[3] for c in seen)
    if low < 0.35 or np.mean([c[3] for c in seen]) < 0.7 or not certain and (text[-1] != "x" or low < 0.6):
        return None
    return x0 + seen[0][0], y0, x0 + seen[-1][1], y1, text


def _before_x(g, bg, boxes) -> list:
    """Labels of which only the "x" was found, because the number touches the drawing
    above it: read what is left of the "x", only as high as the line of text."""
    jobs, pics = [], []
    for x, y, w, h in boxes:
        if not 3.5 * UP <= h <= 11 * UP:
            continue
        for tall in {round(1.38 * h), round(1.5 * h)}:
            y0, y1, x0 = max(0, y + h - tall), y + h, max(0, x - round(2.7 * tall))
            if x - x0 < 4:
                continue
            strip = _darkness(g, bg, y0, y1, x0, x)
            n, total, free = x - x0, strip.sum(0), ~(strip > 0.33).any(0)
            cut = [c for c in range(1, n - 1) if total[c] <= total[c - 1] and total[c] < total[c + 1]
                   or free[c] != free[c - 1]] + [n]
            pieces = []
            for a in range(len(cut)):
                for b in range(a + 1, len(cut)):
                    if cut[b] - cut[a] > 0.95 * tall:
                        break
                    on = strip[:, cut[a]:cut[b]] > 0.33
                    c, r = np.flatnonzero(on.any(0)), np.flatnonzero(on.any(1))
                    if len(c) and c[-1] - c[0] + 1 >= 0.12 * tall and r[-1] - r[0] + 1 >= 0.8 * tall:
                        pieces.append((a, b, len(pics)))
                        pics.append(_char(strip[r[0]:r[-1] + 1, cut[a] + c[0]:cut[a] + c[-1] + 1]))
            jobs.append((x, y0, x + w, y1, tall, x0, cut, free, pieces))
    if not pics:
        return []
    q, best = _sure(pics), {}
    for x, y0, x1, y1, tall, x0, cut, free, pieces in jobs:
        end = len(cut) - 1
        state = {end: (0.0, "", 1.0)}           # from the "x" to the left
        for b in range(end, 0, -1):
            for a, b2, i in pieces if b in state else ():
                if b2 != b or len(state[b][1]) == 3:
                    continue
                t = int(q[i][:10].argmax())
                s = float(q[i][t])
                new = (state[b][0] + float(np.log(s + 1e-6)), CHARS[t] + state[b][1], min(state[b][2], s))
                if a not in state or new[0] > state[a][0]:
                    state[a] = new
        gap = max(1, round(0.22 * tall))
        for a, (score, text, low) in state.items():
            if not text or text[0] == "0" or low <= 0.6:
                continue
            left = free[max(0, cut[a] - gap):cut[a]]        # nothing directly in front of the number
            if len(left) and left.mean() > 0.7 and score / len(text) > best.get((x, y1), (-9,))[0]:
                best[(x, y1)] = (score / len(text), (x0 + cut[a], y0, x1, y1, text + "x"))
    return [v[1] for v in best.values()]
