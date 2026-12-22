"""Where's My Brick? - the sets you have opened: recent list, cover pictures,
build progress and missing pieces. Kept in <data folder>/library/sets.json.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field

import pymupdf


def set_key(paths: list[str]) -> str:
    """Same books = same set, even when the folder was moved or renamed."""
    parts = []
    for p in sorted(paths, key=lambda p: os.path.basename(p).lower()):
        try:
            size = os.path.getsize(p)
        except OSError:
            size = 0
        parts.append(f"{os.path.basename(p).lower()}:{size}")
    return "|".join(parts)


def _slug(key: str) -> str:
    import hashlib
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def guess_set_number(paths: list[str], first_doc: pymupdf.Document | None = None) -> str:
    """The set number: from the download folder name, else the biggest 4-6 digit
    number on the first cover."""
    for p in paths:
        d = os.path.basename(os.path.dirname(p))
        if re.fullmatch(r"\d{3,7}(-\d)?", d):
            return d
    try:
        doc = first_doc or pymupdf.open(paths[0])
        best = None
        for w in doc[0].get_text("words"):
            if re.fullmatch(r"\d{4,6}", w[4]):
                h = w[3] - w[1]
                if best is None or h > best[0]:
                    best = (h, w[4])
        if best and best[0] >= 14:
            return best[1]
    except Exception:
        pass
    return ""


@dataclass
class SetState:
    key: str
    paths: list = field(default_factory=list)
    title: str = ""                       # "Set 9515", or the file name
    pages: int = 0
    books: int = 1
    last_opened: float = 0.0
    last_page: int = 0                    # page shown when the set was closed
    progress_page: int = -1               # "I'm building here" bookmark (-1 = none)
    progress_percent: int = -1            # share of the pieces placed before the bookmark (-1 = unknown)
    missing: dict = field(default_factory=dict)   # element ID -> pieces missing
    have: dict = field(default_factory=dict)      # element ID -> pieces counted off while sorting
    corrections: dict = field(default_factory=dict)  # parts-box entry -> right element ID ("" = none)
    # where a parts-box entry's pieces went on the model, by hand (boxes in PDF points):
    # entry -> {"here": marked boxes, "wrong": estimated boxes that are wrong}
    marks: dict = field(default_factory=dict)

    @property
    def cover_file(self) -> str:
        return _slug(self.key) + ".png"


class Library:
    def __init__(self, folder: str):
        self.folder = folder
        self.file = os.path.join(folder, "sets.json")
        self.sets: dict[str, SetState] = {}
        self._load()

    def _load(self):
        try:
            with open(self.file, encoding="utf-8") as f:
                raw = json.load(f)
            names = SetState.__dataclass_fields__
            for d in raw.get("sets", []):
                s = SetState(**{k: v for k, v in d.items() if k in names})
                s.missing = {str(k): int(v) for k, v in s.missing.items() if int(v) > 0}
                s.have = {str(k): int(v) for k, v in s.have.items() if int(v) > 0}
                s.corrections = {str(k): str(v) for k, v in s.corrections.items()}
                s.marks = {str(k): {w: [[float(c) for c in b] for b in v.get(w, []) if len(b) == 4]
                                    for w in ("here", "wrong")} for k, v in s.marks.items()}
                self.sets[s.key] = s
        except (OSError, ValueError, TypeError):
            pass

    def save(self):
        os.makedirs(self.folder, exist_ok=True)
        tmp = self.file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"sets": [asdict(s) for s in self.sets.values()]}, f, indent=1)
        os.replace(tmp, self.file)

    # ------------------------------------------------------------------ sets
    def opened(self, paths: list[str], docs: list[pymupdf.Document]) -> SetState:
        """Record that a set was opened; make its cover picture the first time."""
        key = set_key(paths)
        s = self.sets.get(key)
        if s is None:
            num = guess_set_number(paths, docs[0] if docs else None)
            s = SetState(key=key, title=f"Set {num}" if num else os.path.splitext(os.path.basename(paths[0]))[0])
            self.sets[key] = s
        s.paths = list(paths)
        s.books = len(paths)
        s.pages = sum(d.page_count for d in docs)
        s.last_opened = time.time()
        cover = os.path.join(self.folder, "covers", s.cover_file)
        if not os.path.exists(cover) and docs:
            try:
                os.makedirs(os.path.dirname(cover), exist_ok=True)
                page = docs[0][0]
                z = 300 / max(page.rect.width, page.rect.height)
                page.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False).save(cover)
            except Exception:
                pass
        self.save()
        return s

    def recent(self, n: int = 8) -> list[SetState]:
        """Recently opened sets whose files still exist, newest first."""
        out = [s for s in sorted(self.sets.values(), key=lambda s: -s.last_opened)
               if s.paths and all(os.path.exists(p) for p in s.paths)]
        return out[:n]

    def cover_path(self, s: SetState) -> str:
        return os.path.join(self.folder, "covers", s.cover_file)

    def forget(self, key: str):
        s = self.sets.pop(key, None)
        if s:
            try:
                os.remove(self.cover_path(s))
            except OSError:
                pass
            self.save()


# ------------------------------------------------------------------- export
def missing_rows(index, state: SetState, names=None, page_name=None) -> list[dict]:
    """The missing pieces with what they block: one row per part."""
    by_id = {pe.element_id: j for j, pe in enumerate(index.plist)}
    rows = []
    for eid, n in state.missing.items():
        j = by_id.get(eid)
        if j is None or n <= 0:
            continue
        pe = index.plist[j]
        info = names.get(eid) if names else None
        uses = sorted({(e.book, e.page) for e, sure in index.uses(j) if sure})
        rows.append(dict(element_id=eid, qty=n, of=pe.count,
                         part=info[0] if info else "", name=info[1] if info else "",
                         colour=info[2] if info else "", colour_id=info[4] if info else "",
                         pages=uses,
                         pages_text=", ".join(page_name(b, p) for b, p in uses) if page_name else ""))
    rows.sort(key=lambda r: (r["pages"][0] if r["pages"] else (99, 9999), r["element_id"]))
    return rows


def export_text(rows, title: str) -> str:
    lines = [f"Missing pieces - {title}", ""]
    for r in rows:
        desc = f"{r['colour']} {r['name']}".strip() or "Part"
        where = f"  (first needed: {r['pages_text'].split(', ')[0]})" if r["pages_text"] else ""
        lines.append(f"{r['qty']}x  {r['element_id']}  {desc}{where}")
    lines += ["", f"{sum(r['qty'] for r in rows)} pieces, {len(rows)} different parts.",
              "Order by element ID at LEGO Pick a Brick or Bricks & Pieces."]
    return "\n".join(lines)


def export_pdf(rows, title: str, pictures: dict, path: str):
    """The missing list as an A4 PDF to print: a box to tick, a picture, the name and
    the pages that need it. pictures: {element ID: PNG data}."""
    import pymupdf
    text = lambda s: s.replace("–", "-").encode("latin-1", "replace").decode("latin-1")
    grey, W, H, M, ROW = (0.4, 0.4, 0.4), 595, 842, 42, 62

    def fit(s, width, size, font="helv"):
        s = text(s)
        if pymupdf.get_text_length(s, font, size) <= width:
            return s
        while s and pymupdf.get_text_length(s + "...", font, size) > width:
            s = s[:-1]
        return s.rstrip(" ,") + "..."
    doc = pymupdf.open()
    per_first, per_page = (H - 110 - 50) // ROW, (H - M - 50) // ROW
    pages = [rows[:per_first]]
    rest = rows[per_first:]
    while rest:
        pages.append(rest[:per_page])
        rest = rest[per_page:]
    for k, part in enumerate(pages):
        page = doc.new_page(width=W, height=H)
        y = M
        if k == 0:
            page.insert_text((M, 58), fit(f"Missing pieces: {title}", W - 2 * M, 18, "hebo"), fontsize=18, fontname="hebo")
            n = sum(r["qty"] for r in rows)
            page.insert_text((M, 78), f"{n} piece{'s' if n != 1 else ''}, {len(rows)} different part"
                                      f"{'s' if len(rows) != 1 else ''}, in the order you need them",
                             fontsize=10, color=grey)
            y = 96
        for r in part:
            page.draw_rect((M, y + 22, M + 14, y + 36), color=grey, width=1)
            if r["element_id"] in pictures:
                page.insert_image((M + 26, y + 5, M + 106, y + ROW - 5), stream=pictures[r["element_id"]])
            page.insert_text((M + 118, y + 36), f"{r['qty']}×", fontsize=16, fontname="hebo")
            x, width = M + 160, W - 2 * M - 172
            name = f"{r['colour']} {r['name']}".strip() or "Part"
            page.insert_text((x, y + 20), fit(name, width, 11, "hebo"), fontsize=11, fontname="hebo")
            page.insert_text((x, y + 35), f"Element {r['element_id']}, {r['of']} in the set", fontsize=9, color=grey)
            where = f"Needed on: {r['pages_text']}" if r["pages_text"] else "Not found in the steps"
            page.insert_text((x, y + 49), fit(where, width, 9), fontsize=9, color=grey)
            page.draw_line((M, y + ROW), (W - M, y + ROW), color=(0.85, 0.85, 0.85), width=0.5)
            y += ROW
        page.insert_text((M, H - 26), f"Page {k + 1} of {len(pages)}", fontsize=8, color=grey)
    doc.save(path, garbage=3, deflate=True)
    doc.close()


def export_csv(rows) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["Element ID", "Quantity", "Part", "Colour", "Name", "Used on"])
    for r in rows:
        w.writerow([r["element_id"], r["qty"], r["part"], r["colour"], r["name"], r["pages_text"]])
    return buf.getvalue()


def export_rebrickable(rows) -> str:
    """Rebrickable's part list import format (Part, Color, Quantity). Rebrickable
    can turn it into a BrickLink wanted list. Parts without a known part number
    are left out."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["Part", "Color", "Quantity"])
    for r in rows:
        if r["part"] and r["colour_id"] != "":
            w.writerow([r["part"], r["colour_id"], r["qty"]])
    return buf.getvalue()
