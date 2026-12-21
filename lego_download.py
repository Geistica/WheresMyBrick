"""Find and download the official building instruction PDFs of a LEGO set.

Reads the set's page on lego.com (service/building-instructions/<set number>).
The page carries its data as JSON (a <script id="__NEXT_DATA__"> block) with
one entry per booklet: its PDF link, cover image and "book 1 of 2".

    python lego_download.py 9515            # list and download into ./Manuals/9515

LEGO can change its website; if this stops working, the page layout changed.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

PAGE_URL = "https://www.lego.com/{locale}/service/building-instructions/{set_no}"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) WheresMyBrick"
TIMEOUT = 30


class LookupError_(Exception):
    """A user-facing problem: set not found, no instructions, no connection."""


@dataclass
class Booklet:
    url: str
    cover: str | None = None
    book: int | None = None          # 1-based number within its sequence
    total: int | None = None
    extra: bool = False              # "additional info" booklet (stickers, inserts)
    title: str = ""

    @property
    def filename(self) -> str:
        name = urllib.parse.unquote(os.path.basename(self.url.split("?")[0]))
        return re.sub(r'[<>:"/\\|?*]', "_", name)

    @property
    def kind(self) -> str:
        if self.extra:
            alt = re.search(r"(?i)model|alt", self.filename)
            return "Other model" if alt else "Extra booklet"
        if self.book and self.total and self.total > 1:
            return f"Book {self.book} of {self.total}"
        return "Instructions"

    @property
    def label(self) -> str:
        return f"{self.kind}  ({self.filename})"


@dataclass
class SetInfo:
    set_no: str
    name: str = ""
    booklets: list[Booklet] = field(default_factory=list)


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "en"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read()


def _walk(obj):
    """Yield every dict inside a JSON value."""
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def parse_page(html: str, set_no: str) -> SetInfo:
    m = re.search(r'<script[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        raise LookupError_("lego.com's page looks different than expected (no set data found).")
    data = json.loads(m.group(1))
    info = SetInfo(set_no)
    seen = set()
    for d in _walk(data):
        if "buildingInstructions" in d and isinstance(d["buildingInstructions"], list):
            if not info.name:
                info.name = str(d.get("name") or d.get("productName") or "").strip()
            for bi in d["buildingInstructions"]:
                pdf = (bi or {}).get("pdf") or {}
                url = pdf.get("pdfUrl")
                if not url or url in seen:
                    continue
                seen.add(url)
                seq = bi.get("sequence") or {}
                info.booklets.append(Booklet(
                    url=url,
                    cover=(pdf.get("coverImage") or {}).get("src"),
                    book=_int(seq.get("element")),
                    total=_int(seq.get("total")),
                    extra=bool(bi.get("isAdditionalInfoBooklet")),
                    title=str((pdf.get("coverImage") or {}).get("alt") or ""),
                ))
    if not info.name:
        info.name = next((b.title for b in info.booklets if b.title), "")
    return info


def lookup(set_no: str, locale: str = "en-us") -> SetInfo:
    """The instruction booklets of a set. Raises LookupError_ with a readable message."""
    set_no = set_no.strip()
    if not re.fullmatch(r"\d{3,7}(-\d{1,2})?", set_no):
        raise LookupError_("A set number is 3 to 7 digits, like 9515 or 75192.")
    set_no = set_no.split("-")[0]
    try:
        html = _get(PAGE_URL.format(locale=locale, set_no=set_no)).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise LookupError_(f"lego.com has no instructions page for set {set_no}.") from e
        raise LookupError_(f"lego.com answered with error {e.code}. Try again later.") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise LookupError_("Couldn't reach lego.com. Check your internet connection.") from e
    info = parse_page(html, set_no)
    if not info.booklets:
        raise LookupError_(f"lego.com has no instruction PDFs for set {set_no}.")
    # main booklets first, in book order; extras last
    info.booklets.sort(key=lambda b: (b.extra, b.book or 99))
    return info


def download(booklet: Booklet, folder: str, progress=None, cancelled=None) -> str:
    """Download one PDF into folder (skipped if already there). Returns its path.

    progress(done_bytes, total_bytes) is called while downloading.
    """
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, booklet.filename)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    tmp = path + ".part"
    req = urllib.request.Request(booklet.url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                if cancelled and cancelled():
                    raise LookupError_("Download cancelled.")
                chunk = r.read(256 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
        with open(tmp, "rb") as f:
            if f.read(5) != b"%PDF-":
                raise LookupError_(f"{booklet.filename} isn't a PDF; lego.com may have changed.")
        os.replace(tmp, path)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise LookupError_(f"Download of {booklet.filename} failed: {e}") from e
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    folder_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Manuals")
    for set_no in sys.argv[1:]:
        try:
            info = lookup(set_no)
        except LookupError_ as e:
            print(f"{set_no}: {e}")
            continue
        print(f"{info.set_no} {info.name}")
        for b in info.booklets:
            print("  ", b.label)
            path = download(b, os.path.join(folder_root, info.set_no),
                            progress=lambda d, t: print(f"\r     {d / 1e6:5.1f} / {t / 1e6:.1f} MB", end=""))
            print(f"\r     saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
