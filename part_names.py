"""Part and colour names for LEGO element IDs ("302326" -> "Plate 1 x 2", "Black").

Uses Rebrickable's free catalog downloads (https://rebrickable.com/downloads/),
no account or API key needed. The three files (~2 MB) are downloaded once and
refreshed after a month.
"""

from __future__ import annotations

import csv
import gzip
import io
import os
import threading
import time
import urllib.request

BASE = "https://cdn.rebrickable.com/media/downloads/"
FILES = ("elements.csv.gz", "parts.csv.gz", "colors.csv.gz")
MAX_AGE = 30 * 24 * 3600
UA = "WheresMyBrick (+https://github.com/Geistica/WheresMyBrick)"


class Catalog:
    """Element ID -> (part number, part name, colour name, colour RGB)."""

    def __init__(self, folder: str):
        self.folder = folder
        self.elements: dict[str, tuple] = {}
        self.ready = False
        self.error: str | None = None
        self.loading = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------- loading
    def _fresh(self) -> bool:
        paths = [os.path.join(self.folder, f) for f in FILES]
        return all(os.path.exists(p) and time.time() - os.path.getmtime(p) < MAX_AGE for p in paths)

    def _download(self):
        os.makedirs(self.folder, exist_ok=True)
        for f in FILES:
            req = urllib.request.Request(BASE + f, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            gzip.decompress(data)                      # must be valid gzip
            tmp = os.path.join(self.folder, f + ".tmp")
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, os.path.join(self.folder, f))

    @staticmethod
    def _rows(path):
        with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
            yield from csv.DictReader(f)

    def _load(self):
        parts = {r["part_num"]: r["name"] for r in self._rows(os.path.join(self.folder, "parts.csv.gz"))}
        colours = {r["id"]: (r["name"], r["rgb"]) for r in self._rows(os.path.join(self.folder, "colors.csv.gz"))}
        el = {}
        for r in self._rows(os.path.join(self.folder, "elements.csv.gz")):
            c = colours.get(r["color_id"], ("", ""))
            el[r["element_id"]] = (r["part_num"], parts.get(r["part_num"], ""), c[0], c[1], r["color_id"])
        self.elements = el

    def load(self, allow_download: bool = True):
        """Load the catalog, downloading it first if needed. Safe to call from a thread."""
        with self._lock:
            try:
                have = all(os.path.exists(os.path.join(self.folder, f)) for f in FILES)
                if allow_download and not self._fresh():
                    try:
                        self._download()
                    except Exception as e:
                        if not have:
                            raise
                        self.error = f"Couldn't refresh part names: {e}"
                elif not have:
                    return
                self._load()
                self.ready = True
            except Exception as e:
                self.error = f"Couldn't load part names: {e}"
            finally:
                self.loading = False

    def load_in_background(self, allow_download: bool = True):
        if self.loading or self.ready:
            return
        self.loading = True
        self.error = None
        threading.Thread(target=self.load, args=(allow_download,), daemon=True).start()

    # -------------------------------------------------------------- lookup
    def get(self, element_id: str | None):
        """(part number, name, colour name, rgb hex, Rebrickable colour id) or None."""
        return self.elements.get(element_id or "") if self.ready else None

    def describe(self, element_id: str | None) -> str:
        """'Black Plate 1 x 2', or '' if unknown."""
        e = self.get(element_id)
        if not e:
            return ""
        return f"{e[2]} {e[1]}".strip()

    def size_on_disk(self) -> int:
        return sum(os.path.getsize(os.path.join(self.folder, f))
                   for f in FILES if os.path.exists(os.path.join(self.folder, f)))


if __name__ == "__main__":
    import sys
    c = Catalog(sys.argv[1] if len(sys.argv) > 1 else "catalog")
    t = time.time()
    c.load()
    print(f"{len(c.elements)} elements in {time.time() - t:.1f}s", c.error or "")
    for eid in sys.argv[2:] or ["302326", "4211815", "6029578"]:
        print(eid, "->", c.describe(eid) or "?", c.get(eid))
