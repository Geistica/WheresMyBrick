"""Collect picture pairs (step picture, parts list picture) for training a matcher.

    .venv\\Scripts\\python make_examples.py [testset\\9515 ...]      (default: all)

Uses the readings made by evaluate.py. Writes testset\\examples\\<set>\\: PNG
crops and pairs.jsonl with one line per parts-box entry:
  step      the picture from the building step
  part      the matching parts list picture
  others    parts list pictures the rules found most similar, but which are wrong
A match is only used when it's sure and the part's total is exactly the parts list
quantity. Keep whole sets apart for testing, never single pictures.
"""

from __future__ import annotations

import glob
import json
import os
import sys

import cv2
import pymupdf

import finder
import manual_index
from evaluate import ROOT


def export(folder: str) -> tuple[int, int]:
    pdfs = sorted(glob.glob(os.path.join(folder, "*.pdf")))
    idx = manual_index.load_or_build(pdfs, os.path.join(ROOT, ".cache"))
    if not idx.plist or not idx.steps:
        return 0, 0
    idx.set_corrections({})
    uses = idx.all_uses()
    exact = {j for j, pe in enumerate(idx.plist)
             if sum(e.count for e, sure in uses.get(j, []) if sure) == pe.count}
    out = os.path.join(ROOT, "examples", os.path.basename(folder))
    os.makedirs(out, exist_ok=True)
    for j, pe in enumerate(idx.plist):
        cv2.imwrite(os.path.join(out, f"part_{j}.png"), pe.image)
    docs = [pymupdf.open(p) for p in pdfs]
    k = manual_index.IDX_DPI / 72
    page_no, img, n = None, None, 0
    with open(os.path.join(out, "pairs.jsonl"), "w", encoding="utf-8") as f:
        for i, e in enumerate(idx.steps):
            parts = idx._entry_parts(i)
            if len(parts) != 1 or not parts[0][1] or parts[0][0] not in exact:
                continue
            if page_no != (e.book, e.page):
                page_no = (e.book, e.page)
                img = finder.render(docs[e.book][e.page], manual_index.IDX_DPI)
            x0, y0, x1, y1 = (int(round(v * k)) for v in e.box)
            crop = img[max(y0, 0):y1, max(x0, 0):x1]
            if not crop.size:
                continue
            j = parts[0][0]
            cv2.imwrite(os.path.join(out, f"step_{i}.png"), crop)
            f.write(json.dumps(dict(step=f"step_{i}.png", part=f"part_{j}.png", element_id=idx.plist[j].element_id,
                                    count=e.count, book=e.book, page=e.page,
                                    others=[f"part_{c}.png" for _, c in idx.cands[i] if c != j])) + "\n")
            n += 1
    return n, len(idx.steps)


def main():
    folders = sys.argv[1:] or sorted(d for d in glob.glob(os.path.join(ROOT, "*"))
                                     if os.path.basename(d) not in (".cache", "examples") and os.path.isdir(d))
    for f in folders:
        n, of = export(f)
        print(f"{os.path.basename(f):>8}: {n} examples from {of} step entries", flush=True)


if __name__ == "__main__":
    main()
