"""Measure the matching on a folder of test sets.

    .venv\\Scripts\\python evaluate.py testset\\9515 testset\\42115 ...
    .venv\\Scripts\\python evaluate.py                (every folder in testset)

Each folder holds one set's PDFs. The set's own parts list is the answer key: a
part counts as "exact" when the pieces found in the steps add up to the quantity
in the parts list. Totals can agree by luck, so check a sample by eye too.
Readings are kept in testset\\.cache; use --fresh after changing the matching.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
import time

import manual_index
import part_names
import settings as cfg

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "testset")
MINIFIG_RE = re.compile(r"\b(Minifig|Torso|Legs|Hips|Hair|Headgear|Helmet|Neckwear|Cape|Weapon|Lightsaber|"
                        r"Arm Mechanical|Leg Mechanical|Head Special|Head Wrap|Hat|Hood|Hipwear|Minidoll|Skeleton|"
                        r"Equipment|Messenger Pouch|Sports)\b", re.I)     # same as in app.py


def measure(folder: str, catalog, workers=8) -> dict:
    pdfs = sorted(glob.glob(os.path.join(folder, "*.pdf")))
    t = time.time()
    idx = manual_index.load_or_build(pdfs, os.path.join(ROOT, ".cache"), workers=workers)
    r = dict(set=os.path.basename(folder), seconds=round(time.time() - t, 1), pdfs=len(pdfs),
             parts=len(idx.plist), entries=len(idx.steps))
    if not idx.plist or not idx.steps:
        return r
    idx.set_corrections({})
    uses = idx.all_uses()
    r.update(list_pieces=sum(p.count for p in idx.plist), step_pieces=sum(e.count for e in idx.steps),
             models=idx.model_counts(idx.steps),
             maybe=sum(1 for i in range(len(idx.steps)) if len(idx._entry_parts(i)) > 1),
             exact=0, over=0, under=0, none=0, none_minifig=0, wrong=[])
    for j, pe in enumerate(idx.plist):
        n = idx.pieces([e for e, sure in uses.get(j, []) if sure])
        name = catalog.describe(pe.element_id)
        kind = "exact" if n == pe.count else "none" if n == 0 else "over" if n > pe.count else "under"
        r[kind] += 1
        if kind == "none" and MINIFIG_RE.search(name):
            r["none_minifig"] += 1
        if kind != "exact":
            r["wrong"].append([pe.element_id, name, pe.count, n])
    return r


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    folders = args or sorted(d for d in glob.glob(os.path.join(ROOT, "*")) if os.path.isdir(d)
                             and os.path.basename(d) not in (".cache", "examples"))
    if "--fresh" in sys.argv:
        for f in folders:
            p = manual_index.cache_path(sorted(glob.glob(os.path.join(f, "*.pdf"))), os.path.join(ROOT, ".cache"))
            if os.path.exists(p):
                os.remove(p)
    workers = next((int(a[10:]) for a in sys.argv if a.startswith("--workers=")), 8)
    catalog = part_names.Catalog(cfg.CATALOG_DIR)
    catalog.load()
    print(f"{'set':>8} {'parts':>6} {'exact':>12} {'over':>5} {'under':>6} {'none':>5} {'(minifig)':>9} "
          f"{'maybe':>6} {'pieces in steps/list':>21} {'time':>6}")
    for f in folders:
        r = measure(f, catalog, workers)
        if "exact" not in r:
            print(f"{r['set']:>8} {r['parts']:>6}  can't be measured: {r['entries']} step entries, "
                  f"{r['parts']} parts list entries")
        else:
            print(f"{r['set']:>8} {r['parts']:>6} {r['exact']:>6} ({r['exact'] / r['parts']:.0%}) {r['over']:>5} "
                  f"{r['under']:>6} {r['none']:>5} {r['none_minifig']:>9} {r['maybe']:>6} "
                  f"{r['step_pieces']:>12} / {r['list_pieces']:<6} {r['seconds']:>5.0f}s"
                  + (f"  models: {r['models']}" if len(r["models"]) > 1 else ""), flush=True)
        with open(os.path.join(ROOT, f"{r['set']}.json"), "w", encoding="utf-8") as fh:
            json.dump(r, fh, indent=1)


if __name__ == "__main__":
    main()
