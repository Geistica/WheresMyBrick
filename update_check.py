"""Is there a newer version? Asks GitHub for the latest release, at most once a day.

Nothing is downloaded or installed, and nothing about the user or their manuals is
sent: it's a plain request for a public page."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.request

import settings as cfg

API_URL = "https://api.github.com/repos/Geistica/WheresMyBrick/releases/latest"
DOWNLOAD_PAGE = cfg.REPO_URL + "/releases/latest"
EVERY = 24 * 3600


def parse(version: str) -> tuple | None:
    """"v1.10.2" -> (1, 10, 2); None if it isn't a plain version number."""
    m = re.fullmatch(r"v?(\d+)\.(\d+)(?:\.(\d+))?", str(version).strip())
    return tuple(int(x or 0) for x in m.groups()) if m else None


def is_newer(latest: str, current: str = cfg.VERSION) -> bool:
    a, b = parse(latest), parse(current)
    return bool(a and b and a > b)


def due(last_check: float) -> bool:
    age = time.time() - last_check
    return age >= EVERY or age < 0            # < 0: the clock was set back


def fetch_latest(timeout: float = 10) -> str | None:
    """The latest release's version, or None (offline, GitHub busy, ...)."""
    req = urllib.request.Request(API_URL, headers={"User-Agent": cfg.APP_ID,
                                                   "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            tag = str(json.loads(r.read(1_000_000)).get("tag_name", ""))
    except Exception:
        return None
    return tag.lstrip("v") if parse(tag) else None


class Check:
    """Runs fetch_latest in the background: poll `done`, then read `latest`."""

    def __init__(self):
        self.done = False
        self.latest: str | None = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            self.latest = fetch_latest()
        finally:
            self.done = True
