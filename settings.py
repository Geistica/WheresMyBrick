"""Where's My Brick? - settings and where files are kept.

Run from source: everything stays in the project folder (settings.json, .cache,
Manuals), like before.
Run as the .exe: settings and cache go to %LOCALAPPDATA%\\WheresMyBrick and
downloaded manuals to Documents\\Where's My Brick (changeable in Settings).
A file named "portable.txt" next to the .exe keeps everything next to it instead.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass, field, fields

APP_NAME = "Where's My Brick?"
APP_ID = "WheresMyBrick"
VERSION = "1.11.0"
REPO_URL = "https://github.com/Geistica/WheresMyBrick"

FROZEN = getattr(sys, "frozen", False)
APP_DIR = os.path.dirname(sys.executable if FROZEN else os.path.abspath(__file__))
PORTABLE = not FROZEN or os.path.exists(os.path.join(APP_DIR, "portable.txt"))


def _documents_dir() -> str:
    if sys.platform == "win32":
        try:  # the real Documents folder, also when it was moved (e.g. to OneDrive)
            import ctypes
            from ctypes import wintypes
            buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:
                return buf.value
        except Exception:
            pass
    return os.path.join(os.path.expanduser("~"), "Documents")


if PORTABLE:
    DATA_DIR = APP_DIR
    CACHE_DIR = os.path.join(APP_DIR, ".cache")
    DEFAULT_MANUALS_DIR = os.path.join(APP_DIR, "Manuals")
else:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    DATA_DIR = os.path.join(base, APP_ID)
    CACHE_DIR = os.path.join(DATA_DIR, "cache")
    DEFAULT_MANUALS_DIR = os.path.join(_documents_dir(), "Where's My Brick")

SETTINGS_FILE = os.path.join(DATA_DIR, "settings.json")
LIBRARY_DIR = os.path.join(DATA_DIR, "library")     # recent sets, covers, progress, missing pieces
CATALOG_DIR = os.path.join(DATA_DIR, "catalog")     # part names (Rebrickable downloads)

THEMES = {"system": "Same as Windows", "light": "Light", "dark": "Dark"}
HIGHLIGHTS = {  # name: (sure match, maybe match) as RGB
    "orange": ((255, 106, 0), (222, 168, 0)),
    "magenta": ((230, 0, 126), (222, 168, 0)),
    "green": ((16, 160, 60), (222, 168, 0)),
    "blue": ((0, 120, 215), (222, 168, 0)),
}


@dataclass
class Settings:
    theme: str = "system"                 # system | light | dark
    highlight: str = "orange"
    manuals_dir: str = ""                 # "" = default folder
    reopen_last: bool = True
    last_files: list = field(default_factory=list)
    same_colour: bool = True
    strictness: float = 0.90
    workers: int = 0                      # 0 = automatic
    part_names: bool = True               # download part names from Rebrickable
    step_mode: bool = False               # show the parts of the page below it
    show_added: bool = True               # dashed box where a piece went on the model
    show_maybe: bool = True               # and a thinner one where the app isn't sure
    check_updates: bool = True            # ask GitHub once a day for a newer version
    last_update_check: float = 0.0        # time of the last answer
    latest_version: str = ""              # what it said
    geometry: str = ""

    # ---------------------------------------------------------------- derived
    @property
    def manuals_folder(self) -> str:
        return self.manuals_dir or DEFAULT_MANUALS_DIR

    @property
    def worker_count(self) -> int:
        auto = max(1, min(8, (os.cpu_count() or 2) - 1))
        return auto if self.workers <= 0 else max(1, min(self.workers, os.cpu_count() or 1))

    def resolved_theme(self) -> str:
        if self.theme in ("light", "dark"):
            return self.theme
        return "dark" if windows_uses_dark_mode() else "light"

    # ------------------------------------------------------------- load/save
    @classmethod
    def load(cls) -> "Settings":
        s = cls()
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as f:
                data = json.load(f)
            names = {f.name: f for f in fields(cls)}
            for k, v in data.items():
                if k in names:
                    default = getattr(s, k)
                    if isinstance(default, bool):
                        v = bool(v)
                    elif isinstance(default, (int, float)) and not isinstance(v, (int, float)):
                        continue
                    setattr(s, k, v)
        except (OSError, ValueError):
            pass
        if s.theme not in THEMES:
            s.theme = "system"
        if s.highlight not in HIGHLIGHTS:
            s.highlight = "orange"
        return s

    def save(self):
        try:
            os.makedirs(DATA_DIR, exist_ok=True)
            tmp = SETTINGS_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(asdict(self), f, indent=2)
            os.replace(tmp, SETTINGS_FILE)
        except OSError:
            pass          # settings are a convenience; never crash over them


def windows_uses_dark_mode() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
            return winreg.QueryValueEx(k, "AppsUseLightTheme")[0] == 0
    except OSError:
        return False


# --------------------------------------------------------------------- cache

def cache_usage() -> tuple[int, int]:
    """(bytes, number of saved manual readings) in the cache folder."""
    total = n = 0
    if os.path.isdir(CACHE_DIR):
        for name in os.listdir(CACHE_DIR):
            p = os.path.join(CACHE_DIR, name)
            if os.path.isfile(p):
                total += os.path.getsize(p)
                n += name.endswith(".pkl")
    return total, n


def clear_cache() -> int:
    """Delete the saved manual readings. Returns the bytes freed."""
    size, _ = cache_usage()
    if os.path.isdir(CACHE_DIR):
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
    return size


def human_size(n: int) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"
