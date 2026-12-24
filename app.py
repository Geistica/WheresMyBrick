"""Where's My Brick? - desktop app.

Open an instruction manual PDF (or all PDFs of a set: book 1, book 2, ...), drag
a box around a part (best taken from the parts list at the back of the manual)
and every page showing that part is listed, with the matches highlighted.

Two ways of finding a part:
  * Manual index (manual_index.py): for manuals with a text parts list, every
    parts-box entry is matched to the parts list once, in the background, and
    saved. Picking a part then shows its pages instantly.
  * Picture search (finder.py): searches every page for the picked picture.
    Used when the manual has no text parts list, or "Same colour only" is off.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import re
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import webbrowser
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont, ImageTk

import finder
import icon
import lego_download
import library
import manual_index
import page_text
import part_names
import update_check
import where_added
import settings as cfg

try:
    import sv_ttk
except ImportError:          # the app still works with the plain Tk theme
    sv_ttk = None

# ---------------------------------------------------------------- look & feel

PALETTES = {
    "light": dict(TEXT="#1b1b1b", MUTED="#616161", BORDER="#e3e3e3", ACCENT="#005fb8",
                  SEL_BG="#dbe8f6", HOVER_BG="#eef1f5", VIEW_BG="#e6e8eb", SHADOW="#c9cdd2",
                  CARD="#ffffff", BG="#fafafa", GOOD="#0f7b0f", WARN="#9d5d00"),
    "dark": dict(TEXT="#f3f3f3", MUTED="#a8a8a8", BORDER="#3d3d3d", ACCENT="#57c8ff",
                 SEL_BG="#2d3f52", HOVER_BG="#2f2f2f", VIEW_BG="#1a1a1a", SHADOW="#0c0c0c",
                 CARD="#2b2b2b", BG="#1c1c1c", GOOD="#6ccb5f", WARN="#f0b44c"),
}


class C:
    """Current colours (changed by set_palette)."""
    TEXT = MUTED = BORDER = ACCENT = SEL_BG = HOVER_BG = VIEW_BG = SHADOW = CARD = BG = GOOD = WARN = ""
    HIT = MAYBE = (0, 0, 0)
    DARK = False


def set_palette(mode: str, highlight: str = "orange"):
    for k, v in PALETTES[mode].items():
        setattr(C, k, v)
    C.HIT, C.MAYBE = cfg.HIGHLIGHTS.get(highlight, cfg.HIGHLIGHTS["orange"])
    C.DARK = mode == "dark"


set_palette("light")


def dark_title_bar(win: tk.Misc, dark: bool):
    """Windows 10/11: make the window's title bar dark or light to match the theme."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        win.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(win.winfo_id())
        val = ctypes.c_int(1 if dark else 0)
        for attr in (20, 19):          # DWMWA_USE_IMMERSIVE_DARK_MODE (new, old)
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(val), 4) == 0:
                break
    except Exception:
        pass

ICONS = {  # Segoe Fluent Icons / MDL2 code points
    "open": "\uE8E5", "add": "\uE710", "prev": "\uE76B", "next": "\uE76C",
    "list": "\uE8FD", "zoom_in": "\uE8A3", "zoom_out": "\uE71F", "fit": "\uE9A6",
    "search": "\uE721", "stop": "\uE71A", "download": "\uE896", "settings": "\uE713",
    "flag": "\uE7C1", "grid": "\uF0E2", "pages": "\uE8A5", "steps": "\uE762",
}


def _natural_key(path):
    """Sort 'book 2' before 'book 10'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(path))]


def book_number(doc: pymupdf.Document):
    """The book number printed on a LEGO manual's cover (the "1" / "2" next to the
    set number), or None. LEGO's file names (e.g. 6029710.pdf) don't follow book order."""
    try:
        words = doc[0].get_text("words")
    except Exception:
        return None
    nums = {int(w[4]) for w in words if re.fullmatch(r"[1-9]", w[4])}
    return nums.pop() if len(nums) == 1 else None


def _ui_font(name_options, size, weight="normal"):
    fams = set(tkfont.families())
    for n in name_options:
        if n in fams:
            return (n, size, weight) if weight != "normal" else (n, size)
    return ("TkDefaultFont", size, weight)


def _pil_font(size, bold=False):
    for f in (("segoeuib.ttf" if bold else "segoeui.ttf"), "arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _search_worker(paths, items, template, threshold, match_colour, q):
    """Runs in a separate process; streams results back through the queue.

    items: (global page index, book index, page index within that book)
    """
    try:
        docs = {}
        for g, b, local in items:
            if b not in docs:
                docs[b] = pymupdf.open(paths[b])
            for r in finder.find_part(docs[b], template, threshold, match_colour,
                                      pages=[local], doc_id=paths[b]):
                r.page = g
                q.put(("hit", r))
            q.put(("tick", None))
    except Exception as e:  # report instead of dying silently
        q.put(("error", repr(e)))
    q.put(("done", None))


# ------------------------------------------------------------------ widgets

class ResultList(ttk.Frame):
    """Scrollable list of result rows: thumbnail, page name, piece count."""

    def __init__(self, master, on_select, bg, fonts):
        super().__init__(master)
        self.on_select, self.bg, self.fonts = on_select, bg, fonts
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.sb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.sb.set)
        self.sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window(0, 0, anchor="nw", window=self.inner)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfig(self._win, width=e.width))
        for w in (self.canvas, self.inner):
            w.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
            w.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))
        self.rows: dict = {}
        self.selected = None
        self._imgs = []
        self.empty = tk.Label(self.inner, text="", bg=bg, fg=C.MUTED, font=fonts["small"],
                              justify="left", anchor="w", wraplength=290)
        self.empty.pack(fill="x", padx=4, pady=8)

    def _wheel(self, e):
        top, bottom = self.canvas.yview()
        if not (top <= 0 and bottom >= 1):
            self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units")

    def set_empty(self, text):
        self.empty.config(text=text)

    def set_rows(self, rows):
        """rows: list of dicts with key, thumb (PhotoImage|None), title, sub, maybe."""
        for r in self.rows.values():
            r["frame"].destroy()
        self.rows.clear()
        self._imgs = [r["thumb"] for r in rows if r.get("thumb")]
        self.empty.pack_forget() if rows else self.empty.pack(fill="x", padx=4, pady=8)
        for r in rows:
            f = tk.Frame(self.inner, bg=self.bg, cursor="hand2")
            f.pack(fill="x", pady=1)
            th = tk.Label(f, bg="white", width=72, height=52, bd=0, highlightthickness=1,
                          highlightbackground=C.BORDER)
            if r.get("thumb"):
                th.config(image=r["thumb"])
            th.pack(side="left", padx=(4, 10), pady=5)
            txt = tk.Frame(f, bg=self.bg)
            txt.pack(side="left", fill="x", expand=True)
            t1 = tk.Label(txt, text=r["title"], bg=self.bg, fg=C.TEXT, font=self.fonts["semibold"], anchor="w")
            t1.pack(fill="x")
            t2 = tk.Label(txt, text=r["sub"], bg=self.bg, fg=C.WARN if r.get("maybe") else C.MUTED,
                          font=self.fonts["small"], anchor="w")
            t2.pack(fill="x")
            widgets = (f, th, txt, t1, t2)
            for w in widgets:
                w.bind("<Button-1>", lambda e, k=r["key"]: self.on_select(k))
                w.bind("<Enter>", lambda e, k=r["key"]: self._paint(k, hover=True))
                w.bind("<Leave>", lambda e, k=r["key"]: self._paint(k))
                w.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel), add="+")
            self.rows[r["key"]] = {"frame": f, "bgw": (f, txt, t1, t2)}
        self.canvas.yview_moveto(0)
        self.select(self.selected, scroll=False)

    def _paint(self, key, hover=False):
        row = self.rows.get(key)
        if not row:
            return
        bg = C.SEL_BG if key == self.selected else (C.HOVER_BG if hover else self.bg)
        for w in row["bgw"]:
            w.config(bg=bg)

    def select(self, key, scroll=True):
        old, self.selected = self.selected, key
        self._paint(old)
        self._paint(key)
        if scroll and key in self.rows:
            self.update_idletasks()
            f = self.rows[key]["frame"]
            total = max(self.inner.winfo_height(), 1)
            top, bottom = self.canvas.yview()
            y0, y1 = f.winfo_y() / total, (f.winfo_y() + f.winfo_height()) / total
            if y0 < top or y1 > bottom:
                self.canvas.yview_moveto(max(0.0, y0 - 0.05))


MINIFIG_RE = re.compile(r"\b(Minifig|Torso|Legs|Hips|Hair|Headgear|Helmet|Neckwear|Cape|Weapon|Lightsaber|"
                        r"Arm Mechanical|Leg Mechanical|Head Special|Head Wrap|Hat|Hood|Hipwear|Minidoll|Skeleton|"
                        r"Equipment|Messenger Pouch|Sports)\b", re.I)


class PartsGrid(tk.Frame):
    """Every part of the set as a clickable tile, with search and filters.

    Tiles are drawn on one canvas (not one widget each): a set with 300 parts
    would otherwise need ~2000 windows, which takes seconds to show."""

    TILE_W, TILE_H, IMG_W, IMG_H, GAP = 156, 190, 132, 84, 12
    FILTERS = ("All parts", "Still to come (from bookmark)", "Missing pieces")

    def __init__(self, master, app: "App"):
        super().__init__(master, bg=C.VIEW_BG)
        self.app = app
        bar = ttk.Frame(self, padding=(12, 8))
        bar.pack(side="top", fill="x")
        if app.has_icons:
            ttk.Label(bar, text=ICONS["search"], font=app.fonts["icon"]).pack(side="left")
        self.search_var = tk.StringVar()
        self.search = ttk.Entry(bar, textvariable=self.search_var, width=30)
        self.search.pack(side="left", padx=(6, 0))
        self.search_var.trace_add("write", lambda *_: self._later())
        self.search.bind("<Escape>", lambda e: self.search_var.set(""))
        ttk.Label(bar, text="element ID, name or colour", style="Muted.TLabel").pack(side="left", padx=8)
        self.missing_btn = ttk.Button(bar, text="Missing pieces…", command=app.ask_missing)
        self.missing_btn.pack(side="right")
        self.count_btn = ttk.Button(bar, text="Count pieces", command=self.toggle_counting)
        self.count_btn.pack(side="right", padx=(0, 8))
        self.filter_var = tk.StringVar(value=self.FILTERS[0])
        ttk.Combobox(bar, textvariable=self.filter_var, values=self.FILTERS, state="readonly",
                     width=28).pack(side="right", padx=8)
        self.filter_var.trace_add("write", lambda *_: self.relayout())
        self.count_label = ttk.Label(bar, text="", style="Muted.TLabel")
        self.count_label.pack(side="right", padx=8)
        # counting off the pieces you have, e.g. while sorting a used set
        self.counting = False
        cb = self.count_bar = ttk.Frame(self, padding=(12, 0, 12, 8))
        self.have_label = ttk.Label(cb, text="", style="Section.TLabel")
        self.have_label.pack(side="left")
        ttk.Label(cb, text="Click: one more · right-click: one less · Shift+click: all of them",
                  style="Muted.TLabel").pack(side="left", padx=12)
        self.rest_btn = ttk.Button(cb, text="Rest is missing…", command=self.rest_is_missing)
        self.rest_btn.pack(side="right")
        self.reset_btn = ttk.Button(cb, text="Start over…", command=self.reset_counts)
        self.reset_btn.pack(side="right", padx=8)
        self.hide_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(cb, text="Hide complete parts", variable=self.hide_var,
                        command=self.relayout).pack(side="right", padx=8)
        self.bar_line = tk.Frame(self, bg=C.BORDER, height=1)
        self.bar_line.pack(side="top", fill="x")

        self.canvas = tk.Canvas(self, bg=C.VIEW_BG, highlightthickness=0, bd=0)
        sb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda e: (self.canvas.unbind_all("<MouseWheel>"), self._hover(None)))
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Button-3>", lambda e: self._count_click(e, -1) if self.counting else None)
        self.tiles: dict[int, dict] = {}
        self._imgs: dict[int, ImageTk.PhotoImage] = {}
        self._order: list[int] = []          # tiles shown, in grid order
        self._hovered = None
        self.cols = 0
        self._after = None
        self._message = ""
        self.set_message("Open a manual to see all of its parts.")

    # ------------------------------------------------------------ counting
    def toggle_counting(self, on=None):
        on = (not self.counting) if on is None else on
        on = bool(on and self.tiles and self.app.set_state)
        if on == self.counting:
            return
        self.counting = on
        self.count_btn.config(text="Stop counting" if on else "Count pieces",
                              style="Accent.TButton" if on else "TButton")
        if on:
            self.count_bar.pack(side="top", fill="x", before=self.bar_line)
            self._update_have()
        else:
            self.count_bar.pack_forget()
        self.relayout()

    def _have(self, j) -> int:
        pe = self.app.index.plist[j]
        return min(self.app.set_state.have.get(pe.element_id, 0), pe.count)

    def _update_have(self):
        plist = self.app.index.plist
        have = [self._have(j) for j in range(len(plist))]
        done = sum(h >= pe.count for h, pe in zip(have, plist))
        self.have_label.config(text=f"{sum(have)} of {sum(pe.count for pe in plist)} pieces · "
                                    f"{done} of {len(plist)} parts complete")
        self.reset_btn.config(state="normal" if any(have) else "disabled")
        self.rest_btn.config(state="normal" if any(have) else "disabled")

    def _count_click(self, e, step):
        """Count a piece in or out; step None = all of them."""
        n = self._tile_at(e.x, e.y)
        if n is None:
            return
        j = self._order[n]
        pe, st = self.app.index.plist[j], self.app.set_state
        have = pe.count if step is None else max(0, min(self._have(j) + step, pe.count))
        if have:
            st.have[pe.element_id] = have
        else:
            st.have.pop(pe.element_id, None)
        self.app.library.save()
        self._update_have()
        self._draw_tile(n, j, hover=True)
        # complete parts go only after a pause, so the next click can't hit the tile
        # that moves into their place
        if self.hide_var.get():
            self._later(1200, keep=True)

    def reset_counts(self):
        if messagebox.askyesno("Start over?", "Set all counts back to 0? Your missing list stays as it is.",
                               parent=self.app.root):
            self.app.set_state.have.clear()
            self.app.library.save()
            self._update_have()
            self.relayout()

    def rest_is_missing(self):
        """Put every piece that wasn't counted on the missing list."""
        st = self.app.set_state
        rest = {pe.element_id: pe.count - self._have(j) for j, pe in enumerate(self.app.index.plist)
                if self._have(j) < pe.count}
        n = sum(rest.values())
        if not rest:
            text = "You have counted every piece, so nothing is missing."
        else:
            text = (f"Put the {n} piece{'s' if n != 1 else ''} you haven't counted on your missing list "
                    f"({len(rest)} different part{'s' if len(rest) != 1 else ''})?")
        if st.missing:
            text += f"\n\nThis replaces the {sum(st.missing.values())} now on the list."
        elif not rest:
            messagebox.showinfo("All there", text, parent=self.app.root)
            return
        if not messagebox.askokcancel("Missing pieces", text, parent=self.app.root):
            return
        st.missing.clear()
        st.missing.update(rest)
        self.app.library.save()
        self.app._missing_updated()
        self.relayout()
        if rest:
            self.app.ask_missing()

    # ------------------------------------------------------------ building
    def set_message(self, text):
        self.tiles.clear()
        self.toggle_counting(False)
        self._imgs.clear()
        self._order = []
        self._message = text
        self.count_label.config(text="")
        self._update_missing_btn()
        self._draw()

    def build(self):
        """One tile per parts list entry of the open manual (drawn when shown)."""
        self.tiles = {j: {} for j in range(len(self.app.index.plist))}
        self._imgs.clear()
        self._message = ""
        self.refresh()
        self.relayout()

    def _image(self, j):
        if j not in self._imgs:
            pe = self.app.index.plist[j]
            im = Image.new("RGB", (self.IMG_W, self.IMG_H), "white")
            if pe.image is not None:
                part = Image.fromarray(cv2.cvtColor(manual_index.clean_picture(pe), cv2.COLOR_BGR2RGB))
                s = min(self.IMG_W / part.width, self.IMG_H / part.height, 1.6)
                part = part.resize((max(1, int(part.width * s)), max(1, int(part.height * s))), Image.LANCZOS)
                im.paste(part, ((self.IMG_W - part.width) // 2, (self.IMG_H - part.height) // 2))
            self._imgs[j] = ImageTk.PhotoImage(im)
        return self._imgs[j]

    def refresh(self, j=None):
        """Update the name and status lines (all tiles, or one)."""
        for k in ([j] if j is not None else list(self.tiles)):
            if k not in self.tiles:
                continue
            info = self.app.part_info(k)
            if info["missing"]:
                state, colour = f"{info['missing']} missing", "WARN"
            elif not info["found"]:
                state, colour = ("Tool, not used in steps" if "Separator" in info["name"]
                                 else "Minifig part, shown built" if info["minifig"]
                                 else "Not found in steps"), "MUTED"
            elif info["todo"] is not None:
                state, colour = (f"{info['todo']} still to come", "ACCENT") if info["todo"] else ("All built", "MUTED")
            else:
                p = info["pages"]
                state, colour = f"On {p} page{'s' if p != 1 else ''}", "MUTED"
            self.tiles[k] = dict(info=info, state=state, colour=colour, name=self._fit(info["name"]),
                                 text=f"{self.app.index.plist[k].element_id} {info['name']}".lower())
        self._update_missing_btn()
        if j is not None and j in self._order:
            self._draw_tile(self._order.index(j), j)

    def _fit(self, text, lines=2, width=None):
        """Shorten a name to fit the tile in `lines` lines."""
        if not text:
            return ""
        font = tkfont.Font(font=self.app.fonts["small"])
        width = width or self.TILE_W - 22 - 16      # Tk wraps a little earlier than measured

        def wrapped(t):                    # number of lines the text will need (word wrap)
            n, line = 1, ""
            for word in t.split():
                trial = f"{line} {word}".strip()
                if font.measure(trial) <= width or not line:
                    line = trial
                else:
                    n, line = n + 1, word
            return n
        if wrapped(text) <= lines:
            return text
        while text and wrapped(text + "…") > lines:
            text = text[:-1]
        return text.rstrip(" ,([/") + "…"

    def _update_missing_btn(self):
        st = self.app.set_state
        n = sum(st.missing.values()) if st else 0
        self.missing_btn.config(text=f"Missing pieces ({n})…" if n else "Missing pieces…")

    # -------------------------------------------------------------- layout
    def _later(self, ms=150, keep=False):
        if self._after:
            self.after_cancel(self._after)
        self._after = self.after(ms, lambda: self.relayout(keep))

    def _on_resize(self, e):
        cols = max(1, (e.width - 16) // (self.TILE_W + self.GAP))
        if cols != self.cols or not self.tiles:
            self.cols = cols
            self._draw()

    def visible(self) -> list[int]:
        q = self.search_var.get().strip().lower()
        mode = self.FILTERS.index(self.filter_var.get()) if self.filter_var.get() in self.FILTERS else 0
        out = []
        for j, t in self.tiles.items():
            info = t.get("info") or {}
            if q and not all(word in t.get("text", "") for word in q.split()):
                continue
            if self.counting and self.hide_var.get() and self._have(j) >= self.app.index.plist[j].count:
                continue
            if mode == 1 and not info.get("todo"):
                continue
            if mode == 2 and not info.get("missing"):
                continue
            out.append(j)
        return out

    def relayout(self, keep=False):
        """Apply search and filters; keep: stay at the same place in the list."""
        if self._after:
            self.after_cancel(self._after)
        self._after = None
        top = self.canvas.canvasy(0)
        self._order = self.visible() if self.tiles else []
        if self.tiles:
            self.count_label.config(text=f"{len(self._order)} of {len(self.tiles)} parts")
        self._draw()
        height = float(str(self.canvas.cget("scrollregion")).split()[3])
        self.canvas.yview_moveto(top / height if keep else 0)

    def _origin(self):
        width = max(self.canvas.winfo_width(), 300)
        self.cols = max(1, (width - 16) // (self.TILE_W + self.GAP))
        used = self.cols * (self.TILE_W + self.GAP) - self.GAP
        return max(8, (width - used) // 2), 10

    def _draw(self):
        c = self.canvas
        c.delete("all")
        self._hovered = None
        width = max(c.winfo_width(), 300)
        if not self._order:
            msg = self._message
            if self.tiles:
                mode = self.filter_var.get()
                st = self.app.set_state
                msg = ("No parts match." if self.search_var.get().strip() else
                       "Every part here is complete." if self.counting and self.hide_var.get() else
                       "No missing pieces marked yet. Pick a part and set \"I'm missing\" on the right."
                       if mode == self.FILTERS[2] else
                       "Set a bookmark first: go to the step you're building and press the flag "
                       "button (Ctrl+B)." if mode == self.FILTERS[1] and (not st or st.progress_page < 0) else
                       "Nothing left to build after your bookmark.")
            c.create_text(width // 2, 80, text=msg, fill=C.MUTED, font=self.app.fonts["body"],
                          justify="center", width=min(width - 40, 560))
            c.configure(scrollregion=(0, 0, width, 200))
            return
        for n, j in enumerate(self._order):
            self._draw_tile(n, j)
        x0, y0 = self._origin()
        rows = (len(self._order) + self.cols - 1) // self.cols
        c.configure(scrollregion=(0, 0, width, y0 + rows * (self.TILE_H + self.GAP) + 4))

    def _tile_xy(self, n):
        x0, y0 = self._origin()
        return (x0 + (n % self.cols) * (self.TILE_W + self.GAP),
                y0 + (n // self.cols) * (self.TILE_H + self.GAP))

    def _draw_tile(self, n, j, hover=False):
        c, F, t = self.canvas, self.app.fonts, self.tiles[j]
        tag = f"t{j}"
        c.delete(tag)
        x, y = self._tile_xy(n)
        W, H = self.TILE_W, self.TILE_H
        pe = self.app.index.plist[j]
        have = self._have(j) if self.counting else 0
        full = self.counting and have >= pe.count
        c.create_rectangle(x, y, x + W, y + H, fill=C.HOVER_BG if hover else C.CARD,
                           outline=C.GOOD if full else C.BORDER, width=2 if full else 1, tags=(tag, "card"))
        c.create_image(x + W // 2, y + 8, image=self._image(j), anchor="n", tags=tag)
        c.create_text(x + 10, y + 108, text=f"{have} of {pe.count}" if self.counting else f"{pe.count}×",
                      anchor="w", fill=C.GOOD if full else C.TEXT, font=F["semibold"], tags=tag)
        c.create_text(x + W - 10, y + 108, text=pe.element_id, anchor="e", fill=C.MUTED, font=F["small"], tags=tag)
        c.create_text(x + 10, y + 122, text=t["name"], anchor="nw", fill=C.TEXT, font=F["small"],
                      width=W - 22, tags=tag)
        c.create_text(x + 10, y + H - 14, anchor="w",
                      text=t["state"] if not self.counting else "✓ Complete" if full else
                      f"{pe.count - have} to go" if have else "Not counted yet",
                      fill=getattr(C, t["colour"]) if not self.counting else C.GOOD if full else
                      C.ACCENT if have else C.MUTED,
                      font=F["small"], width=W - 18, tags=tag)

    def _tile_at(self, ex, ey):
        if not self._order:
            return None
        x, y = self.canvas.canvasx(ex), self.canvas.canvasy(ey)
        x0, y0 = self._origin()
        col, row = int((x - x0) // (self.TILE_W + self.GAP)), int((y - y0) // (self.TILE_H + self.GAP))
        if not (0 <= col < self.cols) or row < 0:
            return None
        if (x - x0) % (self.TILE_W + self.GAP) > self.TILE_W or (y - y0) % (self.TILE_H + self.GAP) > self.TILE_H:
            return None
        n = row * self.cols + col
        return n if n < len(self._order) else None

    def _hover(self, n):
        if n == self._hovered:
            return
        old, self._hovered = self._hovered, n
        if old is not None and old < len(self._order):
            self._draw_tile(old, self._order[old])
        if n is not None:
            self._draw_tile(n, self._order[n], hover=True)
        self.canvas.config(cursor="hand2" if n is not None else "")

    def _on_motion(self, e):
        self._hover(self._tile_at(e.x, e.y))

    def _on_click(self, e):
        if self.counting:
            self._count_click(e, None if e.state & 0x0001 else 1)
            return
        n = self._tile_at(e.x, e.y)
        if n is not None:
            self.app.select_part(self._order[n])

    def _wheel(self, e):
        top, bottom = self.canvas.yview()
        if not (top <= 0 and bottom >= 1):
            self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units")
        self._hover(self._tile_at(e.x_root - self.canvas.winfo_rootx(), e.y_root - self.canvas.winfo_rooty()))


def _dashed_rect(d: ImageDraw.ImageDraw, box, fill, width=3, dash=9, gap=6):
    x0, y0, x1, y1 = box
    for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        length = max(abs(bx - ax), abs(by - ay))
        n = 0.0
        while n < length:
            m = min(n + dash, length)
            t0, t1 = n / length, m / length
            d.line((ax + (bx - ax) * t0, ay + (by - ay) * t0, ax + (bx - ax) * t1, ay + (by - ay) * t1),
                   fill=fill, width=width)
            n += dash + gap


class StepStrip(tk.Frame):
    """Step mode: large pictures of every part used on the page shown, below it.
    Parts marked as missing get a red frame."""

    TILE_W, TILE_H, IMG_W, IMG_H, GAP = 150, 168, 134, 96, 10

    def __init__(self, master, app: "App"):
        super().__init__(master, bg=C.CARD)
        self.app = app
        F = app.fonts
        tk.Frame(self, bg=C.BORDER, height=1).pack(side="top", fill="x")
        bar = tk.Frame(self, bg=C.CARD)
        bar.pack(side="top", fill="x", padx=12, pady=(6, 0))
        tk.Label(bar, text="Parts on this page", bg=C.CARD, fg=C.TEXT, font=F["section"]).pack(side="left")
        self.sub = tk.Label(bar, text="", bg=C.CARD, fg=C.MUTED, font=F["small"])
        self.sub.pack(side="left", padx=(10, 0), pady=(2, 0))
        self.next_btn = ttk.Button(bar, text="Next step with a missing piece ▶", command=app.next_missing_step)
        self.next_btn.pack(side="right")
        self.canvas = tk.Canvas(self, bg=C.CARD, highlightthickness=0, bd=0, height=self.TILE_H + 18)
        sb = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(xscrollcommand=sb.set)
        self.canvas.pack(side="top", fill="x", padx=4)
        sb.pack(side="top", fill="x", pady=(0, 2))
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Leave>", lambda e: self.canvas.config(cursor=""))
        self.canvas.bind("<MouseWheel>", lambda e: self.canvas.xview_scroll(-1 if e.delta > 0 else 1, "units"))
        self._imgs: dict[int, ImageTk.PhotoImage] = {}
        self.items: list[dict] = []

    def _image(self, j):
        if j not in self._imgs:
            pe = self.app.index.plist[j]
            im = Image.new("RGB", (self.IMG_W, self.IMG_H), "white")
            if pe.image is not None:
                part = Image.fromarray(cv2.cvtColor(manual_index.clean_picture(pe), cv2.COLOR_BGR2RGB))
                s = min(self.IMG_W / part.width, self.IMG_H / part.height, 2.2)
                part = part.resize((max(1, int(part.width * s)), max(1, int(part.height * s))), Image.LANCZOS)
                im.paste(part, ((self.IMG_W - part.width) // 2, (self.IMG_H - part.height) // 2))
            self._imgs[j] = ImageTk.PhotoImage(im)
        return self._imgs[j]

    def clear_images(self):
        self._imgs.clear()

    def show(self, items, text=""):
        """items: [dict(j, count, sure, missing, name)]"""
        self.items = items
        c, F = self.canvas, self.app.fonts
        c.delete("all")
        if not items:
            c.create_text(16, (self.TILE_H + 16) // 2, anchor="w", fill=C.MUTED, font=F["body"],
                          text=text or "No parts boxes on this page.")
            c.configure(scrollregion=(0, 0, 10, 10))
            self.sub.config(text="")
            return
        W, H = self.TILE_W, self.TILE_H
        for n, it in enumerate(items):
            x, y = 8 + n * (W + self.GAP), 8
            red = it["missing"] > 0
            c.create_rectangle(x, y, x + W, y + H, fill=C.CARD, width=3 if red else 1,
                               outline="#d13438" if red else (C.WARN if not it["sure"] else C.BORDER),
                               dash=() if it["sure"] or red else (4, 3))
            c.create_image(x + W // 2, y + 6, image=self._image(it["j"]), anchor="n")
            c.create_text(x + 10, y + 118, anchor="w", text=f"{it['count']}×", fill=C.TEXT, font=F["title"])
            tag = (f"{it['missing']} missing" if red else "maybe" if not it["sure"] else
                   f"for {it['times']} builds" if it["times"] > 1 else "")
            if tag:
                c.create_text(x + W - 10, y + 118, anchor="e", text=tag, font=F["semibold"],
                              fill="#d13438" if red else C.WARN if not it["sure"] else C.MUTED)
            c.create_text(x + 10, y + 134, anchor="nw", width=W - 16, fill=C.MUTED, font=F["small"],
                          text=self.app.parts_grid._fit(it["name"]) or self.app.index.plist[it["j"]].element_id)
        pieces = sum(it["count"] for it in items if it["sure"])
        missing = sum(1 for it in items if it["missing"])
        self.sub.config(text=f"{len(items)} part{'s' if len(items) != 1 else ''}, {pieces} piece{'s' if pieces != 1 else ''}"
                             + (f" · {missing} marked missing" if missing else "")
                             + " · click one to see where else it's used")
        c.configure(scrollregion=(0, 0, 16 + len(items) * (W + self.GAP), H + 16))
        c.xview_moveto(0)

    def _at(self, e):
        x = self.canvas.canvasx(e.x) - 8
        n = int(x // (self.TILE_W + self.GAP))
        if x < 0 or x % (self.TILE_W + self.GAP) > self.TILE_W or n >= len(self.items):
            return None
        return n

    def _on_motion(self, e):
        self.canvas.config(cursor="hand2" if self._at(e) is not None else "")

    def _on_click(self, e):
        n = self._at(e)
        if n is not None:
            self.app.select_part(self.items[n]["j"], navigate=False)


class CorrectDialog:
    """Pick the right part for a parts-box entry that was matched wrongly."""

    TW, TH, IW, IH, GAP = 138, 154, 118, 70, 8

    def __init__(self, app: "App", i: int):
        self.app, self.i = app, i
        self.top = top = tk.Toplevel(app.root)
        top.title("Which part is it?")
        top.transient(app.root)
        top.configure(bg=app.bg)
        top.iconphoto(False, app._icon)
        dark_title_bar(top, C.DARK)
        f = ttk.Frame(top, padding=20)
        f.pack(fill="both", expand=True)
        e = app.index.steps[i]
        crop = app.entry_picture(i)
        head = ttk.Frame(f)
        head.pack(fill="x")
        s = min(200 / crop.width, 100 / crop.height, 3.0)
        self._crop = ImageTk.PhotoImage(crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))),
                                                    Image.LANCZOS))
        tk.Label(head, image=self._crop, bg=app.bg, bd=0).pack(side="left", padx=(0, 16))
        txt = ttk.Frame(head)
        txt.pack(side="left", fill="x", expand=True)
        where = app.page_name(app._g_of[(e.book, e.page)])
        ttk.Label(txt, text=f"{e.count}× on {where[0].lower() + where[1:]}", style="Section.TLabel").pack(anchor="w")
        ttk.Label(txt, style="Muted.TLabel", wraplength=440, justify="left",
                  text="Click the right part. The likeliest ones come first, then parts of a similar "
                       "colour. The app remembers your choice for this set.").pack(anchor="w", pady=(2, 0))
        self._copies_row(f)
        bar = ttk.Frame(f)
        bar.pack(fill="x", pady=(14, 8))
        self.var = tk.StringVar()
        ent = ttk.Entry(bar, textvariable=self.var, width=30)
        ent.pack(side="left")
        ttk.Label(bar, text="element ID, name or colour", style="Muted.TLabel").pack(side="left", padx=8)
        self.var.trace_add("write", lambda *_: self.draw())
        # buttons first, so a small window never cuts them off
        btns = ttk.Frame(f)
        btns.pack(side="bottom", fill="x", pady=(12, 0))
        ttk.Button(btns, text="Not in the parts list", command=lambda: self.choose(-1)).pack(side="left")
        ttk.Button(btns, text="Cancel", command=top.destroy).pack(side="right")
        body = ttk.Frame(f)
        body.pack(fill="both", expand=True)
        w = 5 * (self.TW + self.GAP) + self.GAP
        self.canvas = c = tk.Canvas(body, width=w, height=3 * (self.TH + self.GAP), bg=C.VIEW_BG,
                                    highlightthickness=0, bd=0)
        sb = ttk.Scrollbar(body, orient="vertical", command=c.yview)
        c.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        c.pack(side="left", fill="both", expand=True)
        c.bind("<Button-1>", self._click)
        c.bind("<Motion>", lambda ev: c.config(cursor="hand2" if self._at(ev) is not None else ""))
        c.bind("<Configure>", lambda ev: self.draw())
        top.bind("<MouseWheel>", self._wheel)
        top.bind("<Escape>", lambda ev: top.destroy())
        self._imgs = {}
        self.current = {j for j, _ in app.index._entry_parts(i)}
        self.order = self._ranked(crop)
        self.shown = []
        self.draw()
        top.update_idletasks()
        r = app.root
        x = r.winfo_rootx() + (r.winfo_width() - top.winfo_reqwidth()) // 2
        top.geometry(f"+{max(x, 0)}+{max(r.winfo_rooty() + 60, 0)}")
        ent.focus_set()
        top.grab_set()

    def _copies_row(self, parent):
        """The other places with the same picture: how many, a few to look at, on/off."""
        app = self.app
        self.copies = app.index.copies(self.i)
        self.all_var = tk.BooleanVar(value=True)
        self._copy_imgs = []
        if not self.copies:
            return
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(12, 0))
        n = len(self.copies)
        ttk.Checkbutton(row, variable=self.all_var, style="Switch.TCheckbutton" if sv_ttk else "TCheckbutton",
                        text="Also fix the other place with this picture" if n == 1 else
                             f"Also fix the {n} other places with this picture").pack(side="left")
        # the least similar ones are last: show those, they'd be the wrong ones
        for k in self.copies[-5:]:
            im = app.entry_picture(k)
            s = min(56 / im.width, 36 / im.height, 1.5)
            self._copy_imgs.append(ImageTk.PhotoImage(im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))),
                                                                Image.LANCZOS)))
            tk.Label(row, image=self._copy_imgs[-1], bg=app.bg, bd=0).pack(side="left", padx=(12, 0))
        if n > 5:
            ttk.Label(row, text="…", style="Muted.TLabel").pack(side="left", padx=(8, 0))

    @staticmethod
    def _colour(rgb):
        """Main colour of a part picture (Lab), without its background."""
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("float32")
        edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        px = lab[np.sqrt(((lab - np.median(edge, axis=0)) ** 2).sum(2)) > 22]
        return np.median(px if len(px) >= 10 else lab.reshape(-1, 3), axis=0)

    def _ranked(self, crop):
        idx = self.app.index
        first = [k for _, k in idx.cands[self.i]]
        col = self._colour(np.asarray(crop))
        dist = {}
        for j, pe in enumerate(idx.plist):
            dist[j] = (float(np.linalg.norm(self._colour(cv2.cvtColor(pe.image, cv2.COLOR_BGR2RGB)) - col))
                       if pe.image is not None and pe.image.size else 1e9)
        return first + sorted((j for j in dist if j not in first), key=dist.get)

    def _image(self, j):
        if j not in self._imgs:
            im = Image.new("RGB", (self.IW, self.IH), "white")
            pe = self.app.index.plist[j]
            if pe.image is not None:
                part = Image.fromarray(cv2.cvtColor(manual_index.clean_picture(pe), cv2.COLOR_BGR2RGB))
                s = min(self.IW / part.width, self.IH / part.height, 1.6)
                part = part.resize((max(1, int(part.width * s)), max(1, int(part.height * s))), Image.LANCZOS)
                im.paste(part, ((self.IW - part.width) // 2, (self.IH - part.height) // 2))
            self._imgs[j] = ImageTk.PhotoImage(im)
        return self._imgs[j]

    def draw(self):
        c, app, F = self.canvas, self.app, self.app.fonts
        words = self.var.get().lower().split()
        self.shown = [j for j in self.order
                      if all(w in f"{app.index.plist[j].element_id} {app.name_of(app.index.plist[j].element_id)}".lower()
                             for w in words)]
        self.cols = max(1, (max(c.winfo_width(), c.winfo_reqwidth()) - self.GAP) // (self.TW + self.GAP))
        c.delete("all")
        for n, j in enumerate(self.shown):
            x = self.GAP + (n % self.cols) * (self.TW + self.GAP)
            y = self.GAP + (n // self.cols) * (self.TH + self.GAP)
            pe, info, now = app.index.plist[j], app.part_info(j), j in self.current
            c.create_rectangle(x, y, x + self.TW, y + self.TH, fill=C.CARD, width=2 if now else 1,
                               outline=C.ACCENT if now else C.BORDER)
            c.create_image(x + self.TW // 2, y + 6, image=self._image(j), anchor="n")
            c.create_text(x + 8, y + 86, anchor="w", text=pe.element_id, fill=C.MUTED, font=F["small"])
            c.create_text(x + 8, y + 95, anchor="nw", width=self.TW - 12, fill=C.TEXT, font=F["small"],
                          text=app.parts_grid._fit(info["name"], width=self.TW - 32))
            c.create_text(x + 8, y + self.TH - 11, anchor="w", font=F["small"], fill=C.ACCENT if now else C.MUTED,
                          text="Matched now" if now else f"Found {info['found']} of {pe.count}")
        if not self.shown:
            c.create_text(16, 20, anchor="nw", text="No part matches that search.", fill=C.MUTED, font=F["body"])
        rows = -(-len(self.shown) // self.cols)
        c.configure(scrollregion=(0, 0, 10, max(rows * (self.TH + self.GAP) + self.GAP, c.winfo_height())))
        c.yview_moveto(0)

    def _at(self, ev):
        x, y = self.canvas.canvasx(ev.x) - self.GAP, self.canvas.canvasy(ev.y) - self.GAP
        col, row = int(x // (self.TW + self.GAP)), int(y // (self.TH + self.GAP))
        if (x < 0 or y < 0 or col >= self.cols or x % (self.TW + self.GAP) > self.TW
                or y % (self.TH + self.GAP) > self.TH):
            return None
        n = row * self.cols + col
        return self.shown[n] if n < len(self.shown) else None

    def _click(self, ev):
        j = self._at(ev)
        if j is not None:
            self.choose(j)

    def _wheel(self, ev):
        self.canvas.yview_scroll(-1 if ev.delta > 0 else 1, "units")
        return "break"

    def choose(self, j):
        self.top.destroy()
        self.app.correct_entry(self.i, j, self.copies if self.all_var.get() else ())


class MissingDialog:
    """The pieces marked as missing, which steps need them, and export."""

    def __init__(self, app: "App"):
        self.app = app
        self.top = top = tk.Toplevel(app.root)
        top.title("Missing pieces")
        top.transient(app.root)
        top.configure(bg=app.bg)
        top.iconphoto(False, app._icon)
        dark_title_bar(top, C.DARK)
        top.minsize(640, 360)
        f = ttk.Frame(top, padding=20)
        f.pack(fill="both", expand=True)
        self.head = ttk.Label(f, text="", style="Section.TLabel")
        self.head.pack(anchor="w")
        ttk.Label(f, style="Muted.TLabel", wraplength=640, justify="left",
                  text="Pick a part (in \"All parts\" or on a page) and set \"I'm missing\" on the right "
                       "to add it here. Double-click a row to see where the part is used."
                  ).pack(anchor="w", pady=(2, 10))
        cols = ("qty", "id", "name", "first")
        tf = ttk.Frame(f)
        tf.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", height=12, selectmode="browse")
        for c, label, w, anchor in (("qty", "Missing", 90, "e"), ("id", "Element ID", 100, "w"),
                                    ("name", "Part", 300, "w"), ("first", "First needed on", 170, "w")):
            self.tree.heading(c, text=label, anchor=anchor)
            self.tree.column(c, width=w, anchor=anchor, stretch=c == "name")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<Double-1>", self._open_row)
        self.tree.bind("<Return>", self._open_row)
        ttk.Label(f, style="Muted.TLabel", wraplength=640, justify="left",
                  text="Order by element ID at LEGO's Pick a Brick or Bricks & Pieces. For BrickLink, "
                       "import the Rebrickable file at rebrickable.com (My LEGO › Parts lists), then "
                       "export it from there as a BrickLink wanted list."
                  ).pack(anchor="w", pady=(10, 0))
        btns = ttk.Frame(f)
        btns.pack(fill="x", pady=(12, 0))
        ttk.Button(btns, text="Close", command=self.close).pack(side="right")
        self.exp = [ttk.Button(btns, text="Copy list", style="Accent.TButton", command=self.copy),
                    ttk.Button(btns, text="Print…", command=self.print_list),
                    ttk.Button(btns, text="Save as CSV…", command=lambda: self.save("csv")),
                    ttk.Button(btns, text="Save for Rebrickable…", command=lambda: self.save("rebrickable"))]
        for b in self.exp:
            b.pack(side="left", padx=(0, 8))
        self.clear_btn = ttk.Button(btns, text="Clear all", command=self.clear)
        self.clear_btn.pack(side="right", padx=(0, 8))
        self.fill()
        top.protocol("WM_DELETE_WINDOW", self.close)
        top.bind("<Escape>", lambda e: self.close())
        top.update_idletasks()
        r = app.root
        x = r.winfo_rootx() + (r.winfo_width() - top.winfo_reqwidth()) // 2
        top.geometry(f"+{max(x, 0)}+{max(r.winfo_rooty() + 80, 0)}")

    def fill(self):
        app = self.app
        self.rows = library.missing_rows(app.index, app.set_state, app.names_lookup(),
                                         lambda b, p: app.page_name(app._g_of.get((b, p), 0)))
        self.tree.delete(*self.tree.get_children())
        for r in self.rows:
            name = f"{r['colour']} {r['name']}".strip() or "–"
            first = r["pages_text"].split(", ")[0] if r["pages_text"] else "not found in the steps"
            self.tree.insert("", "end", iid=r["element_id"], values=(f"{r['qty']} of {r['of']}", r["element_id"], name, first))
        n = sum(r["qty"] for r in self.rows)
        self.head.config(text=f"{n} missing piece{'s' if n != 1 else ''} · {len(self.rows)} different part"
                              f"{'s' if len(self.rows) != 1 else ''} · {app.set_state.title}" if self.rows
                         else f"No missing pieces marked · {app.set_state.title}")
        for b in self.exp + [self.clear_btn]:
            b.config(state="normal" if self.rows else "disabled")

    def _open_row(self, _e=None):
        sel = self.tree.selection()
        if sel:
            j = next((k for k, pe in enumerate(self.app.index.plist) if pe.element_id == sel[0]), None)
            if j is not None:
                self.app.select_part(j)

    def copy(self):
        text = library.export_text(self.rows, self.app.set_state.title)
        self.top.clipboard_clear()
        self.top.clipboard_append(text)
        self.head.config(text="Copied to the clipboard.")
        self.top.after(1800, self.fill)

    def print_list(self):
        """Save the list as a PDF with pictures and open it, to print it from there."""
        title = re.sub(r"[^\w\- ]", "", self.app.set_state.title).strip() or "set"
        path = filedialog.asksaveasfilename(
            parent=self.top, title="Save the list to print", defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf")], initialfile=f"{title} missing.pdf")
        if not path:
            return
        want = {r["element_id"] for r in self.rows}
        pics = {pe.element_id: cv2.imencode(".png", manual_index.clean_picture(pe))[1].tobytes()
                for pe in self.app.index.plist if pe.element_id in want and pe.image is not None}
        try:
            library.export_pdf(self.rows, self.app.set_state.title, pics, path)
        except Exception as e:      # e.g. the old list is still open in a PDF reader
            messagebox.showerror("Couldn't save the list", f"{os.path.basename(path)} couldn't be saved. If it's "
                                 f"open in another program, close it there first.\n\n{e}", parent=self.top)
            return
        self.head.config(text=f"Saved {os.path.basename(path)}. Print it from your PDF reader.")
        try:
            os.startfile(path)
        except OSError:
            pass                    # no PDF reader: the file is saved anyway

    def save(self, kind):
        title = re.sub(r"[^\w\- ]", "", self.app.set_state.title).strip() or "set"
        path = filedialog.asksaveasfilename(
            parent=self.top, defaultextension=".csv", filetypes=[("CSV files", "*.csv")],
            initialfile=f"{title} missing{' (Rebrickable)' if kind == 'rebrickable' else ''}.csv")
        if not path:
            return
        data = library.export_csv(self.rows) if kind == "csv" else library.export_rebrickable(self.rows)
        with open(path, "w", encoding="utf-8-sig" if kind == "csv" else "utf-8", newline="") as fh:
            fh.write(data)
        self.head.config(text=f"Saved {os.path.basename(path)}")

    def clear(self):
        if messagebox.askyesno("Clear missing pieces?", "Remove all pieces from the missing list?",
                               parent=self.top):
            self.app.set_state.missing.clear()
            self.app.library.save()
            self.app._missing_updated()
            self.fill()

    def close(self):
        self.top.destroy()
        self.app._missing_dialog = None


class DownloadDialog:
    """Type a set number, pick its booklets, download them from lego.com and open them."""

    def __init__(self, app: "App"):
        self.app = app
        F = app.fonts
        self.top = top = tk.Toplevel(app.root)
        top.title("Download a set's instructions")
        top.transient(app.root)
        top.resizable(False, False)
        top.configure(bg=app.bg)
        top.iconphoto(False, app._icon)
        dark_title_bar(top, C.DARK)
        self.info = None
        self.vars = []
        self._covers = []
        self.state = {}

        f = ttk.Frame(top, padding=20)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Download instructions from lego.com", style="Section.TLabel").pack(anchor="w")
        ttk.Label(f, text="Type the set number from the box, e.g. 9515 or 75192.",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 10))
        row = ttk.Frame(f)
        row.pack(fill="x")
        self.num = tk.StringVar()
        self.entry = ttk.Entry(row, textvariable=self.num, width=16, font=F["section"])
        self.entry.pack(side="left")
        self.entry.bind("<Return>", lambda e: self.look_up())
        self.look_btn = ttk.Button(row, text=app._ic("search", "Look up"), command=self.look_up)
        self.look_btn.pack(side="left", padx=(8, 0))

        self.result = ttk.Frame(f)
        self.result.pack(fill="x", pady=(14, 0))
        self.msg = ttk.Label(f, text="", wraplength=440, justify="left", font=F["small"])
        self.msg.pack(anchor="w", pady=(10, 0))
        self.bar = ttk.Progressbar(f, mode="determinate", length=440)

        btns = ttk.Frame(f)
        btns.pack(fill="x", pady=(14, 0))
        ttk.Button(btns, text="Close", command=self.close).pack(side="right")
        self.go_btn = ttk.Button(btns, text=app._ic("download", "Download && open").replace("&&", "&"),
                                 style="Accent.TButton", command=self.download, state="disabled")
        self.go_btn.pack(side="right", padx=(0, 8))
        top.protocol("WM_DELETE_WINDOW", self.close)
        top.bind("<Escape>", lambda e: self.close())

        top.update_idletasks()
        r = app.root
        x = r.winfo_rootx() + (r.winfo_width() - top.winfo_reqwidth()) // 2
        y = r.winfo_rooty() + 120
        top.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        top.grab_set()
        self.entry.focus_set()

    # -- background work: run fn in a thread, call done(result, error) on the Tk thread
    def _run(self, fn, done, tick=None):
        st = self.state = {"finished": False, "result": None, "error": None, "cancel": False,
                           "done": 0, "total": 0}

        def work():
            try:
                st["result"] = fn(st)
            except lego_download.LookupError_ as e:
                st["error"] = str(e)
            except Exception as e:          # unexpected: still tell the user
                st["error"] = f"Something went wrong: {e!r}"
            st["finished"] = True

        def poll():
            if not self.top.winfo_exists():
                return
            if st["finished"]:
                done(st["result"], st["error"])
            else:
                if tick:
                    tick(st)
                self.top.after(100, poll)

        threading.Thread(target=work, daemon=True).start()
        self.top.after(100, poll)

    def look_up(self):
        num = self.num.get().strip()
        if not num:
            return
        for w in self.result.winfo_children():
            w.destroy()
        self.vars, self._covers, self.info = [], [], None
        self.go_btn.config(state="disabled")
        self.look_btn.config(state="disabled")
        self.msg.config(text=f"Looking up set {num} on lego.com…", foreground=C.MUTED)

        def fn(st):
            info = lego_download.lookup(num)
            covers = []
            for b in info.booklets:      # small cover pictures, best effort
                try:
                    import io
                    im = Image.open(io.BytesIO(lego_download._get(b.cover))) if b.cover else None
                    if im:
                        im.thumbnail((56, 56))
                    covers.append(im)
                except Exception:
                    covers.append(None)
            return info, covers

        self._run(fn, self._looked_up)

    def _looked_up(self, res, err):
        self.look_btn.config(state="normal")
        if err:
            self.msg.config(text=err, foreground=C.WARN)
            return
        info, covers = res
        self.info = info
        F = self.app.fonts
        ttk.Label(self.result, text=f"{info.set_no}  {info.name}".strip(), font=F["semibold"]).pack(anchor="w")
        for b, im in zip(info.booklets, covers):
            row = ttk.Frame(self.result)
            row.pack(fill="x", pady=(6, 0))
            v = tk.BooleanVar(value=not b.extra)
            self.vars.append(v)
            ttk.Checkbutton(row, variable=v).pack(side="left")
            cover = tk.Label(row, bg="white", width=56, height=56, highlightthickness=1,
                             highlightbackground=C.BORDER)
            if im:
                ph = ImageTk.PhotoImage(im)
                self._covers.append(ph)
                cover.config(image=ph)
            cover.pack(side="left", padx=(0, 10))
            cover.bind("<Button-1>", lambda e, v=v: v.set(not v.get()))
            txt = ttk.Frame(row)
            txt.pack(side="left", fill="x")
            ttk.Label(txt, text=b.kind).pack(anchor="w")
            ttk.Label(txt, text=b.filename, style="Muted.TLabel").pack(anchor="w")
        folder = os.path.join(self.app.settings.manuals_folder, info.set_no)
        have = sum(os.path.exists(os.path.join(folder, b.filename)) for b in info.booklets)
        note = " Already downloaded ones are just opened." if have else ""
        extra = " Other models and extra booklets are unticked." if any(b.extra for b in info.booklets) else ""
        self.msg.config(text=f"Saved to {folder}.{note}{extra}", foreground=C.MUTED)
        self.go_btn.config(state="normal")
        self.go_btn.focus_set()

    def download(self):
        if not self.info:
            return
        chosen = [b for b, v in zip(self.info.booklets, self.vars) if v.get()]
        if not chosen:
            self.msg.config(text="Tick at least one booklet.", foreground=C.WARN)
            return
        folder = os.path.join(self.app.settings.manuals_folder, self.info.set_no)
        self.go_btn.config(state="disabled")
        self.look_btn.config(state="disabled")
        self.bar.pack(anchor="w", pady=(8, 0), before=self.msg)
        self.bar.config(value=0, maximum=100)

        def fn(st):
            paths = []
            for k, b in enumerate(chosen):
                st["label"] = f"Downloading {b.filename} ({k + 1} of {len(chosen)})…"
                st["k"] = k
                paths.append(lego_download.download(
                    b, folder, progress=lambda d, t: st.update(done=d, total=t),
                    cancelled=lambda: st["cancel"]))
            return paths

        def tick(st):
            k, n = st.get("k", 0), len(chosen)
            frac = st["done"] / st["total"] if st["total"] else 0
            self.bar.config(value=100 * (k + frac) / n)
            mb = f"  {st['done'] / 1e6:.1f} of {st['total'] / 1e6:.1f} MB" if st["total"] else ""
            self.msg.config(text=st.get("label", "") + mb, foreground=C.MUTED)

        self._run(fn, self._downloaded, tick)

    def _downloaded(self, paths, err):
        self.bar.pack_forget()
        self.look_btn.config(state="normal")
        if err:
            self.msg.config(text=err, foreground=C.WARN)
            self.go_btn.config(state="normal")
            return
        self.close()
        self.app.open_pdfs(paths)

    def close(self):
        if self.state:
            self.state["cancel"] = True
        try:
            self.top.grab_release()
        except tk.TclError:
            pass
        self.top.destroy()


class SettingsDialog:
    """Theme, highlight colour, download folder, speed, cache and about."""

    def __init__(self, app: "App"):
        if getattr(app, "_settings_dialog", None) and app._settings_dialog.top.winfo_exists():
            app._settings_dialog.top.lift()
            return
        app._settings_dialog = self
        self.app = app
        st = app.settings
        self.top = top = tk.Toplevel(app.root)
        top.title("Settings")
        top.transient(app.root)
        top.resizable(False, False)
        top.configure(bg=app.bg)
        top.iconphoto(False, app._icon)
        dark_title_bar(top, C.DARK)

        f = ttk.Frame(top, padding=(20, 16, 20, 16))
        f.pack(fill="both", expand=True)

        # ---- appearance
        card = self._card(f, "Appearance")
        self.theme_var = tk.StringVar(value=cfg.THEMES[st.theme])
        self._row(card, "Theme", lambda p: ttk.Combobox(p, textvariable=self.theme_var, state="readonly",
                                                        width=20, values=list(cfg.THEMES.values())))
        self.theme_var.trace_add("write", lambda *_: self._set_theme())
        self.hl_var = tk.StringVar(value=st.highlight)

        def highlights(p):
            hl = ttk.Frame(p)
            for name, (rgb, _) in cfg.HIGHLIGHTS.items():
                ttk.Radiobutton(hl, text=name.capitalize(), value=name, variable=self.hl_var,
                                command=self._set_highlight).pack(side="left", padx=(0, 2))
                tk.Frame(hl, width=12, height=12, bg="#%02x%02x%02x" % rgb).pack(side="left", padx=(0, 12))
            return hl
        self._row(card, "Highlight colour", highlights)

        # ---- manuals
        card = self._card(f, "Manuals")
        self.folder_var = tk.StringVar(value=st.manuals_folder)
        def folder(p):
            row = ttk.Frame(p)
            ttk.Entry(row, textvariable=self.folder_var, state="readonly", width=40).pack(side="left")
            ttk.Button(row, text="Change…", command=self._pick_folder).pack(side="left", padx=(6, 0))
            ttk.Button(row, text="Open", command=lambda: self._open(self.app.settings.manuals_folder)
                       ).pack(side="left", padx=(6, 0))
            return row
        self._row(card, "Download folder", folder)
        self.reopen_var = tk.BooleanVar(value=st.reopen_last)
        ttk.Checkbutton(card, text="Open the last manual when the app starts", variable=self.reopen_var,
                        style="Switch.TCheckbutton" if sv_ttk else "TCheckbutton",
                        command=self._set_reopen).pack(anchor="w", pady=(8, 0))
        self.names_var = tk.BooleanVar(value=st.part_names)
        ttk.Checkbutton(card, text="Show part names (e.g. \"Black Plate 1 x 2\")", variable=self.names_var,
                        style="Switch.TCheckbutton" if sv_ttk else "TCheckbutton",
                        command=self._set_names).pack(anchor="w", pady=(6, 0))
        ttk.Label(card, style="Muted.TLabel", wraplength=480, justify="left",
                  text="Names come from Rebrickable's free parts catalog (about 2 MB, downloaded "
                       "once and refreshed monthly).").pack(anchor="w", pady=(2, 0))
        self.added_var = tk.BooleanVar(value=st.show_added)
        ttk.Checkbutton(card, text="Show where a piece was added on the model", variable=self.added_var,
                        style="Switch.TCheckbutton" if sv_ttk else "TCheckbutton",
                        command=self._set_added).pack(anchor="w", pady=(8, 0))
        ttk.Label(card, style="Muted.TLabel", wraplength=480, justify="left",
                  text="An estimate from comparing each step with the one before. Shown as a dashed "
                       "box, only where the app is fairly sure.").pack(anchor="w", pady=(2, 0))
        self.maybe_var = tk.BooleanVar(value=st.show_maybe)
        self.maybe_switch = ttk.Checkbutton(card, text="Also show less sure spots as \"maybe here\"", variable=self.maybe_var,
                                            style="Switch.TCheckbutton" if sv_ttk else "TCheckbutton",
                                            state="normal" if st.show_added else "disabled", command=self._set_maybe)
        self.maybe_switch.pack(anchor="w", pady=(6, 0))

        # ---- speed
        card = self._card(f, "Speed")
        cpus = os.cpu_count() or 1
        auto = max(1, min(8, cpus - 1))
        self._worker_values = [f"Automatic ({auto})"] + [str(n) for n in range(1, cpus + 1)]
        self.workers_var = tk.StringVar(value=self._worker_values[0] if st.workers <= 0 else str(min(st.workers, cpus)))
        self._row(card, "CPU cores to use", lambda p: ttk.Combobox(p, textvariable=self.workers_var,
                                                                   state="readonly", width=20,
                                                                   values=self._worker_values))
        self.workers_var.trace_add("write", lambda *_: self._set_workers())
        ttk.Label(card, style="Muted.TLabel", wraplength=480, justify="left",
                  text="Used when reading a new manual and for picture search. "
                       "Fewer cores keep the computer more responsive.").pack(anchor="w", pady=(6, 0))

        # ---- storage
        card = self._card(f, "Storage")
        row = ttk.Frame(card)
        row.pack(fill="x")
        self.cache_label = ttk.Label(row, text="")
        self.cache_label.pack(side="left")
        ttk.Button(row, text="Open folder", command=lambda: self._open(cfg.CACHE_DIR)).pack(side="right")
        self.clear_btn = ttk.Button(row, text="Delete cache", command=self._clear_cache)
        self.clear_btn.pack(side="right", padx=(0, 6))
        ttk.Label(card, style="Muted.TLabel", wraplength=480, justify="left",
                  text="The cache keeps what the app read from each manual, so it opens instantly. "
                       "Deleting it is safe: a manual is read again (about 10 seconds) the next time "
                       "you open it. Your downloaded PDFs are not touched.").pack(anchor="w", pady=(6, 0))
        self._update_cache_label()

        # ---- about
        card = self._card(f, "About")
        ttk.Label(card, text=f"{cfg.APP_NAME}  version {cfg.VERSION}").pack(anchor="w")
        self.link = ttk.Label(card, text=cfg.REPO_URL, foreground=C.ACCENT, cursor="hand2")
        self.link.pack(anchor="w", pady=(2, 0))
        self.link.bind("<Button-1>", lambda e: webbrowser.open(cfg.REPO_URL))
        self.updates_var = tk.BooleanVar(value=st.check_updates)
        ttk.Checkbutton(card, text="Tell me when a new version is out", variable=self.updates_var,
                        style="Switch.TCheckbutton" if sv_ttk else "TCheckbutton",
                        command=self._set_updates).pack(anchor="w", pady=(6, 0))
        ttk.Label(card, style="Muted.TLabel", wraplength=480, justify="left",
                  text="Asks GitHub once a day. Nothing is installed by itself.").pack(anchor="w", pady=(2, 0))
        ttk.Label(card, style="Muted.TLabel", wraplength=480, justify="left",
                  text="Keyboard: Ctrl+O open · Ctrl+D download · Ctrl+P all parts · Ctrl+F parts list "
                       "(search in All parts) · Ctrl+T step parts · Ctrl+B bookmark · Ctrl+M missing pieces · Ctrl+W close · "
                       "Ctrl +/−/0 zoom · F11 full screen").pack(anchor="w", pady=(6, 0))
        ttk.Label(card, style="Muted.TLabel", wraplength=480, justify="left",
                  text="Part names: rebrickable.com. LEGO® is a trademark of the LEGO Group, which does "
                       "not sponsor, authorize or endorse this app.").pack(anchor="w", pady=(6, 0))

        btns = ttk.Frame(f)
        btns.pack(fill="x", pady=(14, 0))
        ttk.Button(btns, text="Close", style="Accent.TButton", command=self.close).pack(side="right")
        ttk.Button(btns, text="Reset to defaults", command=self._reset).pack(side="left")

        top.protocol("WM_DELETE_WINDOW", self.close)
        top.bind("<Escape>", lambda e: self.close())
        top.update_idletasks()
        r = app.root
        x = r.winfo_rootx() + (r.winfo_width() - top.winfo_reqwidth()) // 2
        y = r.winfo_rooty() + 60
        top.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        top.grab_set()

    # ------------------------------------------------------------- layout
    def _card(self, parent, title):
        ttk.Label(parent, text=title, style="Section.TLabel").pack(anchor="w", pady=(8, 4))
        card = ttk.Frame(parent, style="Card.TFrame" if sv_ttk else "TFrame", padding=(14, 10))
        card.pack(fill="x")
        return card

    @staticmethod
    def _row(card, label, make):
        """A labelled row; make(parent) creates the control inside it."""
        row = ttk.Frame(card)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, width=17).pack(side="left")
        widget = make(row)
        widget.pack(side="left")
        return widget

    # ------------------------------------------------------------- actions
    def _changed(self):
        self.app.settings.save()

    def _set_theme(self):
        key = next(k for k, v in cfg.THEMES.items() if v == self.theme_var.get())
        if key != self.app.settings.theme:
            self.app.settings.theme = key
            self._changed()
            self.app.apply_theme()
            self.link.configure(foreground=C.ACCENT)

    def _set_highlight(self):
        self.app.settings.highlight = self.hl_var.get()
        self._changed()
        set_palette(self.app.settings.resolved_theme(), self.app.settings.highlight)
        self.app.render()

    def _pick_folder(self):
        d = filedialog.askdirectory(parent=self.top, title="Folder for downloaded manuals",
                                    initialdir=self.app.settings.manuals_folder)
        if d:
            self.app.settings.manuals_dir = os.path.normpath(d)
            self.folder_var.set(self.app.settings.manuals_folder)
            self._changed()

    def _set_reopen(self):
        self.app.settings.reopen_last = bool(self.reopen_var.get())
        self._changed()

    def _set_names(self):
        self.app.settings.part_names = bool(self.names_var.get())
        self._changed()
        if self.app.settings.part_names and not self.app.catalog.ready:
            self.app.catalog.load_in_background()
            self.app.root.after(400, self.app._poll_catalog)
        self.app._names_ready()

    def _set_updates(self):
        self.app.settings.check_updates = bool(self.updates_var.get())
        self._changed()
        self.app._show_update()
        self.app.check_for_updates()

    def _set_added(self):
        self.app.settings.show_added = bool(self.added_var.get())
        self.maybe_switch.config(state="normal" if self.app.settings.show_added else "disabled")
        self._changed()
        self.app.render()

    def _set_maybe(self):
        self.app.settings.show_maybe = bool(self.maybe_var.get())
        self._changed()
        self.app.render()

    def _set_workers(self):
        v = self.workers_var.get()
        self.app.settings.workers = 0 if v.startswith("Auto") else int(v)
        self._changed()

    def _update_cache_label(self):
        size, n = cfg.cache_usage()
        if n:
            text = f"{cfg.human_size(size)} for {n} saved manual reading{'s' if n != 1 else ''}"
        else:
            text = "Empty"
        self.cache_label.config(text=text)
        self.clear_btn.config(state="normal" if n else "disabled")

    def _clear_cache(self):
        size, n = cfg.cache_usage()
        if not messagebox.askyesno(
                "Delete cache?",
                f"Delete {cfg.human_size(size)} of saved manual readings?\n\n"
                "Manuals will be read again the next time you open them. "
                "Your PDFs are not deleted.", parent=self.top):
            return
        freed = cfg.clear_cache()
        self._update_cache_label()
        self.cache_label.config(text=f"Deleted ({cfg.human_size(freed)} freed)")

    def _reset(self):
        if not messagebox.askyesno("Reset settings?", "Put all settings back to their defaults?",
                                   parent=self.top):
            return
        keep_files = self.app.settings.last_files
        new = cfg.Settings()
        new.last_files = keep_files
        self.app.settings = new
        new.save()
        self.theme_var.set(cfg.THEMES[new.theme])
        self.hl_var.set(new.highlight)
        self.folder_var.set(new.manuals_folder)
        self.reopen_var.set(new.reopen_last)
        self.names_var.set(new.part_names)
        self.added_var.set(new.show_added)
        self.maybe_var.set(new.show_maybe)
        self.maybe_switch.config(state="normal" if new.show_added else "disabled")
        self.updates_var.set(new.check_updates)
        self.app._show_update()
        self.workers_var.set(self._worker_values[0])
        self.app.colour_var.set(new.same_colour)
        self.app.thr_var.set(new.strictness)
        self.app._update_thr_label()
        self.app.apply_theme()
        self.link.configure(foreground=C.ACCENT)

    @staticmethod
    def _open(path):
        os.makedirs(path, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(path)
        else:
            import subprocess
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])

    def close(self):
        try:
            self.top.grab_release()
        except tk.TclError:
            pass
        self.top.destroy()
        self.app._settings_dialog = None


# ---------------------------------------------------------------------- app

class App:
    def __init__(self, root: tk.Tk, paths: list[str] | None = None):
        self.root = root
        self.books: list[tuple[str, pymupdf.Document]] = []   # (path, document)
        self.pages: list[tuple[int, int]] = []                # global page -> (book, local page)
        self.page = 0
        self.zoom = None          # pixels per PDF point; None = fit page to window
        self.cur_zoom = 1.0
        self.template: finder.Template | None = None
        self.expected: int | None = None     # quantity from the parts list, if known
        self.index: manual_index.Index | None = None
        self.query: int | None = None        # parts list entry picked (index mode)
        self._index_gen = 0
        self._index_state: dict = {}
        self._parts_pages = None
        self.results: dict[int, finder.PageResult] = {}
        self.result_pages: list[int] = []
        self._thumbs: dict = {}
        self.procs: list[mp.Process] = []
        self.q = None
        self._img = self._preview_img = None
        self._drag = None
        self.ox = self.oy = 8
        self._built = False
        self._summary_args = (None, None, 0, "Open a manual to start.")
        self._index_msg = ("", "MUTED")
        self.settings = cfg.Settings.load()
        self.library = library.Library(cfg.LIBRARY_DIR)
        self.set_state: library.SetState | None = None
        self.catalog = part_names.Catalog(cfg.CATALOG_DIR)
        self._uses: dict = {}             # parts list index -> [(entry, sure)]
        self._piece_menu = None
        self._marking = None              # page on which the next drag marks a spot on the model
        self._mark_hint = None
        self._query_entries: dict = {}    # page -> parts-box entries of the selected part
        self._g_of: dict = {}             # (book, local page) -> global page
        self.view_mode = "pages"          # pages | parts
        self._empty_widgets = []
        self._cover_imgs = {}
        self._missing_dialog = None
        self._fullscreen = False

        root.title(cfg.APP_NAME)
        geo = self.settings.geometry
        root.geometry("1400x900" if not geo or geo == "zoomed" else geo)
        if geo == "zoomed":
            root.state("zoomed")
        root.minsize(1000, 640)
        # several sizes, so Windows picks a sharp one for the title bar and taskbar
        self._icons = [ImageTk.PhotoImage(icon.icon_image(n)) for n in (64, 48, 32, 16)]
        self._icon = self._icons[0]
        root.iconphoto(True, *self._icons)
        self.apply_theme()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._bind_keys()
        if self.settings.part_names:
            self.catalog.load_in_background()
            self.root.after(400, self._poll_catalog)
        self.check_for_updates()
        if not paths and self.settings.reopen_last:
            paths = [p for p in self.settings.last_files if os.path.exists(p)] or None
        if paths:
            self.open_pdfs(paths)
        else:
            self.root.after(50, self.render)

    # --------------------------------------------------------------- theme
    def apply_theme(self):
        """Set colours from the settings; rebuild the window if it already exists."""
        mode = self.settings.resolved_theme()
        set_palette(mode, self.settings.highlight)
        if sv_ttk:
            sv_ttk.set_theme(mode)
        if not self._built:
            self._build_ui()
            self._built = True
            dark_title_bar(self.root, C.DARK)
            return
        self.stop_search()
        keep = dict(file=self.file_label.cget("text"), part=self.part_label.cget("text"),
                    sub=self.part_sub.cget("text"), hint=self.thr_hint.cget("text"), opts=self._opts_open)
        for w in self.root.winfo_children():
            if not isinstance(w, tk.Toplevel):
                w.destroy()
        self._build_ui()
        self.file_label.config(text=keep["file"])
        self.part_label.config(text=keep["part"])
        self.part_sub.config(text=keep["sub"])
        self.thr_hint.config(text=keep["hint"])
        self._show_opts(keep["opts"])
        self.page_total.config(text=f"/ {len(self.pages)}" if self.pages else "/ –")
        if self.template is not None:
            self._show_preview()
        self._set_summary(*self._summary_args)
        self._set_index_msg(*self._index_msg)
        st = self._index_state
        if st and not st.get("finished"):
            self.index_bar.pack(side="left", pady=4)
        self._thumbs.clear()
        self._refresh_results()
        if self.index:
            self.parts_grid.build()
        elif self.pages:
            self.parts_grid.set_message("Reading the manual…")
        self._update_part_card()
        self.set_view(self.view_mode)
        self.root.update_idletasks()
        self.render()
        dark_title_bar(self.root, C.DARK)
        for w in self.root.winfo_children():
            if isinstance(w, tk.Toplevel):
                w.configure(bg=self.bg)
                dark_title_bar(w, C.DARK)

    def _set_index_msg(self, text, kind="MUTED"):
        self._index_msg = (text, kind)
        self.index_label.config(text=text, fg=getattr(C, kind))

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        style = ttk.Style()
        # the theme's window colour (sv_ttk's own values); asking ttk right after a
        # theme change can still return the old theme's colour
        self.bg = (style.lookup("TFrame", "background") or C.BG) if not sv_ttk else C.BG
        self.root.configure(bg=self.bg)
        F = self.fonts = {
            "body": _ui_font(["Segoe UI Variable Text", "Segoe UI"], 10),
            "small": _ui_font(["Segoe UI Variable Small", "Segoe UI"], 9),
            "semibold": _ui_font(["Segoe UI Semibold", "Segoe UI"], 10),
            "section": _ui_font(["Segoe UI Semibold", "Segoe UI"], 11),
            "title": _ui_font(["Segoe UI Semibold", "Segoe UI"], 15),
            "big": _ui_font(["Segoe UI Semibold", "Segoe UI"], 24),
            "icon": _ui_font(["Segoe Fluent Icons", "Segoe MDL2 Assets"], 11),
        }
        self.has_icons = F["icon"][0] in ("Segoe Fluent Icons", "Segoe MDL2 Assets")
        style.configure("Section.TLabel", font=F["section"])
        style.configure("Muted.TLabel", font=F["small"], foreground=C.MUTED)
        style.configure("Big.TLabel", font=F["big"])
        style.configure("Icon.TButton", font=F["icon"], padding=(8, 5))
        style.configure("IconTool.Toolbutton", font=F["icon"], padding=(8, 5))

        # ---- header
        header = tk.Frame(self.root, bg=C.CARD)
        header.pack(side="top", fill="x")
        tk.Frame(self.root, bg=C.BORDER, height=1).pack(side="top", fill="x")
        self._logo = ImageTk.PhotoImage(icon.icon_image(40))
        logo = tk.Label(header, image=self._logo, bg=C.CARD, cursor="hand2")
        logo.pack(side="left", padx=(16, 10), pady=10)
        logo.bind("<Button-1>", lambda e: self.close_manual())
        titles = tk.Frame(header, bg=C.CARD)
        titles.pack(side="left")
        tk.Label(titles, text="Where's My Brick?", bg=C.CARD, fg=C.TEXT, font=F["title"]).pack(anchor="w")
        self.file_label = tk.Label(titles, text="No manual open", bg=C.CARD, fg=C.MUTED, font=F["small"])
        self.file_label.pack(anchor="w")
        hb = tk.Frame(header, bg=C.CARD)
        hb.pack(side="right", padx=16)
        ttk.Button(hb, text=self._ic("settings", "Settings"), style="Icon.TButton" if self.has_icons else "TButton",
                   command=self.ask_settings).pack(side="right", padx=(8, 0))
        ttk.Button(hb, text=self._ic("add", "Add PDF…"), command=self.ask_add).pack(side="right", padx=(8, 0))
        ttk.Button(hb, text=self._ic("download", "Download set…"), command=self.ask_download).pack(side="right", padx=(8, 0))
        ttk.Button(hb, text=self._ic("open", "Open manual…"), style="Accent.TButton",
                   command=self.ask_open).pack(side="right")

        self.update_btn = ttk.Button(hb, command=self.open_download_page)
        self._show_update()

        # ---- status bar
        sbar = tk.Frame(self.root, bg=self.bg)
        sbar.pack(side="bottom", fill="x")
        tk.Frame(self.root, bg=C.BORDER, height=1).pack(side="bottom", fill="x")
        self.index_label = tk.Label(sbar, text="", bg=self.bg, fg=C.MUTED, font=F["small"])
        self.index_label.pack(side="left", padx=(14, 8), pady=4)
        self.index_bar = ttk.Progressbar(sbar, mode="determinate", length=160)
        tk.Label(sbar, text="Drag a box around a part · ←/→ page · Ctrl+P all parts · Ctrl+F parts list · "
                            "Ctrl+T step parts · Ctrl+B bookmark · F11 full screen",
                 bg=self.bg, fg=C.MUTED, font=F["small"]).pack(side="right", padx=14)

        body = tk.Frame(self.root, bg=self.bg)
        body.pack(fill="both", expand=True)

        # ---- side panel
        side_wrap = tk.Frame(body, bg=self.bg, width=360)
        side_wrap.pack(side="right", fill="y")
        side_wrap.pack_propagate(False)
        tk.Frame(body, bg=C.BORDER, width=1).pack(side="right", fill="y")
        side = ttk.Frame(side_wrap, padding=(16, 14, 16, 12))
        side.pack(fill="both", expand=True)

        ttk.Label(side, text="Selected part", style="Section.TLabel").pack(anchor="w")
        card = tk.Frame(side, bg=C.CARD, highlightthickness=1, highlightbackground=C.BORDER)
        card.pack(fill="x", pady=(6, 0))
        self.preview = tk.Label(card, bg=C.CARD, height=5, fg=C.MUTED, font=F["small"], justify="center",
                                text="Drag a box around a part on the page.\n"
                                     "The parts list (button above the page) works best.")
        self.preview.pack(fill="x", padx=10, pady=(10, 4), ipady=6)
        self.part_label = tk.Label(card, text="", bg=C.CARD, fg=C.TEXT, font=F["semibold"], anchor="w",
                                   justify="left", wraplength=300)
        self.part_label.pack(fill="x", padx=12)
        self.part_sub = tk.Label(card, text="", bg=C.CARD, fg=C.MUTED, font=F["small"], anchor="w")
        self.part_sub.pack(fill="x", padx=12, pady=(0, 10))
        self.missing_row = tk.Frame(card, bg=C.CARD)
        tk.Label(self.missing_row, text="I'm missing", bg=C.CARD, fg=C.TEXT, font=F["small"]).pack(side="left")
        self.missing_var = tk.StringVar(value="0")
        self.missing_spin = ttk.Spinbox(self.missing_row, from_=0, to=99, width=4, textvariable=self.missing_var,
                                        command=self._missing_changed)
        self.missing_spin.pack(side="left", padx=6)
        self.missing_spin.bind("<Return>", lambda e: self._missing_changed())
        self.missing_spin.bind("<FocusOut>", lambda e: self._missing_changed())
        self.missing_of = tk.Label(self.missing_row, text="", bg=C.CARD, fg=C.MUTED, font=F["small"])
        self.missing_of.pack(side="left")

        found = ttk.Frame(side)
        found.pack(fill="x", pady=(16, 0))
        ttk.Label(found, text="Found", style="Section.TLabel").pack(anchor="w")
        nums = ttk.Frame(found)
        nums.pack(fill="x")
        self.big_num = ttk.Label(nums, text="–", style="Big.TLabel")
        self.big_num.pack(side="left")
        self.big_sub = ttk.Label(nums, text="", style="Muted.TLabel")
        self.big_sub.pack(side="left", padx=(8, 0), pady=(10, 0))
        self.progress = ttk.Progressbar(found, mode="determinate")
        self.status = ttk.Label(found, text="Open a manual to start.", wraplength=320,
                                justify="left", font=F["small"])
        self.status.pack(anchor="w", pady=(2, 0))

        # picture search controls (bottom of the panel)
        opts = ttk.Frame(side)
        opts.pack(side="bottom", fill="x", pady=(10, 0))
        ttk.Separator(opts).pack(fill="x", pady=(0, 6))
        self.opts_hdr = tk.Label(opts, text="", bg=self.bg, fg=C.TEXT, font=F["section"], anchor="w", cursor="hand2")
        self.opts_hdr.pack(fill="x")
        self.opts_hdr.bind("<Button-1>", lambda e: self._show_opts(not self._opts_open))
        self.opts_body = ttk.Frame(opts)
        opts = self.opts_body
        self.colour_var = tk.BooleanVar(value=self.settings.same_colour)
        self.colour_var.trace_add("write", lambda *_: self._save_search_opts())
        ttk.Checkbutton(opts, text="Same colour only", variable=self.colour_var,
                        style="Switch.TCheckbutton" if sv_ttk else "TCheckbutton").pack(anchor="w", pady=(6, 2))
        self.thr_var = tk.DoubleVar(value=self.settings.strictness)
        thr_row = ttk.Frame(opts)
        thr_row.pack(fill="x", pady=(4, 0))
        ttk.Label(thr_row, text="Strictness").pack(side="left")
        self.thr_label = ttk.Label(thr_row, text="", style="Muted.TLabel")
        self.thr_label.pack(side="right")
        ttk.Scale(opts, from_=0.80, to=0.97, variable=self.thr_var,
                  command=lambda _=None: self._update_thr_label()).pack(fill="x", pady=(2, 0))
        self.thr_hint = ttk.Label(opts, style="Muted.TLabel", wraplength=320, justify="left", text=self.THR_HINT)
        self.thr_hint.pack(anchor="w", pady=(2, 8))
        self._update_thr_label()
        btns = ttk.Frame(opts)
        btns.pack(fill="x")
        self.find_btn = ttk.Button(btns, text=self._ic("search", "Find part"), style="Accent.TButton",
                                   command=self.start_search)
        self.find_btn.pack(side="left", fill="x", expand=True)
        self.stop_btn = ttk.Button(btns, text=self._ic("stop", "Stop"), command=self.stop_search, state="disabled")
        self.stop_btn.pack(side="left", padx=(8, 0))
        self._opts_open = False
        self._show_opts(True)

        pages_hdr = ttk.Frame(side)
        pages_hdr.pack(fill="x", pady=(16, 4))
        ttk.Label(pages_hdr, text="Pages", style="Section.TLabel").pack(side="left")
        self.pages_count = ttk.Label(pages_hdr, text="", style="Muted.TLabel")
        self.pages_count.pack(side="left", padx=(8, 0), pady=(2, 0))
        self.results_list = ResultList(side, self._on_result_select, self.bg, F)
        self.results_list.pack(fill="both", expand=True)
        self.results_list.set_empty("Pages that use the part will show up here.")

        # ---- viewer
        view = tk.Frame(body, bg=C.VIEW_BG)
        view.pack(side="left", fill="both", expand=True)
        tb = ttk.Frame(view, padding=(10, 6))
        tb.pack(side="top", fill="x")
        self.view_var = tk.StringVar(value=self.view_mode)
        seg = ttk.Frame(tb)
        seg.pack(side="left", padx=(0, 14))
        for val, name, label in (("pages", "pages", "Pages"), ("parts", "grid", "All parts")):
            ttk.Radiobutton(seg, text=self._ic(name, label), value=val, variable=self.view_var,
                            style="Toggle.TButton" if sv_ttk else "Toolbutton",
                            command=lambda: self.set_view(self.view_var.get())).pack(side="left", padx=(0, 2))
        self.page_tools = tb
        ttk.Button(tb, text=self._ic("prev", "◀"), style="Icon.TButton",
                   command=lambda: self.goto(self.page - 1)).pack(side="left")
        self.page_var = tk.StringVar(value="")
        e = ttk.Entry(tb, textvariable=self.page_var, width=5, justify="center")
        e.pack(side="left", padx=6)
        e.bind("<Return>", self._on_page_entry)
        self.page_total = ttk.Label(tb, text="/ –")
        self.page_total.pack(side="left")
        ttk.Button(tb, text=self._ic("next", "▶"), style="Icon.TButton",
                   command=lambda: self.goto(self.page + 1)).pack(side="left", padx=(6, 0))
        self.book_label = ttk.Label(tb, text="", style="Muted.TLabel")
        self.book_label.pack(side="left", padx=(12, 0))
        self.step_var = tk.BooleanVar(value=self.settings.step_mode)
        ttk.Checkbutton(tb, text=self._ic("steps", "Step parts"), variable=self.step_var,
                        style="Toggle.TButton" if sv_ttk else "Toolbutton",
                        command=self.toggle_step_mode).pack(side="left", padx=(14, 0))
        self.flag_btn = ttk.Button(tb, text=self._ic("flag", "Bookmark"), command=self.mark_progress)
        self.flag_btn.pack(side="left", padx=(8, 0))
        self.bm_label = tk.Label(tb, text="", fg=C.MUTED, font=F["small"], cursor="hand2", anchor="w",
                                 bg=ttk.Style().lookup("TFrame", "background") or self.bg)
        self.bm_label.bind("<Button-1>", lambda e: self.goto_bookmark())
        ttk.Button(tb, text=self._ic("zoom_in", "+"), style="Icon.TButton",
                   command=lambda: self.set_zoom(1.25)).pack(side="right")
        ttk.Button(tb, text=self._ic("fit", "Fit"), style="Icon.TButton",
                   command=lambda: self.set_zoom(None)).pack(side="right", padx=4)
        ttk.Button(tb, text=self._ic("zoom_out", "−"), style="Icon.TButton",
                   command=lambda: self.set_zoom(0.8)).pack(side="right")
        ttk.Button(tb, text=self._ic("list", "Parts list"), command=self.goto_parts_list).pack(side="right", padx=(0, 14))
        self.bm_label.pack(side="left", padx=(8, 8))     # last: in a narrow window it gives way, not the buttons
        tk.Frame(view, bg=C.BORDER, height=1).pack(side="top", fill="x")

        cf = self.page_frame = tk.Frame(view, bg=C.VIEW_BG)
        cf.pack(fill="both", expand=True)
        self.parts_grid = PartsGrid(view, self)
        self.canvas = tk.Canvas(cf, bg=C.VIEW_BG, highlightthickness=0, cursor="crosshair")
        vs = ttk.Scrollbar(cf, orient="vertical", command=self.canvas.yview)
        hs = ttk.Scrollbar(cf, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        self.step_strip = StepStrip(cf, self)
        if self.settings.step_mode:
            self.step_strip.pack(side="bottom", fill="x")
        vs.pack(side="right", fill="y")
        hs.pack(side="bottom", fill="x")
        self.canvas.pack(fill="both", expand=True)

        self._canvas_cursor = self.canvas.cget("cursor")
        self._marking = self._mark_hint = None
        self.canvas.bind("<ButtonPress-1>", self._drag_start)
        self.canvas.bind("<B1-Motion>", self._drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._drag_end)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Configure>", lambda e: self.zoom is None and self.render())
        for key, d in (("<Left>", -1), ("<Right>", 1), ("<Prior>", -1), ("<Next>", 1)):
            self.root.bind(key, lambda e, d=d: self._key_nav(e, d))
        self._hit_font = _pil_font(13, bold=True)
        self._small_font = _pil_font(11, bold=True)

    def _show_opts(self, open_):
        """Fold the picture search settings in or out."""
        self._opts_open = open_
        arrow = "▾" if open_ else "▸"
        self.opts_hdr.config(text=f"{arrow}  Picture search")
        if open_:
            self.opts_body.pack(fill="x")
        else:
            self.opts_body.pack_forget()

    def _ic(self, name, label):
        """Button text: icon + label (or just the icon for one-symbol labels)."""
        if not self.has_icons:
            return label
        if (len(label) <= 3 and name in ("prev", "next", "zoom_in", "zoom_out", "fit")) or name == "settings":
            return ICONS[name]
        return f"{ICONS[name]}  {label}"

    THR_HINT = "Lower = finds more, including look-alikes. Higher = only near-exact matches."
    THR_HINT_INDEX = ("Not needed for this manual: parts are found via its parts list. "
                      "Used only when \"Same colour only\" is off.")

    def _update_thr_label(self):
        self.thr_label.config(text=f"{self.thr_var.get() * 100:.0f}%")
        self._save_search_opts()

    def _save_search_opts(self):
        if hasattr(self, "colour_var"):
            self.settings.same_colour = bool(self.colour_var.get())
        self.settings.strictness = round(float(self.thr_var.get()), 3)

    def _set_summary(self, found=None, expected=None, maybe=0, text=""):
        """The big 'N of M' number, coloured by how well it adds up."""
        self._summary_args = (found, expected, maybe, text)
        if found is None:
            self.big_num.config(text="–", foreground=C.TEXT)
            self.big_sub.config(text="")
        else:
            self.big_num.config(text=f"{found} of {expected}" if expected else f"{found}",
                                foreground=(C.GOOD if expected and found == expected else
                                            C.WARN if expected else C.TEXT))
            sub = "pieces" if found != 1 else "piece"
            if maybe:
                sub += f"  +{maybe} maybe"
            self.big_sub.config(text=sub)
        self.status.config(text=text)

    # ------------------------------------------------------------ document
    _PDF_TYPES = [("PDF files", "*.pdf"), ("All files", "*.*")]

    def ask_open(self):
        paths = filedialog.askopenfilenames(
            title="Open LEGO instruction manual (select all PDFs of the set)",
            filetypes=self._PDF_TYPES)
        if paths:
            self.open_pdfs(list(paths))

    def ask_download(self):
        DownloadDialog(self)

    def ask_settings(self):
        SettingsDialog(self)

    def ask_add(self):
        if not self.books:
            return self.ask_open()
        paths = filedialog.askopenfilenames(title="Add another PDF of this set",
                                            filetypes=self._PDF_TYPES)
        if paths:
            self.open_pdfs([p for p, _ in self.books] + list(paths), keep_part=True)

    def open_pdfs(self, paths, keep_part=False):
        """Open one or more PDFs as one manual.

        Books are put in order by the book number on their cover, else by file name.
        """
        paths = sorted(dict.fromkeys(os.path.abspath(p) for p in paths), key=_natural_key)
        books = []
        for path in paths:
            try:
                books.append((path, pymupdf.open(path)))
            except Exception as e:
                messagebox.showerror("Can't open file", f"{os.path.basename(path)}\n\n{e}")
                return
        self.stop_search()
        self._save_set_state()
        current = None
        if keep_part and self.pages:
            b, i = self.pages[self.page]
            current = (self.books[b][0], i)
        books.sort(key=lambda bk: (book_number(bk[1]) or 99, _natural_key(bk[0])))
        self.books = books
        self._parts_pages = None
        self.query = None
        self.index = None
        self._uses = {}
        self._thumbs.clear()
        self.pages = [(b, i) for b, (_, d) in enumerate(books) for i in range(d.page_count)]
        self._g_of = {bl: g for g, bl in enumerate(self.pages)}
        self.set_state = self.library.opened([p for p, _ in books], [d for _, d in books])
        if not keep_part:
            self.template = None
            self.expected = None
            self._clear_preview()
            self._set_summary(text="Click \"Parts list\" above the page, then drag a box around a part.")
        self.results.clear()
        self._refresh_results()
        names = [os.path.basename(p) for p, _ in books]
        pages = f"{len(self.pages)} pages"
        self.file_label.config(text=f"{names[0]} · {pages}" if len(names) == 1
                               else f"{len(names)} books ({', '.join(names)}) · {pages}")
        self.page_total.config(text=f"/ {len(self.pages)}")
        self.zoom = None
        # where you left off last time (or the same page when adding a book)
        start = self.set_state.last_page if 0 <= self.set_state.last_page < len(self.pages) else 0
        if current:
            for g, (b, i) in enumerate(self.pages):
                if (self.books[b][0], i) == current:
                    start = g
        self.set_view("pages")
        self.goto(start)
        self._update_part_card()
        self.settings.last_files = [p for p, _ in books]
        self.settings.save()
        self.parts_grid.set_message("Reading the manual…")
        self._start_index()

    # --------------------------------------------------------------- index
    def _start_index(self):
        """Read the whole manual in the background (or load it from the cache)."""
        if self._index_state:
            self._index_state["cancel"] = True
        self._index_gen += 1
        gen = self._index_gen
        self.index = None
        self.thr_hint.config(text=self.THR_HINT)
        self._show_opts(True)
        paths = [p for p, _ in self.books]
        counts = [d.page_count for _, d in self.books]
        st = {"done": 0, "total": 1, "result": None, "error": None, "finished": False, "cancel": False}
        self._index_state = st
        workers = self.settings.worker_count

        def run():
            try:
                st["result"] = manual_index.load_or_build(
                    paths, cfg.CACHE_DIR, workers=workers, page_counts=counts,
                    progress=lambda d, n: st.update(done=d, total=n),
                    cancelled=lambda: st["cancel"])
            except Exception as e:
                st["error"] = repr(e)
            st["finished"] = True

        threading.Thread(target=run, daemon=True).start()
        self._set_index_msg("Reading the manual…")
        self.index_bar.pack(side="left", pady=4)
        self.index_bar.config(value=0, maximum=100)
        self.root.after(150, lambda: self._poll_index(gen))

    def _poll_index(self, gen):
        if gen != self._index_gen:
            return
        st = self._index_state
        if not st["finished"]:
            pct = int(100 * st["done"] / max(st["total"], 1))
            self._set_index_msg(f"Reading the manual (only needed once)… {pct}%")
            self.index_bar.config(value=pct)
            self.root.after(200, lambda: self._poll_index(gen))
            return
        self.index_bar.pack_forget()
        idx = st["result"]
        if st["error"] or idx is None:
            self._set_index_msg("● Couldn't read the parts boxes; using picture search", "WARN")
            self.parts_grid.set_message("Couldn't read this manual's parts list.")
        elif not idx.plist or not idx.steps:
            self._set_index_msg("● No text parts list in this manual; using picture search", "WARN")
            self.parts_grid.set_message("This manual has no parts list the app can read,\n"
                                        "so there's no parts overview. Picture search still works.")
        else:
            self.index = idx
            self._parts_pages = None          # scanned parts lists are known only now
            idx.set_corrections(self.set_state.corrections if self.set_state else {})
            self.where = where_added.WhereAdded([path for path, _ in self.books], idx.steps,
                                                self.settings.worker_count, getattr(idx, "scales", None))
            if self.settings.show_added:
                self.where.warm_up()
            self._uses = idx.all_uses()
            self._build_page_parts()
            self._update_bookmark()
            if self.settings.step_mode:
                self.render()
            self.parts_grid.build()
            self.thr_hint.config(text=self.THR_HINT_INDEX)
            self._show_opts(False)
            self._set_index_msg(f"● Manual ready: {len(idx.steps)} parts-box entries "
                                f"matched to {len(idx.plist)} parts", "GOOD")
            if self.template is not None and self.template.source_rect and self.query is None:
                self._resolve_selection(self.template.source_rect)

    def page_obj(self, g) -> pymupdf.Page:
        b, i = self.pages[g]
        return self.books[b][1][i]

    def page_name(self, g, short=False) -> str:
        b, i = self.pages[g]
        if len(self.books) == 1:
            return f"Page {i + 1}"
        return f"Book {b + 1} · page {i + 1}"

    def goto_parts_list(self):
        """Jump to the parts list; press again for its next page.

        Parts list pages are found by their element IDs (6-7 digit numbers as text).
        Without such text, fall back to the last page of each book.
        """
        if not self.pages:
            return
        if self._parts_pages is None:
            self._parts_pages = [g for g in range(len(self.pages))
                                 if sum(1 for w in page_text.known(self.page_obj(g))
                                        if re.fullmatch(r"\d{6,7}", w[4])) >= 10]
        targets = self._parts_pages or [
            g for g in range(len(self.pages))
            if g == len(self.pages) - 1 or self.pages[g + 1][0] != self.pages[g][0]][::-1]
        later = [g for g in targets if g > self.page] if self.page in targets else []
        self.goto(later[0] if later else targets[0])

    def goto(self, i):
        if not self.pages:
            return
        self.page = max(0, min(i, len(self.pages) - 1))
        if self.set_state:
            self.set_state.last_page = self.page
        if self.view_mode != "pages":
            self.set_view("pages")
        self.render()
        self.canvas.yview_moveto(0)
        self.canvas.xview_moveto(0)

    def set_zoom(self, factor):
        if not self.pages:
            return
        self.zoom = None if factor is None else max(0.3, min(self.cur_zoom * factor, 6.0))
        self.render()

    # -------------------------------------------------------------- drawing
    # ------------------------------------------------------------ shortcuts
    def _bind_keys(self):
        def bind(seqs, fn, in_entry=True):
            def handler(e):
                if not in_entry and isinstance(e.widget, (tk.Entry, ttk.Entry, ttk.Spinbox, ttk.Combobox)):
                    return None
                fn()
                return "break"
            for seq in seqs.split():
                self.root.bind(seq, handler)
        bind("<Control-o> <Control-O>", self.ask_open)
        bind("<Control-d> <Control-D>", self.ask_download)
        bind("<Control-f> <Control-F>", self._ctrl_f)
        bind("<Control-p> <Control-P>", lambda: self.set_view("parts" if self.view_mode == "pages" else "pages"))
        bind("<Control-b> <Control-B>", self.mark_progress)
        bind("<Control-t> <Control-T>", self.toggle_step_mode)
        bind("<Control-m> <Control-M>", self.ask_missing)
        bind("<Control-w> <Control-W>", self.close_manual)
        bind("<Control-comma>", self.ask_settings)
        bind("<F11>", self.toggle_fullscreen)
        bind("<Escape>", lambda: self._end_mark() if self._marking is not None
             else self._fullscreen and self.toggle_fullscreen(), in_entry=False)
        bind("<Control-plus> <Control-equal> <Control-KP_Add>", lambda: self.set_zoom(1.25))
        bind("<Control-minus> <Control-KP_Subtract>", lambda: self.set_zoom(0.8))
        bind("<Control-0> <Control-KP_0>", lambda: self.set_zoom(None))
        bind("<Home>", lambda: self.view_mode == "pages" and self.goto(0), in_entry=False)
        bind("<End>", lambda: self.view_mode == "pages" and self.goto(len(self.pages) - 1), in_entry=False)

    def _ctrl_f(self):
        if self.view_mode == "parts":
            self.parts_grid.search.focus_set()
            self.parts_grid.search.select_range(0, "end")
        else:
            self.goto_parts_list()

    def toggle_fullscreen(self):
        self._fullscreen = not self._fullscreen
        self.root.attributes("-fullscreen", self._fullscreen)

    # ----------------------------------------------------------- part names
    # ------------------------------------------------------------- updates
    def check_for_updates(self):
        """Once a day, in the background. Failing (offline) is silent."""
        if self.settings.check_updates and update_check.due(self.settings.last_update_check):
            self._update = update_check.Check()
            self.root.after(500, self._poll_update)

    def _poll_update(self):
        if not self._update.done:
            self.root.after(500, self._poll_update)
            return
        if self._update.latest:
            self.settings.latest_version = self._update.latest
            self.settings.last_update_check = time.time()
            self.settings.save()
            self._show_update()

    def _show_update(self):
        """The "new version" button in the header, only when there is one."""
        if self.settings.check_updates and update_check.is_newer(self.settings.latest_version):
            self.update_btn.config(text=f"Version {self.settings.latest_version} is out")
            self.update_btn.pack(side="right", padx=(0, 8))
        else:
            self.update_btn.pack_forget()

    def open_download_page(self):
        webbrowser.open(update_check.DOWNLOAD_PAGE)

    def _poll_catalog(self):
        if self.catalog.loading:
            self.root.after(400, self._poll_catalog)
            return
        self._names_ready()

    def _names_ready(self):
        """Part names arrived (or were switched on/off): show them everywhere."""
        self._update_part_card()
        if self.index and self.parts_grid.tiles:
            self.parts_grid.refresh()
            self.parts_grid.relayout()

    def names_lookup(self):
        return self.catalog if self.settings.part_names and self.catalog.ready else None

    def name_of(self, element_id) -> str:
        c = self.names_lookup()
        return c.describe(element_id) if c else ""

    # ---------------------------------------------------------- set & parts
    def part_info(self, j) -> dict:
        """Name, pages, missing count and pieces still to come for parts list entry j."""
        pe = self.index.plist[j]
        uses = [(e, self._g_of.get((e.book, e.page), -1)) for e, sure in self._uses.get(j, []) if sure]
        st = self.set_state
        todo = None
        if st and st.progress_page >= 0:
            now = self._model_at(st.progress_page)      # only the model being built
            todo = sum(e.count for e, g in uses if g >= st.progress_page
                       and self.index.model_of(e.book, e.page) == now)
        name = self.name_of(pe.element_id)
        return dict(name=name, pages=len({g for _, g in uses}),
                    found=self.index.pieces([e for e, _ in uses]), todo=todo,
                    missing=st.missing.get(pe.element_id, 0) if st else 0,
                    minifig=bool(MINIFIG_RE.search(name)))

    def _model_at(self, g) -> int:
        """Which model of a several-models set (3-in-1) page g belongs to."""
        return self.index.model_of(*self.pages[g]) if self.index and 0 <= g < len(self.pages) else 0

    def set_view(self, mode):
        """Show the pages or the grid of all parts."""
        self.view_mode = mode
        self.view_var.set(mode)
        if mode == "parts":
            self.page_frame.pack_forget()
            self.parts_grid.pack(fill="both", expand=True)
            self.parts_grid.search.focus_set()
        else:
            self.parts_grid.pack_forget()
            self.page_frame.pack(fill="both", expand=True)
            self.canvas.focus_set()
        state = "normal" if mode == "pages" else "disabled"
        for w in self.page_tools.winfo_children():
            if w.winfo_class() in ("TButton", "TEntry"):
                w.configure(state=state)

    def select_part(self, j, navigate=True):
        """Pick parts list entry j (from the grid or the missing list): show its pages.
        navigate=False stays on the page shown (step mode)."""
        if not self.index:
            return
        pe = self.index.plist[j]
        path, doc = self.books[pe.book]
        try:
            self.template = finder.template_from_pdf(doc, pe.page, pe.box, doc_id=path)
        except Exception as ex:
            self.status.config(text=f"Couldn't use that part: {ex}")
            return
        self._show_preview()
        self._show_index_part(j)
        if not navigate:
            self.render()
            return
        pages = sorted(g for g, r in self.results.items() if any(not h.maybe for h in r.hits)) or sorted(self.results)
        st = self.set_state
        later = [g for g in pages if st and g >= st.progress_page >= 0]
        target = (later or pages or [self._g_of.get((pe.book, pe.page), self.page)])[0]
        self.set_view("pages")
        self.goto(target)

    # ------------------------------------------------- corrections by hand
    def entry_picture(self, i) -> Image.Image:
        """A parts-box entry's picture, cut from the page."""
        e = self.index.steps[i]
        page = self.books[e.book][1][e.page]
        x0, y0, x1, y1 = (float(v) for v in e.box)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=pymupdf.Rect(x0 - 2, y0 - 2, x1 + 2, y1 + 2),
                              alpha=False, colorspace=pymupdf.csRGB)
        return Image.frombytes("RGB", (pix.w, pix.h), pix.samples)

    def _part_title(self, j) -> str:
        eid = self.index.plist[j].element_id
        name = self.name_of(eid)
        return f"{name if len(name) <= 48 else name[:47] + '…'} ({eid})" if name else f"Part {eid}"

    def _on_right_click(self, ev):
        """Menu for the parts-box piece under the mouse."""
        if not self.pages or not self.index or not self.set_state:
            return
        z = self.cur_zoom
        b, local = self.pages[self.page]
        x, y = (self.canvas.canvasx(ev.x) - self.ox) / z, (self.canvas.canvasy(ev.y) - self.oy) / z
        self._end_mark()
        i = self.index.step_at(b, local, x, y)
        menu = self._entry_menu(i) if i is not None else self._model_menu(x, y)
        try:
            menu.tk_popup(ev.x_root, ev.y_root)
        finally:
            menu.grab_release()

    def _entry_menu(self, i) -> tk.Menu:
        idx, st = self.index, self.set_state
        parts = idx._entry_parts(i)
        mine = idx.entry_key(i) in st.corrections
        copies = idx.copies(i)
        places = lambda n: f" ({n} places)" if n > 1 else ""
        note = " · set by you" if mine else " · learned from your correction" if i in idx.learned else ""
        menu = self._new_menu()
        if len(parts) > 1:
            menu.add_command(label="Not sure which one this is:", state="disabled")
            for j, _ in parts:
                menu.add_command(label=f"It's {self._part_title(j)}{places(1 + len(copies))}",
                                 command=lambda j=j: self.correct_entry(i, j, copies))
        elif parts:
            menu.add_command(label=self._part_title(parts[0][0]) + note, state="disabled")
            menu.add_command(label="Show all its pages",
                             command=lambda: self.select_part(parts[0][0], navigate=False))
        else:
            menu.add_command(label="Not in the parts list" + note, state="disabled")
        menu.add_separator()
        menu.add_command(label="This is a different part…", command=lambda: CorrectDialog(self, i))
        if mine:
            same = idx.corrected_copies(i)
            menu.add_command(label="Undo my correction" + places(1 + len(same)),
                             command=lambda: self.correct_entry(i, None, same))
        if st.corrections:
            menu.add_command(label=f"Undo all corrections in this set ({len(st.corrections)})…",
                             command=self.clear_corrections)
        return menu

    # --------------------------------------------- marks on the model by hand
    def _new_menu(self) -> tk.Menu:
        if self._piece_menu:
            self._piece_menu.destroy()
        self._piece_menu = tk.Menu(self.root, tearoff=False)
        return self._piece_menu

    def _model_menu(self, x, y) -> tk.Menu:
        """Menu for a point on the page outside the parts boxes (PDF points): where
        the selected piece went."""
        menu = self._new_menu()
        ents = self._query_entries.get(self.page, []) if self.query is not None else []
        if not ents:
            menu.add_command(state="disabled", label="Select a piece first, then mark where it was added"
                             if self.query is None else "The selected piece isn't in a parts box on this page")
            return menu
        menu.add_command(label=self._part_title(self.query), state="disabled")
        inside = [s for s in self._spots() if s[0][0] - 3 <= x <= s[0][2] + 3 and s[0][1] - 3 <= y <= s[0][3] + 3]
        if inside:
            box, e, mine = min(inside, key=lambda s: (s[0][2] - s[0][0]) * (s[0][3] - s[0][1]))
            if mine:
                menu.add_command(label="Remove my mark", command=lambda: self._change_mark(e, drop=box))
            else:
                menu.add_command(label="This spot is right", command=lambda: self._change_mark(e, here=box))
                menu.add_command(label="This spot is wrong", command=lambda: self._change_mark(e, wrong=box))
        menu.add_command(label="It was added here: draw a box…", command=self.start_mark)
        if any(self.index.key_of(e) in self.set_state.marks for e in ents):
            menu.add_separator()
            menu.add_command(label="Undo my marks for this piece on this page", command=self.clear_marks)
        return menu

    def start_mark(self):
        """The next box drawn on this page marks where the selected piece went."""
        self._marking = self.page
        self.canvas.config(cursor="pencil")
        self._mark_hint = tk.Label(self.canvas, bg=C.ACCENT, fg="black" if C.DARK else "white", padx=14, pady=6,
                                   font=self.fonts["semibold"],
                                   text="Drag a box around the spot where the piece was added · Esc to cancel")
        self._mark_hint.place(relx=0.5, y=10, anchor="n")

    def _end_mark(self):
        self._marking = None
        if self._mark_hint is not None:
            self._mark_hint.destroy()
            self._mark_hint = None
            self.canvas.config(cursor=self._canvas_cursor)

    def _entry_for_spot(self, box):
        """The selected piece's parts box a spot belongs to, when several steps on the
        page use it: a step's model is drawn right of and below its parts box."""
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

        def dist(e):
            behind = (cx < e.box[0] - 20) + (cy < e.box[1] - 20)
            return behind, np.hypot(cx - e.box[0], cy - e.box[3])
        return min(self._query_entries[self.page], key=dist)

    def _change_mark(self, e, here=None, wrong=None, drop=None):
        key = self.index.key_of(e)
        m = self.set_state.marks.setdefault(key, {"here": [], "wrong": []})
        if here is not None:
            m["here"].append([round(float(v), 1) for v in here])
        if wrong is not None:
            m["wrong"].append([round(float(v), 1) for v in wrong])
        if drop is not None:
            m["here"] = [b for b in m["here"] if list(b) != list(drop)]
        if not m["here"] and not m["wrong"]:
            del self.set_state.marks[key]
        self.library.save()
        self.render()

    def clear_marks(self):
        for e in self._query_entries.get(self.page, []):
            self.set_state.marks.pop(self.index.key_of(e), None)
        self.library.save()
        self.render()

    def correct_entry(self, i, j, copies=()):
        """Set entry i and its copies to part j by hand (-1: not in the parts list,
        None: undo)."""
        for k in (i, *copies):
            key = self.index.entry_key(k)
            if j is None:
                self.set_state.corrections.pop(key, None)
            else:
                self.set_state.corrections[key] = self.index.plist[j].element_id if j >= 0 else ""
        before = set(self.index.learned)
        self._corrections_changed()
        n, new = 1 + len(copies), len(set(self.index.learned) - before)
        msg = f"{'Undone' if j is None else 'Corrected'} in {n} place{'s' if n != 1 else ''}."
        if new:
            msg += f" {new} doubtful similar one{'s' if new != 1 else ''} settled too."
        self._set_index_msg(msg)

    def clear_corrections(self):
        n = len(self.set_state.corrections)
        if messagebox.askyesno("Undo corrections", f"Undo all {n} correction{'s' if n != 1 else ''} you made in "
                                                   f"{self.set_state.title}?", parent=self.root):
            self.set_state.corrections.clear()
            self._corrections_changed()

    def _corrections_changed(self):
        self.library.save()
        self.index.set_corrections(self.set_state.corrections)
        self._uses = self.index.all_uses()
        self._build_page_parts()
        self.parts_grid.refresh()
        self.parts_grid.relayout()
        if self.query is not None and self.colour_var.get():
            self._index_search()          # also redraws the page
        else:
            self.render()
        if self._missing_dialog and self._missing_dialog.top.winfo_exists():
            self._missing_dialog.fill()

    # ------------------------------------------------------------ step mode
    def _build_page_parts(self):
        """page -> parts on it, for step mode: [(entry, parts list index, sure)]."""
        self._page_parts = {}
        for j, lst in self._uses.items():
            for e, sure in lst:
                g = self._g_of.get((e.book, e.page))
                if g is not None:
                    self._page_parts.setdefault(g, []).append((e, j, sure))
        for lst in self._page_parts.values():
            lst.sort(key=lambda t: (round(t[0].box[1] / 40), t[0].box[0]))

    def toggle_step_mode(self, on=None):
        on = (not self.settings.step_mode) if on is None else on
        self.settings.step_mode = on
        self.step_var.set(on)
        self.settings.save()
        if on:
            self.step_strip.pack(side="bottom", fill="x", before=self.canvas)
        else:
            self.step_strip.pack_forget()
        if self.view_mode != "pages":
            self.set_view("pages")
        self.root.after_idle(self.render)

    def _page_items(self, g):
        """Parts on page g, one per part (same part twice on a page: counts added)."""
        st = self.set_state
        items, seen = [], {}
        for e, j, sure in getattr(self, "_page_parts", {}).get(g, []):
            if j in seen and items[seen[j]]["sure"] == sure:
                items[seen[j]]["count"] += e.count
                continue
            seen[j] = len(items)
            eid = self.index.plist[j].element_id
            items.append(dict(j=j, count=e.count, sure=sure, times=e.times, name=self.name_of(eid),
                              missing=st.missing.get(eid, 0) if st else 0))
        return items        # a "maybe" entry shows up for both look-alikes, marked "maybe"

    def _update_step_strip(self):
        if not self.index:
            st = self._index_state
            self.step_strip.show([], "Reading the manual…" if st and not st.get("finished")
                                 else "This manual has no parts list the app can read.")
            return
        self.step_strip.show(self._page_items(self.page))
        st = self.set_state
        self.step_strip.next_btn.config(state="normal" if st and st.missing else "disabled")

    def _draw_missing(self, img: Image.Image, z: float) -> Image.Image:
        """Red frames around parts marked as missing, on the page shown."""
        st = self.set_state
        if not (st and st.missing and self.index):
            return img
        hits = [e for e, j, sure in getattr(self, "_page_parts", {}).get(self.page, [])
                if self.index.plist[j].element_id in st.missing]
        if not hits:
            return img
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        red = (209, 52, 56)
        for e in hits:
            x0, y0, x1, y1 = e.box
            box = (x0 * z - 4, y0 * z - 4, x1 * z + 4, y1 * z + 4)
            d.rounded_rectangle(box, radius=7, outline=(*red, 255), width=3)
            label = "missing"
            tw = d.textlength(label, font=self._hit_font)
            d.rounded_rectangle((box[0], box[3] - 1, box[0] + tw + 14, box[3] + 21), radius=7, fill=(*red, 255))
            d.text((box[0] + 7, box[3] + 1), label, font=self._hit_font, fill=(255, 255, 255, 255))
        return Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")

    def next_missing_step(self):
        """Go to the next page that needs a piece marked as missing."""
        st = self.set_state
        if not (st and st.missing and self.index):
            return
        pages = sorted(g for g, lst in getattr(self, "_page_parts", {}).items()
                       if any(self.index.plist[j].element_id in st.missing for _, j, _ in lst))
        later = [g for g in pages if g > self.page]
        if later or pages:
            self.goto((later or pages)[0])

    def _show_index_part(self, j):
        self.query = j
        self.expected = self.index.plist[j].count
        self._update_part_card()
        self.start_search()

    def _update_part_card(self):
        """Name, element ID and the "I'm missing" control for the picked part."""
        if not hasattr(self, "missing_row"):
            return
        if self.query is None or not self.index or self.template is None:
            self.missing_row.pack_forget()
            return
        pe = self.index.plist[self.query]
        name = self.name_of(pe.element_id)
        self.part_label.config(text=name or f"Part {pe.element_id}")
        self.part_sub.config(text=f"Element {pe.element_id} · {pe.count}× in the parts list")
        self._setting_missing = True
        self.missing_spin.config(to=pe.count)
        self.missing_var.set(str(self.set_state.missing.get(pe.element_id, 0) if self.set_state else 0))
        self._setting_missing = False
        self.missing_of.config(text=f"of {pe.count}")
        self.missing_row.pack(fill="x", padx=12, pady=(0, 10), after=self.part_sub)
        self.part_sub.pack_configure(pady=(0, 6))

    def _missing_changed(self):
        if getattr(self, "_setting_missing", False) or self.query is None or not self.set_state:
            return
        pe = self.index.plist[self.query]
        try:
            n = max(0, min(int(self.missing_var.get() or 0), pe.count))
        except ValueError:
            n = self.set_state.missing.get(pe.element_id, 0)
        self.missing_var.set(str(n))
        if n == self.set_state.missing.get(pe.element_id, 0):
            return
        if n:
            self.set_state.missing[pe.element_id] = n
        else:
            self.set_state.missing.pop(pe.element_id, None)
        self.library.save()
        self._missing_updated(self.query)

    def _missing_updated(self, j=None):
        """The missing list changed: update the grid, the summary and an open missing list."""
        if self.parts_grid.tiles:
            self.parts_grid.refresh(j)
        if self.query is not None and self.index and self.colour_var.get():
            keep = self.page
            self._index_search()
            self.goto(keep) if self.view_mode == "pages" else None
        self._update_part_card()
        if self.settings.step_mode and self.view_mode == "pages":
            self.render()
        if self._missing_dialog and self._missing_dialog.top.winfo_exists():
            self._missing_dialog.fill()

    def ask_missing(self):
        if not self.index or not self.set_state:
            messagebox.showinfo("Missing pieces", "Open a manual with a parts list first.")
            return
        if self._missing_dialog and self._missing_dialog.top.winfo_exists():
            self._missing_dialog.fill()
            self._missing_dialog.top.lift()
            return
        self._missing_dialog = MissingDialog(self)

    # ------------------------------------------------------------- bookmark
    def mark_progress(self):
        """Bookmark the page you're building (press again on it to remove it)."""
        if not self.pages or not self.set_state:
            return
        st = self.set_state
        st.progress_page = -1 if st.progress_page == self.page else self.page
        self.library.save()
        self._update_bookmark()
        if self.parts_grid.tiles:
            self.parts_grid.refresh()
            self.parts_grid.relayout()
        if self.query is not None and self.index and self.colour_var.get():
            self._index_search()

    def goto_bookmark(self):
        if self.set_state and self.set_state.progress_page >= 0:
            self.goto(self.set_state.progress_page)

    def _update_bookmark(self):
        st = self.set_state
        here = bool(st and st.progress_page == self.page and self.pages)
        self.flag_btn.config(style="Accent.TButton" if here else "TButton",
                             text=self._ic("flag", "Building here" if here else "Bookmark"))
        if st and st.progress_page >= 0 and not here:
            step = self.step_name(st.progress_page)
            where = f"{step[0].lower() + step[1:]}" if step else self.page_name(st.progress_page).lower()
            self.bm_label.config(text=f"Bookmark: {where}{self._progress_text()}")
        elif here:
            step = self.step_name(self.page)
            self.bm_label.config(text=(step + self._progress_text()).removeprefix(" · "))
        else:
            self.bm_label.config(text="")

    def step_name(self, g) -> str:
        """"Step 28" or "Steps 183–186" for a page, "" if it has no step number."""
        ns = self.index.step_numbers.get(self.pages[g], []) if self.index and g < len(self.pages) else []
        if not ns or max(ns) - min(ns) + 1 != len(ns):
            return ""
        return f"Step {ns[0]}" if len(ns) == 1 else f"Steps {min(ns)}–{max(ns)}"

    def _progress_text(self) -> str:
        """" · 34% built": the share of all pieces that come before the bookmark."""
        st = self.set_state
        if not self.index or not self.index.steps or st.progress_page < 0:
            return ""
        now = self._model_at(st.progress_page)
        steps = [e for e in self.index.steps if self.index.model_of(e.book, e.page) == now]
        done = sum(e.count for e in steps if self._g_of.get((e.book, e.page), 0) < st.progress_page)
        percent = int(100 * done / max(1, sum(e.count for e in steps)))
        if percent != st.progress_percent:
            st.progress_percent = percent
            self.library.save()
        return f" · {percent}% of model {now + 1}" if self.index.models else f" · {percent}% built"

    # ---------------------------------------------------------------- sets
    def _save_set_state(self):
        if self.set_state:
            self.library.save()

    def close_manual(self):
        """Back to the start screen."""
        if not self.pages:
            return
        self.stop_search()
        if self._index_state:
            self._index_state["cancel"] = True
        self._index_gen += 1
        self._save_set_state()
        self.books, self.pages, self.page = [], [], 0
        self.set_state, self.index, self._uses, self._g_of = None, None, {}, {}
        self.where = None
        self.query = self.template = self.expected = None
        self._parts_pages = None
        self.results.clear()
        self._refresh_results()
        self._clear_preview()
        self._set_summary(text="Open a manual to start.")
        self.index_bar.pack_forget()
        self._set_index_msg("")
        self.file_label.config(text="No manual open")
        self.page_total.config(text="/ –")
        self.page_var.set("")
        self.book_label.config(text="")
        self.parts_grid.set_message("Open a manual to see all of its parts.")
        self.settings.last_files = []
        self.settings.save()
        self.set_view("pages")
        self._update_bookmark()
        self.render()

    # ---------------------------------------------------------- start screen
    def _clear_empty(self):
        for w in self._empty_widgets:
            w.destroy()
        self._empty_widgets = []

    def _cover(self, s):
        key = (s.key, C.DARK)
        if key not in self._cover_imgs:
            try:
                im = Image.open(self.library.cover_path(s)).convert("RGB")
                im.thumbnail((150, 150), Image.LANCZOS)
                self._cover_imgs[key] = ImageTk.PhotoImage(im)
            except Exception:
                self._cover_imgs[key] = ImageTk.PhotoImage(icon.icon_image(96))
        return self._cover_imgs[key]

    def _render_empty(self):
        if self.settings.step_mode:
            self.step_strip.show([], "Open a manual to see the parts of each page here.")
        c = self.canvas
        c.delete("all")
        self._clear_empty()
        w, h = max(c.winfo_width(), 400), max(c.winfo_height(), 300)
        recent = self.library.recent(8)
        fit = max(1, (w - 40) // 186)
        recent = recent[:fit]
        if recent:
            top = max(24, h // 2 - 280)
            logo, ty = 96, top + 48
        else:
            top = h // 2 - 154
            logo, ty = 128, h // 2 - 90
        self._empty_logo = ImageTk.PhotoImage(icon.icon_image(logo))
        c.create_image(w // 2, ty, image=self._empty_logo)
        y = ty + logo // 2 + 31
        c.create_text(w // 2, y, text="Open a LEGO instruction manual", font=self.fonts["title"], fill=C.TEXT)
        c.create_text(w // 2, y + 33, fill=C.MUTED, font=self.fonts["body"], justify="center",
                      text="A PDF from lego.com. For a set with several books, select all of them.")
        row = ttk.Frame(c)
        ttk.Button(row, text=self._ic("open", "Open manual…"), style="Accent.TButton",
                   command=self.ask_open).pack(side="left")
        ttk.Button(row, text=self._ic("download", "Download by set number…"),
                   command=self.ask_download).pack(side="left", padx=(10, 0))
        c.create_window(w // 2, y + 80, window=row)
        self._empty_widgets.append(row)
        if recent:
            c.create_text(w // 2, y + 140, text="Recent sets", font=self.fonts["section"], fill=C.TEXT)
            cards = tk.Frame(c, bg=C.VIEW_BG)
            for s in recent:
                self._recent_card(cards, s).pack(side="left", padx=8, anchor="n")
            c.create_window(w // 2, y + 160, window=cards, anchor="n")
            self._empty_widgets.append(cards)
        c.configure(scrollregion=(0, 0, w, h))

    def _recent_card(self, parent, s):
        F = self.fonts
        card = tk.Frame(parent, bg=C.CARD, highlightthickness=1, highlightbackground=C.BORDER,
                        cursor="hand2", width=170, height=250)
        card.pack_propagate(False)
        img = tk.Label(card, image=self._cover(s), bg=C.CARD, height=150)
        img.pack(fill="x", padx=8, pady=(10, 6))
        t = tk.Label(card, text=s.title, bg=C.CARD, fg=C.TEXT, font=F["semibold"], anchor="w")
        t.pack(fill="x", padx=10)
        books = f"{s.books} books · " if s.books > 1 else ""
        sub = tk.Label(card, text=f"{books}{s.pages} pages", bg=C.CARD, fg=C.MUTED, font=F["small"], anchor="w")
        sub.pack(fill="x", padx=10)
        extra = []
        if s.progress_page >= 0:
            extra.append(f"{s.progress_percent}% built" if s.progress_percent >= 0
                         else f"Bookmark p. {s.progress_page + 1}")
        n = sum(s.missing.values())
        if n:
            extra.append(f"{n} missing")
        ex = tk.Label(card, text=" · ".join(extra), bg=C.CARD, fg=C.ACCENT, font=F["small"], anchor="w")
        ex.pack(fill="x", padx=10)
        ws = (card, img, t, sub, ex)
        menu = tk.Menu(card, tearoff=False)
        menu.add_command(label="Open", command=lambda: self.open_pdfs(s.paths))
        menu.add_command(label="Remove from recent sets", command=lambda: (self.library.forget(s.key), self.render()))
        for wdg in ws:
            wdg.bind("<Button-1>", lambda e: self.open_pdfs(s.paths))
            wdg.bind("<Button-3>", lambda e: menu.tk_popup(e.x_root, e.y_root))
            wdg.bind("<Enter>", lambda e: [x.config(bg=C.HOVER_BG) for x in ws])
            wdg.bind("<Leave>", lambda e: [x.config(bg=C.CARD) for x in ws])
        return card

    def render(self):
        if not self.pages:
            self._render_empty()
            return
        self._clear_empty()
        if self._marking is not None and self._marking != self.page:
            self._end_mark()
        page = self.page_obj(self.page)
        margin = 24
        if self.zoom is None:
            cw = max(self.canvas.winfo_width(), 200) - 2 * margin
            ch = max(self.canvas.winfo_height(), 200) - 2 * margin
            z = min(cw / page.rect.width, ch / page.rect.height)
        else:
            z = self.zoom
        self.cur_zoom = z
        pix = page.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False, colorspace=pymupdf.csRGB)
        img = Image.frombytes("RGB", (pix.w, pix.h), pix.samples)
        r = self.results.get(self.page)
        if r:
            img = self._draw_hits(img, r.hits, z)
            img = self._draw_added(img, z)
        if self.settings.step_mode:
            img = self._draw_missing(img, z)
            self._update_step_strip()
        self._img = ImageTk.PhotoImage(img)
        c = self.canvas
        c.delete("all")
        # centre the page when it's smaller than the window
        self.ox = max(margin, (self.canvas.winfo_width() - pix.w) // 2)
        self.oy = max(margin, (self.canvas.winfo_height() - pix.h) // 2) if self.zoom is None else margin
        ox, oy = self.ox, self.oy
        c.create_rectangle(ox + 3, oy + 4, ox + pix.w + 3, oy + pix.h + 4, fill=C.SHADOW, outline="")
        c.create_image(ox, oy, anchor="nw", image=self._img)
        c.configure(scrollregion=(0, 0, pix.w + ox + margin, pix.h + oy + margin))
        self.page_var.set(str(self.page + 1))
        self.book_label.config(text=self.page_name(self.page) if len(self.books) > 1 else "")
        self._update_bookmark()

        t = self.template
        b, local = self.pages[self.page]
        if t and t.source_doc == self.books[b][0] and t.source_page == local and t.source_rect:
            x0, y0, x1, y1 = t.source_rect
            c.create_rectangle(ox + x0 * z, oy + y0 * z, ox + x1 * z, oy + y1 * z,
                               outline=C.ACCENT, width=2, dash=(6, 3))
        # keep the result list in step with the page shown
        self.results_list.select(self.page if self.page in self.result_pages else None)

    # ------------------------------------------------- where it was added
    def _added_boxes(self) -> list:
        return [box for box, _, _ in self._spots()]

    def _spots(self) -> list:
        """Where the picked part went on the model, on the page shown:
        [(box in PDF points, parts-box entry, marked by hand)].

        Own marks replace the estimate piece by piece: with 2 pieces and 1 mark, the
        estimate farthest from the mark stays."""
        if not self.index or self.query is None:
            return []
        est, unsure, out = self._estimates() or {}, self._maybe_boxes(), []
        marks = self.set_state.marks if self.set_state else {}
        centre = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        for e in self._query_entries.get(self.page, []):
            m = marks.get(self.index.key_of(e), {})
            here, boxes = m.get("here", []), est.get(id(e), []) + unsure.get(id(e), [])
            boxes = [b for b in boxes if not any(np.abs(np.subtract(b, w)).max() < 1 for w in m.get("wrong", []))]
            if here:
                away = lambda b: min(np.linalg.norm(centre(b) - centre(h)) for h in here)
                apart = [b for b in boxes if not any(b[0] < h[2] and h[0] < b[2] and b[1] < h[3] and h[1] < b[3]
                                                     for h in here)]
                boxes = sorted(apart, key=away, reverse=True)[:max(0, e.count // e.times - len(here))]
            out += [(tuple(b), e, True) for b in here] + [(tuple(b), e, False) for b in boxes]
        return out

    def _maybe_boxes(self) -> dict:
        """{id(entry): [boxes]} the app isn't sure about, for the page shown."""
        w = getattr(self, "where", None)
        if not (w and self.settings.show_added and self.settings.show_maybe):
            return {}
        return w.maybe.get(self.pages[self.page], {}) if self.pages[self.page] in w.cache else {}

    def _estimates(self):
        """{id(entry): [boxes]} for the page shown, or None while it's still being
        worked out (in the background)."""
        w = getattr(self, "where", None)
        ents = self._query_entries.get(self.page)
        if not (self.settings.show_added and w and ents):
            return {}
        key = self.pages[self.page]
        if key not in w.cache:
            if getattr(self, "_added_busy", None) != key:
                self._added_busy = key
                threading.Thread(target=w.page, args=key, daemon=True).start()
                self.root.after(40, lambda: self._poll_added(key))
            return None
        self._look_ahead(w)
        return w.cache[key]

    def _look_ahead(self, w):
        """Have the boxes ready for the pages that come next with the picked piece: the
        two after this one and the one before."""
        now = (self.query, self.page)
        if getattr(self, "_ahead_for", None) == (w, now):
            return                              # drawn again, e.g. zoomed
        self._ahead_for = (w, now)
        pages = sorted(self._query_entries)
        later, before = [g for g in pages if g > self.page], [g for g in pages if g < self.page]
        w.look_ahead([self.pages[g] for g in later[:2] + before[-1:]])

    def _poll_added(self, key):
        w = getattr(self, "where", None)
        if not w or getattr(self, "_added_busy", None) != key:
            return
        if key not in w.cache:
            self.root.after(40, lambda: self._poll_added(key))
            return
        self._added_busy = None
        if self.pages and self.pages[self.page] == key:
            if w.cache[key] or w.maybe[key]:
                self.render()
            else:
                self._look_ahead(w)

    def _draw_added(self, img: Image.Image, z: float) -> Image.Image:
        spots = self._spots()
        if not spots:
            return img
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        unsure = self._maybe_boxes()
        for (x0, y0, x1, y1), e, mine in spots:
            maybe = not mine and (x0, y0, x1, y1) in unsure.get(id(e), [])
            col = (*(C.MAYBE if maybe else C.HIT), 255)
            p = 4
            bx = (x0 * z - p, y0 * z - p, x1 * z + p, y1 * z + p)
            if not maybe:
                d.rectangle(bx, fill=(*C.HIT, 30))
            if mine:
                d.rectangle(bx, outline=col, width=3)
            elif maybe:                 # thinner, not filled, in the colour of unsure matches
                _dashed_rect(d, bx, col, width=2, dash=5, gap=5)
            else:
                _dashed_rect(d, bx, col, width=3)
            label = "added here (your mark)" if mine else "maybe here" if maybe else "added here"
            tw = d.textlength(label, font=self._small_font)
            lx, ly = bx[0], bx[3] + 2
            d.rounded_rectangle((lx, ly, lx + tw + 10, ly + 17), radius=6, fill=col)
            d.text((lx + 5, ly + 1), label, font=self._small_font, fill=(255, 255, 255, 255))
        return Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")

    def _draw_hits(self, img: Image.Image, hits, z: float) -> Image.Image:
        """Rounded, see-through highlight + count badge for every match."""
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        for h in hits:
            col = C.MAYBE if h.maybe else C.HIT
            p = 5
            box = (h.x * z - p, h.y * z - p, (h.x + h.w) * z + p, (h.y + h.h) * z + p)
            d.rounded_rectangle(box, radius=8, fill=(*col, 38), outline=(*col, 255), width=3)
            label = "maybe" if h.maybe else (f"{h.count}×" if h.count else "")
            if h.times > 1 and not h.maybe:         # the manual prints the pieces for one
                label = f"{h.count // h.times}×, built {h.times} times"
            if label:
                tw = d.textlength(label, font=self._hit_font)
                bx0, by1 = box[2] - tw - 14, max(box[1] + 1, 22)
                bx0 = min(max(bx0, box[0]), max(0, img.width - tw - 14))
                d.rounded_rectangle((bx0, by1 - 22, bx0 + tw + 14, by1), radius=8, fill=(*col, 255))
                d.text((bx0 + 7, by1 - 20), label, font=self._hit_font, fill=(255, 255, 255, 255))
        return Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")

    # ---------------------------------------------------------- selection
    def _drag_start(self, e):
        if not self.pages:
            return
        x, y = self.canvas.canvasx(e.x), self.canvas.canvasy(e.y)
        self._drag = (x, y, self.canvas.create_rectangle(x, y, x, y, outline=C.ACCENT, width=2, dash=(6, 3)))

    def _drag_move(self, e):
        if self._drag:
            x0, y0, rid = self._drag
            self.canvas.coords(rid, x0, y0, self.canvas.canvasx(e.x), self.canvas.canvasy(e.y))

    def _drag_end(self, e):
        if not self._drag:
            return
        x0, y0, rid = self._drag
        self._drag = None
        x1, y1 = self.canvas.canvasx(e.x), self.canvas.canvasy(e.y)
        if abs(x1 - x0) < 8 or abs(y1 - y0) < 8:
            self.canvas.delete(rid)
            return
        z = self.cur_zoom
        pr = self.page_obj(self.page).rect
        ox, oy = self.ox, self.oy
        rect = (max(min(x0, x1) - ox, 0) / z, max(min(y0, y1) - oy, 0) / z,
                min(max(x0, x1) - ox, pr.width * z) / z, min(max(y0, y1) - oy, pr.height * z) / z)
        if self._marking == self.page:
            self._end_mark()
            self._change_mark(self._entry_for_spot(rect), here=rect)
            return
        try:
            b, local = self.pages[self.page]
            path, doc = self.books[b]
            self.template = finder.template_from_pdf(doc, local, rect, doc_id=path)
        except Exception as ex:
            self.status.config(text=f"Couldn't use that selection: {ex}")
            self.canvas.delete(rid)
            return
        self._show_preview()
        self.render()
        self._resolve_selection(rect)

    def _resolve_selection(self, rect):
        """Work out which part was picked. With the manual index, show its pages at once."""
        self.query = None
        t = self.template
        b = next((k for k, (p, _) in enumerate(self.books) if p == t.source_doc), None)
        local = t.source_page
        if self.index and b is not None:
            hit = self.index.entry_at(b, local, rect)
            if hit:
                self.query = self.index.part_for(*hit)
        if self.query is not None:
            self._show_index_part(self.query)
            return
        self._update_part_card()
        self.expected = self._parts_list_qty(self.books[b][1][local], rect) if b is not None else None
        self.part_label.config(text="Picked from the page")
        self.part_sub.config(text=f"{self.expected}× in the parts list" if self.expected else
                             "Press \"Find part\" to search every page")
        self.results.clear()
        self._refresh_results()
        self._show_opts(True)
        self._set_summary(text="Press \"Find part\" below to search every page for this picture.")

    @staticmethod
    def _parts_list_qty(page, rect):
        """If the selection is on a parts list page, read its "Nx" quantity label."""
        words = page_text.known(page)
        if sum(1 for w in words if re.fullmatch(r"\d{6,7}", w[4])) < 10:
            return None          # not a parts list page (no element IDs)
        x0, y0, x1, y1 = rect
        best = None
        for w in words:
            m = finder.COUNT_RE.match(w[4])
            if m and x0 - 10 <= w[0] <= x1 and y0 <= w[1] <= y1 + 20:
                d = abs(w[1] - y1) + 0.3 * abs(w[0] - x0)
                if best is None or d < best[0]:
                    best = (d, int(m.group(1)))
        return best[1] if best else None

    def _clear_preview(self):
        self.missing_row.pack_forget()
        self.preview.config(image="", height=5,
                            text="Drag a box around a part on the page.\n"
                                 "The parts list (button above the page) works best.")
        self.part_label.config(text="")
        self.part_sub.config(text="")

    def _show_preview(self):
        t = self.template
        rgb = cv2.cvtColor(t.image, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        s = min(300 / img.width, 90 / img.height, 3.0)
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)
        self._preview_img = ImageTk.PhotoImage(img)
        self.preview.config(image=self._preview_img, text="", height=96)

    # -------------------------------------------------------------- search
    def start_search(self):
        if not self.pages:
            messagebox.showinfo("No manual", "Open a manual first.")
            return
        if not self.template:
            messagebox.showinfo("No part", "Drag a box around a part on the page first.")
            return
        if self.query is not None and self.index and self.colour_var.get():
            self._index_search()
            return
        self.stop_search()
        self.results.clear()
        self._refresh_results()
        n_pages = len(self.pages)
        n_workers = max(1, min(self.settings.worker_count, n_pages))
        self.q = mp.Queue()
        items = [(g, b, i) for g, (b, i) in enumerate(self.pages)]
        paths = [p for p, _ in self.books]
        self.procs = []
        for k in range(n_workers):
            p = mp.Process(target=_search_worker, daemon=True,
                           args=(paths, items[k::n_workers], self.template,
                                 float(self.thr_var.get()), bool(self.colour_var.get()), self.q))
            p.start()
            self.procs.append(p)
        self._done_workers = 0
        self._ticks = 0
        self._errors = []
        self.progress.pack(fill="x", pady=(4, 2), before=self.status)
        self.progress.config(maximum=n_pages, value=0)
        self.find_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self._set_summary(text="Searching every page…")
        self.root.after(60, self._poll)

    def _index_search(self):
        """Pages of the picked part, straight from the manual index."""
        self.stop_search()
        self.results.clear()
        idx, j = self.index, self.query
        g_of = {bl: g for g, bl in enumerate(self.pages)}
        self._query_entries = {}
        for e, sure in idx.uses(j):
            g = g_of.get((e.book, e.page))
            if g is None:
                continue
            if sure:
                self._query_entries.setdefault(g, []).append(e)
            x0, y0, x1, y1 = e.box
            hit = finder.Hit(x0, y0, x1 - x0, y1 - y0, 1.0, count=e.count, maybe=not sure, times=e.times)
            self.results.setdefault(g, finder.PageResult(g)).hits.append(hit)
        self._refresh_results()
        pe = idx.plist[j]
        found = [e for lst in self._query_entries.values() for e in lst]
        sure = idx.pieces(found)
        maybe = sum(h.count for r in self.results.values() for h in r.hits if h.maybe)
        pages = sum(1 for r in self.results.values() if any(not h.maybe for h in r.hits))
        if sure == pe.count:
            text = f"All pieces found, on {pages} page{'s' if pages != 1 else ''}."
        elif sure > pe.count:
            text = ("That's more than the parts list says, so some may be look-alikes. "
                    "Right-click a wrong one to correct it.")
        elif sure == 0 and "Separator" in self.name_of(pe.element_id):
            text = "This is a tool for taking bricks apart. No step uses it."
        elif sure == 0 and MINIFIG_RE.search(self.name_of(pe.element_id)):
            text = ("This is a minifigure part or accessory. Manuals usually show minifigures already built, "
                    "without a parts box, so it can't be found in the steps.")
        else:
            text = "Some pieces weren't recognised; they may be drawn from another angle."
        times = sorted({h.times for r in self.results.values() for h in r.hits if h.times > 1 and not h.maybe})
        if times:
            text += (f" Some are in a part of the model that you build {' or '.join(map(str, times))} times; "
                     "they're counted for all of them.")
        if idx.models:
            *most, last = [f"{n} in model {m}" for m, n in enumerate(idx.model_counts(found), 1)]
            text += (f" This set builds {len(idx.models)} models from the same pieces: "
                     f"{', '.join(most)} and {last}. The one that needs the most counts.")
        if maybe:
            text += f" {maybe} possible match{'es are' if maybe != 1 else ' is'} marked \"maybe\": right-click them to say which part it is."
        info = self.part_info(j)
        if info["todo"] is not None:
            text += (f" {info['todo']} still to come from your bookmark." if info["todo"]
                     else " All of them come before your bookmark.")
        if info["missing"]:
            text += f" You're missing {info['missing']}."
        self._set_summary(sure, pe.count, maybe, text)
        self.render()

    def _poll(self):
        if not self.procs:
            return
        changed = False
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "hit":
                    self.results[data.page] = data
                    changed = True
                elif kind == "tick":
                    self._ticks += 1
                elif kind == "error":
                    self._errors.append(data)
                elif kind == "done":
                    self._done_workers += 1
        except queue.Empty:
            pass
        self.progress.config(value=self._ticks)
        if changed:
            self._refresh_results()
            if self.page in self.results:
                self.render()
        if self._done_workers >= len(self.procs):
            self._finish()
        else:
            pieces = sum(r.pieces for r in self.results.values())
            self._set_summary(pieces, self.expected,
                              text=f"Searching… page {self._ticks} of {len(self.pages)}")
            self.root.after(60, self._poll)

    def _finish(self, stopped=False):
        for p in self.procs:
            if p.is_alive():
                p.terminate()
        self.procs = []
        self.progress.pack_forget()
        self.find_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        n = len(self.results)
        pieces = sum(r.pieces for r in self.results.values())
        exp = self.expected
        if getattr(self, "_errors", None):
            self._set_summary(text="Search failed: " + self._errors[0])
        elif stopped:
            self._set_summary(pieces, exp, text=f"Stopped. Found on {n} page(s) so far.")
        elif n == 0:
            self._set_summary(0, exp, text="Not found. Try a lower strictness, or turn off "
                                           "\"Same colour only\".")
        elif exp:
            verdict = ("All pieces found." if pieces == exp else
                       "Some are missing: try a lower strictness." if pieces < exp else
                       "More than the parts list says: try a higher strictness.")
            self._set_summary(pieces, exp, text=f"{verdict} On {n} page(s).")
        else:
            self._set_summary(pieces, text=f"On {n} page(s). Click a page to see it.")

    def stop_search(self):
        if self.procs:
            self._finish(stopped=True)

    # -------------------------------------------------------------- results
    def _thumb(self, g, hits):
        """Small picture of the piece found on page g (for the result list)."""
        h = next((x for x in hits if not x.maybe), hits[0])
        key = (g, round(h.x), round(h.y))
        if key not in self._thumbs:
            try:
                pad = 1
                clip = pymupdf.Rect(h.x - pad, h.y - pad, h.x + h.w + pad, h.y + h.h + pad)
                pix = self.page_obj(g).get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=clip, alpha=False,
                                                  colorspace=pymupdf.csRGB)
                im = Image.frombytes("RGB", (pix.w, pix.h), pix.samples)
                im.thumbnail((70, 50), Image.LANCZOS)
                canvas = Image.new("RGB", (70, 50), "white")
                canvas.paste(im, ((70 - im.width) // 2, (50 - im.height) // 2))
                self._thumbs[key] = ImageTk.PhotoImage(canvas)
            except Exception:
                self._thumbs[key] = None
        return self._thumbs[key]

    def _refresh_results(self):
        self.result_pages = sorted(self.results)
        rows = []
        for p in self.result_pages:
            r = self.results[p]
            sure = sum(h.count or 1 for h in r.hits if not h.maybe)
            maybe = sum(h.count or 1 for h in r.hits if h.maybe)
            parts = []
            if sure:
                parts.append(f"{sure} piece{'s' if sure != 1 else ''}")
            if maybe:
                parts.append(f"{maybe} maybe")
            rows.append(dict(key=p, thumb=self._thumb(p, r.hits), title=self.page_name(p),
                             sub=" · ".join(parts), maybe=not sure))
        self.results_list.set_rows(rows)
        n = len(rows)
        self.pages_count.config(text=f"{n}" if n else "")
        self.results_list.set_empty("Pages that use the part will show up here." if self.template is None
                                    else "No pages found.")

    def _on_result_select(self, p):
        if p != self.page:
            self.goto(p)

    # --------------------------------------------------------------- misc
    def _on_page_entry(self, _e):
        try:
            self.goto(int(self.page_var.get()) - 1)
        except ValueError:
            self.page_var.set(str(self.page + 1))
        self.canvas.focus_set()

    def _key_nav(self, e, d):
        if isinstance(e.widget, (tk.Entry, ttk.Entry)) or self.view_mode != "pages":
            return
        self.goto(self.page + d)

    def _on_wheel(self, e):
        if e.state & 0x0004:  # Ctrl + wheel = zoom
            self.set_zoom(1.15 if e.delta > 0 else 1 / 1.15)
            return
        top, bottom = self.canvas.yview()
        if top <= 0 and bottom >= 1:          # whole page visible: wheel flips pages
            self.goto(self.page + (-1 if e.delta > 0 else 1))
        else:
            self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units")

    def _on_close(self):
        self.stop_search()
        if self._index_state:
            self._index_state["cancel"] = True
        if self._fullscreen:
            self.root.attributes("-fullscreen", False)
        self.settings.geometry = "zoomed" if self.root.state() == "zoomed" else self.root.geometry()
        self.settings.save()
        self._save_set_state()
        self.root.destroy()


def selftest(out_path, pdfs):
    """Check a build works: theme, manual reading and picture search (both use
    worker processes). Writes a JSON report to out_path. Used after building the .exe."""
    import json
    import tempfile
    import time
    report = {"version": cfg.VERSION, "frozen": cfg.FROZEN, "data_dir": cfg.DATA_DIR}
    try:
        root = tk.Tk()
        if sv_ttk:
            sv_ttk.set_theme("dark")
        report["theme"] = ttk.Style().theme_use()
        root.destroy()
        t = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            idx = manual_index.load_or_build(pdfs, tmp, workers=4)
        report["index"] = {"entries": len(idx.steps), "parts": len(idx.plist), "seconds": round(time.time() - t, 1)}
        t = time.time()
        wa = where_added.WhereAdded(list(idx.paths), idx.steps, scales=getattr(idx, "scales", None))
        pages = sorted({(e.book, e.page) for e in idx.steps})[:15]
        report["where_added"] = {"pages": len(pages), "pieces_placed": sum(len(wa.page(*bp)) for bp in pages),
                                 "maybe": sum(len(wa.maybe[bp]) for bp in pages),
                                 "image_network": bool(wa._net),
                                 "seconds": round(time.time() - t, 1)}
        j = next((k for k, pe in enumerate(idx.plist) if idx.uses(k)), None)
        if j is not None:
            pe = idx.plist[j]
            doc = pymupdf.open(pdfs[pe.book])
            tpl = finder.template_from_pdf(doc, pe.page, pe.box, doc_id=pdfs[pe.book])
            q = mp.Queue()
            items = [(i, 0, i) for i in range(min(pymupdf.open(pdfs[0]).page_count, 12))]
            t = time.time()
            p = mp.Process(target=_search_worker, args=([pdfs[0]], items, tpl, 0.9, True, q), daemon=True)
            p.start()
            hits = ticks = 0
            while True:
                kind, data = q.get(timeout=120)
                hits += kind == "hit"
                ticks += kind == "tick"
                if kind == "error":
                    report["search_error"] = data
                if kind == "done":
                    break
            p.join(10)
            report["picture_search"] = {"pages": ticks, "pages_with_hits": hits, "seconds": round(time.time() - t, 1)}
        report["ok"] = True
    except Exception as e:
        import traceback
        report["ok"] = False
        report["error"] = traceback.format_exc()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def main():
    mp.freeze_support()
    if len(sys.argv) >= 3 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2], sys.argv[3:])
        return
    if sys.platform == "win32":
        try:  # crisp rendering on high-DPI screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(cfg.APP_ID)
        except Exception:
            pass
    root = tk.Tk()
    App(root, sys.argv[1:] or None)
    root.mainloop()


if __name__ == "__main__":
    main()
