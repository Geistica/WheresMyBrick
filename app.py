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
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk

import cv2
import pymupdf
from PIL import Image, ImageDraw, ImageFont, ImageTk

import finder
import lego_download
import manual_index

try:
    import sv_ttk
except ImportError:          # the app still works with the plain Tk theme
    sv_ttk = None

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
MANUALS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Manuals")

# ---------------------------------------------------------------- look & feel
TEXT = "#1b1b1b"
MUTED = "#616161"
BORDER = "#e3e3e3"
ACCENT = "#005fb8"
SEL_BG = "#dbe8f6"
HOVER_BG = "#eef1f5"
VIEW_BG = "#e6e8eb"
SHADOW = "#c9cdd2"
HIT = (255, 106, 0)          # orange
MAYBE = (222, 168, 0)        # amber
GOOD = "#0f7b0f"
WARN = "#9d5d00"
LEGO_YELLOW = (255, 205, 3)

ICONS = {  # Segoe Fluent Icons / MDL2 code points
    "open": "\uE8E5", "add": "\uE710", "prev": "\uE76B", "next": "\uE76C",
    "list": "\uE8FD", "zoom_in": "\uE8A3", "zoom_out": "\uE71F", "fit": "\uE9A6",
    "search": "\uE721", "stop": "\uE71A", "download": "\uE896",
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


def brick_image(size: int) -> Image.Image:
    """A small yellow 2x2 LEGO brick, used as logo and window icon."""
    s = 4                                     # draw big, scale down for smooth edges
    W = size * s
    im = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    dark = (200, 150, 0)
    d.rounded_rectangle((W * .08, W * .30, W * .92, W * .92), radius=W * .10, fill=LEGO_YELLOW, outline=dark, width=s * 2)
    for cx in (W * .32, W * .68):
        d.rounded_rectangle((cx - W * .14, W * .10, cx + W * .14, W * .36), radius=W * .06,
                            fill=LEGO_YELLOW, outline=dark, width=s * 2)
    return im.resize((size, size), Image.LANCZOS)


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
        self.empty = tk.Label(self.inner, text="", bg=bg, fg=MUTED, font=fonts["small"],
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
                          highlightbackground=BORDER)
            if r.get("thumb"):
                th.config(image=r["thumb"])
            th.pack(side="left", padx=(4, 10), pady=5)
            txt = tk.Frame(f, bg=self.bg)
            txt.pack(side="left", fill="x", expand=True)
            t1 = tk.Label(txt, text=r["title"], bg=self.bg, fg=TEXT, font=self.fonts["semibold"], anchor="w")
            t1.pack(fill="x")
            t2 = tk.Label(txt, text=r["sub"], bg=self.bg, fg=WARN if r.get("maybe") else MUTED,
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
        bg = SEL_BG if key == self.selected else (HOVER_BG if hover else self.bg)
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
        self.msg.config(text=f"Looking up set {num} on lego.com…", foreground=MUTED)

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
            self.msg.config(text=err, foreground=WARN)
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
                             highlightbackground=BORDER)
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
        folder = os.path.join(MANUALS_DIR, info.set_no)
        have = sum(os.path.exists(os.path.join(folder, b.filename)) for b in info.booklets)
        note = " Already downloaded ones are just opened." if have else ""
        extra = " Other models and extra booklets are unticked." if any(b.extra for b in info.booklets) else ""
        self.msg.config(text=f"Saved to Manuals\\{info.set_no}.{note}{extra}", foreground=MUTED)
        self.go_btn.config(state="normal")
        self.go_btn.focus_set()

    def download(self):
        if not self.info:
            return
        chosen = [b for b, v in zip(self.info.booklets, self.vars) if v.get()]
        if not chosen:
            self.msg.config(text="Tick at least one booklet.", foreground=WARN)
            return
        folder = os.path.join(MANUALS_DIR, self.info.set_no)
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
            self.msg.config(text=st.get("label", "") + mb, foreground=MUTED)

        self._run(fn, self._downloaded, tick)

    def _downloaded(self, paths, err):
        self.bar.pack_forget()
        self.look_btn.config(state="normal")
        if err:
            self.msg.config(text=err, foreground=WARN)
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

        root.title("Where's My Brick?")
        root.geometry("1400x900")
        root.minsize(1000, 640)
        if sv_ttk:
            sv_ttk.set_theme("light")
        self._icon = ImageTk.PhotoImage(brick_image(64))
        root.iconphoto(True, self._icon)
        self._build_ui()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        if paths:
            self.open_pdfs(paths)
        else:
            self.root.after(50, self.render)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        style = ttk.Style()
        self.bg = style.lookup("TFrame", "background") or "#fafafa"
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
        style.configure("Muted.TLabel", font=F["small"], foreground=MUTED)
        style.configure("Big.TLabel", font=F["big"])
        style.configure("Icon.TButton", font=F["icon"], padding=(8, 5))
        style.configure("IconTool.Toolbutton", font=F["icon"], padding=(8, 5))

        # ---- header
        header = tk.Frame(self.root, bg="white")
        header.pack(side="top", fill="x")
        tk.Frame(self.root, bg=BORDER, height=1).pack(side="top", fill="x")
        self._logo = ImageTk.PhotoImage(brick_image(34))
        tk.Label(header, image=self._logo, bg="white").pack(side="left", padx=(16, 10), pady=10)
        titles = tk.Frame(header, bg="white")
        titles.pack(side="left")
        tk.Label(titles, text="Where's My Brick?", bg="white", fg=TEXT, font=F["title"]).pack(anchor="w")
        self.file_label = tk.Label(titles, text="No manual open", bg="white", fg=MUTED, font=F["small"])
        self.file_label.pack(anchor="w")
        hb = tk.Frame(header, bg="white")
        hb.pack(side="right", padx=16)
        ttk.Button(hb, text=self._ic("add", "Add PDF…"), command=self.ask_add).pack(side="right", padx=(8, 0))
        ttk.Button(hb, text=self._ic("download", "Download set…"), command=self.ask_download).pack(side="right", padx=(8, 0))
        ttk.Button(hb, text=self._ic("open", "Open manual…"), style="Accent.TButton",
                   command=self.ask_open).pack(side="right")

        # ---- status bar
        sbar = tk.Frame(self.root, bg=self.bg)
        sbar.pack(side="bottom", fill="x")
        tk.Frame(self.root, bg=BORDER, height=1).pack(side="bottom", fill="x")
        self.index_label = tk.Label(sbar, text="", bg=self.bg, fg=MUTED, font=F["small"])
        self.index_label.pack(side="left", padx=(14, 8), pady=4)
        self.index_bar = ttk.Progressbar(sbar, mode="determinate", length=160)
        tk.Label(sbar, text="Tip: drag a box around a part · ←/→ change page · Ctrl+wheel zooms",
                 bg=self.bg, fg=MUTED, font=F["small"]).pack(side="right", padx=14)

        body = tk.Frame(self.root, bg=self.bg)
        body.pack(fill="both", expand=True)

        # ---- side panel
        side_wrap = tk.Frame(body, bg=self.bg, width=360)
        side_wrap.pack(side="right", fill="y")
        side_wrap.pack_propagate(False)
        tk.Frame(body, bg=BORDER, width=1).pack(side="right", fill="y")
        side = ttk.Frame(side_wrap, padding=(16, 14, 16, 12))
        side.pack(fill="both", expand=True)

        ttk.Label(side, text="Selected part", style="Section.TLabel").pack(anchor="w")
        card = tk.Frame(side, bg="white", highlightthickness=1, highlightbackground=BORDER)
        card.pack(fill="x", pady=(6, 0))
        self.preview = tk.Label(card, bg="white", height=5, fg=MUTED, font=F["small"], justify="center",
                                text="Drag a box around a part on the page.\n"
                                     "The parts list (button above the page) works best.")
        self.preview.pack(fill="x", padx=10, pady=(10, 4), ipady=6)
        self.part_label = tk.Label(card, text="", bg="white", fg=TEXT, font=F["semibold"], anchor="w")
        self.part_label.pack(fill="x", padx=12)
        self.part_sub = tk.Label(card, text="", bg="white", fg=MUTED, font=F["small"], anchor="w")
        self.part_sub.pack(fill="x", padx=12, pady=(0, 10))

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
        self.opts_hdr = tk.Label(opts, text="", bg=self.bg, fg=TEXT, font=F["section"], anchor="w", cursor="hand2")
        self.opts_hdr.pack(fill="x")
        self.opts_hdr.bind("<Button-1>", lambda e: self._show_opts(not self._opts_open))
        self.opts_body = ttk.Frame(opts)
        opts = self.opts_body
        self.colour_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="Same colour only", variable=self.colour_var,
                        style="Switch.TCheckbutton" if sv_ttk else "TCheckbutton").pack(anchor="w", pady=(6, 2))
        self.thr_var = tk.DoubleVar(value=finder.DEFAULT_THRESHOLD)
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
        view = tk.Frame(body, bg=VIEW_BG)
        view.pack(side="left", fill="both", expand=True)
        tb = ttk.Frame(view, padding=(10, 6))
        tb.pack(side="top", fill="x")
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
        ttk.Button(tb, text=self._ic("zoom_in", "+"), style="Icon.TButton",
                   command=lambda: self.set_zoom(1.25)).pack(side="right")
        ttk.Button(tb, text=self._ic("fit", "Fit"), style="Icon.TButton",
                   command=lambda: self.set_zoom(None)).pack(side="right", padx=4)
        ttk.Button(tb, text=self._ic("zoom_out", "−"), style="Icon.TButton",
                   command=lambda: self.set_zoom(0.8)).pack(side="right")
        ttk.Button(tb, text=self._ic("list", "Parts list"), command=self.goto_parts_list).pack(side="right", padx=(0, 14))
        tk.Frame(view, bg=BORDER, height=1).pack(side="top", fill="x")

        cf = tk.Frame(view, bg=VIEW_BG)
        cf.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(cf, bg=VIEW_BG, highlightthickness=0, cursor="crosshair")
        vs = ttk.Scrollbar(cf, orient="vertical", command=self.canvas.yview)
        hs = ttk.Scrollbar(cf, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        vs.pack(side="right", fill="y")
        hs.pack(side="bottom", fill="x")
        self.canvas.pack(fill="both", expand=True)

        self.canvas.bind("<ButtonPress-1>", self._drag_start)
        self.canvas.bind("<B1-Motion>", self._drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._drag_end)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Configure>", lambda e: self.zoom is None and self.render())
        for key, d in (("<Left>", -1), ("<Right>", 1), ("<Prior>", -1), ("<Next>", 1)):
            self.root.bind(key, lambda e, d=d: self._key_nav(e, d))
        self._hit_font = _pil_font(13, bold=True)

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
        if len(label) <= 3 and name in ("prev", "next", "zoom_in", "zoom_out", "fit"):
            return ICONS[name]
        return f"{ICONS[name]}  {label}"

    THR_HINT = "Lower = finds more, including look-alikes. Higher = only near-exact matches."
    THR_HINT_INDEX = ("Not needed for this manual: parts are found via its parts list. "
                      "Used only when \"Same colour only\" is off.")

    def _update_thr_label(self):
        self.thr_label.config(text=f"{self.thr_var.get() * 100:.0f}%")

    def _set_summary(self, found=None, expected=None, maybe=0, text=""):
        """The big 'N of M' number, coloured by how well it adds up."""
        if found is None:
            self.big_num.config(text="–", foreground=TEXT)
            self.big_sub.config(text="")
        else:
            self.big_num.config(text=f"{found} of {expected}" if expected else f"{found}",
                                foreground=(GOOD if expected and found == expected else
                                            WARN if expected else TEXT))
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
        current = None
        if keep_part and self.pages:
            b, i = self.pages[self.page]
            current = (self.books[b][0], i)
        books.sort(key=lambda bk: (book_number(bk[1]) or 99, _natural_key(bk[0])))
        self.books = books
        self._parts_pages = None
        self.query = None
        self._thumbs.clear()
        self.pages = [(b, i) for b, (_, d) in enumerate(books) for i in range(d.page_count)]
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
        start = 0          # stay on the same page when adding a book
        if current:
            for g, (b, i) in enumerate(self.pages):
                if (self.books[b][0], i) == current:
                    start = g
        self.goto(start)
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
        workers = max(1, min(8, (os.cpu_count() or 2) - 1))

        def run():
            try:
                st["result"] = manual_index.load_or_build(
                    paths, CACHE_DIR, workers=workers, page_counts=counts,
                    progress=lambda d, n: st.update(done=d, total=n),
                    cancelled=lambda: st["cancel"])
            except Exception as e:
                st["error"] = repr(e)
            st["finished"] = True

        threading.Thread(target=run, daemon=True).start()
        self.index_label.config(text="Reading the manual…", fg=MUTED)
        self.index_bar.pack(side="left", pady=4)
        self.index_bar.config(value=0, maximum=100)
        self.root.after(150, lambda: self._poll_index(gen))

    def _poll_index(self, gen):
        if gen != self._index_gen:
            return
        st = self._index_state
        if not st["finished"]:
            pct = int(100 * st["done"] / max(st["total"], 1))
            self.index_label.config(text=f"Reading the manual (only needed once)… {pct}%")
            self.index_bar.config(value=pct)
            self.root.after(200, lambda: self._poll_index(gen))
            return
        self.index_bar.pack_forget()
        idx = st["result"]
        if st["error"] or idx is None:
            self.index_label.config(text="● Couldn't read the parts boxes; using picture search", fg=WARN)
        elif not idx.plist or not idx.steps:
            self.index_label.config(text="● No text parts list in this manual; using picture search", fg=WARN)
        else:
            self.index = idx
            self.thr_hint.config(text=self.THR_HINT_INDEX)
            self._show_opts(False)
            self.index_label.config(text=f"● Manual ready: {len(idx.steps)} parts-box entries "
                                         f"matched to {len(idx.plist)} parts", fg=GOOD)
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
                                 if sum(1 for w in self.page_obj(g).get_text("words")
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
        self.render()
        self.canvas.yview_moveto(0)
        self.canvas.xview_moveto(0)

    def set_zoom(self, factor):
        if not self.pages:
            return
        self.zoom = None if factor is None else max(0.3, min(self.cur_zoom * factor, 6.0))
        self.render()

    # -------------------------------------------------------------- drawing
    def _render_empty(self):
        c = self.canvas
        c.delete("all")
        w, h = max(c.winfo_width(), 400), max(c.winfo_height(), 300)
        self._empty_logo = ImageTk.PhotoImage(brick_image(96))
        c.create_image(w // 2, h // 2 - 90, image=self._empty_logo)
        c.create_text(w // 2, h // 2 + 5, text="Open a LEGO instruction manual",
                      font=self.fonts["title"], fill=TEXT)
        c.create_text(w // 2, h // 2 + 38, fill=MUTED, font=self.fonts["body"], justify="center",
                      text="A PDF from lego.com. For a set with several books, select all of them.")
        row = ttk.Frame(c)
        ttk.Button(row, text=self._ic("open", "Open manual…"), style="Accent.TButton",
                   command=self.ask_open).pack(side="left")
        ttk.Button(row, text=self._ic("download", "Download by set number…"),
                   command=self.ask_download).pack(side="left", padx=(10, 0))
        c.create_window(w // 2, h // 2 + 85, window=row)
        c.configure(scrollregion=(0, 0, w, h))

    def render(self):
        if not self.pages:
            self._render_empty()
            return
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
        self._img = ImageTk.PhotoImage(img)
        c = self.canvas
        c.delete("all")
        # centre the page when it's smaller than the window
        self.ox = max(margin, (self.canvas.winfo_width() - pix.w) // 2)
        self.oy = max(margin, (self.canvas.winfo_height() - pix.h) // 2) if self.zoom is None else margin
        ox, oy = self.ox, self.oy
        c.create_rectangle(ox + 3, oy + 4, ox + pix.w + 3, oy + pix.h + 4, fill=SHADOW, outline="")
        c.create_image(ox, oy, anchor="nw", image=self._img)
        c.configure(scrollregion=(0, 0, pix.w + ox + margin, pix.h + oy + margin))
        self.page_var.set(str(self.page + 1))
        self.book_label.config(text=self.page_name(self.page) if len(self.books) > 1 else "")

        t = self.template
        b, local = self.pages[self.page]
        if t and t.source_doc == self.books[b][0] and t.source_page == local and t.source_rect:
            x0, y0, x1, y1 = t.source_rect
            c.create_rectangle(ox + x0 * z, oy + y0 * z, ox + x1 * z, oy + y1 * z,
                               outline=ACCENT, width=2, dash=(6, 3))
        # keep the result list in step with the page shown
        self.results_list.select(self.page if self.page in self.result_pages else None)

    def _draw_hits(self, img: Image.Image, hits, z: float) -> Image.Image:
        """Rounded, see-through highlight + count badge for every match."""
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        for h in hits:
            col = MAYBE if h.maybe else HIT
            p = 5
            box = (h.x * z - p, h.y * z - p, (h.x + h.w) * z + p, (h.y + h.h) * z + p)
            d.rounded_rectangle(box, radius=8, fill=(*col, 38), outline=(*col, 255), width=3)
            label = "maybe" if h.maybe else (f"{h.count}×" if h.count else "")
            if label:
                tw = d.textlength(label, font=self._hit_font)
                bx0, by1 = box[2] - tw - 14, box[1] + 1
                bx0 = max(bx0, box[0])
                d.rounded_rectangle((bx0, by1 - 22, bx0 + tw + 14, by1), radius=8, fill=(*col, 255))
                d.text((bx0 + 7, by1 - 20), label, font=self._hit_font, fill=(255, 255, 255, 255))
        return Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")

    # ---------------------------------------------------------- selection
    def _drag_start(self, e):
        if not self.pages:
            return
        x, y = self.canvas.canvasx(e.x), self.canvas.canvasy(e.y)
        self._drag = (x, y, self.canvas.create_rectangle(x, y, x, y, outline=ACCENT, width=2, dash=(6, 3)))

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
            pe = self.index.plist[self.query]
            self.expected = pe.count
            self.part_label.config(text=f"Part {pe.element_id}")
            self.part_sub.config(text=f"{pe.count}× in the parts list")
            self.start_search()
            return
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
        words = page.get_text("words")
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
        n_workers = max(1, min(8, (os.cpu_count() or 2) - 1, n_pages))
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
        for e, sure in idx.uses(j):
            g = g_of.get((e.book, e.page))
            if g is None:
                continue
            x0, y0, x1, y1 = e.box
            hit = finder.Hit(x0, y0, x1 - x0, y1 - y0, 1.0, count=e.count, maybe=not sure)
            self.results.setdefault(g, finder.PageResult(g)).hits.append(hit)
        self._refresh_results()
        pe = idx.plist[j]
        sure = sum(h.count for r in self.results.values() for h in r.hits if not h.maybe)
        maybe = sum(h.count for r in self.results.values() for h in r.hits if h.maybe)
        pages = sum(1 for r in self.results.values() if any(not h.maybe for h in r.hits))
        if sure == pe.count:
            text = f"All pieces found, on {pages} page{'s' if pages != 1 else ''}."
        elif sure > pe.count:
            text = "That's more than the parts list says, so some may be look-alikes."
        else:
            text = "Some pieces weren't recognised; they may be drawn from another angle."
        if maybe:
            text += f" {maybe} possible match{'es are' if maybe != 1 else ' is'} marked \"maybe\": check those yourself."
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
        if isinstance(e.widget, (tk.Entry, ttk.Entry)):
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
        self.root.destroy()


def main():
    mp.freeze_support()
    if sys.platform == "win32":
        try:  # crisp rendering on high-DPI screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("wheresmybrick")
        except Exception:
            pass
    root = tk.Tk()
    App(root, sys.argv[1:] or None)
    root.mainloop()


if __name__ == "__main__":
    main()
