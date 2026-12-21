<img src="docs/icon.png" width="96" align="right" alt="">

# Where's My Brick?

**Find every page of a LEGO® instruction manual that uses a certain piece.**

Building and can't remember where that one black 1x2 plate goes? Or sorting a
used set and want to know which steps need a piece you're missing? Open the
manual, drag a box around the piece in the parts list, and *Where's My Brick?*
lists every page that uses it, with the piece highlighted.

![Where's My Brick? showing all 19 black 1x2 plates of set 9515](docs/screenshot.png)

- Works with LEGO's own instruction PDFs, including sets with several books
- Downloads a set's manuals from lego.com by set number
- Shows "19 of 19 pieces found" by checking against the manual's parts list
- Tells apart similar colours (light vs dark gray, red vs dark red)
- Runs offline on your PC once the manual is downloaded
- Light and dark theme, and a single `.exe` that needs no Python

## Start

### The .exe (no Python needed)

Run **`WheresMyBrick.exe`**. Windows may warn about an unknown app the first
time ("Windows protected your PC" → **More info** → **Run anyway**), because
the exe isn't code-signed.

As the exe, the app keeps its settings and cache in
`%LOCALAPPDATA%\WheresMyBrick`, and downloaded manuals in
`Documents\Where's My Brick` (changeable in Settings). Put an empty file named
`portable.txt` next to the exe to keep everything next to it instead, e.g. on
a USB stick.

To build the exe yourself:

```
.venv\Scripts\python -m pip install pyinstaller
.venv\Scripts\python build_exe.py
```

The result is `dist\WheresMyBrick.exe` (about 140 MB, because it carries
Python, OpenCV and the PDF library).

### From source

Needs Windows and [Python](https://www.python.org/downloads/) 3.10 or newer.

1. Download this repository (**Code → Download ZIP**) and unzip it, or
   `git clone https://github.com/Geistica/WheresMyBrick`.
2. Double-click **`Where's My Brick.bat`**. The first start installs what it
   needs into a `.venv` folder (a minute or two).

You can also drag one or more manual PDFs onto the `.bat` file.
On macOS or Linux: `pip install -r requirements.txt`, then `python app.py`.

## Download a manual

![Download dialog for set 31058](docs/download.png)

Click **Download set…** and type the set number from the box (e.g. `9515`).
The app looks the set up on lego.com, shows its booklets with their covers,
and downloads the ticked ones into `Manuals\<set number>`. Then it opens
them. Alternate models and extra booklets are unticked by default. Booklets
already downloaded are not downloaded again.

From the command line: `.venv\Scripts\python lego_download.py 9515`

This reads lego.com's building instructions page. If LEGO changes that page,
the download may stop working until the app is updated. Very old sets often
have no PDFs on lego.com.

## Use

1. **Open manual…**. For a set with several books, select all its PDFs
   (Ctrl+click) or add more later with **Add PDF…**. Books are put in order by
   the book number on their cover. LEGO's file names (like `6029710.pdf`)
   don't follow book order.
   The app then reads the manual once in the background ("Reading the
   manual…", about 10 seconds). The result is saved in `.cache`, so the next
   time it's instant.
2. Click **Parts list** and **drag a box** around the piece you want. You can
   also pick a piece from any step's parts box. The box can be loose.
3. The pages using that piece appear right away, with the number of pieces on
   each page, and the status says e.g. "found 6 of 6 pieces". Click a page to
   go there; the piece has an orange outline.
   Each page in the list has a small picture of the piece found there.
   **Maybe** (yellow) means another piece looks almost the same, so check
   that one yourself.

## How it works

LEGO manuals have, as text in the PDF, an "Nx" count label under every piece
in each step's parts box, and a parts list with an element ID for every piece.
The app cuts out the picture above every count label (about 550 in a
two-book set). It then matches each one to the parts list picture it looks
most like, by outline, shading and colour.

Tested on set 9515 (2 books, 144 pages, 234 different pieces):

- 76% of pieces: the count found is exactly the parts list quantity.
- Checked by eye: 57 of 60 random matches were right.
- Weak spots: Technic axles of different lengths (the length number is part
  of the picture, not text), minifigure heads with different printed faces,
  and left/right versions of a part.

## Manuals without a text parts list

Older or scanned manuals have no text labels. Then the app falls back to
**picture search**, which looks for the picked picture on every page. Picture
search is also used when **Same colour only** is off (to find the shape in
any colour). Its settings are under **Picture search** at the bottom of the
side panel; click the title to fold them out.

- **Strictness** (picture search only, default 90%): lower it if pieces are
  missing, raise it if look-alikes show up.
- Picture search is less reliable (about 44% exact on the test set). It only
  finds pieces drawn about the same way as the one you picked.

## Settings

Click the gear button at the top right.

- **Theme:** same as Windows, light or dark. Switches right away.
- **Highlight colour:** orange, magenta, green or blue outlines on the page.
- **Download folder:** where **Download set…** saves manuals.
- **Open the last manual when the app starts.**
- **CPU cores to use:** fewer keeps the PC responsive while a manual is read.
- **Delete cache:** removes the saved manual readings (shows how much space
  they take). Safe: a manual is just read again the next time it's opened.
  Your PDFs are not touched.
- **Reset to defaults.**

The app also remembers its window size and the picture search options.

## Keys

Arrow keys / Page Up/Down change pages. The mouse wheel flips pages when the
whole page is visible. Ctrl+wheel zooms.

## Command line (picture search)

```
.venv\Scripts\python finder.py --part part.png book1.pdf [book2.pdf ...] [--threshold 0.9] [--any-colour] [--image-dpi 150]
```

## Files

| File | What it does |
|---|---|
| `app.py` | The desktop app |
| `manual_index.py` | Reads the parts boxes and parts list of a manual |
| `finder.py` | Picture search (also a command-line tool) |
| `lego_download.py` | Finds and downloads manuals on lego.com |
| `settings.py` | Settings, and where files are kept |
| `build_exe.py` | Builds `WheresMyBrick.exe` with PyInstaller |

## Legal

LEGO® is a trademark of the LEGO Group, which does not sponsor, authorize or
endorse this project. The instruction manuals are © the LEGO Group. They are
not part of this repository: the app downloads them from lego.com for your
own use.

The code is released under the [MIT License](LICENSE).
