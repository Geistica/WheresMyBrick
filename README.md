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
- **All parts** view: every piece of the set with its name, searchable
- **Missing pieces** list with the steps they block, ready to order
- **Count pieces** while sorting a used set; the rest goes on the missing list
- **Bookmark** the step you're building: see which pieces are still to come
- **Step parts**: big pictures of every part on the page, missing ones in red
- **Correct a wrong match** with a right-click; it's remembered for the set
- **Added here**: a dashed box on the model where the piece went (an estimate)
- Tells apart similar colours, Technic axle lengths and left/right parts
- Recent sets on the start screen; reopens where you left off
- Light and dark theme, and a single `.exe` that needs no Python

## Start

### The .exe (no Python needed)

Run **`WheresMyBrick.exe`**. Windows may warn about an unknown app the first
time ("Windows protected your PC" → **More info** → **Run anyway**), because
the exe isn't code-signed.

As the exe, the app keeps its settings, cache, your sets (bookmarks, missing
pieces) and the part names in `%LOCALAPPDATA%\WheresMyBrick`, and downloaded
manuals in
`Documents\Where's My Brick` (changeable in Settings). Put an empty file named
`portable.txt` next to the exe to keep everything next to it instead, e.g. on
a USB stick.

To build the exe yourself:

```
.venv\Scripts\python -m pip install pyinstaller
.venv\Scripts\python build_exe.py
```

The result is `dist\WheresMyBrick.exe` (about 77 MB, because it carries
Python, OpenCV and the PDF library; parts of them the app doesn't use are
left out, see `DROP` in `build_exe.py`).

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
   manual…", about 5 to 25 seconds on a fast PC). The result is saved in `.cache`, so the next
   time it's instant.
2. Click **Parts list** and **drag a box** around the piece you want. You can
   also pick a piece from any step's parts box. The box can be loose.
3. The pages using that piece appear right away, with the number of pieces on
   each page, and the status says e.g. "found 6 of 6 pieces". Click a page to
   go there; the piece has an orange outline.
   Each page in the list has a small picture of the piece found there.
   **Maybe** (yellow) means another piece looks almost the same, so check
   that one yourself.

The app remembers each set: the recent ones are on the start screen (click
one to open it, right-click to remove it), and a set reopens at the page you
were on. Ctrl+W or a click on the logo goes back to the start screen.

## All parts

![All parts of set 9515](docs/parts.png)

**All parts** (above the page, or Ctrl+P) shows every piece of the set with
its quantity, element ID and name, e.g. "Light Bluish Gray Technic Axle 3".
Type in the search box to filter by element ID, name or colour ("black
plate", "axle", "302326"). Click a piece to see its pages: the app goes to
the first step that uses it.

Part names come from [Rebrickable](https://rebrickable.com/)'s free parts
catalog (about 2 MB, downloaded once and refreshed monthly; can be turned off
in Settings).

## Correcting a wrong match

![Picking the right part for a piece](docs/correct.png)

Right-click a piece in a step's parts box:

- **It's …** confirms one of the two parts when the match is a "maybe".
- **This is a different part…** opens a list to pick from, likeliest first.
  Choose **Not in the parts list** if none fits.
- **Undo my correction** goes back to the automatic match.

A correction also fixes the other places with the same picture. The menu and
the list show how many there are, and the list shows a few of them. Switch
off **Also fix the other places** there to change only this one. Undo takes
them back together.

The app also learns from it within the set: a "maybe" that looks nearly the
same as a piece you corrected is settled too. Corrections stay on your PC.

Counts, pages, step parts and the missing list follow at once. The other
matches are checked against the parts list quantities again, so some of them
may turn into "maybe" or stop being one. Corrections are remembered per set,
and deleting the cache doesn't remove them.

## Where a piece was added

![The picked plate, with "added here" boxes on the model](docs/added.png)

When you pick a piece, the pages that use it also get a dashed **added
here** box on the model, where that piece went. LEGO doesn't record this in
the PDF, so the app estimates it: it lines up the step's model picture with
an earlier step's by many small details, looks at what changed, and finds the
piece's colour in there. If the step before shows a separate sub-model, it
goes back up to six steps. When pieces of the same colour were added at once,
size and shape decide which is which. If that doesn't give a clear spot,
a small trained model judges the places where the piece's own picture fits.
Most manuals draw the model about 1.55 times as big as the parts box, so places
that fit at that size come first. The picture is also tried mirrored, which is
about how a piece looks when it's placed a quarter turn from the parts box.
It also does that on the whole drawing when the step can't be compared with an
earlier one, for example because the model was turned. And if a step adds a single
piece and the model is sure about another spot than the rules, it overrules them.
If its best spot is already taken by another piece of about the same size, its next
best one counts. The model also looks for the other copies of a piece when the
rules only found some of them.

Some steps list all their parts at the big number, but only have drawings for
their sub-steps 1, 2, 3... There, each piece is looked for in all of the small
drawings, and the model has to be surer to show a box.

The app also follows the arrows printed in the manual. If a small box (a callout)
shows some of the pieces, with an arrow to the model, it works out which of the
step's pieces are drawn in there and looks for them where the arrow points. If it
can't make out the piece itself, often because other pieces cover it, it marks the
place the arrow points to: as **maybe here**, around everything drawn in the callout,
if that shows several pieces. And if a piece is
drawn loose, with a red or green arrow to its place, the loose piece gets the box.
A small model, trained on about 280 of these arrows labelled by eye
(`arrow_examples.csv`), checks the spots at callout arrows: if one looks wrong, you get
that **maybe here** area instead.

It's an estimate. Where the app is less sure, it shows a thinner yellow box that
says **maybe here**: a bit more than half of those are right. Below that it shows
nothing. Tested on a sample of pages
from twelve sets, about 70% of the parts-box pieces get a normal box (59 to 89%,
depending on the set), and in checks by eye about 4 in 5 were in the right place.
Four sets it had never seen gave about the same (94 of 120 boxes right). Technic
pins are the hardest: once they're in, there's hardly anything of them to see.

The model learned from 1,427 spots in sixteen sets, labelled right or wrong by
eye. Among other things, it compares the piece's picture with the drawing cell by
cell (lines, shade and colour), so one part that doesn't match counts.
`spot_examples.csv` holds their measurements (no pictures), and
`train_spots.py` trains it again and tests it on sets left out of the training.

A second opinion comes from a small image network (`spot_net.onnx`, 2 MB), which
looks at the pictures themselves: the piece, the drawing at the spot and what's
around it. The app takes the average of the two. The network learned from about
16,000 spots in sixteen sets: some labelled by eye, most of them taken from pieces
the rules had already placed. Its example pictures come from LEGO's manuals, so they aren't
included here. On sets left out of the training, the two together find about 7% more
spots than the first model alone, at the same accuracy (88%).

Some manuals print a thin red outline around the new pieces, like the 76139
Batmobile. The app notices that and uses the outlines instead, also when the
view turned: there, clearly more pieces get a box, and about as many are
right.

The boxes are worked out in the background, usually in 1 to 3 seconds a page. The
next pages with the piece are done ahead, so there's mostly no wait on those.

Turn it off in Settings
("Show where a piece was added on the model"), or only the "maybe here" boxes.

You can also mark the spot yourself. Pick a piece, go to a page that uses it
and right-click the model:

- **It was added here: draw a box…** marks the spot with the next box you
  drag. Your marks have a solid outline.
- **This spot is right** or **This spot is wrong** on an estimated box keeps
  it as your mark or removes it.
- **Remove my mark** and **Undo my marks** go back.

Marks are remembered per set, like corrections, and stay on your PC.

## Counting the pieces of a used set

![Counting pieces: two parts are complete](docs/count.png)

Press **Count pieces** in **All parts** and count off what you have:

- **Click** a part for one more, **right-click** for one less, **Shift+click**
  when you have all of them.
- **Hide complete parts** leaves only what you're still looking for. Search
  works too, for example "dark red".
- **Rest is missing…** puts every piece you haven't counted on the missing
  list, replacing what was on it.

The counts are saved with the set, so you can stop and go on later.

## Building: step parts, bookmark and missing pieces

![Step parts: the parts of the page, a missing one in red](docs/steps.png)

- **Step parts** (button above the page, Ctrl+T): the parts of the page
  shown, as big pictures below it. Click one to see where else it's used,
  without leaving the page. Parts you marked as missing get a red frame, on
  the page too, and **Next step with a missing piece** jumps to the next
  page that needs one.

- **Bookmark** (flag button above the page, Ctrl+B): mark the step you're
  building. Then each piece says how many are **still to come** from there
  ("4 still to come", "All built"), and the **All parts** filter "Still to
  come" lists only the pieces you still need. Next to the button you see the
  step and how much is built ("Step 28 · 32% built"): the share of all pieces
  that come before the bookmark. The start screen shows it for each set.
- **I'm missing:** when a part is picked, set how many of it you're missing
  in the panel on the right. The **Missing pieces** list (Ctrl+M) shows them
  all, with the first step that needs each one.

![Missing pieces list](docs/missing.png)

Export the list:

- **Copy list**: text with element IDs and quantities, to paste into LEGO's
  Pick a Brick or Bricks & Pieces (they work with element IDs).
- **Print**: a PDF with a picture of each piece, the pages that need it and a
  box to tick. It opens in your PDF reader, where you can print it.
- **Save as CSV**: for a spreadsheet.
- **Save for Rebrickable**: import it at rebrickable.com as a parts list.
  From there you can export it as a BrickLink wanted list.

## How it works

LEGO manuals have, as text in the PDF, an "Nx" count label under every piece
in each step's parts box, and a parts list with an element ID for every piece.
The app cuts out the picture above every count label (about 550 in a
two-book set). It then matches each one to the parts list picture it looks
most like, by outline, shading and colour.

Pieces that touch their neighbour in the parts box are cut apart. The big "2x"
on a sub-build means "build this twice", so it isn't counted as a piece. Some
manuals show a bag's biggest pieces next to a photo of the bag when it's time
to open it. The steps list those pieces again, so the preview isn't counted.

Some parts of a model are built two or more times, but their steps are only
printed once, with a very large "2x" at the end. When those steps show the
pieces for one, the app works out which steps belong to it and multiplies
their pieces. The page then says "1×, built 2 times". Whether the
printed numbers are for one or for all of them is checked against the parts
list: only one of the two adds up.

3-in-1 sets build several models from the same pieces, so their steps need far
more pieces than the set has. The app then finds the step numbers where a new
model starts, and counts each model on its own. For every part, the model that
needs the most is compared with the parts list. The bookmark's "% built" and
"still to come" are for the model you're building.

Technic axles of different lengths look the same, so the app also reads the
length number in the circle next to them (as text in newer manuals, as a
picture in older ones). Left/right versions of a part are told apart by
checking the mirror image.

Size counts too: a manual draws the parts in its steps at one fixed scale
compared with its parts list (about 1.29× in every set tested). The app works
out that scale and uses it to tell apart parts that differ only in size, like
a 1×2 and a 2×4 tile.

Look-alikes get a closer look. A manual prints the same piece almost
identically every time, so identical pictures are grouped and matched
together. Two similar parts are then compared only where they differ, such as
the one pin hole more. And the whole group has to fit the parts list: 400
times the same pin can't be a part the list has 20 of.

The parts list quantities are also used as a check: when a part is found more
often than the list says and a look-alike less often, the doubtful entries
are marked **maybe** for both instead of guessing. Only when one of the two parts is
complete without them, and the other is missing exactly these, the quantities decide.

Tested on 23 sets ("exact" = the count found is exactly the parts list
quantity). The matching settings were tuned on the first two. The rules for
reading labels and repeated builds were worked out on the first eight, so other sets
may do a bit worse:

| Set | Different pieces | Exact |
|---|---|---|
| 9515 (Star Wars, 2012) | 234 | 87% |
| 42115 (Technic, 2020) | 294 | 95% |
| 41395 (Friends, 2020) | 284 | 94% |
| 76139 (Batman, 2019) | 496 | 96% |
| 60215 (City, 2019) | 208 | 92% |
| 21034 (Architecture, 2017) | 98 | 98% |
| 7965 (Star Wars, 2011) | 249 | 86% |
| 10497 (Icons, 2022) | 287 | 97% |
| 10220 (Creator Expert, 2011) | 233 | 98% |
| 8110 (Technic, 2011) | 223 | 94% |
| 70618 (Ninjago, 2017) | 473 | 89% |
| 75257 (Star Wars, 2019) | 356 | 90% |
| 42093 (Technic, 2019) | 105 | 100% |
| 10265 (Creator Expert, 2020) | 359 | 98% |
| 31109 (Creator 3-in-1, 2020) | 359 | 92% |
| 75301 (Star Wars, 2021) | 137 | 85% |
| 31088 (Creator 3-in-1, 2019) | 83 | 100% |
| 31120 (Creator 3-in-1, 2021) | 318 | 96% |
| 31058 (Creator 3-in-1, 2017) | 67 | 99% |
| 60337 (City, 2022) | 213 | 80% |
| 76388 (Harry Potter, 2021) | 289 | 88% |
| 42096 (Technic, 2019) | 177 | 96% |
| 21318 (Ideas, 2019) | 483 | 93% |

The last fifteen were added later, as a check with manuals the rules weren't made
for. Thirteen of them gave these results straight away. 8110 started at 72%, because
its length numbers weren't read properly on blue pages. 31109 started at 11%,
because its three models were added up. Both are fixed now, and the other three
3-in-1 sets were only tried after that. Most of what's missing in 60337 and 76388
are minifigure parts.

`evaluate.py` measures this again: put each set's PDFs in a folder of its own
under `testset` and run `.venv\Scripts\python evaluate.py`.
`make_examples.py` then collects matching picture pairs, for anyone who wants
to train a better matcher.

Most of what's left on 9515 are minifigure parts (30 of the 32): the manual
shows minifigures already built, without a parts box, so there's nothing to
find. The app says so for those parts ("Minifig part, shown built"). Other
weak spots: pieces drawn very differently in the steps than in the parts
list, and long hoses that only differ in length.

## Scanned manuals

Some older PDFs on lego.com (from about 2008 to 2010) are only pictures of the pages,
without any text. The app reads the numbers on them itself: the "2x" labels, the
element IDs, the step numbers and the length numbers of axles and beams. This is done
by a small network (`digits.onnx`, 0.4 MB), trained on the digits of manuals that do
have text. Everything then works as usual, but reading such a manual the first time
takes longer (about 30 seconds), and the results are less exact:

| Set | Different pieces read | Exact |
|---|---|---|
| 8043 (Technic, 2010; two of its three books are scanned) | 135 | 82% |
| 7676 (Star Wars, 2008) | 202 | 75% |

A few parts are missing from the overview, because their number is printed too
unclearly. These two sets were also used to work out the rules, so others may do worse.

## Manuals without a readable parts list

If there's no parts list the app can read, it falls back to **picture search**,
which looks for the picked picture on every page. Picture search is also used when **Same colour only** is off (to find the shape in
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
- **Show part names** (from Rebrickable).
- **CPU cores to use:** fewer keeps the PC responsive while a manual is read.
- **Delete cache:** removes the saved manual readings (shows how much space
  they take). Safe: a manual is just read again the next time it's opened.
  Your PDFs are not touched.
- **Tell me when a new version is out:** asks GitHub once a day and shows a
  button at the top when there is one. Nothing is installed by itself.
- **Reset to defaults.**

The app also remembers its window size and the picture search options.

## Keys

| Key | |
|---|---|
| Ctrl+O | Open manual |
| Ctrl+D | Download a set |
| Ctrl+P | Switch between pages and all parts |
| Ctrl+T | Step parts on/off |
| Ctrl+F | Parts list page (in All parts: search) |
| Ctrl+B | Bookmark this page as where you're building |
| Ctrl+M | Missing pieces |
| Ctrl+W | Close the manual (start screen) |
| Ctrl + / − / 0 | Zoom in, out, fit |
| ←/→, Page Up/Down, Home/End | Change pages |
| F11 | Full screen |

The mouse wheel flips pages when the whole page is visible. Ctrl+wheel zooms.

## Command line (picture search)

```
.venv\Scripts\python finder.py --part part.png book1.pdf [book2.pdf ...] [--threshold 0.9] [--any-colour] [--image-dpi 150]
```

## Files

| File | What it does |
|---|---|
| `app.py` | The desktop app |
| `where_added.py` | Estimates where a piece was added, by comparing a step with the one before |
| `manual_index.py` | Reads the parts boxes and parts list of a manual |
| `arrows.py` | Finds the arrows printed in a manual and where they point |
| `page_text.py` | The words on a page; reads the numbers on scanned pages |
| `finder.py` | Picture search (also a command-line tool) |
| `lego_download.py` | Finds and downloads manuals on lego.com |
| `library.py` | Recent sets, bookmarks, missing pieces and their export |
| `part_names.py` | Part and colour names (Rebrickable catalog) |
| `settings.py` | Settings, and where files are kept |
| `icon.py` | Draws the app icon |
| `build_exe.py` | Builds `WheresMyBrick.exe` with PyInstaller |

## Legal

LEGO® is a trademark of the LEGO Group, which does not sponsor, authorize or
endorse this project. The instruction manuals are © the LEGO Group. They are
not part of this repository: the app downloads them from lego.com for your
own use. Part names: [Rebrickable](https://rebrickable.com/).

The code is released under the [MIT License](LICENSE).
