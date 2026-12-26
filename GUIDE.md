# MangaTool user guide

## 1. Start

| System | How |
|---|---|
| Windows | double-click `run.bat` |
| Linux / macOS | `bash run.sh` |
| Any | `python mangatool.py` |

The first time, answer `Y` to set up. It needs internet. The AI detector model (about 170 MB) is downloaded once.
`run.bat` and `run.sh` use a `venv` folder if you have one.

## 2. Find the bubbles

Upload a page, then click **1. Detect bubbles**.

| Setting | Meaning |
|---|---|
| Detector: Auto | AI model if it works, otherwise Classic |
| Detector: AI model | only the AI |
| Detector: Classic | no AI; looks for closed white bubbles |
| Detector: AI + classic | both, to miss less |
| AI confidence | lower finds more, higher makes fewer mistakes |
| Read the Japanese | needs the reader: `python mangatool.py setup --ocr` |

## 3. Fix the boxes

- **Untick a number** to skip a bubble. **Select all / Select none** do it for every bubble.
- **Delete**: type numbers such as `2, 7`.
- **Click inside a missed white bubble** on the preview to add it.
- **Or draw it** in the *Draw here* box, then click **Add this bubble**:
  - tap inside the bubble,
  - scribble over its text, or
  - draw a closed outline around it.
- **What I drew**: leave on *Auto*, or choose *Tap* or *Area / outline*.
- **Text type**: *Normal bubble*, or *Over artwork* (white outline around the letters).
- Used red lines stay visible and are ignored. **Undo** or the eraser removes them.
  To draw the same spot again, remove the old line first.
- Avoid the **trash** button in the drawing box: it also removes the page from that box.
  Upload the page again to get it back.

## 4. Joined bubbles

- **Auto split** finds where two bubbles join.
- **Split along my line**: draw a line right across the join first.
- **Undo split** joins the halves again.
- Type English for each half, or write it all in the first with `|` at the break: `Huh? | I don't need it.`

## 5. Translate and render

Type in the **english** column, then click **2. Render page**. Pages are saved in `output/`.

- Empty: the bubble is left as it is.
- `-`: the bubble is never touched.
- **UPPERCASE**: capital letters.
- **Erase whole bubble**: also clears bubbles with no English.
- **Font**: pick from the menu, or add your own `.ttf` / `.otf`. Put fonts in the `fonts/` folder to keep them
  in the menu. Font files are not included: get them from their makers and follow their licences.
  Characters your font does not have (`♥`, `♪`, `~`) are borrowed from another font automatically.
  Type them by copy and paste, or on Windows press **Windows key + .** and open the symbols tab.
  Coloured emoji are not supported.

## 6. Adjust the text

Open **Adjust text placement** and pick a bubble: move left/right or up/down, text size, line spacing, rotate,
extra space, text colour, outline, or erase the whole bubble. **Reset this bubble** undoes these.

## 7. Save and continue later

**Save project** gives a JSON file. Later, upload the same page first, then load the project.

## 8. Text outside bubbles

Open **Read any text**, paste or upload a crop, then click **Read this text** (needs the Japanese reader).

## 9. Commands

```bash
python mangatool.py devices
python mangatool.py detect scans/ --ocr
python mangatool.py render scans/ --jobs 4
python mangatool.py --help
```

## 10. Problems

| Problem | Try |
|---|---|
| Setup failed | check internet, then `python mangatool.py setup` |
| Ubuntu / Debian setup fails | `sudo apt install python3-venv` |
| Bubbles are missed | lower AI confidence, or use *AI + classic* |
| Old text remains | tick *Erase this whole bubble* |
| Warning "text did not fit" | shorten the text |
| Anything else | open an issue and attach `logs/mangatool.log` (check it for personal file paths first) |
