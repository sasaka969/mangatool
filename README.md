# MangaTool

Find manga speech bubbles, remove the Japanese lettering, and typeset your English translation.
Works as a **Windows desktop app** and in your **web browser**.

> Only use it on pages you have the right to edit: your own work, work you have permission to edit, or personal study.

**Version 0.3.0** adds the desktop app and a one-click launcher. See the [changelog](app/docs/CHANGELOG.md).

## Desktop app

![Desktop app](docs/images/desktop.png)

## Web version

![Web version](docs/images/web.gif)

## Install

1. Install [Python](https://www.python.org/downloads/) 3.10 or newer. On Windows, tick **Add python.exe to PATH**.
2. Download this project (**Code > Download ZIP**) and unzip it.
3. Double-click **`MangaTool.bat`** (Linux / macOS: `sh MangaTool.sh`).
4. Choose **Start desktop app** or **Start web version**. The first time, type `y` in the black window to set up. It needs internet.
5. To read Japanese, press **Install Japanese reader** once. It is a large download.

## How to use: desktop app

1. **Open** pages, a folder or a CBZ, or drag them into the window.
2. Press **Detect** (`Ctrl+D`). This finds where the text is, so only those places get cleaned.
3. ### Important: Text Outside Speech Bubbles

MangaTool is primarily designed for dialogue inside speech bubbles.

It is **not recommended to automatically erase or replace**:

- Page titles and chapter headings.
- Narration and text boxes.
- Page notes and side comments.
- Captions and sound effects (SFX).
- Other text that appears without a speech bubble.

These elements often overlap artwork or use unusual fonts and layouts. Automatic detection and cleanup may damage the artwork or remove parts of the page.

**For the best results, focus on speech bubbles.** If you need to edit text outside speech bubbles, we recommend editing it manually using an image editor such as **Adobe Photoshop, GIMP, or Krita**. These tools give you better control over text removal, background restoration, and lettering without accidentally damaging surrounding artwork.

4. Press **Read Japanese** (`Ctrl+R`) to turn the lettering into text you can copy.

![Desktop app after detecting and reading a page](docs/images/desktop-detected.png)

Each number is one bubble, in reading order. The list on the right shows the Japanese, and **Original** shows
the selected bubble close up so you can check the reading. Pink is the selected bubble.

4. **Fix mistakes.** **Box** (`M`) adds a missed bubble. To remove one, click it and press `Delete`.
5. Type English in **Translation**. `Ctrl+Enter` goes to the next bubble.
   Or press **Copy all Japanese**, translate it elsewhere, then copy the numbered lines and press **Paste translations**.
6. Use **Move** (`V`) if text sits wrong: drag to move, corner to resize, knob to rotate.
7. **Export** as images, CBZ or PDF.

**Translate** and **Translate all** are optional. Set your AI service, model and key in **Settings > Translation settings**.
With an online service, your page content is sent to that service.

| Action | Control |
|---|---|
| Zoom | `Ctrl` + wheel, or `Ctrl` with `+` / `-` |
| Fit page | `Ctrl+0` |
| Move sideways | `Shift` + wheel, or drag empty space |
| Next / previous page | `PgDn` / `PgUp` |
| Undo | `Ctrl+Z` |
| Brush away leftover text | `B` |
| Set reading order | `N`, then click bubbles in order |

Your work is saved in a `.json` file beside each page.

## How to use: web version

### 1. Upload and detect

Drop a page on the left and press **Detect bubbles**. The right side shows what was found, so you can catch
mistakes before any lettering is erased. Green outlines are speech bubbles. Orange boxes are text outside
bubbles, such as side remarks and sound effects.

![Original page and detected bubbles](docs/images/web-1-detect.png)

If something is missed, try the **AI + classic** detector or lower **AI confidence**.

### 2. Fix the boxes and type English

- **Untick** a number to leave that bubble alone, or **Delete** it for good.
- **Draw** on a missed bubble and press **Add this bubble**.
- **Auto split** separates two joined bubbles, so each gets its own text.
- Type your translation in the **english** column. Empty means the Japanese stays. `-` protects a bubble.

![Fixing boxes and typing English](docs/images/web-2-fix.png)

### Important: Text Outside Speech Bubbles

MangaTool is primarily designed for dialogue inside speech bubbles.

It is **not recommended to automatically erase or replace**:

- Page titles and chapter headings.
- Narration and text boxes.
- Page notes and side comments.
- Captions and sound effects (SFX).
- Other text that appears without a speech bubble.

These elements often overlap artwork or use unusual fonts and layouts. Automatic detection and cleanup may damage the artwork or remove parts of the page.

**For the best results, focus on speech bubbles.** If you need to edit text outside speech bubbles, we recommend editing it manually using an image editor such as **Adobe Photoshop, GIMP, or Krita**. These tools give you better control over text removal, background restoration, and lettering without accidentally damaging surrounding artwork.
### 3. Render and adjust

Press **Render page**. This erases the Japanese and writes your English. If a line sits badly, pick the bubble
under **Adjust text placement** and change position, size, spacing, rotation or colour.

![Render button and text placement sliders](docs/images/web-3-adjust.png)

### 4. Check the result

Look over the whole page, then download it (it is also saved in `app/output/`). Here `TEST` was typed as sample
text, and boxes with no English kept their Japanese. **Save project** keeps your boxes and text for later.

![Finished page with sample text](docs/images/web-4-result.png)

Closing the browser tab does not stop it. Close the black window to stop.
Every button is explained in the [user guide](app/docs/GUIDE.md).

## Update

Close the app and web version, then press **Update** in the launcher. It never updates by itself.
If you used `git clone`, it gets the newest program files and libraries. With a ZIP download it updates
libraries only, so download the newest ZIP for program changes.

## If something goes wrong

Look in `app/logs/`. `mangatool.log` is the main log and `reader.log` is for the Japanese reader.
Logs can contain your Windows user name, so read them before sharing.

## Project

Work in progress. Programs are in `app/`; run commands such as `python mangatool.py --help` from there.
See the [changelog](app/docs/CHANGELOG.md) and [license notice](LICENSE-NOTICE.md).


## Contributing

MangaTool is open to community contributions!

Whether you're a developer, manga translator, or just someone who wants to improve the project, your help is welcome.

You can contribute by:
- Reporting bugs
- Suggesting new features
- Improving performance
- Fixing issues
- Improving documentation
- Submitting code through Pull Requests

Read our [Contributing Guide](CONTRIBUTING.md) to get started.

**Have an idea?** [Open an issue](https://github.com/sasaka969/mangatool/issues).

**Found a bug?** [Report it here](https://github.com/sasaka969/mangatool/issues/new).

