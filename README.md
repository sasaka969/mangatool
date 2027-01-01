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
2. Press **Detect** (`Ctrl+D`) to find the bubbles.
### Important: Text Outside Speech Bubbles

MangaTool is primarily designed for dialogue inside speech bubbles.

It is **not recommended to automatically erase or replace**:

- Page titles and chapter headings.
- Narration and text boxes.
- Page notes and side comments.
- Captions and sound effects (SFX).
- Other text that appears without a speech bubble.

These elements often overlap artwork or use unusual fonts and layouts. Automatic detection and cleanup may damage the artwork or remove parts of the page.

**For the best results, focus on speech bubbles.** If you need to edit text outside bubbles, inspect the area carefully and make corrections manually.
3. Fix mistakes: **Box** (`M`) adds a missed bubble, to remove one, click it on the page and press `Delete`.
4. Press **Read Japanese** (`Ctrl+R`).
5. Type English in **Translation**. `Ctrl+Enter` goes to the next bubble.
   Or press **Copy all Japanese**, translate it elsewhere, then copy the numbered lines and press **Paste translations**.
6. Move, resize or rotate the text with **Move** (`V`).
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

1. Upload a page and press **Detect bubbles**.
2. Untick wrong bubbles, or draw over a missed one and press **Add this bubble**.
### Important: Text Outside Speech Bubbles

MangaTool is primarily designed for dialogue inside speech bubbles.

It is **not recommended to automatically erase or replace**:

- Page titles and chapter headings.
- Narration and text boxes.
- Page notes and side comments.
- Captions and sound effects (SFX).
- Other text that appears without a speech bubble.

These elements often overlap artwork or use unusual fonts and layouts. Automatic detection and cleanup may damage the artwork or remove parts of the page.

**For the best results, focus on speech bubbles.** If you need to edit text outside bubbles, inspect the area carefully and make corrections manually.
3. Type English in the **english** column of the table.
4. Press **Render page**. The picture is saved in `app/output/`.
5. Use **Adjust text placement** if text sits wrong.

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
