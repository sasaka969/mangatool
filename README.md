# MangaTool

Find manga speech bubbles, remove the Japanese lettering, and typeset your English translation.
Works as a **Windows desktop app** and in your **web browser**. [Contributions are welcome](#contributing).

> Only use it on pages you have the right to edit: your own work, work you have permission to edit, or personal study.

**Version 0.3.0** adds the desktop app and a one-click launcher. See the [changelog](app/docs/CHANGELOG.md).

## What it does

- **Finds bubbles** with a classic method, an AI model, or both.
- **Reads the Japanese** on your own PC (optional download).
- **Removes the old lettering** and fits your English into the bubble.
- **Lets you correct everything**: boxes, reading order, text position, size and rotation.
- Opens single pages, folders or CBZ files, and exports images, CBZ or PDF.

You type or paste the translation yourself, or connect an AI translation service.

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

## Bubble detection

Pick one in the **Detector** list before you detect.

| Detector | How it works | Use it when | Watch out for |
|---|---|---|---|
| **Auto** (default) | The AI model, or Classic if the model is not available | Most pages | |
| **AI model** | A trained model finds bubbles and text outside them | Busy artwork and unusual bubble shapes | Downloads about 170 MB once |
| **Classic** | Image processing: looks for light areas with lettering inside. No model | Clean, simple bubbles, or an older PC | Can miss dark, open or unusual bubbles |
| **AI + classic** | The AI result, plus anything else Classic finds | The AI missed something | More wrong boxes to remove |

**AI confidence** affects only the AI: lower finds more, higher makes fewer mistakes.
No detector is perfect, so check the boxes before erasing. You can always draw a missed bubble yourself.

## Best results: speech bubbles

MangaTool is designed mainly for dialogue inside speech bubbles. **Automatic cleanup is not recommended** for
titles and chapter headings, narration boxes, side notes, captions, sound effects or any other text without a
bubble. That text often sits over artwork or uses unusual lettering, so cleanup may damage the page.

Untick or delete those boxes. To change that text, use an image editor such as Photoshop, GIMP or Krita.

## How to use: desktop app

1. **Open** pages, a folder or a CBZ, or drag them into the window.
2. Choose a **Detector**, then press **Detect** (`Ctrl+D`).
3. **Fix the boxes.** **Box** (`M`) adds a missed bubble. To remove one, click it and press `Delete`.
4. Press **Read Japanese** (`Ctrl+R`). Compare it with the **Original** picture, as it can misread characters.

![Desktop app after detecting and reading a page](docs/images/desktop-detected.png)

Each number is one bubble, in reading order. The list on the right shows the Japanese, and **Original** shows
the selected bubble close up so you can check the reading. Pink is the selected bubble.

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

Drop a page on the left, choose a **Detector** and press **Detect bubbles**. The right side shows what was found.
Green outlines are speech bubbles. Orange boxes are text outside bubbles.

![Original page and detected bubbles](docs/images/web-1-detect.png)

### 2. Fix the boxes and type English

- **Untick** a number to leave that bubble alone, or **Delete** it for good.
- **Draw** on a missed bubble and press **Add this bubble**.
- **Auto split** separates two joined bubbles, so each gets its own text.
- Type your translation in the **english** column. Empty means the Japanese stays. `-` protects a bubble.

![Fixing boxes and typing English](docs/images/web-2-fix.png)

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

## Contributing

Developers, translators and testers are all welcome. You can report bugs, suggest features, improve the
documentation or send a pull request.

- [Contributing guide](CONTRIBUTING.md): set up, test and send changes
- [Report a bug or share an idea](https://github.com/sasaka969/mangatool/issues)
- [Roadmap](app/docs/ROADMAP.md)

## License

MangaTool's code is released under the [MIT License](LICENSE). The AI models, fonts and libraries it uses have
their own terms; see the [license notice](LICENSE-NOTICE.md).
