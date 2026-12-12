# MangaTool

**Detect manga speech bubbles, remove Japanese lettering, and typeset your English translation.**

MangaTool is a Python tool for manga scanlation workflows. It combines AI-assisted bubble detection, optional Japanese OCR, text cleanup, and automatic English typesetting. It provides both a browser UI (Gradio) and a command-line interface.

> Use MangaTool only on pages you have the right to edit: your own work, work you have permission to edit, or for personal study.

## Project status: unfinished / work in progress

MangaTool is **not finished yet**. It is an incomplete work in progress, and some features may be rough, missing, or need improvement.

If you want to use it, improve it, or change things, you're welcome to do so. The project is open to edits and contributions — feel free to experiment, fix bugs, and build on it. Please share useful improvements back with the project.

## Features

- **AI-assisted manga detection**
  - ONNX neural detector for speech bubbles and text regions.
  - Classic white-region detector as a fallback.
  - Combined mode to add extra classic detections.
  - AI can also identify lettering outside bubbles, such as sound effects and narration.
  - Supports automatic, GPU, or CPU execution selection.
- **Manual detection correction**
  - Deselect false detections or delete them permanently.
  - Add missed bubbles by clicking inside them, scribbling over text, or drawing a closed outline.
  - Choose whether a manually added region is a normal bubble or text over artwork.
- **Joined-bubble splitting**
  - Automatically detect the narrow join between two connected bubbles.
  - Or draw a cut line yourself.
  - Translate each part separately, or enter one sentence in the first part and use `|` to choose the line break.
- **Japanese OCR (optional)** using `manga-ocr`.
  - Read text inside detected bubbles.
  - Paste a crop from the clipboard or upload it to try several OCR image variants.
- **Text cleanup**
  - Removes lettering from white speech bubbles while attempting to preserve outlines.
  - Uses OpenCV inpainting for free text and toned/non-white areas; these results may need manual touch-up.
  - Option to clear an entire bubble, globally or individually.
- **English typesetting**
  - Fits translations into detected bubble shapes.
  - Supports custom `.ttf` / `.otf` fonts and optional uppercase lettering.
  - Per-bubble controls for horizontal/vertical position, text size, line spacing, rotation, padding, text colour and outline.
  - Reset an individual bubble's text adjustments.
- **Project save/load**
  - Save detected regions, active selections, Japanese/English text and per-bubble adjustments to a project JSON file.
  - Load a saved project after uploading the corresponding page.
- **Browser interface** powered by Gradio, with rendered output and project files saved in the `output/` folder.
- **CLI batch processing** for individual pages and folders.
- **Hardware report** for CPU threads, ONNX Runtime providers, OCR availability and RAM.

## Quick start

Python 3.10+ is recommended.

### 1. Create and activate a virtual environment

**Windows (Command Prompt / CMD):**
\`\`\`bat
py -3 -m venv venv
venv\Scripts\activate
\`\`\`

**Windows (PowerShell):**
\`\`\`powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
\`\`\`

**Linux (Ubuntu / Debian):**

First install Python and virtual-environment support. On other Linux distributions, use the equivalent package manager packages for Python 3, pip and venv.

\`\`\`bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
\`\`\`

Create and activate the virtual environment from the MangaTool project directory:

\`\`\`bash
python3 -m venv .venv
source .venv/bin/activate
\`\`\`

When activation succeeds, your shell prompt should begin with \`(.venv)\`. Keep it active while installing and running MangaTool.


### 2. Install the base dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux GPU support

- **NVIDIA GPU:** install a compatible NVIDIA driver, then install the CUDA-enabled ONNX Runtime package with `python -m pip install onnxruntime-gpu`. The CUDA/cuDNN versions must be compatible with the installed ONNX Runtime build.
- **CPU:** use `python -m pip install onnxruntime`. The classic detector also works without ONNX Runtime.
- **AMD / Intel GPU:** the documented DirectML package is Windows-only. On Linux, use CPU mode unless you have configured a compatible ONNX Runtime execution provider separately.

Check which execution provider MangaTool can see:

```bash
python mangatool.py devices
```

### 3. Install an ONNX Runtime option

Choose **one** option:

| Setup | Install |
|---|---|
| CPU only | `python -m pip install onnxruntime` |
| Windows, DirectML GPU (NVIDIA / AMD / Intel) | `python -m pip install onnxruntime-directml` |
| NVIDIA CUDA GPU | `python -m pip install onnxruntime-gpu` |

For GPU support, install the runtime appropriate for your system and driver/CUDA setup. If GPU initialization fails, MangaTool is designed to fall back to CPU where possible.

### 4. Optional features

**Browser UI:**
```bash
python -m pip install gradio
```

**Japanese OCR:**
```bash
python -m pip install manga-ocr
```

For NVIDIA GPU acceleration with the OCR model, install a compatible CUDA-enabled PyTorch build first. The original script documents this example for CUDA 12.4:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

PyTorch/CUDA compatibility changes over time; check the official PyTorch installation selector if this exact build does not match your system.

## Launch the browser UI

```bash
python mangatool.py ui
```

Then open the local URL printed in your terminal.

To request a temporary public Gradio share link (anyone with the link may be able to access the shared app while it is running):

```bash
python mangatool.py ui --share
```

### Browser workflow

1. Upload a manga page. The drawing editor is populated with the page too.
2. Choose **Auto**, **AI model**, **Classic**, or **AI + classic**, then click **Detect bubbles**.
3. Optionally enable Japanese OCR. Detected Japanese appears in the table and copyable text box.
4. Correct the detections:
   - Untick a bubble number to keep it out of rendering, or use **Select all / Select none**.
   - Enter bubble numbers (for example `2, 7`) and click **Delete** to remove detections.
   - To add a missed bubble, paint on the drawing editor: tap inside it, scribble over its lettering, or draw a closed outline. Choose the drawing/text type if needed, then click **Add this bubble**.
5. Enter English in the table's **english** column.
6. If two bubbles are joined, choose one and click **Auto split**, or draw a line across the join and click **Split along my line**. Translate each part separately, or put the complete sentence in the first part and use `|` to mark where it should break.
7. Click **Render page**. The result is also saved in `output/`.
8. If text is not positioned well, choose a bubble in **Adjust text placement**. Move it, resize it, change line spacing, rotate it, add padding, choose text colour/outline, or reset that bubble's adjustments.
9. Use **Save project** to download a JSON containing bubble boxes, translations and adjustments. To continue later, upload the same page first, then load the project JSON.
10. For text outside bubbles, paste a crop from the clipboard or upload it in **Read any text** and click **Read this text**.

An empty English field leaves a bubble untouched. Enter `-` to explicitly protect a bubble from cleanup, including when whole-bubble clearing is enabled. If a split group has English only in its first part, `|` can define the break; leave the later parts empty.

## Command-line usage

### Check available hardware

```bash
python mangatool.py devices
```

### Detect bubbles

```bash
python mangatool.py detect page.jpg
```

Detect several pages or all supported images in a folder:

```bash
python mangatool.py detect page1.jpg page2.png scans/
```

Run Japanese OCR during detection:

```bash
python mangatool.py detect page.jpg --ocr
```

Choose a detector:

```bash
python mangatool.py detect page.jpg --detector auto
python mangatool.py detect page.jpg --detector ai
python mangatool.py detect page.jpg --detector classic
python mangatool.py detect page.jpg --detector both
```

Other options:

```bash
python mangatool.py detect page.jpg --conf 0.45 --device gpu
python mangatool.py detect page.jpg --device cpu
python mangatool.py detect page.jpg --ltr
```

Detection creates:
- `page.json` — detected bubbles and translation fields.
- `page_preview.png` — a preview with numbered detections.

### Translate and render

Open the generated JSON file and fill the `en` field for each bubble. Then run:

```bash
python mangatool.py render page.jpg page.json
```

The output is saved as `page_en.png`.

Use a custom font:

```bash
python mangatool.py render page.jpg page.json --font fonts/MyMangaFont.ttf
```

Disable automatic uppercase:

```bash
python mangatool.py render page.jpg page.json --no-upper
```

Clear whole detected bubbles, including ones with an empty English field:

```bash
python mangatool.py render page.jpg page.json --fill
```

Render every page in a folder that has a matching `.json` file:

```bash
python mangatool.py render scans/
```

Set a specific output path for a single page:

```bash
python mangatool.py render page.jpg page.json --out translated-page.png
```

### Read a Japanese text crop

```bash
python mangatool.py read crop.png
```

### Command reference

Show every command and option directly in the terminal:

```bash
python mangatool.py --help
python mangatool.py detect --help
python mangatool.py render --help
python mangatool.py ui --help
```

The supported command set is:

| Command | Purpose |
|---|---|
| `python mangatool.py ui` | Launch the browser editor |
| `python mangatool.py ui --share` | Launch with a temporary public Gradio link |
| `python mangatool.py devices` | Show CPU/GPU, OCR and RAM information |
| `python mangatool.py detect page.jpg` | Detect bubbles and create JSON + preview files |
| `python mangatool.py detect scans/ --ocr` | Batch-detect a folder and run OCR |
| `python mangatool.py read crop.png` | Read Japanese in a cropped image |
| `python mangatool.py render page.jpg page.json` | Render one translated page |
| `python mangatool.py render scans/` | Render pages with matching JSON files in a folder |

Useful detection flags: `--detector auto|ai|classic|both`, `--conf 0.35`, `--device auto|gpu|cpu`, `--ocr`, and `--ltr`.

Useful render flags: `--font path/to/font.ttf`, `--no-upper`, `--fill`, and `--out output.png`.

## Translation JSON format

The detector writes a JSON file containing a `bubbles` array. Each bubble includes fields such as:

- `id` — bubble identifier.
- `kind` — bubble or free text.
- `bbox` — bounding box.
- `contour` — detected shape outline.
- `jp` — OCR result, if OCR was enabled.
- `en` — translation to be typeset.

Edit only the `en` values for the normal workflow. Keep an empty string to leave a bubble unchanged; use `"-"` to protect it explicitly.

## Models and fonts

- The AI detector model is downloaded on first use into `models/` and checked against a SHA-256 checksum before use. The source script identifies the detector as `ogkalu/comic-text-and-bubble-detector` and describes it as Apache-2.0 licensed. Review the upstream model repository and its license/terms before redistribution.
- The script can download **Comic Neue Bold Italic** from Google Fonts on first use. The source identifies this font as SIL Open Font License. You can also place your own licensed `.ttf` or `.otf` file in `fonts/`, or pass a font path with `--font`.
- Model weights and downloaded fonts are not bundled in this repository.

## Known limitations

- White speech bubbles generally clean more reliably than textured or artwork-filled regions.
- Text outside bubbles and lettering on toned backgrounds are handled with inpainting. Inspect these areas and touch them up in Photoshop, Clip Studio Paint, Krita, or another editor.
- OCR is optional and may misread stylized lettering, furigana, or low-resolution scans. Always proofread the Japanese text and translation.
- Automatic typesetting cannot guarantee ideal line breaks or font choices for every bubble. Review the rendered page before publishing.

## Project structure

```text
mangatool/
├── .github/
│   └── ISSUE_TEMPLATE/
│       └── bug_report.md
├── .gitignore
├── LICENSE-NOTICE.md
├── README.md
├── mangatool.py
├── requirements.txt
├── requirements-ocr.txt
└── requirements-ui.txt
```

## Contributing

Bug reports and focused improvements are welcome. When reporting a problem, include:
- Operating system and Python version.
- Detector selection and confidence threshold.
- Whether the process used CPU or GPU.
- A short terminal error or a minimal reproducible example.

Do not upload copyrighted manga pages unless you have the right to share them.

## License

No license has been assigned to the MangaTool source code in this repository. Until the author adds a license, normal copyright restrictions apply: others should not assume they may reuse, modify, or redistribute the project. See [LICENSE-NOTICE.md](LICENSE-NOTICE.md).

The model and optional font have their own upstream licenses; those do not automatically license this project's source code.
