# MangaTool

**Detect manga speech bubbles, remove Japanese lettering, and typeset your English translation.**

MangaTool is a Python tool for manga scanlation workflows. It combines AI-assisted bubble detection, optional Japanese OCR, text cleanup, and automatic English typesetting. It provides both a browser UI (Gradio) and a command-line interface.

> Use MangaTool only on pages you have the right to edit: your own work, work you have permission to edit, or for personal study.

## Project status: unfinished / work in progress

MangaTool is **not finished yet**. It is an incomplete work in progress, and some features may be rough, missing, or need improvement.

If you want to use it, improve it, or change things, you're welcome to do so. The project is open to edits and contributions — feel free to experiment, fix bugs, and build on it. Please share useful improvements back with the project.

## Features

- **Speech-bubble detection**
  - AI detector powered by an ONNX comic text-and-bubble model.
  - Classic white-region detector as a fallback.
  - Combined mode to catch additional detections.
  - Detects text outside bubbles (such as sound effects and narration) with the AI detector.
- **Japanese OCR (optional)** using `manga-ocr`.
- **Text cleanup**
  - Removes lettering from white speech bubbles while attempting to preserve their outlines.
  - Uses OpenCV inpainting for free text and toned/non-white areas; these results may need manual touch-up.
- **English typesetting**
  - Fits text into detected bubble shapes.
  - Supports custom `.ttf` / `.otf` fonts.
  - Optional uppercase lettering.
- **Browser interface** powered by Gradio.
- **CLI batch processing** for pages and folders.
- **Hardware-aware inference** with CPU fallback and optional GPU execution providers.

## Quick start

Python 3.10+ is recommended.

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install the base dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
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

1. Upload a manga page.
2. Choose a detector and confidence threshold.
3. Click **Detect bubbles**.
4. Click inside a missed bubble in the preview to add it manually.
5. Remove false detections by entering their bubble numbers.
6. Optionally enable Japanese OCR.
7. Enter the English translation in the table's **english** column.
8. Choose a font and rendering options.
9. Click **Render page**.

An empty English field leaves that bubble untouched. Enter `-` to explicitly protect a bubble from cleanup, including when whole-bubble clearing is enabled.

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
