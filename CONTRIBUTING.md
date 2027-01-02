
# Contributing to MangaTool

First of all, thank you for your interest in contributing to MangaTool!

We welcome bug fixes, performance improvements, new features, UI improvements, documentation updates, and suggestions.

## How to contribute

1. Fork this repository.
2. Clone your fork to your computer.
3. Create a new branch for your changes.
4. Make your changes and test them.
5. Commit and push your changes.
6. Open a Pull Request to the main MangaTool repository.

## Set up and test

Run these inside `app/`:

```
python mangatool.py setup --web --ocr   # --ocr is a large download; leave it out if you don't need it
python mangatool.py                     # desktop app
python mangatool.py ui                  # web version
python -m pip install -r requirements.txt
python -m unittest discover tests
```

## Where things are

| Path in `app/mtool/` | What it does |
|---|---|
| `detect.py`, `classic.py`, `ai.py`, `shapes.py` | Bubble detection. Add a detector with `register_detector` |
| `ocr.py`, `reader.py` | Japanese reading |
| `clean.py`, `inpaint.py` | Removing the old lettering |
| `typeset.py`, `render.py` | Drawing the English |
| `app.py`, `gui/` | Desktop app |
| `ui.py` | Web version |

## What you can help with

- Fixing bugs and crashes
- Improving performance
- Improving manga bubble detection
- Japanese OCR improvements
- Translation and typesetting features
- UI/UX improvements
- Linux and Windows compatibility
- Documentation and installation guides

## Before submitting a Pull Request

- Test your changes before submitting.
- Explain what you changed and why.
- Include screenshots when changing the UI.
- Avoid unrelated changes.
- Only share manga pages you drew or have permission to share.
- Your contribution is released under the project's MIT License.
- Report any known issues.

## Bug reports and feature requests

Please use GitHub Issues to report bugs or suggest improvements.

Thank you for helping make MangaTool better!
