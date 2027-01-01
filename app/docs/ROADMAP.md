# Where to add things

`mtool/app.py` window and menus; `mtool/gui/` one file each for canvas, moving text, text actions, export, settings, pages.
The engine (`mtool/*.py`) has no UI code.

# Roadmap (handoff notes: start here in a new session)

Done in 0.3.0: desktop app (`mtool/app.py`), repo layout fix. Status: tested on Linux offscreen with the classic detector; not yet tried on Windows, with the AI model or OCR.

Next, in order:
1. Run the app on real pages and fix what breaks.
2. Done in 0.4.0: cleanup brush and LaMa (the real model is not yet tried; only a stand-in in tests).
3. Done in 0.5.0 (not yet tried against a real service): translation through the user's own API key or a local model, with page context.
4. PSD export with layers; PDF import and export.
5. Desktop parity with web: line split, undo split, outline and rotation controls, detector choice, right-to-left switch.
6. Packaged installer (PyInstaller) so no Python is needed.

Ideas came from looking at retcom, OCR-Cleaner, Koharu and Lumina. No code was copied.
