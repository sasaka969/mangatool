# Changelog

## 0.3.0

- New Windows desktop app; the web version still works.
- One launcher (`MangaTool.bat`) with an Update button. Program files moved to `app/`.
- Installed / CPU panel in both versions.
- Open many pages or a CBZ, move text by hand, brush cleanup, reading order, optional AI translation.
- Less freezing and disk writing; better zoom, panning and Japanese reading.

## 0.2.4

### Added
- `♥`, `♪`, `~` and other characters missing from your font are borrowed from another font.

## 0.2.3

### Added
- **Font** menu in the web page listing every font in `fonts/`.

### Changed
- CC Wild Words or Anime Ace are used by default when you have them in `fonts/`.
- A long dash is written as `--`, because many comic fonts lack that character.

## 0.2.2

### Fixed
- The **Draw here** box could stay loading for ever after adding a drawn bubble or splitting one, and the next line could be lost. The program no longer writes the page back into the box.

### Changed
- Red lines that were already used stay on screen and are ignored. **Undo** or the eraser removes them.
- Drawing the same spot again shows a warning until the old line is removed.

### Added
- Detailed user guide (`docs/GUIDE.md`).
- A test for the new line handling.

## 0.2.1

### Added
- Log file `logs/mangatool.log` with date and time: messages, warnings, errors and crash details, including warnings shown in the browser.
- Each run starts with your system, Python version and command.
- The log is limited to about 1 MB, with one older copy. Public share links are not saved.

## 0.2.0

- Start with `python mangatool.py`, `run.bat` or `run.sh`; automatic setup of a private environment.
- Works for users on a very new Python: setup fetches Python 3.13 by itself.
- Faster: cached text fitting, parallel folder rendering, quicker row scanning.
- Better Auto split (several ways to find the join) and a new Undo split button.
- Missed clicks and drawing mistakes now show a warning without clearing your work.
- Lossless PNG in the web UI. Falls back to the classic detector if the AI one is unavailable.
- Code reorganised into the `mtool/` package; `--version` added.

## 0.1.0

- First public version (single `mangatool.py` file).
