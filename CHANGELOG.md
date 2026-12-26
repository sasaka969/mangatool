# Changelog

## 0.2.1

- Errors, warnings and messages are saved to `logs/mangatool.log`.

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
