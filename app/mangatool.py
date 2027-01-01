#!/usr/bin/env python3
"""Start mangatool. Run `python mangatool.py` and it sets itself up if needed.

    python mangatool.py              desktop app
    python mangatool.py ui           web UI (optional)
    python mangatool.py --help       all commands
    python mangatool.py setup        (re)install the private environment
    python mangatool.py setup --ocr  also install the Japanese reader (large download)

Errors and warnings are saved in logs/mangatool.log.

This file uses only the standard library, so it runs even on a Python that is too new
(or too empty) for the AI libraries. The program itself lives in the mtool folder.
"""
import contextlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
BOOT = ROOT / ".venv-boot"
READY = ENV / ".mangatool-ready"
PYTHON_VERSION = "3.13"  # every dependency ships builds for it; raise when they all support newer


LOG = ROOT / "logs" / "mangatool.log"


class Tee:
    """Show text in the window as usual, and also save each line with its time."""

    def __init__(self, stream, log, lock):
        self.stream, self.log, self.lock, self.line = stream, log, lock, ""

    def write(self, text):
        if self.stream:
            self.stream.write(text)
        with self.lock:
            *lines, self.line = (self.line + text).split("\n")
            for line in lines:
                line = line.split("\r")[-1].rstrip()
                if line and "gradio.live" not in line:  # never save a public share link
                    self.log.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + line + "\n")
            self.log.flush()
        return len(text)

    def flush(self):
        if self.stream:
            self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start_log(args):
    try:
        LOG.parent.mkdir(exist_ok=True)
        if LOG.exists() and LOG.stat().st_size > 1_000_000:  # keep it small: one old copy
            os.replace(LOG, LOG.with_suffix(".old.log"))
        log = open(LOG, "a", encoding="utf-8", errors="replace")
    except OSError:
        return  # read-only folder: run without a log
    log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} | {platform.platform()} | "
              f"Python {platform.python_version()} | {' '.join(args) or 'ui'} ===\n")
    lock = threading.Lock()
    sys.stdout, sys.stderr = Tee(sys.stdout, log, lock), Tee(sys.stderr, log, lock)


def env_python(env):
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def missing(modules):
    return [m for m in modules if importlib.util.find_spec(m) is None]


def find_uv():
    """uv can download the right Python by itself. Use the installed one, or fetch a private copy."""
    if shutil.which("uv"):
        return shutil.which("uv")
    exe = BOOT / ("Scripts/uv.exe" if os.name == "nt" else "bin/uv")
    if not exe.exists():
        subprocess.check_call([sys.executable, "-m", "venv", str(BOOT)])
        subprocess.check_call([str(env_python(BOOT)), "-m", "pip", "install", "-q", "uv"])
    return str(exe)


@contextlib.contextmanager
def one_setup_at_a_time():
    """A second window waits here. Two setups at once can wipe each other's packages."""
    with open(ROOT / ".setup.lock", "a") as f:
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(2)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        yield  # closing the file releases the lock, even after a crash


def setup(ocr=False, web=False):
    with one_setup_at_a_time():
        install_all(ocr, web)
    importlib.invalidate_caches()  # so this same process sees the new packages


def install_all(ocr, web):
    os.environ.setdefault("UV_LINK_MODE", "copy")  # no hardlink warning on a second drive
    own_env = sys.prefix != sys.base_prefix and Path(sys.prefix).resolve() != ENV.resolve()
    if ocr and own_env and not missing(["cv2", "numpy", "PIL"]):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "manga-ocr>=0.1.16"])
        return
    print("Setting up mangatool in", ENV)
    uv = find_uv()
    if not READY.exists():
        subprocess.check_call([uv, "venv", "--clear", "--python", PYTHON_VERSION, str(ENV)])
    install = [uv, "pip", "install", "--python", str(env_python(ENV))]
    subprocess.check_call(install + ["-r", str(ROOT / ("requirements-ui.txt" if web else "requirements.txt"))])
    if ocr:
        subprocess.check_call(install + ["--torch-backend", "auto", "manga-ocr>=0.1.16"])
    READY.touch()
    print("Setup finished.\n")


def update():
    """Only when asked: newer program files (git clones) and newer libraries, inside the tested version limits."""
    if (ROOT.parent / ".git").exists() and shutil.which("git"):
        subprocess.check_call(["git", "pull", "--ff-only"], cwd=ROOT.parent)
    else:
        print("Program files: download the newest ZIP from GitHub to update them. Updating libraries only.")
    private = READY.exists()
    py = str(env_python(ENV)) if private else sys.executable

    def has(module):
        code = f"import importlib.util as u, sys; sys.exit(not u.find_spec('{module}'))"
        return subprocess.call([py, "-c", code]) == 0

    command = [find_uv(), "pip", "install", "--python", py] if private else [py, "-m", "pip", "install"]
    command += ["--upgrade", "-r", str(ROOT / ("requirements-ui.txt" if has("gradio") else "requirements.txt"))]
    if has("manga_ocr"):
        command += ["manga-ocr>=0.1.16"] + (["--torch-backend", "auto"] if private else [])
    subprocess.check_call(command)
    print("Update finished.")


def agree(question):
    if not sys.stdin or not sys.stdin.isatty():
        return False
    return input(question + " [Y/n] ").strip().lower() in ("", "y", "yes")


def run_in_env(args):
    return subprocess.call([str(env_python(ENV)), str(Path(__file__).resolve())] + args)


def start(args):
    if args[:1] == ["setup"]:
        setup("--ocr" in args, "--web" in args)
        return 0
    if args[:1] == ["update"]:
        update()
        return 0
    inside = Path(sys.prefix).resolve() == ENV.resolve()
    if not inside:
        command = args[0] if args else "app"
        core = ["cv2", "numpy", "PIL"] + {"app": ["PySide6"], "ui": ["gradio"]}.get(command, [])
        wanted = core + (["onnxruntime"] if command in ("app", "ui", "detect", "devices") else [])
        if missing(wanted):
            if READY.exists():
                return run_in_env(args)
            print("Not installed for this Python: " + ", ".join(missing(wanted)))
            if agree("Set up a private environment now? (one time, needs internet)"):
                setup(web=command == "ui")
                return run_in_env(args)
            if missing(core):
                print("Cannot start. Run:  python mangatool.py setup")
                return 1
    else:  # an older private environment may lack the desktop or web packages
        need = {"app": "PySide6", "ui": "gradio"}.get(args[0] if args else "app")
        if need and missing([need]):
            setup(web=need == "gradio")
    from mtool.cli import main
    main(args)
    return 0


if __name__ == "__main__":
    double_clicked = len(sys.argv) == 1 and os.name == "nt"
    start_log(sys.argv[1:])
    try:
        code = start(sys.argv[1:])
    except KeyboardInterrupt:
        code = 130
    except subprocess.CalledProcessError as e:
        print("Setup failed:", e, "\nCheck your internet connection, then run:  python mangatool.py setup"
              "\nUbuntu / Debian may also need:  sudo apt install python3-venv")
        code = 1
    except Exception:
        import traceback
        traceback.print_exc()
        code = 1
    if code and double_clicked and sys.stdin and sys.stdin.isatty():
        input("Press Enter to close...")  # keep the window open so the message can be read
    sys.exit(code)
