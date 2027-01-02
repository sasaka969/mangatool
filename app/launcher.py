"""The first window: pick what to start. Standard library only."""
import os
import signal
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
running = []


def start(*args):
    running.append(subprocess.Popen([sys.executable, str(APP / "mangatool.py"), *args], cwd=APP,
                                    start_new_session=os.name != "nt"))


def busy():
    return any(p.poll() is None for p in running)


def stop_all():
    """Stop what this launcher started, including the processes those started."""
    for p in running:
        if p.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
            else:
                os.killpg(p.pid, signal.SIGTERM)


def open_path(path):
    if os.name == "nt":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def output():
    (APP / "output").mkdir(exist_ok=True)
    open_path(APP / "output")


ITEMS = (("Start desktop app", lambda: start()),
         ("Start web version", lambda: start("ui")),
         ("Install Japanese reader", lambda: start("setup", "--ocr")),
         ("Update", lambda: start("update")),
         ("Open web output folder", output),
         ("How to use", lambda: open_path(APP.parent / "README.md")))


def text_menu():
    while True:
        print("\nMangaTool")
        for n, (name, _) in enumerate(ITEMS, 1):
            print(f"  {n}. {name}")
        choice = input("Type a number (Enter to quit): ").strip()
        if not choice:
            return
        if choice.isdigit() and 1 <= int(choice) <= len(ITEMS):
            ITEMS[int(choice) - 1][1]()
            if running:
                running[-1].wait()


def window():
    import tkinter as tk
    from tkinter import messagebox
    root = tk.Tk()
    root.title("MangaTool")
    root.configure(bg="#0b0f19", padx=28, pady=20)
    root.resizable(False, False)
    tk.Label(root, text="MangaTool", font=("Segoe UI", 20, "bold"), bg="#0b0f19", fg="#f3f4f6").pack(pady=(0, 12))
    for n, (name, action) in enumerate(ITEMS):
        def click(action=action, name=name):
            if not (APP / ".venv" / ".mangatool-ready").exists() and busy():
                return messagebox.showinfo("MangaTool", "The first setup is still running. Wait for it to finish "
                                           "in the black window.")
            if name in ("Update", "Install Japanese reader") and busy():
                return messagebox.showinfo("MangaTool", "Close the app and web version first.")
            action()
        tk.Button(root, text=name, command=click, width=26, pady=6, relief="flat", font=("Segoe UI", 11),
                  bg="#f97316" if n < 2 else "#374151", fg="white",
                  activebackground="#ea580c", activeforeground="white").pack(pady=3)
    tk.Label(root, text="Messages show in the black window.", bg="#0b0f19", fg="#9ca3af").pack(pady=(10, 0))
    def close():
        if busy():
            answer = messagebox.askyesnocancel("MangaTool", "The app or web version is still running. Stop it too?")
            if answer is None:
                return
            if answer:
                stop_all()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    root.mainloop()


if __name__ == "__main__":
    try:
        window()
    except Exception as e:  # no tkinter or no screen: a plain menu still works
        print("Window not available:", e)
        text_menu()
