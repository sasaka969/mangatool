"""A slow task on its own thread."""
from PySide6.QtCore import QThread, Signal

class Job(QThread):
    done, failed = Signal(object), Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn())
        except BaseException as e:  # includes SystemExit from the engine
            self.failed.emit(str(e))

