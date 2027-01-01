"""Translation settings window."""
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton)

from .. import translate

class Settings(QDialog):
    def __init__(self, parent, store):
        super().__init__(parent)
        self.setWindowTitle("Translation settings")
        self.setMinimumWidth(480)
        self.store = store
        form = QFormLayout(self)
        self.preset = QComboBox()
        self.preset.addItems(list(translate.PRESETS))
        self.url = QLineEdit(store.value("url", translate.PRESETS["Gemini"]))
        self.key = QLineEdit(store.value("key", ""), echoMode=QLineEdit.Password)
        self.model = QComboBox(editable=True)
        self.model.setEditText(store.value("model", ""))
        self.preset.setCurrentText(next((n for n, u in translate.PRESETS.items() if u == self.url.text()), "Gemini"))
        self.preset.currentTextChanged.connect(lambda n: (self.url.setText(translate.PRESETS[n]), self.key.clear(),
                                                          self.model.clear()))
        self.source = QComboBox()
        self.source.addItems(translate.SOURCES)
        self.source.setCurrentText(store.value("source", "Japanese"))
        self.target = QComboBox(editable=True)
        self.target.addItems(translate.TARGETS)
        self.target.setCurrentText(store.value("target", "English"))
        form.addRow("Translate from", self.source)
        form.addRow("Translate into", self.target)
        fetch = QPushButton("Load model list")
        fetch.clicked.connect(self.fetch)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        for label, w in (("Service", self.preset), ("Address", self.url), ("API key", self.key),
                         ("Model", self.model), ("", fetch)):
            form.addRow(label, w)
        note = QLabel("Online services receive the bubble text or pictures, and may charge you. A model on this "
                      "PC needs no key. Without the Japanese reader, pick a model that can see images. "
                      "The key is stored unencrypted on this PC.", wordWrap=True)
        form.addRow(note)
        form.addRow(buttons)

    def fetch(self):
        try:
            names = translate.models(self.url.text(), self.key.text())
        except Exception as e:
            return QMessageBox.warning(self, "mangatool", str(e))
        self.model.clear()
        self.model.addItems(names)
        self.model.showPopup()

    def accept(self):
        for k, v in (("url", self.url.text()), ("key", self.key.text()), ("model", self.model.currentText()),
                     ("source", self.source.currentText()), ("target", self.target.currentText() or "English")):
            self.store.setValue(k, v.strip())
        super().accept()

