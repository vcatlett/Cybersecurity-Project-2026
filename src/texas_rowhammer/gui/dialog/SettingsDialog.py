import os
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, 
    QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout,
)
from texas_rowhammer.util.llama import default_llama_cli


class SettingsDialog(QDialog):
    def __init__(self, s: QSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.s = s
        form = QFormLayout()

        self.cli = QLineEdit(s.value("llama_cli", default_llama_cli(), type=str))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.cli)
        row.addWidget(browse)
        form.addRow("llama-cli path:", row)

        self.ngl = QSpinBox()
        self.ngl.setRange(0, 999)
        self.ngl.setValue(s.value("ngl", 99, type=int))
        form.addRow("GPU layers (-ngl):", self.ngl)

        self.ctx = QSpinBox()
        self.ctx.setRange(0, 1_048_576)
        self.ctx.setSingleStep(1024)
        self.ctx.setSpecialValueText("model default")
        self.ctx.setValue(s.value("ctx", 4096, type=int))
        form.addRow("Context size (-c):", self.ctx)

        self.sys = QPlainTextEdit(s.value("system_prompt", "", type=str))
        self.sys.setFixedHeight(80)
        form.addRow("System prompt:", self.sys)

        self.extra = QLineEdit(s.value("extra_args", "", type=str))
        self.extra.setPlaceholderText("e.g. --temp 0.7 -t 8 --top-p 0.9")
        form.addRow("Extra arguments:", self.extra)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(QLabel("Changes apply the next time a model is loaded."))
        lay.addWidget(buttons)
        self.resize(560, 0)

    def _browse(self):
        f, _ = QFileDialog.getOpenFileName(self, "Locate llama-cli",
                                           os.path.dirname(self.cli.text()))
        if f:
            self.cli.setText(os.path.normpath(f))

    def _save(self):
        self.s.setValue("llama_cli", self.cli.text().strip())
        self.s.setValue("ngl", self.ngl.value())
        self.s.setValue("ctx", self.ctx.value())
        self.s.setValue("system_prompt", self.sys.toPlainText())
        self.s.setValue("extra_args", self.extra.text())
        self.accept()