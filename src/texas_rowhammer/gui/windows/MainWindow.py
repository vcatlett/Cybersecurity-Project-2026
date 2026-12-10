import codecs
import os
import re
import shlex
import shutil
import signal
from pathlib import Path

from PyQt6.QtCore import QProcess, QSettings, Qt, QTimer
from PyQt6.QtGui import QFontDatabase, QTextCursor
from PyQt6.QtWidgets import ( 
    QComboBox, QDockWidget, QFileDialog, QHBoxLayout, QLabel, QMainWindow, 
    QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

from texas_rowhammer.util.llama import default_llama_cli, is_listable_model
from texas_rowhammer.gui.widgets.chat import ChatInput, ChatView
from texas_rowhammer.gui.dialog.SettingsDialog import SettingsDialog

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
MARKER = "\n> "
HOLD = len(MARKER)
SETTLE_MS = 250

IDLE, LOADING, READY, GENERATING = range(4)
STATUS = {
    IDLE: "No model loaded", 
    LOADING: "Loading model…",
    READY: "Ready", 
    GENERATING: "Generating…"
    }

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Texas Rowhammer")
        self.resize(950, 720)
        self.settings = QSettings("llama-chat", "llama-chat")

        self.proc = None
        self.state = IDLE
        self.buf = ""
        self.reply_started = False
        self.out_dec = self.err_dec = None

        self.settle = QTimer(self)
        self.settle.setSingleShot(True)
        self.settle.setInterval(SETTLE_MS)
        self.settle.timeout.connect(self._on_prompt_ready)

        self.model_box = QComboBox()
        self.model_box.setMinimumContentsLength(35)
        self.model_box.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        folder_btn = QPushButton("Folder…")
        folder_btn.setToolTip("Choose a folder to scan for .gguf models")
        folder_btn.clicked.connect(self.choose_folder)
        file_btn = QPushButton("File…")
        file_btn.setToolTip("Pick a single .gguf file")
        file_btn.clicked.connect(self.choose_file)
        self.load_btn = QPushButton("Load")
        self.load_btn.clicked.connect(self.load_model)
        settings_btn = QPushButton("Settings…")
        settings_btn.clicked.connect(self.open_settings)

        top = QHBoxLayout()
        top.addWidget(QLabel("Model:"))
        top.addWidget(self.model_box, 1)
        for b in (folder_btn, file_btn, self.load_btn, settings_btn):
            top.addWidget(b)

        self.chat = ChatView()
        self.input = ChatInput()
        self.input.setFixedHeight(90)
        self.input.setPlaceholderText(
            "Type a message — Enter to send, Shift+Enter for a new line")
        self.input.submitted.connect(self.send)

        self.send_btn = QPushButton("Send")
        self.send_btn.clicked.connect(self.send)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_generation)
        self.stop_btn.setVisible(os.name != "nt")   # SIGINT isn't available on Windows
        self.new_btn = QPushButton("New chat")
        self.new_btn.setToolTip("Restart the model with an empty conversation")
        self.new_btn.clicked.connect(self.load_model)

        btns = QVBoxLayout()
        for b in (self.send_btn, self.stop_btn, self.new_btn):
            btns.addWidget(b)
        btns.addStretch()
        bottom = QHBoxLayout()
        bottom.addWidget(self.input, 1)
        bottom.addLayout(btns)

        central = QWidget()
        lay = QVBoxLayout(central)
        lay.addLayout(top)
        lay.addWidget(self.chat, 1)
        lay.addLayout(bottom)
        self.setCentralWidget(central)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.log_dock = QDockWidget("llama-cli log", self)
        self.log_dock.setWidget(self.log)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.log_dock)
        self.log_dock.hide()
        self.menuBar().addMenu("&View").addAction(self.log_dock.toggleViewAction())

        self._populate_models()
        self._set_state(IDLE)
        if not self.settings.value("llama_cli", default_llama_cli(), type=str):
            self.chat.add_note("llama-cli wasn't found on your PATH — "
                               "set its location in Settings.")

    def _populate_models(self, select=None):
        folder = self.settings.value("/srv/models/", "", type=str)
        found = []
        if folder and os.path.isdir(folder):
            found = [str(p) for p in sorted(Path(folder).rglob("*.gguf"))
                     if is_listable_model(p)]
        last = self.settings.value("last_model", "", type=str)
        for extra in (last, select):
            if extra and extra not in found and os.path.isfile(extra):
                found.append(extra)

        self.model_box.clear()
        for p in found:
            try:
                label = str(Path(p).relative_to(folder)) if folder else p
            except ValueError:
                label = p
            self.model_box.addItem(label, p)
            self.model_box.setItemData(self.model_box.count() - 1, p,
                                       Qt.ItemDataRole.ToolTipRole)
        i = self.model_box.findData(select or last)
        if i >= 0:
            self.model_box.setCurrentIndex(i)

    def choose_folder(self):
        start = self.settings.value("model_dir", str(Path.home()), type=str)
        d = QFileDialog.getExistingDirectory(self, "Choose models folder", start)
        if d:
            self.settings.setValue("model_dir", os.path.normpath(d))
            self._populate_models()

    def choose_file(self):
        start = self.settings.value("model_dir", str(Path.home()), type=str)
        f, _ = QFileDialog.getOpenFileName(
            self, "Choose a GGUF model", start, "GGUF models (*.gguf);;All files (*)")
        if f:
            self._populate_models(select=os.path.normpath(f))

    def open_settings(self):
        if SettingsDialog(self.settings, self).exec() and self.state != IDLE:
            self.chat.add_note("Settings saved — click Load to apply them.")


    def load_model(self):
        model = self.model_box.currentData()
        if not model:
            QMessageBox.information(self, "No model", "Choose a .gguf model first.")
            return
        cli = self.settings.value("llama_cli", default_llama_cli(), type=str)
        if not cli or not (os.path.isfile(cli) or shutil.which(cli)):
            QMessageBox.warning(self, "llama-cli not found",
                                "Set the path to llama-cli in Settings.")
            self.open_settings()
            return

        args = ["-m", model, "--simple-io",
                "-ngl", str(self.settings.value("ngl", 99, type=int))]
        ctx = self.settings.value("ctx", 4096, type=int)
        if ctx:
            args += ["-c", str(ctx)]
        sysprompt = self.settings.value("system_prompt", "", type=str).strip()
        if sysprompt:
            args += ["-sys", sysprompt]
        try:
            args += shlex.split(self.settings.value("extra_args", "", type=str),
                                posix=os.name != "nt")
        except ValueError as e:
            QMessageBox.warning(self, "Bad extra arguments", str(e))
            return

        self._kill_process()
        self.settings.setValue("last_model", model)
        self.log.appendPlainText("\n$ " + " ".join(shlex.quote(a) for a in [cli] + args))

        self.out_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.err_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.buf = ""
        self.proc = QProcess(self)
        self.proc.readyReadStandardOutput.connect(self._on_stdout)
        self.proc.readyReadStandardError.connect(self._on_stderr)
        self.proc.finished.connect(self._on_finished)
        self.proc.errorOccurred.connect(self._on_error)

        self.chat.clear()
        self.chat.add_note(f"Loading {os.path.basename(model)}…")
        self.setWindowTitle(f"llama chat — {os.path.basename(model)}")
        self._set_state(LOADING)
        self.proc.start(cli, args)

    def _kill_process(self):
        self.settle.stop()
        if self.proc is None:
            return
        p, self.proc = self.proc, None
        p.blockSignals(True)
        p.kill()
        p.waitForFinished(3000)
        p.deleteLater()

    def _append_log(self, text):
        self.log.moveCursor(QTextCursor.MoveOperation.End)
        self.log.insertPlainText(text)
        self.log.moveCursor(QTextCursor.MoveOperation.End)

    def _on_stderr(self):
        text = ANSI_RE.sub("", self.err_dec.decode(
            bytes(self.proc.readAllStandardError()))).replace("\r", "")
        self._append_log(text)
        if self.state == LOADING:
            lines = [l for l in text.splitlines() if l.strip()]
            if lines:
                self.statusBar().showMessage("Loading… " + lines[-1][:120])

    def _on_stdout(self):
        text = ANSI_RE.sub("", self.out_dec.decode(
            bytes(self.proc.readAllStandardOutput()))).replace("\r", "")
        if not text:
            return
        self.settle.stop()
        if self.state == LOADING:
            self._append_log(text)
        self.buf += text
        if self.state == GENERATING and len(self.buf) > HOLD:
            self._emit_reply(self.buf[:-HOLD])
            self.buf = self.buf[-HOLD:]
        if ("\n" + self.buf).endswith(MARKER):
            self.settle.start()

    def _emit_reply(self, text):
        if not self.reply_started:
            text = text.lstrip()
            if not text:
                return
            self.reply_started = True
        self.chat.add_text(text)

    def _on_prompt_ready(self):
        tail, self.buf = self.buf, ""
        if self.state == LOADING:
            self.chat.add_note("Model ready — say hello.")
            self._set_state(READY)
            self.input.setFocus()
        elif self.state == GENERATING:
            tail = tail[:-len(MARKER)] if tail.endswith(MARKER) else tail[:-2]
            self._emit_reply(tail.rstrip())
            self._set_state(READY)
            self.input.setFocus()

    def _on_finished(self, code, _status):
        was = self.state
        self.settle.stop()
        self.proc = None
        self._set_state(IDLE)
        self.chat.add_note(f"llama-cli exited (code {code}). "
                           "Check View → llama-cli log for details.")
        if was == LOADING or code != 0:
            self.log_dock.show()

    def _on_error(self, err):
        if err == QProcess.ProcessError.FailedToStart:
            self.proc = None
            self._set_state(IDLE)
            QMessageBox.critical(self, "Couldn't start llama-cli",
                                 "Check the llama-cli path in Settings.")

    def send(self):
        if self.state != READY or self.proc is None:
            return
        text = self.input.toPlainText().strip()
        if not text:
            return
        self.input.clear()
        self.chat.start_message("You", "#2a7ae2")
        self.chat.add_text(text)
        self.chat.start_message("Assistant", "#2e9d55")

        lines = [l + " " if l.endswith(("\\", "/")) else l for l in text.split("\n")]
        payload = "\\\n".join(lines) + "\n"

        self.reply_started = False
        self.buf = ""
        self._set_state(GENERATING)
        self.proc.write(payload.encode("utf-8"))

    def stop_generation(self):
        if self.state != GENERATING or self.proc is None or self.settle.isActive():
            return
        os.kill(int(self.proc.processId()), signal.SIGINT)
        self.stop_btn.setEnabled(False)

    def _set_state(self, s):
        self.state = s
        self.send_btn.setEnabled(s == READY)
        self.stop_btn.setEnabled(s == GENERATING)
        self.new_btn.setEnabled(s in (READY, GENERATING))
        self.load_btn.setEnabled(s != LOADING)
        self.statusBar().showMessage(STATUS[s])

    def closeEvent(self, e):
        self._kill_process()
        super().closeEvent(e)