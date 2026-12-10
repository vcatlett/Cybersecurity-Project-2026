from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PyQt6.QtWidgets import QPlainTextEdit, QTextEdit


class ChatInput(QPlainTextEdit):
    submitted = pyqtSignal()
    def keyPressEvent(self, e):
        if (e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and not e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self.submitted.emit()
            return
        super().keyPressEvent(e)


class ChatView(QTextEdit):
    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        f = self.font()
        f.setPointSize(f.pointSize() + 1)
        self.setFont(f)

    def _insert(self, text, fmt):
        sb = self.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 4
        c = QTextCursor(self.document())
        c.movePosition(QTextCursor.MoveOperation.End)
        c.insertText(text, fmt)
        if at_bottom:
            sb.setValue(sb.maximum())

    def _gap(self):
        return "" if self.document().isEmpty() else "\n\n"

    def start_message(self, who, color):
        fmt = QTextCharFormat()
        fmt.setFontWeight(QFont.Weight.Bold)
        fmt.setForeground(QColor(color))
        self._insert(self._gap() + who + "\n", fmt)

    def add_text(self, text):
        if text:
            self._insert(text, QTextCharFormat())

    def add_note(self, text):
        fmt = QTextCharFormat()
        fmt.setFontItalic(True)
        fmt.setForeground(QColor("gray"))
        self._insert(self._gap() + text, fmt)