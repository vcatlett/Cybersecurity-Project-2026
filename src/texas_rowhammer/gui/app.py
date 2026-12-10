import sys
import warnings

from PyQt6.QtWidgets import QApplication

from texas_rowhammer.gui.windows.MainWindow import MainWindow
from texas_rowhammer.util.config import Config


def launch():
    config = Config()
    app = QApplication(sys.argv)
    window_Main = MainWindow()
    window_Main.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    launch()