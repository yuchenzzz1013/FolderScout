import sys

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from folder_scout.ui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("FolderScout")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
