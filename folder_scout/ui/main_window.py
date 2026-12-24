import os

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from .. import face_database, face_index
from ..scanner import list_drives
from ..workers import (
    FaceDatabaseWorker,
    FaceMatchWorker,
    FolderClassifyWorker,
    FolderSimilarityWorker,
    KeywordDbSearchWorker,
    WarmupWorker,
)

DEFAULT_TOP_N = 5

# 查询时接受的视频扩展名
QUERY_VIDEO_EXTS = (".mp4",)


def _first_video_from_urls(mime) -> str:
    """从拖拽数据里取出第一个视频文件路径，没有则返回空串。"""
    if not mime.hasUrls():
        return ""
    for u in mime.urls():
        p = u.toLocalFile()
        if p and os.path.splitext(p)[1].lower() in QUERY_VIDEO_EXTS:
            return p
    return ""


class DropVideoEdit(QLineEdit):
    """只读输入框，但可以接收拖进来的视频文件。"""

    videoDropped = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

    def _acceptable(self, e) -> bool:
        if not e.mimeData().hasUrls():
            return False
        return any(
            os.path.splitext(u.toLocalFile())[1].lower() in QUERY_VIDEO_EXTS
            for u in e.mimeData().urls()
            if u.toLocalFile()
        )

    def dragEnterEvent(self, e):
        if self._acceptable(e):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dragMoveEvent(self, e):
        if self._acceptable(e):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dropEvent(self, e):
        path = _first_video_from_urls(e.mimeData())
        if path:
            e.acceptProposedAction()
            self.videoDropped.emit(path)
        else:
            e.ignore()


class ElidedLabel(QLabel):
    """单行状态文字：宽度不够时省略显示，完整内容保留在 tooltip 中。"""

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self._full_text = ""
        self.setText(text)

    def setText(self, text):
        self._full_text = str(text)
        self.setToolTip(self._full_text)
        self._apply_elide()

    def text(self):
        return self._full_text

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_elide()

    def _apply_elide(self):
        if not hasattr(self, "_full_text"):
            return
        width = max(0, self.width() - 2)
        shown = self.fontMetrics().elidedText(
            self._full_text, Qt.TextElideMode.ElideRight, width
        )
        QLabel.setText(self, shown)


class NavButton(QPushButton):
    """侧边栏导航项：图标、标题和可动态更新的数量徽标。"""

    def __init__(self, icon: str, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("navItem")
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(38)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 0, 9, 0)
        lay.setSpacing(9)
        self.icon_label = QLabel(icon)
        self.icon_label.setObjectName("navIcon")
        self.icon_label.setFixedWidth(18)
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("navText")
        self.badge_label = QLabel("")
        self.badge_label.setObjectName("navBadge")
        self.badge_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge_label.setMinimumWidth(20)
        self.badge_label.setFixedHeight(18)
        self.badge_label.setVisible(False)
        for label in (self.icon_label, self.title_label, self.badge_label):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(self.icon_label)
        lay.addWidget(self.title_label)
        lay.addStretch(1)
        lay.addWidget(self.badge_label)
        self.toggled.connect(self._paint_state)
        self._paint_state(False)

    def _paint_state(self, checked: bool):
        color = "#2b6cff" if checked else "#56565c"
        self.icon_label.setStyleSheet(f"color: {color}; background: transparent;")
        self.title_label.setStyleSheet(
            "color: %s; background: transparent; font-weight: %s;"
            % (color, "600" if checked else "500")
        )

    def set_badge(self, text: str):
        self.badge_label.setText(str(text))
        self.badge_label.setVisible(bool(str(text)))


class SidebarNav(QWidget):
    """参考稿风格的侧边导航，保留 QTabWidget 常用的索引接口。"""

    currentChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(3)
        self._buttons = []
        self._titles = []
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._group.idClicked.connect(self._on_clicked)
        self._current = -1

    def addItem(self, icon: str, title: str) -> int:
        index = len(self._buttons)
        btn = NavButton(icon, title)
        btn.setProperty("navIndex", index)
        self._group.addButton(btn, index)
        self._buttons.append(btn)
        self._titles.append(title)
        self._lay.addWidget(btn)
        return index

    def _on_clicked(self, index: int):
        if index == self._current:
            return
        self._current = index
        self.currentChanged.emit(index)

    def setCurrentIndex(self, index: int):
        if index < 0 or index >= len(self._buttons):
            return
        if index == self._current:
            self._buttons[index].setChecked(True)
            return
        self._buttons[index].setChecked(True)
        self._current = index
        self.currentChanged.emit(index)

    def clearSelection(self):
        """让顶部搜索结果显示态没有侧栏高亮，同时不触发页面切换。"""
        self._group.setExclusive(False)
        for btn in self._buttons:
            btn.setChecked(False)
        self._group.setExclusive(True)
        self._current = -1

    def currentIndex(self) -> int:
        return self._current

    def count(self) -> int:
        return len(self._buttons)

    def tabText(self, index: int) -> str:
        return self._titles[index]

    def set_badge(self, index: int, text: str):
        if 0 <= index < len(self._buttons):
            self._buttons[index].set_badge(text)


STYLE = """
QMainWindow, QWidget#central { background: #f5f5f7; }
QWidget { color: #1d1d1f; font-family: "Microsoft YaHei UI"; font-size: 13px; }

/* 顶部品牌栏 */
QFrame#topBar { background: #ffffff; border: none; border-bottom: 1px solid rgba(60,60,67,0.12); }
QLabel#brandLogo {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #2b6cff, stop:1 #4c9aff);
    color: #ffffff; font-size: 11px; font-weight: 800; border-radius: 8px;
}
QLabel#brandName { font-size: 14px; font-weight: 700; color: #1d1d1f; }
QLabel#brandVersion {
    color: #8e8e93; font-size: 10px; font-weight: 600;
    border: 1px solid rgba(60,60,67,0.14); border-radius: 5px; padding: 1px 5px;
}
QFrame#globalSearch {
    background: #ffffff; border: 1px solid rgba(60,60,67,0.17); border-radius: 10px;
}
QFrame#globalSearch:focus-within { border: 1px solid #2b6cff; }
QLabel#globalSearchIcon { color: #8e8e93; font-size: 16px; background: transparent; }
QLineEdit#globalSearchInput {
    background: transparent; border: none; padding: 0 2px; font-size: 13px; color: #1d1d1f;
}
QPushButton#globalSearchBtn {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #2b6cff, stop:1 #1f5eff);
    color: #ffffff; border: none; border-radius: 7px; padding: 4px 11px;
    min-height: 20px; font-size: 12px; font-weight: 600;
}
QPushButton#globalSearchBtn:hover { background: #1f5eff; }
QLabel#topMeta { color: #8e8e93; font-size: 11px; }

/* 左侧导航 */
QFrame#sidebar {
    background: #f2f2f7; border: none; border-right: 1px solid rgba(60,60,67,0.10);
}
QLabel#navSection {
    color: #8e8e93; font-size: 10px; font-weight: 600; padding: 8px 10px 3px 10px;
}
QPushButton#navItem {
    background: transparent; border: none; border-left: 3px solid transparent;
    border-radius: 8px; padding: 0; text-align: left; min-height: 36px;
}
QPushButton#navItem:hover { background: rgba(60,60,67,0.05); }
QPushButton#navItem:checked {
    background: rgba(43,108,255,0.10); border-left: 3px solid #2b6cff;
}
QLabel#navIcon { font-size: 17px; font-weight: 600; background: transparent; }
QLabel#navText { font-size: 13px; background: transparent; }
QLabel#navBadge {
    background: #2b6cff; color: #ffffff; border-radius: 9px;
    padding: 0 6px; font-size: 10px; font-weight: 700;
}
QFrame#sideDivider { background: rgba(60,60,67,0.12); border: none; }
QFrame#capCard {
    background: #ffffff; border: 1px solid rgba(60,60,67,0.10); border-radius: 11px;
}
QLabel#capTitle { color: #6e6e73; font-size: 11px; background: transparent; }
QLabel#capValue { color: #1d1d1f; font-size: 11px; font-weight: 600; background: transparent; }
QLabel#capCaption { color: #8e8e93; font-size: 10px; background: transparent; }
QLabel#sideStatus { color: #6e6e73; font-size: 11px; background: transparent; }
QLabel#statusDot { font-size: 10px; background: transparent; }

/* 工作区和页标题 */
QFrame#content { background: #f5f5f7; border: none; }
QLabel#pageTitle { font-size: 23px; font-weight: 700; color: #1d1d1f; }
QLabel#pageSubtitle { font-size: 12px; color: #6e6e73; }
QLabel#sectionTitle { color: #1d1d1f; font-size: 12.5px; font-weight: 600; }
QLabel#hint { color: #8e8e93; font-size: 11px; }
QLabel#dbTitle { font-size: 23px; font-weight: 700; color: #1d1d1f; }
QLabel#dbMeta { color: #8e8e93; font-size: 11px; }
QLabel#dbDetailTitle { color: #1d1d1f; font-size: 13px; font-weight: 600; }
QLabel#modePill {
    color: #1f8a3a; background: rgba(52,199,89,0.12);
    border-radius: 9px; padding: 3px 9px; font-size: 10px; font-weight: 600;
}
QLabel#gpuPill {
    color: #2b6cff; background: rgba(43,108,255,0.09);
    border-radius: 8px; padding: 2px 8px; font-size: 10px; font-weight: 600;
}
QLabel#resultTitle { font-size: 13px; font-weight: 600; color: #1d1d1f; }
QLabel#resultCount { font-size: 11px; color: #8e8e93; }

/* 卡片和按钮 */
QFrame#card {
    background: #ffffff; border: 1px solid rgba(60,60,67,0.10); border-radius: 12px;
}
QFrame#statCard {
    background: #ffffff; border: 1px solid rgba(60,60,67,0.10); border-radius: 12px;
}
QPushButton {
    background: #ffffff; border: 1px solid rgba(60,60,67,0.14); border-radius: 8px;
    padding: 7px 14px; color: #1d1d1f; font-size: 12px; font-weight: 600;
}
QPushButton:hover { background: #f7f7fa; border-color: rgba(60,60,67,0.22); }
QPushButton:pressed { background: #ececf1; }
QPushButton:disabled { color: #a1a1a6; background: #f5f5f7; border-color: rgba(60,60,67,0.08); }
QPushButton#primary {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #2b6cff, stop:1 #1f5eff);
    border: 1px solid transparent; color: #ffffff; font-weight: 600;
}
QPushButton#primary:hover { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3b7aff, stop:1 #1a55f0); }
QPushButton#primary:disabled { background: #bfd3ff; border-color: transparent; color: #ffffff; }
QPushButton#stopButton {
    color: #b25e00; background: rgba(255,149,0,0.12); border: 1px solid rgba(255,149,0,0.24);
}
QPushButton#stopButton:hover { background: rgba(255,149,0,0.18); }
QPushButton#stopButton:disabled { color: #c7b69d; background: #f8f5ef; border-color: #eee5d8; }
QPushButton#dangerButton {
    color: #c92a20; background: rgba(255,59,48,0.07); border: 1px solid rgba(255,59,48,0.18);
}
QPushButton#driveChip {
    background: #ffffff; border: 1px solid rgba(60,60,67,0.14); border-radius: 10px;
    padding: 8px 16px; font-weight: 600; color: #6e6e73; font-family: "Consolas";
}
QPushButton#driveChip:hover { border-color: rgba(43,108,255,0.35); }
QPushButton#driveChip:checked {
    background: rgba(43,108,255,0.08); border: 1px solid rgba(43,108,255,0.46); color: #2b6cff;
}

/* 输入控件 */
QLineEdit#keyword, QLineEdit#globalSearchInput {
    color: #1d1d1f; selection-background-color: #cfe0ff; selection-color: #1d1d1f;
}
QLineEdit#keyword {
    background: #ffffff; border: 1px solid rgba(60,60,67,0.16); border-radius: 10px;
    padding: 8px 12px; font-size: 13px;
}
QLineEdit#keyword:focus { border: 1px solid #2b6cff; }
QLineEdit#queryDrop {
    background: #fbfcff; border: 1.5px dashed #c7c7cc; border-radius: 11px;
    padding: 8px 14px; min-height: 46px; font-size: 13px; color: #3a3a3c;
}
QLineEdit#queryDrop:focus { border: 1.5px dashed #2b6cff; }
QComboBox, QSpinBox, QDoubleSpinBox {
    background: #ffffff; border: 1px solid rgba(60,60,67,0.16); border-radius: 8px;
    padding: 5px 9px; min-height: 18px; color: #1d1d1f; font-size: 12px;
}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color: rgba(60,60,67,0.26); }
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #2b6cff; }
QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border; subcontrol-position: top right;
    width: 18px; height: 50%; border: none; background: transparent;
}
QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border; subcontrol-position: bottom right;
    width: 18px; height: 50%; border: none; background: transparent;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover,
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {
    background: #f2f4f8;
}
QComboBox QAbstractItemView {
    background: #ffffff; border: 1px solid rgba(60,60,67,0.14);
    selection-background-color: #eaf2ff; selection-color: #1d1d1f; outline: none;
}
QCheckBox { spacing: 7px; color: #3a3a3c; font-size: 12px; }
QCheckBox::indicator { width: 16px; height: 16px; }

/* 统计和进度 */
QLabel#statIcon {
    border-radius: 8px; padding: 3px; font-size: 12px; font-weight: 700;
    min-width: 20px; min-height: 20px;
}
QLabel#statIcon[tone="blue"] { background: rgba(43,108,255,0.10); color: #2b6cff; }
QLabel#statIcon[tone="green"] { background: rgba(52,199,89,0.12); color: #1f8a3a; }
QLabel#statIcon[tone="orange"] { background: rgba(255,149,0,0.12); color: #b25e00; }
QLabel#statIcon[tone="red"] { background: rgba(255,59,48,0.10); color: #c92a20; }
QLabel#statIcon[tone="purple"] { background: rgba(175,82,222,0.12); color: #8e3cc0; }
QLabel#statValue { color: #1d1d1f; font-size: 20px; font-weight: 700; background: transparent; }
QLabel#statValue[tone="green"] { color: #1f8a3a; }
QLabel#statValue[tone="orange"] { color: #c06a00; }
QLabel#statValue[tone="red"] { color: #c92a20; }
QLabel#statCaption { color: #8e8e93; font-size: 10.5px; background: transparent; }
QProgressBar {
    background: #e5e5ea; border: none; border-radius: 4px; color: transparent; text-align: center;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2b6cff, stop:1 #5ac8fa);
    border-radius: 4px;
}

/* 表格 */
QTableWidget#results, QTableWidget#dbFolders {
    background: #ffffff; border: 1px solid rgba(60,60,67,0.10); border-radius: 12px;
    gridline-color: transparent; outline: none; selection-background-color: #edf4ff;
    selection-color: #1d1d1f; alternate-background-color: #ffffff;
}
QTableWidget#dbVideos {
    background: #ffffff; border: none; border-radius: 8px; gridline-color: transparent;
    outline: none; selection-background-color: #edf4ff; selection-color: #1d1d1f;
}
QTableWidget#results::item, QTableWidget#dbFolders::item, QTableWidget#dbVideos::item {
    padding: 6px 9px; border-bottom: 1px solid rgba(60,60,67,0.055);
}
QTableWidget#results::item:selected, QTableWidget#dbFolders::item:selected,
QTableWidget#dbVideos::item:selected { background: #edf4ff; color: #1d1d1f; }
QHeaderView::section {
    background: #fafafa; color: #6e6e73; border: none;
    border-bottom: 1px solid rgba(60,60,67,0.10);
    padding: 9px 10px; font-size: 11px; font-weight: 600;
}
QTableCornerButton::section { background: #fafafa; border: none; }
QSplitter::handle { background: #ececf0; }
QSplitter::handle:horizontal { width: 9px; }

/* 图例、对话框 */
QLabel#legendReady { color: #1f8a3a; font-size: 11px; }
QLabel#legendNoFace { color: #b25e00; font-size: 11px; }
QLabel#legendFailed { color: #c92a20; font-size: 11px; }
QToolTip {
    background: #1d1d1f; color: #ffffff; border: none; padding: 5px 7px; border-radius: 5px;
}
QMenu { background: #ffffff; border: 1px solid rgba(60,60,67,0.16); padding: 4px; }
QMenu::item { padding: 6px 22px 6px 12px; border-radius: 5px; }
QMenu::item:selected { background: #eaf2ff; color: #1d1d1f; }

/* 底部状态栏 */
QFrame#statusBar {
    background: #ffffff; border: none; border-top: 1px solid rgba(60,60,67,0.12);
}
QLabel#status { color: #6e6e73; font-size: 11px; background: transparent; padding: 0; }
"""


class CoverageBar(QWidget):
    """用一条堆叠条展示文件夹状态分布，纯 Qt 绘制，不依赖图表库。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._segments = []
        self.setMinimumHeight(24)
        self.setMaximumHeight(24)

    def set_counts(self, ready: int, no_face: int, failed: int) -> None:
        self._segments = [
            (max(0, int(ready)), QColor("#22c55e")),
            (max(0, int(no_face)), QColor("#f59e0b")),
            (max(0, int(failed)), QColor("#ef4444")),
        ]
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 7, 7)
        p.fillPath(path, QBrush(QColor("#e5e7eb")))
        total = sum(n for n, _ in self._segments)
        if total <= 0:
            return
        p.setClipPath(path)
        x = rect.x()
        for n, color in self._segments:
            if n <= 0:
                continue
            w = rect.width() * n / total
            p.fillRect(QRectF(x, rect.y(), w + 0.3, rect.height()), color)
            x += w
        p.end()


class VolumeBarsWidget(QWidget):
    """每个已建库磁盘的文件夹数量横向条形图。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._volumes = []
        self.setMinimumHeight(54)

    def set_volumes(self, volumes) -> None:
        self._volumes = list(volumes)
        self.setMinimumHeight(max(54, len(self._volumes) * 30 + 10))
        self.updateGeometry()
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        fm = p.fontMetrics()
        w, h = self.width(), self.height()
        if not self._volumes:
            p.end()
            return

        max_count = max(1, max(v.folder_count for v in self._volumes))
        label_w = min(230, max(140, int(w * 0.30)))
        value_w = 56
        bar_x = label_w + 14
        bar_w = max(40, w - bar_x - value_w - 8)
        for i, volume in enumerate(self._volumes):
            y = 5 + i * 30
            p.setPen(Qt.PenStyle.NoPen)
            dot = QColor("#22c55e") if volume.online else QColor("#9ca3af")
            p.setBrush(dot)
            p.drawEllipse(1, y + 7, 8, 8)
            drive = volume.mount_point.rstrip("\\/") if volume.online else "离线"
            name = f"{volume.display_name} · {drive}"
            p.setPen(QColor("#374151"))
            p.drawText(
                QRectF(16, y, label_w - 18, 22),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                fm.elidedText(name, Qt.TextElideMode.ElideRight, label_w - 20),
            )
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#e5e7eb"))
            p.drawRoundedRect(QRectF(bar_x, y + 4, bar_w, 14), 5, 5)
            if volume.folder_count > 0:
                fill_w = max(6, bar_w * volume.folder_count / max_count)
                p.setBrush(QColor("#2563eb") if volume.online else QColor("#94a3b8"))
                p.drawRoundedRect(QRectF(bar_x, y + 4, fill_w, 14), 5, 5)
            p.setPen(QColor("#374151"))
            p.drawText(
                QRectF(bar_x + bar_w + 6, y, value_w, 22),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                f"{volume.folder_count} 个",
            )
        p.end()


class FolderSimilarityDialog(QDialog):
    """展示数据库内可能属于同一个人的文件夹对。"""

    def __init__(self, threshold: float, pairs, parent=None):
        super().__init__(parent)
        self.setWindowTitle("可能同人的文件夹")
        self.resize(980, 560)
        self.setStyleSheet(STYLE)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)
        count = QLabel(f"相似度 ≥ {threshold:.2f} · 共 {len(pairs)} 对")
        count.setObjectName("sectionTitle")
        lay.addWidget(count)

        table = QTableWidget(len(pairs), 3)
        table.setObjectName("results")
        table.setHorizontalHeaderLabels(["文件夹 A", "相似度", "文件夹 B"])
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(38)
        table.setShowGrid(False)
        table.setWordWrap(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        hdr = table.horizontalHeader()
        hdr.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        table.setColumnWidth(1, 90)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        for row, pair in enumerate(pairs):
            left_item = QTableWidgetItem(pair.folder_a.path)
            left_item.setToolTip(pair.folder_a.path)
            table.setItem(row, 0, left_item)
            sim_item = QTableWidgetItem(f"{pair.similarity:.3f}")
            sim_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            sim_item.setForeground(QColor("#2b6cff"))
            sim_item.setFont(mono)
            table.setItem(row, 1, sim_item)
            right_item = QTableWidgetItem(pair.folder_b.path)
            right_item.setToolTip(pair.folder_b.path)
            table.setItem(row, 2, right_item)
        lay.addWidget(table, 1)

        btns = QHBoxLayout()
        btns.addStretch(1)
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.accept)
        btns.addWidget(close_btn)
        lay.addLayout(btns)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FolderScout - 文件夹与人脸数据库检索")
        self.resize(1280, 860)
        self.setMinimumSize(1120, 720)
        self.setStyleSheet(STYLE)
        # 整个窗口都接受视频拖拽，不必精确拖到输入框上
        self.setAcceptDrops(True)

        self._active_mode = 1  # 0=顶部关键词结果，1=人脸检索，2=人脸数据库
        self._gen = 0
        self._renaming_row = -1
        self._rename_done = False
        self._updating_table = False
        # 图片模式的状态
        self.face_folders = []
        self.face_matrix = None
        self._face_match_worker = None
        self._folder_classify_worker = None
        self._similarity_worker = None
        self._db_worker = None
        self._keyword_search_worker = None
        self._warmup_worker = None
        self._keyword_query = ""
        self._face_snapshot = face_database.FaceIndexSnapshot()
        self._mounted = {}
        self._db_folder_rows = {}
        self._db_volumes = []
        self._last_db_report = None

        # 数据库在本机 cache 中持久化。源码运行是项目根目录/cache，
        # 打包后跟随 FolderScout.exe 所在目录。
        self._db = face_database.FaceDatabase()

        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_top_bar())

        body = QWidget()
        body_lay = QHBoxLayout(body)
        body_lay.setContentsMargins(0, 0, 0, 0)
        body_lay.setSpacing(0)
        outer.addWidget(body, 1)

        # 左侧：参考稿的分组导航 + 底部容量与运行状态
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(224)
        side_lay = QVBoxLayout(sidebar)
        side_lay.setContentsMargins(10, 16, 10, 12)
        side_lay.setSpacing(2)

        self.main_tabs = SidebarNav()
        self.main_tabs.addItem("◉", "人脸检索")
        self.main_tabs.addItem("▤", "人脸数据库")
        side_lay.addWidget(self.main_tabs)
        side_lay.addStretch(1)
        side_lay.addWidget(self._build_sidebar_footer())
        body_lay.addWidget(sidebar)

        # 右侧：当前功能页
        content = QFrame()
        content.setObjectName("content")
        content_lay = QVBoxLayout(content)
        content_lay.setContentsMargins(24, 20, 24, 18)
        content_lay.setSpacing(14)

        self.content_stack = QStackedWidget()
        self.content_stack.setObjectName("contentStack")

        self.search_workspace = QWidget()
        workspace_lay = QVBoxLayout(self.search_workspace)
        workspace_lay.setContentsMargins(0, 0, 0, 0)
        workspace_lay.setSpacing(12)

        self.face_input_card = self._build_face_page()
        workspace_lay.addWidget(self.face_input_card)

        result_bar = QHBoxLayout()
        result_bar.setSpacing(9)
        self.result_title_label = QLabel("人脸检索结果")
        self.result_title_label.setObjectName("resultTitle")
        result_bar.addWidget(self.result_title_label)
        self.result_count_label = QLabel("尚未检索")
        self.result_count_label.setObjectName("resultCount")
        result_bar.addWidget(self.result_count_label)
        result_bar.addStretch(1)
        workspace_lay.addLayout(result_bar)

        self.result_table = self._build_results()
        workspace_lay.addWidget(self.result_table, 1)

        self.content_stack.addWidget(self.search_workspace)
        self.content_stack.addWidget(self._build_database_page())
        content_lay.addWidget(self.content_stack, 1)
        body_lay.addWidget(content, 1)

        outer.addWidget(self._build_status_bar())

        self.main_tabs.currentChanged.connect(self._on_sidebar_changed)
        self.main_tabs.setCurrentIndex(0)

        # 数据库建库不再依赖先扫描文件夹；模型可用时直接从视频页也能发起建库。
        self.face_scan_btn.setEnabled(face_index.is_present())

        self._warmup_worker = WarmupWorker()
        self._warmup_worker.done.connect(self.on_warmup_done)
        self._warmup_worker.start()
        QTimer.singleShot(0, self._refresh_database_on_startup)

    # ---------- 外框：顶栏、侧栏、底栏 ----------
    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("topBar")
        bar.setFixedHeight(58)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(20, 0, 20, 0)
        lay.setSpacing(10)

        logo = QLabel("FS")
        logo.setObjectName("brandLogo")
        logo.setFixedSize(30, 30)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(logo)
        brand = QLabel("FolderScout")
        brand.setObjectName("brandName")
        lay.addWidget(brand)
        lay.addStretch(1)

        search_frame = QFrame()
        search_frame.setObjectName("globalSearch")
        search_frame.setFixedHeight(36)
        search_frame.setMinimumWidth(300)
        search_frame.setMaximumWidth(540)
        search_frame.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        s_lay = QHBoxLayout(search_frame)
        s_lay.setContentsMargins(11, 3, 4, 3)
        s_lay.setSpacing(7)
        icon = QLabel("⌕")
        icon.setObjectName("globalSearchIcon")
        icon.setFixedWidth(16)
        s_lay.addWidget(icon)
        self.global_search_edit = QLineEdit()
        self.global_search_edit.setObjectName("globalSearchInput")
        self.global_search_edit.setClearButtonEnabled(True)
        self.global_search_edit.setPlaceholderText("搜索文件夹…")
        self.global_search_edit.returnPressed.connect(self._global_keyword_search)
        s_lay.addWidget(self.global_search_edit, 1)
        self.global_search_btn = QPushButton("搜索")
        self.global_search_btn.setObjectName("globalSearchBtn")
        self.global_search_btn.clicked.connect(self._global_keyword_search)
        s_lay.addWidget(self.global_search_btn)
        lay.addWidget(search_frame, 2)
        lay.addStretch(1)
        return bar

    def _build_sidebar_footer(self) -> QWidget:
        foot = QWidget()
        fl = QVBoxLayout(foot)
        fl.setContentsMargins(0, 6, 0, 0)
        fl.setSpacing(7)

        line = QFrame()
        line.setObjectName("sideDivider")
        line.setFixedHeight(1)
        fl.addWidget(line)
        fl.addSpacing(3)

        cap = QFrame()
        cap.setObjectName("capCard")
        cl = QVBoxLayout(cap)
        cl.setContentsMargins(11, 9, 11, 9)
        cl.setSpacing(4)
        row = QHBoxLayout()
        title = QLabel("数据库占用")
        title.setObjectName("capTitle")
        row.addWidget(title)
        row.addStretch(1)
        self.side_storage_value = QLabel("0 B")
        self.side_storage_value.setObjectName("capValue")
        row.addWidget(self.side_storage_value)
        cl.addLayout(row)
        self.side_capacity_bar = QProgressBar()
        self.side_capacity_bar.setRange(0, 100)
        self.side_capacity_bar.setValue(0)
        self.side_capacity_bar.setTextVisible(False)
        self.side_capacity_bar.setFixedHeight(5)
        cl.addWidget(self.side_capacity_bar)
        self.side_capacity_caption = QLabel("可检索文件夹 0 / 0")
        self.side_capacity_caption.setObjectName("capCaption")
        cl.addWidget(self.side_capacity_caption)
        fl.addWidget(cap)

        self.side_status_dots = {}
        for attr, text, color in (
            ("side_gpu_label", "GPU 检测中…", "#2b6cff"),
            ("side_disk_label", "磁盘状态读取中…", "#34c759"),
            ("side_task_label", "当前任务：空闲", "#ff9500"),
        ):
            row_w = QHBoxLayout()
            row_w.setContentsMargins(2, 0, 0, 0)
            row_w.setSpacing(6)
            dot = QLabel("●")
            dot.setObjectName("statusDot")
            dot.setFixedWidth(8)
            dot.setStyleSheet(f"color: {color};")
            label = QLabel(text)
            label.setObjectName("sideStatus")
            row_w.addWidget(dot)
            row_w.addWidget(label, 1)
            fl.addLayout(row_w)
            setattr(self, attr, label)
            self.side_status_dots[attr] = dot
        return foot

    def _build_status_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("statusBar")
        bar.setFixedHeight(32)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(18, 0, 18, 0)
        lay.setSpacing(8)
        dot = QLabel("●")
        dot.setObjectName("statusDot")
        dot.setStyleSheet("color: #34c759;")
        lay.addWidget(dot)
        self.status_label = ElidedLabel("正在加载模型...")
        self.status_label.setObjectName("status")
        self.status_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        lay.addWidget(self.status_label, 1)
        return bar

    def _set_side_task(self, text: str, color: str = "#ff9500"):
        if not hasattr(self, "side_task_label"):
            return
        self.side_task_label.setText(f"当前任务：{text}")
        dot = self.side_status_dots.get("side_task_label")
        if dot is not None:
            dot.setStyleSheet(f"color: {color};")

    def _set_result_meta(self, mode: int, count_text: str):
        if hasattr(self, "result_title_label"):
            if mode == 0:
                title = "关键词检索结果"
            elif mode == 3:
                title = "文件夹归类结果"
            else:
                title = "人脸检索结果"
            self.result_title_label.setText(title)
            self.result_count_label.setText(count_text)

    # ---------- 人脸检索页 ----------
    def _build_face_page(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        head = QHBoxLayout()
        title = QLabel("人脸检索")
        title.setObjectName("pageTitle")
        head.addWidget(title)
        head.addStretch(1)
        lay.addLayout(head)

        row = QHBoxLayout()
        row.setSpacing(10)
        glyph = QLabel("◉")
        glyph.setFixedSize(54, 54)
        glyph.setAlignment(Qt.AlignmentFlag.AlignCenter)
        glyph.setStyleSheet(
            "background: rgba(43,108,255,0.10); color: #2b6cff; "
            "border-radius: 14px; font-size: 26px;"
        )
        row.addWidget(glyph)
        self.query_image_edit = DropVideoEdit()
        self.query_image_edit.setObjectName("queryDrop")
        self.query_image_edit.setReadOnly(True)
        self.query_image_edit.setPlaceholderText("选择或拖入图片 / 视频")
        self.query_image_edit.videoDropped.connect(self.on_video_dropped)
        row.addWidget(self.query_image_edit, 1)
        btn_col = QVBoxLayout()
        btn_col.setSpacing(6)
        self.browse_btn = QPushButton("选择图片 / 视频…")
        self.browse_btn.clicked.connect(self.choose_query_image)
        btn_col.addWidget(self.browse_btn)
        self.face_scan_btn = QPushButton("建立 / 更新人脸库")
        self.face_scan_btn.setObjectName("primary")
        self.face_scan_btn.setEnabled(False)
        self.face_scan_btn.clicked.connect(
            lambda: self.start_database_update(force=False, switch_to_db=True)
        )
        btn_col.addWidget(self.face_scan_btn)
        row.addLayout(btn_col)
        lay.addLayout(row)

        opts = QHBoxLayout()
        opts.setSpacing(9)
        self.gpu_label = QLabel("GPU: 检测中…")
        self.gpu_label.setObjectName("gpuPill")
        opts.addWidget(self.gpu_label)
        self.batch_btn = QPushButton("按 Top1 归类视频…")
        self.batch_btn.clicked.connect(self.choose_classify_folder)
        opts.addWidget(self.batch_btn)
        self.batch_stop_btn = QPushButton("停止")
        self.batch_stop_btn.setObjectName("stopButton")
        self.batch_stop_btn.setEnabled(False)
        self.batch_stop_btn.clicked.connect(self.stop_folder_classify)
        opts.addWidget(self.batch_stop_btn)
        opts.addStretch(1)
        lbl = QLabel("显示数量")
        lbl.setObjectName("hint")
        opts.addWidget(lbl)
        self.topn_spin = QSpinBox()
        self.topn_spin.setRange(1, 500)
        self.topn_spin.setValue(DEFAULT_TOP_N)
        self.topn_spin.setSuffix(" 条")
        self.topn_spin.setFixedWidth(80)
        self.topn_spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.PlusMinus)
        self.topn_spin.valueChanged.connect(self.on_topn_changed)
        opts.addWidget(self.topn_spin)
        opts.addSpacing(8)
        lbl = QLabel("最低相似度")
        lbl.setObjectName("hint")
        opts.addWidget(lbl)
        self.min_sim_spin = QDoubleSpinBox()
        self.min_sim_spin.setObjectName("minSim")
        self.min_sim_spin.setRange(0.0, 1.0)
        self.min_sim_spin.setSingleStep(0.05)
        self.min_sim_spin.setDecimals(2)
        self.min_sim_spin.setValue(face_index.DEFAULT_MIN_SIM)
        self.min_sim_spin.setFixedWidth(78)
        self.min_sim_spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.PlusMinus)
        self.min_sim_spin.valueChanged.connect(self.on_min_sim_changed)
        opts.addWidget(self.min_sim_spin)
        lay.addLayout(opts)
        return card

    # ---------- 数据库页面 ----------
    def _make_stat_card(
        self, key: str, caption: str, glyph: str = "●", tone: str = "blue"
    ) -> QFrame:
        card = QFrame()
        card.setObjectName("statCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 11)
        lay.setSpacing(0)
        top = QHBoxLayout()
        icon = QLabel(glyph)
        icon.setObjectName("statIcon")
        icon.setProperty("tone", tone)
        icon.setFixedSize(26, 26)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top.addWidget(icon)
        top.addStretch(1)
        lay.addLayout(top)
        lay.addSpacing(7)
        value = QLabel("0")
        value.setObjectName("statValue")
        value.setProperty("tone", tone)
        cap = QLabel(caption)
        cap.setObjectName("statCaption")
        cap.setWordWrap(True)
        lay.addWidget(value)
        lay.addWidget(cap)
        self.db_stat_values[key] = (value, cap)
        return card

    def _build_database_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        self.db_stat_values = {}

        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(3)
        title = QLabel("人脸数据库")
        title.setObjectName("dbTitle")
        self.db_path_label = QLabel(self._db.path)
        self.db_path_label.setObjectName("dbMeta")
        self.db_path_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        titles.addWidget(title)
        titles.addWidget(self.db_path_label)
        head.addLayout(titles, 1)
        open_db_dir_btn = QPushButton("打开数据库目录")
        open_db_dir_btn.clicked.connect(self.open_database_directory)
        head.addWidget(open_db_dir_btn, 0, Qt.AlignmentFlag.AlignBottom)
        lay.addLayout(head)

        # 建库 / 更新工具条
        tool_card = QFrame()
        tool_card.setObjectName("card")
        tool_lay = QVBoxLayout(tool_card)
        tool_lay.setContentsMargins(16, 12, 16, 12)
        tool_lay.setSpacing(9)

        tool_head = QHBoxLayout()
        tool_title = QLabel("建立 / 更新索引")
        tool_title.setObjectName("sectionTitle")
        tool_head.addWidget(tool_title)
        tool_head.addStretch(1)
        tool_lay.addLayout(tool_head)

        drive_row = QHBoxLayout()
        drive_row.setSpacing(8)
        drive_title = QLabel("移动磁盘")
        drive_title.setObjectName("hint")
        drive_row.addWidget(drive_title)
        self.db_drive_buttons = []
        self.db_drive_box = drive_row
        for d in list_drives():
            btn = QPushButton(d)
            btn.setCheckable(True)
            btn.setObjectName("driveChip")
            btn.setMinimumWidth(66)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            drive_row.addWidget(btn)
            self.db_drive_buttons.append(btn)
        if self.db_drive_buttons:
            self.db_drive_buttons[0].setChecked(True)
        drive_row.addStretch(1)
        tool_lay.addLayout(drive_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.db_select_all_btn = QPushButton("全选 / 全不选")
        self.db_select_all_btn.clicked.connect(self.toggle_db_select_all)
        action_row.addWidget(self.db_select_all_btn)
        self.db_update_btn = QPushButton("建立 / 增量更新")
        self.db_update_btn.setObjectName("primary")
        self.db_update_btn.clicked.connect(lambda: self.start_database_update(force=False))
        action_row.addWidget(self.db_update_btn)
        self.db_similar_btn = QPushButton("检查同人文件夹…")
        self.db_similar_btn.clicked.connect(self.start_folder_similarity_check)
        action_row.addWidget(self.db_similar_btn)
        self.db_force_btn = QPushButton("重新提取所选磁盘…")
        self.db_force_btn.clicked.connect(self._confirm_force_rebuild)
        action_row.addWidget(self.db_force_btn)
        self.db_stop_btn = QPushButton("停止")
        self.db_stop_btn.setObjectName("stopButton")
        self.db_stop_btn.setEnabled(False)
        self.db_stop_btn.clicked.connect(self.stop_database_update)
        action_row.addWidget(self.db_stop_btn)
        self.db_remove_btn = QPushButton("移除磁盘记录…")
        self.db_remove_btn.setObjectName("dangerButton")
        self.db_remove_btn.clicked.connect(self.remove_database_volume)
        action_row.addWidget(self.db_remove_btn)
        action_row.addStretch(1)
        tool_lay.addLayout(action_row)

        self.db_progress_bar = QProgressBar()
        self.db_progress_bar.setRange(0, 100)
        self.db_progress_bar.setValue(0)
        self.db_progress_bar.setTextVisible(False)
        self.db_progress_bar.setFixedHeight(8)
        tool_lay.addWidget(self.db_progress_bar)
        self.db_stage_label = QLabel("")
        self.db_stage_label.setObjectName("hint")
        self.db_stage_label.setWordWrap(True)
        tool_lay.addWidget(self.db_stage_label)
        lay.addWidget(tool_card)

        # 统计卡片
        stats_row = QHBoxLayout()
        stats_row.setSpacing(10)
        for key, caption, glyph, tone in (
            ("ready", "可检索文件夹", "▤", "blue"),
            ("vectors", "已入库人脸", "◉", "green"),
            ("no_face", "未检出可用人脸", "≈", "orange"),
            ("failed", "处理失败视频", "!", "red"),
            ("online", "在线磁盘 / 有记录", "▣", "purple"),
            ("size", "数据库占用", "◇", "blue"),
        ):
            stats_row.addWidget(self._make_stat_card(key, caption, glyph, tone), 1)
        lay.addLayout(stats_row)

        # 可视化：参考稿的左右双卡片
        charts_row = QHBoxLayout()
        charts_row.setSpacing(12)

        volumes_card = QFrame()
        volumes_card.setObjectName("card")
        volumes_lay = QVBoxLayout(volumes_card)
        volumes_lay.setContentsMargins(14, 12, 14, 12)
        volumes_lay.setSpacing(7)
        volumes_head = QHBoxLayout()
        volumes_title = QLabel("磁盘索引分布")
        volumes_title.setObjectName("sectionTitle")
        volumes_head.addWidget(volumes_title)
        volumes_head.addStretch(1)
        volumes_lay.addLayout(volumes_head)
        self.db_volume_bars = VolumeBarsWidget()
        volumes_lay.addWidget(self.db_volume_bars)
        charts_row.addWidget(volumes_card, 1)

        coverage_card = QFrame()
        coverage_card.setObjectName("card")
        coverage_lay = QVBoxLayout(coverage_card)
        coverage_lay.setContentsMargins(14, 12, 14, 12)
        coverage_lay.setSpacing(8)
        coverage_head = QHBoxLayout()
        coverage_title = QLabel("文件夹检索覆盖")
        coverage_title.setObjectName("sectionTitle")
        coverage_head.addWidget(coverage_title)
        coverage_head.addStretch(1)
        self.db_last_updated_label = QLabel("")
        self.db_last_updated_label.setObjectName("hint")
        coverage_head.addWidget(self.db_last_updated_label)
        coverage_lay.addLayout(coverage_head)
        self.db_coverage_bar = CoverageBar()
        coverage_lay.addWidget(self.db_coverage_bar)
        legend = QHBoxLayout()
        legend.setSpacing(14)
        self.db_legend_ready = QLabel("● 可检索")
        self.db_legend_ready.setObjectName("legendReady")
        self.db_legend_no_face = QLabel("● 未检出可用人脸")
        self.db_legend_no_face.setObjectName("legendNoFace")
        self.db_legend_failed = QLabel("● 处理失败")
        self.db_legend_failed.setObjectName("legendFailed")
        for lbl in (self.db_legend_ready, self.db_legend_no_face, self.db_legend_failed):
            legend.addWidget(lbl)
        legend.addStretch(1)
        coverage_lay.addLayout(legend)
        coverage_lay.addStretch(1)
        charts_row.addWidget(coverage_card, 1)
        lay.addLayout(charts_row)

        # 筛选
        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        self.db_search_edit = QLineEdit()
        self.db_search_edit.setObjectName("keyword")
        self.db_search_edit.setClearButtonEnabled(True)
        self.db_search_edit.setPlaceholderText("筛选文件夹")
        filter_row.addWidget(self.db_search_edit, 1)
        self.db_status_combo = QComboBox()
        self.db_status_combo.addItem("全部状态", "")
        self.db_status_combo.addItem("可检索", "ready")
        self.db_status_combo.addItem("未检出可用人脸", "no_face")
        self.db_status_combo.addItem("处理失败", "failed")
        filter_row.addWidget(self.db_status_combo)
        self.db_volume_combo = QComboBox()
        self.db_volume_combo.setMinimumWidth(120)
        self.db_volume_combo.addItem("全部磁盘", None)
        filter_row.addWidget(self.db_volume_combo)
        refresh_btn = QPushButton("刷新")
        refresh_btn.clicked.connect(
            lambda: self.refresh_database_page(rediscover_mounts=True, reload_index=True)
        )
        filter_row.addWidget(refresh_btn)
        self.db_count_label = QLabel("0 条记录")
        self.db_count_label.setObjectName("hint")
        filter_row.addWidget(self.db_count_label)
        lay.addLayout(filter_row)
        self.db_filter_timer = QTimer(self)
        self.db_filter_timer.setSingleShot(True)
        self.db_filter_timer.setInterval(220)
        self.db_filter_timer.timeout.connect(self._on_db_filter_changed)
        self.db_search_edit.textChanged.connect(lambda _: self.db_filter_timer.start())
        self.db_status_combo.currentIndexChanged.connect(self._on_db_filter_changed)
        self.db_volume_combo.currentIndexChanged.connect(self._on_db_filter_changed)

        # 文件夹表 + 视频明细
        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left.setMinimumWidth(380)
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.setSpacing(6)
        self.db_folder_table = QTableWidget(0, 6)
        self.db_folder_table.setObjectName("dbFolders")
        self.db_folder_table.setHorizontalHeaderLabels(
            ["文件夹", "磁盘", "状态", "入库/总数", "最近更新", "路径"]
        )
        self.db_folder_table.verticalHeader().setVisible(False)
        self.db_folder_table.verticalHeader().setDefaultSectionSize(38)
        self.db_folder_table.setShowGrid(False)
        self.db_folder_table.setWordWrap(False)
        self.db_folder_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.db_folder_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.db_folder_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        hdr = self.db_folder_table.horizontalHeader()
        hdr.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        for col, width in enumerate((112, 78, 96, 72, 82)):
            self.db_folder_table.setColumnWidth(col, width)
        self.db_folder_table.itemSelectionChanged.connect(self._show_db_folder_detail)
        left_lay.addWidget(self.db_folder_table)
        splitter.addWidget(left)

        right = QFrame()
        right.setObjectName("card")
        right.setMinimumWidth(330)
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(12, 10, 12, 10)
        right_lay.setSpacing(6)
        self.db_detail_title = QLabel("视频明细")
        self.db_detail_title.setObjectName("dbDetailTitle")
        right_lay.addWidget(self.db_detail_title)
        self.db_detail_meta = QLabel("")
        self.db_detail_meta.setObjectName("dbMeta")
        self.db_detail_meta.setWordWrap(True)
        self.db_detail_meta.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        right_lay.addWidget(self.db_detail_meta)
        self.db_video_table = QTableWidget(0, 5)
        self.db_video_table.setObjectName("dbVideos")
        self.db_video_table.setHorizontalHeaderLabels(
            ["视频文件", "状态", "检查帧", "时间点", "质量指标"]
        )
        self.db_video_table.verticalHeader().setVisible(False)
        self.db_video_table.verticalHeader().setDefaultSectionSize(32)
        self.db_video_table.setShowGrid(False)
        self.db_video_table.setWordWrap(False)
        self.db_video_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.db_video_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.db_video_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        vhdr = self.db_video_table.horizontalHeader()
        vhdr.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        vhdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        vhdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col, width in enumerate((120, 72, 54, 52, 68)):
            self.db_video_table.setColumnWidth(col, width)
        right_lay.addWidget(self.db_video_table, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([560, 440])
        lay.addWidget(splitter, 1)
        return page

    @staticmethod
    def _style_drive_chip(btn: QPushButton) -> None:
        btn.setCheckable(True)
        btn.setObjectName("driveChip")
        btn.setMinimumWidth(64)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)

    def _sync_drive_buttons(self, layout, buttons, first_index: int = 0) -> None:
        """移动磁盘可随时插拔：刷新视图时同步盘符按钮，不丢失已有勾选。"""
        try:
            current = list_drives()
        except Exception:
            return
        current_set = set(current)
        for btn in list(buttons):
            if btn.text() not in current_set:
                layout.removeWidget(btn)
                buttons.remove(btn)
                btn.deleteLater()
        present = {btn.text() for btn in buttons}
        added = False
        for drive in current:
            if drive in present:
                continue
            btn = QPushButton(drive)
            self._style_drive_chip(btn)
            layout.insertWidget(first_index + len(buttons), btn)
            buttons.append(btn)
            present.add(drive)
            added = True
        if added and not any(btn.isChecked() for btn in buttons):
            buttons[0].setChecked(True)

    def _refresh_database_on_startup(self):
        self.refresh_database_page(rediscover_mounts=True, reload_index=True)

    def _on_sidebar_changed(self, index: int):
        # 侧栏 0 = 人脸检索，1 = 人脸数据库；顶部关键词结果显示态没有侧栏高亮。
        self._switch_view(1 if index == 0 else 2)

    def _switch_view(self, mode: int):
        if (
            mode != 1
            and self._folder_classify_worker is not None
            and self._folder_classify_worker.isRunning()
        ):
            self._folder_classify_worker.stop()
            self.batch_stop_btn.setEnabled(False)
        self._gen += 1  # 切页后旧页面的异步结果作废
        self._active_mode = mode
        if mode == 0:
            self.content_stack.setCurrentIndex(0)
            self.face_input_card.setVisible(False)
            self.result_table.setRowCount(0)
            self._apply_result_headers(0)
            return
        if mode == 1:
            self.content_stack.setCurrentIndex(0)
            self.face_input_card.setVisible(True)
            self.result_table.setRowCount(0)
            self._apply_result_headers(1)
            self.refresh_database_page(rediscover_mounts=True, reload_index=True)
            n = len(self._face_snapshot.folder_ids)
            self._set_result_meta(1, f"可检索 {n} 个文件夹")
            if n:
                self.status_label.setText(f"可检索 {n} 个文件夹")
            elif not face_index.is_present():
                self.status_label.setText("未找到人脸模型")
            else:
                self.status_label.setText("人脸数据库为空")
            if self.query_image_edit.text():
                self.run_face_query()
            return
        self.content_stack.setCurrentIndex(1)
        self.refresh_database_page(rediscover_mounts=True, reload_index=True)

    def _global_keyword_search(self):
        self._start_keyword_search()

    def _start_keyword_search(self):
        if (
            self._folder_classify_worker is not None
            and self._folder_classify_worker.isRunning()
        ):
            self._folder_classify_worker.stop()
            self.batch_stop_btn.setEnabled(False)
        query = self.global_search_edit.text().strip()
        if not query:
            self._gen += 1
            self._switch_view(0)
            self._set_result_meta(0, "")
            self.status_label.setText("")
            return
        self._gen += 1
        gen = self._gen
        self._keyword_query = query
        self._set_side_task("关键词检索")
        self.result_title_label.setText("关键词检索结果")
        self.result_count_label.setText("正在检索…")
        worker = KeywordDbSearchWorker(gen, query, self._db.path, limit=50)
        worker.done.connect(self._on_keyword_search_done)
        worker.error.connect(self._on_keyword_search_error)
        self._keyword_search_worker = worker
        worker.start()

    def _on_keyword_search_error(self, gen: int, msg: str):
        if gen != self._gen:
            return
        self._set_side_task("空闲", "#34c759")
        self.status_label.setText(f"检索失败：{msg}")

    def _on_keyword_search_done(self, gen: int, query: str, results):
        if gen != self._gen:
            return
        self._active_mode = 0
        self.content_stack.setCurrentIndex(0)
        self.face_input_card.setVisible(False)
        self.main_tabs.clearSelection()
        self._set_side_task("空闲", "#34c759")
        try:
            self._mounted = face_database.discover_mounted_volumes()
            self._db.update_mounted_volumes(self._mounted)
        except Exception:
            pass
        table = self.result_table
        table.setRowCount(0)
        self._apply_result_headers(0)
        if not results:
            table.setRowCount(1)
            item = QTableWidgetItem("没有匹配的文件夹")
            item.setForeground(QColor("#8e8e93"))
            table.setItem(0, 0, item)
            table.setItem(0, 1, QTableWidgetItem(""))
            table.setItem(0, 2, QTableWidgetItem(""))
            self._set_result_meta(0, "0 个结果")
            self.status_label.setText("没有匹配的文件夹")
            return

        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self._updating_table = True
        try:
            table.setRowCount(len(results))
            for r, (score, folder) in enumerate(results):
                name_item = QTableWidgetItem(folder.path)
                name_item.setData(Qt.UserRole, folder.path)
                name_item.setToolTip(folder.path)
                name_item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsEditable
                )
                table.setItem(r, 0, name_item)
                score_item = QTableWidgetItem(f"{score:.1f}")
                score_item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                score_item.setForeground(QColor("#2b6cff"))
                score_item.setFont(mono)
                table.setItem(r, 1, score_item)
                disk_item = QTableWidgetItem("已连接" if folder.online else "磁盘离线")
                disk_item.setForeground(
                    QColor("#1f8a3a") if folder.online else QColor("#b25e00")
                )
                table.setItem(r, 2, disk_item)
        finally:
            self._updating_table = False
        self._set_result_meta(0, f"找到 {len(results)} 个")
        self.status_label.setText(f"找到 {len(results)} 个文件夹")

    def toggle_db_select_all(self):
        all_on = bool(self.db_drive_buttons) and all(
            b.isChecked() for b in self.db_drive_buttons
        )
        for btn in self.db_drive_buttons:
            btn.setChecked(not all_on)

    def selected_db_drives(self):
        return [b.text() for b in self.db_drive_buttons if b.isChecked()]

    def _confirm_force_rebuild(self):
        roots = self.selected_db_drives()
        if not roots:
            self.db_stage_label.setText("请先勾选要重新提取的移动磁盘")
            return
        reply = QMessageBox.question(
            self,
            "重新提取所选磁盘",
            "将忽略文件大小和修改时间，重新检查所选磁盘中的每个视频。\n"
            "这会重新提取全部人脸特征，可能耗时较长；其他磁盘和其他磁盘的数据库记录不受影响。\n\n"
            f"所选磁盘：{'、'.join(roots)}\n\n确定继续吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.start_database_update(force=True)

    def start_database_update(self, force: bool = False, switch_to_db: bool = True):
        if self._db_worker is not None and self._db_worker.isRunning():
            return
        roots = self.selected_db_drives()
        if switch_to_db:
            self.main_tabs.setCurrentIndex(1)
        if not roots:
            self.db_stage_label.setText("请先勾选至少一个要建立或更新的移动磁盘")
            self.status_label.setText("请先选择移动磁盘")
            return
        if not face_index.is_present():
            self.db_stage_label.setText(
                "未找到人脸模型，请把 det_10g.onnx 与 w600k_r50.onnx 放到 models/face/"
            )
            return

        self.db_update_btn.setEnabled(False)
        self.db_force_btn.setEnabled(False)
        self.db_remove_btn.setEnabled(False)
        self.face_scan_btn.setEnabled(False)
        self.db_stop_btn.setEnabled(True)
        self.db_progress_bar.setRange(0, 0)
        self.db_stage_label.setText(
            f"准备{'重新提取' if force else '增量更新'}：{'、'.join(roots)}"
        )
        self._set_side_task("人脸数据库更新")

        worker = FaceDatabaseWorker(roots, self._db.path, force=force)
        worker.progress.connect(self.on_db_progress)
        worker.done.connect(self.on_db_done)
        worker.error.connect(self.on_db_error)
        worker.finished.connect(self.on_db_worker_finished)
        self._db_worker = worker
        worker.start()

    def stop_database_update(self):
        if self._db_worker is not None and self._db_worker.isRunning():
            self._db_worker.stop()
            self.db_stop_btn.setEnabled(False)
            self.db_stage_label.setText("正在停止并保存已经完成的部分…")
            self._set_side_task("正在停止建库")

    def on_db_progress(self, cur: int, total: int, stage: str):
        if total > 0:
            self.db_progress_bar.setRange(0, total)
            self.db_progress_bar.setValue(min(max(cur, 0), total))
        else:
            self.db_progress_bar.setRange(0, 0)
        self.db_stage_label.setText(stage)
        self._set_side_task("人脸数据库更新")

    def on_db_done(self, report):
        self._last_db_report = report
        self.db_stop_btn.setEnabled(False)
        self.db_progress_bar.setRange(0, 100)
        self.db_progress_bar.setValue(100)
        elapsed = f"{report.elapsed_seconds:.1f} 秒"
        if report.incomplete or report.errors:
            prefix = f"建库未全部完成（{elapsed}）。"
        else:
            prefix = f"数据库更新完成（{elapsed}）。"
        self.db_stage_label.setText(prefix + report.summary())
        self.refresh_database_page(rediscover_mounts=True, reload_index=True)
        if self.query_image_edit.text().strip() and self._face_snapshot.folder_ids:
            self.run_face_query()
        elif self.current_mode() == 1:
            self._set_result_meta(1, f"可检索 {len(self._face_snapshot.folder_ids)} 个文件夹")

    def on_db_error(self, msg: str):
        self.db_progress_bar.setRange(0, 100)
        self.db_progress_bar.setValue(0)
        self.db_stage_label.setText(f"建库失败：{msg}")
        try:
            self.refresh_database_page(rediscover_mounts=True, reload_index=True)
        except Exception:
            pass

    def on_db_worker_finished(self):
        self._db_worker = None
        self.db_stop_btn.setEnabled(False)
        self.db_update_btn.setEnabled(True)
        self.db_force_btn.setEnabled(True)
        self.db_remove_btn.setEnabled(bool(self._db_volumes))
        self.face_scan_btn.setEnabled(face_index.is_present())
        self._set_side_task("空闲", "#34c759")

    def open_database_directory(self):
        directory = face_database.cache_dir()
        try:
            os.makedirs(directory, exist_ok=True)
            os.startfile(directory)
        except Exception as exc:
            QMessageBox.information(
                self, "数据库目录", f"{directory}\n\n无法调用资源管理器打开：{exc}"
            )

    def remove_database_volume(self):
        volumes = self._db.list_volumes(self._mounted)
        if not volumes:
            self.db_stage_label.setText("数据库里还没有可移除的磁盘记录")
            return
        labels = [
            f"{v.display_name}（{'在线' if v.online else '离线'}，"
            f"{v.folder_count} 个文件夹，{v.vector_count} 条人脸）"
            for v in volumes
        ]
        choice, ok = QInputDialog.getItem(
            self,
            "移除磁盘记录",
            "选择要移出数据库的磁盘：",
            labels,
            0,
            False,
        )
        if not ok:
            return
        try:
            volume = volumes[labels.index(choice)]
        except (ValueError, IndexError):
            return
        reply = QMessageBox.question(
            self,
            "确认移除磁盘记录",
            "只删除这块磁盘在数据库中的文件夹和特征记录，不删除、不修改磁盘里的视频。\n\n"
            f"磁盘：{volume.display_name}\n"
            f"将移除：{volume.folder_count} 个文件夹、{volume.vector_count} 条人脸特征\n\n确定移除吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            removed = self._db.remove_volumes([volume.id])
        except Exception as exc:
            self.db_stage_label.setText(f"移除磁盘记录失败：{exc}")
            return
        self.refresh_database_page(rediscover_mounts=True, reload_index=True)
        self.db_stage_label.setText(
            f"已从数据库移除 {volume.display_name} 的记录（{removed} 块磁盘），磁盘里的视频没有被改动。"
        )

    @staticmethod
    def _format_bytes(size: int) -> str:
        value = float(max(0, int(size)))
        for unit in ("B", "KB", "MB", "GB"):
            if value < 1024.0 or unit == "GB":
                return f"{value:.0f} {unit}" if unit in ("B", "KB") else f"{value:.1f} {unit}"
            value /= 1024.0
        return f"{value:.1f} GB"

    @staticmethod
    def _format_duration(seconds) -> str:
        if seconds is None:
            return "—"
        total = max(0, int(float(seconds)))
        minutes, sec = divmod(total, 60)
        return f"{minutes:02d}:{sec:02d}"

    def _reload_face_index(self):
        try:
            snapshot = self._db.face_index(self._mounted)
        except Exception:
            snapshot = face_database.FaceIndexSnapshot()
        self._face_snapshot = snapshot
        self.face_folders = snapshot.folder_ids
        self.face_matrix = snapshot.matrix

    def _refresh_mounts_and_index(self, update_mount_table: bool = True):
        if update_mount_table:
            self._mounted = face_database.discover_mounted_volumes()
            self._db.update_mounted_volumes(self._mounted)
        self._reload_face_index()

    def _update_db_stats_ui(self, stats, volumes):
        def setv(key, value, caption):
            label, cap = self.db_stat_values[key]
            label.setText(str(value))
            cap.setText(caption)

        setv("ready", stats.ready_folders, "可检索文件夹")
        setv("vectors", stats.vector_count, "已入库人脸")
        setv("no_face", stats.no_face_folders, "未检出可用人脸")
        setv("failed", stats.failed_videos, "处理失败视频")
        setv("online", f"{stats.online_volumes} / {stats.volume_count}", "在线磁盘 / 有记录")
        setv("size", self._format_bytes(stats.database_bytes), "数据库占用")
        self.db_coverage_bar.set_counts(
            stats.ready_folders, stats.no_face_folders, stats.failed_folders
        )
        self.db_legend_ready.setText(f"● 可检索 {stats.ready_folders}")
        self.db_legend_no_face.setText(f"● 未检出可用人脸 {stats.no_face_folders}")
        self.db_legend_failed.setText(f"● 处理失败 {stats.failed_folders}")
        self.db_last_updated_label.setText(
            (stats.last_updated_at or "").replace("T", " ")[:19]
        )
        self.db_volume_bars.set_volumes(volumes)
        self.db_remove_btn.setEnabled(
            bool(volumes)
            and not (self._db_worker is not None and self._db_worker.isRunning())
        )
        # 侧栏底部容量卡与导航徽标（不使用参考稿里的固定容量假数据）
        if hasattr(self, "side_storage_value"):
            self.side_storage_value.setText(self._format_bytes(stats.database_bytes))
            ratio = (
                int(round(stats.ready_folders * 100.0 / stats.folder_count))
                if stats.folder_count
                else 0
            )
            self.side_capacity_bar.setValue(max(0, min(100, ratio)))
            self.side_capacity_caption.setText(
                f"可检索文件夹 {stats.ready_folders} / {stats.folder_count}"
            )
            offline = max(0, stats.volume_count - stats.online_volumes)
            self.side_disk_label.setText(
                f"磁盘 {stats.online_volumes} 在线 / {offline} 离线"
            )
            disk_dot = self.side_status_dots.get("side_disk_label")
            if disk_dot is not None:
                disk_dot.setStyleSheet(
                    "color: #34c759;" if stats.online_volumes else "color: #ff9500;"
                )
            self.main_tabs.set_badge(
                1, str(stats.ready_folders) if stats.ready_folders else ""
            )

    def _populate_db_volume_filter(self, volumes) -> None:
        current = self.db_volume_combo.currentData()
        self.db_volume_combo.blockSignals(True)
        try:
            self.db_volume_combo.clear()
            self.db_volume_combo.addItem("全部磁盘", None)
            for volume in volumes:
                drive = (
                    volume.mount_point.rstrip("\\/") if volume.online else "离线"
                )
                self.db_volume_combo.addItem(
                    f"{volume.display_name} · {drive}（{volume.folder_count}）",
                    volume.id,
                )
            index = self.db_volume_combo.findData(current) if current is not None else 0
            self.db_volume_combo.setCurrentIndex(index if index >= 0 else 0)
        finally:
            self.db_volume_combo.blockSignals(False)

    def _on_db_filter_changed(self, *_args):
        if hasattr(self, "db_folder_table"):
            self._refresh_db_folder_table()

    def _selected_db_folder_id(self):
        rows = self.db_folder_table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.db_folder_table.item(rows[0].row(), 0)
        if item is None:
            return None
        value = item.data(Qt.UserRole)
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _clear_db_folder_detail(self, message: str = ""):
        self.db_detail_title.setText("视频明细")
        self.db_detail_meta.setText(message)
        self.db_video_table.setRowCount(0)

    def _show_db_folder_detail(self):
        folder_id = self._selected_db_folder_id()
        if folder_id is None:
            self._clear_db_folder_detail()
            return
        try:
            folder, videos = self._db.folder_detail(folder_id, self._mounted)
        except Exception as exc:
            self._clear_db_folder_detail(f"读取明细失败：{exc}")
            return
        if folder is None:
            self._clear_db_folder_detail("记录不存在")
            return
        self.db_detail_title.setText(folder.name)
        disk_state = "在线" if folder.online else "磁盘离线"
        self.db_detail_meta.setText(
            f"{folder.path}\n{disk_state} · {folder.status_label} · "
            f"视频 {folder.videos_total} 个 · 已入库 {folder.face_count} 条 · "
            f"更新于 {(folder.last_updated_at or '').replace('T', ' ')[:19]}"
        )
        table = self.db_video_table
        table.setRowCount(0)
        table.setRowCount(len(videos))
        colors = {"ready": "#1f8a3a", "no_face": "#b25e00", "failed": "#c92a20"}
        short_status = {"ready": "已入库", "no_face": "未检出", "failed": "失败"}
        for row, video in enumerate(videos):
            name_item = QTableWidgetItem(video.name)
            name_item.setToolTip(video.rel_path)
            table.setItem(row, 0, name_item)
            status_item = QTableWidgetItem(short_status.get(video.status, video.status_label))
            status_item.setForeground(QColor(colors.get(video.status, "#374151")))
            status_item.setToolTip(video.status_label)
            table.setItem(row, 1, status_item)
            table.setItem(row, 2, QTableWidgetItem(str(video.sampled_frames)))
            table.setItem(row, 3, QTableWidgetItem(self._format_duration(video.frame_time)))
            if video.status == "ready" and video.confidence is not None:
                metric = f"{video.confidence:.2f} / {video.sharpness:.0f}"
            else:
                metric = "—"
            table.setItem(row, 4, QTableWidgetItem(metric))

    def _refresh_db_folder_table(self, preserve_id=None):
        if preserve_id is None:
            preserve_id = self._selected_db_folder_id()
        status = self.db_status_combo.currentData() or ""
        volume_id = self.db_volume_combo.currentData()
        try:
            folders = self._db.list_folders(
                self._mounted,
                search=self.db_search_edit.text(),
                status=status,
                volume_id=volume_id,
                limit=1000,
            )
        except Exception as exc:
            self.db_count_label.setText(f"读取失败：{exc}")
            return
        self._db_folder_rows = {f.id: f for f in folders}
        table = self.db_folder_table
        table.blockSignals(True)
        try:
            table.setRowCount(0)
            table.setRowCount(len(folders))
            status_colors = {
                "ready": "#1f8a3a",
                "no_face": "#b25e00",
                "failed": "#c92a20",
            }
            for row, folder in enumerate(folders):
                drive = (
                    self._mounted[folder.volume_key].root.rstrip("\\/")
                    if folder.online
                    else "离线"
                )
                full_time = (folder.last_updated_at or "").replace("T", " ")
                short_time = full_time[5:16] if len(full_time) >= 16 else full_time
                texts = [
                    folder.name,
                    f"{folder.disk_label} · {drive}",
                    folder.status_label,
                    f"{folder.face_count} / {folder.videos_total}",
                    short_time,
                    folder.path,
                ]
                for col, text in enumerate(texts):
                    item = QTableWidgetItem(text)
                    if col == 0:
                        item.setData(Qt.UserRole, folder.id)
                        item.setToolTip(folder.rel_path)
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                    elif col == 2:
                        item.setForeground(QColor(status_colors.get(folder.status, "#374151")))
                    elif col == 4:
                        item.setToolTip((folder.last_updated_at or "").replace("T", " "))
                    elif col == 5:
                        item.setToolTip(folder.path)
                    if col == 3:
                        item.setTextAlignment(
                            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                        )
                    table.setItem(row, col, item)
        finally:
            table.blockSignals(False)
        self.db_count_label.setText(f"{len(folders)} 条")

        target_row = -1
        if preserve_id is not None:
            for row, folder in enumerate(folders):
                if folder.id == preserve_id:
                    target_row = row
                    break
        if target_row >= 0:
            table.selectRow(target_row)
            self._show_db_folder_detail()
        else:
            table.clearSelection()
            self._clear_db_folder_detail()

    def refresh_database_page(self, rediscover_mounts: bool = True, reload_index: bool = False):
        if not hasattr(self, "db_folder_table"):
            return
        try:
            if rediscover_mounts:
                self._sync_drive_buttons(self.db_drive_box, self.db_drive_buttons, 1)
                self._mounted = face_database.discover_mounted_volumes()
                self._db.update_mounted_volumes(self._mounted)
                stats = self._db.stats(self._mounted)
                volumes = self._db.list_volumes(self._mounted)
                self._db_volumes = volumes
                self._update_db_stats_ui(stats, volumes)
                self._populate_db_volume_filter(volumes)
                if reload_index:
                    self._reload_face_index()
            self._refresh_db_folder_table()
        except Exception as exc:
            self.db_stage_label.setText(f"读取数据库失败：{exc}")

    def on_min_sim_changed(self, _v):
        if self.current_mode() == 1 and self.query_image_edit.text() and self.face_folders:
            self.run_face_query()

    def _build_results(self) -> QTableWidget:
        self.result_table = QTableWidget(0, 3)
        self.result_table.setObjectName("results")
        self._apply_result_headers(0)
        self.result_table.verticalHeader().setVisible(False)
        self.result_table.setShowGrid(False)
        self.result_table.setWordWrap(False)
        # 默认不可编辑，仅右键「重命名」时临时放开路径列
        self.result_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.result_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.result_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.result_table.setAlternatingRowColors(False)
        self.result_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.result_table.customContextMenuRequested.connect(self.show_context_menu)
        self.result_table.itemDoubleClicked.connect(self.on_item_double_clicked)
        self.result_table.itemChanged.connect(self.on_item_changed)

        hdr = self.result_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        hdr.setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.result_table.setColumnWidth(1, 80)
        self.result_table.setColumnWidth(2, 80)
        return self.result_table

    def _apply_result_headers(self, mode: int):
        hdr = self.result_table.horizontalHeader()
        if mode == 3:
            self.result_table.setColumnCount(4)
            self.result_table.setHorizontalHeaderLabels(
                ["视频", "Top1 匹配", "相似度", "状态"]
            )
            for col in range(4):
                hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
            self.result_table.setColumnWidth(2, 80)
            self.result_table.setColumnWidth(3, 86)
            return
        self.result_table.setColumnCount(3)
        for col in range(3):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        if mode == 1:
            self.result_table.setHorizontalHeaderLabels(["路径", "相似度", "磁盘"])
            self.result_table.setColumnHidden(2, False)
            self.result_table.setColumnWidth(1, 90)
            self.result_table.setColumnWidth(2, 85)
        else:
            self.result_table.setHorizontalHeaderLabels(["路径", "匹配分", "磁盘"])
            self.result_table.setColumnHidden(2, False)
            self.result_table.setColumnWidth(1, 90)
            self.result_table.setColumnWidth(2, 85)

    def current_mode(self) -> int:
        return self._active_mode

    def on_mode_changed(self, idx: int):
        self._switch_view(idx)

    def on_topn_changed(self, _v):
        if self.current_mode() == 1:
            if self.query_image_edit.text() and self.face_folders:
                self.run_face_query()

    # ---------- 事件 ----------
    def _refresh_gpu_label(self):
        from .. import face as face_mod

        if face_mod.is_cuda_active():
            self.gpu_label.setText("CUDA 加速")
            side_text, side_color = "GPU 加速已启用", "#34c759"
        elif face_mod.is_ready():
            self.gpu_label.setText("CPU 推理")
            side_text, side_color = "GPU：CPU 推理", "#2b6cff"
        else:
            self.gpu_label.setText("模型未就绪")
            side_text, side_color = "GPU / 人脸模型未就绪", "#ff9500"
        if hasattr(self, "side_gpu_label"):
            self.side_gpu_label.setText(side_text)
            dot = self.side_status_dots.get("side_gpu_label")
            if dot is not None:
                dot.setStyleSheet(f"color: {side_color};")

    def on_warmup_done(self, ok, err):
        self._refresh_gpu_label()
        if self.current_mode() == 1:
            self.status_label.setText("模型就绪" if ok else f"模型加载失败：{err}")

    def open_item(self, item):
        row = item.row()
        path_item = self.result_table.item(row, 0)
        if not path_item:
            return
        path = path_item.data(Qt.UserRole)
        if path and os.path.isdir(path):
            os.startfile(path)

    # ---------- 视频 / 图片模式 ----------
    def choose_query_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择要查询的图片或视频",
            "",
            "图片或视频 (*.mp4 *.jpg *.jpeg *.png *.webp *.bmp);;"
            "视频 (*.mp4);;图片 (*.jpg *.jpeg *.png *.webp *.bmp);;所有文件 (*.*)",
        )
        if not path:
            return
        self.accept_query_video(path)

    def on_video_dropped(self, path: str):
        """拖入视频后走同一套流程。"""
        # 拖拽查询时自动切到视频页，省去手动点标签
        if self.current_mode() != 1:
            self.main_tabs.setCurrentIndex(0)
        self.accept_query_video(path)

    def accept_query_video(self, path: str):
        self.query_image_edit.setText(path)
        # 重新识别磁盘，处理「程序打开后才插盘」和「盘符改变」的情况。
        try:
            self._refresh_mounts_and_index(update_mount_table=True)
        except Exception:
            pass
        if not self._face_snapshot.folder_ids:
            self.status_label.setText("人脸数据库为空")
            return
        self.run_face_query()

    def run_face_query(self):
        path = self.query_image_edit.text().strip()
        if not path or self.face_matrix is None or not self._face_snapshot.folder_ids:
            return
        # 与“按 Top1 归类视频”一致：不把查询媒体所在的源文件夹当作候选项。
        source_dir = os.path.normcase(os.path.abspath(os.path.dirname(path)))
        keep_positions = []
        for idx, fid in enumerate(self._face_snapshot.folder_ids):
            folder = self._face_snapshot.folders.get(fid)
            if folder is None:
                continue
            if os.path.normcase(os.path.abspath(folder.path)) == source_dir:
                continue
            keep_positions.append(idx)
        if not keep_positions:
            self.result_table.setRowCount(0)
            self._apply_result_headers(1)
            self.result_table.setRowCount(1)
            item = QTableWidgetItem("没有匹配的文件夹")
            item.setForeground(QColor("#8e8e93"))
            self.result_table.setItem(0, 0, item)
            self._set_result_meta(1, "0 个结果")
            self.status_label.setText("0 个结果")
            return
        candidate_ids = [
            self._face_snapshot.folder_ids[i] for i in keep_positions
        ]
        candidate_matrix = self._face_snapshot.matrix[keep_positions]
        self._gen += 1
        gen = self._gen
        self.status_label.setText("正在比对")
        self._apply_result_headers(1)
        self._set_result_meta(1, "正在比对…")
        self._set_side_task("人脸比对")
        self._face_match_worker = FaceMatchWorker(
            gen,
            path,
            candidate_ids,
            candidate_matrix,
            self.topn_spin.value(),
            min_sim=self.min_sim_spin.value(),
        )
        self._face_match_worker.done.connect(self.on_face_match_done)
        self._face_match_worker.error.connect(
            lambda m: self._on_face_match_error(m)
        )
        self._face_match_worker.start()

    def _on_face_match_error(self, msg: str):
        self.status_label.setText(f"人脸匹配失败：{msg}")
        self._set_result_meta(1, "匹配失败")
        self._set_side_task("空闲", "#34c759")

    def on_face_match_done(self, gen, results):
        if gen != self._gen:
            return
        self._updating_table = True
        try:
            self.result_table.setRowCount(0)
            self._set_side_task("空闲", "#34c759")
            if not results:
                self.result_table.setRowCount(1)
                item = QTableWidgetItem("没有匹配的文件夹")
                item.setForeground(QColor("#8e8e93"))
                self.result_table.setItem(0, 0, item)
                self.result_table.setItem(0, 1, QTableWidgetItem(""))
                self.status_label.setText("0 个结果")
                self._set_result_meta(
                    1, f"0 个结果 · 可检索 {len(self.face_folders)} 个文件夹"
                )
                return

            mono = QFont("Consolas")
            mono.setStyleHint(QFont.StyleHint.Monospace)
            display_rows = []
            for sim, folder_id in results:
                folder = self._face_snapshot.display(int(folder_id))
                if folder is not None:
                    display_rows.append((sim, folder))
            self.result_table.setRowCount(len(display_rows))
            for r, (sim, folder) in enumerate(display_rows):
                name_item = QTableWidgetItem(folder.path)
                name_item.setData(Qt.UserRole, folder.path)
                name_item.setToolTip(folder.path)
                name_item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsEditable
                )
                self.result_table.setItem(r, 0, name_item)

                sim_item = QTableWidgetItem(f"{sim:.3f}")
                sim_item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                sim_item.setForeground(QColor("#2b6cff"))
                sim_item.setFont(mono)
                self.result_table.setItem(r, 1, sim_item)
                disk_item = QTableWidgetItem("已连接" if folder.online else "磁盘离线")
                disk_item.setTextAlignment(
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                )
                disk_item.setForeground(
                    QColor("#1f8a3a") if folder.online else QColor("#b25e00")
                )
                disk_item.setToolTip(folder.disk_label)
                self.result_table.setItem(r, 2, disk_item)
            self.status_label.setText(f"找到 {len(display_rows)} 个")
            self._set_result_meta(
                1,
                f"找到 {len(display_rows)} 个 · 可检索 {len(self._face_snapshot.folder_ids)} 个文件夹",
            )
        finally:
            self._updating_table = False

    # ---------- 检查数据库中可能同人的文件夹 ----------
    def start_folder_similarity_check(self):
        if (
            self._similarity_worker is not None
            and self._similarity_worker.isRunning()
        ):
            return
        if self._db_worker is not None and self._db_worker.isRunning():
            self.status_label.setText("数据库正在更新")
            return
        if (
            self._folder_classify_worker is not None
            and self._folder_classify_worker.isRunning()
        ):
            self.status_label.setText("正在归类视频")
            return
        threshold, ok = QInputDialog.getDouble(
            self, "检查同人文件夹", "最低相似度", 0.6, 0.30, 0.99, 2
        )
        if not ok:
            return
        self._gen += 1
        gen = self._gen
        worker = FolderSimilarityWorker(gen, self._db.path, threshold=threshold)
        worker.done.connect(self._on_folder_similarity_done)
        worker.error.connect(self._on_folder_similarity_error)
        worker.finished.connect(
            lambda w=worker: self._on_folder_similarity_finished(w)
        )
        self._similarity_worker = worker
        self.db_similar_btn.setEnabled(False)
        self._set_side_task("检查同人文件夹")
        self.status_label.setText("正在检查…")
        worker.start()

    def _on_folder_similarity_finished(self, worker):
        if self._similarity_worker is worker:
            self.db_similar_btn.setEnabled(True)
            if self._active_mode == 2:
                self._set_side_task("空闲", "#34c759")

    def _on_folder_similarity_error(self, gen: int, msg: str):
        if gen != self._gen:
            return
        self.db_similar_btn.setEnabled(True)
        self._set_side_task("空闲", "#34c759")
        self.status_label.setText(f"检查失败：{msg}")

    def _on_folder_similarity_done(self, gen: int, threshold: float, pairs):
        if gen != self._gen:
            return
        self.db_similar_btn.setEnabled(True)
        self._set_side_task("空闲", "#34c759")
        self.status_label.setText(f"找到 {len(pairs)} 对相似文件夹")
        if not pairs:
            QMessageBox.information(
                self,
                "检查同人文件夹",
                f"没有相似度 ≥ {threshold:.2f} 的文件夹对",
            )
            return
        dialog = FolderSimilarityDialog(threshold, pairs, self)
        dialog.exec()

    # ---------- 按 Top1 归类文件夹内的视频 ----------
    def choose_classify_folder(self):
        if (
            self._folder_classify_worker is not None
            and self._folder_classify_worker.isRunning()
        ):
            return
        folder = QFileDialog.getExistingDirectory(self, "选择要归类的文件夹", "")
        if not folder:
            return
        reply = QMessageBox.question(
            self,
            "按 Top1 归类视频",
            "将只扫描此文件夹直接包含的 MP4。\n"
            "相似度 ≥ 0.6 的视频会移动到以 Top1 命名的子文件夹；"
            "低于阈值、未识别或失败的文件留在原处，同名文件自动改名。\n\n"
            f"{folder}\n\n开始执行吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.start_folder_classify(folder)

    def start_folder_classify(self, folder: str):
        if (
            self._folder_classify_worker is not None
            and self._folder_classify_worker.isRunning()
        ):
            return
        if self.current_mode() != 1:
            self.main_tabs.setCurrentIndex(0)
        self._gen += 1
        gen = self._gen
        self._active_mode = 1
        worker = FolderClassifyWorker(gen, folder, self._db.path, threshold=0.6)
        worker.progress.connect(
            lambda cur, total, stage, g=gen: self._on_folder_classify_progress(
                g, cur, total, stage
            )
        )
        worker.done.connect(self._on_folder_classify_done)
        worker.error.connect(self._on_folder_classify_error)
        worker.finished.connect(
            lambda w=worker: self._on_folder_classify_finished(w)
        )
        self._folder_classify_worker = worker
        self.batch_btn.setEnabled(False)
        self.batch_stop_btn.setEnabled(True)
        self.result_table.setRowCount(0)
        self._apply_result_headers(3)
        self._set_result_meta(3, "正在扫描…")
        self._set_side_task("按 Top1 归类视频")
        self.status_label.setText("正在归类视频…")
        worker.start()

    def stop_folder_classify(self):
        if (
            self._folder_classify_worker is not None
            and self._folder_classify_worker.isRunning()
        ):
            self._folder_classify_worker.stop()
            self.batch_stop_btn.setEnabled(False)
            self.status_label.setText("正在停止…")

    def _on_folder_classify_finished(self, worker):
        if self._folder_classify_worker is worker:
            self.batch_btn.setEnabled(True)
            self.batch_stop_btn.setEnabled(False)
            self._set_side_task("空闲", "#34c759")

    def _on_folder_classify_progress(
        self, gen: int, cur: int, total: int, stage: str
    ):
        if gen != self._gen:
            return
        if total > 0:
            self._set_result_meta(3, f"{min(cur + 1, total)} / {total}")
        self.status_label.setText(stage)

    def _on_folder_classify_error(self, gen: int, msg: str):
        if gen != self._gen:
            return
        self.batch_btn.setEnabled(True)
        self.batch_stop_btn.setEnabled(False)
        self._set_result_meta(3, "失败")
        self.status_label.setText(f"归类失败：{msg}")

    def _on_folder_classify_done(self, gen: int, report):
        if gen != self._gen:
            return
        self.batch_btn.setEnabled(True)
        self.batch_stop_btn.setEnabled(False)
        self._set_side_task("空闲", "#34c759")
        records = list(report.get("records") or [])
        total = int(report.get("total") or 0)
        moved = int(report.get("moved") or 0)
        unmatched = int(report.get("unmatched") or 0)
        failed = int(report.get("failed") or 0)
        stopped = bool(report.get("stopped"))

        table = self.result_table
        table.setRowCount(0)
        self._apply_result_headers(3)
        if not records:
            table.setRowCount(1)
            message = "没有视频" if total == 0 else "已停止"
            item = QTableWidgetItem(message)
            item.setForeground(QColor("#8e8e93"))
            table.setItem(0, 0, item)
            for col in range(1, 4):
                table.setItem(0, col, QTableWidgetItem(""))
            self._set_result_meta(3, f"已移动 {moved} 个" if total else "0 个视频")
            self.status_label.setText(
                f"已移动 {moved} 个，未匹配 {unmatched} 个，失败 {failed} 个"
            )
            return

        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        colors = {
            "已移动": "#1f8a3a",
            "低于阈值": "#b25e00",
            "未识别": "#8e8e93",
            "失败": "#c92a20",
        }
        table.setRowCount(len(records))
        for row, record in enumerate(records):
            source = record.get("source") or ""
            source_item = QTableWidgetItem(os.path.basename(source))
            source_item.setToolTip(source)
            table.setItem(row, 0, source_item)

            target = record.get("target") or ""
            target_item = QTableWidgetItem(target or "—")
            target_item.setToolTip(target)
            table.setItem(row, 1, target_item)

            sim = record.get("similarity")
            sim_item = QTableWidgetItem("—" if sim is None else f"{sim:.3f}")
            sim_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            sim_item.setForeground(QColor("#2b6cff") if sim is not None else QColor("#8e8e93"))
            sim_item.setFont(mono)
            table.setItem(row, 2, sim_item)

            status_text = record.get("status") or ""
            status_item = QTableWidgetItem(status_text)
            status_item.setForeground(QColor(colors.get(status_text, "#374151")))
            detail = record.get("destination") or record.get("detail") or ""
            if detail:
                status_item.setToolTip(detail)
            table.setItem(row, 3, status_item)

        self._set_result_meta(3, f"已移动 {moved} 个")
        if stopped:
            self.status_label.setText(
                f"已停止：已移动 {moved} 个 / 共 {total} 个视频"
            )
        else:
            self.status_label.setText(
                f"已移动 {moved} 个，未匹配 {unmatched} 个，失败 {failed} 个"
            )

    # ---------- 双击 / 右键 ----------
    def on_item_double_clicked(self, item):
        # 正在重命名时不要误触发打开
        if item.column() == 0 and self._renaming_row == item.row():
            return
        self.open_item(item)

    def show_context_menu(self, pos):
        item = self.result_table.itemAt(pos)
        if not item:
            return
        row = item.row()
        path_item = self.result_table.item(row, 0)
        if not path_item:
            return
        path = path_item.data(Qt.UserRole)
        if not path:
            return

        menu = QMenu(self)
        rename_act = menu.addAction("重命名")
        chosen = menu.exec(self.result_table.viewport().mapToGlobal(pos))
        if chosen is rename_act:
            self.begin_rename(row)

    def begin_rename(self, row: int):
        path_item = self.result_table.item(row, 0)
        if not path_item:
            return
        path = path_item.data(Qt.UserRole)
        if not path or not os.path.isdir(path):
            return

        self._renaming_row = row
        self._rename_done = False
        # 放开编辑触发：否则处于 NoEditTriggers 时 edit() 会被拒绝
        self.result_table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.AnyKeyPressed
        )
        self.result_table.setCurrentCell(row, 0)
        # 用 edit() 打开编辑器；editItem() 在 flags 刚变更时容易失败
        self.result_table.edit(self.result_table.model().index(row, 0))
        editor = self._find_editor()
        if editor is not None:
            text = editor.text()
            name = os.path.basename(path.rstrip("\\/")) or text
            # 只选中文件夹名部分，方便直接整段替换
            editor.setSelection(max(0, len(text) - len(name)), len(name))
            # 直接接住回车：不依赖 delegate 的隐式 commitData，保证一定提交
            try:
                editor.returnPressed.connect(
                    lambda e=editor: self._commit_editor(row, e)
                )
            except (RuntimeError, TypeError):
                pass
            editor.setFocus()

    def _commit_editor(self, row: int, editor):
        """回车提交：从这里统一写回单元格并触发重命名。"""
        if self._rename_done or row != self._renaming_row:
            return
        try:
            # 编辑器可能已被 delegate 提前销毁（真实按键时 delegate 也会提交一次）
            new_text = editor.text().strip()
        except RuntimeError:
            return
        item = self.result_table.item(row, 0)
        if item is None:
            return
        old_path = item.data(Qt.UserRole)
        # 若 delegate 已经提交过同样的内容，这里就不会再有变化
        self._updating_table = True
        try:
            item.setText(new_text)
        finally:
            self._updating_table = False
        self._end_rename(item, old_path, new_text)

    def _find_editor(self):
        """找到表格当前打开的单元格编辑器。

        不同 Qt 版本下编辑器对象名不一定叫 qt_edit，这里改用遍历子对象的方式，
        并且不依赖 isVisible（编辑器可能尚未完成布局）。
        注意排除 DropVideoEdit（查询输入框也是 QLineEdit，但它不在表格里）。
        """
        candidates = list(self.result_table.viewport().children())
        candidates += list(self.result_table.children())
        for child in candidates:
            if isinstance(child, QLineEdit) and not isinstance(child, DropVideoEdit):
                return child
        return None

    def on_item_changed(self, item):
        if self._updating_table or self._rename_done:
            return
        row = item.row()
        if item.column() != 0 or row != self._renaming_row:
            return
        old_path = item.data(Qt.UserRole)
        new_text = item.text().strip()
        self._end_rename(item, old_path, new_text)

    def _end_rename(self, item, old_path: str, new_text: str):
        # 先上锁：setText 等操作会再次触发 itemChanged，必须屏蔽
        self._rename_done = True
        self._renaming_row = -1
        # 主动收起编辑器并复原编辑触发，避免编辑态残留
        editor = self._find_editor()
        if editor is not None:
            try:
                editor.clearFocus()
            except RuntimeError:
                pass
        self.result_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        if not old_path or not new_text:
            self._updating_table = True
            try:
                item.setText(old_path or "")
            finally:
                self._updating_table = False
            return

        old_name = os.path.basename(old_path.rstrip("\\/"))
        parent = os.path.dirname(old_path.rstrip("\\/"))
        new_path = self._resolve_new_path(old_path, old_name, parent, new_text)

        if new_path is None:
            self._updating_table = True
            try:
                item.setText(old_path)
            finally:
                self._updating_table = False
            return

        self._apply_rename(item, old_path, new_path)

    def _resolve_new_path(self, old_path, old_name, parent, new_text):
        """把用户输入解析成目标路径；无法重命名则返回 None。"""
        norm_old = os.path.normcase(os.path.normpath(old_path))

        # 用户可能只改了名字，也可能粘了完整路径
        if os.path.isabs(new_text):
            target = os.path.normpath(new_text)
        else:
            if any(sep in new_text for sep in ("\\", "/")):
                return None
            if not self._valid_name(new_text):
                return None
            target = os.path.join(parent, new_text)

        norm_new = os.path.normcase(os.path.normpath(target))
        if norm_new == norm_old:
            return None  # 名字没变（纯大小写变化在 Windows 上视为同名）
        if os.path.exists(target):
            return None  # 目标已存在，避免覆盖
        if not self._valid_name(os.path.basename(target)):
            return None
        return target

    @staticmethod
    def _valid_name(name: str) -> bool:
        if not name or name in (".", ".."):
            return False
        if any(c in name for c in '\\/:*?"<>|'):
            return False
        return not name.endswith((" ", "."))

    def _apply_rename(self, item, old_path, new_path):
        try:
            os.rename(old_path, new_path)
        except OSError as e:
            self._updating_table = True
            try:
                item.setText(old_path)
            finally:
                self._updating_table = False
            QMessageBox.warning(self, "重命名失败", f"{e}\n\n{old_path}")
            return
        # 写回表格时抑制 itemChanged，避免再次触发重命名
        self._updating_table = True
        try:
            item.setText(new_path)
            item.setData(Qt.UserRole, new_path)
            item.setToolTip(new_path)
        finally:
            self._updating_table = False

    # ---------- 拖拽 ----------
    def _drag_has_video(self, e) -> bool:
        m = e.mimeData()
        if not m.hasUrls():
            return False
        return any(
            os.path.splitext(u.toLocalFile())[1].lower() in QUERY_VIDEO_EXTS
            for u in m.urls()
            if u.toLocalFile()
        )

    def dragEnterEvent(self, e):
        if self._drag_has_video(e):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dragMoveEvent(self, e):
        if self._drag_has_video(e):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dropEvent(self, e):
        path = _first_video_from_urls(e.mimeData())
        if path:
            e.acceptProposedAction()
            self.on_video_dropped(path)
        else:
            e.ignore()

    # ---------- 退出确认 ----------
    def closeEvent(self, event):
        reply = QMessageBox.question(
            self,
            "确认退出",
            "确定要退出 FolderScout 吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        self._stop_workers()
        event.accept()

    def _stop_workers(self):
        if self._db_worker is not None and self._db_worker.isRunning():
            self._db_worker.stop()
            self._db_worker.wait(15000)
        if (
            self._folder_classify_worker is not None
            and self._folder_classify_worker.isRunning()
        ):
            self._folder_classify_worker.stop()
            self._folder_classify_worker.wait(15000)
        if (
            self._similarity_worker is not None
            and self._similarity_worker.isRunning()
        ):
            self._similarity_worker.wait(15000)
        for w in (
            self._keyword_search_worker,
            self._warmup_worker,
            self._face_match_worker,
        ):
            if w is not None and w.isRunning():
                w.wait(5000)
