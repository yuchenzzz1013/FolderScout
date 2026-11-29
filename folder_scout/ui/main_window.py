import os

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import semantic
from ..scanner import list_drives
from ..workers import MatchWorker, PrepareWorker, ScanWorker, WarmupWorker

DEFAULT_TOP_N = 5

STYLE = """
QMainWindow, QWidget#central { background: #ffffff; }

QFrame#card {
    background: #f7f8fa;
    border: 1px solid #e3e6ea;
    border-radius: 8px;
}

QLabel#sectionTitle {
    color: #1f2328;
    font-weight: 600;
}

QLabel#hint { color: #6b7280; }

QLabel#status {
    color: #374151;
    background: #f3f4f6;
    border-radius: 6px;
    padding: 6px 10px;
}

QPushButton#driveChip {
    background: #ffffff;
    border: 1px solid #d8dce2;
    border-radius: 16px;
    padding: 7px 16px;
    font-weight: 600;
    color: #6b7280;
}
QPushButton#driveChip:hover { border-color: #93c5fd; }
QPushButton#driveChip:checked {
    background: #2563eb;
    border-color: #2563eb;
    color: #ffffff;
}

QLineEdit#keyword {
    background: #ffffff;
    border: 1px solid #d8dce2;
    border-radius: 6px;
    padding: 7px 10px;
    font-size: 14px;
}
QLineEdit#keyword:focus { border: 1px solid #2563eb; }

QPushButton {
    background: #ffffff;
    border: 1px solid #d8dce2;
    border-radius: 6px;
    padding: 6px 14px;
}
QPushButton:hover { background: #f3f4f6; }
QPushButton:pressed { background: #e5e7eb; }
QPushButton:disabled { color: #9ca3af; background: #f9fafb; }

QPushButton#primary {
    background: #2563eb;
    border: 1px solid #2563eb;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#primary:hover { background: #1d4ed8; }
QPushButton#primary:disabled { background: #bfdbfe; border-color: #bfdbfe; }

QSpinBox {
    background: #ffffff;
    border: 1px solid #d8dce2;
    border-radius: 6px;
    padding: 4px 6px;
}

QTableWidget#results {
    background: #ffffff;
    border: 1px solid #e3e6ea;
    border-radius: 8px;
    gridline-color: transparent;
    outline: none;
}
QTableWidget#results::item { padding: 6px 8px; }
QTableWidget#results::item:selected { background: #dbeafe; color: #1e3a8a; }
QHeaderView::section {
    background: #f7f8fa;
    color: #6b7280;
    border: none;
    border-bottom: 1px solid #e3e6ea;
    padding: 7px 8px;
    font-weight: 600;
}
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FolderScout - 文件夹关键词匹配")
        self.resize(940, 640)
        self.setStyleSheet(STYLE)

        self.prepared = []
        self._gen = 0
        self._renaming_row = -1
        self._rename_done = False
        self._updating_table = False
        self._scan_worker = None
        self._prepare_worker = None
        self._match_worker = None
        self._warmup_worker = None

        # 输入防抖：连续输入时只在停顿 300ms 后触发一次匹配
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(300)
        self.debounce.timeout.connect(self.start_match)

        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        outer.addWidget(self._build_scan_card())
        outer.addWidget(self._build_search_card())
        outer.addWidget(self._build_results(), 1)

        self._warmup_worker = WarmupWorker()
        self._warmup_worker.done.connect(self.on_warmup_done)
        self._warmup_worker.start()

    # ---------- 布局 ----------
    def _build_scan_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        head = QHBoxLayout()
        title = QLabel("扫描范围")
        title.setObjectName("sectionTitle")
        head.addWidget(title)
        hint = QLabel("点选可同时扫描多个磁盘")
        hint.setObjectName("hint")
        head.addWidget(hint)
        head.addStretch()
        lay.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(10)

        # 每个磁盘一个可勾选的切换按钮，点一下就选/取消，比 Ctrl 点列表直观
        self.drive_buttons = []
        drive_box = QHBoxLayout()
        drive_box.setSpacing(8)
        for d in list_drives():
            btn = QPushButton(d)
            btn.setCheckable(True)
            btn.setObjectName("driveChip")
            btn.setMinimumWidth(76)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            drive_box.addWidget(btn)
            self.drive_buttons.append(btn)
        if self.drive_buttons:
            self.drive_buttons[0].setChecked(True)
        drive_box.addStretch()
        body.addLayout(drive_box, 1)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.select_all_btn = QPushButton("全选")
        self.select_all_btn.clicked.connect(self.toggle_select_all)
        btns.addWidget(self.select_all_btn)
        self.scan_btn = QPushButton("开始扫描")
        self.scan_btn.setObjectName("primary")
        self.scan_btn.clicked.connect(self.start_scan)
        btns.addWidget(self.scan_btn)
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_scan)
        btns.addWidget(self.stop_btn)
        body.addLayout(btns)

        lay.addLayout(body)

        self.status_label = QLabel("正在加载语义模型...")
        self.status_label.setObjectName("status")
        self.status_label.setWordWrap(True)
        lay.addWidget(self.status_label)
        return card

    def _build_search_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        row = QHBoxLayout()
        row.setSpacing(10)
        self.keyword_edit = QLineEdit()
        self.keyword_edit.setObjectName("keyword")
        self.keyword_edit.setEnabled(False)
        self.keyword_edit.textChanged.connect(lambda _: self.debounce.start())
        row.addWidget(self.keyword_edit, 1)

        row.addWidget(QLabel("显示"))
        self.topn_spin = QSpinBox()
        self.topn_spin.setRange(1, 500)
        self.topn_spin.setValue(DEFAULT_TOP_N)
        self.topn_spin.setSuffix(" 条")
        self.topn_spin.setFixedWidth(88)
        self.topn_spin.valueChanged.connect(lambda _: self.debounce.start())
        row.addWidget(self.topn_spin)
        lay.addLayout(row)

        opts = QHBoxLayout()
        opts.setSpacing(16)
        self.semantic_cb = QCheckBox("启用语义重排")
        self.semantic_cb.setChecked(False)  # 默认不开启语义
        if not semantic.is_available():
            self.semantic_cb.setEnabled(False)
            self.semantic_cb.setToolTip(f"fastembed 不可用：{semantic.get_load_error()}")
        self.semantic_cb.stateChanged.connect(lambda _: self.debounce.start())
        opts.addWidget(self.semantic_cb)

        tip = QLabel("双击结果打开文件夹；右键可重命名")
        tip.setObjectName("hint")
        opts.addStretch()
        opts.addWidget(tip)
        lay.addLayout(opts)
        return card

    def _build_results(self) -> QTableWidget:
        self.result_table = QTableWidget(0, 3)
        self.result_table.setObjectName("results")
        self.result_table.setHorizontalHeaderLabels(["路径", "规则分", "语义分"])
        self.result_table.verticalHeader().setVisible(False)
        self.result_table.setShowGrid(False)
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

    # ---------- 事件 ----------
    def on_warmup_done(self, ok, err):
        if ok:
            self.status_label.setText("语义模型就绪。选择磁盘后点击「开始扫描」")
        else:
            self.status_label.setText(f"语义模型加载失败，将仅用规则匹配：{err}")

    def selected_drives(self):
        return [b.text() for b in self.drive_buttons if b.isChecked()]

    def toggle_select_all(self):
        # 已全选则全部取消，否则全部选中
        all_on = all(b.isChecked() for b in self.drive_buttons)
        for b in self.drive_buttons:
            b.setChecked(not all_on)

    def start_scan(self):
        roots = self.selected_drives()
        if not roots:
            self.status_label.setText("请先选择至少一个磁盘")
            return
        self.prepared = []
        self.result_table.setRowCount(0)
        self.keyword_edit.setEnabled(False)
        self.scan_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status_label.setText(f"正在扫描 {'、'.join(roots)} ...")

        self._scan_worker = ScanWorker(roots)
        self._scan_worker.progress.connect(self.on_scan_progress)
        self._scan_worker.done.connect(self.on_scan_done)
        self._scan_worker.error.connect(
            lambda e: self.status_label.setText(f"扫描出错：{e}")
        )
        self._scan_worker.start()

    def stop_scan(self):
        if self._scan_worker:
            self._scan_worker.stop()

    def on_scan_progress(self, n):
        self.status_label.setText(f"正在扫描... 已发现 {n} 个文件夹")

    def on_scan_done(self, paths):
        self.stop_btn.setEnabled(False)
        self.status_label.setText(f"扫描完成，共 {len(paths)} 个文件夹，正在预处理...")
        self._prepare_worker = PrepareWorker(paths)
        self._prepare_worker.progress.connect(self.on_prepare_progress)
        self._prepare_worker.done.connect(self.on_prepare_done)
        self._prepare_worker.start()

    def on_prepare_progress(self, cur, total):
        self.status_label.setText(f"预处理 {cur}/{total} ...")

    def on_prepare_done(self, prepared):
        self.prepared = prepared
        self.scan_btn.setEnabled(True)
        self.keyword_edit.setEnabled(True)
        self.keyword_edit.setFocus()
        self.status_label.setText(f"就绪，共 {len(prepared)} 个文件夹，输入关键词开始搜索")
        if self.keyword_edit.text().strip():
            self.start_match()

    # ---------- 匹配 ----------
    def start_match(self):
        if not self.prepared:
            return
        q = self.keyword_edit.text().strip()
        if not q:
            self.result_table.setRowCount(0)
            self.status_label.setText(f"就绪，共 {len(self.prepared)} 个文件夹，输入关键词开始搜索")
            return
        self._gen += 1
        gen = self._gen
        # 勾选语义重排、依赖齐全、且模型确实加载成功，才走语义路径
        use_sem = (
            self.semantic_cb.isChecked()
            and semantic.is_available()
            and semantic.is_ready()
        )
        self.status_label.setText(f"正在匹配「{q}」...")
        self._match_worker = MatchWorker(
            gen, q, self.prepared, self.topn_spin.value(), use_sem
        )
        self._match_worker.done.connect(self.on_match_done)
        self._match_worker.start()

    def on_match_done(self, gen, results):
        if gen != self._gen:
            return
        self.result_table.setRowCount(0)
        if not results:
            self.result_table.setRowCount(1)
            item = QTableWidgetItem("没有匹配到文件夹，换个关键词试试")
            item.setForeground(QColor("#6b7280"))
            self.result_table.setItem(0, 0, item)
            self.result_table.setItem(0, 1, QTableWidgetItem(""))
            self.result_table.setItem(0, 2, QTableWidgetItem(""))
            self.status_label.setText(
                f"没有匹配结果。共 {len(self.prepared)} 个文件夹"
            )
            return

        self.status_label.setText(
            f"找到 {len(results)} 个匹配文件夹，共扫描 {len(self.prepared)} 个"
        )

        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self._updating_table = True
        try:
            self.result_table.setRowCount(len(results))
            for r, (rule_score, path, sem_score) in enumerate(results):
                name_item = QTableWidgetItem(path)
                name_item.setData(Qt.UserRole, path)
                name_item.setToolTip(path)
                # 预先标记为可编辑，右键重命名时才会真正放开编辑触发
                name_item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsEditable
                )
                self.result_table.setItem(r, 0, name_item)

                rule_item = QTableWidgetItem(f"{rule_score:.0f}")
                rule_item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                rule_item.setForeground(QColor("#6b7280"))
                self.result_table.setItem(r, 1, rule_item)

                if sem_score is None:
                    sem_item = QTableWidgetItem("—")
                    sem_item.setForeground(QColor("#9ca3af"))
                else:
                    sem_item = QTableWidgetItem(f"{sem_score:.3f}")
                    sem_item.setForeground(QColor("#1d4ed8"))
                    sem_item.setFont(mono)
                sem_item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self.result_table.setItem(r, 2, sem_item)
        finally:
            self._updating_table = False

    def open_item(self, item):
        row = item.row()
        path_item = self.result_table.item(row, 0)
        if not path_item:
            return
        path = path_item.data(Qt.UserRole)
        if path and os.path.isdir(path):
            os.startfile(path)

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
        """
        candidates = list(self.result_table.viewport().children())
        candidates += list(self.result_table.children())
        for child in candidates:
            if isinstance(child, QLineEdit):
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
        if self._scan_worker is not None and self._scan_worker.isRunning():
            self._scan_worker.stop()
            self._scan_worker.wait(3000)
        for w in (self._match_worker, self._prepare_worker, self._warmup_worker):
            if w is not None and w.isRunning():
                w.wait(3000)
