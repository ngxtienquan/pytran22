# -*- coding: utf-8 -*-
"""
Custom Multi-Tab Batch Video Translation & Dubbing GUI Window.

Features:
- Multi-Tab interface (Tab #1, Tab #2, Tab #3...)
- Recursive Input Directory Scanning ("Quét Thư Mục Input")
- Exact Input/Output Subfolder Structure Mirroring ("Đầu vào như nào, đầu ra như thế")
- Custom Pipeline Backend Integration (LID -> CapCut STT -> DeepSeek -> CapCut TTS -> Alignment -> Assembly)
- Multi-threaded Concurrent Task Pool (configurable 1 to 50 parallel workers)
- Dark-themed modern UI matching the screenshot
"""
import os
import shutil
import time
from pathlib import Path
from typing import List, Dict, Optional

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, Signal, QThread, QObject, QRunnable, QThreadPool
from PySide6.QtGui import QIcon, QColor, QFont
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget,
    QPushButton, QLabel, QComboBox, QFileDialog, QProgressBar,
    QTextEdit, QTableWidget, QTableWidgetItem, QHeaderView,
    QCheckBox, QSpinBox, QDoubleSpinBox, QLineEdit, QGroupBox,
    QFrame, QMessageBox, QSplitter, QStyle
)

from videotrans.configure.config import ROOT_DIR, tr, params, settings, logger, app_cfg
from videotrans.configure import config
from videotrans.task._custom_pipeline import CustomPipeline
from videotrans.task._pipeline_segment import PipelineSegment
from videotrans.tts._capcut_tts import CapCutTTS
from videotrans.recognition._stt_backends import STTBackendFactory
from videotrans.tts._tts_backends import TTSBackendFactory


VIDEO_EXTENSIONS = {'.mp4', '.mkv', '.avi', '.mov', '.flv', '.webm', '.ts', '.wmv', '.m4v', '.3gp'}


# ─── Dark Theme Stylesheet ───────────────────────────────────────────────
DARK_STYLESHEET = """
QMainWindow, QDialog, QWidget {
    background-color: #111827;
    color: #f3f4f6;
    font-family: "Segoe UI", "Microsoft YaHei", Arial, sans-serif;
    font-size: 13px;
}

QTabWidget::pane {
    border: 1px solid #1f2937;
    background-color: #1f2937;
    border-radius: 6px;
}

QTabBar::tab {
    background-color: #111827;
    color: #9ca3af;
    padding: 8px 16px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    border: 1px solid #1f2937;
    font-weight: bold;
}

QTabBar::tab:selected {
    background-color: #1f2937;
    color: #38bdf8;
    border-bottom: 2px solid #38bdf8;
}

QTabBar::tab:hover {
    background-color: #374151;
    color: #ffffff;
}

QGroupBox {
    border: 1px solid #374151;
    border-radius: 8px;
    margin-top: 10px;
    padding-top: 14px;
    font-weight: bold;
    color: #38bdf8;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}

QTableWidget {
    background-color: #1f2937;
    alternate-background-color: #111827;
    gridline-color: #374151;
    border: 1px solid #374151;
    border-radius: 6px;
    color: #f3f4f6;
    selection-background-color: #0284c7;
}

QHeaderView::section {
    background-color: #111827;
    color: #9ca3af;
    padding: 8px;
    border: none;
    border-bottom: 2px solid #374151;
    font-weight: bold;
}

QPushButton {
    background-color: #374151;
    color: #ffffff;
    border: none;
    padding: 8px 16px;
    border-radius: 6px;
    font-weight: bold;
}

QPushButton:hover {
    background-color: #4b5563;
}

QPushButton:pressed {
    background-color: #1f2937;
}

QPushButton#btnScan {
    background-color: #059669;
    color: #ffffff;
}
QPushButton#btnScan:hover {
    background-color: #10b981;
}

QPushButton#btnClear {
    background-color: #dc2626;
    color: #ffffff;
}
QPushButton#btnClear:hover {
    background-color: #ef4444;
}

QPushButton#btnStart {
    background-color: #0284c7;
    color: #ffffff;
    font-size: 14px;
    padding: 10px 24px;
}
QPushButton#btnStart:hover {
    background-color: #0369a1;
}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #374151;
    color: #f3f4f6;
    border: 1px solid #4b5563;
    border-radius: 4px;
    padding: 5px 8px;
}

QComboBox:hover, QLineEdit:hover {
    border-color: #38bdf8;
}

QComboBox QAbstractItemView {
    background-color: #1f2937;
    color: #f3f4f6;
    selection-background-color: #0284c7;
}

QProgressBar {
    border: 1px solid #374151;
    border-radius: 4px;
    text-align: center;
    background-color: #111827;
    color: #ffffff;
    font-weight: bold;
}

QProgressBar::chunk {
    background-color: #0284c7;
    border-radius: 3px;
}

QTextEdit {
    background-color: #0f172a;
    color: #38bdf8;
    border: 1px solid #374151;
    border-radius: 6px;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 12px;
}
"""


# ─── Worker Thread for Processing Single Video ───────────────────────────
class VideoProcessTask(QThread):
    """Executes CustomPipeline for a single video file."""
    sig_progress = Signal(int, str, int)  # (row_index, status_text, percent)
    sig_log = Signal(str)                  # (log_message)
    sig_finished = Signal(int, bool, str)  # (row_index, success, output_file)

    def __init__(
        self,
        row_index: int,
        video_file: str,
        input_base_dir: Optional[str],
        output_base_dir: str,
        source_lang: str,
        target_lang: str,
        parent=None
    ):
        super().__init__(parent)
        self.row_index = row_index
        self.video_file = video_file
        self.input_base_dir = input_base_dir
        self.output_base_dir = output_base_dir
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.is_stopped = False

    def run(self):
        video_path = Path(self.video_file)

        # ── Determine Output Path (Mirror Input Directory Structure) ──
        if self.input_base_dir and Path(self.input_base_dir).is_dir():
            try:
                rel_path = video_path.relative_to(Path(self.input_base_dir))
                target_out_dir = str((Path(self.output_base_dir) / rel_path).parent)
            except ValueError:
                target_out_dir = self.output_base_dir
        else:
            target_out_dir = self.output_base_dir

        Path(target_out_dir).mkdir(parents=True, exist_ok=True)

        self.sig_progress.emit(self.row_index, "Đang khởi tạo...", 5)
        self.sig_log.emit(f"[Task {self.row_index+1}] bắt đầu: {video_path.name} → {target_out_dir}")

        task_id = f"custom_gui_{self.row_index}_{int(time.time())}"

        def signal_handler(text="", type="logs"):
            if self.is_stopped:
                return
            if text:
                self.sig_log.emit(f"[{video_path.name}] {text}")
                # Parse progress percent if available
                if "Step 1" in text:
                    self.sig_progress.emit(self.row_index, "Chuẩn bị audio...", 10)
                elif "Step 2" in text:
                    self.sig_progress.emit(self.row_index, "Faster-Whisper LID...", 20)
                elif "Step 3" in text:
                    self.sig_progress.emit(self.row_index, "CapCut STT...", 35)
                elif "Step 4" in text:
                    self.sig_progress.emit(self.row_index, "Tránh đè câu...", 45)
                elif "Step 5" in text:
                    self.sig_progress.emit(self.row_index, "DeepSeek Dịch...", 60)
                elif "Step 6" in text:
                    self.sig_progress.emit(self.row_index, "TTS + Alignment...", 75)
                elif "Step 7" in text:
                    self.sig_progress.emit(self.row_index, "Ghép voice track...", 90)
                elif "Step 8" in text:
                    self.sig_progress.emit(self.row_index, "FFmpeg Mux video...", 95)

        try:
            pipeline = CustomPipeline(
                video_file=self.video_file,
                output_dir=target_out_dir,
                uuid=task_id,
            )
            # Attach custom log handler
            pipeline._signal_fn = signal_handler

            final_video = pipeline.run()

            self.sig_progress.emit(self.row_index, "Hoàn thành!", 100)
            self.sig_log.emit(f"[Task {self.row_index+1}] SUCCESS: {final_video}")
            self.sig_finished.emit(self.row_index, True, final_video)

        except Exception as e:
            self.sig_progress.emit(self.row_index, f"Lỗi: {str(e)[:30]}", 0)
            self.sig_log.emit(f"[Task {self.row_index+1}] ERROR: {e}")
            self.sig_finished.emit(self.row_index, False, str(e))

    def stop(self):
        self.is_stopped = True


# ─── Individual Tab Widget ───────────────────────────────────────────────
class BatchTabWidget(QWidget):
    """Single Tab containing a Video Table, Controls, and Task List."""
    sig_log = Signal(str)

    def __init__(self, tab_name: str, parent=None):
        super().__init__(parent)
        self.tab_name = tab_name
        self.input_dir: Optional[str] = None
        self.tasks: Dict[int, VideoProcessTask] = {}
        self.is_processing = False

        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)

        # ── Top Action Buttons Bar ──
        top_bar = QHBoxLayout()

        self.lbl_title = QLabel(f"Danh Sách Video ({self.tab_name})")
        self.lbl_title.setStyleSheet("font-size: 15px; font-weight: bold; color: #38bdf8;")
        top_bar.addWidget(self.lbl_title)

        top_bar.addStretch()

        self.btn_scan = QPushButton("Quét Thư Mục Input")
        self.btn_scan.setObjectName("btnScan")
        self.btn_scan.setIcon(self.style().standardIcon(QStyle.SP_DialogOpenButton))
        self.btn_scan.clicked.connect(self._scan_input_dir)
        top_bar.addWidget(self.btn_scan)

        self.btn_add_files = QPushButton("Thêm Video...")
        self.btn_add_files.setIcon(self.style().standardIcon(QStyle.SP_FileIcon))
        self.btn_add_files.clicked.connect(self._add_files_dialog)
        top_bar.addWidget(self.btn_add_files)

        self.btn_select_all = QPushButton("Tích Tất Cả")
        self.btn_select_all.clicked.connect(lambda: self._set_all_checkboxes(True))
        top_bar.addWidget(self.btn_select_all)

        self.btn_deselect_all = QPushButton("Bỏ Tích Tất Cả")
        self.btn_deselect_all.clicked.connect(lambda: self._set_all_checkboxes(False))
        top_bar.addWidget(self.btn_deselect_all)

        self.btn_clear = QPushButton("Xóa hết video")
        self.btn_clear.setObjectName("btnClear")
        self.btn_clear.setIcon(self.style().standardIcon(QStyle.SP_TrashIcon))
        self.btn_clear.clicked.connect(self._clear_all)
        top_bar.addWidget(self.btn_clear)

        layout.addLayout(top_bar)

        # ── Input Directory Display Banner ──
        self.lbl_input_dir = QLabel("Chưa chọn thư mục input (Hỗ trợ quét đệ quy các thư mục con)")
        self.lbl_input_dir.setStyleSheet("color: #9ca3af; font-style: italic; margin-left: 4px;")
        layout.addWidget(self.lbl_input_dir)

        # ── Main Video Table ──
        self.table = QTableWidget()
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels([
            "#", "Chọn", "Đường Dẫn Video (Input)", "Nguồn", "Dịch Sang", "Trạng Thái", "Tiến Trình"
        ])

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(6, QHeaderView.Fixed)
        self.table.setColumnWidth(6, 180)
        self.table.setAlternatingRowColors(True)

        layout.addWidget(self.table)

    # ── Actions & Methods ──

    def _scan_input_dir(self):
        dir_path = QFileDialog.getExistingDirectory(
            self, "Chọn Thư Mục Input (Tự động quét thư mục con)", ""
        )
        if not dir_path:
            return

        self.input_dir = dir_path
        self.lbl_input_dir.setText(f"📁 Input Directory: {dir_path}")

        # Scan recursively for all video files
        scanned_videos = []
        for root, _, files in os.walk(dir_path):
            for file in files:
                ext = Path(file).suffix.lower()
                if ext in VIDEO_EXTENSIONS:
                    full_path = os.path.join(root, file)
                    scanned_videos.append(full_path)

        scanned_videos.sort()

        if not scanned_videos:
            QMessageBox.information(
                self, "Thông báo", f"Không tìm thấy video nào trong: {dir_path}"
            )
            return

        self._add_videos_to_table(scanned_videos)
        self.sig_log.emit(
            f"[{self.tab_name}] Đã quét {len(scanned_videos)} video từ {dir_path}"
        )

    def _add_files_dialog(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Chọn các file Video", "", "Video Files (*.mp4 *.mkv *.avi *.mov *.flv *.webm)"
        )
        if files:
            self._add_videos_to_table(files)

    def _add_videos_to_table(self, video_paths: List[str]):
        current_row_count = self.table.rowCount()

        for video_path in video_paths:
            row = self.table.rowCount()
            self.table.insertRow(row)

            # 0. STT
            item_num = QTableWidgetItem(str(row + 1))
            item_num.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 0, item_num)

            # 1. Checkbox
            chk_widget = QWidget()
            chk_layout = QHBoxLayout(chk_widget)
            chk_layout.setContentsMargins(0, 0, 0, 0)
            chk_layout.setAlignment(Qt.AlignCenter)
            chk = QCheckBox()
            chk.setChecked(True)
            chk_layout.addWidget(chk)
            self.table.setCellWidget(row, 1, chk_widget)

            # 2. Path (Show relative path if scanned from folder)
            if self.input_dir and video_path.startswith(self.input_dir):
                display_path = os.path.relpath(video_path, self.input_dir)
            else:
                display_path = video_path

            item_path = QTableWidgetItem(display_path)
            item_path.setToolTip(video_path)
            item_path.setData(Qt.UserRole, video_path)  # store absolute path
            self.table.setItem(row, 2, item_path)

            # 3. Source Lang Dropdown
            combo_src = QComboBox()
            combo_src.addItems(["Automatic (Whisper LID)", "English", "Chinese", "Japanese", "Korean", "French", "German", "Spanish", "Vietnamese"])
            combo_src.setCurrentIndex(0)
            self.table.setCellWidget(row, 3, combo_src)

            # 4. Target Lang Dropdown
            combo_tgt = QComboBox()
            combo_tgt.addItems(["Vietnamese", "French", "English", "Chinese", "Japanese", "Korean", "German", "Spanish"])
            combo_tgt.setCurrentIndex(0)
            self.table.setCellWidget(row, 4, combo_tgt)

            # 5. Status Text
            item_status = QTableWidgetItem("Đang chờ...")
            item_status.setTextAlignment(Qt.AlignCenter)
            item_status.setForeground(QColor("#9ca3af"))
            self.table.setItem(row, 5, item_status)

            # 6. Progress Bar
            pbar = QProgressBar()
            pbar.setValue(0)
            pbar.setFixedHeight(18)
            self.table.setCellWidget(row, 6, pbar)

    def _set_all_checkboxes(self, state: bool):
        for row in range(self.table.rowCount()):
            widget = self.table.cellWidget(row, 1)
            if widget:
                chk = widget.findChild(QCheckBox)
                if chk:
                    chk.setChecked(state)

    def _clear_all(self):
        self.table.setRowCount(0)
        self.tasks.clear()
        self.sig_log.emit(f"[{self.tab_name}] Đã xóa toàn bộ video trong danh sách.")

    def get_selected_rows(self) -> List[int]:
        selected = []
        for row in range(self.table.rowCount()):
            widget = self.table.cellWidget(row, 1)
            if widget:
                chk = widget.findChild(QCheckBox)
                if chk and chk.isChecked():
                    selected.append(row)
        return selected

    def update_row_progress(self, row: int, status_text: str, percent: int):
        item_status = self.table.item(row, 5)
        if item_status:
            item_status.setText(status_text)
            if percent == 100:
                item_status.setForeground(QColor("#10b981"))  # Green
            elif "Lỗi" in status_text:
                item_status.setForeground(QColor("#ef4444"))  # Red
            else:
                item_status.setForeground(QColor("#38bdf8"))  # Blue

        pbar = self.table.cellWidget(row, 6)
        if isinstance(pbar, QProgressBar):
            pbar.setValue(percent)


# ─── Main GUI Window ─────────────────────────────────────────────────────
class CustomPipelineWindow(QMainWindow):
    """
    Main Multi-Tab Window for Batch Custom Video Translation.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(1280, 800)
        self.setWindowIcon(QIcon(f"{ROOT_DIR}/videotrans/styles/icon.ico"))
        self.setWindowTitle("Auto Translate & Dubbing Pipeline — Custom Multi-Tab Batch Processor")

        self.tab_count = 0
        self.active_tasks: List[VideoProcessTask] = []
        self.max_concurrent_workers = 2

        self.setStyleSheet(DARK_STYLESHEET)
        self._init_ui()
        self._add_new_tab()  # Add initial Tab #1

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        # ── Splitter: Top (Tabs & Settings) / Bottom (Logs) ──
        splitter = QSplitter(Qt.Vertical)
        main_layout.addWidget(splitter)

        top_container = QWidget()
        top_layout = QVBoxLayout(top_container)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(8)

        # ── Global Settings Box ──
        group_settings = QGroupBox("⚙️ Cấu Hình Pipeline Dịch & Lồng Tiếng (Custom Backend)")
        group_layout = QHBoxLayout(group_settings)
        group_layout.setSpacing(12)

        # Output dir picker
        group_layout.addWidget(QLabel("Output Folder:"))
        self.txt_output_dir = QLineEdit()
        default_out = str(Path(ROOT_DIR) / "output")
        self.txt_output_dir.setText(params.get("output_dir") or default_out)
        group_layout.addWidget(self.txt_output_dir)

        btn_browse_out = QPushButton("Chọn...")
        btn_browse_out.clicked.connect(self._browse_output_dir)
        group_layout.addWidget(btn_browse_out)

        # STT Backend
        group_layout.addWidget(QLabel("STT Backend:"))
        self.combo_stt = QComboBox()
        self.combo_stt.addItems(STTBackendFactory.available_backends())
        self.combo_stt.setCurrentText(params.get("capcut_stt_backend", "volcengine"))
        self.combo_stt.currentTextChanged.connect(self._on_stt_backend_changed)
        group_layout.addWidget(self.combo_stt)

        # TTS Backend
        group_layout.addWidget(QLabel("TTS Backend:"))
        self.combo_tts = QComboBox()
        self.combo_tts.addItems(TTSBackendFactory.available_backends())
        self.combo_tts.setCurrentText(params.get("capcut_tts_backend", "doubao_volcengine"))
        self.combo_tts.currentTextChanged.connect(self._on_tts_backend_changed)
        group_layout.addWidget(self.combo_tts)

        # Voice role
        group_layout.addWidget(QLabel("Giọng đọc (Voice):"))
        self.combo_voice = QComboBox()
        self.combo_voice.setEditable(True)
        self._populate_voices()
        group_layout.addWidget(self.combo_voice)

        # Max Atempo
        group_layout.addWidget(QLabel("Max Atempo:"))
        self.spin_atempo = QDoubleSpinBox()
        self.spin_atempo.setRange(1.0, 1.50)
        self.spin_atempo.setSingleStep(0.05)
        self.spin_atempo.setValue(float(params.get("custom_pipeline_max_atempo", 1.30)))
        group_layout.addWidget(self.spin_atempo)

        # Concurrent Workers
        group_layout.addWidget(QLabel("Số Luồng Đồng Thời:"))
        self.spin_threads = QSpinBox()
        self.spin_threads.setRange(1, 50)
        self.spin_threads.setValue(2)
        group_layout.addWidget(self.spin_threads)

        top_layout.addWidget(group_settings)

        # ── Multi-Tab Bar ──
        tab_header_layout = QHBoxLayout()
        self.tab_widget = QTabWidget()
        self.tab_widget.setTabsClosable(True)
        self.tab_widget.tabCloseRequested.connect(self._close_tab)

        tab_header_layout.addWidget(self.tab_widget)

        btn_add_tab = QPushButton("+ Tab Mới")
        btn_add_tab.setFixedWidth(100)
        btn_add_tab.clicked.connect(self._add_new_tab)
        tab_header_layout.addWidget(btn_add_tab, 0, Qt.AlignTop)

        top_layout.addLayout(tab_header_layout)

        # ── Start Button Bar ──
        btn_bar = QHBoxLayout()
        btn_bar.addStretch()

        self.btn_start_pipeline = QPushButton("▶ Bắt Đầu Dịch & Lồng Tiếng (Custom Pipeline)")
        self.btn_start_pipeline.setObjectName("btnStart")
        self.btn_start_pipeline.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.btn_start_pipeline.clicked.connect(self._start_batch_processing)
        btn_bar.addWidget(self.btn_start_pipeline)

        top_layout.addLayout(btn_bar)
        splitter.addWidget(top_container)

        # ── Bottom Log Console Panel ──
        log_container = QWidget()
        log_layout = QVBoxLayout(log_container)
        log_layout.setContentsMargins(0, 4, 0, 0)

        lbl_log_header = QLabel("📋 Nhật Ký Tiến Trình (Log Execution)")
        lbl_log_header.setStyleSheet("font-weight: bold; color: #38bdf8;")
        log_layout.addWidget(lbl_log_header)

        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        log_layout.addWidget(self.txt_log)

        splitter.addWidget(log_container)
        splitter.setSizes([550, 250])

    # ── Helpers & Events ──

    def _add_new_tab(self):
        self.tab_count += 1
        tab_name = f"Tab #{self.tab_count}"
        tab_content = BatchTabWidget(tab_name=tab_name, parent=self)
        tab_content.sig_log.connect(self.append_log)

        index = self.tab_widget.addTab(tab_content, tab_name)
        self.tab_widget.setCurrentIndex(index)
        self.append_log(f"[System] Đã mở {tab_name}")

    def _close_tab(self, index: int):
        if self.tab_widget.count() <= 1:
            QMessageBox.warning(self, "Cảnh báo", "Không thể đóng tab cuối cùng!")
            return
        tab_name = self.tab_widget.tabText(index)
        self.tab_widget.removeTab(index)
        self.append_log(f"[System] Đã đóng {tab_name}")

    def _browse_output_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Chọn Thư Mục Output", "")
        if dir_path:
            self.txt_output_dir.setText(dir_path)

    def _populate_voices(self):
        self.combo_voice.clear()
        try:
            voices = CapCutTTS.list_available_voices("vi")
            for v in voices:
                self.combo_voice.addItem(v["name"])
            curr_voice = params.get("doubao_tts_voice", "Vivi 2.0")
            self.combo_voice.setCurrentText(curr_voice)
        except Exception as e:
            self.combo_voice.addItem("Vivi 2.0")
            self.combo_voice.addItem("Luca 2.0")

    def _on_stt_backend_changed(self, backend: str):
        params["capcut_stt_backend"] = backend

    def _on_tts_backend_changed(self, backend: str):
        params["capcut_tts_backend"] = backend
        self._populate_voices()

    def append_log(self, text: str):
        timestamp = time.strftime("%H:%M:%S")
        self.txt_log.append(f"[{timestamp}] {text}")

    # ── Batch Execution Controller ──

    def _start_batch_processing(self):
        current_tab_widget = self.tab_widget.currentWidget()
        if not isinstance(current_tab_widget, BatchTabWidget):
            return

        selected_rows = current_tab_widget.get_selected_rows()
        if not selected_rows:
            QMessageBox.warning(
                self, "Thông báo", "Vui lòng tích chọn ít nhất 1 video trong bảng để bắt đầu!"
            )
            return

        output_dir = self.txt_output_dir.text().strip()
        if not output_dir:
            QMessageBox.warning(self, "Cảnh báo", "Vui lòng chọn thư mục Output!")
            return

        # Save current GUI settings to params
        params["capcut_stt_backend"] = self.combo_stt.currentText()
        params["capcut_tts_backend"] = self.combo_tts.currentText()
        params["doubao_tts_voice"] = self.combo_voice.currentText()
        params["custom_pipeline_max_atempo"] = self.spin_atempo.value()
        params["output_dir"] = output_dir

        self.max_concurrent_workers = self.spin_threads.value()

        self.append_log(
            f"=== BẮT ĐẦU CHẠY BATCH [{current_tab_widget.tab_name}] — "
            f"{len(selected_rows)} video chọn, {self.max_concurrent_workers} luồng đồng thời ==="
        )

        # Launch workers sequentially or in parallel queue
        self.pending_tasks = []
        for row in selected_rows:
            item_path = current_tab_widget.table.item(row, 2)
            video_file = item_path.data(Qt.UserRole) or item_path.text()

            combo_src = current_tab_widget.table.cellWidget(row, 3)
            combo_tgt = current_tab_widget.table.cellWidget(row, 4)

            src_lang = combo_src.currentText() if isinstance(combo_src, QComboBox) else "auto"
            tgt_lang = combo_tgt.currentText() if isinstance(combo_tgt, QComboBox) else "vi"

            task = VideoProcessTask(
                row_index=row,
                video_file=video_file,
                input_base_dir=current_tab_widget.input_dir,
                output_base_dir=output_dir,
                source_lang=src_lang,
                target_lang=tgt_lang,
                parent=self
            )

            task.sig_progress.connect(current_tab_widget.update_row_progress)
            task.sig_log.connect(self.append_log)
            task.sig_finished.connect(self._on_task_finished)

            self.pending_tasks.append(task)

        self._process_next_tasks()

    def _process_next_tasks(self):
        """Pool manager: run up to max_concurrent_workers at a time."""
        while len(self.active_tasks) < self.max_concurrent_workers and self.pending_tasks:
            next_task = self.pending_tasks.pop(0)
            self.active_tasks.append(next_task)
            next_task.start()

    def _on_task_finished(self, row_index: int, success: bool, output_file: str):
        # Remove from active tasks
        self.active_tasks = [t for t in self.active_tasks if t.row_index != row_index]
        self._process_next_tasks()

        if not self.active_tasks and not self.pending_tasks:
            self.append_log("🎉=== TẤT CẢ CÁC TASK TRONG BATCH ĐÃ HOÀN THÀNH ===🎉")
            QMessageBox.information(
                self, "Hoàn tất", "Đã hoàn thành toàn bộ các video đã chọn!"
            )
