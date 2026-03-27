# main.py
import sys
import cv2
import os
import time
import numpy as np
import multiprocessing
from datetime import datetime

# 从新文件导入推理引擎
from yolo_inference_engine import YOLOInferenceEngine

from PyQt5.QtWidgets import (QApplication, QMainWindow, QLabel, QPushButton,
                             QVBoxLayout, QWidget, QHBoxLayout, QComboBox,
                             QSpinBox, QGroupBox, QStatusBar, QFileDialog,
                             QScrollArea, QFrame, QCheckBox)
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import QThread, pyqtSignal, Qt

# ----------------------------------------------------------------------
# 1. 核心检测线程 (现在只负责数据流和与推理引擎交互)
# ----------------------------------------------------------------------
class DetectionThread(QThread):
    change_pixmap_signal = pyqtSignal(QImage)
    fps_signal = pyqtSignal(float)
    detection_signal = pyqtSignal(int)
    class_count_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)
    finished_signal = pyqtSignal()
    progress_signal = pyqtSignal(int, int)

    def __init__(self, inference_engine: YOLOInferenceEngine, source=0,
                 source_type="camera", confidence=0.25, realtime_mode=True):
        super().__init__()
        self.running = True
        self.inference_engine = inference_engine # 接收推理引擎实例
        self.source = source
        self.source_type = source_type
        self.confidence = confidence
        self.realtime_mode = realtime_mode

        self.cap = None
        self.fps = 0

    def run(self):
        try:
            # 确保推理引擎已加载模型
            if self.inference_engine.model is None:
                self.error_signal.emit("推理引擎未准备好，请检查模型文件。")
                return

            if self.source_type == "image":
                self.process_image()
            else:
                self.process_video()

        except Exception as e:
            self.error_signal.emit(f"检测线程系统错误: {str(e)}")
        finally:
            self.cleanup()

    def process_image(self):
        """处理单张图片"""
        try:
            frame = cv2.imread(self.source)
            if frame is None:
                self.error_signal.emit("无法读取图片文件")
                return

            # 调用推理引擎进行推理和标注
            annotated_frame, num_detections, class_counts = \
                self.inference_engine.infer_and_annotate(frame, self.confidence)

            # 格式转换
            rgb_image = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            qt_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)

            # 发送信号
            self.change_pixmap_signal.emit(qt_image.copy())
            self.detection_signal.emit(num_detections)
            self.class_count_signal.emit(class_counts)
            self.finished_signal.emit()

        except Exception as e:
            self.error_signal.emit(f"图片处理错误: {str(e)}")

    def process_video(self):
        """处理视频流（支持性能测试模式）"""
        try:
            # 打开视频源
            if self.source_type == "camera":
                self.cap = cv2.VideoCapture(self.source)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                self.cap.set(cv2.CAP_PROP_FPS, 30)
                video_fps = 30
            else:
                self.cap = cv2.VideoCapture(self.source)
                video_fps = self.cap.get(cv2.CAP_PROP_FPS)
                if video_fps <= 0: video_fps = 25

            if not self.cap.isOpened():
                self.error_signal.emit(f"无法打开视频源: {self.source}")
                return

            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.source_type == "video" else 0
            frame_delay = 1.0 / video_fps

            frame_count = 0
            start_time = datetime.now()

            while self.running:
                frame_start = time.time()

                ret, frame = self.cap.read()
                if not ret:
                    if self.source_type == "video":
                        self.finished_signal.emit()
                    else:
                        self.error_signal.emit("摄像头读取失败")
                    break

                # 调用推理引擎进行推理和标注
                annotated_frame, num_detections, class_counts = \
                    self.inference_engine.infer_and_annotate(frame, self.confidence)

                # --- 信息叠加 --- (将模式信息从推理引擎处获取)
                # mode_str = "ONNX" if self.inference_engine.is_onnx_mode else "PyTorch" # 这行被infer_and_annotate内部处理了
                info_text = f"FPS: {self.fps:.1f} | Obj: {num_detections}" # Mode已经由infer_and_annotate画上
                cv2.putText(annotated_frame, info_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # --- 图片转换 ---
                rgb_image = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                qt_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)

                # --- 发送信号 ---
                self.change_pixmap_signal.emit(qt_image.copy())
                self.detection_signal.emit(num_detections)
                self.class_count_signal.emit(class_counts)

                if self.source_type == "video":
                    curr_pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
                    self.progress_signal.emit(curr_pos, total_frames)

                # --- FPS 计算 ---
                frame_count += 1
                if frame_count >= 15:
                    elapsed = (datetime.now() - start_time).total_seconds()
                    self.fps = frame_count / elapsed if elapsed > 0 else 0
                    self.fps_signal.emit(self.fps)
                    frame_count = 0
                    start_time = datetime.now()

                # --- 速度控制 ---
                if self.source_type == "video" and self.realtime_mode:
                    processing_time = time.time() - frame_start
                    wait_time = frame_delay - processing_time
                    if wait_time > 0:
                        time.sleep(wait_time)

        except Exception as e:
            self.error_signal.emit(f"视频处理错误: {str(e)}")

    def cleanup(self):
        if self.cap is not None:
            self.cap.release()

    def stop(self):
        self.running = False
        self.wait()

    def update_confidence(self, conf):
        self.confidence = conf

# ----------------------------------------------------------------------
# 2. 主界面 (UI) (现在它持有推理引擎实例并传递给线程)
# ----------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于YOLO的交通标志检测系统 (毕设专用版)")
        self.setGeometry(100, 100, 1250, 800)

        # 样式表 (省略，与原代码相同)
        self.setStyleSheet("""
            QMainWindow { background-color: #2b2b2b; }
            QLabel { color: #ffffff; }
            QPushButton {
                background-color: #0d7377; color: white; border: none;
                border-radius: 5px; padding: 10px; font-weight: bold;
            }
            QPushButton:hover { background-color: #14a085; }
            QPushButton:disabled { background-color: #555555; }
            QGroupBox {
                color: #ffffff; border: 2px solid #0d7377;
                border-radius: 5px; margin-top: 10px; font-weight: bold;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QComboBox, QSpinBox, QCheckBox {
                background-color: #3b3b3b; color: white;
                border: 1px solid #0d7377; border-radius: 3px; padding: 5px;
            }
            QCheckBox { padding: 8px; }
        """)

        # --- 布局初始化 (省略，与原代码相同) ---
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)

        video_layout = QVBoxLayout()
        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 3px solid #0d7377; background-color: #000; border-radius: 10px;")
        self.image_label.setMinimumSize(800, 600)
        self.image_label.setScaledContents(True)
        video_layout.addWidget(self.image_label)
        main_layout.addLayout(video_layout, 3)

        control_panel = QVBoxLayout()
        control_panel.setSpacing(15)

        btn_group = QGroupBox("系统控制")
        btn_layout = QVBoxLayout()

        self.start_btn = QPushButton("🎥 启动摄像头检测")
        self.start_btn.clicked.connect(self.start_detection)
        btn_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("⏹ 停止检测")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_detection)
        btn_layout.addWidget(self.stop_btn)

        hbox_file = QHBoxLayout()
        self.upload_image_btn = QPushButton("🖼 图片")
        self.upload_image_btn.clicked.connect(self.upload_image)
        hbox_file.addWidget(self.upload_image_btn)

        self.upload_video_btn = QPushButton("🎬 视频")
        self.upload_video_btn.clicked.connect(self.upload_video)
        hbox_file.addWidget(self.upload_video_btn)
        btn_layout.addLayout(hbox_file)

        self.snapshot_btn = QPushButton("📷 截图存证")
        self.snapshot_btn.setEnabled(False)
        self.snapshot_btn.clicked.connect(self.save_snapshot)
        btn_layout.addWidget(self.snapshot_btn)

        btn_group.setLayout(btn_layout)
        control_panel.addWidget(btn_group)

        settings_group = QGroupBox("参数与加速配置")
        settings_layout = QVBoxLayout()

        cam_layout = QHBoxLayout()
        cam_layout.addWidget(QLabel("设备:"))
        self.camera_combo = QComboBox()
        self.camera_combo.addItems([f"Camera {i}" for i in range(3)])
        cam_layout.addWidget(self.camera_combo)
        settings_layout.addLayout(cam_layout)

        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("阈值:"))
        self.conf_spinbox = QSpinBox()
        self.conf_spinbox.setRange(10, 95)
        self.conf_spinbox.setValue(40)
        self.conf_spinbox.setSuffix("%")
        self.conf_spinbox.valueChanged.connect(self.update_confidence)
        conf_layout.addWidget(self.conf_spinbox)
        settings_layout.addLayout(conf_layout)

        self.onnx_check = QCheckBox("启用 ONNX Runtime 加速")
        self.onnx_check.setToolTip("使用 ONNX 格式推理。首次勾选会自动导出模型。")
        # --- 核心修改：连接 ONNX 复选框的信号 ---
        self.onnx_check.stateChanged.connect(self._handle_onnx_mode_change)
        # ----------------------------------------
        settings_layout.addWidget(self.onnx_check)

        self.realtime_check = QCheckBox("视频原速播放")
        self.realtime_check.setChecked(True)
        self.realtime_check.setToolTip("勾选：正常观看\n不勾选：全速跑（用于测试最大FPS）")
        settings_layout.addWidget(self.realtime_check)

        settings_group.setLayout(settings_layout)
        control_panel.addWidget(settings_group)

        stats_group = QGroupBox("检测数据")
        stats_layout = QVBoxLayout()

        self.fps_label = QLabel("FPS: --")
        self.fps_label.setFont(QFont("Arial", 12, QFont.Bold))
        self.fps_label.setStyleSheet("color: #00ff00;")
        stats_layout.addWidget(self.fps_label)

        self.detection_label = QLabel("当前目标: 0")
        self.detection_label.setFont(QFont("Arial", 11))
        stats_layout.addWidget(self.detection_label)

        self.progress_label = QLabel("进度: --")
        stats_layout.addWidget(self.progress_label)

        self.source_label = QLabel("来源: 就绪")
        self.source_label.setWordWrap(True)
        self.source_label.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        stats_layout.addWidget(self.source_label)

        stats_group.setLayout(stats_layout)
        control_panel.addWidget(stats_group)

        class_group = QGroupBox("类别统计")
        class_layout = QVBoxLayout()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("background-color: #2b2b2b; border: none;")

        self.class_list_widget = QWidget()
        self.class_list_layout = QVBoxLayout()
        self.class_list_layout.setSpacing(2)
        self.class_list_widget.setLayout(self.class_list_layout)

        scroll.setWidget(self.class_list_widget)
        class_layout.addWidget(scroll)
        class_group.setLayout(class_layout)
        control_panel.addWidget(class_group, 1)

        main_layout.addLayout(control_panel, 1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("系统初始化完成 - 等待操作")

        # --- 核心修改：MainWindow 持有推理引擎实例 ---
        try:
            # 默认使用 PyTorch 模型路径，由推理引擎自行处理 ONNX 导出逻辑
            self.inference_engine = YOLOInferenceEngine(model_path="traffic_sign_detector.pt")
        except Exception as e:
            self.status_bar.showMessage(f"初始化推理引擎失败: {e}", 5000)
            self.start_btn.setEnabled(False) # 禁用启动按钮
            self.upload_image_btn.setEnabled(False)
            self.upload_video_btn.setEnabled(False)
            self.camera_combo.setEnabled(False)
            self.onnx_check.setEnabled(False) # ONNX复选框也禁用

        self.thread = None
        self.current_frame = None
        self.class_labels = {}

    def _handle_onnx_mode_change(self, state):
        """处理 ONNX 复选框状态变化，动态切换模型"""
        if self.thread and self.thread.isRunning():
            self.status_bar.showMessage("请先停止当前检测再切换模型模式。", 3000)
            self.onnx_check.blockSignals(True) # 暂时禁用信号
            self.onnx_check.setChecked(state == Qt.Unchecked) # 恢复到之前状态
            self.onnx_check.blockSignals(False) # 重新启用信号
            return

        use_onnx = (state == Qt.Checked)
        model_base_path = "traffic_sign_detector" # .pt 和 .onnx 的基名

        try:
            # 尝试切换模型。如果成功切换，inference_engine 会重新加载
            model_changed = self.inference_engine.set_model_path(
                model_base_path + ".pt", # 传入基名，由引擎自行判断后缀
                use_onnx
            )
            if model_changed:
                mode_str = "ONNX Runtime" if use_onnx else "PyTorch"
                self.status_bar.showMessage(f"模型已切换到 {mode_str} 模式，请重新启动检测。", 5000)
            else:
                self.status_bar.showMessage("模型模式未改变。", 3000) # 实际上不可能，因为stateChanged已触发
        except Exception as e:
            self.status_bar.showMessage(f"切换模型模式失败: {e}", 5000)
            # 恢复复选框状态以示失败
            self.onnx_check.blockSignals(True)
            self.onnx_check.setChecked(not use_onnx)
            self.onnx_check.blockSignals(False)

    # --- 核心控制函数 ---
    def start_detection(self):
        if self.thread and self.thread.isRunning(): return
        if self.inference_engine.model is None:
            self.status_bar.showMessage("错误: 推理引擎未加载模型，无法启动。", 5000)
            return

        # 获取参数
        cam_id = self.camera_combo.currentIndex()
        conf = self.conf_spinbox.value() / 100.0
        # use_onnx 和 realtime_mode 不再直接传给线程，因为推理引擎已经处理了模式选择
        realtime = self.realtime_check.isChecked()

        # 启动线程，传入推理引擎实例
        self.thread = DetectionThread(
            inference_engine=self.inference_engine, # 传入共享的推理引擎实例
            source=cam_id,
            source_type="camera",
            confidence=conf,
            realtime_mode=realtime
        )
        self.run_thread("摄像头实时检测")

    def upload_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi *.mkv)")
        if path:
            self.stop_detection()
            if self.inference_engine.model is None:
                self.status_bar.showMessage("错误: 推理引擎未加载模型，无法启动。", 5000)
                return

            conf = self.conf_spinbox.value() / 100.0
            realtime = self.realtime_check.isChecked()

            self.thread = DetectionThread(
                inference_engine=self.inference_engine, # 传入共享的推理引擎实例
                source=path,
                source_type="video",
                confidence=conf,
                realtime_mode=realtime
            )
            self.run_thread(f"视频: {os.path.basename(path)}")

    def upload_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.jpg *.png *.bmp)")
        if path:
            self.stop_detection()
            if self.inference_engine.model is None:
                self.status_bar.showMessage("错误: 推理引擎未加载模型，无法启动。", 5000)
                return

            conf = self.conf_spinbox.value() / 100.0

            self.thread = DetectionThread(
                inference_engine=self.inference_engine, # 传入共享的推理引擎实例
                source=path,
                source_type="image",
                confidence=conf
            )
            self.run_thread(f"图片: {os.path.basename(path)}")

    def run_thread(self, source_text):
        self.setup_connections()
        self.thread.start()
        self.update_ui(detecting=True)
        self.source_label.setText(source_text)
        self.status_bar.showMessage(f"正在启动: {source_text} ...")

    def stop_detection(self):
        if self.thread:
            self.thread.stop()
            self.thread = None
        self.update_ui(detecting=False)
        self.status_bar.showMessage("检测已停止")
        self.fps_label.setText("FPS: --")

    def setup_connections(self):
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.fps_signal.connect(lambda x: self.fps_label.setText(f"FPS: {x:.1f}"))
        self.thread.detection_signal.connect(lambda x: self.detection_label.setText(f"当前目标: {x}"))
        self.thread.class_count_signal.connect(self.update_class_stats)
        self.thread.error_signal.connect(lambda x: self.status_bar.showMessage(x))
        self.thread.progress_signal.connect(self.update_progress)
        self.thread.finished_signal.connect(self.on_finished)

    # --- UI 更新逻辑 ---
    def update_ui(self, detecting):
        self.start_btn.setEnabled(not detecting and self.inference_engine.model is not None)
        self.upload_video_btn.setEnabled(not detecting and self.inference_engine.model is not None)
        self.upload_image_btn.setEnabled(not detecting and self.inference_engine.model is not None)
        self.camera_combo.setEnabled(not detecting and self.inference_engine.model is not None)

        # ONNX / Realtime checkbox 只有在非检测状态且模型加载成功时才可用
        self.onnx_check.setEnabled(not detecting and self.inference_engine.model is not None)
        self.realtime_check.setEnabled(not detecting and self.inference_engine.model is not None)

        self.stop_btn.setEnabled(detecting)
        self.snapshot_btn.setEnabled(detecting or self.current_frame is not None)

    def update_image(self, qt_img):
        self.current_frame = qt_img
        self.image_label.setPixmap(QPixmap.fromImage(qt_img))

    def update_class_stats(self, counts):
        for w in self.class_labels.values(): w.deleteLater()
        self.class_labels.clear()

        if not counts: return

        for name, count in sorted(counts.items(), key=lambda x: x[1], reverse=True):
            frame = QFrame()
            frame.setStyleSheet("background-color: #3b3b3b; border-radius: 4px; margin: 1px;")
            layout = QHBoxLayout(frame)
            layout.setContentsMargins(5, 2, 5, 2)

            lbl_name = QLabel(name)
            lbl_name.setStyleSheet("color: #14a085; font-weight: bold;")
            lbl_count = QLabel(str(count))
            lbl_count.setStyleSheet("background-color: #0d7377; border-radius: 8px; padding: 0 6px;")

            layout.addWidget(lbl_name)
            layout.addStretch()
            layout.addWidget(lbl_count)

            self.class_list_layout.addWidget(frame)
            self.class_labels[name] = frame

    def update_progress(self, curr, total):
        if total > 0:
            self.progress_label.setText(f"进度: {int(curr/total*100)}%")

    def update_confidence(self, val):
        if self.thread and self.thread.isRunning():
            self.thread.update_confidence(val / 100.0)

    def save_snapshot(self):
        if self.current_frame:
            name = f"snapshot_{datetime.now().strftime('%H%M%S')}.png"
            self.current_frame.save(name)
            self.status_bar.showMessage(f"截图已保存: {name}", 3000)

    def on_finished(self):
        self.status_bar.showMessage("任务完成")
        self.update_ui(detecting=False)

    def closeEvent(self, event):
        self.stop_detection()
        event.accept()

if __name__ == "__main__":
    multiprocessing.freeze_support()
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())