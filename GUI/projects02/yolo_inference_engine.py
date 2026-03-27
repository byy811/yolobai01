# yolo_inference_engine.py
import os
import cv2
import numpy as np
from ultralytics import YOLO

class YOLOInferenceEngine:
    """
    封装 YOLO 模型的加载、推理、画图和类别统计等逻辑。
    支持 PyTorch 和 ONNX Runtime 模式。
    """
    def __init__(self, model_path="traffic_sign_detector.pt", task='detect'):
        self.model_path = model_path
        self.task = task
        self.model = None
        self.is_onnx_mode = False

        # 尝试加载模型
        try:
            self._load_model()
        except Exception as e:
            raise RuntimeError(f"模型加载失败: {e}")

    def _load_model(self):
        """内部方法，用于加载模型"""
        # 如果模型路径以 .onnx 结尾，则视为 ONNX 模式
        if self.model_path.lower().endswith(".onnx"):
            self.is_onnx_mode = True
        else:
            self.is_onnx_mode = False # 可能是 .pt 或其他 PyTorch 格式

        # 如果指定了ONNX模式但ONNX文件不存在，尝试导出
        if self.is_onnx_mode and not os.path.exists(self.model_path):
            pt_model_path = os.path.splitext(self.model_path)[0] + ".pt"
            if os.path.exists(pt_model_path):
                print(f"ONNX 模型 '{self.model_path}' 不存在，尝试从 '{pt_model_path}' 导出...")
                temp_model = YOLO(pt_model_path)
                temp_model.export(format='onnx', filename=self.model_path)
                print("ONNX 导出成功！")
            else:
                raise FileNotFoundError(f"ONNX 模型 '{self.model_path}' 及其对应的 PyTorch 模型 '{pt_model_path}' 均未找到。")
        elif not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件未找到: {self.model_path}")

        # 加载模型 (YOLOv8 会自动根据文件后缀和任务类型识别加载方式)
        self.model = YOLO(self.model_path, task=self.task)
        print(f"模型 '{self.model_path}' 加载成功，模式: {'ONNX' if self.is_onnx_mode else 'PyTorch'}")


    def set_model_path(self, new_model_path, use_onnx):
        """动态设置模型路径，并重新加载模型"""
        base_name = os.path.splitext(new_model_path)[0]
        final_path = base_name + (".onnx" if use_onnx else ".pt")

        if final_path != self.model_path:
            self.model_path = final_path
            self._load_model() # 重新加载模型
            return True # 模型已更换

        # 如果模式切换，但模型路径不变，也需要重新加载
        if use_onnx != self.is_onnx_mode:
            # 如果当前是.pt模式但用户要求onnx，或者反之
            if (self.is_onnx_mode and not use_onnx) or (not self.is_onnx_mode and use_onnx):
                self.model_path = final_path # 确保路径正确
                self._load_model()
                return True
        return False # 模型未更换


    def infer_and_annotate(self, frame, confidence):
        """
        对帧进行推理，并返回带标注的帧、检测数量和类别统计。
        """
        if self.model is None:
            raise RuntimeError("推理引擎未加载模型。")

        # 推理
        results = self.model(frame, conf=confidence, verbose=False)
        detections = results[0].boxes
        num_detections = len(detections)

        # 类别统计
        class_counts = self._count_classes(results[0])

        # 绘图
        annotated_frame = results[0].plot()

        # 显示模式标记
        mode_str = "ONNX Runtime" if self.is_onnx_mode else "PyTorch"
        cv2.putText(annotated_frame, f"Mode: {mode_str}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(annotated_frame, f"Count: {num_detections}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        return annotated_frame, num_detections, class_counts

    def _count_classes(self, result):
        """内部方法，统计各类别的检测数量"""
        class_counts = {}
        if result.boxes is not None and len(result.boxes) > 0:
            class_ids = result.boxes.cls.cpu().numpy()
            for class_id in class_ids:
                class_id = int(class_id)
                class_name = result.names[class_id] if class_id in result.names else f"Class_{class_id}"
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        return class_counts