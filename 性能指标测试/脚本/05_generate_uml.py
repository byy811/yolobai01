"""
步骤 5 — UML 图生成脚本
项目：基于 YOLO 模型的交通标志实时检测研究

用途：
    生成三张 UML 图，满足任务书"软件工程设计"要求：
      1. 用例图 (Use Case Diagram)
      2. 类图   (Class Diagram)
      3. 时序图 (Sequence Diagram)

实现方式：
    使用 plantuml-markdown / plantuml 命令行生成 PNG 图片。
    如果 plantuml 未安装，退而用纯文本 ASCII 图保存为 .txt，
    你可以直接把 .txt 内容粘贴进在线工具 https://plantuml.com/plantuml

使用方法：
    pip install plantuml
    python 05_generate_uml.py

输出：
    paper_figures/uml_usecase.png   (或 .txt)
    paper_figures/uml_class.png
    paper_figures/uml_sequence.png
"""

from pathlib import Path
import subprocess
import sys

OUTPUT_DIR = Path("paper_figures")
OUTPUT_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────
# PlantUML 源码
# ─────────────────────────────────────────────

USECASE_UML = """
@startuml usecase
skinparam monochrome false
skinparam backgroundColor #FFFFFF
skinparam actorStyle awesome
left to right direction
title 交通标志实时检测系统 — 用例图

actor "用户" as User

rectangle "交通标志检测系统" {
    usecase "启动/退出系统"       as UC1
    usecase "选择输入模式"         as UC2
    usecase "  图片检测"           as UC2a
    usecase "  视频检测"           as UC2b
    usecase "  摄像头实时检测"     as UC2c
    usecase "选择推理引擎"         as UC3
    usecase "  PyTorch 推理"       as UC3a
    usecase "  ONNX Runtime 推理"  as UC3b
    usecase "查看检测结果"         as UC4
    usecase "导出/保存结果"        as UC5
    usecase "调整置信度阈值"       as UC6
    usecase "查看性能指标(FPS)"    as UC7
}

User --> UC1
User --> UC2
User --> UC3
User --> UC4
User --> UC5
User --> UC6
User --> UC7

UC2 ..> UC2a : <<extend>>
UC2 ..> UC2b : <<extend>>
UC2 ..> UC2c : <<extend>>
UC3 ..> UC3a : <<extend>>
UC3 ..> UC3b : <<extend>>

UC2 ..> UC3 : <<include>>
UC3 ..> UC4 : <<include>>
@enduml
"""

CLASS_UML = """
@startuml class
skinparam monochrome false
skinparam backgroundColor #FFFFFF
title 交通标志实时检测系统 — 类图

class MainWindow {
    - engine_type : str
    - conf_threshold : float
    - model : DetectionEngine
    + init_ui() : void
    + load_model(path: str) : void
    + switch_engine(engine: str) : void
    + set_threshold(val: float) : void
    + detect_image(path: str) : void
    + detect_video(path: str) : void
    + open_camera() : void
    + update_display(frame: ndarray) : void
}

interface DetectionEngine {
    + load(path: str) : void
    + predict(frame: ndarray) : list[Detection]
    + get_fps() : float
}

class PyTorchEngine {
    - model : YOLO
    - device : str
    + load(path: str) : void
    + predict(frame: ndarray) : list[Detection]
    + get_fps() : float
}

class ONNXEngine {
    - session : InferenceSession
    - input_name : str
    + load(path: str) : void
    + predict(frame: ndarray) : list[Detection]
    + get_fps() : float
}

class Detection {
    + bbox : list[float]
    + label : str
    + confidence : float
    + class_id : int
}

class DetectionThread {
    - engine : DetectionEngine
    - source : str
    + run() : void
    + stop() : void
    + result_ready : Signal
}

class Preprocessor {
    + resize(img: ndarray, size: int) : ndarray
    + normalize(img: ndarray) : ndarray
    + to_tensor(img: ndarray) : ndarray
}

class Postprocessor {
    + nms(boxes, scores, iou_thr: float) : list
    + draw_results(img, detections) : ndarray
    + calc_fps(times: list) : float
}

MainWindow "1" --> "1" DetectionThread : 创建
MainWindow "1" --> "1" DetectionEngine : 持有
DetectionThread --> DetectionEngine : 调用
DetectionEngine <|.. PyTorchEngine : 实现
DetectionEngine <|.. ONNXEngine : 实现
PyTorchEngine ..> Preprocessor : 使用
ONNXEngine ..> Preprocessor : 使用
PyTorchEngine ..> Postprocessor : 使用
ONNXEngine ..> Postprocessor : 使用
DetectionEngine ..> Detection : 返回
@enduml
"""

SEQUENCE_UML = """
@startuml sequence
skinparam monochrome false
skinparam backgroundColor #FFFFFF
title 交通标志实时检测系统 — 图片检测时序图

actor User as "用户"
participant MW as "MainWindow"
participant DT as "DetectionThread"
participant DE as "DetectionEngine\\n(ONNX/PyTorch)"
participant PP as "Preprocessor"
participant PS as "Postprocessor"

User -> MW : 点击"图片检测"按钮
activate MW
MW -> MW : 打开文件对话框
MW --> User : 显示文件浏览器
User -> MW : 选择图片文件

MW -> DT : start(source=image_path)
activate DT
DT -> DE : predict(frame)
activate DE
DE -> PP : resize + normalize
activate PP
PP --> DE : tensor (1×3×640×640)
deactivate PP

DE -> DE : forward pass
note right : PyTorch model.model(tensor)\\n或 OrtSession.run(...)

DE -> PS : nms + decode
activate PS
PS --> DE : list[Detection]
deactivate PS
DE --> DT : detections
deactivate DE

DT -> PS : draw_results(frame, detections)
activate PS
PS --> DT : annotated_frame
deactivate PS

DT --> MW : result_ready(annotated_frame, fps)
deactivate DT

MW -> MW : update_display(annotated_frame)
MW -> MW : update_fps_label(fps)
MW --> User : 显示检测结果 + FPS
deactivate MW
@enduml
"""

# ─────────────────────────────────────────────
# 生成函数
# ─────────────────────────────────────────────

DIAGRAMS = [
    ("uml_usecase",  USECASE_UML),
    ("uml_class",    CLASS_UML),
    ("uml_sequence", SEQUENCE_UML),
]


def try_plantuml(src_file: Path, out_dir: Path) -> bool:
    """尝试用本地 plantuml 命令生成 PNG，返回是否成功"""
    for cmd in ["plantuml", "java -jar plantuml.jar"]:
        try:
            result = subprocess.run(
                f"{cmd} -png -o {out_dir.resolve()} {src_file}",
                shell=True, capture_output=True, timeout=30
            )
            if result.returncode == 0:
                return True
        except Exception:
            continue
    return False


def save_txt(name: str, content: str):
    """回退：保存为纯文本 .puml 文件"""
    p = OUTPUT_DIR / f"{name}.puml"
    p.write_text(content.strip(), encoding="utf-8")
    return p


def main():
    print("\n" + "=" * 60)
    print("  UML 图生成")
    print("=" * 60)

    success_count = 0
    for name, src in DIAGRAMS:
        puml_file = OUTPUT_DIR / f"{name}.puml"
        puml_file.write_text(src.strip(), encoding="utf-8")

        print(f"\n[生成] {name}")
        if try_plantuml(puml_file, OUTPUT_DIR):
            print(f"  ✅ PNG 已生成 → paper_figures/{name}.png")
            success_count += 1
        else:
            print(f"  ⚠️  plantuml 未找到，已保存源码 → {puml_file}")
            print(f"      请将 .puml 内容粘贴到：https://www.plantuml.com/plantuml/uml/")

    print("\n" + "=" * 60)
    if success_count == len(DIAGRAMS):
        print("  ✅ 全部 UML 图已生成")
    else:
        print("  ℹ️  plantuml 未安装，已保存 .puml 源文件")
        print("  安装方法（任选）：")
        print("    方法1: pip install plantuml")
        print("    方法2: 在线生成 https://www.plantuml.com/plantuml/uml/")
        print("    方法3: VSCode 安装 PlantUML 插件直接预览")
    print("=" * 60)
    print("\n下一步：所有脚本已完成，请查看 GUIDE.docx 获取论文填写指引\n")


if __name__ == "__main__":
    main()