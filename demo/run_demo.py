"""Демо КР1: преобразование FP32/FP16 ONNX-модели в INT8 инструментами проекта.

Шаги:
 1. строит FP16-версию MobileNetV2 (если её ещё нет) — тем самым покрываются
    оба входных формата из задания (FP32 и FP16);
 2. прогоняет детерминированный пайплайн parser -> quantizer -> export — это
    те же инструменты, которые вызывает LLM-агент;
 3. проверяет результат через src/verify.py (checker + структура DQ + ORT);
 4. печатает таблицу размеров и подсказку по живому запуску LLM-агента;
 5. если скачан датасет imagenette (data/imagenette2-160/val) — оценивает
    качество квантования (размер, расхождение, метрика задачи top-1/top-5)
    и сохраняет метрики в metrics/mobilenetv2_int8_eval.json и
    metrics/mobilenetv2_fp16_int8_eval.json.

Запуск из корня репозитория:  python demo/run_demo.py
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

MODELS = [
    ("models/mobilenetv2.onnx", "FP32 исходная"),
    ("models/mobilenetv2_fp16.onnx", "FP16 (демо-вход)"),
    ("models/mobilenetv2_int8.onnx", "INT8 (из FP32)"),
    ("models/mobilenetv2_fp16_int8.onnx", "INT8 (из FP16)"),
]


def sh(*cmd):
    print("$", " ".join(cmd))
    p = subprocess.run(cmd, cwd=ROOT)
    if p.returncode != 0:
        sys.exit(p.returncode)


def main():
    if not os.path.isfile(os.path.join(ROOT, "models/mobilenetv2_fp16.onnx")):
        sh(PY, os.path.join("demo", "make_fp16_model.py"))

    sh(PY, os.path.join("src", "run.py"),
       "--model", "models/mobilenetv2_fp16.onnx",
       "--out", "models/mobilenetv2_fp16_int8.onnx")
    sh(PY, os.path.join("src", "verify.py"),
       "--model", "models/mobilenetv2_fp16_int8.onnx")

    print()
    print("=== Размеры моделей ===")
    print(f"{'вариант':<20}{'размер, MB':>14}")
    for rel, label in MODELS:
        path = os.path.join(ROOT, rel)
        if os.path.isfile(path):
            print(f"{label:<20}{os.path.getsize(path) / 1e6:>12.2f}")

    val = os.path.join(ROOT, "data", "imagenette2-160", "val")
    if os.path.isdir(val):
        print()
        print("=== Оценка качества (imagenette val, подвыборка 500) ===")
        sh(PY, os.path.join("src", "evaluate.py"),
           "--orig", "models/mobilenetv2.onnx",
           "--quant", "models/mobilenetv2_int8.onnx",
           "--data", "data/imagenette2-160/val", "--limit", "500",
           "--json", "metrics/mobilenetv2_int8_eval.json")
        sh(PY, os.path.join("src", "evaluate.py"),
           "--orig", "models/mobilenetv2_fp16.onnx",
           "--quant", "models/mobilenetv2_fp16_int8.onnx",
           "--data", "data/imagenette2-160/val", "--limit", "500",
           "--json", "metrics/mobilenetv2_fp16_int8_eval.json")
    else:
        print()
        print("(датасет data/imagenette2-160 не найден — метрика задачи пропущена; "
              "скачать и распаковать в data/, см. readme)")

    print()
    print("Живой прогон LLM-агента (нужен .env с OPENROUTER_API_KEY):")
    print("  python src/run_agent.py --model models/mobilenetv2_fp16.onnx "
          "--out models/mobilenetv2_fp16_int8.onnx")


if __name__ == "__main__":
    main()
