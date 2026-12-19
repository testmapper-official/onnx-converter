"""Конвертирует FP32 MobileNetV2 в FP16 — вход FP16-модели для демо ветки
FP16 -> FP32 парсера (DequantizeLinear выдаёт float32, поэтому квантование
идёт после полной конвертации графа в FP32).

Запуск из корня репозитория: python demo/make_fp16_model.py
"""
import argparse
import os

import numpy as np
import onnx
import onnxruntime as ort
from onnxconverter_common import float16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="models/mobilenetv2.onnx")
    ap.add_argument("--dst", default="models/mobilenetv2_fp16.onnx")
    args = ap.parse_args()

    m = onnx.load(args.src)
    m16 = float16.convert_float_to_float16(m)
    onnx.save(m16, args.dst)

    # быстрая проверка, что FP16-модель валидна и работает в ORT
    sess = ort.InferenceSession(args.dst, providers=["CPUExecutionProvider"])
    feeds = {
        i.name: np.zeros(
            [d if isinstance(d, int) else 1 for d in i.shape], dtype=np.float16
        )
        for i in sess.get_inputs()
    }
    sess.run(None, feeds)
    print(f"[demo] FP16-модель сохранена: {args.dst} "
          f"({os.path.getsize(args.dst) / 1e6:.2f} MB), onnxruntime OK")


if __name__ == "__main__":
    main()
