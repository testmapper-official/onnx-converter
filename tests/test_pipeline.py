"""Тесты КР1, компонент 3: валидный экспорт + инференс в onnxruntime (end-to-end).

Проверяется: полный цикл load -> find -> apply -> checker -> save -> ORT на
матрице кейсов (FP32/FP16/старый opset/динамический batch), ограниченность
расхождения выходов, работа инструментов агента (quantize_and_export,
run_inference), CLI-путей run.py и verify.py, сжатие размера файла.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import subprocess
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort

from helpers import (
    make_conv_model,
    make_gemm_model,
    make_matmul_model,
    make_old_opset_model,
)
from parser import find_quantizable_layers, load_model
from quantizer import apply_quantization
from tools import (
    align_feeds,
    make_random_feeds,
    tool_quantize_and_export,
    tool_run_inference,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CASES = [
    ("conv_fp32", make_conv_model, {}),
    ("conv_fp16", make_conv_model, {"dtype": np.float16}),
    ("conv_dynamic_batch", make_conv_model, {"dynamic_batch": True}),
    ("conv_old_opset9", make_old_opset_model, {}),
    ("gemm_transb0", make_gemm_model, {"transb": 0}),
    ("gemm_transb1", make_gemm_model, {"transb": 1}),
    ("matmul", make_matmul_model, {}),
]


def max_abs_diff(a, b) -> float:
    return max(
        float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64))))
        for x, y in zip(a, b)
    )


def output_max(a) -> float:
    return max(float(np.max(np.abs(x.astype(np.float64)))) for x in a)


class PipelineE2ETest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _pipeline(self, factory, name="e2e", **kw):
        src = os.path.join(self.dir, f"{name}_orig.onnx")
        dst = os.path.join(self.dir, f"{name}_int8.onnx")
        onnx.save(factory(**kw), src)
        model = load_model(src)
        targets = find_quantizable_layers(model)
        self.assertTrue(targets)
        model = apply_quantization(model, targets)
        onnx.checker.check_model(model)
        onnx.save(model, dst)
        return src, dst

    def test_e2e_all_cases_valid_and_close(self):
        for name, factory, kw in CASES:
            with self.subTest(case=name):
                src, dst = self._pipeline(factory, name=name, **kw)
                s1 = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
                s2 = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
                feeds = make_random_feeds(s1, seed=0)
                o1 = s1.run(None, feeds)
                o2 = s2.run(None, align_feeds(feeds, s2))
                self.assertEqual(
                    [list(o.shape) for o in o1],
                    [list(o.shape) for o in o2],
                    "формы выходов должны совпадать",
                )
                diff = max_abs_diff(o1, o2)
                bound = 0.05 * output_max(o1) + 1e-3
                self.assertLessEqual(
                    diff, bound,
                    f"{name}: max|diff|={diff:.4f} превышает {bound:.4f}",
                )

    def test_tool_quantize_and_export_fp16(self):
        src = os.path.join(self.dir, "tool_fp16_orig.onnx")
        out = os.path.join(self.dir, "tool_fp16_int8.onnx")
        onnx.save(make_conv_model(dtype=np.float16), src)
        r = tool_quantize_and_export(src, out)
        self.assertTrue(r.get("ok"), r)
        self.assertGreater(r["quantized_layers"], 0)
        self.assertTrue(os.path.isfile(out))

    def test_tool_run_inference_fp16(self):
        src = os.path.join(self.dir, "inf_fp16_orig.onnx")
        out = os.path.join(self.dir, "inf_fp16_int8.onnx")
        onnx.save(make_conv_model(dtype=np.float16), src)
        self.assertTrue(tool_quantize_and_export(src, out).get("ok"))
        s1 = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
        ref = output_max(s1.run(None, make_random_feeds(s1, seed=0)))
        r = tool_run_inference(src, out)
        self.assertTrue(r.get("ok"), r)
        self.assertLessEqual(r["max_abs_diff"], 0.05 * ref + 1e-3)

    def test_cli_run_py(self):
        src = os.path.join(self.dir, "cli_orig.onnx")
        dst = os.path.join(self.dir, "cli_int8.onnx")
        onnx.save(make_conv_model(), src)
        p = subprocess.run(
            [sys.executable, os.path.join("src", "run.py"), "--model", src, "--out", dst],
            cwd=ROOT, capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("[parser]", p.stdout)
        self.assertIn("max |diff|", p.stdout)

    def test_cli_verify_py(self):
        _, dst = self._pipeline(make_gemm_model, name="cli_verify")
        p = subprocess.run(
            [sys.executable, os.path.join("src", "verify.py"), "--model", dst],
            cwd=ROOT, capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("[OK]", p.stdout)

    def test_size_reduced_significantly(self):
        src, dst = self._pipeline(
            make_conv_model, name="size",
            in_channels=16, out_channels=256, kernel=5, hw=12,
        )
        self.assertLess(
            os.path.getsize(dst), 0.5 * os.path.getsize(src),
            "INT8-файл должен быть вдвое-втрое меньше FP32 при весовой доминанте",
        )


if __name__ == "__main__":
    unittest.main()
