"""Тесты КР1, компонент 1: парсер — загрузка модели и поиск квантуемых слоёв.

Проверяется: обнаружение Conv/Gemm/MatMul с весами в initializer, определение
оси квантования (Conv -> 0, Gemm -> 0/1 по transB, MatMul -> 1), пропуск
rank-1 весов и весов не из initializer, конвертация FP16 -> FP32, подъём
старого opset до 13.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto

from helpers import (
    make_conv_model,
    make_constant_weight_model,
    make_gemm_model,
    make_matmul_model,
    make_matmul_rank1_model,
    make_old_opset_model,
    make_relu_only_model,
)
from parser import find_quantizable_layers, load_model


def opset_of(model) -> int:
    return max(
        (o.version for o in model.opset_import if o.domain in ("", "ai.onnx")),
        default=0,
    )


class ParserTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _load(self, model):
        path = os.path.join(self.dir, f"{self._testMethodName}.onnx")
        onnx.save(model, path)
        return load_model(path)

    def test_conv_found_axis0(self):
        t = find_quantizable_layers(self._load(make_conv_model()))
        self.assertEqual(len(t), 1)
        self.assertEqual(t[0]["op_type"], "Conv")
        self.assertEqual(t[0]["weight_name"], "W")
        self.assertEqual(t[0]["weight_shape"], [4, 3, 3, 3])
        self.assertEqual(t[0]["axis"], 0)

    def test_gemm_transb1_axis0(self):
        t = find_quantizable_layers(self._load(make_gemm_model(transb=1)))
        self.assertEqual(t[0]["op_type"], "Gemm")
        self.assertEqual(t[0]["weight_shape"], [4, 8])
        self.assertEqual(t[0]["axis"], 0)

    def test_gemm_transb0_axis1(self):
        t = find_quantizable_layers(self._load(make_gemm_model(transb=0)))
        self.assertEqual(t[0]["op_type"], "Gemm")
        self.assertEqual(t[0]["weight_shape"], [8, 4])
        self.assertEqual(t[0]["axis"], 1)

    def test_matmul_axis1(self):
        t = find_quantizable_layers(self._load(make_matmul_model()))
        self.assertEqual(t[0]["op_type"], "MatMul")
        self.assertEqual(t[0]["weight_shape"], [8, 4])
        self.assertEqual(t[0]["axis"], 1)

    def test_matmul_rank1_skipped(self):
        self.assertEqual(
            find_quantizable_layers(self._load(make_matmul_rank1_model())), []
        )

    def test_constant_weight_skipped(self):
        self.assertEqual(
            find_quantizable_layers(self._load(make_constant_weight_model())), []
        )

    def test_no_quantizable_ops(self):
        self.assertEqual(
            find_quantizable_layers(self._load(make_relu_only_model())), []
        )

    def test_fp16_converted_to_fp32(self):
        m = self._load(make_conv_model(dtype=np.float16))
        self.assertTrue(m.graph.initializer)
        self.assertTrue(
            all(i.data_type == TensorProto.FLOAT for i in m.graph.initializer),
            "инициализаторы должны стать FLOAT32",
        )
        self.assertEqual(m.graph.input[0].type.tensor_type.elem_type, TensorProto.FLOAT)
        self.assertEqual(m.graph.output[0].type.tensor_type.elem_type, TensorProto.FLOAT)
        self.assertEqual(len(find_quantizable_layers(m)), 1)

    def test_old_opset_upgraded_to_13(self):
        m = self._load(make_old_opset_model(opset=9))
        self.assertGreaterEqual(opset_of(m), 13)
        self.assertEqual(m.ir_version, 7)
        self.assertEqual(len(find_quantizable_layers(m)), 1)

    def test_target_fields_present(self):
        t = find_quantizable_layers(self._load(make_conv_model()))[0]
        self.assertEqual(
            set(t.keys()),
            {"node_name", "op_type", "weight_name", "weight_shape", "axis"},
        )


if __name__ == "__main__":
    unittest.main()
