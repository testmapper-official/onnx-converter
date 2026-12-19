"""Тесты КР1, компонент 2: квантование — per-channel scales, округление, DQ-узлы.

Проверяется: scale = max|w|/127 по каналу, симметричность (zero_point = 0),
ошибка квантования не превышает scale/2, структура DequantizeLinear
(INT8 + FLOAT32 scale + INT8 zero_point, axis соответствует целевому),
перепривязка потребителей, пропуск при конфликте осей, очистка graph.input.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from helpers import (
    make_axis_conflict_model,
    make_conv_model,
    make_gemm_model,
    make_matmul_model,
    make_shared_weight_model,
)
from parser import find_quantizable_layers, load_model
from quantizer import _quantize_per_channel, apply_quantization

# (фабрика, kwargs, ожидаемая ось) — матрица кейсов для численных проверок
CASES = [
    (make_conv_model, {}, 0),
    (make_gemm_model, {"transb": 0}, 1),
    (make_gemm_model, {"transb": 1}, 0),
    (make_matmul_model, {}, 1),
]


def expected_scales(w: np.ndarray, axis: int) -> np.ndarray:
    wm = np.moveaxis(w.astype(np.float32), axis, 0)
    return np.max(np.abs(wm.reshape(wm.shape[0], -1)), axis=1) / 127.0


class QuantizerTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _quantize(self, factory, **kw):
        path = os.path.join(self.dir, f"{self._testMethodName}.onnx")
        onnx.save(factory(**kw), path)
        original = onnx.load(path)
        model = load_model(path)
        targets = find_quantizable_layers(model)
        self.assertTrue(targets, "ожидались квантуемые слои")
        return apply_quantization(model, targets), targets, original

    @staticmethod
    def _inits(model) -> dict:
        return {i.name: i for i in model.graph.initializer}

    def test_scales_equal_max_abs_over_127(self):
        for factory, kw, axis in CASES:
            with self.subTest(factory=factory.__name__, kw=kw):
                qm, targets, original = self._quantize(factory, **kw)
                t = targets[0]
                w = numpy_helper.to_array(self._inits(original)[t["weight_name"]])
                s = numpy_helper.to_array(self._inits(qm)[t["weight_name"] + "_s"])
                np.testing.assert_allclose(s, expected_scales(w, t["axis"]), rtol=1e-6)

    def test_quant_dequant_error_within_half_scale(self):
        for factory, kw, axis in CASES:
            with self.subTest(factory=factory.__name__, kw=kw):
                qm, targets, original = self._quantize(factory, **kw)
                t = targets[0]
                w = numpy_helper.to_array(self._inits(original)[t["weight_name"]])
                q = numpy_helper.to_array(self._inits(qm)[t["weight_name"] + "_q"])
                s = numpy_helper.to_array(self._inits(qm)[t["weight_name"] + "_s"])
                # Деквантованный вес: q * scale по каналам
                shp = [1 if i != t["axis"] else -1 for i in range(w.ndim)]
                deq = (q.astype(np.float32) * s.reshape(shp))
                err = np.abs(w.astype(np.float32) - deq)
                bound = (s / 2.0).reshape(shp)
                self.assertTrue(
                    (err <= bound + 1e-6).all(),
                    "ошибка округления должна быть <= scale/2 по каждому элементу",
                )

    def test_q_int8_range_and_zero_point_zero(self):
        for factory, kw, _ in CASES:
            with self.subTest(factory=factory.__name__, kw=kw):
                qm, targets, _ = self._quantize(factory, **kw)
                inits = self._inits(qm)
                t = targets[0]
                q = numpy_helper.to_array(inits[t["weight_name"] + "_q"])
                zp = numpy_helper.to_array(inits[t["weight_name"] + "_zp"])
                self.assertEqual(q.dtype, np.int8)
                self.assertTrue((q >= -128).all() and (q <= 127).all())
                self.assertEqual(zp.dtype, np.int8)
                self.assertTrue((zp == 0).all(), "симметричная схема -> zero_point = 0")

    def test_dq_node_structure(self):
        qm, targets, _ = self._quantize(make_gemm_model, transb=0)
        dqs = [n for n in qm.graph.node if n.op_type == "DequantizeLinear"]
        self.assertEqual(len(dqs), len(targets))
        inits = self._inits(qm)
        for t in targets:
            dq = next(n for n in dqs if n.name == f"Dequant_{t['weight_name']}")
            self.assertEqual(
                list(dq.input),
                [t["weight_name"] + suffix for suffix in ("_q", "_s", "_zp")],
            )
            axis = next(a.i for a in dq.attribute if a.name == "axis")
            self.assertEqual(axis, t["axis"])
            q_i, s_i, zp_i = (inits[dq.input[i]] for i in range(3))
            self.assertEqual(q_i.data_type, TensorProto.INT8)
            self.assertEqual(s_i.data_type, TensorProto.FLOAT)
            self.assertEqual(zp_i.data_type, TensorProto.INT8)
            s_arr = numpy_helper.to_array(s_i)
            self.assertEqual(s_arr.shape, (q_i.dims[t["axis"]],))

    def test_weight_rewired_and_original_removed(self):
        qm, targets, _ = self._quantize(make_conv_model)
        inits = self._inits(qm)
        self.assertNotIn("W", inits, "оригинальный FP32-вес должен быть удалён")
        self.assertIn("W_q", inits)
        self.assertEqual(inits["W_q"].data_type, TensorProto.INT8)
        conv = next(n for n in qm.graph.node if n.op_type == "Conv")
        self.assertEqual(conv.input[1], "W_dq")

    def test_bias_untouched(self):
        qm, _, _ = self._quantize(make_conv_model)
        inits = self._inits(qm)
        self.assertIn("B", inits)
        self.assertEqual(inits["B"].data_type, TensorProto.FLOAT)
        conv = next(n for n in qm.graph.node if n.op_type == "Conv")
        self.assertEqual(conv.input[2], "B", "bias не должен перепривязываться")

    def test_shared_weight_quantized_once(self):
        qm, targets, _ = self._quantize(make_shared_weight_model)
        self.assertEqual(len(targets), 2, "оба Conv должны быть найдены")
        dqs = [n for n in qm.graph.node if n.op_type == "DequantizeLinear"]
        self.assertEqual(len(dqs), 1, "общий вес квантуется одним DQ-узлом")
        for name in ("conv1", "conv2"):
            node = next(n for n in qm.graph.node if n.name == name)
            self.assertEqual(node.input[1], "W_dq")

    def test_axis_conflict_skipped(self):
        qm, targets, _ = self._quantize(make_axis_conflict_model)
        self.assertEqual(len(targets), 2, "оба узла находятся парсером")
        self.assertIn("W", self._inits(qm), "вес с конфликтом осей остаётся FP32")
        dqs = [n for n in qm.graph.node if n.op_type == "DequantizeLinear"]
        self.assertEqual(dqs, [])
        onnx.checker.check_model(qm)

    def test_graph_input_cleaned(self):
        m = make_conv_model()
        m.graph.input.append(
            helper.make_tensor_value_info("W", TensorProto.FLOAT, [4, 3, 3, 3])
        )
        path = os.path.join(self.dir, f"{self._testMethodName}.onnx")
        onnx.save(m, path)
        model = load_model(path)
        qm = apply_quantization(model, find_quantizable_layers(model))
        self.assertNotIn(
            "W", [i.name for i in qm.graph.input],
            "квантованный вес не должен числиться во входах графа",
        )

    def test_unit_quantize_per_channel_direct(self):
        rng = np.random.default_rng(0)
        w = rng.standard_normal((3, 4, 2)).astype(np.float32)
        for axis in (0, 1, 2):
            with self.subTest(axis=axis):
                q, s = _quantize_per_channel(w, axis=axis)
                self.assertEqual(q.shape, w.shape)
                self.assertEqual(s.shape, (w.shape[axis],))
                np.testing.assert_allclose(s, expected_scales(w, axis), rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
