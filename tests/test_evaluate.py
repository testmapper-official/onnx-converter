"""Тесты КР1, компонент 4: оценка качества квантования (src/evaluate.py).

Проверяется: препроцессинг изображений (resize/кроп/нормализация), softmax,
top-k метрики, сбор датасета из imagenette-layout'а, полный evaluate_pair на
синтетической модели (размер, сжатие, расхождение на случайном входе, метрика
задачи top-1/agreement на мини-датасете), детерминированность повторных
прогонов и работа инструмента агента tool_evaluate.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import tempfile
import unittest

import numpy as np
from PIL import Image

from evaluate import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    collect_images,
    evaluate_pair,
    load_image,
    softmax,
    topk_counts,
)
from parser import find_quantizable_layers, load_model
from quantizer import apply_quantization
from tools import TOOL_REGISTRY, tool_evaluate

WNID_MAP = {"n01440764": 0, "n02102040": 1}


def _save_png(path, w, h, seed):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _make_pair(tmpdir):
    """FP32-модель из фабрики -> сохранение -> квантование -> сохранение INT8."""
    import onnx

    from helpers import make_conv_model

    orig = os.path.join(tmpdir, "orig.onnx")
    quant = os.path.join(tmpdir, "quant.onnx")
    onnx.save(make_conv_model(dynamic_batch=True), orig)
    m = load_model(orig)
    targets = find_quantizable_layers(m)
    m = apply_quantization(m, targets)
    onnx.save(m, quant)
    return orig, quant


class TestPreprocessing(unittest.TestCase):
    def test_load_image_shape_and_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "img.png")
            _save_png(p, w=320, h=240, seed=0)  # неквадратное
            arr = load_image(p, size=64)
            self.assertEqual(arr.shape, (3, 64, 64))
            self.assertEqual(arr.dtype, np.float32)
            self.assertTrue(np.isfinite(arr).all())

    def test_load_image_normalization_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "img.png")
            _save_png(p, w=64, h=64, seed=1)
            arr = load_image(p, size=64)
            # после /255 и нормализации ImageNet значения центрируются около нуля
            self.assertLess(abs(float(arr.mean())), 3.0)
            # канал R нормируется вычитанием 0.485 — среднее по каналу близко к нулю
            self.assertLess(float(np.abs(arr[0].mean())), 2.0)

    def test_softmax_rows_sum_to_one(self):
        x = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        s = softmax(x)
        self.assertTrue(np.allclose(s.sum(axis=1), 1.0))
        self.assertTrue((s >= 0).all())

    def test_topk_counts(self):
        logits = np.array([
            [0.1, 0.9, 0.0, 0.0, 0.0, 0.2],  # порядок: 1,5,0,2,3,4
            [0.9, 0.1, 0.8, 0.0, 0.0, 0.0],  # порядок: 0,2,1,...
        ])
        labels = np.array([1, 2])
        counts = topk_counts(logits, labels, ks=(1, 2, 5))
        self.assertEqual(counts[1], 1)   # только вторая строка
        self.assertEqual(counts[2], 2)   # обе попадают в top-2
        self.assertEqual(counts[5], 2)

    def test_topk_counts_k_greater_than_classes(self):
        logits = np.array([[1.0, 2.0, 3.0]])
        labels = np.array([2])
        counts = topk_counts(logits, labels, ks=(1, 5))
        self.assertEqual(counts[1], 1)
        self.assertEqual(counts[5], 1)  # k > C не ломает подсчёт


class TestCollectImages(unittest.TestCase):
    def _make_tree(self, tmp):
        for wnid in WNID_MAP:
            d = os.path.join(tmp, wnid)
            os.makedirs(d, exist_ok=True)
            for i in range(3):
                _save_png(os.path.join(d, f"img_{wnid}_{i}.png"), 32, 32,
                          seed=hash(wnid + str(i)) % 2**31)

    def test_collect_labels_from_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_tree(tmp)
            items = collect_images(tmp, wnid_map=WNID_MAP)
            self.assertEqual(len(items), 6)
            self.assertTrue(all(lab is not None for _, lab in items))
            labels = [lab for _, lab in items]
            self.assertIn(0, labels)
            self.assertIn(1, labels)

    def test_collect_limit_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_tree(tmp)
            a = collect_images(tmp, wnid_map=WNID_MAP, limit=4, seed=0)
            b = collect_images(tmp, wnid_map=WNID_MAP, limit=4, seed=0)
            c = collect_images(tmp, wnid_map=WNID_MAP, limit=4, seed=1)
            self.assertEqual([p for p, _ in a], [p for p, _ in b])
            self.assertEqual(len(a), 4)
            # другой seed -> другая (но валидная) подвыборка
            self.assertTrue(all(lab is not None for _, lab in c))

    def test_collect_unknown_folder_gets_no_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "n99999999")
            os.makedirs(d)
            _save_png(os.path.join(d, "x.png"), 16, 16, seed=2)
            items = collect_images(tmp, wnid_map=WNID_MAP)
            self.assertEqual(len(items), 1)
            self.assertIsNone(items[0][1])


def _make_dataset(tmp):
    """Мини-датасет в imagenette-layout: val/<wnid>/<i>.png, по 2 изображения на класс."""
    d = os.path.join(tmp, "val")
    for i, wnid in enumerate(WNID_MAP):
        wd = os.path.join(d, wnid)
        os.makedirs(wd, exist_ok=True)
        for j in range(2):
            _save_png(os.path.join(wd, f"{j}.png"), 24, 20, seed=i * 10 + j)
    return d


class TestEvaluatePair(unittest.TestCase):

    def test_sizes_and_random_divergence(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig, quant = _make_pair(tmp)
            res = evaluate_pair(orig, quant)
            self.assertIn("orig_size_mb", res)
            self.assertIn("quant_size_mb", res)
            self.assertIn("compression", res)
            self.assertGreater(res["compression"], 0)
            self.assertGreater(res["random_max_abs_diff"], 0.0)
            self.assertNotIn("task_metric", res)

    def test_task_metric_on_mini_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig, quant = _make_pair(tmp)
            data = _make_dataset(tmp)
            res = evaluate_pair(orig, quant, data_dir=data, batch=2)
            t = res["task_metric"]
            self.assertEqual(t["n_images"], 4)
            self.assertTrue(t["labeled"])
            for key in ("orig_top1", "quant_top1", "orig_top5", "quant_top5"):
                self.assertGreaterEqual(t[key], 0.0)
                self.assertLessEqual(t[key], 1.0)
            self.assertGreaterEqual(t["agreement_top1"], 0.0)
            self.assertLessEqual(t["agreement_top1"], 1.0)
            self.assertGreaterEqual(t["dataset_mean_abs_diff"], 0.0)

    def test_repeatability(self):
        """Два прогона на одинаковых входах совпадают байт-в-байт (детерминизм)."""
        with tempfile.TemporaryDirectory() as tmp:
            orig, quant = _make_pair(tmp)
            data = _make_dataset(tmp)
            r1 = evaluate_pair(orig, quant, data_dir=data, batch=2)
            r2 = evaluate_pair(orig, quant, data_dir=data, batch=2)
            self.assertEqual(r1, r2)


class TestAgentTool(unittest.TestCase):
    def test_tool_evaluate_in_registry(self):
        self.assertIn("evaluate", TOOL_REGISTRY)

    def test_tool_evaluate_without_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig, quant = _make_pair(tmp)
            res = tool_evaluate(orig, quant)
            self.assertTrue(res["ok"])
            self.assertGreater(res["compression"], 0)

    def test_tool_evaluate_with_mini_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig, quant = _make_pair(tmp)
            data = _make_dataset(tmp)
            res = tool_evaluate(orig, quant, data_dir=data, limit=4, batch=2)
            self.assertTrue(res["ok"])
            self.assertEqual(res["task_metric"]["n_images"], 4)

    def test_tool_evaluate_missing_file(self):
        res = tool_evaluate("no_such_orig.onnx", "no_such_quant.onnx")
        self.assertFalse(res["ok"])
        self.assertIn("error", res)


if __name__ == "__main__":
    unittest.main()
