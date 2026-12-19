"""Фабрика синтетических ONNX-моделей для тестов.

Все модели маленькие и детерминированные (фиксированные seed у генераторов).
Каждая фабрика проверяет один сценарий парсера/квантования из КР1:
Conv / Gemm(transB=0,1) / MatMul / rank-1 веса / Constant-веса / общие веса /
конфликт осей / FP16 / старый opset / динамический batch.
"""
import numpy as np
from onnx import TensorProto, helper, numpy_helper

_DT = {np.float32: TensorProto.FLOAT, np.float16: TensorProto.FLOAT16}


def _wrap(graph, opset, ir_version=None):
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset)],
        producer_name="kr1-tests",
    )
    if ir_version is not None:
        model.ir_version = ir_version
    return model


def make_conv_model(opset=13, dtype=np.float32, dynamic_batch=False,
                    in_channels=3, out_channels=4, kernel=3, hw=8, ir_version=None):
    """Один Conv с weight/bias в initializer — базовый квантуемый кейс."""
    rng = np.random.default_rng(42)
    W = rng.standard_normal((out_channels, in_channels, kernel, kernel)).astype(dtype)
    B = rng.standard_normal((out_channels,)).astype(dtype)
    batch = "batch" if dynamic_batch else 1
    out_hw = hw - kernel + 1
    x = helper.make_tensor_value_info("x", _DT[dtype], [batch, in_channels, hw, hw])
    y = helper.make_tensor_value_info("y", _DT[dtype], [batch, out_channels, out_hw, out_hw])
    node = helper.make_node("Conv", ["x", "W", "B"], ["y"], name="conv0")
    graph = helper.make_graph(
        [node], "conv_graph", [x], [y],
        initializer=[numpy_helper.from_array(W, "W"), numpy_helper.from_array(B, "B")],
    )
    return _wrap(graph, opset, ir_version)


def make_gemm_model(transb=1, opset=13, ir_version=None):
    """Gemm с bias: transB=1 -> W[N,K] (ось 0), transB=0 -> W[K,N] (ось 1)."""
    rng = np.random.default_rng(7)
    K, N = 8, 4
    W = rng.standard_normal((N, K) if transb == 1 else (K, N)).astype(np.float32)
    b = rng.standard_normal((N,)).astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, K])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, N])
    node = helper.make_node("Gemm", ["x", "W", "b"], ["y"], transB=transb, name="gemm0")
    graph = helper.make_graph(
        [node], "gemm_graph", [x], [y],
        initializer=[numpy_helper.from_array(W, "W"), numpy_helper.from_array(b, "b")],
    )
    return _wrap(graph, opset, ir_version)


def make_matmul_model(opset=13, ir_version=None):
    """MatMul с rank-2 весом (K,N) — per-channel по оси 1, как в трансформерах."""
    rng = np.random.default_rng(11)
    W = rng.standard_normal((8, 4)).astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    node = helper.make_node("MatMul", ["x", "W"], ["y"], name="mm0")
    graph = helper.make_graph(
        [node], "matmul_graph", [x], [y],
        initializer=[numpy_helper.from_array(W, "W")],
    )
    return _wrap(graph, opset, ir_version)


def make_matmul_rank1_model(opset=13, ir_version=None):
    """MatMul с rank-1 весом (dot product) — парсер обязан такой пропускать."""
    rng = np.random.default_rng(17)
    W = rng.standard_normal((8,)).astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])
    node = helper.make_node("MatMul", ["x", "W"], ["y"], name="mm_rank1")
    graph = helper.make_graph(
        [node], "matmul_rank1_graph", [x], [y],
        initializer=[numpy_helper.from_array(W, "W")],
    )
    return _wrap(graph, opset, ir_version)


def make_constant_weight_model(opset=13, ir_version=None):
    """MatMul, чей вес — выход Constant-узла, а не initializer: парсер пропускает."""
    rng = np.random.default_rng(3)
    W = rng.standard_normal((8, 4)).astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    const = helper.make_node(
        "Constant", [], ["Wc"],
        value=numpy_helper.from_array(W, "Wc_val"), name="const0",
    )
    mm = helper.make_node("MatMul", ["x", "Wc"], ["y"], name="mm0")
    graph = helper.make_graph([const, mm], "const_weight_graph", [x], [y])
    return _wrap(graph, opset, ir_version)


def make_relu_only_model(opset=13, ir_version=None):
    """Модель без квантуемых op'ов (Add + Relu) — парсер возвращает пустой список."""
    rng = np.random.default_rng(5)
    A = rng.standard_normal((1, 3, 8, 8)).astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])
    add = helper.make_node("Add", ["x", "A"], ["h"], name="add0")
    relu = helper.make_node("Relu", ["h"], ["y"], name="relu0")
    graph = helper.make_graph(
        [add, relu], "relu_graph", [x], [y],
        initializer=[numpy_helper.from_array(A, "A")],
    )
    return _wrap(graph, opset, ir_version)


def make_shared_weight_model(opset=13, ir_version=None):
    """Два Conv с общим initializer W: квантование однократное, оба потребителя
    перепривязываются на выход одного DequantizeLinear."""
    rng = np.random.default_rng(9)
    W = rng.standard_normal((3, 3, 3, 3)).astype(np.float32)
    b1 = rng.standard_normal((3,)).astype(np.float32)
    b2 = rng.standard_normal((3,)).astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])
    h = helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, 3, 6, 6])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 4, 4])
    conv1 = helper.make_node("Conv", ["x", "W", "b1"], ["h"], name="conv1")
    conv2 = helper.make_node("Conv", ["h", "W", "b2"], ["y"], name="conv2")
    graph = helper.make_graph(
        [conv1, conv2], "shared_graph", [x], [y],
        initializer=[
            numpy_helper.from_array(W, "W"),
            numpy_helper.from_array(b1, "b1"),
            numpy_helper.from_array(b2, "b2"),
        ],
    )
    return _wrap(graph, opset, ir_version)


def make_axis_conflict_model(opset=13, ir_version=None):
    """Один вес W[8,4] используется как MatMul-вес (ось 1) и как Gemm-вес transB=1
    (ось 0) — конфликт осей, квантование должно пропустить такой вес."""
    rng = np.random.default_rng(13)
    W = rng.standard_normal((8, 4)).astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    h = helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    mm = helper.make_node("MatMul", ["x", "W"], ["h"], name="mm0")
    gemm = helper.make_node("Gemm", ["h", "W"], ["y"], transB=1, name="gemm0")
    graph = helper.make_graph(
        [mm, gemm], "conflict_graph", [x], [y],
        initializer=[numpy_helper.from_array(W, "W")],
    )
    return _wrap(graph, opset, ir_version)


def make_old_opset_model(opset=9, ir_version=None):
    """Conv со старым opset (9) и era-корректным ir_version — проверка автоподъёма."""
    ir = {9: 4, 10: 5, 11: 6}.get(opset, 4) if ir_version is None else ir_version
    return make_conv_model(opset=opset, ir_version=ir)
