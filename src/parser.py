import onnx
from onnx import TensorProto, version_converter

QUANTIZABLE_OPS = {"Conv", "Gemm", "MatMul"}
FP_DTYPES = {TensorProto.FLOAT, TensorProto.FLOAT16}
TARGET_OPSET = 13


def _convert_fp16_to_fp32(model: onnx.ModelProto) -> onnx.ModelProto:
    try:
        from onnxconverter_common import float16 as _f16
    except ImportError:
        raise RuntimeError(
            "В модели есть FP16-инициализаторы, но onnxconverter-common не установлен. "
            "Установи: pip install onnxconverter-common"
        )
    try:
        return _f16.to_float(model)
    except Exception as e:
        raise RuntimeError(
            f"не удалось конвертировать FP16 -> FP32: {e}. Переэкспортируй модель в FP32."
        ) from e


def load_model(path: str) -> onnx.ModelProto:
    model = onnx.load(path)

    # DequantizeLinear возвращает float32 -> смешение с FP16-активациями ломает ORT.
    if any(i.data_type == TensorProto.FLOAT16 for i in model.graph.initializer):
        print("[parser] обнаружены FP16-инициализаторы -> конвертирую модель в FP32")
        model = _convert_fp16_to_fp32(model)

    cur = max(
        (o.version for o in model.opset_import if o.domain in ("", "ai.onnx")),
        default=0,
    )
    if cur < TARGET_OPSET:
        try:
            model = version_converter.convert_version(model, TARGET_OPSET)
        except Exception as e:
            raise RuntimeError(
                f"не удалось поднять opset {cur}->{TARGET_OPSET}: {e}"
            ) from e

    # ir_version >= 4 разрешает initializer'ы вне graph.input; для opset 13
    # безопасный минимум — 7.
    model.ir_version = max(model.ir_version, 7)

    return onnx.shape_inference.infer_shapes(model)


def _gemm_axis(node) -> int:
    # Gemm: transB=1 -> B[N,K] -> канал по 0; transB=0 (default) -> B[K,N] -> ось 1
    for a in node.attribute:
        if a.name == "transB":
            return 0 if a.i == 1 else 1
    return 1


def find_quantizable_layers(model: onnx.ModelProto) -> list[dict]:
    inits = {i.name: i for i in model.graph.initializer}
    targets = []

    for node in model.graph.node:
        if node.op_type not in QUANTIZABLE_OPS or len(node.input) < 2:
            continue

        w_name = node.input[1]
        init = inits.get(w_name)
        if init is None or init.data_type not in FP_DTYPES:
            continue
        if len(init.dims) == 0:
            continue

        if node.op_type == "MatMul":
            if len(init.dims) < 2:
                # rank-1 weight — это dot product, per-channel неприменим
                continue
            axis = 1
        elif node.op_type == "Gemm":
            axis = _gemm_axis(node)
        else:  # Conv [C_out, C_in, kH, kW]
            axis = 0

        targets.append({
            "node_name": node.name or f"{node.op_type}_{len(targets)}",
            "op_type": node.op_type,
            "weight_name": w_name,
            "weight_shape": list(init.dims),
            "axis": axis,
        })
    return targets