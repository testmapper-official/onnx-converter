import json, os
import numpy as np
import onnx
import onnxruntime as ort

from parser import load_model, find_quantizable_layers
from quantizer import apply_quantization


_ORT_NP_DTYPE = {
    "tensor(float)":   np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)":  np.float64,
    "tensor(int64)":   np.int64,
    "tensor(int32)":   np.int32,
    "tensor(int16)":   np.int16,
    "tensor(int8)":    np.int8,
    "tensor(uint8)":   np.uint8,
    "tensor(uint16)":  np.uint16,
    "tensor(bool)":    np.bool_,
}


def make_random_feeds(sess, seed: int = 0) -> dict:
    """Случайные feeds для всех входов ORT-сессии с правильными dtypes."""
    rng = np.random.default_rng(seed)
    feeds = {}
    for inp in sess.get_inputs():
        dt = _ORT_NP_DTYPE.get(inp.type, np.float32)
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        if dt == np.bool_:
            feeds[inp.name] = np.zeros(shape, dtype=bool)
        elif np.issubdtype(dt, np.integer):
            feeds[inp.name] = np.zeros(shape, dtype=dt)
        else:
            feeds[inp.name] = rng.standard_normal(shape).astype(dt)
    return feeds


def align_feeds(feeds: dict, sess) -> dict:
    """Приводит feeds к dtype входов sess (например, FP16-оригинал -> FP32-квантованная
    копия): сравнение инференса остаётся корректным даже если входные типы моделей различаются."""
    by_name = {i.name: i for i in sess.get_inputs()}
    out = {}
    for name, arr in feeds.items():
        inp = by_name.get(name)
        if inp is None:
            continue
        dt = _ORT_NP_DTYPE.get(inp.type, np.float32)
        out[name] = arr if arr.dtype == dt else arr.astype(dt)
    return out


def tool_inspect_model(path: str) -> dict:
    if not os.path.isfile(path):
        return {"error": f"файл не найден: {path}"}
    m = onnx.load(path)
    opset = max((o.version for o in m.opset_import
                 if o.domain in ("", "ai.onnx")), default=0)
    return {
        "path": path,
        "ir_version": m.ir_version,
        "opset": opset,
        "inputs": [i.name for i in m.graph.input],
        "outputs": [o.name for o in m.graph.output],
        "num_nodes": len(m.graph.node),
        "num_initializers": len(m.graph.initializer),
        "size_mb": round(os.path.getsize(path) / 1e6, 2),
    }


def tool_find_quantizable_layers(path: str) -> dict:
    try:
        m = load_model(path)
        targets = find_quantizable_layers(m)
        return {"count": len(targets), "layers": targets}
    except Exception as e:
        return {"error": str(e)}


def tool_quantize_and_export(model_path: str, out_path: str,
                             skip_weights=None, axis_overrides=None) -> dict:
    try:
        m = load_model(model_path)
        targets = find_quantizable_layers(m)
        skip = set(skip_weights or [])
        overrides = axis_overrides or {}
        targets = [t for t in targets if t["weight_name"] not in skip]
        for t in targets:
            if t["weight_name"] in overrides:
                t["axis"] = int(overrides[t["weight_name"]])
        m = apply_quantization(m, targets)
        onnx.checker.check_model(m)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        onnx.save(m, out_path)
        return {"ok": True,
                "quantized_layers": len(targets),
                "skipped": sorted(skip),
                "output_size_mb": round(os.path.getsize(out_path) / 1e6, 2)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def tool_run_inference(orig_path: str, quant_path: str) -> dict:
    try:
        s1 = ort.InferenceSession(orig_path, providers=["CPUExecutionProvider"])
        s2 = ort.InferenceSession(quant_path, providers=["CPUExecutionProvider"])
        feeds = make_random_feeds(s1, seed=0)
        o1 = s1.run(None, feeds)
        o2 = s2.run(None, align_feeds(feeds, s2))
        max_diff = max(
            float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            for a, b in zip(o1, o2)
        )
        return {"ok": True,
                "outputs": [list(o.shape) for o in o2],
                "max_abs_diff": round(max_diff, 4)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def tool_evaluate(orig_path: str, quant_path: str, data_dir=None,
                  limit=None, batch=32) -> dict:
    """Оценка качества квантования: размер, расхождение выходов и (если задан
    data_dir с датасетом imagenette) метрика задачи — top-1/top-5 и agreement."""
    try:
        from evaluate import evaluate_pair
        res = evaluate_pair(orig_path, quant_path, data_dir=data_dir,
                            limit=int(limit) if limit else None,
                            batch=int(batch))
        return {"ok": True, **res}
    except Exception as e:
        return {"ok": False, "error": str(e)}


TOOL_REGISTRY = {
    "inspect_model": tool_inspect_model,
    "find_quantizable_layers": tool_find_quantizable_layers,
    "quantize_and_export": tool_quantize_and_export,
    "run_inference": tool_run_inference,
    "evaluate": tool_evaluate,
}