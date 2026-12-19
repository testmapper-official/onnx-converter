import argparse, os, sys
from collections import Counter
import numpy as np
import onnx
from onnx import TensorProto
import onnxruntime as ort

from tools import make_random_feeds

DTYPE = {TensorProto.FLOAT: "FLOAT32", TensorProto.FLOAT16: "FLOAT16",
         TensorProto.INT8: "INT8", TensorProto.UINT8: "UINT8"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="квантованная .onnx")
    args = ap.parse_args()

    if not os.path.isfile(args.model):
        sys.exit(f"[error] файл не найден: {os.path.abspath(args.model)}")

    m = onnx.load(args.model)
    inits = {i.name: i for i in m.graph.initializer}
    errors = []

    try:
        onnx.checker.check_model(m)
        print("[1] onnx.checker: OK")
    except Exception as e:
        errors.append(f"checker: {e}"); print(f"[1] FAIL: {e}")

    opset = max((o.version for o in m.opset_import
                 if o.domain in ("", "ai.onnx")), default=0)
    print(f"[2] ir_version={m.ir_version}, opset={opset}")
    if opset < 13:
        errors.append(f"opset={opset} < 13 (DequantizeLinear с axis невалиден)")

    dq = [n for n in m.graph.node if n.op_type == "DequantizeLinear"]
    print(f"[3] DequantizeLinear узлов: {len(dq)}")
    if not dq:
        errors.append("нет DequantizeLinear узлов")

    types = Counter(i.data_type for i in m.graph.initializer)
    print("[4] инициализаторы:",
          {DTYPE.get(k, k): v for k, v in types.items()})
    if types.get(TensorProto.INT8, 0) == 0:
        errors.append("нет INT8-инициализаторов (веса не квантованы)")
    if types.get(TensorProto.FLOAT, 0) == 0:
        errors.append("нет FLOAT32-инициализаторов (нет scales)")

    bad_dq = []
    for n in dq:
        if len(n.input) < 3:
            bad_dq.append((n.name, "мало входов")); continue
        q, s, zp = (inits.get(n.input[i]) for i in range(3))
        if q is None or q.data_type != TensorProto.INT8:
            bad_dq.append((n.name, "x не INT8")); continue
        if s is None or s.data_type != TensorProto.FLOAT:
            bad_dq.append((n.name, "scale не FLOAT32")); continue
        if zp is None or zp.data_type != TensorProto.INT8:
            bad_dq.append((n.name, "zero_point не INT8")); continue

        axis = next((a.i for a in n.attribute if a.name == "axis"), 1)
        c = q.dims[axis] if 0 <= axis < len(q.dims) else -1
        s_arr = onnx.numpy_helper.to_array(s)
        if s_arr.shape != (c,):
            bad_dq.append((n.name, f"scale.shape={s_arr.shape}, ожидалось ({c},)"))
        q_arr = onnx.numpy_helper.to_array(q)
        if (q_arr < -128).any() or (q_arr > 127).any():
            bad_dq.append((n.name, "значения вне [-128,127]"))
        if not np.all(np.isfinite(s_arr)) or (s_arr <= 0).any():
            bad_dq.append((n.name, "scale содержит <=0 или NaN/Inf"))

    print(f"[5] DQ корректных: {len(dq) - len(bad_dq)}/{len(dq)}")
    if bad_dq:
        errors.append(f"битые DQ-узлы: {bad_dq[:5]}")

    consumed = {inp for node in m.graph.node for inp in node.input}
    unused = [n.name for n in dq if n.output[0] not in consumed]
    print(f"[6] DQ без потребителя: {len(unused)}")
    if unused:
        errors.append(f"DQ без потребителя: {unused[:5]}")

    try:
        sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
        feeds = make_random_feeds(sess, seed=0)
        out = sess.run(None, feeds)
        print(f"[7] onnxruntime: OK, выходы: {[o.shape for o in out]}")
    except Exception as e:
        errors.append(f"onnxruntime: {e}"); print(f"[7] FAIL: {e}")

    print()
    if errors:
        print("ПРОВАЛ:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("[OK] квантованная модель содержит все требуемые параметры и работает")


if __name__ == "__main__":
    main()