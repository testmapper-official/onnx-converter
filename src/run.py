import argparse, os, sys
import numpy as np
import onnx
import onnxruntime as ort

from parser import load_model, find_quantizable_layers
from quantizer import apply_quantization
from tools import make_random_feeds, align_feeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out",   required=True)
    args = ap.parse_args()

    if not os.path.isfile(args.model):
        sys.exit(f"[error] модель не найдена: {os.path.abspath(args.model)}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    model = load_model(args.model)
    targets = find_quantizable_layers(model)
    print(f"[parser] найдено квантуемых слоёв: {len(targets)}")
    if not targets:
        sys.exit("квантуемых слоёв не найдено")

    model = apply_quantization(model, targets)

    onnx.checker.check_model(model)
    onnx.save(model, args.out)
    print(f"[export] сохранено: {args.out}")

    sess_orig = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    sess_q    = ort.InferenceSession(args.out,   providers=["CPUExecutionProvider"])

    feeds = make_random_feeds(sess_orig, seed=0)
    out_orig = sess_orig.run(None, feeds)
    out_q = sess_q.run(None, align_feeds(feeds, sess_q))
    print("[inference] ok, выходов:", len(out_q),
          "shape:", [o.shape for o in out_q])
    print("[inference] max |diff|:", max(
        float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        for a, b in zip(out_orig, out_q)
    ))


if __name__ == "__main__":
    main()