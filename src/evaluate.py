"""Оценка качества квантования (КР1, компонент 4): размер, расхождение, метрика задачи.

Что считается:
  - размер файла: оригинал vs INT8 и коэффициент сжатия;
  - расхождение выходов: max |diff| на случайном входе и средний/max |diff| логитов
    на реальных изображениях;
  - метрика задачи: точность top-1 / top-5 обеих моделей на датасете imagenette
    (подмножество ImageNet, 10 классов) и согласованность предсказаний (agreement) —
    доля изображений, на которых FP32 и INT8 дают один и тот же top-1 класс.

Датасет ожидается в layout'е imagenette: <data_dir>/<wnid>/<файл>.JPEG,
где wnid — synset id ImageNet (например, n01440764). Маппинг wnid -> индекс
класса ImageNet — стандартный для imagenette (IMAGENETTE_WNID_TO_INDEX).

Запуск:
  python src/evaluate.py --orig models/mobilenetv2.onnx --quant models/mobilenetv2_int8.onnx \
      --data data/imagenette2-160/val --json metrics/mobilenetv2_int8_eval.json
"""
import argparse, json, os, sys
import numpy as np
from PIL import Image
import onnxruntime as ort

from tools import align_feeds, make_random_feeds

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Маппинг imagenette (fast.ai): wnid -> индекс класса ImageNet.
# Проверен по imagenet_class_index.json (keras, s3.amazonaws.com/deep-learning-models).
IMAGENETTE_WNID_TO_INDEX = {
    "n01440764": 0,    # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}

_RESAMPLING = getattr(Image, "Resampling", Image).BILINEAR


def load_image(path: str, size: int = 224) -> np.ndarray:
    """Изображение -> np.float32 [3,size,size]: resize короткой стороны до
    round(size*256/224), центральный кроп size, /255, нормализация ImageNet, CHW."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    resize_to = max(size, int(round(size * 256 / 224)))
    scale = resize_to / min(w, h)
    if abs(scale - 1.0) > 1e-9:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), _RESAMPLING)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def topk_counts(logits: np.ndarray, labels: np.ndarray, ks=(1, 5)) -> dict:
    """Сколько меток попало в top-k предсказаний. logits [N,C], labels [N]."""
    order = np.argsort(-logits, axis=1)
    counts = {}
    for k in ks:
        counts[k] = int(sum(
            int(labels[i] in order[i, :k]) for i in range(len(labels))
        ))
    return counts


def collect_images(data_dir: str, wnid_map: dict | None = None,
                   limit: int | None = None, seed: int = 0) -> list:
    """Собирает (путь, метка) по layout'у imagenette (<data_dir>/<wnid>/*).
    Метка берётся из имени папки через wnid_map (None -> без метки).
    При limit — детерминированная перемешанная подвыборка."""
    wnid_map = IMAGENETTE_WNID_TO_INDEX if wnid_map is None else wnid_map
    items = []
    for root, _dirs, files in os.walk(data_dir):
        wnid = os.path.basename(os.path.normpath(root))
        label = wnid_map.get(wnid)
        for f in sorted(files):
            if f.lower().endswith((".jpeg", ".jpg", ".png")):
                items.append((os.path.join(root, f), label))
    if limit is not None and len(items) > limit:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.permutation(len(items))[:limit])
        items = [items[i] for i in idx]
    return items


class ModelRunner:
    """Батчевый инференс одной ORT-сессии с автоподбором размера входа и dtype."""

    def __init__(self, path: str, batch: int = 32):
        self.path = path
        self.batch = max(1, int(batch))
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.dtype = np.float16 if "float16" in inp.type else np.float32
        shape = inp.shape
        self.size = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else 224

    def infer(self, arr: np.ndarray) -> np.ndarray:
        """arr float32 [N,3,H,W] -> "логиты" [N,C] (float32).
        Если выход модели 4D [N,C,H',W'] (карта признаков), пространственные
        оси усредняются до [N,C] — классификационные метрики остаются осмысленными."""
        feats = []
        for i in range(0, len(arr), self.batch):
            chunk = arr[i:i + self.batch]
            feeds = align_feeds({self.input_name: chunk.astype(np.float32)}, self.sess)
            out = np.asarray(self.sess.run(None, feeds)[0], dtype=np.float32)
            if out.ndim > 2:
                out = out.reshape(out.shape[0], out.shape[1], -1).mean(axis=-1)
            feats.append(out)
        return np.concatenate(feats, axis=0)


def random_divergence(orig_path: str, quant_path: str, seed: int = 0) -> float:
    """max |diff| выходов на случайном входе (как в run.py / tool_run_inference)."""
    s1 = ort.InferenceSession(orig_path, providers=["CPUExecutionProvider"])
    s2 = ort.InferenceSession(quant_path, providers=["CPUExecutionProvider"])
    feeds = make_random_feeds(s1, seed=seed)
    o1 = s1.run(None, feeds)
    o2 = s2.run(None, align_feeds(feeds, s2))
    return max(
        float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        for a, b in zip(o1, o2)
    )


def evaluate_pair(orig_path: str, quant_path: str, data_dir: str | None = None,
                  limit: int | None = None, batch: int = 32, seed: int = 0,
                  wnid_map: dict | None = None) -> dict:
    """Полная оценка пары «оригинал -> квантованная копия». Возвращает dict с
    размерами, расхождением и (если задан data_dir) метриками задачи."""
    orig_bytes = os.path.getsize(orig_path)
    quant_bytes = os.path.getsize(quant_path)
    res = {
        "orig_path": orig_path,
        "quant_path": quant_path,
        "orig_size_bytes": orig_bytes,
        "quant_size_bytes": quant_bytes,
        "orig_size_mb": round(orig_bytes / 1e6, 2),
        "quant_size_mb": round(quant_bytes / 1e6, 2),
    }
    res["compression"] = round(orig_bytes / quant_bytes, 2) if quant_bytes else None
    res["random_max_abs_diff"] = round(random_divergence(orig_path, quant_path, seed), 4)

    if not data_dir:
        return res

    items = collect_images(data_dir, wnid_map=wnid_map, limit=limit, seed=seed)
    if not items:
        raise RuntimeError(f"в {data_dir} не найдено изображений")
    labeled = all(lab is not None for _, lab in items)

    orig, quant = ModelRunner(orig_path, batch), ModelRunner(quant_path, batch)
    size = max(orig.size, quant.size)
    logits_o, logits_q = [], []
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        arr = np.stack([load_image(p, size) for p, _ in chunk])
        logits_o.append(orig.infer(arr))
        logits_q.append(quant.infer(arr))
    lo, lq = np.concatenate(logits_o), np.concatenate(logits_q)
    labels = np.array([lab for _, lab in items], dtype=np.int64)

    diff = np.abs(lo.astype(np.float64) - lq.astype(np.float64))
    agree = float(np.mean(np.argmax(lo, 1) == np.argmax(lq, 1)))

    task = {
        "dataset_dir": data_dir,
        "n_images": len(items),
        "labeled": labeled,
        "orig_top1": round(float((np.argmax(lo, 1) == labels).mean()), 4) if labeled else None,
        "orig_top5": round(topk_counts(lo, labels)[5] / len(items), 4) if labeled else None,
        "quant_top1": round(float((np.argmax(lq, 1) == labels).mean()), 4) if labeled else None,
        "quant_top5": round(topk_counts(lq, labels)[5] / len(items), 4) if labeled else None,
        "agreement_top1": round(agree, 4),
        "dataset_mean_abs_diff": round(float(diff.mean()), 5),
        "dataset_max_abs_diff": round(float(diff.max()), 4),
    }
    res["task_metric"] = task
    return res


def print_report(res: dict):
    """Человекочитаемая сводка оценки."""
    print(f"[eval] {res['orig_path']} -> {res['quant_path']}")
    print(f"  размер: {res['orig_size_mb']} MB -> {res['quant_size_mb']} MB "
          f"(сжатие x{res['compression']})")
    print(f"  расхождение на случайном входе: max |diff| = {res['random_max_abs_diff']}")
    t = res.get("task_metric")
    if t:
        print(f"  метрика задачи ({t['n_images']} изображений из {t['dataset_dir']}):")
        if t["labeled"]:
            print(f"    top-1: orig {t['orig_top1']:.4f} vs int8 {t['quant_top1']:.4f} "
                  f"(падение {float(t['orig_top1']) - float(t['quant_top1']):+.4f})")
            print(f"    top-5: orig {t['orig_top5']:.4f} vs int8 {t['quant_top5']:.4f} "
                  f"(падение {float(t['orig_top5']) - float(t['quant_top5']):+.4f})")
        print(f"    согласованность top-1 (agreement): {t['agreement_top1']:.4f}")
        print(f"    |diff| логитов на датасете: mean {t['dataset_mean_abs_diff']}, "
              f"max {t['dataset_max_abs_diff']}")


def main():
    ap = argparse.ArgumentParser(description="Оценка качества INT8-квантования")
    ap.add_argument("--orig", required=True, help="исходная .onnx (FP32/FP16)")
    ap.add_argument("--quant", required=True, help="квантованная .onnx (INT8)")
    ap.add_argument("--data", default=None,
                    help="папка датасета imagenette (val/<wnid>/*.JPEG); "
                         "без неё — только размер и расхождение")
    ap.add_argument("--limit", type=int, default=None, help="подвыборка изображений")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--json", dest="json_path", default=None,
                    help="сохранить результат в .json")
    args = ap.parse_args()

    for p in (args.orig, args.quant):
        if not os.path.isfile(p):
            sys.exit(f"[error] файл не найден: {os.path.abspath(p)}")

    res = evaluate_pair(args.orig, args.quant, data_dir=args.data,
                        limit=args.limit, batch=args.batch)
    print_report(res)
    if args.json_path:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_path)), exist_ok=True)
        with open(args.json_path, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"[eval] результат сохранён: {args.json_path}")


if __name__ == "__main__":
    main()
