# 1. зависимости (один раз)
pip install -r requirements.txt

# 2. тесты — 41 шт., без датасета
python -m unittest discover -s tests -v

# 3. конвертация FP32 -> INT8 и проверка результата
python src/run.py --model models/mobilenetv2.onnx --out models/mobilenetv2_int8.onnx
python src/verify.py --model models/mobilenetv2_int8.onnx

# 4. оценка: размер, max|diff|, метрика задачи на вашем датасете
python src/evaluate.py --orig models/mobilenetv2.onnx --quant models/mobilenetv2_int8.onnx --data data/imagenette2-160/val --limit 500

# 5. демо FP16 -> INT8 (сам увидит датасет и посчитает метрику)
python demo/run_demo.py

# 6. живой LLM-агент (нужен .env с OPENROUTER_API_KEY)
python src/run_agent.py --model models/mobilenetv2_fp16.onnx --out models/mobilenetv2_fp16_int8.onnx

# A. Оба входа (FP32 и FP16) дают валидный INT8-выход: checker + структура DQ + инференс ORT
python src/verify.py --model models/mobilenetv2_int8.onnx
python src/verify.py --model models/mobilenetv2_fp16_int8.onnx

# B. Прямое доказательство INT8-весов: разбор файла, счётчик типов инициализаторов
python -c "import onnx, collections; m=onnx.load('models/mobilenetv2_fp16_int8.onnx'); print(collections.Counter(t.data_type for t in m.graph.initializer))"
# 3 = INT8 (ожидаю ~106: 53 веса + 53 zero_point), 1 = FLOAT32 (масштабы/байсы)

# C. Жёсткий тест «работу делает агент, а не кэш или старый файл»:
Remove-Item models\mobilenetv2_fp16_int8.onnx
python src/run_agent.py --model models/mobilenetv2_fp16.onnx --out models/mobilenetv2_fp16_int8.onnx
python src/verify.py --model models/mobilenetv2_fp16_int8.onnx