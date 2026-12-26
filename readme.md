# Конвертация ONNX-моделей FP32/FP16 в INT8 с использованием LLM-агента

Задание: разработать с использованием LLM-агента инструмент, который принимает FP32/FP16 ONNX-модель, квантует веса в INT8 и сохраняет результат как валидный ONNX-файл.

Методика: LLM-агент с готовым инструментом. Инструмент выполняет последовательность парсер → квантование → экспорт → инференс; LLM-агент управляет инструментом в цикле ReAct и логирует решения.

Актуально: 26.12.2026, ветка main.

## 1. Состав продукта

| Артефакт | Расположение |
|---|---|
| Квантованные модели из FP32 и из FP16 | `models/mobilenetv2_int8.onnx`, `models/mobilenetv2_fp16_int8.onnx`, `models/resnet18_int8.onnx` |
| Метрики качества | `metrics/*.json` |
| Логи живого прогона LLM-агента | `logs/agent_transcript.md`, `logs/agent_trace.jsonl`, `logs/run_agent_console.txt` |
| Код инструмента | `src/parser.py`, `src/quantizer.py`, `src/run.py` |
| Код LLM-агента | `src/agent.py`, `src/tools.py`, `src/llm_client.py`, `src/run_agent.py` |
| Проверка выходной модели | `src/verify.py` |
| Оценка качества | `src/evaluate.py` |
| Тесты | `tests/` |
| Демо | `demo/run_demo.py` |
| Отчет о тестировании | `docs/testing_report.md` |

## 2. Проверка работоспособности

```powershell
pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/verify.py --model models/mobilenetv2_fp16_int8.onnx
python demo/run_demo.py
```

Живой запуск LLM-агента требует ключа OpenRouter в файле `.env`. Зафиксированные прогоны находятся в `logs/`.

## 3. Выполнение заданий методички

| # | Задание | Реализация | Проверка | Статус |
|---|---|---|---|---|
| 1 | Парсер ONNX-модели, поиск квантуемых слоев | `src/parser.py`: загрузка модели, конвертация FP16 в FP32, подъем opset до 13 и ir_version до 7, shape inference, поиск узлов Conv, Gemm, MatMul с весами в initializer, определение осей квантования | 10 юнит-тестов | готов |
| 2 | Квантование весов в INT8 | `src/quantizer.py`: симметричное квантование по каналам, `scale = max\|w\|/127`, `zero_point = 0`, вставка узлов `DequantizeLinear`, перепривязка потребителей | 10 юнит-тестов | готов |
| 3 | Валидный экспорт и инференс | `src/run.py`: проверка `onnx.checker`, сохранение ONNX-файла, инференс в onnxruntime; `src/verify.py`: независимая проверка выходной модели по 7 пунктам | 6 e2e-тестов, verify 7/7 на трех моделях | готов |
| 4 | Оценка размера, расхождения и метрики задачи | `src/evaluate.py`: размер и сжатие, `max \|diff\|` на случайном входе, top-1, top-5, agreement на датасете imagenette | 15 тестов, `metrics/*.json` | готов |
| 5 | Тесты | `tests/`: 41 тест в 4 файлах | 41/41 OK | готов |
| 6 | LLM-процесс: промпт-лог и рефлексия | `src/agent.py`: цикл ReAct; `src/tools.py`: 5 инструментов; `src/llm_client.py`: вызов OpenRouter, запись логов | живой прогон, логи в `logs/` | готов |
| 7 | Демо | `demo/run_demo.py`: полный цикл FP32/FP16 → INT8 с сохранением метрик | прогон, `metrics/*.json` | готов |

## 4. Результаты

### 4.1. Квантование моделей

| Модель | Вход | Квантуемых слоев | Размер | Сжатие | max \|diff\| | verify.py |
|---|---|---|---|---|---|---|
| MobileNetV2 | FP32 | 53 | 13.96 → 3.66 MB | ×3.82 | 0.501 | OK 7/7 |
| MobileNetV2 | FP16 | 53 | 6.99 → 3.66 MB | ×1.91 | 0.479 | OK 7/7 |
| ResNet18 | FP32 | 21 | 46.82 → 11.82 MB | ×3.96 | 0.303 | OK 7/7 |

Узел `DequantizeLinear` в opset 13 возвращает float32, поэтому FP16-граф перед квантованием конвертируется в FP32; вычисления остаются float, веса — INT8. Сжатие FP16 → INT8 вдвое равно замене двух байт на вес одним байтом.

### 4.2. Метрика задачи

Датасет imagenette2-160, выборка val. Подвыборка 500 изображений с фиксированным seed; ResNet18 — полный val, 3925 изображений.

| Пара моделей | top-1 | top-5 | agreement | Средний \|diff\| логитов |
|---|---|---|---|---|
| MobileNetV2 FP32 → INT8 | 0.668 → 0.650 | 0.878 → 0.868 | 0.910 | 0.232 |
| MobileNetV2 FP16 → INT8 | 0.668 → 0.652 | 0.880 → 0.866 | 0.914 | 0.223 |
| ResNet18 FP32 → INT8 | 0.640 → 0.645 | 0.866 → 0.867 | 0.964 | 0.100 |

agreement — доля совпадающих предсказаний top-1 у исходной и квантованной модели.

### 4.3. Тестирование

41 тест в 4 файлах: `test_parser.py` — 10, `test_quantizer.py` — 10, `test_pipeline.py` — 6, `test_evaluate.py` — 15. Результат прогона: 41/41 OK.

Тестирование выявило 4 дефекта; все исправлены, описание в `docs/testing_report.md`:

1. `parser.py`: вызов несуществующей функции конвертации FP16 в FP32, FP16-модели падали до квантования. Заменен полной конвертацией инициализаторов, узлов Constant, value_info, входов и выходов.
2. `tools.py`, `run.py`: входные тензоры формировались под тип исходной модели, инференс FP16-модели в onnxruntime завершался ошибкой. Добавлено приведение feeds к типу целевой сессии.
3. `parser.py`: вес rank-1 в Gemm получал ось квантования 1 по transB, что давало невалидный узел `DequantizeLinear`. Введен пропуск весов rank < 2.
4. `agent.py`: часть моделей возвращает `actionInput` вместо `action_input`, инструмент получал пустые аргументы. Разбор ответа принимает оба варианта.

### 4.4. Живой прогон LLM-агента

Зафиксированы прогоны FP32 → INT8 и FP16 → INT8. Цикл из пяти шагов: `inspect_model`, `find_quantizable_layers`, `quantize_and_export`, `run_inference`, `finish`, затем отдельный вызов на рефлексию. Протокол по шагам — `logs/agent_transcript.md`, машинный лог — `logs/agent_trace.jsonl`, консольный вывод — `logs/run_agent_console.txt`.

## 5. Проверка выполнения задания

```powershell
# Проверка всех выходных моделей
python src/verify.py --model models/mobilenetv2_int8.onnx
python src/verify.py --model models/mobilenetv2_fp16_int8.onnx
python src/verify.py --model models/resnet18_int8.onnx

# Типы инициализаторов выходной модели; 3 соответствует INT8, 1 — float32
python -c "import onnx, collections; m=onnx.load('models/mobilenetv2_fp16_int8.onnx'); print(collections.Counter(t.data_type for t in m.graph.initializer))"

# Конвертацию выполняет агент: выход удаляется и создается заново
Remove-Item models\mobilenetv2_fp16_int8.onnx
python src/run_agent.py --model models/mobilenetv2_fp16.onnx --out models/mobilenetv2_fp16_int8.onnx
python src/verify.py --model models/mobilenetv2_fp16_int8.onnx
```

## 6. Работа LLM-агента

`src/agent.py` реализует цикл ReAct. Системный промпт содержит задачу и описание пяти инструментов: `inspect_model`, `find_quantizable_layers`, `quantize_and_export`, `run_inference`, `evaluate`. Модель возвращает ответ в формате JSON с полями `thought`, `action`, `action_input`; код исполняет указанный инструмент и возвращает наблюдение; модель выбирает следующий шаг до команды `finish` или лимита шагов. Порядок шагов определяет модель. После цикла выполняется отдельный вызов на рефлексию.

Запуск (требуется обход гео-блока OpenRouter):

```powershell
python src/run_agent.py --model models/mobilenetv2.onnx --out models/mobilenetv2_int8.onnx
```

Флаги: `--max-steps N` — лимит шагов, `--llm <id>` — модель OpenRouter, `--task "..."` — свободная формулировка задачи. Требуется файл `.env` с переменной `OPENROUTER_API_KEY`; файл в репозиторий не входит.

## 7. Запуск

Конвертация без LLM:

```powershell
python src/run.py --model models/mobilenetv2.onnx --out models/mobilenetv2_int8.onnx
python src/run.py --model models/resnet18.onnx --out models/resnet18_int8.onnx
```

Проверка выходной модели:

```powershell
python src/verify.py --model models/mobilenetv2_int8.onnx
```

Вывод — пункты 1–7 и итог `[OK]`; при ошибке печатается список ошибок и код выхода 1.

Оценка качества:

```powershell
python src/evaluate.py --orig models/mobilenetv2.onnx --quant models/mobilenetv2_int8.onnx --data data/imagenette2-160/val --json metrics/mobilenetv2_int8_eval.json
```

Без `--data` выполняется измерение размера и расхождения. Флаг `--limit N` задает размер подвыборки. Датасет: скачать `https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz` и распаковать командой `python -m tarfile -e imagenette2-160.tgz data`.

Пропуск отдельных весов:

```powershell
python -c "from src.tools import tool_quantize_and_export as q; print(q('models/resnet18.onnx', 'models/resnet18_skip.onnx', skip_weights=['resnetv15_conv0_weight']))"
python src/verify.py --model models/resnet18_skip.onnx
```

В выводе поле `quantized_layers` меньше на число пропущенных весов, поле `skipped` содержит их имена.

Тесты:

```powershell
python -m unittest discover -s tests -v
```

Демо:

```powershell
python demo/run_demo.py
```

Демо выполняет:
1. построение FP16-версии MobileNetV2 при ее отсутствии в `models/`;
2. конвертацию FP16-входа инструментом `src/run.py` в `models/mobilenetv2_fp16_int8.onnx`;
3. проверку `src/verify.py`;
4. вывод таблицы размеров FP32, FP16, INT8;
5. при наличии `data/imagenette2-160/val` оценку обеих пар моделей с сохранением в `metrics/mobilenetv2_int8_eval.json` и `metrics/mobilenetv2_fp16_int8_eval.json`;
6. вывод команды живого запуска агента.

## 8. Карта файлов

| Файл | Назначение |
|---|---|
| `src/parser.py` | Задание 1: загрузка модели, конвертация FP16 в FP32, подъем opset и ir_version, shape inference, поиск квантуемых слоев и осей |
| `src/quantizer.py` | Задание 2: квантование весов INT8, вставка `DequantizeLinear` |
| `src/run.py` | Задание 3: экспорт — `onnx.checker` и сохранение ONNX, инференс в onnxruntime; собирает полный цикл конвертации |
| `src/verify.py` | Проверка выходной модели: checker, opset, структура `DequantizeLinear`, типы и диапазон значений, потребители, инференс |
| `src/evaluate.py` | Задание 4: размер, сжатие, `max \|diff\|`, top-1, top-5, agreement, запись JSON |
| `src/agent.py` | Задание 6: цикл ReAct, системный промпт, разбор ответов модели |
| `src/tools.py` | Инструменты агента, генерация и приведение входных тензоров |
| `src/llm_client.py` | Вызов OpenRouter, запись шагов в `logs/` |
| `src/run_agent.py` | Точка входа агента: аргументы командной строки, проверка ключа |
| `demo/run_demo.py` | Задание 7: демо полного цикла |
| `demo/make_fp16_model.py` | Построение FP16-версии MobileNetV2 |
| `tests/` | Задание 5: 41 тест, фабрика синтетических моделей |
| `docs/testing_report.md` | Отчет о тестировании: дефекты, тесты, прогоны агента |
| `metrics/*.json` | Результаты оценки качества |
| `logs/` | Логи живых прогонов агента |
| `.env` | `OPENROUTER_API_KEY`, в репозиторий не входит |
| `data/` | Датасет imagenette2-160, в репозиторий не входит |
| `requirements.txt` | Зависимости |
