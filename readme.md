# Мини-справочник по проекту

## Карта файлов

### `src/parser.py` — КР1: парсер
- `load_model(path)` — грузит `.onnx`, конвертит FP16→FP32 при необходимости, поднимает opset до 13 через `version_converter`, выставляет `ir_version ≥ 7`, делает shape inference.
- `find_quantizable_layers(model)` — находит `Conv`/`Gemm`/`MatMul` с весами в `initializer`, определяет ось квантования (`Conv → 0`, `Gemm → 0/1 по transB`, `MatMul → 1`), отбрасывает rank-1 веса.
- Возвращает список `{node_name, op_type, weight_name, weight_shape, axis}`.

### `src/quantizer.py` — КР2: квантование
- `_quantize_per_channel(w, axis)` — симметричное INT8 по каналу: `scale = max(|w|)/127`, `q = clip(round(w/scale), -128, 127)`.
- `apply_quantization(model, targets)` — заменяет веса на `int8 + scale + zero_point`, вставляет `DequantizeLinear` перед первым потребителем, перепрошивает входы, чистит `graph.input`, пропускает веса с конфликтом осей.

### `src/run.py` — КР3: детерминированный пайплайн
Полный цикл без LLM: `load_model → find → apply → check → save → InferenceSession`. Печатает число квантованных слоёв, размер и `max |diff|`.

### `src/verify.py` — проверка выходной модели
Проверяет только квантованный файл (сравнения с оригиналом нет): `checker`, `opset ≥ 13`, наличие DQ, типы инициализаторов, форму `scale`, диапазон `q`, наличие потребителей у DQ, инференс в ORT. При ошибке — `ПРОВАЛ` + код выхода 1, иначе `[OK]`.

### `src/llm_client.py` — обёртка OpenRouter
- `chat(messages)` — вызов модели, возвращает `(content, reasoning, meta)`; `reasoning` — скрытый CoT модели, `meta` — latency и usage.
- `log_step(...)` — пишет шаг в `logs/agent_trace.jsonl`.
- `append_transcript(...)` — пишет читаемую версию в `logs/agent_transcript.md`.

### `src/tools.py` — инструменты агента
- `tool_inspect_model(path)` — метаданные модели (opset, ir_version, входы/выходы, число узлов, размер).
- `tool_find_quantizable_layers(path)` — результат парсера.
- `tool_quantize_and_export(model_path, out_path, skip_weights, axis_overrides)` — квантование + checker + сохранение.
- `tool_run_inference(orig, quant)` — прогон обеих моделей на случайном входе, `max_abs_diff`.
- `make_random_feeds(sess)` — генерит feeds с правильными dtypes под входы сессии (используется в `run.py` и `verify.py`).
- `TOOL_REGISTRY` — словарь имя → функция для агента.

### `src/agent.py` — ReAct-цикл
- `SYSTEM_PROMPT` — русский промпт с методикой ReAct и описанием инструментов.
- `run_agent(model_path, out_path, max_steps=10)` — цикл «LLM → JSON `{thought, action, action_input}` → инструмент → observation → следующий шаг», до `finish` или `max_steps`. После цикла — отдельный вызов на рефлексию.
- `_extract_json(text)` — парсит JSON из ответа, снимает ```-обёртки.

### `src/run_agent.py` — точка входа агента
CLI-обёртка над `agent.run_agent`: проверяет файл и `OPENROUTER_API_KEY`, печатает `summary`, `reflection`, пути к логам.

### Вспомогательные
- `tests/` — unittest-набор (26 тестов) + фабрика синтетических моделей `tests/helpers.py`.
- `demo/run_demo.py`, `demo/make_fp16_model.py` — демо-цикл FP32/FP16 → INT8.
- `docs/testing_report.md` — отчёт о тестировании: найденные/исправленные дефекты, таблицы результатов, живой прогон агента.
- `logs/agent_trace.jsonl` — машинный лог: `user`, `assistant_raw` (`content`, `reasoning`, `meta`), `assistant_parsed`, `tool_result`, `finish`, `reflection`.
- `logs/agent_transcript.md` — то же, но глазами.
- `logs/run_agent_console.txt` — консольный вывод живого запуска агента (summary и reflection).
- `.env` — `OPENROUTER_API_KEY`, опционально `AGENT_MODEL`.
- `requirements.txt` — зависимости.

---

## Что запускать

### 1. Детерминированный пайплайн (без LLM) — быстро, всегда работает

```powershell
python src/run.py --model models/mobilenetv2.onnx --out models/mobilenetv2_int8.onnx
python src/run.py --model models/resnet18.onnx   --out models/resnet18_int8.onnx
```

Ожидаемый вывод: `[parser] найдено квантуемых слоёв: N`, `[export] сохранено: ...`, `[inference] ok ...`. Файл `--out` перезаписывается.

### 2. LLM-агент — основной режим по заданию

```powershell
python src/run_agent.py --model models/mobilenetv2.onnx --out models/mobilenetv2_int8.onnx
```

Флаги:
- `--max-steps N` — лимит шагов ReAct (по умолчанию 10).
- `--llm <id>` — переопределить модель (иначе `AGENT_MODEL` из `.env`).

Ожидаемый вывод: `[agent] summary: ...`, `[agent] reflection: ...`, пути к логам. Агент сам пройдёт `inspect_model → find_quantizable_layers → quantize_and_export → run_inference → finish` (4–6 шагов на mobilenet, может чуть больше при ошибках).

### 3. Проверка выходной модели

```powershell
python src/verify.py --model models/mobilenetv2_int8.onnx
python src/verify.py --model models/resnet18_int8.onnx
```

Ожидаемо: `[1]`…`[7]` все зелёные, в конце `[OK] квантованная модель содержит все требуемые параметры и работает`. Если код выхода 1 — печатается список ошибок.

### 4. Пропуск отдельных весов (проверка `skip_weights`)

Через `tools.py` напрямую, т.к. в CLI агента отдельного флага нет:

```powershell
python -c "from src.tools import tool_quantize_and_export as q; print(q('models/resnet18.onnx', 'models/resnet18_skip.onnx', skip_weights=['resnetv15_conv0_weight']))"
python src/verify.py --model models/resnet18_skip.onnx
```

В выводе `quantized_layers` будет на 1 меньше, `skipped` — `['resnetv15_conv0_weight']`.

### 5. Тесты (unittest)

```powershell
python -m unittest discover -s tests -v
```

26 тестов в трёх файлах (`tests/helpers.py` — фабрика синтетических моделей):
- `test_parser.py` — оси Conv/Gemm(transB=0/1)/MatMul, отсев rank-1 и Constant-весов, FP16→FP32, подъём opset 9→13;
- `test_quantizer.py` — scale = max|w|/127, ошибка ≤ scale/2, zero_point = 0, структура DQ-узлов, общие веса, конфликт осей, очистка graph.input;
- `test_pipeline.py` — end-to-end 7 кейсов (FP32/FP16/старый opset/динамический batch) через checker + onnxruntime, CLI run.py/verify.py, сжатие размера.

Подробный отчёт о проверке проекта — `docs/testing_report.md`.

### 6. Демо: FP16 → INT8

```powershell
python demo/run_demo.py
```

Скрипт построит `models/mobilenetv2_fp16.onnx` из FP32-оригинала (если ещё нет), прогонит пайплайн и `verify.py`, напечатает таблицу размеров. Живой агент на FP16-входе:

```powershell
python src/run_agent.py --model models/mobilenetv2_fp16.onnx --out models/mobilenetv2_fp16_int8.onnx
```

---

## Что смотреть после прогона агента

```powershell
Get-Content logs\agent_transcript.md -Tail 200
```

Там по шагам: «рассуждение модели» (скрытый CoT, на английском), «мысль» (поле `thought`, на русском), «действие», «наблюдение». В конце — «ЗАВЕРШЕНИЕ» и «Рефлексия».

Для машинного разбора — `logs\agent_trace.jsonl`: одна JSON-строка на событие (`step`, `kind`, `thought`/`action`/`observation`/`reasoning`/`meta`).

---

## Примеры / типовые ситуации

**Хочу просто квантовать модель и проверить.** → п.1 + п.3.

**Хочу продемонстрировать LLM-агента по заданию.** → п.2 + открыть `agent_transcript.md`. Агент вызывает те же `parser.py`/`quantizer.py`, что и `run.py`.

**Агент ругается на модель / не валидный JSON / зациклился.** → запусти `run.py` — получишь тот же INT8-файл. В отчёте: «агент не завершил за N шагов, fallback на детерминированный пайплайн». Это валидно.

**Модель с FP16.** → `load_model` молча конвертит в FP32; следи за логом `[parser] обнаружены FP16-инициализаторы`.

**Модель со старым opset.** → `version_converter` поднимет до 13, `ir_version` — до 7. Если конвертация упадёт — будет `RuntimeError` с понятным текстом.

**Нужна другая модель.** → скачай `.onnx` (с `Conv`/`Gemm`/`MatMul`) в `models/` и передай в `--model`.

**Хочу другую LLM.** → в `.env` поменяй `AGENT_MODEL`, либо `--llm <id>` при запуске.

---

## Чего проект **не** делает

- Не квантует активации — только веса. `max_abs_diff` — индикатор «запустилось», не метрика точности.
- Не покрывает подграфы `If`/`Loop`, веса не в `input[1]` (через `Constant`/`Transpose`), rank-1 `MatMul`, веса с конфликтом осей (пропускаются с warn).
- `DequantizeLinear` всегда возвращает `float32` — поэтому FP16-модели сначала переводятся в FP32.