# Отчёт о тестировании КР1: ONNX → INT8

Дата: 19.12.2026
Среда: Python 3.12, onnx 1.24.0, onnxruntime 1.32.0, numpy, onnxconverter-common (только для сборки FP16-демо), OpenRouter (LLM-агент).
Репозиторий: `testmapper-official/onnx-converter`.

## 1. Вопрос проверки

Выполняет ли проект требования методички КР1 — «Разработать с использованием LLM-агента инструмент, который принимает FP32/FP16 ONNX-модель, квантует веса в INT8 и сохраняет результат как валидный ONNX-файл» — по первым трём компонентам:

1. парсер ONNX, поиск квантуемых слоёв;
2. квантование: per-channel scales, округление, узлы деквантования;
3. валидный экспорт + инференс в onnxruntime.

Преподавателем разрешена методика «LLM-агент с готовым инструментом преобразует модели в нужные параметры», поэтому проверялось и то, что инструмент корректен сам по себе, и то, что агент его использует.

## 2. Методика

- **Юнит- и end-to-end тесты** — `tests/` на unittest: 26 тестов по трём файлам (`test_parser.py`, `test_quantizer.py`, `test_pipeline.py`), фабрика синтетических моделей `tests/helpers.py` покрывает Conv, Gemm(transB=0/1), MatMul, rank-1 веса, веса из Constant-узлов, общие веса двух узлов, конфликт осей, FP16, старый opset, динамический batch.
- **Реальные модели** — полный пайплайн `src/run.py` + проверка `src/verify.py` на MobileNetV2 (FP32 и FP16) и ResNet18.
- **Живой прогон LLM-агента** — `src/run_agent.py` на FP16-модели, модель `nvidia/nemotron-3.5-lightning:free` через OpenRouter, логи в `logs/`.

## 3. Найденные и исправленные дефекты

Тестирование выявило 4 дефекта, все исправлены в этом же прогоне:

| № | Файл | Дефект | Влияние | Исправление |
|---|------|--------|---------|-------------|
| 1 | `src/parser.py` | Вызывалась несуществующая функция `float16.to_float` из onnxconverter-common (в библиотеке есть только `convert_float_to_float16`, т.е. преобразование FP32→FP16, а не наоборот) | Любая FP16-модель падала с RuntimeError «не удалось конвертировать FP16 → FP32» ещё до квантования | Собственная полная конвертация FP16→FP32: инициализаторы, выходы Constant-узлов, типы `value_info`/`graph.input`/`graph.output` |
| 2 | `src/tools.py`, `src/run.py` | При сравнении инференса feeds генерировались по входу оригинала (FP16 → `tensor(float16)`) и подавались в квантованную модель, чей вход стал FP32 | Ошибка типов в onnxruntime на каждом сравнении выходов FP16-модели с её INT8-копией — инструмент `run_inference` возвращал `ok=false` | Добавлен `align_feeds(feeds, sess)`: приводит dtype feeds ко входам целевой сессии; используется в `tool_run_inference` и `run.py` |
| 3 | `src/parser.py` | Rank-1 вес в Gemm получал ось по атрибуту transB (0 или 1); для rank-1 тензора валидна только ось 0 | Возможен невалидный `DequantizeLinear` (axis вне ранга веса) на моделях с broadcast-весом | Единый guard: rank < 2 → пропуск, для Gemm и MatMul (раньше guard был только у MatMul) |
| 4 | `src/agent.py` | Часть LLM отдают поле `actionInput` вместо `action_input` (обнаружено на модели из `.env`) | Инструмент агента получал пустые аргументы, шаг тратился впустую | `_extract_json` → принимаются оба варианта написания поля |

После исправлений все 26 тестов проходят (`OK`), verify.py зелёный на трёх INT8-моделях.

## 4. Результаты unittest

```
python -m unittest discover -s tests -v
...
Ran 26 tests in 1.6s
OK
```

- **test_parser.py — 10 тестов**: обнаружение Conv/Gemm/MatMul, оси квантования (Conv→0, Gemm→0 при transB=1 / 1 при transB=0, MatMul→1), пропуск rank-1 весов, пропуск весов не из initializer, модель без квантуемых op'ов, конвертация FP16→FP32 (типизаторы, вход, выход), автоподъём opset 9→13 с ir_version=7, состав полей target.
- **test_quantizer.py — 10 тестов**: scale = max|w|/127 по каналу для всех осей, ошибка квантования ≤ scale/2 на каждом элементе, INT8-диапазон и симметричность (zero_point=0), структура DQ-узла (INT8 + FLOAT32 scale + INT8 zero_point, axis = целевой оси, форма scale = (каналы,)), перепривязка потребителя и удаление исходного веса, неприкосновенность bias, общий вес двух Conv → один DQ, конфликт осей → пропуск и валидный граф, очистка graph.input, прямой вызов `_quantize_per_channel`.
- **test_pipeline.py — 6 тестов**: end-to-end матрица из 7 кейсов (FP32/FP16/старый opset/динамический batch/Gemm×2/MatMul) через checker → save → ORT с контролем форм и расхождения (≤ 5% от max|выход| + 1e-3), инструменты агента `quantize_and_export`/`run_inference` на FP16-входе, CLI `run.py`, CLI `verify.py` (код выхода 0, «[OK]»), сжатие размера >2× при весовой доминанте.

## 5. End-to-end на реальных моделях

| Модель | Вход | Выход | Слоёв | Размер | Сжатие | max \|diff\| | verify.py |
|--------|------|-------|-------|--------|--------|--------------|-----------|
| MobileNetV2 | FP32 | INT8 | 53 | 13.96 → 3.66 MB | ×3.8 | 0.501 | [OK] (7/7) |
| MobileNetV2 | FP16 | INT8 | 53 | 6.99 → 3.66 MB | ×1.9 | 0.479 | [OK] (7/7) |
| ResNet18 | FP32 | INT8 | 21 | 46.82 → 11.82 MB | ×4.0 | 0.303 | [OK] (7/7) |

`verify.py` проверяет: onnx.checker, opset ≥ 13, наличие DequantizeLinear, типы инициализаторов (INT8-веса + FLOAT32 scales), корректность каждого DQ (dtype, форма scale, диапазон [-128;127], scale > 0), отсутствие DQ без потребителей, успешный инференс в onnxruntime.

`max |diff|` — максимум модуля разности выходов оригинала и квантованной модели на случайном входе (seed=0); для weight-only INT8 со float-активациями это ожидаемые величины.

## 6. Демо: FP32/FP16 → INT8

FP16-вариант MobileNetV2 построен из FP32-оригинала (`demo/make_fp16_model.py`, onnxconverter-common) и служит входом «иной» конфигурации, отличной от готовых моделей репозитория. Полный демо-цикл воспроизводится одной командой:

```bash
python demo/run_demo.py
```

Скрипт: строит FP16-модель (если нет) → прогоняет пайплайн → вызывает verify.py → печатает таблицу размеров. Вывод прогона от 19.12.2026: FP16 6.99 MB, найдено 53 квантуемых слоя, сохранено `mobilenetv2_fp16_int8.onnx` (3.66 MB), `[OK] квантованная модель содержит все требуемые параметры и работает`.

## 7. Живой прогон LLM-агента

Модель: `nvidia/nemotron-3.5-lightning:free` (OpenRouter, ключ в `.env`, не коммитится).

```bash
python src/run_agent.py --model models/mobilenetv2_fp16.onnx --out models/mobilenetv2_fp16_int8.onnx --max-steps 12
```

Агент выполнил канонический сценарий за 5 шагов ReAct (суммарная латентность LLM 42.6 с):

| Шаг | Действие | Наблюдение |
|-----|----------|------------|
| 1 | `inspect_model` | FP16-модель: ir_version 7, opset 12, 105 узлов, 177 инициализаторов, 6.99 MB |
| 2 | `find_quantizable_layers` | 53 Conv-слоя |
| 3 | `quantize_and_export` | ok, 3.66 MB |
| 4 | `run_inference` | ok, max_abs_diff 0.479 |
| 5 | `finish` | сводка + отдельный вызов рефлексии |

Summary агента: «Quantized mobilenetv2_fp16.onnx to INT8 per-channel symmetric, saved as mobilenetv2_fp16_int8.onnx. 53 Conv layers quantized, output size 3.66MB. Inference max_abs_diff = 0.479, model valid and functional.»

Рефлексия (рус.): «Квантование прошло успешно: 53 конволюционных слоя переведены в INT8 per-channel symmetric, модель сохраняет валидность и функциональность, а размер файла уменьшился до 3.66MB…». Полный протокол — `logs/agent_transcript.md`, машинный лог — `logs/agent_trace.jsonl`.

Выход агента проходит `verify.py` целиком. Это подтверждает разрешённую методику: LLM-агент с готовым инструментом сам преобразовал неизвестную ему заранее модель в требуемые параметры.

## 8. Соответствие компонентам методички

| Компонент КР1 | Чем покрыто | Статус |
|---------------|-------------|--------|
| Парсер ONNX, поиск квантуемых слоёв | `src/parser.py` (FP16→FP32, подъём opset/ir, Conv/Gemm/MatMul, оси, отсев) + 10 тестов | готов |
| Квантование: per-channel scales, округление, узлы деквантования | `src/quantizer.py` (symmetric INT8, scale=max\|w\|/127, DequantizeLinear с axis, перепривязка, защита от конфликтов) + 10 тестов | готов |
| Валидный экспорт + инференс в onnxruntime | `src/run.py`, `src/verify.py`, `src/tools.py` + 6 тестов + 3 реальные модели | готов |
| LLM-агент с готовым инструментом | `src/agent.py`, `tools.py`, `llm_client.py`, логи ReAct + рефлексия | готов (живой прогон) |
| Тесты + качество кода | `tests/` — 26 unittest | добавлено |

Компоненты «оценка: размер/расхождение/метрика задачи» и «отчёт + demo» из полного списка методички в текущем скоупе КР1 не требуются; данный отчёт и `demo/` частично закрывают их фактическую базу.

## 9. Ограничения

- Квантование weight-only: активации остаются float; `max|diff|` — индикатор работоспособности, а не метрика точности конкретной задачи.
- Не покрываются: подграфы `If`/`Loop`, веса из Constant-узлов, rank-1 веса (пропускаются безопасно — тесты фиксируют это поведение).
- Конвертация FP16→FP32 не трогает `Cast`-узлы с FP16 внутри графа (в демо-моделях их нет).
- Сравнение выходов выполняется на случайном входе с фиксированным seed, а не на датасете задачи.

## 10. Воспроизведение

```bash
pip install -r requirements.txt

# тесты (26)
python -m unittest discover -s tests -v

# демо: FP32/FP16 -> INT8 + verify
python demo/run_demo.py
python src/verify.py --model models/mobilenetv2_fp16_int8.onnx

# живой агент (нужен .env с OPENROUTER_API_KEY)
python src/run_agent.py --model models/mobilenetv2_fp16.onnx --out models/mobilenetv2_fp16_int8.onnx
```
