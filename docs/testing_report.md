# Отчёт о тестировании КР1: ONNX → INT8

Дата: 19.12.2026 (первая редакция — компоненты 1–3), обновлено 23.12.2026 (все компоненты).
Среда: Python 3.12, onnx 1.24.0, onnxruntime 1.32.0, numpy, onnxconverter-common (только для сборки FP16-демо), OpenRouter (LLM-агент).
Репозиторий: `testmapper-official/onnx-converter`.

## 1. Вопрос проверки

Выполняет ли проект требования методички КР1 — «Разработать с использованием LLM-агента инструмент, который принимает FP32/FP16 ONNX-модель, квантует веса в INT8 и сохраняет результат как валидный ONNX-файл» — по всем семи компонентам:

1. парсер ONNX, поиск квантуемых слоёв;
2. квантование: per-channel scales, округление, узлы деквантования;
3. валидный экспорт + инференс в onnxruntime;
4. оценка: размер/расхождение/метрика задачи;
5. тесты;
6. LLM-процесс: промпт-лог + рефлексия;
7. демо.

Преподавателем разрешена методика «LLM-агент с готовым инструментом преобразует модели в нужные параметры», поэтому проверялось и то, что инструмент корректен сам по себе, и то, что агент его использует.

## 2. Методика

- **Юнит- и end-to-end тесты** — `tests/` на unittest: 41 тест в четырёх файлах (`test_parser.py`, `test_quantizer.py`, `test_pipeline.py`, `test_evaluate.py`), фабрика синтетических моделей `tests/helpers.py` покрывает Conv, Gemm(transB=0/1), MatMul, rank-1 веса, веса из Constant-узлов, общие веса двух узлов, конфликт осей, FP16, старый opset, динамический batch, мини-датасет.
- **Реальные модели** — полный пайплайн `src/run.py` + проверка `src/verify.py` на MobileNetV2 (FP32 и FP16) и ResNet18; оценка качества `src/evaluate.py` на imagenette2-160.
- **Живой прогон LLM-агента** — `src/run_agent.py` на FP32- и FP16-моделях, а также со свободной задачей оценки (`--task`); модель `nvidia/nemotron-3.5-lightning:free` через OpenRouter (ключ в `.env`, не коммитится), логи в `logs/`.

## 3. Найденные и исправленные дефекты

Тестирование выявило 4 дефекта, все исправлены в этом же прогоне:

| № | Файл | Дефект | Влияние | Исправление |
|---|------|--------|---------|-------------|
| 1 | `src/parser.py` | Вызывалась несуществующая функция `float16.to_float` из onnxconverter-common (в библиотеке есть только `convert_float_to_float16`, т.е. преобразование FP32→FP16, а не наоборот) | Любая FP16-модель падала с RuntimeError «не удалось конвертировать FP16 → FP32» ещё до квантования | Собственная полная конвертация FP16→FP32: инициализаторы, выходы Constant-узлов, типы `value_info`/`graph.input`/`graph.output` |
| 2 | `src/tools.py`, `src/run.py` | При сравнении инференса feeds генерировались по входу оригинала (FP16 → `tensor(float16)`) и подавались в квантованную модель, чей вход стал FP32 | Ошибка типов в onnxruntime на каждом сравнении выходов FP16-модели с её INT8-копией — инструмент `run_inference` возвращал `ok=false` | Добавлен `align_feeds(feeds, sess)`: приводит dtype feeds ко входам целевой сессии; используется в `tool_run_inference` и `run.py` |
| 3 | `src/parser.py` | Rank-1 вес в Gemm получал ось по атрибуту transB (0 или 1); для rank-1 тензора валидна только ось 0 | Возможен невалидный `DequantizeLinear` (axis вне ранга веса) на моделях с broadcast-весом | Единый guard: rank < 2 → пропуск, для Gemm и MatMul (раньше guard был только у MatMul) |
| 4 | `src/agent.py` | Часть LLM отдают поле `actionInput` вместо `action_input` (обнаружено на модели из `.env`) | Инструмент агента получал пустые аргументы, шаг тратился впустую | `_extract_json` → принимаются оба варианта написания поля |

После исправлений все тесты проходят (`OK`), `verify.py` зелёный на трёх INT8-моделях.

## 4. Результаты unittest

```
python -m unittest discover -s tests -v
...
Ran 41 tests in ~2s
OK
```

- **test_parser.py — 10 тестов**: обнаружение Conv/Gemm/MatMul, оси квантования (Conv→0, Gemm→0 при transB=1 / 1 при transB=0, MatMul→1), пропуск rank-1 весов, пропуск весов не из initializer, модель без квантуемых op'ов, конвертация FP16→FP32 (типизаторы, вход, выход), автоподъём opset 9→13 с ir_version=7, состав полей target.
- **test_quantizer.py — 10 тестов**: scale = max|w|/127 по каналу для всех осей, ошибка квантования ≤ scale/2 на каждом элементе, INT8-диапазон и симметричность (zero_point=0), структура DQ-узла (INT8 + FLOAT32 scale + INT8 zero_point, axis = целевой оси, форма scale = (каналы,)), перепривязка потребителя и удаление исходного веса, неприкосновенность bias, общий вес двух Conv → один DQ, конфликт осей → пропуск и валидный граф, очистка graph.input, прямой вызов `_quantize_per_channel`.
- **test_pipeline.py — 6 тестов**: end-to-end матрица из 7 кейсов (FP32/FP16/старый opset/динамический batch/Gemm×2/MatMul) через checker → save → ORT с контролем форм и расхождения (≤ 5% от max|выход| + 1e-3), инструменты агента `quantize_and_export`/`run_inference` на FP16-входе, CLI `run.py`, CLI `verify.py` (код выхода 0, «[OK]»), сжатие размера >2× при весовой доминанте.
- **test_evaluate.py — 15 тестов**: препроцессинг ImageNet (resize 256 → кроп 224, нормализация mean/std), softmax/top-k, сбор imagenette-датасета и меток по папкам, `evaluate_pair` на синтетической модели (размер/расхождение/метрика задачи), детерминизм повторных прогонов байт-в-байт, инструмент агента `tool_evaluate` (реестр, отсутствие файла, мини-датасет, работа без датасета).

## 5. End-to-end на реальных моделях

| Модель | Вход | Выход | Слоёв | Размер | Сжатие | max \|diff\| | verify.py |
|--------|------|-------|-------|--------|--------|--------------|-----------|
| MobileNetV2 | FP32 | INT8 | 53 | 13.96 → 3.66 MB | ×3.8 | 0.501 | [OK] (7/7) |
| MobileNetV2 | FP16 | INT8 | 53 | 6.99 → 3.66 MB | ×1.9 | 0.479 | [OK] (7/7) |
| ResNet18 | FP32 | INT8 | 21 | 46.82 → 11.82 MB | ×4.0 | 0.303 | [OK] (7/7) |

`verify.py` проверяет: onnx.checker, opset ≥ 13, наличие DequantizeLinear, типы инициализаторов (INT8-веса + FLOAT32 scales), корректность каждого DQ (dtype, форма scale, диапазон [-128;127], scale > 0), отсутствие DQ без потребителей, успешный инференс в onnxruntime.

`max |diff|` — максимум модуля разности выходов оригинала и квантованной модели на случайном входе (seed=0); для weight-only INT8 со float-активациями это ожидаемые величины.

Сжатие FP16 → INT8 ровно вдвое — прямое доказательство перевода весов в однобайтовый формат: FP16-граф сначала нормализуется к FP32 (DequantizeLinear в opset 13 возвращает float32), затем веса заменяются на INT8.

## 6. Оценка качества: размер, расхождение, метрика задачи (компонент 4)

`src/evaluate.py` на imagenette2-160 (`val/<wnid>/*.JPEG`, маппинг wnid→класс ImageNet вшит). Результаты — `metrics/*.json`; прогоны детерминированы (seed=0), повторный запуск совпадает байт-в-байт.

| Пара | n | top-1 orig → int8 | top-5 orig → int8 | agreement top-1 | \|diff\| логитов mean / max |
|---|---|---|---|---|---|
| MobileNetV2 FP32→INT8 | 500 | 0.668 → 0.650 (−0.018) | 0.878 → 0.868 (−0.010) | 0.910 | 0.232 / 3.33 |
| MobileNetV2 FP16→INT8 | 500 | 0.668 → 0.652 (−0.016) | 0.880 → 0.866 (−0.014) | 0.914 | 0.223 / 3.20 |
| ResNet18 FP32→INT8 | 3925 (полный val) | 0.640 → 0.645 (+0.004) | 0.866 → 0.867 (+0.001) | 0.964 | 0.100 / 1.58 |

agreement — доля совпадающих top-1 предсказаний исходной и квантованной модели; главный показатель сохранения качества. Падение top-1 ~1.5–2 п.п. на подвыборке 500 и отсутствие падения на ResNet18 (полный val) соответствуют ожиданиям для weight-only INT8.

Без датасета `evaluate.py` работает в укороченном режиме: только размер/сжатие и `max |diff|` на случайном входе.

## 7. Демо: FP32/FP16 → INT8 (компонент 7)

Полный демо-цикл одной командой:

```bash
python demo/run_demo.py
```

Скрипт: строит FP16-версию MobileNetV2 из FP32-оригинала (`demo/make_fp16_model.py`, onnxconverter-common) → прогоняет пайплайн `run.py` → вызывает `verify.py` → печатает таблицу размеров всех вариантов → при наличии датасета оценивает обе пары (FP32→INT8 и FP16→INT8) и сохраняет метрики в `metrics/mobilenetv2_int8_eval.json` и `metrics/mobilenetv2_fp16_int8_eval.json`.

Вывод прогона: FP16 6.99 MB, найдено 53 квантуемых слоя, сохранено `mobilenetv2_fp16_int8.onnx` (3.66 MB), `[OK] квантованная модель содержит все требуемые параметры и работает`; метрики обеих пар записаны в `metrics/`.

## 8. Живой прогон LLM-агента (компонент 6)

Модель LLM: `nvidia/nemotron-3.5-lightning:free` (OpenRouter, задаётся в `.env`). В `logs/agent_transcript.md` зафиксировано несколько полных прогонов: FP32→INT8, FP16→INT8 (несколько) и свободная задача оценки готовой пары через `--task` (агент вызвал `evaluate` и завершился с метриками в summary).

Канонический сценарий квантования выполняется агентом за 5 шагов ReAct:

| Шаг | Действие | Наблюдение |
|-----|----------|------------|
| 1 | `inspect_model` | FP16-модель: ir_version 7, opset 12, 105 узлов, 177 инициализаторов, 6.99 MB |
| 2 | `find_quantizable_layers` | 53 Conv-слоя, ось 0 |
| 3 | `quantize_and_export` | ok, 3.66 MB, skipped: [] |
| 4 | `run_inference` | ok, max_abs_diff 0.479 |
| 5 | `finish` | сводка + отдельный вызов рефлексии |

Summary агента (последний прогон): «Quantization of mobilenetv2_fp16.onnx to INT8 completed successfully. 53 layers quantized per-channel symmetric. Output model saved as mobilenetv2_fp16_int8.onnx (3.66MB, down from 6.99MB). Inference run: max_abs_diff=0.479, outputs valid. All criteria satisfied.»

Фрагмент рефлексии: «Квантование прошло успешно: 53 конволюционных слоя переведены в INT8 per-channel symmetric, размер сократился с 6.99 МБ до 3.66 МБ… максимальное абсолютное различие 0.479 приемлемо для weight-only схемы, где активации остаются float…».

Порядок шагов не захардкожен — его выбирает модель в формате `{thought, action, action_input}`; сообщения `[parser] ...` в консоли печатают python-код инструментов, а не LLM. Выход агента проходит `verify.py` целиком. Это подтверждает разрешённую методику: LLM-агент с готовым инструментом сам преобразовал модель в требуемые параметры.

Машинный лог всех событий (включая скрытый CoT и метрики вызовов) — `logs/agent_trace.jsonl`.

## 9. Соответствие компонентам методички

| Компонент КР1 | Чем покрыто | Статус |
|---------------|-------------|--------|
| 1. Парсер ONNX, поиск квантуемых слоёв | `src/parser.py` (FP16→FP32, подъём opset/ir, Conv/Gemm/MatMul, оси, отсев) + 10 тестов | готов |
| 2. Квантование: per-channel scales, округление, узлы деквантования | `src/quantizer.py` (symmetric INT8, scale=max\|w\|/127, DequantizeLinear с axis, перепривязка, защита от конфликтов) + 10 тестов | готов |
| 3. Валидный экспорт + инференс в onnxruntime | `src/run.py`, `src/verify.py`, `src/tools.py` + 6 тестов + 3 реальные модели, verify 7/7 | готов |
| 4. Оценка: размер/расхождение/метрика задачи | `src/evaluate.py` + `metrics/*.json` + 15 тестов | готов |
| 5. Тесты | `tests/` — 41 unittest в 4 файлах | готов (41/41 OK) |
| 6. LLM-процесс: промпт-лог + рефлексия | `src/agent.py`, `tools.py`, `llm_client.py`; логи ReAct + рефлексия в `logs/` | готов (живые прогоны) |
| 7. Демо | `demo/run_demo.py` (FP32/FP16 → INT8 + оценка с сохранением метрик) | готов |

## 10. Ограничения

- Квантование weight-only: активации остаются float; `max|diff|` — индикатор работоспособности, а не метрика точности конкретной задачи. Метрика задачи — top-1/top-5/agreement в `src/evaluate.py`.
- Не покрываются: подграфы `If`/`Loop`, веса из Constant-узлов, rank-1 веса (пропускаются безопасно — тесты фиксируют это поведение).
- Конвертация FP16→FP32 не трогает `Cast`-узлы с FP16 внутри графа (в демо-моделях их нет).
- Метрика задачи считается на imagenette2-160 (подвыборка ImageNet, 10 классов, 3925 val-изображений) — это стенд-ин, а не полный ImageNet; часть строк в `metrics/` — подвыборка 500.

## 11. Воспроизведение

```bash
pip install -r requirements.txt

# тесты (41)
python -m unittest discover -s tests -v

# конвертация + проверка
python src/run.py --model models/mobilenetv2_fp16.onnx --out models/mobilenetv2_fp16_int8.onnx
python src/verify.py --model models/mobilenetv2_fp16_int8.onnx

# демо: FP32/FP16 -> INT8 + verify + оценка (если скачан датасет)
python demo/run_demo.py

# оценка качества: размер, расхождение, метрика задачи
python src/evaluate.py --orig models/mobilenetv2.onnx --quant models/mobilenetv2_int8.onnx --data data/imagenette2-160/val --json metrics/mobilenetv2_int8_eval.json

# живой агент (нужен .env с OPENROUTER_API_KEY)
python src/run_agent.py --model models/mobilenetv2_fp16.onnx --out models/mobilenetv2_fp16_int8.onnx
```
