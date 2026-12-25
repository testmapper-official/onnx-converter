# ONNX → INT8 converter с LLM-агентом (КР1)

Инструмент, который принимает FP32/FP16 ONNX-модель, квантует веса в INT8 (per-channel, симметрично) и сохраняет результат как валидный ONNX-файл. Ядро — детерминированный пайплайн; поверх него работает LLM-агент (ReAct), который сам управляет преобразованием через инструменты. Этот readme — мини-отчёт по методичке и одновременно инструкция по запуску.

Актуально: 23.12.2026, ветка `main`.

## Быстрый обзор: что смотреть проверяющему

**Финальный продукт (артефакты в репозитории):**

| Что | Где |
|-----|-----|
| Квантованные INT8-модели (из FP32 и из FP16) | `models/mobilenetv2_int8.onnx`, `models/mobilenetv2_fp16_int8.onnx`, `models/resnet18_int8.onnx` — каждая прошла onnx.checker и инференс в onnxruntime |
| Метрики качества (размер, сжатие, top-1/top-5, agreement) | `metrics/*.json` |
| Живой прогон LLM-агента (мысли/действия/наблюдения LLM по шагам) | `logs/agent_transcript.md` (человекочитаемый), `logs/agent_trace.jsonl` (машинный), `logs/run_agent_console.txt` (консоль) |
| Код инструмента: парсер → квантование → экспорт | `src/parser.py`, `src/quantizer.py`, `src/run.py`, проверка — `src/verify.py` |
| Код LLM-части: ReAct-цикл, 5 инструментов | `src/agent.py`, `src/tools.py`, `src/run_agent.py` (точка входа) |
| Оценка качества + метрика задачи | `src/evaluate.py` |
| Отчёты | этот readme (статус и цифры), `docs/testing_report.md` (тестирование, 4 дефекта), `commands.md` (шпаргалка команд) |

**Как убедиться за 5 минут** (нужен только Python, без ключей и датасета):

```powershell
pip install -r requirements.txt
python -m unittest discover -s tests -v                                  # 41/41 OK
python src/verify.py --model models/mobilenetv2_fp16_int8.onnx           # [OK], 7/7 пунктов
python demo/run_demo.py                                                  # полный цикл FP16 -> INT8
```

Живой запуск LLM-агента требует ключа OpenRouter в `.env` (см. раздел «Что запускать», п. 2); зафиксированные прогоны уже лежат в `logs/`.

## Задание и методика

Требование: «Разработать с использованием LLM-агента инструмент, который принимает FP32/FP16 ONNX-модель, квантует веса в INT8 и сохраняет результат как валидный ONNX-файл».

Методика (разрешена преподавателем): LLM-агент с готовым инструментом преобразует модели в нужные параметры. Отсюда два уровня проверки: (1) инструмент корректен сам по себе — юнит- и e2e-тесты, реальные модели; (2) агент действительно им пользуется — живой прогон с пошаговым логированием решений LLM.

## Статус по компонентам методички

| # | Компонент | Реализация | Проверка | Статус |
|---|-----------|------------|----------|--------|
| 1 | Парсер ONNX, поиск квантуемых слоёв | `src/parser.py`: FP16→FP32, подъём opset→13 и ir_version→7, shape inference; поиск Conv/Gemm/MatMul с весами в initializer, определение осей квантования, отсев rank-1 | 10 юнит-тестов | готов |
| 2 | Квантование весов INT8 | `src/quantizer.py`: симметричное per-channel (`scale = max\|w\|/127`, `zero_point = 0`), вставка `DequantizeLinear`, перепривязка потребителей, очистка `graph.input` | 10 юнит-тестов | готов |
| 3 | Валидный экспорт + инференс | `src/run.py` (пайплайн) + `src/verify.py` (checker, структура DQ, инференс onnxruntime) | 6 e2e-тестов + 3 реальные модели, verify 7/7 | готов |
| 4 | Оценка: размер / расхождение / метрика задачи | `src/evaluate.py`: размер и сжатие, `max \|diff\|` на случайном входе, top-1/top-5/agreement на imagenette | 15 тестов + `metrics/*.json` | готов |
| 5 | Тесты | `tests/` — 41 unittest в 4 файлах | 41/41 OK (проверено на текущем коммите) | готов |
| 6 | LLM-процесс: промпт-лог + рефлексия | `src/agent.py` (ReAct), `src/tools.py` (5 инструментов), `src/llm_client.py` (OpenRouter) | живой прогон, логи в `logs/` | готов |
| 7 | Демо | `demo/run_demo.py`: FP32/FP16 → INT8 одним циклом + оценка | прогон с метриками | готов |

## Результаты

### Квантование реальных моделей

| Модель | Вход | Слоёв | Размер | Сжатие | max \|diff\| | verify.py |
|---|---|---|---|---|---|---|
| MobileNetV2 | FP32 | 53 | 13.96 → 3.66 MB | ×3.82 | 0.501 | [OK] 7/7 |
| MobileNetV2 | FP16 | 53 | 6.99 → 3.66 MB | ×1.91 | 0.479 | [OK] 7/7 |
| ResNet18 | FP32 | 21 | 46.82 → 11.82 MB | ×3.96 | 0.303 | [OK] 7/7 |

Сжатие FP16 → INT8 ровно вдвое (2 байта на вес → 1) — прямое доказательство, что веса стали однобайтовыми INT8. Вычисления при этом остаются float: в ONNX opset 13 узел `DequantizeLinear` всегда возвращает float32, поэтому FP16-граф сначала нормализуется к FP32 — иначе Conv получал бы смешанные типы и модель была бы невалидной. Требование задания — «выходной FP16» — не предполагается: вход FP32/FP16, выход — валидный ONNX с весами INT8.

### Метрика задачи (imagenette2-160 val)

Подвыборка 500 изображений (детерминированная, seed=0), ResNet18 — полный val (3925). Данные — `metrics/*.json`.

| Пара | top-1 orig → int8 | top-5 orig → int8 | agreement top-1 | \|diff\| логитов, mean |
|---|---|---|---|---|
| MobileNetV2 FP32→INT8 | 0.668 → 0.650 (−0.018) | 0.878 → 0.868 | 0.910 | 0.232 |
| MobileNetV2 FP16→INT8 | 0.668 → 0.652 (−0.016) | 0.880 → 0.866 | 0.914 | 0.223 |
| ResNet18 FP32→INT8 (полный val) | 0.640 → 0.645 (+0.004) | 0.866 → 0.867 | 0.964 | 0.100 |

agreement — доля совпадающих top-1 предсказаний исходной и квантованной модели: главный показатель сохранения качества при weight-only INT8.

### Тесты и найденные дефекты

41 тест: `test_parser.py` 10, `test_quantizer.py` 10, `test_pipeline.py` 6, `test_evaluate.py` 15. Прогон на текущем коммите: `Ran 41 tests in ~2s — OK`.

Тестирование выявило и исправило 4 дефекта (полный разбор — `docs/testing_report.md`, §3):

1. `parser.py`: вызов несуществующей функции FP16→FP32 — любая FP16-модель падала до квантования. Заменено собственной полной конвертацией (инициализаторы, Constant, value_info, входы/выходы).
2. `tools.py`/`run.py`: feeds генерировались под dtype оригинала и ломали инференс FP16-модели в ORT. Добавлен `align_feeds` под целевую сессию.
3. `parser.py`: rank-1 вес в Gemm получал ось 1 по transB — возможен невалидный DQ. Единый guard: rank < 2 → пропуск.
4. `agent.py`: часть LLM отдают `actionInput` вместо `action_input` — инструмент получал пустые аргументы. `_extract_json` принимает оба варианта.

### Живой прогон LLM-агента

Канонический сценарий за 5 шагов ReAct: `inspect_model → find_quantizable_layers → quantize_and_export → run_inference → finish`, затем отдельный вызов на рефлексию. Протокол: `logs/agent_transcript.md` (рассуждение/мысль/действие/наблюдение по шагам), `logs/agent_trace.jsonl` (машинный лог), `logs/run_agent_console.txt` (консоль + summary + рефлексия).

## Как это работает

**Детерминированный пайплайн** (`src/run.py`, без LLM): `load_model` (FP16→FP32, opset→13, ir_version→7) → `find_quantizable_layers` → `apply_quantization` (веса → int8 + scale + zero_point, DQ-узлы) → `onnx.checker` → сохранение → инференс в onnxruntime с печатью `max |diff|`.

**ReAct-цикл агента** (`src/agent.py`): в `SYSTEM_PROMPT` передаются задача, методичка в сжатом виде и описание 5 инструментов (`inspect_model`, `find_quantizable_layers`, `quantize_and_export`, `run_inference`, `evaluate`). LLM отвечает строго одним JSON `{thought, action, action_input}`; код исполняет названный инструмент и возвращает observation; модель решает следующий шаг до `finish` или лимита `max_steps`. После цикла — отдельный вызов на рефлексию. Порядок шагов не захардкожен — его выбирает модель; сообщения `[parser] ...` в консоли печатают инструменты, а не LLM.

## Проверка выполнения задания (механические гарантии)

Каждое требование закрывается проверкой, не зависящей от чьего-то слова:

```powershell
# A. Оба входа (FP32 и FP16) дают валидный INT8-выход: checker + структура DQ + инференс ORT
python src/verify.py --model models/mobilenetv2_int8.onnx
python src/verify.py --model models/mobilenetv2_fp16_int8.onnx

# B. Прямое доказательство INT8-весов: счётчик типов инициализаторов (3 = INT8, ~106 шт.)
python -c "import onnx, collections; m=onnx.load('models/mobilenetv2_fp16_int8.onnx'); print(collections.Counter(t.data_type for t in m.graph.initializer))"

# C. Работу делает агент, а не кэш: удалить выход и заставить агента создать его заново
Remove-Item models\mobilenetv2_fp16_int8.onnx
python src/run_agent.py --model models/mobilenetv2_fp16.onnx --out models/mobilenetv2_fp16_int8.onnx
python src/verify.py --model models/mobilenetv2_fp16_int8.onnx
```

---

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

### `src/evaluate.py` — оценка качества квантования (размер, расхождение, метрика задачи)
- `evaluate_pair(orig, quant, data_dir, limit, batch)` — размер файлов и сжатие, `max |diff|` на случайном входе, а на датасете — метрика задачи: top-1/top-5 обеих моделей, согласованность предсказаний (agreement) и |diff| логитов на реальных изображениях.
- `load_image(...)` — препроцессинг ImageNet (resize 256 → центральный кроп 224 → /255 → mean/std); `collect_images(...)` — сбор датасета imagenette (`val/<wnid>/*.JPEG`, маппинг wnid→класс ImageNet вшит и проверен по `imagenet_class_index.json`).
- Выход 4D `[N,C,H',W']` усредняется по пространству до `[N,C]` — метрики осмысленны и для не-классификаторов.
- Результат детерминирован: два прогона на одинаковых входах совпадают байт-в-байт. `--json` сохраняет результат в файл.

### `src/llm_client.py` — обёртка OpenRouter
- `chat(messages)` — вызов модели, возвращает `(content, reasoning, meta)`; `reasoning` — скрытый CoT модели, `meta` — latency и usage.
- `log_step(...)` — пишет шаг в `logs/agent_trace.jsonl`.
- `append_transcript(...)` — пишет читаемую версию в `logs/agent_transcript.md`.

### `src/tools.py` — инструменты агента
- `tool_inspect_model(path)` — метаданные модели (opset, ir_version, входы/выходы, число узлов, размер).
- `tool_find_quantizable_layers(path)` — результат парсера.
- `tool_quantize_and_export(model_path, out_path, skip_weights, axis_overrides)` — квантование + checker + сохранение.
- `tool_run_inference(orig, quant)` — прогон обеих моделей на случайном входе, `max_abs_diff`.
- `tool_evaluate(orig, quant, data_dir, limit, batch)` — оценка качества (обёртка над `evaluate.py`).
- `make_random_feeds(sess)`, `align_feeds(feeds, sess)` — генерация/приведение feeds под входы сессии.
- `TOOL_REGISTRY` — словарь имя → функция для агента.

### `src/agent.py` — ReAct-цикл
- `SYSTEM_PROMPT` — русский промпт с методикой ReAct и описанием инструментов.
- `run_agent(model_path, out_path, max_steps=10, task=None)` — цикл «LLM → JSON `{thought, action, action_input}` → инструмент → observation → следующий шаг», до `finish` или `max_steps`. После цикла — отдельный вызов на рефлексию.
- `_extract_json(text)` — парсит JSON из ответа, снимает ```-обёртки, принимает и `action_input`, и `actionInput`.

### `src/run_agent.py` — точка входа агента
CLI-обёртка над `agent.run_agent`: проверяет файл и `OPENROUTER_API_KEY`, печатает `summary`, `reflection`, пути к логам; `--task "..."` — свободная формулировка задачи (например, только оценка готовой пары моделей).

### Вспомогательные
- `tests/` — unittest-набор (41 тест) + фабрика синтетических моделей `tests/helpers.py`.
- `demo/run_demo.py`, `demo/make_fp16_model.py` — демо-цикл FP32/FP16 → INT8 (метрики сохраняются в `metrics/`).
- `metrics/*.json` — результаты оценок качества (размер, расхождение, top-1/top-5, agreement).
- `data/` — датасет imagenette2-160 (в git не входит; скачать `https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz` и распаковать в `data/`; нужен только для метрики задачи).
- `docs/testing_report.md` — отчёт о тестировании первых трёх компонентов: найденные/исправленные дефекты, таблицы, живой прогон агента.
- `logs/agent_trace.jsonl` — машинный лог: `user`, `assistant_raw` (`content`, `reasoning`, `meta`), `assistant_parsed`, `tool_result`, `finish`, `reflection`.
- `logs/agent_transcript.md` — то же, но глазами.
- `logs/run_agent_console.txt` — консольный вывод живого запуска агента.
- `.env` — `OPENROUTER_API_KEY`, опционально `AGENT_MODEL` (не коммитится).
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
- `--task "..."` — свободная формулировка задачи вместо «квантуй и сохрани», например только оценка готовой пары:
  `--task "Оцени качество квантования: модели models/mobilenetv2.onnx и models/mobilenetv2_int8.onnx, датасет data/imagenette2-160/val, limit=500"`

Ожидаемый вывод: `[agent] summary: ...`, `[agent] reflection: ...`, пути к логам. Агент сам пройдёт `inspect_model → find_quantizable_layers → quantize_and_export → run_inference → finish` (4–6 шагов на mobilenet). Инструмент `evaluate` доступен агенту наравне с остальными.

### 3. Проверка выходной модели

```powershell
python src/verify.py --model models/mobilenetv2_int8.onnx
python src/verify.py --model models/resnet18_int8.onnx
```

Ожидаемо: `[1]`…`[7]` все зелёные, в конце `[OK] квантованная модель содержит все требуемые параметры и работает`. Если код выхода 1 — печатается список ошибок.

### 4. Оценка качества: размер, расхождение, метрика задачи

```powershell
python src/evaluate.py --orig models/mobilenetv2.onnx --quant models/mobilenetv2_int8.onnx --data data/imagenette2-160/val --json metrics/mobilenetv2_int8_eval.json
```

Считает: размер и сжатие, `max |diff|` на случайном входе, а на датасете imagenette — метрику задачи: top-1/top-5 обеих моделей, agreement и |diff| логитов. Результат дублируется в `metrics/*.json`.

- без `--data` — только размер и расхождение;
- `--limit N` — ускоренная подвыборка (детерминированная, seed=0); полный val — 3925 изображений;
- датасет: скачать `imagenette2-160.tgz` и распаковать в `data/` (портативно: `python -m tarfile -e imagenette2-160.tgz data`).

Готовые результаты оценок лежат в `metrics/*.json`.

### 5. Пропуск отдельных весов (проверка `skip_weights`)

Через `tools.py` напрямую, т.к. в CLI агента отдельного флага нет:

```powershell
python -c "from src.tools import tool_quantize_and_export as q; print(q('models/resnet18.onnx', 'models/resnet18_skip.onnx', skip_weights=['resnetv15_conv0_weight']))"
python src/verify.py --model models/resnet18_skip.onnx
```

В выводе `quantized_layers` будет на 1 меньше, `skipped` — `['resnetv15_conv0_weight']`.

### 6. Тесты (unittest)

```powershell
python -m unittest discover -s tests -v
```

41 тест в четырёх файлах (`tests/helpers.py` — фабрика синтетических моделей):
- `test_parser.py` — оси Conv/Gemm(transB=0/1)/MatMul, отсев rank-1 и Constant-весов, FP16→FP32, подъём opset 9→13;
- `test_quantizer.py` — scale = max|w|/127, ошибка ≤ scale/2, zero_point = 0, структура DQ-узлов, общие веса, конфликт осей, очистка graph.input;
- `test_pipeline.py` — end-to-end 7 кейсов (FP32/FP16/старый opset/динамический batch) через checker + onnxruntime, CLI run.py/verify.py, сжатие размера;
- `test_evaluate.py` — препроцессинг изображений, top-k метрики, сбор imagenette-датасета, `evaluate_pair` на синтетической модели, детерминизм повторных прогонов, инструмент агента `tool_evaluate`.

Подробный отчёт о проверке первых трёх компонентов — `docs/testing_report.md`.

### 7. Демо: FP16 → INT8

```powershell
python demo/run_demo.py
```

**Что делает демо и зачем.** Это одна команда, которая демонстрирует продукт целиком: без LLM-ключа и без обязательного датасета она проходит весь путь задания и оставляет артефакты. По шагам:

1. Если `models/mobilenetv2_fp16.onnx` ещё нет — строит её из FP32-оригинала (`demo/make_fp16_model.py`, onnxconverter-common). Зачем: задание требует принимать оба формата входа (FP32 и FP16), а готовых FP16-моделей в природе нет — демо создаёт «чужой» вход, отличный от лежащих в `models/`.
2. Прогоняет детерминированный пайплайн (`run.py`: парсер → квантование → экспорт) на этом FP16-входе — получаем `models/mobilenetv2_fp16_int8.onnx`. Зачем: показать конвертацию именно FP16 → INT8, второй сценарий задания.
3. Вызывает `verify.py` — независимая проверка валидности выхода (checker, структура DQ, инференс в ORT).
4. Печатает таблицу размеров всех вариантов: FP32 13.96 MB → FP16 6.99 MB → INT8 3.66 MB. Зачем: наглядное доказательство сжатия (x3.82 и x1.91).
5. Если скачан датасет imagenette (`data/imagenette2-160/val`) — прогоняет оценку качества обеих пар (FP32→INT8 и FP16→INT8) и сохраняет метрики в `metrics/mobilenetv2_int8_eval.json` и `metrics/mobilenetv2_fp16_int8_eval.json` (подвыборка 500; полный val — убрать `--limit`). Без датасета этот шаг пропускается с подсказкой.
6. Печатает готовую команду для живого запуска LLM-агента на том же FP16-входе.

**Почему пайплайн в демо без LLM-агента.** Проект двухуровневый: агент (`src/agent.py`) — уровень решений (ReAct выбирает, какие инструменты и в каком порядке вызывать), `src/run.py` с `parser.py`/`quantizer.py` — уровень исполнения (те же функции, которые агент вызывает своими экшенами). Демо — витрина уровня исполнения: она воспроизводима (одинаковые размеры и метрики при каждом прогоне), не зависит от ключа OpenRouter, сети и лимитов free-tier и работает на машине без интернета. Работа самого агента проверяется отдельно: живой прогон `src/run_agent.py` (п.2 выше) с пошаговыми логами в `logs/agent_transcript.md` и механическая гарантия «удалил выход → агент создал заново → verify» (раздел «Проверка выполнения задания», п. C).

**Что смотреть в выводе:** строки `[parser] обнаружены FP16-инициализаторы → конвертирую модель в FP32` (нормализация входа), `53` квантуемых слоя, `[OK] квантованная модель содержит все требуемые параметры и работает`, таблица размеров, метрики top-1/top-5/agreement.

Живой агент на FP16-входе:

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

**Агент ругается на модель / не валидный JSON / зациклился.** → запусти `run.py` — получишь тот же INT8-файл. Это валидный fallback, зафиксируй его в отчёте.

**Модель с FP16.** → `load_model` молча конвертит в FP32; следи за логом `[parser] обнаружены FP16-инициализаторы`.

**Модель со старым opset.** → `version_converter` поднимет до 13, `ir_version` — до 7. Если конвертация упадёт — будет `RuntimeError` с понятным текстом.

**Нужна другая модель.** → скачай `.onnx` (с `Conv`/`Gemm`/`MatMul`) в `models/` и передай в `--model`.

**Хочу другую LLM.** → в `.env` поменяй `AGENT_MODEL`, либо `--llm <id>` при запуске.

---

## Ограничения (чего проект не делает)

- Не квантует активации — только веса (это и требует задание: «квантует веса в INT8»). Активации остаются float, `DequantizeLinear` возвращает float32. `max_abs_diff` — индикатор работоспособности, метрика точности — top-1/top-5/agreement в `src/evaluate.py`.
- Не покрывает подграфы `If`/`Loop`, веса не в `input[1]` (через `Constant`/`Transpose`), rank-1 `MatMul`, веса с конфликтом осей — всё это пропускается безопасно (тесты фиксируют поведение).
- Конвертация FP16→FP32 не трогает `Cast`-узлы с FP16 внутри графа (в демо-моделях их нет).
- Метрика задачи считается на imagenette2-160 (подвыборка ImageNet, 10 классов) — это стенд-ин, не полный ImageNet.
