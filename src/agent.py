import json
from llm_client import chat, log_step, append_transcript

SYSTEM_PROMPT = """Ты — агент по квантованию ONNX-моделей. Цель: квантовать веса заданной ONNX-модели в INT8 (per-channel, симметрично), сохранить валидный ONNX-файл и проверить, что инференс работает в onnxruntime.

Методика — ReAct (Reason + Act). На каждом шаге ты выдаёшь РОВНО ОДИН JSON-объект со следующими полями:
  "thought"      — пошаговое рассуждение: что ты видишь, чего ожидаешь, что будешь делать и почему;
  "action"       — имя инструмента либо "finish";
  "action_input" — аргументы для инструмента.

Доступные инструменты:
  inspect_model(path) -> {ir_version, opset, inputs, outputs, num_nodes, num_initializers, size_mb}
  find_quantizable_layers(path) -> {count, layers:[{node_name, op_type, weight_name, weight_shape, axis}]}
  quantize_and_export(model_path, out_path, skip_weights=[], axis_overrides={})
       -> {ok, quantized_layers, skipped, output_size_mb}
  run_inference(orig_path, quant_path) -> {ok, outputs, max_abs_diff}
  evaluate(orig_path, quant_path, data_dir=None, limit=None, batch=32)
       -> {ok, orig_size_mb, quant_size_mb, compression, random_max_abs_diff,
           task_metric:{n_images, orig_top1, quant_top1, orig_top5, quant_top5,
                        agreement_top1, dataset_mean_abs_diff, dataset_max_abs_diff}}
       — сравнение исходной и квантованной модели: размер, расхождение, метрика задачи
         (top-1/top-5 на imagenette при заданном data_dir, например
         "data/imagenette2-160/val", limit=500 для ускорения)
  finish(summary) — завершает цикл

Строгий формат ответа — ТОЛЬКО один JSON-объект, без пояснений и без markdown-обёртки.
Пример корректного шага:
{"thought": "Сначала осмотрю модель, чтобы узнать её opset и структуру.", "action": "inspect_model", "action_input": {"path": "models/mobilenetv2.onnx"}}

Критерии успеха:
  - quantize_and_export вернул ok=true и quantized_layers > 0
  - run_inference вернул ok=true
  - если задача требует оценки качества (метрика задачи) — evaluate вернул ok=true,
    agreement_top1 высокий (>= 0.9 — отлично), падение top-1 небольшое (<= 0.02 — норма)
  - max_abs_diff на случайном входе ожидаемо ненулевой; значения порядка 0.01..5 — норма, НЕ пытайся загнать его в ноль

Поведение при ошибках:
  - если quantize_and_export вернул ok=false — прочитай текст ошибки и повтори с другими skip_weights / axis_overrides
  - если run_inference вернул ok=false — вызови quantize_and_export с skip_weights для подозрительных слоёв (например, MatMul/Gemm) и повтори run_inference
  - если max_abs_diff экстремально большой (>50) — повтори с skip_weights для всех не-Conv слоёв

Типичный успешный сценарий: inspect_model -> find_quantizable_layers -> quantize_and_export -> run_inference -> finish.
"""

REFLECTION_PROMPT = (
    "Ты — ревьюер качества квантования. По итоговой сводке прогона напиши 3–5 предложений "
    "по-русски: что получилось, что можно улучшить, разумен ли результат для схемы "
    "weight-only INT8 (веса квантуются, активации остаются float)."
)


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1]
            if text.startswith("json"):
                text = text[4:]
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                return json.loads(text[start:i + 1])
    raise ValueError(f"в ответе нет JSON-объекта: {text[:200]}")


def _exec_tool(action: str, args: dict, registry) -> dict:
    if action not in registry:
        return {"error": f"неизвестный инструмент: {action}"}
    try:
        return registry[action](**args)
    except TypeError as e:
        return {"error": f"неверные аргументы для {action}: {e}"}
    except Exception as e:
        return {"error": f"инструмент {action} упал: {e}"}


def run_agent(model_path: str, out_path: str, max_steps: int = 10,
              registry=None, model: str | None = None, task: str | None = None):
    from tools import TOOL_REGISTRY
    registry = registry or TOOL_REGISTRY

    user_prompt = task or (
        f"Квантуй ONNX-модель по пути '{model_path}' в INT8 и сохрани результат "
        f"в '{out_path}'. Начни с inspect_model."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_prompt},
    ]

    append_transcript(f"\n---\n# Прогон агента для `{model_path}`\n")
    log_step(0, "user", {"prompt": user_prompt})

    final_summary = None

    for step in range(1, max_steps + 1):
        text, reasoning, meta = chat(messages, model=model)
        log_step(step, "assistant_raw",
                 {"content": text, "reasoning": reasoning, "meta": meta})
        append_transcript(
            f"\n### Шаг {step}\n"
            + (f"**рассуждение модели:** {reasoning}\n\n" if reasoning else "")
            + f"**сырой ответ:**\n```json\n{text}\n```"
        )

        try:
            parsed = _extract_json(text)
        except Exception as e:
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user",
                             "content": f"Твой ответ — не валидный JSON ({e}). "
                                        f"Выведи ТОЛЬКО один JSON-объект, без пояснений."})
            log_step(step, "parse_error", {"error": str(e)})
            continue

        thought = parsed.get("thought", "")
        action = parsed.get("action", "")
        # некоторые LLM отдают camelCase-вариант — принимаем оба написания
        args = parsed.get("action_input") or parsed.get("actionInput") or {}

        log_step(step, "assistant_parsed",
                 {"thought": thought, "action": action, "action_input": args})
        append_transcript(f"**мысль:** {thought}\n**действие:** `{action}` `{args}`")

        if action == "finish":
            final_summary = args.get("summary") if isinstance(args, dict) else str(args)
            log_step(step, "finish", {"summary": final_summary})
            append_transcript(f"**ЗАВЕРШЕНИЕ:** {final_summary}")
            break

        observation = _exec_tool(action, args, registry)
        obs_str = json.dumps(observation, ensure_ascii=False)[:4000]
        log_step(step, "tool_result",
                 {"action": action, "observation": observation})
        append_transcript(f"**наблюдение:**\n```json\n{obs_str}\n```")

        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user",
                         "content": f"Наблюдение: {obs_str}\n\nСледующий шаг?"})

    reflection = ""
    if final_summary is not None:
        refl_msg = [
            {"role": "system", "content": REFLECTION_PROMPT},
            {"role": "user",
             "content": f"Итоговая сводка прогона: {final_summary}"},
        ]
        reflection, refl_reasoning, refl_meta = chat(refl_msg, model=model)
        log_step(max_steps + 1, "reflection",
                 {"content": reflection,
                  "reasoning": refl_reasoning,
                  "meta": refl_meta})
        append_transcript(f"\n### Рефлексия\n{reflection}")

    return {"summary": final_summary, "reflection": reflection}