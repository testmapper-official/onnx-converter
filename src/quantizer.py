import numpy as np
import onnx
from onnx import helper, numpy_helper


def _quantize_per_channel(weight: np.ndarray, axis: int):
    w = np.moveaxis(weight.astype(np.float32), axis, 0)
    c = w.shape[0]
    wf = w.reshape(c, -1)

    scales = np.max(np.abs(wf), axis=1) / 127.0
    scales = np.where(scales == 0, 1.0, scales).astype(np.float32)

    q = np.clip(np.round(wf / scales[:, None]), -128, 127).astype(np.int8)
    q = np.moveaxis(q.reshape(w.shape), 0, axis)
    return q, scales


def _remove_graph_input(graph, name: str):
    if not any(i.name == name for i in graph.input):
        return
    keep = [i for i in graph.input if i.name != name]
    del graph.input[:]
    graph.input.extend(keep)


def _strip_initializers_from_inputs(graph):
    """Убирает из graph.input имена, совпадающие с оставшимися initializer'ами.
    Для ir_version >= 4 это не обязательно, но снимает ворнинги ORT
    и разблокирует const folding."""
    init_names = {i.name for i in graph.initializer}
    keep = [i for i in graph.input if i.name not in init_names]
    if len(keep) != len(graph.input):
        del graph.input[:]
        graph.input.extend(keep)


def apply_quantization(model: onnx.ModelProto, targets: list[dict]) -> onnx.ModelProto:
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}

    # Конфликт осей: один и тот же вес используется узлами с разными axis
    # (например, Conv+MatMul через weight sharing) — пропускаем такой вес.
    axes_by_weight = {}
    for t in targets:
        axes_by_weight.setdefault(t["weight_name"], set()).add(t["axis"])

    unique = {}
    for t in targets:
        w = t["weight_name"]
        axes = axes_by_weight[w]
        if len(axes) > 1:
            print(f"[quantizer] пропускаю {w}: конфликт осей {sorted(axes)}")
            continue
        unique.setdefault(w, t)

    first_consumer = {}
    for idx, node in enumerate(graph.node):
        for inp in node.input:
            if inp in unique and inp not in first_consumer:
                first_consumer[inp] = idx

    dq_by_weight = {}
    for w_name, t in unique.items():
        init = inits[w_name]
        weight = numpy_helper.to_array(init)
        axis = t["axis"]

        q, scales = _quantize_per_channel(weight, axis=axis)
        zp = np.zeros(scales.shape, dtype=np.int8)

        q_name, s_name, zp_name = f"{w_name}_q", f"{w_name}_s", f"{w_name}_zp"
        dq_out = f"{w_name}_dq"

        graph.initializer.append(numpy_helper.from_array(q,      name=q_name))
        graph.initializer.append(numpy_helper.from_array(scales, name=s_name))
        graph.initializer.append(numpy_helper.from_array(zp,     name=zp_name))

        dq_by_weight[w_name] = helper.make_node(
            "DequantizeLinear",
            inputs=[q_name, s_name, zp_name],
            outputs=[dq_out],
            name=f"Dequant_{w_name}",
            axis=axis,
        )

        graph.initializer.remove(init)
        _remove_graph_input(graph, w_name)

    new_nodes = []
    inserted = set()
    for idx, node in enumerate(graph.node):
        for w, fi in first_consumer.items():
            if fi == idx and w not in inserted:
                new_nodes.append(dq_by_weight[w])
                inserted.add(w)
        for i in range(len(node.input)):
            inp = node.input[i]
            if inp in dq_by_weight:
                node.input[i] = f"{inp}_dq"
        new_nodes.append(node)

    del graph.node[:]
    graph.node.extend(new_nodes)

    # Убираем уцелевшие initializer'ы из graph.input (батчнормы и т.п.)
    _strip_initializers_from_inputs(graph)
    return model