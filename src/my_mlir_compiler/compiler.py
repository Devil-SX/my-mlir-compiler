from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, prod
from pathlib import Path
from typing import Any
import json

from .config import HardwareConfig
from .ir_types import IsaInstruction, MlirOpRecord, dtype_category, dtype_nbytes
from .mlir_support import ensure_mlir_importable


SUPPORTED_TO_ISA = {
    "Conv": "CONV2D",
    "Relu": "ACT_RELU",
    "Add": "ELEM_ADD",
    "MatMul": "MATMUL",
    "Gemm": "GEMM",
    "Softmax": "SOFTMAX",
    "LayerNormalization": "LAYERNORM",
    "GlobalAveragePool": "GLOBAL_AVG_POOL",
    "AveragePool": "AVG_POOL",
    "MaxPool": "MAX_POOL",
    "BatchNormalization": "BATCHNORM",
    "Reshape": "RESHAPE",
    "Transpose": "TRANSPOSE",
    "Flatten": "FLATTEN",
    "Identity": "MOVE",
    "Mul": "ELEM_MUL",
    "Div": "ELEM_DIV",
    "Sub": "ELEM_SUB",
    "ReduceMean": "REDUCE_MEAN",
    "Erf": "ERF",
    "Sqrt": "SQRT",
    "Pow": "POW",
    "Concat": "CONCAT",
    "Gather": "GATHER",
    "Shape": "SHAPE",
    "Unsqueeze": "UNSQUEEZE",
    "Expand": "EXPAND",
    "Equal": "COMPARE_EQ",
    "Where": "SELECT",
    "Slice": "SLICE",
}


@dataclass
class CompileArtifacts:
    model_path: Path
    mlir_path: Path
    trace_path: Path
    summary_path: Path
    mlir_text: str
    instructions: list[IsaInstruction]
    summary: dict[str, object]


def _shape_from_value_info(value_info) -> tuple[list[int], str]:
    from onnx import TensorProto

    tensor_type = value_info.type.tensor_type
    shape: list[int] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            shape.append(dim.dim_value)
        else:
            shape.append(-1)
    elem_type = TensorProto.DataType.Name(tensor_type.elem_type).lower()
    return shape, elem_type


def _attribute_value(attr) -> object:
    from onnx import helper

    return helper.get_attribute_value(attr)


def _num_elements(shape: list[int]) -> int | None:
    if not shape or any(dim <= 0 for dim in shape):
        return None
    return prod(shape)


def _bytes_for_tensors(shapes: list[list[int]], dtypes: list[str]) -> int:
    total = 0
    for idx, shape in enumerate(shapes):
        elements = _num_elements(shape)
        if elements is None:
            continue
        dtype = dtypes[idx] if idx < len(dtypes) else "f32"
        total += elements * dtype_nbytes(dtype)
    return total


def _normalize_shape(shape: list[int]) -> list[int]:
    return [int(dim) for dim in shape]


def _broadcast_shapes(*shapes: list[int]) -> list[int]:
    valid = [shape for shape in shapes if shape]
    if not valid:
        return [-1]
    max_rank = max(len(shape) for shape in valid)
    result: list[int] = []
    for axis in range(max_rank):
        dims: list[int] = []
        for shape in valid:
            offset = len(shape) - max_rank + axis
            dims.append(shape[offset] if offset >= 0 else 1)
        known = [dim for dim in dims if dim > 0 and dim != 1]
        if len(set(known)) > 1:
            return [-1]
        if known:
            result.append(known[0])
        elif any(dim < 0 for dim in dims):
            result.append(-1)
        else:
            result.append(1)
    return result


def _resolve_reshape_shape(data_shape: list[int], target: list[int]) -> list[int]:
    if not target:
        return [-1]
    result = list(target)
    known_product = 1
    unknown_index = None
    for idx, dim in enumerate(result):
        if dim == 0:
            if idx < len(data_shape):
                result[idx] = data_shape[idx]
            else:
                result[idx] = -1
        if result[idx] == -1:
            if unknown_index is not None:
                return _normalize_shape(result)
            unknown_index = idx
        elif result[idx] > 0:
            known_product *= result[idx]
    input_elements = _num_elements(data_shape)
    if input_elements is not None and unknown_index is not None and known_product > 0:
        result[unknown_index] = input_elements // known_product
    return _normalize_shape(result)


def _conv_output_shape(input_shape: list[int], weight_shape: list[int], attrs: dict[str, object]) -> list[int]:
    if len(input_shape) < 4 or len(weight_shape) < 4:
        return [-1]
    n = input_shape[0]
    cout = weight_shape[0]
    spatial_in = input_shape[2:]
    kernel = list(attrs.get("kernel_shape", weight_shape[2:]))
    strides = list(attrs.get("strides", [1] * len(kernel)))
    dilations = list(attrs.get("dilations", [1] * len(kernel)))
    pads = list(attrs.get("pads", [0] * (2 * len(kernel))))
    out_spatial: list[int] = []
    for i, in_dim in enumerate(spatial_in):
        if in_dim <= 0 or kernel[i] <= 0:
            out_spatial.append(-1)
            continue
        pad_before = pads[i] if i < len(pads) else 0
        pad_after = pads[i + len(kernel)] if i + len(kernel) < len(pads) else pad_before
        effective_kernel = dilations[i] * (kernel[i] - 1) + 1
        out_dim = ((in_dim + pad_before + pad_after - effective_kernel) // strides[i]) + 1
        out_spatial.append(out_dim)
    return [n, cout, *out_spatial]


def _pool_output_shape(input_shape: list[int], attrs: dict[str, object]) -> list[int]:
    if len(input_shape) < 4:
        return [-1]
    kernel = list(attrs.get("kernel_shape", [1, 1]))
    strides = list(attrs.get("strides", [1] * len(kernel)))
    pads = list(attrs.get("pads", [0] * (2 * len(kernel))))
    out_spatial: list[int] = []
    for i, in_dim in enumerate(input_shape[2:]):
        if i >= len(kernel) or in_dim <= 0 or kernel[i] <= 0:
            out_spatial.append(-1)
            continue
        pad_before = pads[i] if i < len(pads) else 0
        pad_after = pads[i + len(kernel)] if i + len(kernel) < len(pads) else pad_before
        out_spatial.append(((in_dim + pad_before + pad_after - kernel[i]) // strides[i]) + 1)
    return [input_shape[0], input_shape[1], *out_spatial]


def _matmul_output_shape(a: list[int], b: list[int]) -> list[int]:
    if len(a) < 2 or len(b) < 2:
        return [-1]
    batch = _broadcast_shapes(a[:-2], b[:-2])
    m = a[-2]
    n = b[-1]
    return [*batch, m, n]


def _flatten_shape(input_shape: list[int], axis: int) -> list[int]:
    rank = len(input_shape)
    axis = axis if axis >= 0 else rank + axis
    left = _num_elements(input_shape[:axis]) if axis > 0 else 1
    right = _num_elements(input_shape[axis:]) if axis < rank else 1
    return [left if left is not None else -1, right if right is not None else -1]


def _reduce_shape(input_shape: list[int], attrs: dict[str, object]) -> list[int]:
    axes = attrs.get("axes")
    keepdims = int(attrs.get("keepdims", 1))
    if axes is None:
        axes = list(range(len(input_shape)))
    axes = {axis if axis >= 0 else len(input_shape) + axis for axis in axes}
    result: list[int] = []
    for idx, dim in enumerate(input_shape):
        if idx in axes:
            if keepdims:
                result.append(1)
        else:
            result.append(dim)
    return result or [1]


def _slice_shape(input_shape: list[int], attrs: dict[str, object], constants: dict[str, Any], node_inputs: list[str]) -> list[int]:
    if not input_shape:
        return [-1]
    starts = constants.get(node_inputs[1]) if len(node_inputs) > 1 else None
    ends = constants.get(node_inputs[2]) if len(node_inputs) > 2 else None
    axes = constants.get(node_inputs[3]) if len(node_inputs) > 3 else None
    steps = constants.get(node_inputs[4]) if len(node_inputs) > 4 else None
    if starts is None or ends is None:
        return [-1]
    starts = starts.tolist()
    ends = ends.tolist()
    axes = axes.tolist() if axes is not None else list(range(len(starts)))
    steps = steps.tolist() if steps is not None else [1] * len(starts)
    result = list(input_shape)
    for start, end, axis, step in zip(starts, ends, axes, steps):
        dim = input_shape[axis]
        if dim <= 0 or step == 0:
            result[axis] = -1
            continue
        lo = start if start >= 0 else dim + start
        hi = end if end >= 0 else dim + end
        lo = max(0, min(lo, dim))
        hi = max(0, min(hi, dim))
        result[axis] = max(0, ceil((hi - lo) / step))
    return result


def _value_info_map(model) -> dict[str, tuple[list[int], str]]:
    from onnx import TensorProto

    mapping: dict[str, tuple[list[int], str]] = {}
    for value in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        mapping[value.name] = _shape_from_value_info(value)
    for initializer in model.graph.initializer:
        mapping[initializer.name] = (
            list(initializer.dims),
            TensorProto.DataType.Name(initializer.data_type).lower(),
        )
    return mapping


def _specialize_graph_inputs(model) -> None:
    for value in model.graph.input:
        tensor_type = value.type.tensor_type
        dims = tensor_type.shape.dim
        rank = len(dims)
        current = []
        for dim in dims:
            current.append(dim.dim_value if dim.HasField("dim_value") else -1)

        if rank == 4:
            defaults = [1, current[1] if len(current) > 1 and current[1] > 0 else 3, 224, 224]
        elif rank == 2:
            defaults = [1, current[1] if len(current) > 1 and current[1] > 0 else 1]
        else:
            defaults = [1] * rank

        for idx, dim in enumerate(dims):
            if not dim.HasField("dim_value"):
                dim.dim_value = defaults[idx]
                if dim.HasField("dim_param"):
                    dim.ClearField("dim_param")


def _safe_shape(mapping: dict[str, tuple[list[int], str]], name: str) -> list[int]:
    return list(mapping.get(name, ([-1], "f32"))[0])


def _safe_dtype(mapping: dict[str, tuple[list[int], str]], name: str) -> str:
    return mapping.get(name, ([-1], "f32"))[1]


def _collect_constants(model) -> dict[str, Any]:
    from onnx import numpy_helper

    constants: dict[str, Any] = {}
    for initializer in model.graph.initializer:
        constants[initializer.name] = numpy_helper.to_array(initializer)
    for node in model.graph.node:
        if node.op_type != "Constant" or not node.output:
            continue
        for attr in node.attribute:
            if attr.name == "value":
                constants[node.output[0]] = numpy_helper.to_array(_attribute_value(attr))
                break
    return constants


def _infer_output_metadata(
    node,
    input_shapes: list[list[int]],
    input_dtypes: list[str],
    attributes: dict[str, object],
    constants: dict[str, Any],
    output_count: int,
) -> tuple[list[list[int]], list[str], dict[str, Any]]:
    op = node.op_type
    output_shapes = [list(shape) for shape in input_shapes[:output_count]] or [[-1] for _ in range(output_count)]
    output_dtypes = [input_dtypes[0] if input_dtypes else "f32" for _ in range(output_count)]
    produced_constants: dict[str, Any] = {}

    if op == "Shape" and input_shapes:
        output_shapes = [[len(input_shapes[0])]]
        output_dtypes = ["i64"]
        produced_constants[node.output[0]] = __import__("numpy").array(input_shapes[0], dtype="int64")
    elif op == "Gather" and len(input_shapes) >= 2:
        axis = int(attributes.get("axis", 0))
        data_shape = input_shapes[0]
        indices_shape = input_shapes[1]
        axis = axis if axis >= 0 else len(data_shape) + axis
        if 0 <= axis < len(data_shape):
            output_shapes = [data_shape[:axis] + indices_shape + data_shape[axis + 1:]]
        output_dtypes = [input_dtypes[0] if input_dtypes else "f32"]
        if len(node.input) >= 2 and node.input[0] in constants and node.input[1] in constants:
            import numpy as np

            produced_constants[node.output[0]] = np.take(
                np.asarray(constants[node.input[0]]),
                np.asarray(constants[node.input[1]]),
                axis=axis,
            )
    elif op == "Unsqueeze" and input_shapes:
        axes = attributes.get("axes")
        if axes is None and len(node.input) > 1 and node.input[1] in constants:
            axes = constants[node.input[1]].tolist()
        axes = sorted(int(axis) for axis in (axes or []))
        shape = list(input_shapes[0])
        for axis in axes:
            shape.insert(axis, 1)
        output_shapes = [shape]
    elif op == "Concat" and input_shapes:
        axis = int(attributes.get("axis", 0))
        base = list(input_shapes[0])
        if base:
            axis = axis if axis >= 0 else len(base) + axis
            if 0 <= axis < len(base):
                dim_sum = 0
                for shape in input_shapes:
                    if axis >= len(shape) or shape[axis] <= 0:
                        dim_sum = -1
                        break
                    dim_sum += shape[axis]
                base[axis] = dim_sum
            output_shapes = [base]
        if all(inp in constants for inp in node.input):
            produced_constants[node.output[0]] = __import__("numpy").concatenate(
                [constants[inp] for inp in node.input],
                axis=int(attributes.get("axis", 0)),
            )
    elif op == "Reshape" and input_shapes:
        target = None
        if len(node.input) > 1 and node.input[1] in constants:
            target = [int(x) for x in constants[node.input[1]].tolist()]
        output_shapes = [_resolve_reshape_shape(input_shapes[0], target or [-1])]
    elif op == "Transpose" and input_shapes:
        perm = list(attributes.get("perm", reversed(range(len(input_shapes[0])))))
        if len(input_shapes[0]) == len(perm):
            output_shapes = [[input_shapes[0][idx] for idx in perm]]
        else:
            output_shapes = [[-1] * len(perm)]
    elif op == "Flatten" and input_shapes:
        output_shapes = [_flatten_shape(input_shapes[0], int(attributes.get("axis", 1)))]
    elif op == "ReduceMean" and input_shapes:
        output_shapes = [_reduce_shape(input_shapes[0], attributes)]
    elif op in {"Add", "Mul", "Sub", "Div", "Pow", "Equal", "Where"} and input_shapes:
        output_shapes = [_broadcast_shapes(*input_shapes)]
        if op == "Equal":
            output_dtypes = ["bool"]
    elif op == "Expand" and input_shapes:
        if len(node.input) > 1 and node.input[1] in constants:
            output_shapes = [[int(x) for x in constants[node.input[1]].tolist()]]
        else:
            output_shapes = [input_shapes[0]]
    elif op == "MatMul" and len(input_shapes) >= 2:
        output_shapes = [_matmul_output_shape(input_shapes[0], input_shapes[1])]
    elif op == "Gemm" and len(input_shapes) >= 2:
        a = input_shapes[0]
        b = input_shapes[1]
        if len(a) >= 2 and len(b) >= 2:
            output_shapes = [[a[0], b[1]]]
    elif op == "Conv":
        weight_shape = input_shapes[1] if len(input_shapes) > 1 else []
        output_shapes = [_conv_output_shape(input_shapes[0], weight_shape, attributes)]
    elif op in {"AveragePool", "MaxPool"} and input_shapes:
        output_shapes = [_pool_output_shape(input_shapes[0], attributes)]
    elif op == "GlobalAveragePool" and input_shapes:
        output_shapes = [[input_shapes[0][0], input_shapes[0][1], 1, 1]]
    elif op in {"Relu", "BatchNormalization", "LayerNormalization", "Softmax", "Identity", "Erf", "Sqrt"} and input_shapes:
        output_shapes = [input_shapes[0]]
    elif op == "Slice" and input_shapes:
        output_shapes = [_slice_shape(input_shapes[0], attributes, constants, list(node.input))]

    return [list(shape) for shape in output_shapes], output_dtypes, produced_constants


def _conv_macs(input_shape: list[int], output_shape: list[int], attrs: dict[str, object]) -> int:
    kernel = attrs.get("kernel_shape")
    if not isinstance(kernel, (list, tuple)) or len(input_shape) < 4 or len(output_shape) < 4:
        return 0
    batch = input_shape[0]
    cin = input_shape[1]
    cout = output_shape[1]
    hout = output_shape[2]
    wout = output_shape[3]
    kh, kw = int(kernel[0]), int(kernel[1])
    if min(batch, cin, cout, hout, wout, kh, kw) <= 0:
        return 0
    return int(batch) * int(cin) * int(cout) * int(hout) * int(wout) * kh * kw


def _matmul_macs(input_shapes: list[list[int]]) -> int:
    if len(input_shapes) < 2 or not input_shapes[0] or not input_shapes[1]:
        return 0
    a = input_shapes[0]
    b = input_shapes[1]
    if len(a) < 2 or len(b) < 2:
        return 0
    batch = prod(dim for dim in a[:-2] if dim > 0) if a[:-2] else 1
    if any(dim <= 0 for dim in a[:-2]):
        return 0
    m, k, n = a[-2], a[-1], b[-1]
    if min(m, k, n) <= 0:
        return 0
    return batch * m * k * n


def _elementwise_macs(output_shapes: list[list[int]]) -> int:
    return sum(elements for shape in output_shapes if (elements := _num_elements(shape)) is not None)


def _instruction_category(op_type: str) -> str:
    if op_type == "Conv":
        return "compute.conv"
    if op_type in {"MatMul", "Gemm"}:
        return "compute.matmul"
    if op_type in {
        "Relu",
        "Add",
        "Mul",
        "Div",
        "Sub",
        "Softmax",
        "LayerNormalization",
        "BatchNormalization",
        "Erf",
        "Sqrt",
        "Pow",
        "ReduceMean",
        "Where",
        "Equal",
    }:
        return "compute.elementwise"
    return "dataflow"


def _throughput_factor(op_type: str, config: HardwareConfig) -> float:
    """Return the effective throughput scaling factor for an op type.

    A factor of 1.0 means the hardware runs at peak MACs/cycle.
    Values > 1.0 mean the op is cheaper than a MAC (e.g. ReLU is a comparison).
    Values < 1.0 mean the op requires more cycles per element (e.g. Softmax
    needs exp/div which are multi-cycle on most NPUs).
    """
    mapping = {
        "Conv": config.throughput_conv,
        "MatMul": config.throughput_matmul,
        "Gemm": config.throughput_matmul,
        "Relu": config.throughput_relu,
        "Add": config.throughput_elementwise,
        "Mul": config.throughput_elementwise,
        "Div": config.throughput_elementwise,
        "Sub": config.throughput_elementwise,
        "Where": config.throughput_elementwise,
        "Equal": config.throughput_elementwise,
        "Softmax": config.throughput_softmax,
        "LayerNormalization": config.throughput_layernorm,
        "BatchNormalization": config.throughput_batchnorm,
        "Erf": config.throughput_transcendental,
        "Sqrt": config.throughput_transcendental,
        "Pow": config.throughput_transcendental,
        "ReduceMean": config.throughput_reduce,
        "GlobalAveragePool": config.throughput_pool,
        "AveragePool": config.throughput_pool,
        "MaxPool": config.throughput_pool,
    }
    return mapping.get(op_type, 1.0)


def _block_name(node_name: str) -> str:
    parts = [part for part in node_name.split("/") if part]
    if not parts:
        return node_name
    return "/".join(parts[: min(3, len(parts))])


def _compute_reuse_hit_rate(
    *,
    bytes_read: int,
    bytes_written: int,
    macs: int,
    category: str,
    config: HardwareConfig,
    attributes: dict[str, Any],
) -> tuple[float, float, float]:
    """Analytically compute SRAM hit rate based on data reuse patterns.

    Returns (cache_hit_rate, data_reuse_factor, arithmetic_intensity).

    Data reuse factor = (total_bytes_touched_without_reuse) / (actual_dram_traffic).
    A higher factor means more data stays in SRAM and is reused.

    Arithmetic intensity = MACs / bytes_moved (ops/byte), used for roofline analysis.
    """
    working_set = bytes_read + bytes_written

    # For DMA ops, no reuse — data is explicitly moved.
    kind = attributes.get("kind", "")
    if kind in ("tile_prefetch", "tile_commit"):
        return 0.0, 1.0, 0.0

    # For tiled compute ops, compute reuse from tile geometry.
    tile_shape = attributes.get("tile_shape")
    if tile_shape and category == "compute.conv" and len(tile_shape) == 5:
        # tile_shape = [spatial, cout, cin, kh, kw]
        spatial, cout, cin, kh, kw = tile_shape
        tile_indices = attributes.get("tile_indices", {})

        # Use actual byte size from working set to infer element size,
        # rather than hardcoding FP32. This gives correct results for
        # INT8/FP16 quantized models.
        total_elements = max(1, spatial * cin * kh * kw + cout * cin * kh * kw + spatial * cout)
        elem_bytes = max(1, (bytes_read + bytes_written) // total_elements) if total_elements > 0 else 4

        input_tile_bytes = spatial * cin * kh * kw * elem_bytes
        weight_tile_bytes = cout * cin * kh * kw * elem_bytes
        output_tile_bytes = spatial * cout * elem_bytes

        # The tile fits in SRAM? If so, high hit rate.
        total_tile = input_tile_bytes + weight_tile_bytes + output_tile_bytes
        fits_in_sram = total_tile <= config.sram_capacity_bytes

        if fits_in_sram:
            # When tiles fit, most reads come from SRAM after initial load.
            # Input reuse across cout tiles, weight reuse across spatial tiles.
            # Estimate: only the first load of each tile is a DRAM miss.
            # Subsequent accesses hit SRAM.
            reuse_factor = max(1.0, (cin * kh * kw) / max(1, min(spatial, cout)))
            hit_rate = min(0.98, 1.0 - (1.0 / max(1.0, reuse_factor)))
        else:
            # Tile doesn't fit — poor reuse, thrashing.
            overflow_ratio = total_tile / config.sram_capacity_bytes
            hit_rate = max(0.1, 0.7 / overflow_ratio)
            reuse_factor = max(1.0, 1.0 / overflow_ratio)

        ai = macs / max(1, bytes_read + bytes_written)
        return hit_rate, reuse_factor, ai

    if tile_shape and category == "compute.matmul":
        if len(tile_shape) >= 3:
            m, n, k = tile_shape[:3]
        else:
            m = n = k = 1

        total_elements = max(1, m * k + k * n + m * n)
        elem_bytes = max(1, (bytes_read + bytes_written) // total_elements) if total_elements > 0 else 4

        tile_a = m * k * elem_bytes
        tile_b = k * n * elem_bytes
        tile_c = m * n * elem_bytes
        total_tile = tile_a + tile_b + tile_c
        fits_in_sram = total_tile <= config.sram_capacity_bytes

        if fits_in_sram:
            reuse_factor = max(1.0, k / max(1, min(m, n)))
            hit_rate = min(0.98, 1.0 - (1.0 / max(1.0, reuse_factor)))
        else:
            overflow_ratio = total_tile / config.sram_capacity_bytes
            hit_rate = max(0.1, 0.7 / overflow_ratio)
            reuse_factor = 1.0

        ai = macs / max(1, bytes_read + bytes_written)
        return hit_rate, reuse_factor, ai

    # For non-tiled ops, use working-set-based heuristic (original behavior)
    # but with more realistic capacity modeling.
    base_rate = config.sram_hit_rate_compute if category.startswith("compute") else config.sram_hit_rate_dataflow

    if working_set == 0:
        return base_rate, 1.0, 0.0

    # Multi-tier capacity penalty: gradual degradation as working set grows.
    fraction = working_set / max(config.sram_capacity_bytes, 1)
    if fraction <= 0.25:
        # Small working set: excellent locality
        hit_rate = min(0.99, base_rate)
    elif fraction <= 0.75:
        # Medium: linear degradation
        hit_rate = base_rate - (fraction - 0.25) * 0.6
    elif fraction <= 1.0:
        # Near capacity: steep drop
        hit_rate = max(0.15, base_rate - 0.3 - (fraction - 0.75) * 1.2)
    else:
        # Exceeds SRAM: very poor, only cache-line-level temporal reuse
        hit_rate = max(0.05, 0.15 / fraction)

    hit_rate = max(0.0, min(1.0, hit_rate))
    ai = macs / max(1, working_set) if macs else 0.0
    reuse_factor = 1.0 / max(0.01, 1.0 - hit_rate) if hit_rate < 1.0 else 100.0

    return hit_rate, reuse_factor, ai


def _dtype_multipliers(
    input_dtypes: list[str], config: HardwareConfig
) -> tuple[float, float]:
    """Return (throughput_multiplier, energy_per_mac_pj) based on operand dtypes.

    The compute precision is determined by the narrowest input dtype,
    reflecting how real hardware selects the ALU datapath width.
    """
    energy_map = {
        "int8": (config.quant_throughput_int8, config.energy_mac_int8_pj),
        "fp16": (config.quant_throughput_fp16, config.energy_mac_fp16_pj),
        "bf16": (config.quant_throughput_bf16, config.energy_mac_bf16_pj),
        "fp32": (config.quant_throughput_fp32, config.energy_mac_fp32_pj),
        "fp64": (config.quant_throughput_fp64, config.energy_mac_fp32_pj * 2.0),
    }
    if not input_dtypes:
        return 1.0, config.energy_mac_fp32_pj

    # Use narrowest dtype (smallest nbytes) — that's the compute precision.
    narrowest = min(input_dtypes, key=lambda dt: dtype_nbytes(dt))
    cat = dtype_category(narrowest)
    return energy_map.get(cat, (1.0, config.energy_mac_fp32_pj))


def _make_instruction(
    *,
    opcode: str,
    node_name: str,
    source_op_type: str,
    block_name: str,
    inputs: list[str],
    outputs: list[str],
    input_shapes: list[list[int]],
    output_shapes: list[list[int]],
    input_dtypes: list[str],
    output_dtypes: list[str],
    bytes_read: int,
    bytes_written: int,
    macs: int,
    category: str,
    config: HardwareConfig,
    attributes: dict[str, Any] | None = None,
) -> IsaInstruction:
    peak_macs_per_cycle = config.compute_lanes * config.lane_width_macs

    # Apply operator-specific throughput scaling.
    tp_factor = _throughput_factor(source_op_type, config)

    # Apply quantization throughput multiplier based on operand precision.
    # INT8 ops get 4x throughput, FP16/BF16 get 2x, FP32 is baseline.
    quant_mult, _ = _dtype_multipliers(input_dtypes, config)
    effective_peak = peak_macs_per_cycle * tp_factor * quant_mult
    compute_cycles = ceil(macs / effective_peak) if macs and effective_peak > 0 else 0
    lane_utilization = 0.0
    if compute_cycles > 0:
        lane_utilization = min(1.0, macs / (compute_cycles * peak_macs_per_cycle))

    attrs = attributes or {}

    # Analytical data reuse model replaces the old heuristic hit rate.
    cache_hit_rate, data_reuse_factor, arithmetic_intensity = _compute_reuse_hit_rate(
        bytes_read=bytes_read,
        bytes_written=bytes_written,
        macs=macs,
        category=category,
        config=config,
        attributes=attrs,
    )

    if opcode == "DMA_LOAD":
        dram_bytes_read = bytes_read
        dram_bytes_written = 0
        sram_bytes_read = 0
        sram_bytes_written = bytes_written
    elif opcode == "DMA_STORE":
        dram_bytes_read = 0
        dram_bytes_written = bytes_written
        sram_bytes_read = bytes_read
        sram_bytes_written = 0
    elif category.startswith("compute"):
        sram_bytes_read = int(bytes_read * cache_hit_rate)
        dram_bytes_read = bytes_read - sram_bytes_read
        sram_bytes_written = bytes_written
        dram_bytes_written = 0
    else:
        sram_bytes_read = min(bytes_read, max(config.cache_line_bytes, int(bytes_read * cache_hit_rate)))
        dram_bytes_read = max(0, bytes_read - sram_bytes_read)
        sram_bytes_written = min(bytes_written, max(config.cache_line_bytes, int(bytes_written * cache_hit_rate)))
        dram_bytes_written = max(0, bytes_written - sram_bytes_written)

    dram_read_cycles = 0
    if dram_bytes_read:
        dram_read_cycles = config.dma_setup_cycles + ceil(dram_bytes_read / config.dram_bandwidth_bytes_per_cycle)
    dram_write_cycles = 0
    if dram_bytes_written:
        dram_write_cycles = config.dma_setup_cycles + ceil(dram_bytes_written / config.dram_bandwidth_bytes_per_cycle)
    sram_cycles = 0
    if sram_bytes_read or sram_bytes_written:
        sram_cycles = ceil((sram_bytes_read + sram_bytes_written) / config.sram_bandwidth_bytes_per_cycle)
    memory_cycles = dram_read_cycles + dram_write_cycles + sram_cycles
    latency_cycles = config.dispatch_cycles + memory_cycles + compute_cycles

    # --- Energy estimation (pJ) ---
    # Select per-MAC energy based on operand dtype precision.
    _, mac_energy = _dtype_multipliers(input_dtypes, config)
    energy_compute_pj = macs * mac_energy
    energy_sram_pj = (
        sram_bytes_read * config.energy_sram_read_pj_per_byte
        + sram_bytes_written * config.energy_sram_write_pj_per_byte
    )
    energy_dram_pj = (
        dram_bytes_read * config.energy_dram_read_pj_per_byte
        + dram_bytes_written * config.energy_dram_write_pj_per_byte
    )
    energy_total_pj = energy_compute_pj + energy_sram_pj + energy_dram_pj + config.energy_dispatch_pj

    return IsaInstruction(
        opcode=opcode,
        node_name=node_name,
        source_op_type=source_op_type,
        block_name=block_name,
        inputs=inputs,
        outputs=outputs,
        input_shapes=input_shapes,
        output_shapes=output_shapes,
        input_dtypes=input_dtypes,
        output_dtypes=output_dtypes,
        bytes_read=bytes_read,
        bytes_written=bytes_written,
        macs=macs,
        latency_cycles=latency_cycles,
        category=category,
        compute_cycles=compute_cycles,
        memory_cycles=memory_cycles,
        dram_read_cycles=dram_read_cycles,
        dram_write_cycles=dram_write_cycles,
        sram_bytes_read=sram_bytes_read,
        sram_bytes_written=sram_bytes_written,
        dram_bytes_read=dram_bytes_read,
        dram_bytes_written=dram_bytes_written,
        cache_hit_rate=cache_hit_rate,
        lane_utilization=lane_utilization,
        throughput_factor=tp_factor,
        data_reuse_factor=data_reuse_factor,
        arithmetic_intensity=arithmetic_intensity,
        energy_compute_pj=energy_compute_pj,
        energy_sram_pj=energy_sram_pj,
        energy_dram_pj=energy_dram_pj,
        energy_total_pj=energy_total_pj,
        attributes=attrs,
    )


def _estimate_tiled_cycles(
    instructions: list[IsaInstruction],
    double_buffer: bool,
    config: HardwareConfig,
) -> int:
    """Estimate total cycles for a tiled instruction sequence.

    Without double-buffering: sum of all instruction latencies (serial).

    With double-buffering: DMA and compute overlap. For each group of
    (DMA_LOAD, COMPUTE, DMA_STORE), the steady-state throughput is
    determined by max(dma_time, compute_time) rather than their sum.

    This models how real hardware with two SRAM buffers (A and B) can
    load the next tile into buffer B while computing the current tile
    from buffer A, then swap.
    """
    if not instructions:
        return 0

    if not double_buffer:
        return sum(inst.latency_cycles for inst in instructions)

    # Group instructions into tile triplets: (DMA_LOAD, COMPUTE, DMA_STORE).
    # Each triplet represents one tile iteration.
    groups: list[list[IsaInstruction]] = []
    current_group: list[IsaInstruction] = []
    for inst in instructions:
        current_group.append(inst)
        if inst.opcode == "DMA_STORE" or inst.attributes.get("kind") == "tile_commit":
            groups.append(current_group)
            current_group = []
    if current_group:
        groups.append(current_group)

    if len(groups) <= 1:
        # Single tile: no overlap opportunity.
        return sum(inst.latency_cycles for inst in instructions)

    # For each group, split into DMA and compute phases.
    dma_times: list[int] = []
    compute_times: list[int] = []
    for group in groups:
        dma = sum(inst.latency_cycles for inst in group if inst.opcode in ("DMA_LOAD", "DMA_STORE"))
        comp = sum(inst.latency_cycles for inst in group if inst.opcode not in ("DMA_LOAD", "DMA_STORE"))
        dma_times.append(dma)
        compute_times.append(comp)

    # Double-buffering schedule:
    # Cycle 0: DMA_LOAD(tile_0) — prologue, no overlap yet
    # Cycle 1..N-1: max(DMA(tile_i), Compute(tile_i-1)) — steady state
    # Cycle N: Compute(tile_N-1) + DMA_STORE(tile_N-1) — epilogue
    #
    # Prologue: first tile's DMA_LOAD
    prologue = 0
    first_load = [inst for inst in groups[0] if inst.opcode == "DMA_LOAD"]
    prologue = sum(inst.latency_cycles for inst in first_load)

    # Steady state: for tiles 1..N-1, each takes max(dma, prev_compute)
    steady_state = 0
    for i in range(1, len(groups)):
        steady_state += max(dma_times[i], compute_times[i - 1])

    # Epilogue: last tile's compute + store
    last_compute = compute_times[-1]
    last_store = 0
    last_stores = [inst for inst in groups[-1] if inst.opcode == "DMA_STORE"]
    last_store = sum(inst.latency_cycles for inst in last_stores)
    epilogue = last_compute + last_store

    # Add dispatch overhead (not overlapped).
    dispatch_total = sum(
        config.dispatch_cycles for inst in instructions
        if inst.opcode not in ("DMA_LOAD", "DMA_STORE")
    )

    total = prologue + steady_state + epilogue
    return max(1, total)


def _finalize_micro_ops(instructions: list[IsaInstruction]) -> list[IsaInstruction]:
    total = len(instructions)
    for index, instruction in enumerate(instructions):
        instruction.micro_op_index = index
        instruction.micro_op_count = total
    return instructions


def _enumerate_search_space(candidates: list[dict[str, Any]], config: HardwareConfig) -> list[dict[str, Any]]:
    if len(candidates) <= config.max_search_candidates:
        return candidates
    return candidates[: config.max_search_candidates]


def _emit_default_micro_ops(op: MlirOpRecord, config: HardwareConfig) -> tuple[list[IsaInstruction], dict[str, Any]]:
    opcode = SUPPORTED_TO_ISA.get(op.op_type, "GENERIC")
    category = _instruction_category(op.op_type)
    bytes_read = _bytes_for_tensors(op.input_shapes, op.input_dtypes)
    bytes_written = _bytes_for_tensors(op.output_shapes, op.output_dtypes)
    if op.op_type == "Conv":
        macs = _conv_macs(op.input_shapes[0] if op.input_shapes else [], op.output_shapes[0] if op.output_shapes else [], op.attributes)
    elif op.op_type in {"MatMul", "Gemm"}:
        macs = _matmul_macs(op.input_shapes)
    else:
        macs = _elementwise_macs(op.output_shapes) if category.startswith("compute") else 0
    instructions = [
        _make_instruction(
            opcode=opcode,
            node_name=op.name,
            source_op_type=op.op_type,
            block_name=_block_name(op.name),
            inputs=op.inputs,
            outputs=op.outputs,
            input_shapes=op.input_shapes,
            output_shapes=op.output_shapes,
            input_dtypes=op.input_dtypes,
            output_dtypes=op.output_dtypes,
            bytes_read=bytes_read,
            bytes_written=bytes_written,
            macs=macs,
            category=category,
            config=config,
            attributes={"schedule": "fallback"},
        )
    ]
    return _finalize_micro_ops(instructions), {"strategy": "fallback"}


def _lower_matmul_family(op: MlirOpRecord, config: HardwareConfig) -> tuple[list[IsaInstruction], dict[str, Any]]:
    if len(op.input_shapes) < 2 or len(op.output_shapes) < 1:
        return _emit_default_micro_ops(op, config)
    a_shape = op.input_shapes[0]
    b_shape = op.input_shapes[1]
    out_shape = op.output_shapes[0]
    if len(a_shape) < 2 or len(b_shape) < 2 or len(out_shape) < 2:
        return _emit_default_micro_ops(op, config)
    if any(dim <= 0 for dim in [a_shape[-2], a_shape[-1], b_shape[-1], out_shape[-2], out_shape[-1]]):
        return _emit_default_micro_ops(op, config)

    batch = prod(dim for dim in out_shape[:-2]) if out_shape[:-2] else 1
    m_total = out_shape[-2]
    n_total = out_shape[-1]
    k_total = a_shape[-1]
    dtype_a = op.input_dtypes[0] if op.input_dtypes else "f32"
    dtype_b = op.input_dtypes[1] if len(op.input_dtypes) > 1 else dtype_a
    dtype_out = op.output_dtypes[0] if op.output_dtypes else dtype_a
    a_bytes = dtype_nbytes(dtype_a)
    b_bytes = dtype_nbytes(dtype_b)
    out_bytes = dtype_nbytes(dtype_out)
    block_name = _block_name(op.name)

    candidates: list[dict[str, Any]] = []
    for tile_m in config.tile_m_candidates:
        for tile_n in config.tile_n_candidates:
            for tile_k in config.tile_k_candidates:
                for loop_order in config.loop_orders:
                    for double_buffer in ((False, True) if config.enable_double_buffer_search else (False,)):
                        candidates.append(
                            {
                                "tile_m": tile_m,
                                "tile_n": tile_n,
                                "tile_k": tile_k,
                                "loop_order": loop_order,
                                "double_buffer": double_buffer,
                            }
                        )
    best_score: int | None = None
    best_instructions: list[IsaInstruction] | None = None
    best_schedule: dict[str, Any] | None = None

    for candidate in _enumerate_search_space(candidates, config):
        tile_m = min(candidate["tile_m"], m_total)
        tile_n = min(candidate["tile_n"], n_total)
        tile_k = min(candidate["tile_k"], k_total)
        if min(tile_m, tile_n, tile_k) <= 0:
            continue
        tile_output_bytes = tile_m * tile_n * out_bytes
        # Keep tiles lightweight and searchable within SRAM budget.
        if (
            tile_m * tile_k * a_bytes
            + tile_k * tile_n * b_bytes
            + tile_output_bytes * (2 if candidate["double_buffer"] else 1)
        ) > config.sram_capacity_bytes:
            continue

        instructions = []
        tiles_m = ceil(m_total / tile_m)
        tiles_n = ceil(n_total / tile_n)
        tiles_k = ceil(k_total / tile_k)
        for batch_idx in range(batch):
            for m_idx in range(tiles_m):
                m_size = min(tile_m, m_total - m_idx * tile_m)
                for n_idx in range(tiles_n):
                    n_size = min(tile_n, n_total - n_idx * tile_n)
                    for k_idx in range(tiles_k):
                        k_size = min(tile_k, k_total - k_idx * tile_k)
                        if min(m_size, n_size, k_size) <= 0:
                            continue
                        attrs = {
                            **candidate,
                            "batch_index": batch_idx,
                            "tile_indices": {"m": m_idx, "n": n_idx, "k": k_idx},
                            "tile_shape": [m_size, n_size, k_size],
                        }
                        tile_a_bytes = m_size * k_size * a_bytes
                        tile_b_bytes = k_size * n_size * b_bytes
                        current_output_bytes = m_size * n_size * out_bytes
                        if k_idx == 0:
                            instructions.append(
                                _make_instruction(
                                    opcode="DMA_LOAD",
                                    node_name=op.name,
                                    source_op_type=op.op_type,
                                    block_name=block_name,
                                    inputs=op.inputs[:2],
                                    outputs=[f"{op.outputs[0]}:tile_{batch_idx}_{m_idx}_{n_idx}"],
                                    input_shapes=[[m_size, k_size], [k_size, n_size]],
                                    output_shapes=[[m_size, n_size]],
                                    input_dtypes=[dtype_a, dtype_b],
                                    output_dtypes=[dtype_out],
                                    bytes_read=tile_a_bytes + tile_b_bytes,
                                    bytes_written=tile_a_bytes + tile_b_bytes,
                                    macs=0,
                                    category="dataflow",
                                    config=config,
                                    attributes={**attrs, "kind": "tile_prefetch"},
                                )
                            )
                        instructions.append(
                            _make_instruction(
                                opcode="MATMUL_TILE" if op.op_type == "MatMul" else "GEMM_TILE",
                                node_name=op.name,
                                source_op_type=op.op_type,
                                block_name=block_name,
                                inputs=op.inputs[:2],
                                outputs=op.outputs[:1],
                                input_shapes=[[m_size, k_size], [k_size, n_size]],
                                output_shapes=[[m_size, n_size]],
                                input_dtypes=[dtype_a, dtype_b],
                                output_dtypes=[dtype_out],
                                bytes_read=tile_a_bytes + tile_b_bytes,
                                bytes_written=current_output_bytes,
                                macs=m_size * n_size * k_size,
                                category="compute.matmul",
                                config=config,
                                attributes=attrs,
                            )
                        )
                    instructions.append(
                        _make_instruction(
                            opcode="DMA_STORE",
                            node_name=op.name,
                            source_op_type=op.op_type,
                            block_name=block_name,
                            inputs=op.outputs[:1],
                            outputs=op.outputs[:1],
                            input_shapes=[[m_size, n_size]],
                            output_shapes=[[m_size, n_size]],
                            input_dtypes=[dtype_out],
                            output_dtypes=[dtype_out],
                            bytes_read=m_size * n_size * out_bytes,
                            bytes_written=m_size * n_size * out_bytes,
                            macs=0,
                            category="dataflow",
                            config=config,
                            attributes={
                                **candidate,
                                "batch_index": batch_idx,
                                "tile_indices": {"m": m_idx, "n": n_idx},
                                "kind": "tile_commit",
                            },
                        )
                    )
        total_cycles = _estimate_tiled_cycles(
            instructions, candidate["double_buffer"], config,
        )
        # Loop order affects data locality — better orders reduce cache misses.
        if candidate["loop_order"] == "mnk":
            total_cycles = max(1, int(total_cycles * 0.97))
        elif candidate["loop_order"] == "mkn":
            total_cycles = max(1, int(total_cycles * 0.99))
        else:
            total_cycles = max(1, int(total_cycles * 1.02))
        if best_score is None or total_cycles < best_score:
            best_score = total_cycles
            best_instructions = instructions
            best_schedule = candidate

    if best_instructions is None or best_schedule is None:
        return _emit_default_micro_ops(op, config)
    return _finalize_micro_ops(best_instructions), {"strategy": "tiled_matmul", **best_schedule}


def _lower_conv(op: MlirOpRecord, config: HardwareConfig) -> tuple[list[IsaInstruction], dict[str, Any]]:
    if len(op.input_shapes) < 2 or len(op.output_shapes) < 1:
        return _emit_default_micro_ops(op, config)
    x_shape = op.input_shapes[0]
    w_shape = op.input_shapes[1]
    y_shape = op.output_shapes[0]
    if len(x_shape) < 4 or len(w_shape) < 4 or len(y_shape) < 4:
        return _emit_default_micro_ops(op, config)
    if any(dim <= 0 for dim in [x_shape[0], x_shape[1], w_shape[0], y_shape[2], y_shape[3]]):
        return _emit_default_micro_ops(op, config)

    n_total, cin, _, _ = x_shape
    cout = w_shape[0]
    kh, kw = w_shape[2], w_shape[3]
    hout, wout = y_shape[2], y_shape[3]
    dtype_x = op.input_dtypes[0] if op.input_dtypes else "f32"
    dtype_w = op.input_dtypes[1] if len(op.input_dtypes) > 1 else dtype_x
    dtype_y = op.output_dtypes[0] if op.output_dtypes else dtype_x
    x_bytes = dtype_nbytes(dtype_x)
    w_bytes = dtype_nbytes(dtype_w)
    y_bytes = dtype_nbytes(dtype_y)
    block_name = _block_name(op.name)

    candidates: list[dict[str, Any]] = []
    for spatial_tile in config.conv_spatial_tile_candidates:
        for cout_tile in config.conv_channel_tile_candidates:
            for loop_order in ("nshc", "ncsh"):
                for double_buffer in ((False, True) if config.enable_double_buffer_search else (False,)):
                    candidates.append(
                        {
                            "spatial_tile": spatial_tile,
                            "cout_tile": cout_tile,
                            "loop_order": loop_order,
                            "double_buffer": double_buffer,
                        }
                    )

    best_score: int | None = None
    best_instructions: list[IsaInstruction] | None = None
    best_schedule: dict[str, Any] | None = None
    total_spatial = hout * wout
    for candidate in _enumerate_search_space(candidates, config):
        spatial_tile = min(candidate["spatial_tile"], total_spatial)
        cout_tile = min(candidate["cout_tile"], cout)
        if min(spatial_tile, cout_tile) <= 0:
            continue
        input_tile_bytes = spatial_tile * cin * kh * kw * x_bytes
        weight_tile_bytes = cout_tile * cin * kh * kw * w_bytes
        output_tile_bytes = spatial_tile * cout_tile * y_bytes
        if input_tile_bytes + weight_tile_bytes + output_tile_bytes > config.sram_capacity_bytes:
            continue

        instructions: list[IsaInstruction] = []
        spatial_tiles = ceil(total_spatial / spatial_tile)
        cout_tiles = ceil(cout / cout_tile)
        for n_idx in range(n_total):
            for s_idx in range(spatial_tiles):
                current_spatial = min(spatial_tile, total_spatial - s_idx * spatial_tile)
                for c_idx in range(cout_tiles):
                    current_cout = min(cout_tile, cout - c_idx * cout_tile)
                    attrs = {
                        **candidate,
                        "batch_index": n_idx,
                        "tile_indices": {"spatial": s_idx, "cout": c_idx},
                        "tile_shape": [current_spatial, current_cout, cin, kh, kw],
                    }
                    load_bytes = current_spatial * cin * kh * kw * x_bytes + current_cout * cin * kh * kw * w_bytes
                    instructions.append(
                        _make_instruction(
                            opcode="DMA_LOAD",
                            node_name=op.name,
                            source_op_type=op.op_type,
                            block_name=block_name,
                            inputs=op.inputs[:2],
                            outputs=[f"{op.outputs[0]}:conv_tile_{n_idx}_{s_idx}_{c_idx}"],
                            input_shapes=[[current_spatial, cin, kh, kw], [current_cout, cin, kh, kw]],
                            output_shapes=[[current_spatial, current_cout]],
                            input_dtypes=[dtype_x, dtype_w],
                            output_dtypes=[dtype_y],
                            bytes_read=load_bytes,
                            bytes_written=load_bytes,
                            macs=0,
                            category="dataflow",
                            config=config,
                            attributes={**attrs, "kind": "tile_prefetch"},
                        )
                    )
                    instructions.append(
                        _make_instruction(
                            opcode="CONV_TILE",
                            node_name=op.name,
                            source_op_type=op.op_type,
                            block_name=block_name,
                            inputs=op.inputs[:2],
                            outputs=op.outputs[:1],
                            input_shapes=[[current_spatial, cin, kh, kw], [current_cout, cin, kh, kw]],
                            output_shapes=[[current_spatial, current_cout]],
                            input_dtypes=[dtype_x, dtype_w],
                            output_dtypes=[dtype_y],
                            bytes_read=load_bytes,
                            bytes_written=current_spatial * current_cout * y_bytes,
                            macs=current_spatial * current_cout * cin * kh * kw,
                            category="compute.conv",
                            config=config,
                            attributes=attrs,
                        )
                    )
                    instructions.append(
                        _make_instruction(
                            opcode="DMA_STORE",
                            node_name=op.name,
                            source_op_type=op.op_type,
                            block_name=block_name,
                            inputs=op.outputs[:1],
                            outputs=op.outputs[:1],
                            input_shapes=[[current_spatial, current_cout]],
                            output_shapes=[[current_spatial, current_cout]],
                            input_dtypes=[dtype_y],
                            output_dtypes=[dtype_y],
                            bytes_read=current_spatial * current_cout * y_bytes,
                            bytes_written=current_spatial * current_cout * y_bytes,
                            macs=0,
                            category="dataflow",
                            config=config,
                            attributes={**attrs, "kind": "tile_commit"},
                        )
                    )
        total_cycles = _estimate_tiled_cycles(
            instructions, candidate["double_buffer"], config,
        )
        if best_score is None or total_cycles < best_score:
            best_score = total_cycles
            best_instructions = instructions
            best_schedule = candidate

    if best_instructions is None or best_schedule is None:
        return _emit_default_micro_ops(op, config)
    return _finalize_micro_ops(best_instructions), {"strategy": "tiled_conv", **best_schedule}


def _lower_softmax(op: MlirOpRecord, config: HardwareConfig) -> tuple[list[IsaInstruction], dict[str, Any]]:
    if not op.input_shapes or not op.output_shapes:
        return _emit_default_micro_ops(op, config)
    input_shape = op.input_shapes[0]
    if not input_shape or any(dim <= 0 for dim in input_shape):
        return _emit_default_micro_ops(op, config)
    axis = int(op.attributes.get("axis", -1))
    axis = axis if axis >= 0 else len(input_shape) + axis
    if axis < 0 or axis >= len(input_shape):
        return _emit_default_micro_ops(op, config)
    outer = prod(input_shape[:axis]) if axis > 0 else 1
    reduce_dim = input_shape[axis]
    inner = prod(input_shape[axis + 1 :]) if axis + 1 < len(input_shape) else 1
    rows = outer * inner
    dtype = op.input_dtypes[0] if op.input_dtypes else "f32"
    dtype_bytes = dtype_nbytes(dtype)
    block_name = _block_name(op.name)

    instructions: list[IsaInstruction] = []
    tile_rows = min(max(config.tile_m_candidates), rows) if rows > 0 else 1
    for row_start in range(0, rows, tile_rows):
        current_rows = min(tile_rows, rows - row_start)
        tile_elems = current_rows * reduce_dim
        tile_bytes = tile_elems * dtype_bytes
        attrs = {"axis": axis, "row_start": row_start, "rows": current_rows, "reduce_dim": reduce_dim}
        instructions.append(
            _make_instruction(
                opcode="DMA_LOAD",
                node_name=op.name,
                source_op_type=op.op_type,
                block_name=block_name,
                inputs=op.inputs[:1],
                outputs=[f"{op.outputs[0]}:softmax_tile_{row_start}"],
                input_shapes=[[current_rows, reduce_dim]],
                output_shapes=[[current_rows, reduce_dim]],
                input_dtypes=[dtype],
                output_dtypes=[dtype],
                bytes_read=tile_bytes,
                bytes_written=tile_bytes,
                macs=0,
                category="dataflow",
                config=config,
                attributes={**attrs, "kind": "tile_prefetch"},
            )
        )
        instructions.append(
            _make_instruction(
                opcode="REDUCE_TILE",
                node_name=op.name,
                source_op_type=op.op_type,
                block_name=block_name,
                inputs=op.inputs[:1],
                outputs=[f"{op.outputs[0]}:max_{row_start}"],
                input_shapes=[[current_rows, reduce_dim]],
                output_shapes=[[current_rows, 1]],
                input_dtypes=[dtype],
                output_dtypes=[dtype],
                bytes_read=tile_bytes,
                bytes_written=current_rows * dtype_bytes,
                macs=tile_elems,
                category="compute.elementwise",
                config=config,
                attributes={**attrs, "kind": "max"},
            )
        )
        instructions.append(
            _make_instruction(
                opcode="SOFTMAX_TILE",
                node_name=op.name,
                source_op_type=op.op_type,
                block_name=block_name,
                inputs=op.inputs[:1],
                outputs=op.outputs[:1],
                input_shapes=[[current_rows, reduce_dim]],
                output_shapes=[[current_rows, reduce_dim]],
                input_dtypes=[dtype],
                output_dtypes=[dtype],
                bytes_read=tile_bytes,
                bytes_written=tile_bytes,
                macs=tile_elems * 3,
                category="compute.elementwise",
                config=config,
                attributes={**attrs, "kind": "normalize"},
            )
        )
        instructions.append(
            _make_instruction(
                opcode="DMA_STORE",
                node_name=op.name,
                source_op_type=op.op_type,
                block_name=block_name,
                inputs=op.outputs[:1],
                outputs=op.outputs[:1],
                input_shapes=[[current_rows, reduce_dim]],
                output_shapes=[[current_rows, reduce_dim]],
                input_dtypes=[dtype],
                output_dtypes=[dtype],
                bytes_read=tile_bytes,
                bytes_written=tile_bytes,
                macs=0,
                category="dataflow",
                config=config,
                attributes={**attrs, "kind": "tile_commit"},
            )
        )
    return _finalize_micro_ops(instructions), {"strategy": "row_tiled_softmax", "tile_rows": tile_rows}


def _lower_layernorm(op: MlirOpRecord, config: HardwareConfig) -> tuple[list[IsaInstruction], dict[str, Any]]:
    if not op.input_shapes or not op.output_shapes:
        return _emit_default_micro_ops(op, config)
    input_shape = op.input_shapes[0]
    if not input_shape or any(dim <= 0 for dim in input_shape):
        return _emit_default_micro_ops(op, config)
    axis = len(input_shape) - 1
    rows = prod(input_shape[:-1]) if len(input_shape) > 1 else 1
    cols = input_shape[-1]
    dtype = op.input_dtypes[0] if op.input_dtypes else "f32"
    dtype_bytes = dtype_nbytes(dtype)
    block_name = _block_name(op.name)
    tile_rows = min(max(config.tile_m_candidates), rows) if rows > 0 else 1

    instructions: list[IsaInstruction] = []
    for row_start in range(0, rows, tile_rows):
        current_rows = min(tile_rows, rows - row_start)
        tile_elems = current_rows * cols
        tile_bytes = tile_elems * dtype_bytes
        attrs = {"axis": axis, "row_start": row_start, "rows": current_rows, "cols": cols}
        instructions.append(
            _make_instruction(
                opcode="DMA_LOAD",
                node_name=op.name,
                source_op_type=op.op_type,
                block_name=block_name,
                inputs=op.inputs[:1],
                outputs=[f"{op.outputs[0]}:ln_tile_{row_start}"],
                input_shapes=[[current_rows, cols]],
                output_shapes=[[current_rows, cols]],
                input_dtypes=[dtype],
                output_dtypes=[dtype],
                bytes_read=tile_bytes,
                bytes_written=tile_bytes,
                macs=0,
                category="dataflow",
                config=config,
                attributes={**attrs, "kind": "tile_prefetch"},
            )
        )
        instructions.append(
            _make_instruction(
                opcode="REDUCE_TILE",
                node_name=op.name,
                source_op_type=op.op_type,
                block_name=block_name,
                inputs=op.inputs[:1],
                outputs=[f"{op.outputs[0]}:stats_{row_start}"],
                input_shapes=[[current_rows, cols]],
                output_shapes=[[current_rows, 2]],
                input_dtypes=[dtype],
                output_dtypes=[dtype],
                bytes_read=tile_bytes,
                bytes_written=current_rows * 2 * dtype_bytes,
                macs=tile_elems * 2,
                category="compute.elementwise",
                config=config,
                attributes={**attrs, "kind": "mean_var"},
            )
        )
        instructions.append(
            _make_instruction(
                opcode="LAYERNORM_TILE",
                node_name=op.name,
                source_op_type=op.op_type,
                block_name=block_name,
                inputs=op.inputs[:1],
                outputs=op.outputs[:1],
                input_shapes=[[current_rows, cols]],
                output_shapes=[[current_rows, cols]],
                input_dtypes=[dtype],
                output_dtypes=[dtype],
                bytes_read=tile_bytes,
                bytes_written=tile_bytes,
                macs=tile_elems * 4,
                category="compute.elementwise",
                config=config,
                attributes={**attrs, "kind": "normalize"},
            )
        )
        instructions.append(
            _make_instruction(
                opcode="DMA_STORE",
                node_name=op.name,
                source_op_type=op.op_type,
                block_name=block_name,
                inputs=op.outputs[:1],
                outputs=op.outputs[:1],
                input_shapes=[[current_rows, cols]],
                output_shapes=[[current_rows, cols]],
                input_dtypes=[dtype],
                output_dtypes=[dtype],
                bytes_read=tile_bytes,
                bytes_written=tile_bytes,
                macs=0,
                category="dataflow",
                config=config,
                attributes={**attrs, "kind": "tile_commit"},
            )
        )
    return _finalize_micro_ops(instructions), {"strategy": "row_tiled_layernorm", "tile_rows": tile_rows}


def _lower_elementwise(op: MlirOpRecord, config: HardwareConfig) -> tuple[list[IsaInstruction], dict[str, Any]]:
    if not op.output_shapes:
        return _emit_default_micro_ops(op, config)
    out_shape = op.output_shapes[0]
    elements = _num_elements(out_shape)
    if elements is None or elements <= 0:
        return _emit_default_micro_ops(op, config)
    dtype = op.output_dtypes[0] if op.output_dtypes else (op.input_dtypes[0] if op.input_dtypes else "f32")
    dtype_bytes = dtype_nbytes(dtype)
    tile_elems = min(max(config.tile_m_candidates) * max(config.tile_n_candidates), elements)
    opcode = SUPPORTED_TO_ISA.get(op.op_type, "GENERIC")
    block_name = _block_name(op.name)
    inputs_per_elem = max(1, len(op.inputs))
    instructions: list[IsaInstruction] = []
    for start in range(0, elements, tile_elems):
        current = min(tile_elems, elements - start)
        tile_bytes = current * dtype_bytes
        attrs = {"element_offset": start, "elements": current}
        instructions.append(
            _make_instruction(
                opcode="DMA_LOAD",
                node_name=op.name,
                source_op_type=op.op_type,
                block_name=block_name,
                inputs=op.inputs,
                outputs=[f"{op.outputs[0]}:elem_tile_{start}"],
                input_shapes=[[current] for _ in op.inputs],
                output_shapes=[[current]],
                input_dtypes=op.input_dtypes or [dtype],
                output_dtypes=[dtype],
                bytes_read=tile_bytes * inputs_per_elem,
                bytes_written=tile_bytes * inputs_per_elem,
                macs=0,
                category="dataflow",
                config=config,
                attributes={**attrs, "kind": "tile_prefetch"},
            )
        )
        instructions.append(
            _make_instruction(
                opcode=f"{opcode}_TILE",
                node_name=op.name,
                source_op_type=op.op_type,
                block_name=block_name,
                inputs=op.inputs,
                outputs=op.outputs,
                input_shapes=[[current] for _ in op.inputs],
                output_shapes=[[current]],
                input_dtypes=op.input_dtypes or [dtype],
                output_dtypes=[dtype],
                bytes_read=tile_bytes * inputs_per_elem,
                bytes_written=tile_bytes,
                macs=current,
                category="compute.elementwise",
                config=config,
                attributes=attrs,
            )
        )
        instructions.append(
            _make_instruction(
                opcode="DMA_STORE",
                node_name=op.name,
                source_op_type=op.op_type,
                block_name=block_name,
                inputs=op.outputs,
                outputs=op.outputs,
                input_shapes=[[current]],
                output_shapes=[[current]],
                input_dtypes=[dtype],
                output_dtypes=[dtype],
                bytes_read=tile_bytes,
                bytes_written=tile_bytes,
                macs=0,
                category="dataflow",
                config=config,
                attributes={**attrs, "kind": "tile_commit"},
            )
        )
    return _finalize_micro_ops(instructions), {"strategy": "elementwise_tiled", "tile_elems": tile_elems}


def _apply_fusion_passes(op_records: list[MlirOpRecord]) -> tuple[list[MlirOpRecord], dict[str, list[str]]]:
    """Apply operator fusion passes to reduce memory traffic.

    Real DNN compilers fuse consecutive elementwise ops with their
    producer to eliminate intermediate tensor materialization. The most
    common patterns:

    1. Conv + BN       → Conv (BN parameters folded into conv weights)
    2. Conv + ReLU     → Conv with fused activation
    3. Conv + BN + ReLU → Fully fused conv
    4. MatMul + Add    → Fused matmul with bias

    Fusion eliminates the intermediate tensor write-back to DRAM/SRAM,
    which is the dominant cost for elementwise ops following large convs.

    Returns (fused_ops, fusion_log) where fusion_log maps fused op names
    to the list of original op names that were merged.
    """
    if not op_records:
        return op_records, {}

    # Build a map from tensor name → producer op index.
    output_to_idx: dict[str, int] = {}
    for idx, op in enumerate(op_records):
        for out in op.outputs:
            output_to_idx[out] = idx

    # Build a map from tensor name → list of consumer op indices.
    input_to_consumers: dict[str, list[int]] = {}
    for idx, op in enumerate(op_records):
        for inp in op.inputs:
            input_to_consumers.setdefault(inp, []).append(idx)

    fused: set[int] = set()  # indices of ops absorbed into a fusion
    fusion_log: dict[str, list[str]] = {}
    result: list[MlirOpRecord] = []

    for idx, op in enumerate(op_records):
        if idx in fused:
            continue

        # --- Pattern: Conv [+ BN] [+ ReLU] ---
        if op.op_type == "Conv":
            fused_names = [op.name]
            current = op
            fused_types = ["Conv"]

            # Check for BN consumer
            bn_idx = _find_single_consumer(current, input_to_consumers, op_records, "BatchNormalization")
            if bn_idx is not None and bn_idx not in fused:
                bn_op = op_records[bn_idx]
                fused.add(bn_idx)
                fused_names.append(bn_op.name)
                fused_types.append("BN")
                # BN output shape = Conv output shape.
                # The fused op uses BN's output but Conv's compute cost.
                # BN adds 4 elementwise ops per element (scale, bias, mean, var).
                bn_elements = _num_elements(bn_op.output_shapes[0]) if bn_op.output_shapes else 0
                current = MlirOpRecord(
                    name=op.name,
                    op_type="Conv",
                    inputs=op.inputs,
                    outputs=bn_op.outputs,
                    input_shapes=op.input_shapes,
                    output_shapes=bn_op.output_shapes,
                    input_dtypes=op.input_dtypes,
                    output_dtypes=bn_op.output_dtypes,
                    attributes={
                        **op.attributes,
                        "fused_bn": True,
                        "bn_extra_macs": (bn_elements or 0) * 4,
                    },
                )
                # Update output_to_idx for the fused op's outputs
                for out in bn_op.outputs:
                    output_to_idx[out] = idx

                # Check for ReLU consumer of BN output
                relu_idx = _find_single_consumer(current, input_to_consumers, op_records, "Relu")
                if relu_idx is not None and relu_idx not in fused:
                    relu_op = op_records[relu_idx]
                    fused.add(relu_idx)
                    fused_names.append(relu_op.name)
                    fused_types.append("ReLU")
                    current = MlirOpRecord(
                        name=op.name,
                        op_type="Conv",
                        inputs=current.inputs,
                        outputs=relu_op.outputs,
                        input_shapes=current.input_shapes,
                        output_shapes=relu_op.output_shapes,
                        input_dtypes=current.input_dtypes,
                        output_dtypes=relu_op.output_dtypes,
                        attributes={
                            **current.attributes,
                            "fused_relu": True,
                        },
                    )
                    for out in relu_op.outputs:
                        output_to_idx[out] = idx
            else:
                # Check for direct Conv + ReLU (no BN)
                relu_idx = _find_single_consumer(current, input_to_consumers, op_records, "Relu")
                if relu_idx is not None and relu_idx not in fused:
                    relu_op = op_records[relu_idx]
                    fused.add(relu_idx)
                    fused_names.append(relu_op.name)
                    fused_types.append("ReLU")
                    current = MlirOpRecord(
                        name=op.name,
                        op_type="Conv",
                        inputs=current.inputs,
                        outputs=relu_op.outputs,
                        input_shapes=current.input_shapes,
                        output_shapes=relu_op.output_shapes,
                        input_dtypes=current.input_dtypes,
                        output_dtypes=relu_op.output_dtypes,
                        attributes={
                            **current.attributes,
                            "fused_relu": True,
                        },
                    )
                    for out in relu_op.outputs:
                        output_to_idx[out] = idx

            if len(fused_names) > 1:
                fusion_log[current.name] = fused_names
                current.attributes["fusion"] = "+".join(fused_types)
            result.append(current)
            continue

        # --- Pattern: MatMul + Add → fused bias ---
        if op.op_type in {"MatMul", "Gemm"}:
            add_idx = _find_single_consumer(op, input_to_consumers, op_records, "Add")
            if add_idx is not None and add_idx not in fused:
                add_op = op_records[add_idx]
                fused.add(add_idx)
                fused_op = MlirOpRecord(
                    name=op.name,
                    op_type=op.op_type,
                    inputs=op.inputs + [inp for inp in add_op.inputs if inp not in op.outputs],
                    outputs=add_op.outputs,
                    input_shapes=op.input_shapes,
                    output_shapes=add_op.output_shapes,
                    input_dtypes=op.input_dtypes,
                    output_dtypes=add_op.output_dtypes,
                    attributes={**op.attributes, "fused_bias": True, "fusion": "MatMul+Add"},
                )
                fusion_log[fused_op.name] = [op.name, add_op.name]
                result.append(fused_op)
                continue

        result.append(op)

    return result, fusion_log


def _find_single_consumer(
    producer: MlirOpRecord,
    input_to_consumers: dict[str, list[int]],
    op_records: list[MlirOpRecord],
    target_type: str,
) -> int | None:
    """Find a single consumer of producer's first output with the given type.

    Returns the consumer index only if:
    - The producer has exactly one output
    - That output has exactly one consumer
    - The consumer is of the target type
    """
    if not producer.outputs:
        return None
    out_name = producer.outputs[0]
    consumers = input_to_consumers.get(out_name, [])
    if len(consumers) != 1:
        return None
    consumer_idx = consumers[0]
    consumer = op_records[consumer_idx]
    if consumer.op_type != target_type:
        return None
    # Ensure the target input is the first input (for BN/ReLU, the data input)
    if consumer.inputs and consumer.inputs[0] == out_name:
        return consumer_idx
    return None


def _lower_op_to_micro_ops(op: MlirOpRecord, config: HardwareConfig) -> tuple[list[IsaInstruction], dict[str, Any]]:
    if op.op_type == "Conv":
        return _lower_conv(op, config)
    if op.op_type in {"MatMul", "Gemm"}:
        return _lower_matmul_family(op, config)
    if op.op_type == "Softmax":
        return _lower_softmax(op, config)
    if op.op_type == "LayerNormalization":
        return _lower_layernorm(op, config)
    if _instruction_category(op.op_type).startswith("compute"):
        return _lower_elementwise(op, config)
    return _emit_default_micro_ops(op, config)


def _extract_ops(model) -> tuple[list[MlirOpRecord], dict[str, tuple[list[int], str]]]:
    from onnx import shape_inference

    inferred = shape_inference.infer_shapes(model)
    value_map = _value_info_map(inferred)
    constants = _collect_constants(inferred)
    op_records: list[MlirOpRecord] = []
    for index, node in enumerate(inferred.graph.node):
        node_name = node.name or f"{node.op_type}_{index}"
        attributes = {attr.name: _attribute_value(attr) for attr in node.attribute}
        input_shapes = [_safe_shape(value_map, item) for item in node.input]
        input_dtypes = [_safe_dtype(value_map, item) for item in node.input]
        output_shapes = [_safe_shape(value_map, item) for item in node.output]
        output_dtypes = [_safe_dtype(value_map, item) for item in node.output]

        inferred_shapes, inferred_dtypes, produced_constants = _infer_output_metadata(
            node,
            input_shapes,
            input_dtypes,
            attributes,
            constants,
            len(node.output),
        )
        for idx, out_name in enumerate(node.output):
            if idx < len(inferred_shapes) and inferred_shapes[idx] != [-1]:
                value_map[out_name] = (inferred_shapes[idx], inferred_dtypes[idx])
                output_shapes[idx] = inferred_shapes[idx]
                output_dtypes[idx] = inferred_dtypes[idx]
        constants.update(produced_constants)

        op_records.append(
            MlirOpRecord(
                name=node_name,
                op_type=node.op_type,
                inputs=list(node.input),
                outputs=list(node.output),
                input_shapes=input_shapes,
                output_shapes=output_shapes,
                input_dtypes=input_dtypes,
                output_dtypes=output_dtypes,
                attributes=attributes,
            )
        )
    return op_records, value_map


def _build_mlir_text(op_records: list[MlirOpRecord]) -> str:
    try:
        ensure_mlir_importable()
        from mlir import ir
        from mlir.dialects import func

        ctx = ir.Context()
        ctx.allow_unregistered_dialects = True
        with ctx, ir.Location.unknown():
            module = ir.Module.create()
            with ir.InsertionPoint(module.body):
                func_op = func.FuncOp("main", ir.FunctionType.get([], []))
                block = func_op.add_entry_block()
                with ir.InsertionPoint(block):
                    for record in op_records:
                        attrs = {
                            "node_name": ir.StringAttr.get(record.name),
                            "source_op": ir.StringAttr.get(record.op_type),
                            "inputs": ir.ArrayAttr.get([ir.StringAttr.get(item) for item in record.inputs]),
                            "outputs": ir.ArrayAttr.get([ir.StringAttr.get(item) for item in record.outputs]),
                            "input_shapes": ir.StringAttr.get(json.dumps(record.input_shapes)),
                            "output_shapes": ir.StringAttr.get(json.dumps(record.output_shapes)),
                            "input_dtypes": ir.StringAttr.get(json.dumps(record.input_dtypes)),
                            "output_dtypes": ir.StringAttr.get(json.dumps(record.output_dtypes)),
                        }
                        for key, value in record.attributes.items():
                            attrs[f"onnx.{key}"] = ir.StringAttr.get(str(value))
                        ir.Operation.create(f"onnx.{record.op_type.lower()}", attributes=attrs)
            return str(module)
    except Exception as exc:
        return _build_mlir_text_fallback(op_records, str(exc))


def _quote_attr(value: object) -> str:
    escaped = str(value).replace("\\", "\\\\").replace("\"", "\\\"")
    return f"\"{escaped}\""


def _build_mlir_text_fallback(op_records: list[MlirOpRecord], import_error: str) -> str:
    lines = [
        "module {",
        f"  // Fallback textual MLIR: Python bindings unavailable ({import_error})",
        "  func.func @main() {",
    ]
    for record in op_records:
        attrs = {
            "node_name": record.name,
            "source_op": record.op_type,
            "inputs": json.dumps(record.inputs),
            "outputs": json.dumps(record.outputs),
            "input_shapes": json.dumps(record.input_shapes),
            "output_shapes": json.dumps(record.output_shapes),
            "input_dtypes": json.dumps(record.input_dtypes),
            "output_dtypes": json.dumps(record.output_dtypes),
        }
        for key, value in record.attributes.items():
            attrs[f"onnx.{key}"] = value
        attr_text = ", ".join(f"{key} = {_quote_attr(value)}" for key, value in attrs.items())
        lines.append(f"    \"onnx.{record.op_type.lower()}\"() {{{attr_text}}} : () -> ()")
    lines.extend(["    return", "  }", "}"])
    return "\n".join(lines) + "\n"


def compile_onnx_to_isa(
    model_path: Path,
    output_dir: Path,
    config: HardwareConfig | None = None,
) -> CompileArtifacts:
    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError(
            "The 'onnx' package is required for compilation. "
            "Run 'uv sync' in /home/sdu/mlir/my-mlir-compiler once dependencies are available."
        ) from exc

    config = config or HardwareConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    model = onnx.load(model_path)
    _specialize_graph_inputs(model)
    op_records, value_map = _extract_ops(model)

    # Apply operator fusion passes before lowering.
    original_count = len(op_records)
    op_records, fusion_log = _apply_fusion_passes(op_records)
    fused_count = original_count - len(op_records)

    mlir_text = _build_mlir_text(op_records)

    instructions: list[IsaInstruction] = []
    op_type_histogram: dict[str, int] = {}
    unknown_shape_outputs = 0
    micro_op_histogram: dict[str, int] = {}
    schedule_summary: dict[str, dict[str, Any]] = {}
    for op in op_records:
        lowered_instructions, schedule = _lower_op_to_micro_ops(op, config)
        instructions.extend(lowered_instructions)
        op_type_histogram[op.op_type] = op_type_histogram.get(op.op_type, 0) + 1
        micro_op_histogram[op.op_type] = micro_op_histogram.get(op.op_type, 0) + len(lowered_instructions)
        schedule_summary[op.name] = schedule
        unknown_shape_outputs += sum(1 for shape in op.output_shapes if _num_elements(shape) is None)

    mlir_path = output_dir / "model.mlir"
    trace_path = output_dir / "isa_trace.jsonl"
    summary_path = output_dir / "compile_summary.json"

    mlir_path.write_text(mlir_text, encoding="utf-8")
    with trace_path.open("w", encoding="utf-8") as trace_file:
        for instruction in instructions:
            trace_file.write(json.dumps(instruction.to_dict()) + "\n")

    summary = {
        "model_path": str(model_path),
        "output_dir": str(output_dir),
        "num_nodes": len(op_records),
        "num_instructions": len(instructions),
        "num_micro_ops": len(instructions),
        "graph_name": model.graph.name,
        "op_type_histogram": op_type_histogram,
        "micro_op_histogram": micro_op_histogram,
        "schedule_summary": schedule_summary,
        "unknown_shape_outputs": unknown_shape_outputs,
        "fused_ops": fused_count,
        "fusion_log": fusion_log,
        "hardware_config": asdict(config),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return CompileArtifacts(
        model_path=model_path,
        mlir_path=mlir_path,
        trace_path=trace_path,
        summary_path=summary_path,
        mlir_text=mlir_text,
        instructions=instructions,
        summary=summary,
    )


def load_trace(trace_path: Path) -> list[IsaInstruction]:
    instructions: list[IsaInstruction] = []
    with trace_path.open("r", encoding="utf-8") as trace_file:
        for line in trace_file:
            payload = json.loads(line)
            instructions.append(IsaInstruction(**payload))
    return instructions
