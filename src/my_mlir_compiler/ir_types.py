from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


UNKNOWN_DIM = -1


@dataclass
class TensorInfo:
    name: str
    shape: list[int]
    dtype: str = "f32"

    @property
    def num_elements(self) -> int | None:
        if any(dim in (UNKNOWN_DIM, 0) for dim in self.shape):
            return None
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    @property
    def bytes(self) -> int | None:
        elements = self.num_elements
        if elements is None:
            return None
        return elements * dtype_nbytes(self.dtype)


@dataclass
class MlirOpRecord:
    name: str
    op_type: str
    inputs: list[str]
    outputs: list[str]
    input_shapes: list[list[int]]
    output_shapes: list[list[int]]
    input_dtypes: list[str] = field(default_factory=list)
    output_dtypes: list[str] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IsaInstruction:
    opcode: str
    node_name: str
    source_op_type: str
    block_name: str
    inputs: list[str]
    outputs: list[str]
    input_shapes: list[list[int]]
    output_shapes: list[list[int]]
    input_dtypes: list[str]
    output_dtypes: list[str]
    bytes_read: int
    bytes_written: int
    macs: int
    latency_cycles: int
    category: str
    compute_cycles: int = 0
    memory_cycles: int = 0
    dram_read_cycles: int = 0
    dram_write_cycles: int = 0
    sram_bytes_read: int = 0
    sram_bytes_written: int = 0
    dram_bytes_read: int = 0
    dram_bytes_written: int = 0
    cache_hit_rate: float = 0.0
    lane_utilization: float = 0.0
    throughput_factor: float = 1.0
    data_reuse_factor: float = 1.0
    arithmetic_intensity: float = 0.0
    energy_compute_pj: float = 0.0
    energy_sram_pj: float = 0.0
    energy_dram_pj: float = 0.0
    energy_total_pj: float = 0.0
    stall_cycles: int = 0
    contention_cycles: int = 0
    sram_bank_conflicts: int = 0
    pipeline_start_cycle: int = 0
    pipeline_end_cycle: int = 0
    micro_op_index: int = 0
    micro_op_count: int = 1
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def dtype_nbytes(dtype: str) -> int:
    normalized = dtype.lower()
    if normalized in {"float", "float32", "f32", "int32", "i32"}:
        return 4
    if normalized in {"float16", "f16", "int16", "i16", "bfloat16", "bf16"}:
        return 2
    if normalized in {"int8", "i8", "uint8", "u8", "bool"}:
        return 1
    if normalized in {"int64", "i64", "float64", "f64"}:
        return 8
    return 4


def dtype_category(dtype: str) -> str:
    """Classify dtype into a precision category for cost modeling."""
    normalized = dtype.lower()
    if normalized in {"int8", "i8", "uint8", "u8"}:
        return "int8"
    if normalized in {"float16", "f16", "int16", "i16"}:
        return "fp16"
    if normalized in {"bfloat16", "bf16"}:
        return "bf16"
    if normalized in {"float", "float32", "f32", "int32", "i32"}:
        return "fp32"
    if normalized in {"float64", "f64", "int64", "i64"}:
        return "fp64"
    return "fp32"
