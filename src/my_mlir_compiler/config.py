from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
from typing import Tuple


DEFAULT_MLIR_PYTHON_CANDIDATES = [
    Path("/home/sdu/llvm-project/build/tools/mlir/python_packages/mlir_core"),
]


def resolve_mlir_pythonpath() -> Path:
    explicit = os.environ.get("MY_MLIR_COMPILER_MLIR_PYTHONPATH")
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if path.exists():
            return path
    for candidate in DEFAULT_MLIR_PYTHON_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate MLIR Python bindings. "
        "Set MY_MLIR_COMPILER_MLIR_PYTHONPATH to the mlir_core path."
    )


@dataclass(frozen=True)
class HardwareConfig:
    clock_hz: int = 1_000_000_000
    macs_per_cycle: int = 4096
    bytes_per_cycle: int = 64
    dma_setup_cycles: int = 80
    dispatch_cycles: int = 12
    compute_lanes: int = 32
    lane_width_macs: int = 128
    sram_capacity_bytes: int = 8 * 1024 * 1024
    cache_line_bytes: int = 64
    sram_bandwidth_bytes_per_cycle: int = 256
    dram_bandwidth_bytes_per_cycle: int = 64
    sram_hit_rate_compute: float = 0.92
    sram_hit_rate_dataflow: float = 0.75
    tile_m_candidates: Tuple[int, ...] = (8, 16, 32, 64)
    tile_n_candidates: Tuple[int, ...] = (8, 16, 32, 64)
    tile_k_candidates: Tuple[int, ...] = (8, 16, 32, 64)
    conv_spatial_tile_candidates: Tuple[int, ...] = (7, 14, 28, 56)
    conv_channel_tile_candidates: Tuple[int, ...] = (8, 16, 32, 64)
    loop_orders: Tuple[str, ...] = ("mnk", "mkn", "nmk")
    enable_double_buffer_search: bool = True
    max_search_candidates: int = 24
