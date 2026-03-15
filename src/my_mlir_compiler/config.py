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

    # --- Energy model (pJ per operation, based on 45nm Horowitz 2014) ---
    energy_mac_fp32_pj: float = 3.7     # pJ per FP32 MAC
    energy_mac_fp16_pj: float = 1.1     # pJ per FP16 MAC (~3.4x cheaper)
    energy_mac_bf16_pj: float = 1.1     # pJ per BF16 MAC (same as FP16)
    energy_mac_int8_pj: float = 0.2     # pJ per INT8 MAC (~18x cheaper)
    energy_mac_pj: float = 3.7          # alias for fp32 (backward compat)
    energy_sram_read_pj_per_byte: float = 5.0   # pJ per byte SRAM read
    energy_sram_write_pj_per_byte: float = 5.0  # pJ per byte SRAM write
    energy_dram_read_pj_per_byte: float = 200.0  # pJ per byte DRAM read
    energy_dram_write_pj_per_byte: float = 200.0 # pJ per byte DRAM write
    energy_dispatch_pj: float = 10.0    # pJ per instruction dispatch

    # --- Quantization throughput multipliers ---
    # On real NPUs/GPUs, lower-precision ops achieve higher throughput
    # because the ALUs can pack more operations per cycle.
    # These multiply the base peak MACs/cycle for each precision.
    # Reference: NVIDIA A100 INT8=2x FP16, FP16=2x FP32; Google TPUv4 INT8=2x BF16.
    quant_throughput_fp32: float = 1.0   # baseline
    quant_throughput_fp16: float = 2.0   # 2x FP32 (packed 16-bit ALUs)
    quant_throughput_bf16: float = 2.0   # 2x FP32 (same as FP16 on most HW)
    quant_throughput_int8: float = 4.0   # 4x FP32 (8-bit systolic array)
    quant_throughput_fp64: float = 0.5   # 0.5x FP32 (double-width ALU)

    # --- Operator throughput scaling (relative to peak MACs/cycle) ---
    # Values < 1.0 mean the functional unit runs slower for that op.
    # Based on typical NPU/GPU ALU pipeline characteristics.
    throughput_conv: float = 1.0        # dense systolic array, full throughput
    throughput_matmul: float = 1.0      # dense systolic array, full throughput
    throughput_elementwise: float = 1.0 # simple ALU, 1 op/lane/cycle
    throughput_relu: float = 4.0        # comparison only, very cheap
    throughput_softmax: float = 0.25    # exp + div + reduce: ~4x slower
    throughput_layernorm: float = 0.5   # reduce + sqrt + mul: ~2x slower
    throughput_batchnorm: float = 0.8   # scale + bias, slightly slower than relu
    throughput_transcendental: float = 0.125  # Erf/Sqrt/Pow: special function unit
    throughput_reduce: float = 0.5      # tree reduction, ~2x slower
    throughput_pool: float = 0.75       # simple accumulate, slightly below peak

    # --- Pipeline model ---
    # The hardware pipeline has independent units that can overlap:
    #   dispatch → {DMA read, DMA write, SRAM} → compute
    # An instruction's compute cannot start until its memory stages finish.
    # A new instruction can begin dispatch while the previous is still in
    # compute, but only if there is no data dependency (RAW hazard).
    pipeline_depth: int = 5             # number of pipeline stages
    raw_hazard_penalty_cycles: int = 4  # extra stall when RAW detected
    scoreboard_entries: int = 16        # max in-flight instructions tracked

    # --- Bus contention and SRAM bank model ---
    # Real hardware has shared memory buses and banked SRAM. Concurrent
    # access to the same resources causes serialization delays.
    sram_banks: int = 16                # number of SRAM banks
    sram_bank_width_bytes: int = 16     # bytes per bank per cycle
    dram_ports: int = 1                 # number of independent DRAM channels
    bus_arbitration_cycles: int = 2     # overhead per arbitration event
    # When DMA and compute both access SRAM in the same cycle window,
    # the effective bandwidth is reduced by this factor (1.0 = no penalty).
    sram_contention_factor: float = 0.7
    # When DMA read and DMA write both need the DRAM port simultaneously,
    # they must be serialized. This factor models the overlap efficiency
    # (0.5 = fully serialized, 1.0 = fully parallel with 2 ports).
    dram_rw_overlap_efficiency: float = 0.5
