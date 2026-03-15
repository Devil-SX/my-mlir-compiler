from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
import json

from .config import HardwareConfig
from .ir_types import IsaInstruction, dtype_nbytes
from .perfetto import export_perfetto_trace


@dataclass
class SimulationMetrics:
    instruction_count: int
    total_cycles: int
    total_latency_ns: float
    total_bytes_read: int
    total_bytes_written: int
    total_memory_access_bytes: int
    total_macs: int
    total_dram_bytes_read: int
    total_dram_bytes_written: int
    total_sram_bytes_read: int
    total_sram_bytes_written: int
    sram_hit_count: int
    dram_miss_count: int
    average_lane_utilization: float
    average_cache_hit_rate: float
    total_energy_pj: float
    energy_compute_pj: float
    energy_sram_pj: float
    energy_dram_pj: float
    energy_breakdown_by_category: dict[str, float]
    opcode_histogram: dict[str, int]
    stage_cycle_breakdown: dict[str, int]
    instruction_reports: list[dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _tensor_bytes(shape: list[int], dtype: str) -> int:
    if not shape or any(dim <= 0 for dim in shape):
        return 0
    size = dtype_nbytes(dtype)
    total = 1
    for dim in shape:
        total *= dim
    return total * size


def _compute_stage_cycles(instruction: IsaInstruction, config: HardwareConfig) -> tuple[int, float]:
    if instruction.macs <= 0:
        return 0, 0.0
    peak = config.compute_lanes * config.lane_width_macs
    cycles = max(1, instruction.compute_cycles or (instruction.macs + peak - 1) // peak)
    utilization = min(1.0, instruction.macs / (cycles * peak))
    return cycles, utilization


def simulate_trace(
    instructions: list[IsaInstruction],
    output_dir: Path,
    config: HardwareConfig | None = None,
    perfetto: bool = True,
) -> SimulationMetrics:
    config = config or HardwareConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    total_cycles = 0
    total_bytes_read = 0
    total_bytes_written = 0
    total_macs = 0
    total_dram_bytes_read = 0
    total_dram_bytes_written = 0
    total_sram_bytes_read = 0
    total_sram_bytes_written = 0
    total_lane_utilization = 0.0
    total_cache_hit_rate = 0.0
    sram_hit_count = 0
    dram_miss_count = 0
    histogram: dict[str, int] = {}
    stage_breakdown = {
        "dispatch": 0,
        "dma_read": 0,
        "dma_write": 0,
        "sram": 0,
        "compute": 0,
    }
    instruction_reports: list[dict[str, object]] = []

    sram_cache: OrderedDict[str, int] = OrderedDict()
    sram_used_bytes = 0

    total_energy_pj = 0.0
    energy_compute_pj = 0.0
    energy_sram_pj = 0.0
    energy_dram_pj = 0.0
    energy_by_category: dict[str, float] = {}

    for instruction in instructions:
        histogram[instruction.opcode] = histogram.get(instruction.opcode, 0) + 1
        total_macs += instruction.macs

        dram_read = 0
        sram_read = 0
        local_hit_count = 0
        local_miss_count = 0

        for name, shape, dtype in zip(instruction.inputs, instruction.input_shapes, instruction.input_dtypes):
            tensor_size = _tensor_bytes(shape, dtype)
            total_bytes_read += tensor_size
            if tensor_size == 0:
                continue
            if name in sram_cache:
                sram_read += tensor_size
                local_hit_count += 1
                sram_cache.move_to_end(name)
            else:
                dram_read += tensor_size
                local_miss_count += 1

        sram_write = 0
        dram_write = 0
        for name, shape, dtype in zip(instruction.outputs, instruction.output_shapes, instruction.output_dtypes):
            tensor_size = _tensor_bytes(shape, dtype)
            total_bytes_written += tensor_size
            if tensor_size == 0:
                continue
            if tensor_size <= config.sram_capacity_bytes:
                while sram_used_bytes + tensor_size > config.sram_capacity_bytes and sram_cache:
                    _, evicted_size = sram_cache.popitem(last=False)
                    sram_used_bytes -= evicted_size
                sram_cache[name] = tensor_size
                sram_used_bytes += tensor_size
                sram_write += tensor_size
            else:
                dram_write += tensor_size

        dram_read_cycles = 0
        if dram_read:
            dram_read_cycles = config.dma_setup_cycles + (
                (dram_read + config.dram_bandwidth_bytes_per_cycle - 1)
                // config.dram_bandwidth_bytes_per_cycle
            )
        dram_write_cycles = 0
        if dram_write:
            dram_write_cycles = config.dma_setup_cycles + (
                (dram_write + config.dram_bandwidth_bytes_per_cycle - 1)
                // config.dram_bandwidth_bytes_per_cycle
            )
        sram_cycles = 0
        if sram_read or sram_write:
            sram_cycles = (
                (sram_read + sram_write + config.sram_bandwidth_bytes_per_cycle - 1)
                // config.sram_bandwidth_bytes_per_cycle
            )
        compute_cycles, lane_utilization = _compute_stage_cycles(instruction, config)

        dispatch_cycles = config.dispatch_cycles
        op_cycles = dispatch_cycles + dram_read_cycles + dram_write_cycles + sram_cycles + compute_cycles
        total_cycles += op_cycles

        total_dram_bytes_read += dram_read
        total_dram_bytes_written += dram_write
        total_sram_bytes_read += sram_read
        total_sram_bytes_written += sram_write
        sram_hit_count += local_hit_count
        dram_miss_count += local_miss_count
        total_lane_utilization += lane_utilization
        local_accesses = local_hit_count + local_miss_count
        local_hit_rate = local_hit_count / local_accesses if local_accesses else 0.0
        total_cache_hit_rate += local_hit_rate

        stage_breakdown["dispatch"] += dispatch_cycles
        stage_breakdown["dma_read"] += dram_read_cycles
        stage_breakdown["dma_write"] += dram_write_cycles
        stage_breakdown["sram"] += sram_cycles
        stage_breakdown["compute"] += compute_cycles

        instruction.latency_cycles = op_cycles
        instruction.compute_cycles = compute_cycles
        instruction.memory_cycles = dram_read_cycles + dram_write_cycles + sram_cycles
        instruction.dram_read_cycles = dram_read_cycles
        instruction.dram_write_cycles = dram_write_cycles
        instruction.sram_bytes_read = sram_read
        instruction.sram_bytes_written = sram_write
        instruction.dram_bytes_read = dram_read
        instruction.dram_bytes_written = dram_write
        instruction.cache_hit_rate = local_hit_rate
        instruction.lane_utilization = lane_utilization

        # Accumulate energy from the compiler-computed per-instruction estimates.
        total_energy_pj += instruction.energy_total_pj
        energy_compute_pj += instruction.energy_compute_pj
        energy_sram_pj += instruction.energy_sram_pj
        energy_dram_pj += instruction.energy_dram_pj
        cat = instruction.category or "unknown"
        energy_by_category[cat] = energy_by_category.get(cat, 0.0) + instruction.energy_total_pj

        instruction_reports.append(
            {
                "node_name": instruction.node_name,
                "opcode": instruction.opcode,
                "latency_cycles": op_cycles,
                "dispatch_cycles": dispatch_cycles,
                "dram_read_cycles": dram_read_cycles,
                "dram_write_cycles": dram_write_cycles,
                "sram_cycles": sram_cycles,
                "compute_cycles": compute_cycles,
                "dram_bytes_read": dram_read,
                "dram_bytes_written": dram_write,
                "sram_bytes_read": sram_read,
                "sram_bytes_written": sram_write,
                "lane_utilization": lane_utilization,
                "cache_hit_rate": local_hit_rate,
                "energy_total_pj": instruction.energy_total_pj,
                "energy_compute_pj": instruction.energy_compute_pj,
                "energy_sram_pj": instruction.energy_sram_pj,
                "energy_dram_pj": instruction.energy_dram_pj,
                "throughput_factor": instruction.throughput_factor,
            }
        )

    metrics = SimulationMetrics(
        instruction_count=len(instructions),
        total_cycles=total_cycles,
        total_latency_ns=(total_cycles / config.clock_hz) * 1_000_000_000,
        total_bytes_read=total_bytes_read,
        total_bytes_written=total_bytes_written,
        total_memory_access_bytes=total_bytes_read + total_bytes_written,
        total_macs=total_macs,
        total_dram_bytes_read=total_dram_bytes_read,
        total_dram_bytes_written=total_dram_bytes_written,
        total_sram_bytes_read=total_sram_bytes_read,
        total_sram_bytes_written=total_sram_bytes_written,
        sram_hit_count=sram_hit_count,
        dram_miss_count=dram_miss_count,
        average_lane_utilization=(
            total_lane_utilization / len(instructions) if instructions else 0.0
        ),
        average_cache_hit_rate=(
            total_cache_hit_rate / len(instructions) if instructions else 0.0
        ),
        total_energy_pj=total_energy_pj,
        energy_compute_pj=energy_compute_pj,
        energy_sram_pj=energy_sram_pj,
        energy_dram_pj=energy_dram_pj,
        energy_breakdown_by_category=energy_by_category,
        opcode_histogram=histogram,
        stage_cycle_breakdown=stage_breakdown,
        instruction_reports=instruction_reports,
    )

    metrics_path = output_dir / "simulation_metrics.json"
    metrics_path.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")

    if perfetto:
        export_perfetto_trace(instructions, output_dir / "perfetto_trace.json", config.clock_hz)

    return metrics
