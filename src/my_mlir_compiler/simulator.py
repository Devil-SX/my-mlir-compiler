from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
import json

from .config import HardwareConfig
from .ir_types import IsaInstruction, dtype_nbytes
from .perfetto import export_perfetto_trace
from .roofline import RooflineAnalysis, analyze_roofline, export_roofline, format_roofline_ascii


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
    total_stall_cycles: int
    total_bubble_cycles: int
    pipeline_efficiency: float
    average_data_reuse_factor: float
    overall_arithmetic_intensity: float
    total_contention_cycles: int
    total_sram_bank_conflicts: int
    dram_bandwidth_utilization: float
    roofline: RooflineAnalysis | None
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
    total_stall_cycles = 0
    total_bubble_cycles = 0
    total_contention_cycles = 0
    total_sram_bank_conflicts = 0
    total_dram_busy_cycles = 0

    # Pipeline stage "available-at" cycle trackers.
    pipe_dispatch_ready = 0
    pipe_dma_read_ready = 0
    pipe_dma_write_ready = 0
    pipe_sram_ready = 0
    pipe_compute_ready = 0

    # Shared resource trackers for contention modeling.
    # DRAM port: tracks when the shared DRAM channel is free.
    dram_port_ready = 0
    # SRAM bus: tracks when the shared SRAM bus is free for DMA access.
    # (Compute unit has its own SRAM port, but DMA shares the bus.)
    sram_bus_ready = 0

    # Scoreboard: maps tensor name → cycle when that tensor is available.
    scoreboard: OrderedDict[str, int] = OrderedDict()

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

        # --- SRAM bank conflict modeling ---
        # When both compute and DMA access SRAM concurrently, bank conflicts
        # can arise. Model this as reduced effective SRAM bandwidth.
        bank_conflicts = 0
        contention_extra = 0
        if sram_cycles > 0 and compute_cycles > 0:
            # Compute and DMA both want SRAM — bandwidth is reduced.
            original_sram = sram_cycles
            sram_cycles = max(sram_cycles, int(sram_cycles / max(0.01, config.sram_contention_factor)))
            contention_extra += sram_cycles - original_sram

            # Estimate bank conflicts: when access pattern isn't spread across
            # all banks evenly, some lanes must wait.
            # Heuristic: conflict probability based on access-to-bank ratio.
            total_accesses = (sram_read + sram_write) // max(1, config.sram_bank_width_bytes)
            if total_accesses > config.sram_banks:
                conflict_probability = 1.0 - (config.sram_banks / total_accesses)
                bank_conflicts = int(conflict_probability * sram_cycles * 0.3)
                sram_cycles += bank_conflicts
                contention_extra += bank_conflicts

        # --- DRAM port contention ---
        # If both DMA read and write need the DRAM port, they must share it.
        dram_contention = 0
        if dram_read_cycles > 0 and dram_write_cycles > 0:
            if config.dram_ports < 2:
                # Single-port: reads and writes serialize with arbitration overhead.
                overlap_penalty = int(
                    min(dram_read_cycles, dram_write_cycles)
                    * (1.0 - config.dram_rw_overlap_efficiency)
                )
                dram_contention = overlap_penalty + config.bus_arbitration_cycles
                contention_extra += dram_contention

        total_contention_cycles += contention_extra
        total_sram_bank_conflicts += bank_conflicts

        dispatch_cycles = config.dispatch_cycles

        # --- Pipeline scheduling with data dependency ---
        dep_ready_cycle = 0
        for input_name in instruction.inputs:
            if input_name in scoreboard:
                dep_ready_cycle = max(dep_ready_cycle, scoreboard[input_name])

        dispatch_start = max(pipe_dispatch_ready, dep_ready_cycle)

        stall = 0
        if dep_ready_cycle > pipe_dispatch_ready:
            stall = dep_ready_cycle - pipe_dispatch_ready
            stall += config.raw_hazard_penalty_cycles
        total_stall_cycles += stall

        dispatch_end = dispatch_start + stall + dispatch_cycles
        pipe_dispatch_ready = dispatch_end

        # --- DRAM port-aware scheduling ---
        # DMA read and write must also wait for the shared DRAM port.
        dma_read_start = max(dispatch_end, pipe_dma_read_ready)
        if dram_read_cycles > 0:
            dma_read_start = max(dma_read_start, dram_port_ready)
        dma_read_end = dma_read_start + dram_read_cycles
        pipe_dma_read_ready = dma_read_end
        if dram_read_cycles > 0:
            dram_port_ready = dma_read_end

        dma_write_start = max(dispatch_end, pipe_dma_write_ready)
        if dram_write_cycles > 0:
            dma_write_start = max(dma_write_start, dram_port_ready)
            dma_write_start += dram_contention  # port arbitration delay
        dma_write_end = dma_write_start + dram_write_cycles
        pipe_dma_write_ready = dma_write_end
        if dram_write_cycles > 0:
            dram_port_ready = dma_write_end

        # SRAM bus contention: DMA SRAM access must wait for bus.
        sram_start = max(dispatch_end, pipe_sram_ready, sram_bus_ready)
        sram_end = sram_start + sram_cycles
        pipe_sram_ready = sram_end
        if sram_cycles > 0:
            sram_bus_ready = sram_end

        # Track total DRAM busy time for utilization.
        total_dram_busy_cycles += dram_read_cycles + dram_write_cycles

        # Compute must wait for all memory to finish AND compute unit to be free.
        mem_done = max(dma_read_end, dma_write_end, sram_end)
        compute_start = max(mem_done, pipe_compute_ready)

        bubble = max(0, compute_start - pipe_compute_ready)
        total_bubble_cycles += bubble

        compute_end = compute_start + compute_cycles
        pipe_compute_ready = compute_end

        # Update scoreboard: output tensors available when compute finishes.
        for output_name in instruction.outputs:
            scoreboard[output_name] = compute_end
            # Evict oldest entries when scoreboard is full.
            while len(scoreboard) > config.scoreboard_entries:
                scoreboard.popitem(last=False)

        # Total latency for this instruction (wall time from dispatch start to compute end).
        op_cycles = compute_end - dispatch_start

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

        stage_breakdown["dispatch"] += dispatch_cycles + stall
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
        instruction.stall_cycles = stall
        instruction.contention_cycles = contention_extra
        instruction.sram_bank_conflicts = bank_conflicts
        instruction.pipeline_start_cycle = dispatch_start
        instruction.pipeline_end_cycle = compute_end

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
                "stall_cycles": stall,
                "contention_cycles": contention_extra,
                "sram_bank_conflicts": bank_conflicts,
                "bubble_cycles": bubble,
                "dram_read_cycles": dram_read_cycles,
                "dram_write_cycles": dram_write_cycles,
                "sram_cycles": sram_cycles,
                "compute_cycles": compute_cycles,
                "pipeline_start": dispatch_start,
                "pipeline_end": compute_end,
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
                "data_reuse_factor": instruction.data_reuse_factor,
                "arithmetic_intensity": instruction.arithmetic_intensity,
            }
        )

    # Total wall-clock cycles = last compute end (pipeline-aware).
    total_cycles = pipe_compute_ready

    # Compute pipeline efficiency: ratio of useful compute cycles to total wall time.
    total_useful_compute = stage_breakdown["compute"]
    pipeline_efficiency = total_useful_compute / total_cycles if total_cycles > 0 else 0.0

    # Aggregate data reuse metrics.
    compute_instructions = [i for i in instructions if i.macs > 0]
    avg_reuse = (
        sum(i.data_reuse_factor for i in compute_instructions) / len(compute_instructions)
        if compute_instructions else 1.0
    )
    total_mem = total_bytes_read + total_bytes_written
    overall_ai = total_macs / total_mem if total_mem > 0 else 0.0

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
        total_stall_cycles=total_stall_cycles,
        total_bubble_cycles=total_bubble_cycles,
        pipeline_efficiency=pipeline_efficiency,
        average_data_reuse_factor=avg_reuse,
        overall_arithmetic_intensity=overall_ai,
        total_contention_cycles=total_contention_cycles,
        total_sram_bank_conflicts=total_sram_bank_conflicts,
        dram_bandwidth_utilization=(
            total_dram_busy_cycles / total_cycles if total_cycles > 0 else 0.0
        ),
        roofline=None,  # filled below
        opcode_histogram=histogram,
        stage_cycle_breakdown=stage_breakdown,
        instruction_reports=instruction_reports,
    )

    # Roofline analysis
    roofline = analyze_roofline(instructions, config)
    metrics.roofline = roofline
    export_roofline(roofline, output_dir / "roofline.json")

    metrics_path = output_dir / "simulation_metrics.json"
    metrics_path.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")

    if perfetto:
        export_perfetto_trace(instructions, output_dir / "perfetto_trace.json", config.clock_hz)

    return metrics
