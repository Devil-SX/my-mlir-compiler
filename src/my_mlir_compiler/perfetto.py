from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json

from .ir_types import IsaInstruction


TRACKS = [
    ("dispatch", 1, "Dispatch"),
    ("stall", 7, "Stall"),
    ("dma_read", 2, "DMA Read"),
    ("dma_write", 3, "DMA Write"),
    ("sram", 4, "SRAM"),
    ("compute", 5, "Compute"),
    ("block", 6, "Blocks"),
]

TRACK_IDS = {name: tid for name, tid, _ in TRACKS}

CATEGORY_COLORS = {
    "compute.conv": "rail_response",
    "compute.matmul": "cq_build_running",
    "compute.elementwise": "good",
    "dataflow": "thread_state_uninterruptible",
}

STAGE_COLORS = {
    "dispatch": "light_memory_dump",
    "stall": "terrible",
    "dma_read": "bad",
    "dma_write": "terrible",
    "sram": "olive",
    "compute": "good",
    "block": "generic_work",
}


def _cycles_to_us(cycles: int, clock_hz: int) -> float:
    return (cycles / clock_hz) * 1_000_000


def _stage_durations(instruction: IsaInstruction) -> dict[str, int]:
    stall_cycles = max(0, getattr(instruction, "stall_cycles", 0))
    total_known = instruction.memory_cycles + instruction.compute_cycles + stall_cycles
    dispatch_cycles = max(0, instruction.latency_cycles - total_known)
    return {
        "dispatch": dispatch_cycles,
        "stall": stall_cycles,
        "dma_read": max(0, instruction.dram_read_cycles),
        "dma_write": max(0, instruction.dram_write_cycles),
        "sram": max(0, instruction.memory_cycles - instruction.dram_read_cycles - instruction.dram_write_cycles),
        "compute": max(0, instruction.compute_cycles),
    }


def export_perfetto_trace(
    instructions: list[IsaInstruction],
    trace_path: Path,
    clock_hz: int,
) -> None:
    events: list[dict[str, object]] = []

    for _, tid, name in TRACKS:
        events.append(
            {
                "name": "thread_name",
                "ph": "M",
                "pid": 1,
                "tid": tid,
                "args": {"name": name},
            }
        )

    available_us = {name: 0.0 for name, _, _ in TRACKS}
    block_windows: dict[str, list[float]] = defaultdict(lambda: [float("inf"), 0.0])

    for instruction in instructions:
        durations = _stage_durations(instruction)

        dispatch_start = available_us["dispatch"]
        dispatch_dur_us = _cycles_to_us(durations["dispatch"], clock_hz)
        dispatch_end = dispatch_start + dispatch_dur_us
        available_us["dispatch"] = dispatch_end

        stall_start = dispatch_end
        stall_dur_us = _cycles_to_us(durations["stall"], clock_hz)
        stall_end = stall_start + stall_dur_us
        available_us["stall"] = stall_end

        after_dispatch = stall_end  # memory stages wait for stall to finish

        dma_read_start = max(after_dispatch, available_us["dma_read"])
        dma_read_dur_us = _cycles_to_us(durations["dma_read"], clock_hz)
        dma_read_end = dma_read_start + dma_read_dur_us
        available_us["dma_read"] = dma_read_end

        dma_write_start = max(after_dispatch, available_us["dma_write"])
        dma_write_dur_us = _cycles_to_us(durations["dma_write"], clock_hz)
        dma_write_end = dma_write_start + dma_write_dur_us
        available_us["dma_write"] = dma_write_end

        sram_start = max(after_dispatch, available_us["sram"])
        sram_dur_us = _cycles_to_us(durations["sram"], clock_hz)
        sram_end = sram_start + sram_dur_us
        available_us["sram"] = sram_end

        compute_start = max(dispatch_end, dma_read_end, dma_write_end, sram_end, available_us["compute"])
        compute_dur_us = _cycles_to_us(durations["compute"], clock_hz)
        compute_end = compute_start + compute_dur_us
        available_us["compute"] = compute_end

        stage_times = {
            "dispatch": (dispatch_start, dispatch_dur_us),
            "stall": (stall_start, stall_dur_us),
            "dma_read": (dma_read_start, dma_read_dur_us),
            "dma_write": (dma_write_start, dma_write_dur_us),
            "sram": (sram_start, sram_dur_us),
            "compute": (compute_start, compute_dur_us),
        }

        category_color = CATEGORY_COLORS.get(instruction.category, "generic_work")
        for stage_name in ("dispatch", "stall", "dma_read", "dma_write", "sram", "compute"):
            start_us, dur_us = stage_times[stage_name]
            if dur_us <= 0:
                continue
            args = {
                "node_name": instruction.node_name,
                "opcode": instruction.opcode,
                "source_op_type": instruction.source_op_type,
                "category": instruction.category,
                "bytes_read": instruction.bytes_read,
                "bytes_written": instruction.bytes_written,
                "cache_hit_rate": instruction.cache_hit_rate,
                "lane_utilization": instruction.lane_utilization,
                "throughput_factor": instruction.throughput_factor,
                "macs": instruction.macs,
                "dram_bytes_read": instruction.dram_bytes_read,
                "dram_bytes_written": instruction.dram_bytes_written,
                "sram_bytes_read": instruction.sram_bytes_read,
                "sram_bytes_written": instruction.sram_bytes_written,
                "energy_total_pj": instruction.energy_total_pj,
                "energy_compute_pj": instruction.energy_compute_pj,
                "energy_sram_pj": instruction.energy_sram_pj,
                "energy_dram_pj": instruction.energy_dram_pj,
                "data_reuse_factor": instruction.data_reuse_factor,
                "arithmetic_intensity": round(instruction.arithmetic_intensity, 2),
            }
            if stage_name in ("dispatch", "stall"):
                args = {
                    "node_name": instruction.node_name,
                    "opcode": instruction.opcode,
                    "source_op_type": instruction.source_op_type,
                    "stall_cycles": getattr(instruction, "stall_cycles", 0),
                }
            events.append(
                {
                    "name": f"{instruction.opcode}:{stage_name}",
                    "cat": stage_name,
                    "ph": "X",
                    "pid": 1,
                    "tid": TRACK_IDS[stage_name],
                    "ts": start_us,
                    "dur": dur_us,
                    "cname": STAGE_COLORS[stage_name] if stage_name != "compute" else category_color,
                    "args": args,
                }
            )

        block = instruction.block_name or instruction.node_name
        block_start = min(ts for ts, dur in stage_times.values() if dur > 0)
        block_end = max(ts + dur for ts, dur in stage_times.values())
        window = block_windows[block]
        window[0] = min(window[0], block_start)
        window[1] = max(window[1], block_end)

    for block, (start_us, end_us) in block_windows.items():
        if start_us == float("inf") or end_us <= start_us:
            continue
        events.append(
            {
                "name": block,
                "cat": "block",
                "ph": "X",
                "pid": 1,
                "tid": TRACK_IDS["block"],
                "ts": start_us,
                "dur": end_us - start_us,
                "cname": STAGE_COLORS["block"],
                "args": {"block": block},
            }
        )

    trace = {
        "displayTimeUnit": "ms",
        "traceEvents": events,
    }
    trace_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
