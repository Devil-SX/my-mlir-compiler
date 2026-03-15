"""Roofline model analysis for hardware performance characterization.

Generates roofline data that plots each instruction/operator against the
hardware's theoretical performance ceilings. This reveals whether each
operation is compute-bound or memory-bound, and how close it gets to
the hardware's peak capability.

Reference: Williams, Waterman, Patterson. "Roofline: An Insightful Visual
Performance Model for Multicore Architectures." CACM 2009.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import log2
from pathlib import Path
import json

from .config import HardwareConfig
from .ir_types import IsaInstruction


@dataclass
class RooflinePoint:
    """A single point on the roofline chart."""
    name: str
    category: str
    arithmetic_intensity: float  # ops/byte
    attained_gflops: float      # actual performance
    peak_gflops: float          # theoretical peak for this op's precision
    memory_bw_gbs: float        # effective memory bandwidth (GB/s)
    peak_memory_bw_gbs: float   # peak memory bandwidth (GB/s)
    boundedness: str            # "compute-bound" or "memory-bound"
    efficiency: float           # attained / peak (0.0 - 1.0)
    macs: int = 0
    bytes_total: int = 0
    compute_cycles: int = 0


@dataclass
class RooflineAnalysis:
    """Complete roofline analysis for a compiled model."""
    # Hardware ceilings
    peak_compute_gflops: float
    peak_memory_bw_gbs: float
    ridge_point: float  # AI where compute = memory ceiling (ops/byte)

    # Per-operator points
    points: list[RooflinePoint] = field(default_factory=list)

    # Aggregated by category
    category_summary: dict[str, dict[str, float]] = field(default_factory=dict)

    # Overall
    overall_attained_gflops: float = 0.0
    overall_efficiency: float = 0.0
    compute_bound_fraction: float = 0.0
    memory_bound_fraction: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _compute_peak_gflops(config: HardwareConfig, quant_mult: float = 1.0) -> float:
    """Peak compute in GFLOPS (1 MAC = 2 FLOP: multiply + accumulate)."""
    peak_macs_per_cycle = config.compute_lanes * config.lane_width_macs * quant_mult
    peak_flops_per_second = peak_macs_per_cycle * 2.0 * config.clock_hz
    return peak_flops_per_second / 1e9


def _compute_peak_bw_gbs(config: HardwareConfig) -> float:
    """Peak DRAM bandwidth in GB/s."""
    return config.dram_bandwidth_bytes_per_cycle * config.clock_hz / 1e9


def analyze_roofline(
    instructions: list[IsaInstruction],
    config: HardwareConfig,
) -> RooflineAnalysis:
    """Build a roofline analysis from simulated instructions."""
    peak_gflops = _compute_peak_gflops(config)
    peak_bw_gbs = _compute_peak_bw_gbs(config)

    # Ridge point: AI where peak_compute = peak_bw * AI
    # => AI_ridge = peak_compute / peak_bw (in FLOP/byte)
    ridge_point = (peak_gflops * 1e9) / (peak_bw_gbs * 1e9) if peak_bw_gbs > 0 else 0.0

    points: list[RooflinePoint] = []
    category_macs: dict[str, int] = {}
    category_bytes: dict[str, int] = {}
    category_cycles: dict[str, int] = {}
    total_macs = 0
    total_cycles = 0

    for inst in instructions:
        if inst.macs <= 0 and inst.bytes_read + inst.bytes_written <= 0:
            continue

        bytes_total = inst.bytes_read + inst.bytes_written
        ai = inst.macs / bytes_total if bytes_total > 0 else 0.0

        # Attained performance: MACs done / time taken
        # 1 MAC = 2 FLOP
        flops = inst.macs * 2.0
        cycles = max(1, inst.compute_cycles + inst.memory_cycles)
        seconds = cycles / config.clock_hz
        attained_gflops = (flops / seconds) / 1e9 if seconds > 0 else 0.0

        # Effective memory bandwidth
        mem_seconds = max(1, inst.memory_cycles) / config.clock_hz
        effective_bw_gbs = (bytes_total / mem_seconds) / 1e9 if mem_seconds > 0 else 0.0

        # Roofline ceiling at this AI
        # The achievable performance is min(peak_compute, peak_bw * AI)
        memory_ceiling_gflops = peak_bw_gbs * ai * 2.0  # *2 for FLOP/MAC
        ceiling = min(peak_gflops, memory_ceiling_gflops)
        boundedness = "compute-bound" if ai >= ridge_point else "memory-bound"
        efficiency = attained_gflops / ceiling if ceiling > 0 else 0.0

        points.append(RooflinePoint(
            name=f"{inst.node_name}:{inst.opcode}",
            category=inst.category,
            arithmetic_intensity=ai,
            attained_gflops=attained_gflops,
            peak_gflops=ceiling,
            memory_bw_gbs=effective_bw_gbs,
            peak_memory_bw_gbs=peak_bw_gbs,
            boundedness=boundedness,
            efficiency=min(1.0, efficiency),
            macs=inst.macs,
            bytes_total=bytes_total,
            compute_cycles=inst.compute_cycles,
        ))

        cat = inst.category
        category_macs[cat] = category_macs.get(cat, 0) + inst.macs
        category_bytes[cat] = category_bytes.get(cat, 0) + bytes_total
        category_cycles[cat] = category_cycles.get(cat, 0) + cycles
        total_macs += inst.macs
        total_cycles += cycles

    # Category summary
    category_summary: dict[str, dict[str, float]] = {}
    for cat in category_macs:
        cat_ai = category_macs[cat] / max(1, category_bytes[cat])
        cat_flops = category_macs[cat] * 2.0
        cat_seconds = category_cycles[cat] / config.clock_hz
        cat_gflops = (cat_flops / cat_seconds) / 1e9 if cat_seconds > 0 else 0.0
        cat_ceiling = min(peak_gflops, peak_bw_gbs * cat_ai * 2.0)
        category_summary[cat] = {
            "arithmetic_intensity": cat_ai,
            "attained_gflops": min(cat_gflops, cat_ceiling) if cat_ceiling > 0 else cat_gflops,
            "ceiling_gflops": cat_ceiling,
            "efficiency": min(1.0, cat_gflops / cat_ceiling) if cat_ceiling > 0 else 0.0,
            "boundedness": "compute-bound" if cat_ai >= ridge_point else "memory-bound",
            "total_macs": category_macs[cat],
            "total_bytes": category_bytes[cat],
        }

    # Overall
    overall_seconds = total_cycles / config.clock_hz if total_cycles > 0 else 1.0
    overall_gflops = (total_macs * 2.0 / overall_seconds) / 1e9
    overall_ai = total_macs / max(1, sum(category_bytes.values()))
    overall_ceiling = min(peak_gflops, peak_bw_gbs * overall_ai * 2.0)

    compute_bound_count = sum(1 for p in points if p.boundedness == "compute-bound")
    memory_bound_count = sum(1 for p in points if p.boundedness == "memory-bound")
    total_points = max(1, len(points))

    return RooflineAnalysis(
        peak_compute_gflops=peak_gflops,
        peak_memory_bw_gbs=peak_bw_gbs,
        ridge_point=ridge_point,
        points=points,
        category_summary=category_summary,
        overall_attained_gflops=overall_gflops,
        overall_efficiency=overall_gflops / overall_ceiling if overall_ceiling > 0 else 0.0,
        compute_bound_fraction=compute_bound_count / total_points,
        memory_bound_fraction=memory_bound_count / total_points,
    )


def format_roofline_ascii(analysis: RooflineAnalysis, width: int = 72) -> str:
    """Render a text-based roofline summary."""
    lines: list[str] = []
    lines.append("=" * width)
    lines.append("ROOFLINE MODEL ANALYSIS".center(width))
    lines.append("=" * width)

    lines.append(f"  Peak Compute:    {analysis.peak_compute_gflops:>10.1f} GFLOPS")
    lines.append(f"  Peak Memory BW:  {analysis.peak_memory_bw_gbs:>10.1f} GB/s")
    lines.append(f"  Ridge Point:     {analysis.ridge_point:>10.1f} ops/byte")
    lines.append(f"  Overall Perf:    {analysis.overall_attained_gflops:>10.3f} GFLOPS ({analysis.overall_efficiency:.1%} of ceiling)")
    lines.append(f"  Compute-bound:   {analysis.compute_bound_fraction:>10.1%} of ops")
    lines.append(f"  Memory-bound:    {analysis.memory_bound_fraction:>10.1%} of ops")
    lines.append("")

    # Category summary table
    lines.append("  Category                  AI (ops/B)   Attained   Ceiling  Eff%  Bound")
    lines.append("  " + "-" * (width - 4))
    for cat, info in sorted(analysis.category_summary.items()):
        bound_tag = "C" if info["boundedness"] == "compute-bound" else "M"
        lines.append(
            f"  {cat:<26s} {info['arithmetic_intensity']:>8.2f}   "
            f"{info['attained_gflops']:>8.3f}   {info['ceiling_gflops']:>7.1f}  "
            f"{info['efficiency']:>4.1%}  [{bound_tag}]"
        )
    lines.append("")

    # Top ops by inefficiency
    sorted_points = sorted(
        [p for p in analysis.points if p.macs > 0],
        key=lambda p: p.efficiency,
    )
    lines.append("  Least efficient ops (bottlenecks):")
    for p in sorted_points[:5]:
        bound_tag = "C" if p.boundedness == "compute-bound" else "M"
        lines.append(
            f"    {p.name:<40s} AI={p.arithmetic_intensity:>6.2f}  "
            f"{p.efficiency:>5.1%} [{bound_tag}]"
        )

    lines.append("=" * width)
    return "\n".join(lines)


def export_roofline(
    analysis: RooflineAnalysis,
    output_path: Path,
) -> None:
    """Export roofline analysis as JSON for external visualization."""
    output_path.write_text(
        json.dumps(analysis.to_dict(), indent=2),
        encoding="utf-8",
    )
