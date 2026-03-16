from __future__ import annotations

import json
from pathlib import Path

import pytest


pytest.importorskip("onnx")

from my_mlir_compiler.compiler import compile_onnx_to_isa
from my_mlir_compiler.config import HardwareConfig
from my_mlir_compiler.sample_models import generate_sample_models
from my_mlir_compiler.simulator import simulate_trace


@pytest.mark.parametrize("model_name", ["resnet_mini", "vit_mini"])
def test_compile_and_simulate_sample_models(tmp_path: Path, model_name: str) -> None:
    models = generate_sample_models(tmp_path / "models")
    output_dir = tmp_path / "out" / model_name

    artifacts = compile_onnx_to_isa(models[model_name], output_dir, HardwareConfig())
    metrics = simulate_trace(artifacts.instructions, output_dir, HardwareConfig(), perfetto=True)

    assert artifacts.instructions
    assert artifacts.mlir_path.exists()
    assert artifacts.trace_path.exists()
    assert artifacts.summary_path.exists()
    assert (output_dir / "simulation_metrics.json").exists()
    assert (output_dir / "perfetto_trace.json").exists()
    assert metrics.instruction_count == len(artifacts.instructions)
    assert metrics.total_cycles > 0
    assert metrics.total_dram_bytes_read >= 0
    assert metrics.total_sram_bytes_written >= 0
    assert 0.0 <= metrics.average_cache_hit_rate <= 1.0
    assert 0.0 <= metrics.average_lane_utilization <= 1.0
    assert "compute" in metrics.stage_cycle_breakdown
    assert "dma_read" in metrics.stage_cycle_breakdown
    assert "dma_write" in metrics.stage_cycle_breakdown
    # Energy model validation
    assert metrics.total_energy_pj > 0
    assert metrics.energy_compute_pj >= 0
    assert metrics.energy_sram_pj >= 0
    assert metrics.energy_dram_pj >= 0
    assert abs(metrics.total_energy_pj - (metrics.energy_compute_pj + metrics.energy_sram_pj + metrics.energy_dram_pj + len(artifacts.instructions) * 10.0)) < 1.0
    assert len(metrics.energy_breakdown_by_category) > 0
    # Pipeline model validation
    assert metrics.total_stall_cycles >= 0
    assert metrics.total_bubble_cycles >= 0
    assert 0.0 <= metrics.pipeline_efficiency <= 1.0
    # Verify instructions have pipeline timing
    for inst in artifacts.instructions:
        assert inst.pipeline_end_cycle >= inst.pipeline_start_cycle
        assert inst.stall_cycles >= 0
    # Data reuse analysis validation
    assert metrics.average_data_reuse_factor >= 1.0
    assert metrics.overall_arithmetic_intensity >= 0.0
    # Compute instructions should have meaningful reuse
    compute_insts = [i for i in artifacts.instructions if i.macs > 0]
    assert all(i.data_reuse_factor >= 1.0 for i in compute_insts)
    assert all(i.arithmetic_intensity >= 0.0 for i in compute_insts)
    # Bus contention model validation
    assert metrics.total_contention_cycles >= 0
    assert metrics.total_sram_bank_conflicts >= 0
    assert 0.0 <= metrics.dram_bandwidth_utilization <= 1.0
    for inst in artifacts.instructions:
        assert inst.contention_cycles >= 0
        assert inst.sram_bank_conflicts >= 0
    assert artifacts.summary["unknown_shape_outputs"] == 0
    assert artifacts.summary["num_micro_ops"] >= artifacts.summary["num_nodes"]
    # Fusion pass validation
    assert "fused_ops" in artifacts.summary
    assert artifacts.summary["fused_ops"] >= 0
    if model_name == "resnet_mini":
        # Conv+BN+ReLU should be fused (2 ops absorbed)
        assert artifacts.summary["fused_ops"] == 2
        assert "conv" in artifacts.summary.get("fusion_log", {})
    assert any(instruction.opcode.endswith("_TILE") or instruction.opcode.startswith("DMA_") for instruction in artifacts.instructions)

    trace = json.loads((output_dir / "perfetto_trace.json").read_text(encoding="utf-8"))
    thread_names = {
        event["args"]["name"]
        for event in trace["traceEvents"]
        if event.get("ph") == "M" and event.get("name") == "thread_name"
    }
    assert thread_names == {"Dispatch", "Stall", "DMA Read", "DMA Write", "SRAM", "Compute", "Blocks"}

    # Roofline analysis validation
    assert (output_dir / "roofline.json").exists()
    roofline = metrics.roofline
    assert roofline is not None
    assert roofline.peak_compute_gflops > 0
    assert roofline.peak_memory_bw_gbs > 0
    assert roofline.ridge_point > 0
    assert len(roofline.points) > 0
    assert len(roofline.category_summary) > 0
    assert roofline.compute_bound_fraction + roofline.memory_bound_fraction == 1.0
    for point in roofline.points:
        assert point.boundedness in ("compute-bound", "memory-bound")
        assert 0.0 <= point.efficiency <= 1.0
