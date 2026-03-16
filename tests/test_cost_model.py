from my_mlir_compiler.compiler import _apply_fusion_passes, _broadcast_shapes, _compute_reuse_hit_rate, _dtype_multipliers, _elementwise_macs, _estimate_tiled_cycles, _make_instruction, _resolve_reshape_shape
from my_mlir_compiler.ir_types import MlirOpRecord
from my_mlir_compiler.config import HardwareConfig
from my_mlir_compiler.ir_types import dtype_category


def test_elementwise_macs_counts_all_outputs() -> None:
    assert _elementwise_macs([[2, 3], [4]]) == 10


def test_broadcast_shapes_matches_numpy_style_rules() -> None:
    assert _broadcast_shapes([1, 197, 192], [192]) == [1, 197, 192]
    assert _broadcast_shapes([12, 197, 197], [1, 1, 197]) == [12, 197, 197]


def test_resolve_reshape_shape_handles_infer_dim() -> None:
    assert _resolve_reshape_shape([1, 197, 192], [197, -1]) == [197, 192]


def test_reuse_analysis_conv_tile_fits_sram() -> None:
    config = HardwareConfig()
    hr, rf, ai = _compute_reuse_hit_rate(
        bytes_read=28 * 64 * 3 * 3 * 4 + 128 * 64 * 3 * 3 * 4,
        bytes_written=28 * 128 * 4,
        macs=28 * 128 * 64 * 3 * 3,
        category="compute.conv",
        config=config,
        attributes={"tile_shape": [28, 128, 64, 3, 3]},
    )
    assert hr > 0.9, f"Expected high hit rate for fitting tile, got {hr}"
    assert rf > 10.0, f"Expected high reuse for conv, got {rf}"
    assert ai > 1.0, f"Expected AI > 1 for compute-bound conv, got {ai}"


def test_reuse_analysis_dma_ops_no_reuse() -> None:
    config = HardwareConfig()
    hr, rf, ai = _compute_reuse_hit_rate(
        bytes_read=1024,
        bytes_written=1024,
        macs=0,
        category="dataflow",
        config=config,
        attributes={"kind": "tile_prefetch"},
    )
    assert hr == 0.0
    assert rf == 1.0


def test_reuse_analysis_large_working_set_degrades() -> None:
    config = HardwareConfig()
    # Working set much larger than SRAM
    hr, rf, ai = _compute_reuse_hit_rate(
        bytes_read=config.sram_capacity_bytes * 4,
        bytes_written=config.sram_capacity_bytes,
        macs=1000,
        category="compute.elementwise",
        config=config,
        attributes={},
    )
    assert hr < 0.1, f"Expected low hit rate for oversized working set, got {hr}"


def test_dtype_category_classification() -> None:
    assert dtype_category("f32") == "fp32"
    assert dtype_category("float16") == "fp16"
    assert dtype_category("bf16") == "bf16"
    assert dtype_category("int8") == "int8"
    assert dtype_category("i8") == "int8"
    assert dtype_category("float64") == "fp64"


def test_int8_throughput_4x_fp32() -> None:
    config = HardwareConfig()
    fp32_mult, fp32_energy = _dtype_multipliers(["f32", "f32"], config)
    int8_mult, int8_energy = _dtype_multipliers(["i8", "i8"], config)

    assert int8_mult == 4.0 * fp32_mult, "INT8 should have 4x throughput vs FP32"
    assert int8_energy < fp32_energy, "INT8 MAC should be cheaper than FP32"


def test_fp16_throughput_2x_fp32() -> None:
    config = HardwareConfig()
    fp32_mult, fp32_energy = _dtype_multipliers(["f32"], config)
    fp16_mult, fp16_energy = _dtype_multipliers(["f16", "f16"], config)

    assert fp16_mult == 2.0 * fp32_mult, "FP16 should have 2x throughput vs FP32"
    assert fp16_energy < fp32_energy, "FP16 MAC should be cheaper than FP32"


def test_quantized_instruction_fewer_compute_cycles() -> None:
    config = HardwareConfig()
    macs = 1024 * 1024  # 1M MACs

    fp32_inst = _make_instruction(
        opcode="MATMUL_TILE", node_name="test", source_op_type="MatMul",
        block_name="test", inputs=["a", "b"], outputs=["c"],
        input_shapes=[[1024, 1024], [1024, 1024]], output_shapes=[[1024, 1024]],
        input_dtypes=["f32", "f32"], output_dtypes=["f32"],
        bytes_read=1024*1024*4*2, bytes_written=1024*1024*4,
        macs=macs, category="compute.matmul", config=config,
    )
    int8_inst = _make_instruction(
        opcode="MATMUL_TILE", node_name="test", source_op_type="MatMul",
        block_name="test", inputs=["a", "b"], outputs=["c"],
        input_shapes=[[1024, 1024], [1024, 1024]], output_shapes=[[1024, 1024]],
        input_dtypes=["i8", "i8"], output_dtypes=["i8"],
        bytes_read=1024*1024*1*2, bytes_written=1024*1024*1,
        macs=macs, category="compute.matmul", config=config,
    )

    # INT8 should have ~4x fewer compute cycles for same MACs
    assert int8_inst.compute_cycles < fp32_inst.compute_cycles
    assert fp32_inst.compute_cycles >= 4 * int8_inst.compute_cycles - 1  # allow rounding

    # INT8 should use less energy
    assert int8_inst.energy_compute_pj < fp32_inst.energy_compute_pj

    # INT8 should transfer fewer bytes (1 byte vs 4 bytes per element)
    assert int8_inst.bytes_read < fp32_inst.bytes_read


def test_double_buffer_overlaps_dma_and_compute() -> None:
    config = HardwareConfig()
    # Build 3 tile groups: each is DMA_LOAD + COMPUTE + DMA_STORE
    instructions = []
    for i in range(3):
        load = _make_instruction(
            opcode="DMA_LOAD", node_name=f"tile_{i}", source_op_type="Conv",
            block_name="test", inputs=["x"], outputs=[f"buf_{i}"],
            input_shapes=[[64, 64]], output_shapes=[[64, 64]],
            input_dtypes=["f32"], output_dtypes=["f32"],
            bytes_read=64*64*4, bytes_written=64*64*4,
            macs=0, category="dataflow", config=config,
            attributes={"kind": "tile_prefetch"},
        )
        compute = _make_instruction(
            opcode="CONV_TILE", node_name=f"tile_{i}", source_op_type="Conv",
            block_name="test", inputs=["x", "w"], outputs=[f"out_{i}"],
            input_shapes=[[64, 64], [64, 64]], output_shapes=[[64, 64]],
            input_dtypes=["f32", "f32"], output_dtypes=["f32"],
            bytes_read=64*64*4*2, bytes_written=64*64*4,
            macs=64*64*64, category="compute.conv", config=config,
            attributes={"tile_shape": [64, 64, 64, 1, 1]},
        )
        store = _make_instruction(
            opcode="DMA_STORE", node_name=f"tile_{i}", source_op_type="Conv",
            block_name="test", inputs=[f"out_{i}"], outputs=[f"out_{i}"],
            input_shapes=[[64, 64]], output_shapes=[[64, 64]],
            input_dtypes=["f32"], output_dtypes=["f32"],
            bytes_read=64*64*4, bytes_written=64*64*4,
            macs=0, category="dataflow", config=config,
            attributes={"kind": "tile_commit"},
        )
        instructions.extend([load, compute, store])

    serial = _estimate_tiled_cycles(instructions, double_buffer=False, config=config)
    pipelined = _estimate_tiled_cycles(instructions, double_buffer=True, config=config)

    # Double-buffered should be significantly faster than serial
    assert pipelined < serial, f"Expected pipelined ({pipelined}) < serial ({serial})"
    # With 3 tiles, savings should be meaningful (at least 20% faster)
    speedup = serial / pipelined
    assert speedup > 1.2, f"Expected speedup > 1.2, got {speedup:.2f}"


def test_conv_bn_relu_fusion() -> None:
    ops = [
        MlirOpRecord(
            name="conv", op_type="Conv",
            inputs=["x", "w"], outputs=["conv_out"],
            input_shapes=[[1, 3, 8, 8], [4, 3, 3, 3]],
            output_shapes=[[1, 4, 8, 8]],
            input_dtypes=["f32", "f32"], output_dtypes=["f32"],
            attributes={"kernel_shape": [3, 3]},
        ),
        MlirOpRecord(
            name="bn", op_type="BatchNormalization",
            inputs=["conv_out", "s", "b", "m", "v"], outputs=["bn_out"],
            input_shapes=[[1, 4, 8, 8], [4], [4], [4], [4]],
            output_shapes=[[1, 4, 8, 8]],
            input_dtypes=["f32"] * 5, output_dtypes=["f32"],
        ),
        MlirOpRecord(
            name="relu", op_type="Relu",
            inputs=["bn_out"], outputs=["relu_out"],
            input_shapes=[[1, 4, 8, 8]],
            output_shapes=[[1, 4, 8, 8]],
            input_dtypes=["f32"], output_dtypes=["f32"],
        ),
    ]
    fused, log = _apply_fusion_passes(ops)
    assert len(fused) == 1, f"Expected 1 fused op, got {len(fused)}"
    assert fused[0].op_type == "Conv"
    assert fused[0].outputs == ["relu_out"]  # final output is ReLU's output
    assert fused[0].attributes.get("fused_bn") is True
    assert fused[0].attributes.get("fused_relu") is True
    assert fused[0].attributes.get("fusion") == "Conv+BN+ReLU"
    assert "conv" in log
    assert log["conv"] == ["conv", "bn", "relu"]


def test_no_fusion_when_multi_consumer() -> None:
    ops = [
        MlirOpRecord(
            name="conv", op_type="Conv",
            inputs=["x", "w"], outputs=["conv_out"],
            input_shapes=[[1, 3, 8, 8], [4, 3, 3, 3]],
            output_shapes=[[1, 4, 8, 8]],
            input_dtypes=["f32", "f32"], output_dtypes=["f32"],
        ),
        MlirOpRecord(
            name="relu", op_type="Relu",
            inputs=["conv_out"], outputs=["relu_out"],
            input_shapes=[[1, 4, 8, 8]],
            output_shapes=[[1, 4, 8, 8]],
            input_dtypes=["f32"], output_dtypes=["f32"],
        ),
        MlirOpRecord(
            name="add", op_type="Add",
            inputs=["conv_out", "relu_out"], outputs=["add_out"],  # conv_out has 2 consumers
            input_shapes=[[1, 4, 8, 8], [1, 4, 8, 8]],
            output_shapes=[[1, 4, 8, 8]],
            input_dtypes=["f32", "f32"], output_dtypes=["f32"],
        ),
    ]
    fused, log = _apply_fusion_passes(ops)
    # conv_out has 2 consumers (relu and add), so Conv+ReLU fusion should NOT happen
    assert len(fused) == 3, f"Expected no fusion (3 ops), got {len(fused)}"
