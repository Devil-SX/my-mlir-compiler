from my_mlir_compiler.compiler import _broadcast_shapes, _compute_reuse_hit_rate, _elementwise_macs, _resolve_reshape_shape
from my_mlir_compiler.config import HardwareConfig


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
