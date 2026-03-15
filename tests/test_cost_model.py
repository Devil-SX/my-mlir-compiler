from my_mlir_compiler.compiler import _broadcast_shapes, _elementwise_macs, _resolve_reshape_shape


def test_elementwise_macs_counts_all_outputs() -> None:
    assert _elementwise_macs([[2, 3], [4]]) == 10


def test_broadcast_shapes_matches_numpy_style_rules() -> None:
    assert _broadcast_shapes([1, 197, 192], [192]) == [1, 197, 192]
    assert _broadcast_shapes([12, 197, 197], [1, 1, 197]) == [12, 197, 197]


def test_resolve_reshape_shape_handles_infer_dim() -> None:
    assert _resolve_reshape_shape([1, 197, 192], [197, -1]) == [197, 192]
