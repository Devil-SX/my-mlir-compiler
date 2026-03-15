from __future__ import annotations

from pathlib import Path


def _require_onnx():
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as exc:
        raise RuntimeError(
            "The 'onnx' package is required to generate sample models. "
            "Run 'uv sync' once network access is available."
        ) from exc
    return onnx, TensorProto, helper, numpy_helper


def _save_model(model, path: Path) -> Path:
    import onnx

    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)
    return path


def _build_resnet_mini(path: Path) -> Path:
    _, TensorProto, helper, numpy_helper = _require_onnx()
    import numpy as np

    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])

    conv_w = numpy_helper.from_array(
        np.linspace(-0.5, 0.5, 4 * 3 * 3 * 3, dtype=np.float32).reshape(4, 3, 3, 3),
        name="conv_w",
    )
    conv_b = numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="conv_b")
    bn_scale = numpy_helper.from_array(np.ones((4,), dtype=np.float32), name="bn_scale")
    bn_bias = numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="bn_bias")
    bn_mean = numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="bn_mean")
    bn_var = numpy_helper.from_array(np.ones((4,), dtype=np.float32), name="bn_var")
    gemm_w = numpy_helper.from_array(
        np.linspace(-0.25, 0.25, 8, dtype=np.float32).reshape(4, 2),
        name="gemm_w",
    )
    gemm_b = numpy_helper.from_array(np.array([0.1, -0.2], dtype=np.float32), name="gemm_b")

    nodes = [
        helper.make_node("Conv", ["input", "conv_w", "conv_b"], ["conv"], name="conv", kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node(
            "BatchNormalization",
            ["conv", "bn_scale", "bn_bias", "bn_mean", "bn_var"],
            ["bn"],
            name="batchnorm",
            epsilon=1e-5,
        ),
        helper.make_node("Relu", ["bn"], ["relu"], name="relu"),
        helper.make_node("GlobalAveragePool", ["relu"], ["gap"], name="gap"),
        helper.make_node("Flatten", ["gap"], ["flat"], name="flatten", axis=1),
        helper.make_node("Gemm", ["flat", "gemm_w", "gemm_b"], ["output"], name="head"),
    ]

    graph = helper.make_graph(
        nodes,
        "resnet_mini",
        [x],
        [y],
        initializer=[conv_w, conv_b, bn_scale, bn_bias, bn_mean, bn_var, gemm_w, gemm_b],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)])
    return _save_model(model, path)


def _build_vit_mini(path: Path) -> Path:
    _, TensorProto, helper, numpy_helper = _require_onnx()
    import numpy as np

    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4, 8])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 8])

    def weight(name: str, rows: int, cols: int, start: float) -> object:
        values = np.linspace(start, start + 0.2, rows * cols, dtype=np.float32).reshape(rows, cols)
        return numpy_helper.from_array(values, name=name)

    wq = weight("wq", 8, 8, -0.1)
    wk = weight("wk", 8, 8, 0.0)
    wv = weight("wv", 8, 8, 0.1)
    scale = numpy_helper.from_array(np.ones((8,), dtype=np.float32), name="ln_scale")
    bias = numpy_helper.from_array(np.zeros((8,), dtype=np.float32), name="ln_bias")

    nodes = [
        helper.make_node("MatMul", ["input", "wq"], ["q"], name="q_proj"),
        helper.make_node("MatMul", ["input", "wk"], ["k"], name="k_proj"),
        helper.make_node("MatMul", ["input", "wv"], ["v"], name="v_proj"),
        helper.make_node("Transpose", ["k"], ["k_t"], name="k_transpose", perm=[0, 2, 1]),
        helper.make_node("MatMul", ["q", "k_t"], ["scores"], name="attention_scores"),
        helper.make_node("Softmax", ["scores"], ["probs"], name="attention_softmax", axis=-1),
        helper.make_node("MatMul", ["probs", "v"], ["context"], name="attention_context"),
        helper.make_node(
            "LayerNormalization",
            ["context", "ln_scale", "ln_bias"],
            ["output"],
            name="layernorm",
            axis=-1,
            epsilon=1e-5,
        ),
    ]

    graph = helper.make_graph(
        nodes,
        "vit_mini",
        [x],
        [y],
        initializer=[wq, wk, wv, scale, bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)])
    return _save_model(model, path)


def generate_sample_models(output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "resnet_mini": _build_resnet_mini(output_dir / "resnet_mini.onnx"),
        "vit_mini": _build_vit_mini(output_dir / "vit_mini.onnx"),
    }
