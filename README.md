# my-mlir-compiler

`my-mlir-compiler` is a lightweight educational compiler stack built in Python with `uv`.
It downloads small ONNX vision models, lifts their graphs into a simple MLIR module,
lowers that MLIR-stage representation into a pseudo ISA trace, and runs a hardware-style
simulator over the trace to produce latency and memory metrics plus a Perfetto-compatible
timeline.

## Scope

This project is intentionally an MVP:

- It supports ONNX graph inspection and compilation for lightweight ViT and ResNet models.
- It uses MLIR as an explicit intermediate representation stage.
- It lowers to a custom pseudo ISA for hardware cost modeling and tracing.
- It simulates performance, not numerical correctness.

## Layout

- `src/my_mlir_compiler/onnx_models.py`: model registry and download helpers
- `src/my_mlir_compiler/compiler.py`: ONNX -> MLIR -> pseudo ISA pipeline
- `src/my_mlir_compiler/simulator.py`: ISA trace simulator and metrics
- `src/my_mlir_compiler/perfetto.py`: Perfetto-compatible trace export
- `src/my_mlir_compiler/cli.py`: CLI entrypoints

## Prerequisites

- `uv`
- local MLIR build tree at `/home/sdu/llvm-project/build`

The compiler auto-discovers MLIR Python bindings from:

- `MY_MLIR_COMPILER_MLIR_PYTHONPATH`
- `/home/sdu/llvm-project/build/tools/mlir/python_packages/mlir_core`

## Quick start

```bash
cd /home/sdu/mlir/my-mlir-compiler
uv sync
uv run my-mlir-compiler fetch-models
uv run my-mlir-compiler run --model vit_tiny
uv run my-mlir-compiler run --model resnet18
```

If the network is unavailable, generate tiny local ONNX models and run the same
pipeline offline:

```bash
cd /home/sdu/mlir/my-mlir-compiler
uv sync
uv run my-mlir-compiler generate-samples
uv run my-mlir-compiler run --model models/samples/vit_mini.onnx
uv run my-mlir-compiler run --model models/samples/resnet_mini.onnx
```

Outputs land in `out/<model-name>/`:

- `model.mlir`
- `isa_trace.jsonl`
- `compile_summary.json`
- `simulation_metrics.json`
- `perfetto_trace.json`

## Notes

- Perfetto can open the generated `perfetto_trace.json` as a Chrome trace JSON.
- Unknown ONNX operators are preserved as generic MLIR ops and lowered to a generic ISA op.
- This project is designed for structure/cost exploration, not inference validation.
- Online model sources are:
  - `https://huggingface.co/onnx-community/vit-tiny-patch16-224-ONNX`
  - `https://huggingface.co/Xenova/resnet-18`
