from __future__ import annotations

import argparse
from pathlib import Path
import json

from .compiler import compile_onnx_to_isa, load_trace
from .config import HardwareConfig, resolve_mlir_pythonpath
from .onnx_models import MODEL_SOURCES, download_model, list_model_sources
from .sample_models import generate_sample_models
from .simulator import simulate_trace


def _default_output_dir(project_root: Path, model_name: str) -> Path:
    return project_root / "out" / model_name


def _hardware_config_from_args(args: argparse.Namespace) -> HardwareConfig:
    return HardwareConfig(
        max_search_candidates=getattr(args, "max_search_candidates", HardwareConfig().max_search_candidates)
    )


def _resolve_model_path(project_root: Path, model: str) -> tuple[str, Path]:
    candidate = Path(model)
    if candidate.exists():
        return candidate.stem, candidate.resolve()
    project_relative = (project_root / model).resolve()
    if project_relative.exists():
        return project_relative.stem, project_relative
    if model in MODEL_SOURCES:
        path = download_model(model, project_root / "models")
        return model, path
    raise FileNotFoundError(f"Unknown model '{model}'. Use fetch-models or pass a local ONNX file path.")


def cmd_fetch_models(args: argparse.Namespace) -> int:
    project_root = Path(args.project_root).resolve()
    for source in list_model_sources():
        path = download_model(source.name, project_root / "models")
        print(f"{source.name}: {path}")
    return 0


def cmd_list_models(_: argparse.Namespace) -> int:
    for source in list_model_sources():
        print(f"{source.name}\t{source.repo_id}\t{source.filename}")
    return 0


def cmd_generate_samples(args: argparse.Namespace) -> int:
    project_root = Path(args.project_root).resolve()
    created = generate_sample_models(project_root / "models" / "samples")
    for name, path in created.items():
        print(f"{name}: {path}")
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    project_root = Path(args.project_root).resolve()
    model_name, model_path = _resolve_model_path(project_root, args.model)
    output_dir = Path(args.output_dir).resolve() if args.output_dir else _default_output_dir(project_root, model_name)
    artifacts = compile_onnx_to_isa(model_path, output_dir, _hardware_config_from_args(args))
    print(json.dumps(artifacts.summary, indent=2))
    print(f"MLIR: {artifacts.mlir_path}")
    print(f"ISA trace: {artifacts.trace_path}")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).resolve()
    trace_path = Path(args.trace).resolve()
    metrics = simulate_trace(load_trace(trace_path), output_dir, _hardware_config_from_args(args), perfetto=not args.no_perfetto)
    print(json.dumps(metrics.to_dict(), indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    project_root = Path(args.project_root).resolve()
    model_name, model_path = _resolve_model_path(project_root, args.model)
    output_dir = Path(args.output_dir).resolve() if args.output_dir else _default_output_dir(project_root, model_name)
    config = _hardware_config_from_args(args)
    artifacts = compile_onnx_to_isa(model_path, output_dir, config)
    metrics = simulate_trace(artifacts.instructions, output_dir, config, perfetto=not args.no_perfetto)
    result = {
        "compile_summary": artifacts.summary,
        "simulation_metrics": metrics.to_dict(),
        "mlir_pythonpath": str(resolve_mlir_pythonpath()),
    }
    print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lightweight MLIR compiler for ONNX vision models")
    parser.add_argument(
        "--project-root",
        default=Path(__file__).resolve().parents[2],
        help="Project root directory",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-models", help="List predefined online ONNX models").set_defaults(func=cmd_list_models)
    subparsers.add_parser("fetch-models", help="Download all predefined ONNX models").set_defaults(func=cmd_fetch_models)
    subparsers.add_parser(
        "generate-samples",
        help="Generate tiny local ONNX models for offline end-to-end validation",
    ).set_defaults(func=cmd_generate_samples)

    compile_parser = subparsers.add_parser("compile", help="Compile an ONNX model to MLIR + pseudo ISA")
    compile_parser.add_argument("--model", required=True, help="Predefined model name or local ONNX path")
    compile_parser.add_argument("--output-dir", default=None, help="Output directory")
    compile_parser.add_argument("--max-search-candidates", type=int, default=HardwareConfig().max_search_candidates, help="Search budget for lowering schedules")
    compile_parser.set_defaults(func=cmd_compile)

    simulate_parser = subparsers.add_parser("simulate", help="Simulate a previously generated ISA trace")
    simulate_parser.add_argument("--trace", required=True, help="Path to isa_trace.jsonl")
    simulate_parser.add_argument("--output-dir", required=True, help="Output directory for metrics")
    simulate_parser.add_argument("--no-perfetto", action="store_true", help="Disable Perfetto trace export")
    simulate_parser.add_argument("--max-search-candidates", type=int, default=HardwareConfig().max_search_candidates, help="Hardware config compatibility knob")
    simulate_parser.set_defaults(func=cmd_simulate)

    run_parser = subparsers.add_parser("run", help="Compile and simulate in one step")
    run_parser.add_argument("--model", required=True, help="Predefined model name or local ONNX path")
    run_parser.add_argument("--output-dir", default=None, help="Output directory")
    run_parser.add_argument("--no-perfetto", action="store_true", help="Disable Perfetto trace export")
    run_parser.add_argument("--max-search-candidates", type=int, default=HardwareConfig().max_search_candidates, help="Search budget for lowering schedules")
    run_parser.set_defaults(func=cmd_run)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
