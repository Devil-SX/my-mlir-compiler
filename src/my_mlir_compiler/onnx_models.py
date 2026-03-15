from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSource:
    name: str
    repo_id: str
    filename: str
    description: str
    source_url: str


MODEL_SOURCES: dict[str, ModelSource] = {
    "vit_tiny": ModelSource(
        name="vit_tiny",
        repo_id="onnx-community/vit-tiny-patch16-224-ONNX",
        filename="onnx/model.onnx",
        description="Lightweight ViT tiny classification model in ONNX format",
        source_url="https://huggingface.co/onnx-community/vit-tiny-patch16-224-ONNX",
    ),
    "resnet18": ModelSource(
        name="resnet18",
        repo_id="Xenova/resnet-18",
        filename="onnx/model.onnx",
        description="ResNet-18 classification model in ONNX format",
        source_url="https://huggingface.co/Xenova/resnet-18",
    ),
}


def list_model_sources() -> list[ModelSource]:
    return list(MODEL_SOURCES.values())


def download_model(name: str, model_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    source = MODEL_SOURCES[name]
    model_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=source.repo_id,
        filename=source.filename,
        local_dir=model_dir / name,
        local_dir_use_symlinks=False,
    )
    return Path(downloaded)
