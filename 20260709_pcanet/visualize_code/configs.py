from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

try:
    import yaml as _yaml  # type: ignore
except ImportError:  # pragma: no cover - exercised when PyYAML is unavailable
    _yaml = None


@dataclass(frozen=True)
class ModelSource:
    name: str
    source_type: str
    path: Path


@dataclass(frozen=True)
class AnalysisConfig:
    gt_dir: Path
    png_dir: Path
    jpg_dir: Path
    output_root: Path
    sample_txt: Path | None
    sample_txts: list[Path]
    models: list[ModelSource]


def load_analysis_config(config_path: str | Path) -> AnalysisConfig:
    config_path = Path(config_path)
    if _yaml is None:
        raise RuntimeError(
            f"YAML support requires PyYAML to load analysis config: {config_path}"
        )
    raw = _yaml.safe_load(config_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    config_dir = config_path.parent
    models = [
        ModelSource(
            name=str(item["name"]),
            source_type=str(item["type"]),
            path=_resolve_config_path(config_dir, item["path"]),
        )
        for item in raw.get("models", [])
    ]
    return AnalysisConfig(
        gt_dir=_resolve_config_path(config_dir, raw["gt_dir"]),
        png_dir=_resolve_config_path(config_dir, raw["png_dir"]),
        jpg_dir=_resolve_config_path(config_dir, raw["jpg_dir"]),
        output_root=_resolve_config_path(config_dir, raw["output_root"]),
        sample_txt=_resolve_optional_config_path(config_dir, raw.get("sample_txt")),
        sample_txts=_resolve_optional_config_paths(config_dir, raw.get("sample_txts")),
        models=models,
    )


def _resolve_config_path(config_dir: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return config_dir / path


def _resolve_optional_config_path(config_dir: Path, raw_path: str | Path | None) -> Path | None:
    if raw_path is None:
        return None
    return _resolve_config_path(config_dir, raw_path)


def _resolve_optional_config_paths(
    config_dir: Path,
    raw_paths: list[str | Path] | str | Path | None,
) -> list[Path]:
    if raw_paths is None:
        return []
    if isinstance(raw_paths, (str, Path)):
        raw_paths = [raw_paths]
    return [_resolve_config_path(config_dir, raw_path) for raw_path in raw_paths]
