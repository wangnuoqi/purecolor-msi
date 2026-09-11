from __future__ import annotations

from collections.abc import Callable

from visualize.adapters.common import NormalizedModelResult
from visualize.adapters.epcc import normalize_epcc_result_json
from visualize.adapters.pcanet import normalize_pcanet_sample_predictions
from visualize.configs import AnalysisConfig, ModelSource


Adapter = Callable[[AnalysisConfig, ModelSource], NormalizedModelResult]


_ADAPTERS: dict[str, Adapter] = {
    "epcc_result_json": normalize_epcc_result_json,
    "pcanet_sample_predictions": normalize_pcanet_sample_predictions,
}


def normalize_model_source(
    config: AnalysisConfig,
    source: ModelSource,
) -> NormalizedModelResult:
    try:
        adapter = _ADAPTERS[source.source_type]
    except KeyError as exc:
        raise ValueError(f"Unsupported model source type: {source.source_type}") from exc
    return adapter(config, source)
