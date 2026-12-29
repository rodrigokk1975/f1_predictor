"""Engenharia de atributos e guardas explícitos contra vazamento temporal (data leakage)."""

from f1predict.features.guard import (
    FORBIDDEN_TARGET_COLUMNS,
    POST_QUALIFYING_ONLY_FEATURES,
    DataLeakageError,
    TemporalCutoffGuard,
)
from f1predict.features.pipeline import (
    FeatureBuildResult,
    build_historical_feature_dataset,
    build_race_features,
    get_feature_columns_for_mode,
)

__all__ = [
    "DataLeakageError",
    "FORBIDDEN_TARGET_COLUMNS",
    "FeatureBuildResult",
    "POST_QUALIFYING_ONLY_FEATURES",
    "TemporalCutoffGuard",
    "build_historical_feature_dataset",
    "build_race_features",
    "get_feature_columns_for_mode",
]
