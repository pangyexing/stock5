"""Per-stock score attribution via LightGBM native SHAP (pred_contrib)."""

from __future__ import annotations

import numpy as np
import polars as pl

from stock5.factors.spec import load_library
from stock5.models.registry import load_model


def top_reasons(
    model_id: str,
    feature_rows: pl.DataFrame,   # columns = features, rows aligned with codes
    codes: list[str],
    k: int = 3,
) -> dict[str, list[str]]:
    """-> {ts_code: ["因子说明(+0.12)", ...]} top-k positive contributors."""
    booster, features = load_model(model_id)
    registry = load_library()
    X = feature_rows.select(features).to_numpy()
    contrib = booster.predict(X, pred_contrib=True)[:, :-1]  # drop bias column

    out: dict[str, list[str]] = {}
    for i, code in enumerate(codes):
        idx = np.argsort(-contrib[i])[:k]
        reasons = []
        for j in idx:
            if contrib[i, j] <= 0:
                break
            spec = registry.get(features[j])
            label = spec.description_zh if spec and spec.description_zh else features[j]
            reasons.append(f"{label}({contrib[i, j]:+.3f})")
        out[code] = reasons
    return out


def gain_importance(model_id: str, top: int = 20) -> pl.DataFrame:
    booster, features = load_model(model_id)
    registry = load_library()
    gains = booster.feature_importance(importance_type="gain")
    df = pl.DataFrame({"factor": features, "gain": gains}).sort("gain", descending=True).head(top)
    return df.with_columns(
        desc=pl.col("factor").map_elements(
            lambda n: registry[n].description_zh if n in registry else "", return_dtype=pl.String
        )
    )
