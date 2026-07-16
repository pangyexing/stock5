"""Versioned model artifacts + q5_model_registry rows."""

from __future__ import annotations

import datetime as dt
import json

import lightgbm as lgb

from stock5.config import config_hash, get_base_config
from stock5.utils import db


def _sanitize(obj):
    """Replace NaN/inf with None so the payload is valid Postgres JSON."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    return obj


def save_model(
    boosters: lgb.Booster | list[lgb.Booster],
    *,
    refit_date: dt.date,
    features: list[str],
    params: dict,
    metrics: dict,
    train_start: dt.date,
    train_end: dt.date,
) -> str:
    """Persist one refit. A single booster keeps the v1 layout (model.txt);
    a seed ensemble is written as model_0.txt..model_{k-1}.txt."""
    if isinstance(boosters, lgb.Booster):
        boosters = [boosters]
    model_id = f"lgbm_{refit_date:%Y%m%d}_{config_hash(params)[:8]}"
    out = get_base_config().paths.models / model_id
    out.mkdir(parents=True, exist_ok=True)
    if len(boosters) == 1:
        boosters[0].save_model(str(out / "model.txt"))
    else:
        for i, b in enumerate(boosters):
            b.save_model(str(out / f"model_{i}.txt"))
    (out / "features.json").write_text(json.dumps(features, ensure_ascii=False))
    (out / "meta.json").write_text(
        json.dumps(
            {
                "model_id": model_id, "refit_date": str(refit_date),
                "train_start": str(train_start), "train_end": str(train_end),
                "params": params, "metrics": metrics,
            },
            indent=2, ensure_ascii=False, default=str,
        )
    )
    db.execute(
        """
        INSERT INTO q5_model_registry
            (model_id, algo, train_start, train_end, feature_list, params, metrics,
             config_hash, artifact_path)
        VALUES (%s, 'lightgbm', %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (model_id) DO UPDATE SET metrics = EXCLUDED.metrics
        """,
        (model_id, train_start, train_end, json.dumps(features), json.dumps(params),
         json.dumps(_sanitize(metrics), default=str), config_hash(params), str(out)),
    )
    return model_id


def load_model(model_id: str) -> tuple[list[lgb.Booster], list[str]]:
    """-> (seed boosters, features). v1 single-model artifacts (model.txt)
    load as a one-element list."""
    out = get_base_config().paths.models / model_id
    seed_files = sorted(out.glob("model_*.txt"), key=lambda p: int(p.stem.split("_")[1]))
    files = seed_files or [out / "model.txt"]
    boosters = [lgb.Booster(model_file=str(f)) for f in files]
    features = json.loads((out / "features.json").read_text())
    return boosters, features


def latest_model_id() -> str | None:
    rows = db.fetch_all(
        "SELECT model_id FROM q5_model_registry ORDER BY train_end DESC, created_at DESC LIMIT 1"
    )
    return rows[0][0] if rows else None
