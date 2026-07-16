"""Walk-forward training: monthly refits, purged/embargoed validation,
out-of-sample score generation for backtests and live."""

from __future__ import annotations

import datetime as dt

import lightgbm as lgb
import numpy as np
import polars as pl
from loguru import logger

from stock5.config import get_base_config, load_yaml
from stock5.models.dataset import accepted_factors, build_dataset, slice_split, walk_forward_splits
from stock5.models.registry import save_model


# Scoring uses the freshest model only (stale-model averaging hurt in ablations);
# the previous month's model contributes an epsilon tie-break, nothing more.
# If early stopping collapses a refit to a degenerate few-tree model (near-constant
# scores -> arbitrary tie-broken picks), fall back to a small fixed number of rounds:
# still strongly shrunk (validation was weak), but with usable score resolution.
# Deliberately narrow (<5 trees): replacing legitimately-shrunk 20-30-tree models
# with big fixed models measurably hurt those months.
MIN_ITERS = 5
FALLBACK_ROUNDS = 30


def scores_path():
    return get_base_config().paths.labels / "scores.parquet"


def _rank_ic(pred: np.ndarray, y: np.ndarray, dates: np.ndarray) -> float:
    df = pl.DataFrame({"p": pred, "y": y, "d": dates}).filter(
        pl.col("y").is_not_null(), pl.col("y").is_not_nan()
    )
    if df.is_empty():
        return float("nan")
    ics = (
        df.with_columns(rp=pl.col("p").rank().over("d"), ry=pl.col("y").rank().over("d"))
        .group_by("d")
        .agg(ic=pl.corr("rp", "ry"))
        .filter(pl.col("ic").is_not_nan())
    )
    return float(ics["ic"].mean()) if len(ics) else float("nan")


def walk_forward_train(factor_names: list[str] | None = None) -> pl.DataFrame:
    cfg = load_yaml("model")
    lgbm_params = dict(cfg.get("lgbm", {}))
    n_estimators = int(lgbm_params.pop("n_estimators", 400))
    early = int(lgbm_params.pop("early_stopping_rounds", 50))
    embargo = int(cfg.get("embargo_days", 5))
    horizon = int(cfg.get("label_horizon", 10))

    features = factor_names or accepted_factors()
    if not features:
        raise RuntimeError("no accepted factors — run `stock5 eval-factor --all` first")
    df = build_dataset(features, horizon=horizon)
    all_dates = sorted(df["trade_date"].unique().to_list())
    splits = walk_forward_splits(all_dates)
    logger.info(f"walk-forward: {len(splits)} refits, {len(features)} features")

    all_scores: list[pl.DataFrame] = []
    recent_boosters: list[lgb.Booster] = []
    for i, s in enumerate(splits):
        train, val = slice_split(df, s, embargo_days=embargo)
        train, val = train.drop_nulls("y"), val.drop_nulls("y")  # unlabeled rows score-only
        if train.is_empty() or val.is_empty():
            continue
        X_tr = train.select(features).to_numpy()
        y_tr = train["y"].to_numpy()
        X_va = val.select(features).to_numpy()
        y_va = val["y"].to_numpy()

        booster = lgb.train(
            {**lgbm_params, "objective": "regression"},
            lgb.Dataset(X_tr, y_tr, feature_name=features),
            num_boost_round=n_estimators,
            valid_sets=[lgb.Dataset(X_va, y_va, feature_name=features)],
            callbacks=[lgb.early_stopping(early, verbose=False)],
        )
        if booster.best_iteration < MIN_ITERS:
            logger.warning(
                f"{s.refit_date}: early stop at {booster.best_iteration} trees — "
                f"degenerate model, retraining at fixed {FALLBACK_ROUNDS} rounds"
            )
            booster = lgb.train(
                {**lgbm_params, "objective": "regression"},
                lgb.Dataset(X_tr, y_tr, feature_name=features),
                num_boost_round=FALLBACK_ROUNDS,
            )
            booster.best_iteration = FALLBACK_ROUNDS

        recent_boosters.append(booster)

        # score the OOS window [refit_date, next_refit); all models used were
        # trained strictly before the window — no leakage
        nxt = splits[i + 1].refit_date if i + 1 < len(splits) else dt.date.max
        oos = df.filter(pl.col("trade_date") >= s.refit_date, pl.col("trade_date") < nxt)
        metrics = {
            "best_iter": booster.best_iteration,
            "val_rank_ic": _rank_ic(booster.predict(X_va), y_va, val["trade_date"].to_numpy()),
            "n_train": len(train),
        }
        if not oos.is_empty():
            X_oos = oos.select(features).to_numpy()
            pred = booster.predict(X_oos, num_iteration=booster.best_iteration)
            if len(recent_boosters) >= 2:
                # epsilon tie-break with last month's model: shallow refits emit few
                # distinct values; without this, ties resolve by code order.
                prev = recent_boosters[-2].predict(X_oos)
                prev_z = (prev - prev.mean()) / (prev.std() + 1e-12)
                pred = pred + 1e-6 * prev_z
            metrics["oos_rank_ic"] = _rank_ic(pred, oos["y"].to_numpy(),
                                              oos["trade_date"].to_numpy())
        model_id = save_model(
            booster, refit_date=s.refit_date, features=features,
            params={**lgbm_params, "n_estimators": n_estimators},
            metrics=metrics, train_start=s.train_start, train_end=s.train_end,
        )
        if not oos.is_empty():
            all_scores.append(
                oos.select("trade_date", "ts_code").with_columns(
                    score=pl.Series(pred.astype(np.float32)),
                    model_id=pl.lit(model_id),
                )
            )
        logger.info(
            f"[{i + 1}/{len(splits)}] {s.refit_date} iters={metrics['best_iter']} "
            f"valIC={metrics['val_rank_ic']:+.3f} oosIC={metrics.get('oos_rank_ic', float('nan')):+.3f}"
        )

    scores = pl.concat(all_scores)
    path = scores_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.write_parquet(path, compression="zstd")
    oos_ic_overall = _rank_ic(
        scores.join(df.select("trade_date", "ts_code", "y"), on=["trade_date", "ts_code"])["score"].to_numpy(),
        scores.join(df.select("trade_date", "ts_code", "y"), on=["trade_date", "ts_code"])["y"].to_numpy(),
        scores.join(df.select("trade_date", "ts_code", "y"), on=["trade_date", "ts_code"])["trade_date"].to_numpy(),
    )
    logger.info(f"OOS scores: {len(scores):,} rows, overall OOS RankIC = {oos_ic_overall:+.4f} -> {path}")
    return scores


def load_scores() -> pl.DataFrame:
    return pl.read_parquet(scores_path())
