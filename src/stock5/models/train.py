"""Walk-forward training: monthly refits, purged/embargoed validation,
out-of-sample score generation for backtests and live.

Production runs (`stock5 train`, monthly refit) use configs/model.yaml as-is,
register every refit in q5_model_registry and write data/labels/scores.parquet.
Experiment runs (`stock5 train --experiment NAME`) deep-merge overrides onto the
same config, write scores to a separate path and MUST NOT touch the registry or
the production score store — the live daily job picks its model from the
registry (`ORDER BY train_end DESC`), so a registered experiment would silently
hijack live scoring."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from loguru import logger

from stock5.config import PROJECT_ROOT, config_hash, get_base_config, load_yaml
from stock5.models.dataset import (
    accepted_factors,
    build_dataset,
    cfg_label_spec,
    cfg_state_spec,
    resolve_features,
    slice_split,
    walk_forward_splits,
)
from stock5.models.registry import save_model
from stock5.models.scoring import compose_scores, ensemble_predict


# Scoring uses the freshest refit only (stale-model averaging hurt in ablations);
# the previous month's refit contributes an epsilon tie-break, nothing more
# (see models/scoring.py). If early stopping collapses a refit to a degenerate
# few-tree model (near-constant scores -> arbitrary tie-broken picks), fall back
# to a small fixed number of rounds: still strongly shrunk (validation was weak),
# but with usable score resolution. Deliberately narrow (<5 trees): replacing
# legitimately-shrunk 20-30-tree models with big fixed models measurably hurt.
MIN_ITERS = 5
FALLBACK_ROUNDS = 30
RANK_OBJECTIVES = ("lambdarank", "rank_xendcg")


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


def _git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return None


def _merge_cfg(overrides: dict | None) -> dict:
    """configs/model.yaml with experiment overrides deep-merged (one level:
    nested dicts like lgbm/label/weights merge key-wise, everything else replaces)."""
    cfg = load_yaml("model")
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    return cfg


def _make_weights(y: np.ndarray, wcfg: dict) -> np.ndarray | None:
    """Sample weights emphasizing the top of the rank label y in [-1, 1], so the
    model spends capacity separating winners (the flat-top problem) instead of
    the losers it already separates well. Applied to the TRAIN set only — the
    validation set stays unweighted so early stopping measures unweighted
    generalization."""
    kind = wcfg.get("kind", "none")
    if kind in (None, "none"):
        return None
    alpha = float(wcfg.get("alpha", 3.0))
    top = np.clip(y, 0.0, 1.0)
    if kind == "top_linear":
        return 1.0 + alpha * top
    if kind == "exp":
        return np.exp(alpha * top)
    raise ValueError(f"unknown weights.kind: {kind!r}")


def _relevance(y: np.ndarray, n_buckets: int) -> np.ndarray:
    """Integer relevance 0..n_buckets-1 from the rank label y in [-1, 1]
    (lambdarank/rank_xendcg need non-negative integer labels)."""
    return np.clip(((y + 1.0) / 2.0 * n_buckets).astype(np.int32), 0, n_buckets - 1)


def _group_sizes(frame: pl.DataFrame) -> np.ndarray:
    """Per-date group sizes for ranking objectives. `frame` must be sorted by
    trade_date so groups are contiguous."""
    return frame.group_by("trade_date", maintain_order=True).len()["len"].to_numpy()


def _make_rank_ic_feval(val_dates: np.ndarray):
    """LightGBM feval: early-stop on cross-sectional RankIC instead of L2."""

    def feval(preds: np.ndarray, eval_data: lgb.Dataset):
        return "rank_ic", _rank_ic(preds, eval_data.get_label(), val_dates), True

    return feval


def walk_forward_train(
    factor_names: list[str] | None = None,
    *,
    overrides: dict | None = None,
    out_path: Path | None = None,
    register: bool = True,
) -> pl.DataFrame:
    cfg = _merge_cfg(overrides)
    lgbm_params = dict(cfg.get("lgbm", {}))
    objective = str(lgbm_params.pop("objective", "regression"))
    n_estimators = int(lgbm_params.pop("n_estimators", 400))
    early = int(lgbm_params.pop("early_stopping_rounds", 50))
    embargo = int(cfg.get("embargo_days", 5))
    label_spec = cfg_label_spec(cfg)
    horizon = label_spec["horizon"]
    es_metric = str(cfg.get("es_metric", "l2"))
    weights_cfg = dict(cfg.get("weights") or {})
    rank_cfg = dict(cfg.get("rank") or {})
    seeds_raw = cfg.get("seeds") or [lgbm_params.get("seed", 42)]
    seeds = [int(s) for s in (seeds_raw if isinstance(seeds_raw, list) else [seeds_raw])]
    is_ranker = objective in RANK_OBJECTIVES
    if es_metric not in ("l2", "rank_ic"):
        raise ValueError(f"unknown es_metric: {es_metric!r}")
    if is_ranker and weights_cfg.get("kind", "none") != "none":
        raise ValueError("sample weights are not supported with ranking objectives")

    features = factor_names or resolve_features(cfg, production=register)
    if not features:
        raise RuntimeError("no accepted factors — run `stock5 eval-factor --all` first")
    state_spec = cfg_state_spec(cfg)
    state_cols = state_spec["features"] + [
        f"{f}_x_{s}" for f, s in state_spec["interactions"]
    ]
    if register and state_cols:
        # the live scoring path builds X from factor parquets only — a registered
        # model expecting state columns would break daily scoring
        raise RuntimeError("state features are experiment-only (live scoring unsupported)")
    feat_cols = features + state_cols
    if register:
        # pin vs zoo drift is informational: the pin is the production truth
        acc = set(accepted_factors())
        unpinned = sorted(acc - set(features))
        unaccepted = sorted(set(features) - acc)
        if unpinned:
            logger.warning(
                f"accepted but not pinned (run the experiment gate to adopt): {unpinned}"
            )
        if unaccepted:
            logger.warning(
                f"pinned but not currently accepted (check dashboard decay): {unaccepted}"
            )
    df = build_dataset(features, horizon=horizon, label_spec=label_spec, state_spec=state_spec)
    if is_ranker:
        df = df.sort("trade_date")  # group arrays need date-contiguous rows
    all_dates = sorted(df["trade_date"].unique().to_list())
    splits = walk_forward_splits(all_dates, cfg=cfg)
    logger.info(
        f"walk-forward: {len(splits)} refits, {len(feat_cols)} features"
        f"{f' (incl. {len(state_cols)} state)' if state_cols else ''}, "
        f"objective={objective}, label={label_spec['kind']}@{horizon}d, seeds={seeds}"
    )

    all_scores: list[pl.DataFrame] = []
    recent_boosters: list[list[lgb.Booster]] = []  # per refit: one booster per seed
    for i, s in enumerate(splits):
        train, val = slice_split(df, s, embargo_days=embargo)
        train, val = train.drop_nulls("y"), val.drop_nulls("y")  # unlabeled rows score-only
        if train.is_empty() or val.is_empty():
            continue
        X_tr = train.select(feat_cols).to_numpy()
        X_va = val.select(feat_cols).to_numpy()
        y_tr_rank = train["y"].to_numpy()
        y_va_rank = val["y"].to_numpy()
        val_dates = val["trade_date"].to_numpy()
        if is_ranker:
            n_buckets = int(rank_cfg.get("n_buckets", 5))
            y_tr, y_va = _relevance(y_tr_rank, n_buckets), _relevance(y_va_rank, n_buckets)
            grp_tr, grp_va = _group_sizes(train), _group_sizes(val)
        else:
            y_tr, y_va = y_tr_rank, y_va_rank
            grp_tr = grp_va = None
        w_tr = _make_weights(y_tr_rank, weights_cfg)

        params = {**lgbm_params, "objective": objective}
        if is_ranker and "truncation_level" in rank_cfg:
            params["lambdarank_truncation_level"] = int(rank_cfg["truncation_level"])
        feval = None
        if es_metric == "rank_ic":
            params["metric"] = "None"  # feval is the only early-stopping signal
            feval = _make_rank_ic_feval(val_dates)

        seed_boosters: list[lgb.Booster] = []
        for seed in seeds:
            p = {**params, "seed": seed}
            booster = lgb.train(
                p,
                lgb.Dataset(X_tr, y_tr, feature_name=feat_cols, weight=w_tr, group=grp_tr),
                num_boost_round=n_estimators,
                valid_sets=[lgb.Dataset(X_va, y_va, feature_name=feat_cols, group=grp_va)],
                callbacks=[lgb.early_stopping(early, first_metric_only=True, verbose=False)],
                feval=feval,
            )
            if booster.best_iteration < MIN_ITERS:
                logger.warning(
                    f"{s.refit_date} seed={seed}: early stop at {booster.best_iteration} trees — "
                    f"degenerate model, retraining at fixed {FALLBACK_ROUNDS} rounds"
                )
                booster = lgb.train(
                    p,
                    lgb.Dataset(X_tr, y_tr, feature_name=feat_cols, weight=w_tr, group=grp_tr),
                    num_boost_round=FALLBACK_ROUNDS,
                )
                booster.best_iteration = FALLBACK_ROUNDS
            seed_boosters.append(booster)
        recent_boosters.append(seed_boosters)
        iters = [b.best_iteration for b in seed_boosters]

        # score the OOS window [refit_date, next_refit); all models used were
        # trained strictly before the window — no leakage
        nxt = splits[i + 1].refit_date if i + 1 < len(splits) else dt.date.max
        oos = df.filter(pl.col("trade_date") >= s.refit_date, pl.col("trade_date") < nxt)
        metrics = {
            "best_iter": iters[0] if len(iters) == 1 else iters,
            "val_rank_ic": _rank_ic(
                ensemble_predict(seed_boosters, X_va, val_dates), y_va_rank, val_dates
            ),
            "n_train": len(train),
        }
        if not oos.is_empty():
            X_oos = oos.select(feat_cols).to_numpy()
            pred = compose_scores(
                seed_boosters, X_oos, dates=oos["trade_date"].to_numpy(),
                prev_boosters=recent_boosters[-2] if len(recent_boosters) >= 2 else None,
            )
            metrics["oos_rank_ic"] = _rank_ic(pred, oos["y"].to_numpy(),
                                              oos["trade_date"].to_numpy())
        if register:
            model_id = save_model(
                seed_boosters, refit_date=s.refit_date, features=features,
                params={**lgbm_params, "objective": objective, "n_estimators": n_estimators},
                metrics=metrics, train_start=s.train_start, train_end=s.train_end,
            )
        else:
            model_id = f"exp_{s.refit_date:%Y%m%d}"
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
    path = Path(out_path) if out_path is not None else scores_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.write_parquet(path, compression="zstd")
    joined = scores.join(df.select("trade_date", "ts_code", "y"), on=["trade_date", "ts_code"])
    oos_ic_overall = _rank_ic(
        joined["score"].to_numpy(), joined["y"].to_numpy(), joined["trade_date"].to_numpy()
    )
    logger.info(f"OOS scores: {len(scores):,} rows, overall OOS RankIC = {oos_ic_overall:+.4f} -> {path}")
    if not register:
        # experiments skip the registry — persist reproducibility metadata alongside
        meta = {
            "config": cfg, "config_hash": config_hash(cfg), "git_sha": _git_sha(),
            "features": feat_cols, "rows": len(scores), "oos_rank_ic": oos_ic_overall,
        }
        path.with_suffix(".meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False, default=str)
        )
    return scores


def load_scores() -> pl.DataFrame:
    return pl.read_parquet(scores_path())
