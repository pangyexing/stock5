"""Cross-sectional factor preprocessing in long format (polars):
coverage filter -> MAD winsorize -> industry + ln(size) neutralization -> z-score."""

from __future__ import annotations

import polars as pl

MIN_COVERAGE = 0.30  # of universe rows on a date


def preprocess(
    long: pl.DataFrame,       # trade_date, ts_code, value  (universe rows only)
    industry: pl.DataFrame,   # ts_code, industry
    size: pl.DataFrame,       # trade_date, ts_code, ln_mv
    *,
    neutralize: bool = True,
) -> pl.DataFrame:
    """Returns (trade_date, ts_code, value) standardized per date."""
    df = long.drop_nulls("value").join(industry, on="ts_code", how="left")
    df = df.join(size, on=["trade_date", "ts_code"], how="left")

    # coverage filter
    df = df.with_columns(n=pl.len().over("trade_date"))
    date_universe = long.group_by("trade_date").len().rename({"len": "n_univ"})
    df = df.join(date_universe, on="trade_date").filter(
        pl.col("n") >= pl.col("n_univ") * MIN_COVERAGE
    )

    # winsorize: median ± 5 * MAD per date
    df = df.with_columns(
        med=pl.col("value").median().over("trade_date"),
        mad=(pl.col("value") - pl.col("value").median().over("trade_date"))
        .abs()
        .median()
        .over("trade_date"),
    ).with_columns(
        value=pl.col("value").clip(
            pl.col("med") - 5 * 1.4826 * pl.col("mad"),
            pl.col("med") + 5 * 1.4826 * pl.col("mad"),
        )
    )

    if neutralize:
        # industry demean
        df = df.with_columns(
            value=pl.col("value") - pl.col("value").mean().over("trade_date", "industry")
        )
        # single-covariate OLS residual vs ln_mv (per date)
        df = df.with_columns(
            mv_c=pl.col("ln_mv") - pl.col("ln_mv").mean().over("trade_date")
        ).with_columns(
            beta=(
                (pl.col("value") * pl.col("mv_c")).mean().over("trade_date")
                / (pl.col("mv_c") * pl.col("mv_c")).mean().over("trade_date").clip(1e-12)
            )
        ).with_columns(
            value=pl.col("value") - pl.col("beta") * pl.col("mv_c")
        )

    # z-score
    df = df.with_columns(
        value=(
            (pl.col("value") - pl.col("value").mean().over("trade_date"))
            / pl.col("value").std().over("trade_date").clip(1e-12)
        ).clip(-8, 8)
    )
    return df.select("trade_date", "ts_code", pl.col("value").cast(pl.Float32))
