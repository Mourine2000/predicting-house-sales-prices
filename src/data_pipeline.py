"""Data cleaning and feature engineering pipeline for real estate house sales."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

VALID_CITIES: frozenset[str] = frozenset(
    {"Silvertown", "Riverford", "Teasdale", "Poppleton", "Unknown"}
)
HOUSE_TYPE_MAP: dict[str, str] = {
    "Det.": "Detached",
    "Semi": "Semi-detached",
    "Terr.": "Terraced",
}
DEFAULT_SALE_DATE: str = "2023-01-01"
DEFAULT_HOUSE_TYPE: str = "Detached"
FEATURE_COLUMNS: list[str] = [
    "bedrooms",
    "area",
    "city_code",
    "house_type_code",
    "months_listed",
    "year",
    "month",
    "day_of_year",
    "area_per_bedroom",
]


def _as_float_series(df: pd.DataFrame, col: str) -> pd.Series:
    """Convert a DataFrame column to a float Series with narrow typing for Pyright."""
    raw = df[col]
    if isinstance(raw, pd.Series):
        converted = pd.to_numeric(raw, errors="coerce")
        if isinstance(converted, pd.Series):
            return converted.astype(float)
    return pd.Series([np.nan] * len(df), index=df.index, dtype=float)


def load_raw_data(csv_path: Path) -> pd.DataFrame:
    """Load raw house sales CSV from disk."""
    return pd.read_csv(csv_path)


def count_missing_city(df: pd.DataFrame) -> int:
    """Count missing or placeholder ('--') entries in the city column."""
    city_series = df["city"].astype("string")
    missing_mask = city_series.isna() | (city_series == "--")
    return int(missing_mask.sum())


def clean_house_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw house sales records according to project quality rules."""
    cleaned = df.copy()

    # Standardize city values and replace invalid/missing entries with 'Unknown'
    city_clean = cleaned["city"].astype("string").str.strip()
    city_clean = city_clean.replace({"--": "Unknown", "": "Unknown"})
    city_clean = city_clean.where(city_clean.isin(VALID_CITIES), other="Unknown")
    cleaned["city"] = city_clean.fillna("Unknown").astype(str)

    # Drop rows without a target sale_price
    cleaned = cleaned.dropna(subset=["sale_price"]).copy()

    # Parse sale_date and fill missing/unparseable dates with default date
    parsed_dates = pd.to_datetime(cleaned["sale_date"], errors="coerce")
    filled_dates = parsed_dates.fillna(pd.Timestamp(DEFAULT_SALE_DATE))
    cleaned["sale_date"] = filled_dates.dt.strftime("%Y-%m-%d").astype(str)

    # Impute months_listed with mean rounded to 1 decimal place
    months_numeric = _as_float_series(cleaned, "months_listed")
    months_mean_val = float(months_numeric.mean()) if not months_numeric.dropna().empty else 0.0
    months_mean = round(months_mean_val, 1) if np.isfinite(months_mean_val) else 0.0
    cleaned["months_listed"] = months_numeric.fillna(months_mean).round(1).astype(float)

    # Impute bedrooms with mean rounded to nearest integer
    bedrooms_numeric = _as_float_series(cleaned, "bedrooms")
    bedrooms_mean_val = (
        float(bedrooms_numeric.mean()) if not bedrooms_numeric.dropna().empty else 1.0
    )
    bedrooms_mean = int(round(bedrooms_mean_val)) if np.isfinite(bedrooms_mean_val) else 1
    cleaned["bedrooms"] = bedrooms_numeric.fillna(bedrooms_mean).round(0).astype(int)

    # Standardize house_type labels and fill missing with mode
    house_type_series = cleaned["house_type"].astype("string").str.strip().replace(HOUSE_TYPE_MAP)
    mode_values = house_type_series.dropna().mode()
    fallback_type = str(mode_values.iloc[0]) if len(mode_values) > 0 else DEFAULT_HOUSE_TYPE
    cleaned["house_type"] = house_type_series.fillna(fallback_type).astype(str)

    # Strip ' sq.m.' suffix from area and impute missing values with mean
    area_raw = cleaned["area"].astype("string").str.replace(" sq.m.", "", regex=False).str.strip()
    area_numeric = pd.to_numeric(area_raw, errors="coerce")
    area_series = (
        area_numeric.astype(float)
        if isinstance(area_numeric, pd.Series)
        else _as_float_series(cleaned, "area")
    )
    area_mean_val = float(area_series.mean()) if not area_series.dropna().empty else 50.0
    area_mean = round(area_mean_val, 1) if np.isfinite(area_mean_val) else 50.0
    cleaned["area"] = area_series.fillna(area_mean).round(1).astype(float)

    # Cast identifiers and target to clean types
    house_id_series = _as_float_series(cleaned, "house_id").fillna(0.0)
    sale_price_series = _as_float_series(cleaned, "sale_price")
    cleaned["house_id"] = house_id_series.round(0).astype(int)
    cleaned["sale_price"] = sale_price_series.astype(float)

    return cleaned.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and domain ratio features for modeling and drift tracking."""
    featured = df.copy()
    dates = pd.to_datetime(featured["sale_date"], errors="coerce").fillna(
        pd.Timestamp(DEFAULT_SALE_DATE)
    )
    featured["year"] = dates.dt.year.astype(int)
    featured["month"] = dates.dt.month.astype(int)
    featured["day_of_year"] = dates.dt.dayofyear.astype(int)

    bedrooms_safe = _as_float_series(featured, "bedrooms").fillna(1.0)
    area_safe = _as_float_series(featured, "area").fillna(0.0)
    denom = (bedrooms_safe + 1.0).replace(0.0, np.nan)
    featured["area_per_bedroom"] = (area_safe / denom).fillna(0.0).round(2).astype(float)

    featured["city_code"] = pd.Categorical(featured["city"]).codes.astype(int)
    featured["house_type_code"] = pd.Categorical(featured["house_type"]).codes.astype(int)

    return featured


def build_feature_matrix(
    df: pd.DataFrame,
    fill_means: pd.Series | None = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Build numeric feature matrix X and imputation means from a featured DataFrame."""
    featured = add_features(df)
    columns_data: dict[str, pd.Series] = {
        col: _as_float_series(featured, col) for col in FEATURE_COLUMNS
    }
    x_df = pd.DataFrame(columns_data, index=featured.index)
    if fill_means is not None:
        computed_means = fill_means.reindex(FEATURE_COLUMNS).fillna(0.0).astype(float)
    else:
        means_map: dict[str, float] = {}
        for col in FEATURE_COLUMNS:
            col_series = x_df[col]
            if isinstance(col_series, pd.Series):
                col_mean = float(col_series.mean())
                means_map[col] = col_mean if np.isfinite(col_mean) else 0.0
            else:
                means_map[col] = 0.0
        computed_means = pd.Series(means_map, index=FEATURE_COLUMNS, dtype=float)
    x_filled = x_df.fillna(computed_means).fillna(0.0)
    return x_filled, computed_means
