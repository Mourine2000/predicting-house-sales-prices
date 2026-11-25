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
    months_numeric = pd.to_numeric(cleaned["months_listed"], errors="coerce")
    months_mean_raw = months_numeric.mean()
    months_mean = round(float(months_mean_raw), 1) if pd.notna(months_mean_raw) else 0.0
    cleaned["months_listed"] = months_numeric.fillna(months_mean).round(1).astype(float)

    # Impute bedrooms with mean rounded to nearest integer
    bedrooms_numeric = pd.to_numeric(cleaned["bedrooms"], errors="coerce")
    bedrooms_mean_raw = bedrooms_numeric.mean()
    bedrooms_mean = int(round(float(bedrooms_mean_raw))) if pd.notna(bedrooms_mean_raw) else 1
    cleaned["bedrooms"] = bedrooms_numeric.fillna(bedrooms_mean).round(0).astype(int)

    # Standardize house_type labels and fill missing with mode
    house_type_series = cleaned["house_type"].astype("string").str.strip().replace(HOUSE_TYPE_MAP)
    mode_values = house_type_series.dropna().mode()
    fallback_type = str(mode_values.iloc[0]) if len(mode_values) > 0 else DEFAULT_HOUSE_TYPE
    cleaned["house_type"] = house_type_series.fillna(fallback_type).astype(str)

    # Strip ' sq.m.' suffix from area and impute missing values with mean
    area_str = cleaned["area"].astype("string").str.replace(" sq.m.", "", regex=False).str.strip()
    area_numeric = pd.to_numeric(area_str, errors="coerce")
    area_mean_raw = area_numeric.mean()
    area_mean = round(float(area_mean_raw), 1) if pd.notna(area_mean_raw) else 50.0
    cleaned["area"] = area_numeric.fillna(area_mean).round(1).astype(float)

    # Cast identifiers and target to clean types
    cleaned["house_id"] = pd.to_numeric(cleaned["house_id"], errors="coerce").fillna(0).astype(int)
    cleaned["sale_price"] = pd.to_numeric(cleaned["sale_price"], errors="coerce").astype(float)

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

    bedrooms_safe = pd.to_numeric(featured["bedrooms"], errors="coerce").fillna(1.0)
    area_safe = pd.to_numeric(featured["area"], errors="coerce").fillna(0.0)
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
    x_df = featured[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    computed_means = fill_means if fill_means is not None else x_df.mean().fillna(0.0)
    x_filled = x_df.fillna(computed_means).fillna(0.0)
    return x_filled, computed_means
