from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    CATEGORICAL_FEATURES,
    CLASS_ORDER,
    COLUMN_ALIASES,
    CRASH_ID,
    FEATURES,
    NUMERIC_FEATURES,
    RAW_DIR,
    SPLIT_YEARS,
    SOURCES,
    TARGET,
    YEAR,
)


class SchemaError(ValueError):
    pass


def normalise_column_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _resolve_columns(columns: Iterable[object]) -> dict[str, str]:
    normalized = {normalise_column_name(column): str(column) for column in columns}
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for canonical, aliases in COLUMN_ALIASES.items():
        source = next(
            (
                candidate
                for alias in aliases
                if (candidate := normalized.get(normalise_column_name(alias))) is not None
            ),
            None,
        )
        if source is None:
            missing.append(canonical)
        else:
            resolved[canonical] = source
    if missing:
        raise SchemaError(
            "The public CRASH workbook is missing required fields: "
            + ", ".join(missing)
            + ". Check the TfNSW data manual and update the explicit field map; do not substitute fields silently."
        )
    return resolved


def preview_workbook(path: Path, nrows: int = 5) -> pd.DataFrame:
    """Read only a small sample for manual schema inspection."""
    return pd.read_excel(path, nrows=nrows)


def _read_release(source: dict[str, object], raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / str(source["filename"])
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}. Run `python -m nsw_crash_severity.download` first.")
    frame = pd.read_excel(path)
    resolved = _resolve_columns(frame.columns)
    selected = frame[[resolved[column] for column in [CRASH_ID, YEAR, TARGET, *FEATURES]]].copy()
    selected.columns = [CRASH_ID, YEAR, TARGET, *FEATURES]
    selected["release_priority"] = int(source["priority"])
    return selected


def map_severity(values: pd.Series) -> pd.Series:
    normalized = values.astype("string").str.strip().str.lower()
    direct = {
        "fatal": "Fatal",
        "serious injury": "Serious Injury",
        "moderate injury": "Moderate Injury",
        "minor/other injury": "Minor/Other Injury",
        "minor other injury": "Minor/Other Injury",
        "non-casualty (towaway)": "Non-casualty (towaway)",
        "non casualty (towaway)": "Non-casualty (towaway)",
        "non-casualty": "Non-casualty (towaway)",
    }
    return normalized.map(direct)


def prepare_crash_data(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load releases, prefer the newer release for overlap, and create model-ready data."""
    frames = [_read_release(source, raw_dir) for source in SOURCES]
    merged = pd.concat(frames, ignore_index=True)
    merged[CRASH_ID] = merged[CRASH_ID].astype("string").str.strip()
    merged[YEAR] = pd.to_numeric(merged[YEAR], errors="coerce").astype("Int64")
    merged = merged.sort_values("release_priority", ascending=False).drop_duplicates(CRASH_ID, keep="first")
    merged[TARGET] = map_severity(merged[TARGET])
    merged = merged.loc[
        merged[YEAR].between(SPLIT_YEARS.train_start, SPLIT_YEARS.test, inclusive="both")
        & merged[TARGET].isin(CLASS_ORDER)
    ].copy()

    for feature in NUMERIC_FEATURES:
        # TfNSW publishes speed as text such as "100 km/h"; retain only its
        # explicit numeric value rather than deriving any post-crash measure.
        merged[feature] = pd.to_numeric(
            merged[feature].astype("string").str.extract(r"(-?\d+(?:\.\d+)?)", expand=False),
            errors="coerce",
        )
    for feature in CATEGORICAL_FEATURES:
        cleaned = merged[feature].astype("string").str.strip().replace({"": pd.NA})
        # sklearn's SimpleImputer expects a conventional NaN in object arrays.
        merged[feature] = cleaned.astype(object).where(cleaned.notna(), np.nan)

    missing_report = pd.DataFrame(
        {
            "feature": FEATURES,
            "missing_count": [int(merged[column].isna().sum()) for column in FEATURES],
            "missing_rate": [round(float(merged[column].isna().mean()), 4) for column in FEATURES],
        }
    )
    merged = merged.drop(columns="release_priority").sort_values([YEAR, CRASH_ID]).reset_index(drop=True)
    if merged.duplicated(CRASH_ID).any():
        raise AssertionError("Crash ID de-duplication failed.")
    return merged, missing_report


def split_by_year(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    splits = {
        "train": frame.loc[frame[YEAR].between(SPLIT_YEARS.train_start, SPLIT_YEARS.train_end)].copy(),
        "validation": frame.loc[frame[YEAR].eq(SPLIT_YEARS.validation)].copy(),
        "test": frame.loc[frame[YEAR].eq(SPLIT_YEARS.test)].copy(),
    }
    for name, split in splits.items():
        if split.empty:
            raise ValueError(f"The {name} time split is empty.")
    return splits


def expanding_year_folds(frame: pd.DataFrame) -> list[tuple[pd.Index, pd.Index]]:
    """Five expanding folds that never train on a future year."""
    folds: list[tuple[pd.Index, pd.Index]] = []
    for validation_year in range(2018, SPLIT_YEARS.train_end + 1):
        train_index = frame.index[frame[YEAR] < validation_year]
        validation_index = frame.index[frame[YEAR] == validation_year]
        if len(train_index) and len(validation_index):
            folds.append((train_index, validation_index))
    if len(folds) != 5:
        raise ValueError("Expected five non-empty expanding-year folds from 2018 to 2022.")
    return folds
