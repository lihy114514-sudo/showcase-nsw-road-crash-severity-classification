from __future__ import annotations

import pandas as pd
import pytest

from nsw_crash_severity.config import CLASS_ORDER, FEATURES, TARGET, YEAR
from nsw_crash_severity.data import _resolve_columns, expanding_year_folds, map_severity, normalise_column_name, split_by_year


def make_frame() -> pd.DataFrame:
    records = []
    for year in range(2016, 2025):
        for index, severity in enumerate(CLASS_ORDER):
            records.append({YEAR: year, TARGET: severity, **{feature: index for feature in FEATURES}})
    return pd.DataFrame(records)


def test_split_by_year_is_strictly_temporal() -> None:
    splits = split_by_year(make_frame())
    assert splits["train"][YEAR].max() == 2022
    assert splits["validation"][YEAR].unique().tolist() == [2023]
    assert splits["test"][YEAR].unique().tolist() == [2024]


def test_expanding_folds_do_not_use_future_data() -> None:
    frame = make_frame()
    for train_index, validation_index in expanding_year_folds(frame):
        assert frame.loc[train_index, YEAR].max() < frame.loc[validation_index, YEAR].min()


def test_severity_mapping_keeps_only_known_classes() -> None:
    mapped = map_severity(pd.Series(["Fatal", "Serious Injury", "Minor Other Injury", "Unknown"]))
    assert mapped.iloc[:3].tolist() == ["Fatal", "Serious Injury", "Minor/Other Injury"]
    assert pd.isna(mapped.iloc[3])


def test_column_normalisation_handles_public_workbook_punctuation() -> None:
    assert normalise_column_name("Degree of crash - detailed") == "degree_of_crash_detailed"
    assert normalise_column_name("No. of traffic units involved") == "no_of_traffic_units_involved"


def test_column_resolution_tries_later_aliases() -> None:
    resolved = _resolve_columns(
        [
            "Crash ID",
            "Year of crash",
            "Degree of crash - detailed",
            "Street lighting",
            "Other TU type",
            "No. of traffic units involved",
            "Key TU type",
            "Speed limit",
            "Type of location",
            "Urbanisation",
            "Natural lighting",
        ]
    )
    assert resolved["crash_year"] == "Year of crash"
    assert resolved["speed_limit_num"] == "Speed limit"


def test_folds_require_all_five_years() -> None:
    incomplete = make_frame().loc[lambda frame: frame[YEAR] != 2020]
    with pytest.raises(ValueError, match="five non-empty"):
        expanding_year_folds(incomplete)
