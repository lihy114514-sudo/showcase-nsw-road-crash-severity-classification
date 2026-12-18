from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_SEED = 5003
TARGET = "severity"
YEAR = "crash_year"
CRASH_ID = "crash_id"

CLASS_ORDER = [
    "Fatal",
    "Serious Injury",
    "Moderate Injury",
    "Minor/Other Injury",
    "Non-casualty (towaway)",
]

# Transport for NSW lists the CRASH releases under Creative Commons Attribution.
# The files overlap for 2020 and are reconciled by preferring the newer release.
SOURCES = (
    {
        "name": "2016-2020",
        "filename": "nsw_road_crash_data_2016-2020_crash.xlsx",
        "url": "https://opendata.transport.nsw.gov.au/data/dataset/06f9cf3d-0a9d-4098-b0f0-fa9efbdd3921/resource/6529c61e-4f79-414a-bf72-fbafcebc3389/download/nsw_road_crash_data_2016-2020_crash.xlsx",
        "priority": 1,
    },
    {
        "name": "2020-2024",
        "filename": "nsw_road_crash_data_2020-2024_crash.xlsx",
        "url": "https://opendata.transport.nsw.gov.au/data/dataset/06f9cf3d-0a9d-4098-b0f0-fa9efbdd3921/resource/c6351d27-b1b0-48e9-93a6-a612cba88f99/download/nsw_road_crash_data_2020-2024_crash.xlsx",
        "priority": 2,
    },
)

# Canonical names are separated from source spellings so that a change in the
# public workbook produces an actionable validation error instead of a silent swap.
COLUMN_ALIASES = {
    CRASH_ID: ("crash_id", "crash id"),
    YEAR: ("crash_year", "crash year", "year", "year_of_crash"),
    TARGET: ("degree_of_crash_detailed", "degree of crash detailed"),
    "street_lighting": ("street_lighting", "street lighting"),
    "other_tu_type": ("other_tu_type", "other tu type"),
    "no_of_traffic_units_involved": (
        "no_of_traffic_units_involved",
        "no of traffic units involved",
    ),
    "key_tu_type": ("key_tu_type", "key tu type"),
    "speed_limit_num": ("speed_limit_num", "speed limit num", "speed_limit"),
    "type_of_location": ("type_of_location", "type of location"),
    "urbanisation": ("urbanisation", "urbanization"),
    "natural_lighting": ("natural_lighting", "natural lighting"),
}

FEATURES = [
    "street_lighting",
    "other_tu_type",
    "no_of_traffic_units_involved",
    "key_tu_type",
    "speed_limit_num",
    "type_of_location",
    "urbanisation",
    "natural_lighting",
]
NUMERIC_FEATURES = ["no_of_traffic_units_involved", "speed_limit_num"]
CATEGORICAL_FEATURES = [name for name in FEATURES if name not in NUMERIC_FEATURES]


@dataclass(frozen=True)
class SplitYears:
    train_start: int = 2016
    train_end: int = 2022
    validation: int = 2023
    test: int = 2024


SPLIT_YEARS = SplitYears()
