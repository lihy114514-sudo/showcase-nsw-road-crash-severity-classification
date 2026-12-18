from __future__ import annotations

import json
from argparse import ArgumentParser

import pandas as pd

from .config import CLASS_ORDER, FEATURES, PROCESSED_DIR, RESULTS_DIR, TARGET
from .data import expanding_year_folds, prepare_crash_data, split_by_year
from .download import download_sources
from .modeling import evaluate, training_permutation_importance, tune_with_expanding_folds, validation_comparison


def run_pipeline(skip_download: bool = False) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not skip_download:
        download_sources()

    data, missing = prepare_crash_data()
    splits = split_by_year(data)
    data.to_parquet(PROCESSED_DIR / "crash_model_data.parquet", index=False)
    missing.to_csv(RESULTS_DIR / "missingness_report.csv", index=False)
    data[TARGET].value_counts().reindex(CLASS_ORDER, fill_value=0).rename_axis("severity").reset_index(name="crashes").to_csv(
        RESULTS_DIR / "class_distribution.csv", index=False
    )

    cv_results, selected = tune_with_expanding_folds(splits["train"], expanding_year_folds(splits["train"]))
    cv_results.to_csv(RESULTS_DIR / "cv_tuning_results.csv", index=False)
    validation, _ = validation_comparison(splits["train"], splits["validation"], selected)
    validation.to_csv(RESULTS_DIR / "validation_comparison.csv", index=False)

    winner = str(validation.iloc[0]["model"])
    winner_parameters = selected[winner]
    combined = pd.concat([splits["train"], splits["validation"]], ignore_index=True)
    from .modeling import build_pipeline

    final_model = build_pipeline(winner, winner_parameters)
    final_model.fit(combined[FEATURES], combined[TARGET])
    test_metrics, class_report, matrix = evaluate(final_model, splits["test"])
    pd.DataFrame([{"model": winner, "parameters": str(winner_parameters), **test_metrics}]).to_csv(
        RESULTS_DIR / "test_metrics.csv", index=False
    )
    class_report.to_csv(RESULTS_DIR / "test_class_report.csv")
    pd.DataFrame(matrix, index=CLASS_ORDER, columns=CLASS_ORDER).rename_axis("actual").to_csv(
        RESULTS_DIR / "test_confusion_matrix.csv"
    )
    training_permutation_importance(final_model, splits["train"]).to_csv(RESULTS_DIR / "permutation_importance.csv", index=False)

    summary = {
        "selected_model": winner,
        "selected_parameters": winner_parameters,
        "test_metrics": test_metrics,
        "rows": {name: int(len(split)) for name, split in splits.items()},
    }
    (RESULTS_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = ArgumentParser(description="Build the NSW crash severity portfolio analysis.")
    parser.add_argument("--skip-download", action="store_true", help="Use workbooks already in data/raw.")
    args = parser.parse_args()
    run_pipeline(skip_download=args.skip_download)


if __name__ == "__main__":
    main()
