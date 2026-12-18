from __future__ import annotations

from nsw_crash_severity.config import CLASS_ORDER
from nsw_crash_severity.modeling import macro_f1_zero


def test_macro_f1_zero_penalises_an_unpredicted_class() -> None:
    observed = CLASS_ORDER
    predicted = ["Fatal", "Fatal", "Moderate Injury", "Minor/Other Injury", "Non-casualty (towaway)"]
    score = macro_f1_zero(observed, predicted)
    assert 0 <= score < 1
