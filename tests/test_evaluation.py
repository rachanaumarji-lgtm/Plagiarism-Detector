import pytest

from plagiarism_detector.evaluation import (
    evaluate_threshold,
    select_threshold
)


def test_evaluation_metrics():

    pairs = [
        {"score": 90, "label": 1},
        {"score": 60, "label": 0},
        {"score": 40, "label": 1},
        {"score": 20, "label": 0}
    ]

    result = evaluate_threshold(
        pairs,
        threshold=50
    )

    assert result["true_positives"] == 1
    assert result["true_negatives"] == 1
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1

    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)


def test_threshold_selection():

    pairs = [
        {"score": 90, "label": 1},
        {"score": 70, "label": 1},
        {"score": 60, "label": 0},
        {"score": 20, "label": 0}
    ]

    result = select_threshold(pairs)

    assert result["threshold"] == 70
    assert result["f1"] == pytest.approx(1.0)


def test_no_predicted_positives():

    pairs = [
        {"score": 10, "label": 1},
        {"score": 5, "label": 0}
    ]

    result = evaluate_threshold(
        pairs,
        threshold=90
    )

    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0