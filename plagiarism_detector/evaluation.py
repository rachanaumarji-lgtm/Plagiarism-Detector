import json

from pathlib import Path

from plagiarism_detector.scoring import score_document

from plagiarism_detector.similarity import TfidfVectorizer


def score_pairs(pairs):
    """Calculate similarity scores for labeled pairs."""

    vectorizer = TfidfVectorizer()

    vectorizer.fit([
        pair["reference"]
        for pair in pairs
    ])

    scored = []

    for pair in pairs:

        result = score_document(
            pair["query"],
            pair["reference"],
            vectorizer=vectorizer
        )

        scored.append({
            "id": pair["id"],
            "label": pair["label"],
            "score": result["score"]
        })

    return scored


def evaluate_threshold(scored_pairs, threshold):
    """Evaluate classification at a selected threshold."""

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for pair in scored_pairs:

        predicted = int(
            pair["score"] >= threshold
        )

        actual = pair["label"]

        if predicted == 1 and actual == 1:
            tp += 1

        elif predicted == 0 and actual == 0:
            tn += 1

        elif predicted == 1 and actual == 0:
            fp += 1

        else:
            fn += 1

    precision = (
        tp / (tp + fp)
        if tp + fp
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    total = tp + tn + fp + fn

    accuracy = (
        (tp + tn) / total
        if total
        else 0.0
    )

    return {
        "threshold": threshold,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy
    }


def select_threshold(scored_pairs):
    """Select a threshold using validation F1 scores."""

    results = [
        evaluate_threshold(
            scored_pairs,
            threshold
        )
        for threshold in range(0, 101, 5)
    ]

    return max(
        results,
        key=lambda result: (
            result["f1"],
            result["precision"],
            result["threshold"]
        )
    )


def run_evaluation(
    dataset_path="data/labeled_pairs.json"
):

    with open(
        dataset_path,
        encoding="utf-8-sig"
    ) as file:

        dataset = json.load(file)

    validation_pairs = [
        pair
        for pair in dataset
        if pair["split"] == "validation"
    ]

    test_pairs = [
        pair
        for pair in dataset
        if pair["split"] == "test"
    ]

    validation_scores = score_pairs(
        validation_pairs
    )

    test_scores = score_pairs(
        test_pairs
    )

    best = select_threshold(
        validation_scores
    )

    threshold = best["threshold"]

    test_metrics = evaluate_threshold(
        test_scores,
        threshold
    )

    print("=" * 60)
    print("SIMILARITY THRESHOLD EVALUATION")
    print("=" * 60)

    print("\nValidation examples:")

    for pair in validation_scores:

        print(
            f'{pair["id"]} | '
            f'Label: {pair["label"]} | '
            f'Score: {pair["score"]:.2f}'
        )

    print("\nThreshold comparison:")

    print(
        f'{"Threshold":<12}'
        f'{"Precision":<12}'
        f'{"Recall":<12}'
        f'{"F1":<12}'
    )

    for candidate in range(0, 101, 10):

        metrics = evaluate_threshold(
            validation_scores,
            candidate
        )

        print(
            f'{candidate:<12}'
            f'{metrics["precision"]:<12.3f}'
            f'{metrics["recall"]:<12.3f}'
            f'{metrics["f1"]:<12.3f}'
        )

    print("\nSelected threshold:", threshold)

    print(
        "Validation F1:",
        round(best["f1"], 4)
    )

    print("\nHeld-out test examples:")

    for pair in test_scores:

        print(
            f'{pair["id"]} | '
            f'Label: {pair["label"]} | '
            f'Score: {pair["score"]:.2f}'
        )

    print("\nTest metrics:")

    for name, value in test_metrics.items():

        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    report = {
        "selected_threshold": threshold,
        "validation_metrics": best,
        "test_metrics": test_metrics,
        "validation_scores": validation_scores,
        "test_scores": test_scores
    }

    output_directory = Path("artifacts")

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_directory / "threshold_evaluation.json"
    )

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nEvaluation report saved to:", output_path)

    print(
        "\nNote: This is a synthetic demonstration, "
        "not a production-validated plagiarism threshold."
    )

    print("=" * 60)

    return report


if __name__ == "__main__":
    run_evaluation()