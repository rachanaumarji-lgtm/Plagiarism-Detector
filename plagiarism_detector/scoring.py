import math

from plagiarism_detector.exact_match import (
    analyze_exact_overlap
)

from plagiarism_detector.fingerprints import (
    fingerprint_hashes,
    fingerprint_overlap
)

from plagiarism_detector.similarity import (
    TfidfVectorizer,
    score_similarity
)


DEFAULT_WEIGHTS = {
    "exact_coverage": 0.40,
    "winnowing_overlap": 0.25,
    "tfidf_cosine": 0.20,
    "ngram_jaccard": 0.15
}


def normalize_weights(weights=None):
    """Validate and normalize scoring weights."""

    if weights is None:

        return DEFAULT_WEIGHTS.copy()

    if set(weights) != set(DEFAULT_WEIGHTS):

        raise ValueError(
            "Weights must contain all four score components."
        )

    values = {
        name: float(value)
        for name, value in weights.items()
    }

    for value in values.values():

        if not math.isfinite(value) or value < 0:

            raise ValueError(
                "Weights must be finite and nonnegative."
            )

    total = sum(values.values())

    if not math.isfinite(total) or total <= 0:

        raise ValueError(
            "Total weight must be finite and positive."
        )

    return {
        name: value / total
        for name, value in values.items()
    }


def blend_score(
    exact_coverage,
    winnowing_overlap,
    tfidf_cosine,
    ngram_jaccard,
    weights=None
):
    """Combine similarity measurements into a 0-100 score."""

    components = {
        "exact_coverage": float(exact_coverage),
        "winnowing_overlap": float(winnowing_overlap),
        "tfidf_cosine": float(tfidf_cosine),
        "ngram_jaccard": float(ngram_jaccard)
    }

    for name, value in components.items():

        if not math.isfinite(value) or not 0 <= value <= 1:

            raise ValueError(
                f"{name} must be between zero and one."
            )

    normalized_weights = normalize_weights(
        weights
    )

    total_score = 100 * sum(
        components[name] * normalized_weights[name]
        for name in components
    )

    return round(
        max(0.0, min(100.0, total_score)),
        2
    )


def score_document(
    query_text,
    reference_text,
    vectorizer=None,
    window_size=30,
    k=3,
    winnow_window=4,
    n=2,
    algorithm="kmp",
    weights=None
):
    """Calculate all four document similarity measurements."""

    normalized_weights = normalize_weights(
        weights
    )

    # Component 1: Exact matching
    exact_result = analyze_exact_overlap(
        query_text,
        reference_text,
        window_size=window_size,
        algorithm=algorithm
    )

    exact = exact_result["exact_coverage"]

    # Component 2: Winnowing
    query_fingerprints = fingerprint_hashes(
        query_text,
        k=k,
        window_size=winnow_window
    )

    reference_fingerprints = fingerprint_hashes(
        reference_text,
        k=k,
        window_size=winnow_window
    )

    winnowing = fingerprint_overlap(
        query_fingerprints,
        reference_fingerprints
    )

    # Components 3 and 4: TF-IDF and Jaccard
    lexical_scores = score_similarity(
        query_text,
        reference_text,
        vectorizer=vectorizer,
        n=n
    )

    tfidf = lexical_scores["tfidf_cosine"]

    jaccard = lexical_scores["ngram_jaccard"]

    components = {
        "exact_coverage": exact,
        "winnowing_overlap": winnowing,
        "tfidf_cosine": tfidf,
        "ngram_jaccard": jaccard
    }

    final_score = blend_score(
        exact,
        winnowing,
        tfidf,
        jaccard,
        weights=normalized_weights
    )

    contributions = {
        name: round(
            value * normalized_weights[name] * 100,
            4
        )
        for name, value in components.items()
    }

    return {
        "score": final_score,
        "components": components,
        "weights": normalized_weights,
        "contributions": contributions,
        "match_count": exact_result["match_count"],
        "matches": exact_result["matches"]
    }


def score_documents(
    query_text,
    documents,
    top_k=5,
    vectorizer=None,
    **kwargs
):
    """Rank reference documents by blended similarity."""

    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be positive.")

    if not documents:

        return {
            "overall_score": 0.0,
            "evaluated_documents": 0,
            "results": []
        }

    if vectorizer is None:

        vectorizer = TfidfVectorizer()

        vectorizer.fit(
            documents.values()
        )

    results = []

    for document_id, reference_text in documents.items():

        result = score_document(
            query_text,
            reference_text,
            vectorizer=vectorizer,
            **kwargs
        )

        result["document_id"] = document_id

        results.append(result)

    results.sort(
        key=lambda item: (
            -item["score"],
            item["document_id"]
        )
    )

    return {
        "overall_score": results[0]["score"],
        "evaluated_documents": len(results),
        "results": results[:top_k]
    }


if __name__ == "__main__":

    original = (
        "Data structures organize information efficiently. "
        "They allow computer programs to process "
        "and retrieve information effectively."
    )

    modified = original.replace(
        "information effectively",
        "data quickly"
    )

    unrelated = (
        "Photosynthesis enables green plants "
        "to convert sunlight into chemical energy."
    )

    documents = {
        "doc1": original,
        "doc2": modified,
        "doc3": unrelated
    }

    result = score_documents(
        original,
        documents,
        top_k=3
    )

    print("=" * 55)
    print("BLENDED DOCUMENT SIMILARITY REPORT")
    print("=" * 55)

    print(
        "\nDocuments evaluated:",
        result["evaluated_documents"]
    )

    print(
        "Overall similarity:",
        f'{result["overall_score"]:.2f}%'
    )

    for item in result["results"]:

        print("\nDocument:", item["document_id"])

        print(
            "Final similarity score:",
            f'{item["score"]:.2f}%'
        )

        print("Individual measurements:")

        for name, value in item["components"].items():

            print(
                f"  {name}: {value * 100:.2f}%"
            )

        print("Exact matching passages:", item["match_count"])

    print("=" * 55)