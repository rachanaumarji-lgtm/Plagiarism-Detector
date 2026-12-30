import pytest

from plagiarism_detector.scoring import (
    DEFAULT_WEIGHTS,
    normalize_weights,
    blend_score,
    score_document,
    score_documents
)


def test_maximum_score():

    assert blend_score(
        1, 1, 1, 1
    ) == 100.0


def test_minimum_score():

    assert blend_score(
        0, 0, 0, 0
    ) == 0.0


def test_weighted_score_calculation():

    result = blend_score(
        0.8,
        0.6,
        0.7,
        0.5
    )

    assert result == pytest.approx(68.5)


def test_weight_normalization():

    normalized = normalize_weights({
        "exact_coverage": 40,
        "winnowing_overlap": 25,
        "tfidf_cosine": 20,
        "ngram_jaccard": 15
    })

    assert normalized == pytest.approx(
        DEFAULT_WEIGHTS
    )

    assert sum(normalized.values()) == pytest.approx(1.0)


def test_custom_weights():

    weights = {
        "exact_coverage": 1,
        "winnowing_overlap": 0,
        "tfidf_cosine": 0,
        "ngram_jaccard": 0
    }

    assert blend_score(
        0.75,
        0,
        0,
        0,
        weights=weights
    ) == 75.0


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan")]
)
def test_invalid_component(value):

    with pytest.raises(ValueError):

        blend_score(
            value,
            0.5,
            0.5,
            0.5
        )


def test_invalid_weights():

    with pytest.raises(ValueError):

        normalize_weights({
            "exact_coverage": 1
        })

    with pytest.raises(ValueError):

        normalize_weights({
            name: 0
            for name in DEFAULT_WEIGHTS
        })


def test_identical_document():

    text = (
        "Data structures organize information "
        "and improve computer program efficiency."
    )

    result = score_document(
        text,
        text
    )

    assert result["score"] == 100.0

    for value in result["components"].values():

        assert value == pytest.approx(1.0)


def test_unrelated_document():

    result = score_document(
        "data structures organize computer information",
        "flowers grow naturally under bright sunlight"
    )

    assert result["score"] == 0.0


def test_modified_document():

    original = (
        "Data structures organize information "
        "and improve computer program efficiency."
    )

    modified = (
        "Data structures organize information "
        "and improve software performance."
    )

    related_result = score_document(
        original,
        modified
    )

    unrelated_result = score_document(
        original,
        "plants require sunlight and water to grow"
    )

    assert related_result["score"] > (
        unrelated_result["score"]
    )

    assert 0 < related_result["score"] < 100


def test_empty_document():

    result = score_document(
        "",
        "data structures are useful"
    )

    assert result["score"] == 0.0


def test_ranked_documents():

    query = (
        "Data structures organize information "
        "and improve computer program efficiency."
    )

    documents = {
        "unrelated": "Plants grow under sunlight.",
        "identical": query,
        "modified": query.replace(
            "computer program efficiency",
            "software performance"
        )
    }

    result = score_documents(
        query,
        documents,
        top_k=2
    )

    assert result["overall_score"] == 100.0

    assert result["evaluated_documents"] == 3

    assert len(result["results"]) == 2

    assert result["results"][0]["document_id"] == "identical"

    assert result["results"][1]["document_id"] == "modified"


def test_empty_collection():

    result = score_documents(
        "data structures",
        {}
    )

    assert result["overall_score"] == 0.0
    assert result["evaluated_documents"] == 0
    assert result["results"] == []


def test_invalid_top_k():

    with pytest.raises(ValueError):

        score_documents(
            "hello world",
            {},
            top_k=0
        )