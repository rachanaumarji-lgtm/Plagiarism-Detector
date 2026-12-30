import math

import pytest

from plagiarism_detector.similarity import (
    word_ngrams,
    ngram_jaccard,
    TfidfVectorizer,
    cosine_similarity,
    tfidf_cosine,
    score_similarity
)


def test_word_ngrams():

    result = word_ngrams(
        "data structures are useful",
        n=2
    )

    assert result == {
        ("data", "structures"),
        ("structures", "are"),
        ("are", "useful")
    }


def test_short_ngram_text():

    assert word_ngrams(
        "hello",
        n=2
    ) == set()


def test_invalid_ngram_size():

    with pytest.raises(ValueError):

        word_ngrams(
            "hello world",
            n=0
        )


def test_identical_jaccard():

    assert ngram_jaccard(
        "Data structures are useful!",
        "data structures are useful"
    ) == 1.0


def test_partial_jaccard():

    result = ngram_jaccard(
        "data structures are useful",
        "data structures are efficient"
    )

    assert result == pytest.approx(0.5)


def test_unrelated_jaccard():

    assert ngram_jaccard(
        "data structures",
        "green plants"
    ) == 0.0


def test_empty_jaccard():

    assert ngram_jaccard("", "") == 0.0


def test_idf_importance():

    vectorizer = TfidfVectorizer()

    vectorizer.fit([
        "data algorithm",
        "data structures",
        "data"
    ])

    assert (
        vectorizer.idf["algorithm"]
        > vectorizer.idf["data"]
    )


def test_tfidf_weights():

    vectorizer = TfidfVectorizer()

    vectorizer.fit([
        "cat dog",
        "cat"
    ])

    vector = vectorizer.transform(
        "cat cat dog"
    )

    assert vector["cat"] == pytest.approx(
        2 / 3
    )

    expected_dog = (
        (1 / 3)
        * (math.log(3 / 2) + 1)
    )

    assert vector["dog"] == pytest.approx(
        expected_dog
    )


def test_unseen_words():

    vectorizer = TfidfVectorizer()

    vectorizer.fit([
        "data structures"
    ])

    vector = vectorizer.transform(
        "data algorithms"
    )

    assert "algorithms" in vector

    assert vector["algorithms"] > 0


def test_transform_before_fit():

    with pytest.raises(ValueError):

        TfidfVectorizer().transform(
            "hello world"
        )


def test_identical_cosine():

    first = {
        "data": 1.0,
        "structures": 2.0
    }

    assert cosine_similarity(
        first,
        first
    ) == pytest.approx(1.0)


def test_orthogonal_vectors():

    assert cosine_similarity(
        {"data": 1.0},
        {"plants": 1.0}
    ) == 0.0


def test_empty_cosine():

    assert cosine_similarity(
        {},
        {"data": 1.0}
    ) == 0.0


def test_normalized_tfidf():

    result = tfidf_cosine(
        "DATA STRUCTURES!",
        "data structures"
    )

    assert result == pytest.approx(1.0)


def test_modified_document_similarity():

    query = (
        "data structures organize information "
        "and improve programs"
    )

    modified = (
        "data structures improve programs "
        "and organize information"
    )

    unrelated = (
        "plants produce food using sunlight"
    )

    modified_score = tfidf_cosine(
        query,
        modified
    )

    unrelated_score = tfidf_cosine(
        query,
        unrelated
    )

    assert modified_score > unrelated_score


def test_combined_similarity():

    text = "data structures are useful"

    vectorizer = TfidfVectorizer().fit(
        [text]
    )

    result = score_similarity(
        text,
        text,
        vectorizer=vectorizer
    )

    assert result["tfidf_cosine"] == pytest.approx(1.0)

    assert result["ngram_jaccard"] == 1.0

    assert result["ngram_size"] == 2


def test_reference_corpus():

    corpus = [
        "data structures",
        "computer algorithms",
        "green plants"
    ]

    result = tfidf_cosine(
        "data structures",
        "data structures",
        corpus=corpus
    )

    assert result == pytest.approx(1.0)