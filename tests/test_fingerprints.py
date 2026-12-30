import pytest

from plagiarism_detector.fingerprints import (
    k_shingles,
    stable_hash,
    winnow,
    fingerprint_document,
    fingerprint_hashes,
    fingerprint_overlap,
    FingerprintIndex
)


def test_k_shingles():

    assert k_shingles(
        "data structures are useful",
        k=3
    ) == [
        "data structures are",
        "structures are useful"
    ]


def test_short_text():

    assert k_shingles("hello world", k=3) == []


def test_invalid_k():

    with pytest.raises(ValueError):
        k_shingles("hello world", k=0)


def test_stable_hash():

    assert stable_hash("hello") == stable_hash("hello")

    assert stable_hash("hello") != stable_hash("world")


def test_winnowing_minimum():

    result = winnow(
        [8, 3, 3, 9, 1, 7, 2],
        window_size=3
    )

    assert [
        (item.hash_value, item.position)
        for item in result
    ] == [
        (3, 2),
        (1, 4)
    ]


def test_rightmost_tie_breaking():

    result = winnow(
        [5, 5, 5, 5],
        window_size=2
    )

    assert [
        item.position for item in result
    ] == [1, 2, 3]


def test_oversized_window():

    result = winnow(
        [8, 2, 4],
        window_size=9
    )

    assert len(result) == 1
    assert result[0].hash_value == 2
    assert result[0].position == 1


def test_empty_hashes():

    assert winnow([]) == []


def test_invalid_window():

    with pytest.raises(ValueError):
        winnow([1, 2, 3], window_size=0)


def test_normalized_fingerprints():

    first = fingerprint_document(
        "DATA STRUCTURES ARE VERY USEFUL!"
    )

    second = fingerprint_document(
        "data structures are very useful"
    )

    assert first == second
    assert len(first) > 0


def test_fingerprint_overlap():

    assert fingerprint_overlap(
        {1, 2, 3},
        {2, 3, 4}
    ) == pytest.approx(0.5)

    assert fingerprint_overlap(
        set(),
        set()
    ) == 0.0


def test_inverted_index_query():

    index = FingerprintIndex(
        k=2,
        window_size=2
    )

    index.add_document(
        "doc1",
        "data structures improve computer programs"
    )

    index.add_document(
        "doc2",
        "plants require sunlight and water"
    )

    results = index.query(
        "DATA STRUCTURES improve computer programs!"
    )

    assert len(results) == 1
    assert results[0]["document_id"] == "doc1"

    assert results[0]["fingerprint_overlap"] == 1.0


def test_replace_document():

    index = FingerprintIndex(
        k=2,
        window_size=1
    )

    old_text = "data structures improve programs"

    index.add_document(
        "doc1",
        old_text
    )

    index.add_document(
        "doc1",
        "green plants need sunlight"
    )

    assert index.query(old_text) == []
    assert index.summary()["indexed_documents"] == 1


def test_remove_document():

    index = FingerprintIndex(
        k=2,
        window_size=1
    )

    index.add_document(
        "doc1",
        "data structures improve programs"
    )

    assert index.remove_document("doc1") is True

    assert index.summary()["indexed_documents"] == 0
    assert index.summary()["unique_fingerprints"] == 0


def test_no_shared_fingerprints():

    index = FingerprintIndex()

    index.add_document(
        "doc1",
        "data structures organize information"
    )

    results = index.query(
        "flowers grow under bright sunlight"
    )

    assert results == []


def test_invalid_top_k():

    index = FingerprintIndex()

    with pytest.raises(ValueError):

        index.query(
            "data structures are useful",
            top_k=0
        )