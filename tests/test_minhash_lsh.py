import pytest

from plagiarism_detector.minhash_lsh import (
    minhash_signature,
    signature_for_text,
    minhash_similarity,
    MinHashLSH
)


def test_signature_size():

    signature = minhash_signature(
        {10, 20, 30}
    )

    assert len(signature) == 100


def test_deterministic_signature():

    first = minhash_signature({1, 2, 3})
    second = minhash_signature({3, 2, 1})

    assert first == second


def test_normalized_signature():

    first = signature_for_text(
        "DATA structures are very useful!"
    )

    second = signature_for_text(
        "data structures are very useful"
    )

    assert first == second


def test_empty_signature():

    assert minhash_signature(set()) is None

    assert signature_for_text("") is None


def test_identical_similarity():

    signature = minhash_signature(
        {1, 2, 3}
    )

    assert minhash_similarity(
        signature,
        signature
    ) == 1.0


def test_disjoint_similarity():

    first = minhash_signature(
        {1, 2, 3}
    )

    second = minhash_signature(
        {4, 5, 6}
    )

    assert minhash_similarity(
        first,
        second
    ) == 0.0


def test_signature_length_mismatch():

    with pytest.raises(ValueError):

        minhash_similarity(
            (1, 2),
            (1, 2, 3)
        )


def test_band_configuration():

    index = MinHashLSH()

    signature = index.create_signature(
        "data structures organize useful information"
    )

    keys = index.band_keys(signature)

    assert index.bands == 20
    assert index.rows == 5
    assert index.num_hashes == 100

    assert len(keys) == 20

    assert all(
        len(key[1]) == 5
        for key in keys
    )


def test_identical_document_retrieval():

    index = MinHashLSH()

    text = "data structures improve computer programs"

    index.add_document("doc1", text)

    results = index.query(text)

    assert results[0]["document_id"] == "doc1"
    assert results[0]["estimated_jaccard"] == 1.0
    assert results[0]["matching_bands"] == 20


def test_near_duplicate_retrieval():

    index = MinHashLSH()

    words = [
        f"word{i}"
        for i in range(100)
    ]

    original = " ".join(words)

    words[-1] = "replacement"

    modified = " ".join(words)

    index.add_document(
        "original",
        original
    )

    results = index.query(modified)

    assert len(results) >= 1

    assert results[0]["document_id"] == "original"

    assert results[0]["estimated_jaccard"] >= 0.85


def test_unrelated_document():

    index = MinHashLSH()

    index.add_document(
        "doc1",
        "data structures improve computer programs"
    )

    results = index.query(
        "flowers grow under bright sunlight"
    )

    assert results == []


def test_replace_document():

    index = MinHashLSH()

    old_text = (
        "data structures improve computer programs"
    )

    index.add_document("doc1", old_text)

    index.add_document(
        "doc1",
        "green plants require sunlight"
    )

    assert index.query(old_text) == []

    assert index.summary()["indexed_documents"] == 1


def test_remove_document():

    index = MinHashLSH()

    index.add_document(
        "doc1",
        "data structures organize information"
    )

    assert index.remove_document("doc1") is True

    assert index.summary()["indexed_documents"] == 0

    assert index.summary()["active_buckets"] == 0


def test_empty_document():

    index = MinHashLSH()

    index.add_document("empty", "")

    assert index.candidate_ids("") == set()

    assert index.query("") == []

    assert index.summary()["active_buckets"] == 0


def test_top_k():

    index = MinHashLSH()

    text = "data structures improve computer programs"

    index.add_document("doc1", text)
    index.add_document("doc2", text)

    results = index.query(text, top_k=1)

    assert len(results) == 1


def test_invalid_configuration():

    with pytest.raises(ValueError):
        MinHashLSH(bands=0)

    with pytest.raises(ValueError):
        MinHashLSH(rows=0)

    with pytest.raises(ValueError):
        minhash_signature({1, 2}, num_hashes=0)

    with pytest.raises(ValueError):
        MinHashLSH().query("hello world", top_k=0)