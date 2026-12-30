import pytest

from plagiarism_detector.normalizer import (
    normalize_text,
    original_span,
    normalize_documents
)


def test_basic_normalization():

    text = "HELLO, World!"

    normalized, index_map = normalize_text(text)

    assert normalized == "hello world"
    assert len(normalized) == len(index_map)


def test_punctuation_separation():

    normalized, _ = normalize_text(
        "hello,world!data-structures"
    )

    assert normalized == "hello world data structures"


def test_whitespace_collapse():

    normalized, index_map = normalize_text(
        "\tA \n B  "
    )

    assert normalized == "a b"
    assert index_map == [1, 2, 5]


def test_unicode_punctuation():

    normalized, _ = normalize_text(
        "“Data”—Structures!"
    )

    assert normalized == "data structures"


def test_original_index_mapping():

    text = "Hello, WORLD!"

    normalized, index_map = normalize_text(text)

    start, end = original_span(index_map, 6, 11)

    assert normalized[6:11] == "world"
    assert text[start:end] == "WORLD"


@pytest.mark.parametrize(
    "text",
    ["", "   \n\t", "!!!"]
)
def test_empty_normalized_text(text):

    normalized, index_map = normalize_text(text)

    assert normalized == ""
    assert index_map == []


def test_unicode_lowercase_expansion():

    normalized, index_map = normalize_text("İ")

    assert normalized == "İ".lower()
    assert index_map == [0] * len(normalized)


def test_invalid_interval():

    _, index_map = normalize_text("hello")

    with pytest.raises(ValueError):
        original_span(index_map, -1, 3)

    with pytest.raises(ValueError):
        original_span(index_map, 0, 10)


def test_multiple_documents():

    documents = {
        "doc1": "HELLO, WORLD!",
        "doc2": "Data   Structures."
    }

    results = normalize_documents(documents)

    assert results["doc1"]["normalized_text"] == "hello world"

    assert results["doc2"]["normalized_text"] == "data structures"

    assert results["doc1"]["original_text"] == documents["doc1"]


def test_invalid_input():

    with pytest.raises(TypeError):
        normalize_text(123)