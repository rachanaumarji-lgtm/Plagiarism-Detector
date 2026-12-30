import pytest

from plagiarism_detector.exact_match import (
    build_lps,
    kmp_search,
    rabin_karp_search,
    find_exact_overlaps,
    exact_coverage,
    analyze_exact_overlap
)


@pytest.mark.parametrize(
    "search",
    [kmp_search, rabin_karp_search]
)
def test_overlapping_matches(search):

    assert search("ABABABA", "ABA") == [0, 2, 4]


@pytest.mark.parametrize(
    "search",
    [kmp_search, rabin_karp_search]
)
def test_missing_pattern(search):

    assert search("hello world", "python") == []


@pytest.mark.parametrize(
    "search",
    [kmp_search, rabin_karp_search]
)
def test_empty_pattern(search):

    assert search("hello", "") == []


@pytest.mark.parametrize(
    "search",
    [kmp_search, rabin_karp_search]
)
def test_unicode_matching(search):

    assert search("café café", "café") == [0, 5]


def test_lps_array():

    assert build_lps("ABABCABAB") == [
        0, 0, 1, 2, 0, 1, 2, 3, 4
    ]


@pytest.mark.parametrize(
    "algorithm",
    ["kmp", "rabin_karp"]
)
def test_window_merging(algorithm):

    matches = find_exact_overlaps(
        "xxabcdefghyy",
        "zzabcdefghww",
        window_size=4,
        algorithm=algorithm
    )

    assert len(matches) == 1
    assert matches[0]["query_start"] == 2
    assert matches[0]["query_end"] == 10
    assert matches[0]["length"] == 8


def test_overlapping_coverage():

    matches = [
        {"query_start": 0, "query_end": 5},
        {"query_start": 3, "query_end": 8}
    ]

    assert exact_coverage(
        10,
        matches
    ) == pytest.approx(0.8)


def test_short_document():

    matches = find_exact_overlaps(
        "hello",
        "say hello now",
        window_size=30
    )

    assert exact_coverage(5, matches) == 1.0


def test_no_exact_overlap():

    matches = find_exact_overlaps(
        "abcdef",
        "uvwxyz",
        window_size=3
    )

    assert matches == []
    assert exact_coverage(6, matches) == 0.0


def test_original_text_recovery():

    query = "HELLO, World!"

    result = analyze_exact_overlap(
        query,
        "The hello world example.",
        window_size=5
    )

    assert result["exact_coverage"] == 1.0

    match = result["matches"][0]

    recovered = query[
        match["query_original_start"]:
        match["query_original_end"]
    ]

    assert recovered == "HELLO, World"


def test_invalid_configuration():

    with pytest.raises(ValueError):

        find_exact_overlaps(
            "hello",
            "hello",
            window_size=0
        )

    with pytest.raises(ValueError):

        find_exact_overlaps(
            "hello",
            "hello",
            algorithm="unknown"
        )