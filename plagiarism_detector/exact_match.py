from collections import defaultdict

from plagiarism_detector.normalizer import (
    normalize_text,
    original_span
)


def build_lps(pattern):
    """Build the KMP longest prefix-suffix array."""

    lps = [0] * len(pattern)

    length = 0
    i = 1

    while i < len(pattern):

        if pattern[i] == pattern[length]:
            length += 1
            lps[i] = length
            i += 1

        elif length != 0:
            length = lps[length - 1]

        else:
            lps[i] = 0
            i += 1

    return lps


def kmp_search(text, pattern):
    """Return every starting position of a pattern."""

    if not pattern or len(pattern) > len(text):
        return []

    lps = build_lps(pattern)

    matches = []

    i = 0
    j = 0

    while i < len(text):

        if text[i] == pattern[j]:
            i += 1
            j += 1

            if j == len(pattern):
                matches.append(i - j)
                j = lps[j - 1]

        elif j != 0:
            j = lps[j - 1]

        else:
            i += 1

    return matches


def rabin_karp_search(text, pattern):
    """Find matches using a rolling hash."""

    n = len(text)
    m = len(pattern)

    if m == 0 or m > n:
        return []

    base = 257
    modulus = 1_000_000_007

    pattern_hash = 0
    window_hash = 0

    highest_power = pow(base, m - 1, modulus)

    for i in range(m):

        pattern_hash = (
            pattern_hash * base + ord(pattern[i])
        ) % modulus

        window_hash = (
            window_hash * base + ord(text[i])
        ) % modulus

    matches = []

    for i in range(n - m + 1):

        if pattern_hash == window_hash:

            # Verify actual characters to avoid
            # false matches from hash collisions.
            if text[i:i + m] == pattern:
                matches.append(i)

        if i < n - m:

            window_hash = (
                base * (
                    window_hash
                    - ord(text[i]) * highest_power
                )
                + ord(text[i + m])
            ) % modulus

    return matches


def merge_intervals(intervals):
    """Merge overlapping or touching intervals."""

    if not intervals:
        return []

    ordered = sorted(intervals)

    merged = [list(ordered[0])]

    for start, end in ordered[1:]:

        if start <= merged[-1][1]:

            merged[-1][1] = max(
                merged[-1][1],
                end
            )

        else:
            merged.append([start, end])

    return [tuple(interval) for interval in merged]


def find_exact_overlaps(
    query,
    reference,
    window_size=30,
    algorithm="kmp"
):
    """
    Find matching windows between normalized documents.

    Consecutive overlapping windows are merged into
    longer exact passages.
    """

    algorithms = {
        "kmp": kmp_search,
        "rabin_karp": rabin_karp_search
    }

    if algorithm not in algorithms:
        raise ValueError("Unknown search algorithm.")

    if not isinstance(window_size, int) or window_size < 1:
        raise ValueError("Window size must be a positive integer.")

    if not query or not reference:
        return []

    search_function = algorithms[algorithm]

    size = min(
        window_size,
        len(query),
        len(reference)
    )

    diagonal_matches = defaultdict(list)

    # Reuse search results for repeated windows.
    search_cache = {}

    for query_start in range(len(query) - size + 1):

        pattern = query[
            query_start:query_start + size
        ]

        if pattern not in search_cache:

            search_cache[pattern] = search_function(
                reference,
                pattern
            )

        for reference_start in search_cache[pattern]:

            offset = reference_start - query_start

            diagonal_matches[offset].append(
                (query_start, query_start + size)
            )

    overlaps = []

    for offset, intervals in diagonal_matches.items():

        for query_start, query_end in merge_intervals(
            intervals
        ):

            overlaps.append({
                "query_start": query_start,
                "query_end": query_end,

                "reference_start": query_start + offset,
                "reference_end": query_end + offset,

                "length": query_end - query_start
            })

    return sorted(
        overlaps,
        key=lambda match: (
            match["query_start"],
            match["reference_start"],
            -match["length"]
        )
    )


def exact_coverage(query_length, overlaps):
    """
    Calculate the fraction of query characters
    covered by exact matches.
    """

    if query_length <= 0:
        return 0.0

    intervals = [
        (
            match["query_start"],
            match["query_end"]
        )
        for match in overlaps
    ]

    merged = merge_intervals(intervals)

    matched_characters = sum(
        end - start
        for start, end in merged
    )

    return min(
        1.0,
        matched_characters / query_length
    )


def analyze_exact_overlap(
    query_text,
    reference_text,
    window_size=30,
    algorithm="kmp"
):
    """Normalize and compare two original documents."""

    query, query_map = normalize_text(query_text)

    reference, reference_map = normalize_text(
        reference_text
    )

    matches = find_exact_overlaps(
        query,
        reference,
        window_size=window_size,
        algorithm=algorithm
    )

    for match in matches:

        query_start, query_end = original_span(
            query_map,
            match["query_start"],
            match["query_end"]
        )

        reference_start, reference_end = original_span(
            reference_map,
            match["reference_start"],
            match["reference_end"]
        )

        match["query_original_start"] = query_start
        match["query_original_end"] = query_end

        match["reference_original_start"] = reference_start
        match["reference_original_end"] = reference_end

    coverage = exact_coverage(
        len(query),
        matches
    )

    return {
        "algorithm": algorithm,
        "window_size": window_size,
        "normalized_query_length": len(query),
        "match_count": len(matches),
        "exact_coverage": coverage,
        "matches": matches
    }


if __name__ == "__main__":

    query = (
        "Data structures organize information efficiently."
    )

    reference = (
        "Computer science studies algorithms. "
        "Data structures organize information efficiently. "
        "They improve performance."
    )

    print("=" * 55)
    print("EXACT TEXT MATCHING DEMONSTRATION")
    print("=" * 55)

    print("\nQuery document:")
    print(query)

    print("\nReference document:")
    print(reference)

    for algorithm in ["kmp", "rabin_karp"]:

        result = analyze_exact_overlap(
            query,
            reference,
            window_size=30,
            algorithm=algorithm
        )

        print("\nAlgorithm:", algorithm.upper())

        print("Matching passages:", result["match_count"])

        print(
            "Exact coverage:",
            f'{result["exact_coverage"] * 100:.2f}%'
        )

        for match in result["matches"]:

            print("\nMatched passage:")

            print(
                query[
                    match["query_original_start"]:
                    match["query_original_end"]
                ]
            )

            print("Matched characters:", match["length"])

    print("=" * 55)