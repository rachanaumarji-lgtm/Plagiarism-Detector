import string
import unicodedata


def is_separator(character):
    """Identify whitespace and punctuation."""

    return (
        character.isspace()
        or character in string.punctuation
        or unicodedata.category(character).startswith("P")
    )


def normalize_text(text):
    """
    Normalize text and return the original index map.

    Returns:
        normalized_text: Cleaned text
        index_map: Original position of each character
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    normalized = []
    index_map = []

    pending_space = None

    for original_index, character in enumerate(text):

        if is_separator(character):

            if normalized and pending_space is None:
                pending_space = original_index

            continue

        if pending_space is not None:
            normalized.append(" ")
            index_map.append(pending_space)

            pending_space = None

        for lowered_character in character.lower():
            normalized.append(lowered_character)
            index_map.append(original_index)

    return "".join(normalized), index_map


def original_span(index_map, start, end):
    """
    Convert a normalized character interval
    into an original text interval.

    The end position is exclusive.
    """

    if not 0 <= start < end <= len(index_map):
        raise ValueError("Invalid normalized text interval.")

    original_start = index_map[start]
    original_end = index_map[end - 1] + 1

    return original_start, original_end


def normalize_documents(documents):
    """Normalize a dictionary of documents."""

    results = {}

    for document_id, text in documents.items():

        normalized, index_map = normalize_text(text)

        results[document_id] = {
            "original_text": text,
            "normalized_text": normalized,
            "index_map": index_map
        }

    return results


if __name__ == "__main__":

    sample = "  Hello, WORLD!\nData   Structures.  "

    normalized, index_map = normalize_text(sample)

    print("=" * 50)
    print("TEXT NORMALIZATION DEMONSTRATION")
    print("=" * 50)

    print("\nOriginal text:")
    print(repr(sample))

    print("\nNormalized text:")
    print(normalized)

    print("\nIndex map:")
    print(index_map)

    print("\nOriginal length:", len(sample))
    print("Normalized length:", len(normalized))

    word_start = normalized.index("world")
    word_end = word_start + len("world")

    start, end = original_span(
        index_map,
        word_start,
        word_end
    )

    print("\nRecovered original word:")
    print(sample[start:end])

    print("=" * 50)