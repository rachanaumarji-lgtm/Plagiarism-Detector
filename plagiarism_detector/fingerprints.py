import hashlib

from collections import defaultdict, deque
from dataclasses import dataclass

from plagiarism_detector.normalizer import normalize_text


@dataclass(frozen=True)
class Fingerprint:

    hash_value: int
    position: int


def k_shingles(normalized_text, k=3):
    """Generate overlapping k-word shingles."""

    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")

    words = normalized_text.split()

    return [
        " ".join(words[i:i + k])
        for i in range(len(words) - k + 1)
    ]


def stable_hash(text):
    """Generate a deterministic 64-bit hash."""

    digest = hashlib.blake2b(
        text.encode("utf-8"),
        digest_size=8
    ).digest()

    return int.from_bytes(
        digest,
        byteorder="big"
    )


def shingle_hashes(normalized_text, k=3):
    """Convert shingles into numerical hashes."""

    return [
        stable_hash(shingle)
        for shingle in k_shingles(normalized_text, k)
    ]


def winnow(hashes, window_size=4):
    """
    Select minimum hashes from sliding windows.

    When hashes are equal, select the rightmost
    occurrence.
    """

    if not isinstance(window_size, int) or window_size < 1:

        raise ValueError(
            "Window size must be a positive integer."
        )

    if not hashes:
        return []

    size = min(window_size, len(hashes))

    queue = deque()
    fingerprints = []

    last_position = -1

    for position, hash_value in enumerate(hashes):

        while queue and queue[0] <= position - size:
            queue.popleft()

        while queue and hashes[queue[-1]] >= hash_value:
            queue.pop()

        queue.append(position)

        if position >= size - 1:

            minimum_position = queue[0]

            if minimum_position != last_position:

                fingerprints.append(
                    Fingerprint(
                        hash_value=hashes[minimum_position],
                        position=minimum_position
                    )
                )

                last_position = minimum_position

    return fingerprints


def fingerprint_document(
    text,
    k=3,
    window_size=4
):
    """Normalize and fingerprint a document."""

    normalized, _ = normalize_text(text)

    hashes = shingle_hashes(
        normalized,
        k=k
    )

    return winnow(
        hashes,
        window_size=window_size
    )


def fingerprint_hashes(
    text,
    k=3,
    window_size=4
):
    """Return unique fingerprint hash values."""

    return {
        fingerprint.hash_value
        for fingerprint in fingerprint_document(
            text,
            k=k,
            window_size=window_size
        )
    }


def fingerprint_overlap(first, second):
    """Calculate Jaccard overlap of fingerprint sets."""

    first = set(first)
    second = set(second)

    union = first | second

    if not union:
        return 0.0

    intersection = first & second

    return len(intersection) / len(union)


class FingerprintIndex:
    """Inverted index for document fingerprints."""

    def __init__(self, k=3, window_size=4):

        if k < 1 or window_size < 1:
            raise ValueError("Invalid index configuration.")

        self.k = k
        self.window_size = window_size

        self.documents = {}

        self.inverted_index = defaultdict(set)

    def add_document(self, document_id, text):

        if not document_id:
            raise ValueError("Document ID cannot be empty.")

        hashes = fingerprint_hashes(
            text,
            k=self.k,
            window_size=self.window_size
        )

        # Remove old fingerprints when replacing
        # an existing document.
        if document_id in self.documents:
            self.remove_document(document_id)

        self.documents[document_id] = hashes

        for hash_value in hashes:

            self.inverted_index[hash_value].add(
                document_id
            )

        return len(hashes)

    def remove_document(self, document_id):

        hashes = self.documents.pop(
            document_id,
            None
        )

        if hashes is None:
            return False

        for hash_value in hashes:

            self.inverted_index[hash_value].discard(
                document_id
            )

            if not self.inverted_index[hash_value]:

                del self.inverted_index[hash_value]

        return True

    def query(self, text, top_k=5):

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be positive.")

        query_hashes = fingerprint_hashes(
            text,
            k=self.k,
            window_size=self.window_size
        )

        candidates = defaultdict(int)

        for hash_value in query_hashes:

            for document_id in self.inverted_index.get(
                hash_value,
                set()
            ):

                candidates[document_id] += 1

        results = []

        for document_id, shared_count in candidates.items():

            similarity = fingerprint_overlap(
                query_hashes,
                self.documents[document_id]
            )

            results.append({
                "document_id": document_id,
                "shared_fingerprints": shared_count,
                "fingerprint_overlap": similarity
            })

        results.sort(
            key=lambda item: (
                -item["fingerprint_overlap"],
                -item["shared_fingerprints"],
                item["document_id"]
            )
        )

        return results[:top_k]

    def summary(self):

        return {
            "indexed_documents": len(self.documents),
            "unique_fingerprints": len(self.inverted_index),
            "k": self.k,
            "window_size": self.window_size
        }


if __name__ == "__main__":

    example = (
        "Data structures help organize information "
        "and improve the efficiency of computer programs."
    )

    normalized, _ = normalize_text(example)

    print("=" * 55)
    print("DOCUMENT FINGERPRINTING DEMONSTRATION")
    print("=" * 55)

    print("\nOriginal text:")
    print(example)

    print("\nThree-word shingles:")

    for shingle in k_shingles(normalized):
        print(shingle)

    print("\nSelected fingerprints:")

    for fingerprint in fingerprint_document(example):

        print(
            "Hash:", fingerprint.hash_value,
            "| Position:", fingerprint.position
        )

    index = FingerprintIndex(
        k=3,
        window_size=4
    )

    index.add_document(
        "doc1",
        example
    )

    index.add_document(
        "doc2",
        example.replace(
            "computer programs",
            "software applications"
        )
    )

    index.add_document(
        "doc3",
        "Photosynthesis allows green plants "
        "to produce food using sunlight."
    )

    print("\nInverted index summary:")
    print(index.summary())

    print("\nMost similar documents:")

    for result in index.query(example):
        print(result)

    print("=" * 55)