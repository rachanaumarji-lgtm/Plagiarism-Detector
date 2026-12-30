import random

from collections import defaultdict
from functools import lru_cache

from plagiarism_detector.normalizer import normalize_text

from plagiarism_detector.fingerprints import (
    k_shingles,
    stable_hash
)


PRIME = (1 << 89) - 1

DEFAULT_SEED = 42

BANDS = 20
ROWS = 5
NUM_HASHES = BANDS * ROWS


@lru_cache(maxsize=32)
def hash_parameters(num_hashes, seed):
    """Generate reproducible hash function parameters."""

    generator = random.Random(seed)

    return tuple(
        (
            generator.randrange(1, PRIME),
            generator.randrange(0, PRIME)
        )
        for _ in range(num_hashes)
    )


def minhash_signature(
    values,
    num_hashes=NUM_HASHES,
    seed=DEFAULT_SEED
):
    """Create a MinHash signature from a set of hashes."""

    if not isinstance(num_hashes, int) or num_hashes < 1:

        raise ValueError(
            "Number of hashes must be positive."
        )

    values = set(values)

    if not values:
        return None

    parameters = hash_parameters(
        num_hashes,
        seed
    )

    signature = []

    for a, b in parameters:

        minimum = min(
            (a * value + b) % PRIME
            for value in values
        )

        signature.append(minimum)

    return tuple(signature)


def signature_for_text(
    text,
    k=3,
    num_hashes=NUM_HASHES,
    seed=DEFAULT_SEED
):
    """Normalize, shingle and generate a signature."""

    normalized, _ = normalize_text(text)

    shingles = k_shingles(
        normalized,
        k=k
    )

    hashes = {
        stable_hash(shingle)
        for shingle in shingles
    }

    return minhash_signature(
        hashes,
        num_hashes=num_hashes,
        seed=seed
    )


def minhash_similarity(first, second):
    """Estimate Jaccard similarity using signatures."""

    if first is None or second is None:
        return 0.0

    if len(first) != len(second):
        raise ValueError("Signature lengths must match.")

    if not first:
        return 0.0

    equal_positions = sum(
        a == b
        for a, b in zip(first, second)
    )

    return equal_positions / len(first)


class MinHashLSH:
    """MinHash and band-based candidate retrieval."""

    def __init__(
        self,
        bands=BANDS,
        rows=ROWS,
        k=3,
        seed=DEFAULT_SEED
    ):

        if not all(
            isinstance(value, int) and value > 0
            for value in [bands, rows, k]
        ):

            raise ValueError(
                "Bands, rows and k must be positive integers."
            )

        self.bands = bands
        self.rows = rows

        self.num_hashes = bands * rows

        self.k = k
        self.seed = seed

        self.documents = {}

        self.buckets = defaultdict(set)

    def create_signature(self, text):

        return signature_for_text(
            text,
            k=self.k,
            num_hashes=self.num_hashes,
            seed=self.seed
        )

    def band_keys(self, signature):

        if signature is None:
            return []

        if len(signature) != self.num_hashes:

            raise ValueError(
                "Invalid signature length."
            )

        keys = []

        for band in range(self.bands):

            start = band * self.rows
            end = start + self.rows

            band_signature = signature[start:end]

            keys.append(
                (band, band_signature)
            )

        return keys

    def add_document(self, document_id, text):

        if not document_id:
            raise ValueError("Document ID cannot be empty.")

        signature = self.create_signature(text)

        if document_id in self.documents:
            self.remove_document(document_id)

        self.documents[document_id] = signature

        for key in self.band_keys(signature):

            self.buckets[key].add(
                document_id
            )

        return signature

    def remove_document(self, document_id):

        if document_id not in self.documents:
            return False

        signature = self.documents.pop(document_id)

        for key in self.band_keys(signature):

            self.buckets[key].discard(
                document_id
            )

            if not self.buckets[key]:
                del self.buckets[key]

        return True

    def _candidate_ids(self, signature):

        candidates = set()

        for key in self.band_keys(signature):

            candidates.update(
                self.buckets.get(key, set())
            )

        return candidates

    def candidate_ids(self, text):
        """Retrieve all LSH candidate document IDs."""

        signature = self.create_signature(text)

        return self._candidate_ids(signature)

    def query(self, text, top_k=5):
        """Retrieve and rank similar documents."""

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be positive.")

        signature = self.create_signature(text)

        if signature is None:
            return []

        candidate_ids = self._candidate_ids(
            signature
        )

        results = []

        query_keys = set(
            self.band_keys(signature)
        )

        for document_id in candidate_ids:

            reference_signature = self.documents[
                document_id
            ]

            similarity = minhash_similarity(
                signature,
                reference_signature
            )

            reference_keys = set(
                self.band_keys(reference_signature)
            )

            matching_bands = len(
                query_keys & reference_keys
            )

            results.append({
                "document_id": document_id,
                "estimated_jaccard": similarity,
                "matching_bands": matching_bands
            })

        results.sort(
            key=lambda item: (
                -item["estimated_jaccard"],
                -item["matching_bands"],
                item["document_id"]
            )
        )

        return results[:top_k]

    def summary(self):

        return {
            "indexed_documents": len(self.documents),
            "active_buckets": len(self.buckets),
            "bands": self.bands,
            "rows_per_band": self.rows,
            "signature_size": self.num_hashes,
            "shingle_size": self.k
        }


if __name__ == "__main__":

    original = (
        "Data structures are essential in computer science. "
        "They help organize information efficiently and "
        "allow algorithms to process data effectively. "
        "Different structures are useful for different "
        "types of computational problems."
    )

    modified = original.replace(
        "computational problems",
        "programming problems"
    )

    unrelated = (
        "Plants use sunlight during photosynthesis "
        "to convert carbon dioxide and water into glucose."
    )

    index = MinHashLSH(
        bands=20,
        rows=5
    )

    index.add_document("doc1", original)
    index.add_document("doc2", modified)
    index.add_document("doc3", unrelated)

    print("=" * 55)
    print("MINHASH AND LSH DEMONSTRATION")
    print("=" * 55)

    print("\nIndex configuration:")

    for key, value in index.summary().items():
        print(f"{key}: {value}")

    signature = index.create_signature(original)

    print("\nFirst five signature values:")
    print(signature[:5])

    print("\nNear-duplicate candidates:")

    results = index.query(original)

    for result in results:

        print("\nDocument:", result["document_id"])

        print(
            "Estimated similarity:",
            f'{result["estimated_jaccard"] * 100:.2f}%'
        )

        print(
            "Matching bands:",
            result["matching_bands"],
            "/",
            index.bands
        )

    print("=" * 55)