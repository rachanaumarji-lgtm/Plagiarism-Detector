import math

from collections import Counter

from plagiarism_detector.normalizer import normalize_text


def tokenize(text):
    """Normalize text and split it into words."""

    normalized, _ = normalize_text(text)

    return normalized.split()


def word_ngrams(text, n=2):
    """Generate a set of consecutive word n-grams."""

    if not isinstance(n, int) or n < 1:

        raise ValueError(
            "N-gram size must be a positive integer."
        )

    words = tokenize(text)

    return {
        tuple(words[i:i + n])
        for i in range(len(words) - n + 1)
    }


def jaccard_similarity(first, second):
    """Calculate Jaccard similarity between sets."""

    first = set(first)
    second = set(second)

    union = first | second

    if not union:
        return 0.0

    intersection = first & second

    return len(intersection) / len(union)


def ngram_jaccard(first_text, second_text, n=2):
    """Calculate word n-gram Jaccard similarity."""

    first = word_ngrams(
        first_text,
        n=n
    )

    second = word_ngrams(
        second_text,
        n=n
    )

    return jaccard_similarity(
        first,
        second
    )


class TfidfVectorizer:
    """Calculate TF-IDF vectors using sparse dictionaries."""

    def __init__(self):

        self.idf = {}

        self.document_count = None

    def fit(self, documents):
        """Learn inverse document frequency values."""

        documents = list(documents)

        self.document_count = len(documents)

        document_frequency = Counter()

        for document in documents:

            unique_words = set(
                tokenize(document)
            )

            document_frequency.update(
                unique_words
            )

        self.idf = {
            word: (
                math.log(
                    (1 + self.document_count)
                    / (1 + frequency)
                ) + 1
            )
            for word, frequency in document_frequency.items()
        }

        return self

    def transform(self, text):
        """Convert text into a sparse TF-IDF vector."""

        if self.document_count is None:

            raise ValueError(
                "Fit the vectorizer before transforming text."
            )

        words = tokenize(text)

        if not words:
            return {}

        counts = Counter(words)

        total_words = len(words)

        # Unseen words receive a smoothed IDF value.
        # Keeping these words helps account for
        # differences between query and reference text.
        unseen_idf = (
            math.log(1 + self.document_count) + 1
        )

        vector = {}

        for word, count in counts.items():

            term_frequency = count / total_words

            inverse_frequency = self.idf.get(
                word,
                unseen_idf
            )

            vector[word] = (
                term_frequency * inverse_frequency
            )

        return vector

    def fit_transform(self, documents):

        documents = list(documents)

        self.fit(documents)

        return [
            self.transform(document)
            for document in documents
        ]


def cosine_similarity(first, second):
    """Cosine similarity of nonnegative sparse vectors."""

    if not first or not second:
        return 0.0

    common_words = first.keys() & second.keys()

    dot_product = sum(
        first[word] * second[word]
        for word in common_words
    )

    first_magnitude = math.sqrt(
        sum(value ** 2 for value in first.values())
    )

    second_magnitude = math.sqrt(
        sum(value ** 2 for value in second.values())
    )

    if first_magnitude == 0 or second_magnitude == 0:
        return 0.0

    similarity = dot_product / (
        first_magnitude * second_magnitude
    )

    return max(
        0.0,
        min(1.0, similarity)
    )


def tfidf_cosine(
    first_text,
    second_text,
    corpus=None
):
    """Calculate TF-IDF cosine similarity."""

    if corpus is None:

        corpus = [
            first_text,
            second_text
        ]

    vectorizer = TfidfVectorizer()

    vectorizer.fit(corpus)

    first_vector = vectorizer.transform(
        first_text
    )

    second_vector = vectorizer.transform(
        second_text
    )

    return cosine_similarity(
        first_vector,
        second_vector
    )


def score_similarity(
    first_text,
    second_text,
    vectorizer=None,
    n=2
):
    """Return both lexical similarity measurements."""

    if vectorizer is None:

        tfidf_score = tfidf_cosine(
            first_text,
            second_text
        )

    else:

        tfidf_score = cosine_similarity(
            vectorizer.transform(first_text),
            vectorizer.transform(second_text)
        )

    jaccard_score = ngram_jaccard(
        first_text,
        second_text,
        n=n
    )

    return {
        "tfidf_cosine": tfidf_score,
        "ngram_jaccard": jaccard_score,
        "ngram_size": n
    }


if __name__ == "__main__":

    query = (
        "Data structures organize information "
        "and improve program efficiency."
    )

    documents = {
        "Identical document": query,

        "Modified document": (
            "Data structures improve program "
            "efficiency and organize information."
        ),

        "Unrelated document": (
            "Plants use sunlight and water "
            "during photosynthesis."
        )
    }

    vectorizer = TfidfVectorizer()

    vectorizer.fit(documents.values())

    print("=" * 55)
    print("DOCUMENT SIMILARITY DEMONSTRATION")
    print("=" * 55)

    print("\nQuery:")
    print(query)

    for title, document in documents.items():

        scores = score_similarity(
            query,
            document,
            vectorizer=vectorizer,
            n=2
        )

        print("\nDocument:", title)

        print(
            "TF-IDF cosine:",
            f'{scores["tfidf_cosine"] * 100:.2f}%'
        )

        print(
            "N-gram Jaccard:",
            f'{scores["ngram_jaccard"] * 100:.2f}%'
        )

    print("=" * 55)