# System Architecture

## Plagiarism Detector Using String Matching Algorithms

## 1. Objective

Develop a modular text similarity detection system
using string matching algorithms, document fingerprints,
near-duplicate retrieval and lexical similarity metrics.

## 2. Architecture

```mermaid
flowchart TD
    A[React User Interface] --> B[FastAPI Backend]
    B --> C[Text Normalization]
    C --> D[Candidate Retrieval]
    D --> E[KMP and Rabin-Karp]
    E --> F[Shingling and Winnowing]
    F --> G[TF-IDF and Jaccard]
    G --> H[Blended Similarity Scoring]
    H --> I[Ranked Similarity Report]

    J[Document Collection] --> K[Fingerprint Inverted Index]
    J --> L[MinHash LSH Index]
    K --> D
    L --> D
```

## 3. Detection Pipeline

### Stage 1: Preprocessing

- Convert text to lowercase.
- Remove punctuation.
- Collapse repeated whitespace.
- Preserve an index map to original character positions.

### Stage 2: Exact Matching

- Knuth-Morris-Pratt algorithm.
- Rabin-Karp rolling hash algorithm.
- Windowed exact overlap detection.
- Character match verification.
- Exact query coverage calculation.

Overlapping exact-match intervals must be merged
to avoid counting the same characters multiple times.

### Stage 3: Near-Duplicate Detection

- Word-based k-shingling.
- Deterministic fingerprint hashing.
- Winnowing fingerprint selection.
- Inverted fingerprint index.
- MinHash signatures with 100 hash values.
- LSH using 20 bands and 5 rows per band.

Candidate documents are retrieved using LSH and
fingerprint matches. Small collections can use
exhaustive comparison as a fallback.

### Stage 4: Paraphrase-Like Similarity

- N-gram Jaccard similarity.
- TF-IDF document vectorization.
- Cosine similarity.

These methods measure lexical similarity and do not
guarantee reliable detection of semantic paraphrases.

### Stage 5: Blended Scoring

The initial similarity score is calculated using:

Score = 100 * (
    0.40 * exact_coverage +
    0.25 * winnowing_overlap +
    0.20 * tfidf_cosine +
    0.15 * ngram_jaccard
)

Every component is restricted to the range 0 to 1.

The combined score is restricted to the range 0 to 100.

### Stage 6: Similarity Report

The final report includes:

- Overall similarity score.
- Top-k similar documents.
- Exact text coverage.
- Fingerprint overlap.
- TF-IDF cosine similarity.
- N-gram Jaccard similarity.

The overall query score is the highest blended
similarity score among the evaluated documents.

## 4. API Design

### POST /index

Indexes a document in the reference collection.

Input:
- Document identifier
- Document title
- Document text

### POST /analyze

Analyzes submitted text against indexed documents.

Input:
- Query text
- Number of requested similar documents

Output:
- Overall similarity score
- Ranked top-k similar documents
- Individual similarity component scores

### GET /health

Returns the backend status and index information.

## 5. Frontend Design

The React frontend provides:

- Reference document submission.
- Text analysis interface.
- Overall similarity score visualization.
- Ranked similar document results.
- TF-IDF and Jaccard score display.

## 6. Data Structures

- Strings
- Arrays and lists
- Hash tables
- Sets
- Inverted indexes
- MinHash signature arrays
- LSH hash buckets

## 7. Storage Design

The initial system uses an in-memory document index
and local synthetic sample documents for demonstrations.

Persistent databases and distributed indexing are
possible future extensions.

## 8. Evaluation

Use synthetic text and labeled examples to evaluate:

- Exact matching correctness
- Fingerprint robustness
- Near-duplicate candidate retrieval
- Similarity score consistency
- Precision and recall at selected thresholds

Similarity scores are indicators for further review,
not definitive proof of academic plagiarism.