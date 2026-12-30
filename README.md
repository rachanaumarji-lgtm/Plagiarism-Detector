# Plagiarism Detector Using String Matching Algorithms

## Overview

A modular document similarity detection application using string matching algorithms, document fingerprinting, near-duplicate retrieval and multi-stage similarity scoring.

## Project Status

**Completed** — A functional document similarity detection application featuring classical string matching algorithms, document fingerprinting, MinHash LSH retrieval, blended similarity scoring, a REST API and an interactive React interface.

The application includes automated testing and a synthetic threshold evaluation framework.

## Objectives

- Detect long exact text overlaps.
- Identify near-duplicate documents efficiently.
- Measure lexical and paraphrase-like similarity.
- Generate blended similarity scores.
- Display ranked similar documents through an interactive web interface.

## Algorithms

- Knuth-Morris-Pratt (KMP)
- Rabin-Karp
- K-shingling
- Winnowing
- MinHash
- Locality-Sensitive Hashing (LSH)
- N-gram Jaccard Similarity
- TF-IDF Cosine Similarity

## Architecture

The system follows a modular, multi-stage text similarity detection pipeline.

See [System Architecture](docs/architecture.md) for the complete architecture and implementation design.

## Technology Stack

- Python
- FastAPI
- React
- Vite
- Pytest
- Git

## Important Note

Text similarity does not independently establish plagiarism. Reported scores are intended to support further review of potentially similar documents.

## Text Preprocessing

The normalization module converts input text into a
consistent representation for document comparison.

Features:
- Lowercase conversion
- ASCII and Unicode punctuation removal
- Whitespace collapsing
- Leading and trailing whitespace removal
- Original character index mapping
- Multiple document normalization

Punctuation is treated as a separator to preserve word
boundaries. Character mapping allows normalized match
intervals to be traced back to original document text.

### Run the Normalizer

```bash
python -m plagiarism_detector.normalizer
```

### Run Automated Tests

```bash
python -m pytest -v
```

## Exact String Matching

The exact matching module implements two classical
string matching algorithms.

### Knuth-Morris-Pratt

- Longest prefix-suffix array construction
- Efficient pattern searching
- Overlapping match detection
- O(n + m) single-pattern search complexity

### Rabin-Karp

- Polynomial rolling hash
- Hash-based pattern matching
- Character verification to prevent collision errors

### Windowed Overlap Detection

- Configurable character windows
- Repeated pattern search caching
- Overlapping interval merging
- Original document position recovery
- Exact query coverage calculation

Exact coverage is based on the union of matched query
intervals to prevent duplicate counting.

Short documents use a smaller effective window size.
Windowed searching may be computationally expensive
for large or highly repetitive documents.

### Run the Demonstration

```bash
python -m plagiarism_detector.exact_match
```

## Document Fingerprinting

The document fingerprinting module detects shared text
patterns using k-shingling and winnowing.

### K-Shingling

- Overlapping word-based shingles
- Configurable shingle length
- Default shingle length of three words

### Winnowing

- Deterministic 64-bit BLAKE2b hashing
- Sliding-window minimum hash selection
- Rightmost tie-breaking
- Efficient deque-based minimum tracking
- Default window size of four hashes

### Inverted Index

- Fingerprint-to-document mappings
- Document insertion, replacement and removal
- Candidate document retrieval
- Jaccard fingerprint overlap scoring
- Ranked top-k similarity results

Documents shorter than the shingle length produce
no fingerprints. Other matching methods handle
such short documents.

### Run the Demonstration

```bash
python -m plagiarism_detector.fingerprints
```

## MinHash and Locality-Sensitive Hashing

The near-duplicate detection module implements MinHash
signatures and band-based LSH candidate retrieval.

### Configuration

- 100 MinHash values per document signature
- 20 LSH bands
- 5 rows per band
- Three-word shingles
- Deterministic hash function parameters

### Features

- MinHash signature generation
- Estimated Jaccard similarity
- LSH bucket indexing
- Document insertion, replacement and removal
- Near-duplicate candidate retrieval
- Ranked top-k similarity results
- Empty document handling

LSH reduces the need to compare queries against every
indexed document. Candidate retrieval is probabilistic
and may miss some similar documents.

Short documents without shingles are handled by
other similarity detection methods.

### Run the Demonstration

```bash
python -m plagiarism_detector.minhash_lsh
```

## Lexical Similarity and Paraphrase-Like Detection

The similarity module implements word n-gram Jaccard
similarity and TF-IDF cosine similarity.

### N-Gram Jaccard

- Configurable word n-grams
- Set intersection and union
- Default two-word n-grams
- Similarity values between 0 and 1

### TF-IDF Cosine Similarity

- Normalized term frequency
- Smoothed inverse document frequency
- Sparse dictionary-based document vectors
- Reference corpus-based IDF calculation
- Unseen word handling
- Cosine similarity calculation

Both methods are implemented directly in Python.

These methods detect lexical similarity and reordered
vocabulary but cannot reliably recognize all semantic
paraphrases or establish plagiarism independently.

### Run the Demonstration

```bash
python -m plagiarism_detector.similarity
```

## Blended Similarity Scoring

The scoring engine combines four independent similarity
measurements into a score between 0 and 100.

| Component | Weight |
|---|---:|
| Exact text coverage | 40% |
| Winnowing fingerprint overlap | 25% |
| TF-IDF cosine similarity | 20% |
| N-gram Jaccard similarity | 15% |

### Features

- Configurable normalized scoring weights
- Input validation
- Individual similarity component reporting
- Weighted contribution reporting
- Ranked top-k similar documents
- Original matching passage positions
- Shared reference corpus TF-IDF calculation

The overall similarity score represents the highest
blended score among evaluated reference documents.

Short documents may lack sufficient shingles or
n-grams and therefore receive lower blended scores
even when they are identical.

The default weights are initial design parameters
and require evaluation using labeled examples.

Similarity scores are not probabilities of plagiarism
and must be interpreted in context.

### Run the Scoring Engine

```bash
python -m plagiarism_detector.scoring
```

## FastAPI Backend

The application exposes REST API endpoints for reference
document indexing and similarity analysis.

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Backend and index status |
| GET | /documents | Indexed document information |
| POST | /index | Add or update a reference document |
| POST | /analyze | Return ranked similarity results |

### Candidate Retrieval

The backend combines:

- Text normalization
- MinHash LSH candidate retrieval
- Inverted fingerprint indexing
- TF-IDF lexical candidate retrieval
- Blended similarity scoring

Small document collections are evaluated exhaustively.
Larger collections use candidate retrieval before full
comparisons.

### Local Demonstration Limits

- 50 indexed reference documents
- 1,500 characters per document
- 20 candidates evaluated per analysis
- Up to 10 ranked results
- In-memory reference document storage

Three synthetic reference documents are preloaded at
startup. Additional indexed documents are not persisted
when the backend restarts.

### Start the Backend

```bash
python -m uvicorn plagiarism_detector.api:app --reload --port 8000
```

Interactive API documentation:

http://127.0.0.1:8000/docs

## Interactive Frontend

The React and Vite frontend provides an interactive
interface for document indexing and similarity analysis.

### Features

- Text submission and analysis
- Reference document indexing
- Indexed document library
- Configurable top-k search results
- Overall similarity score visualization
- Exact coverage and winnowing overlap display
- TF-IDF cosine and n-gram Jaccard results
- Ranked similar documents
- LSH candidate indicators
- Backend connection status
- Responsive interface

### Start the Frontend

```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Frontend: http://127.0.0.1:5173

Backend: http://127.0.0.1:8000

The interface compares submitted text against the local
indexed reference collection. It does not search the
internet or establish plagiarism independently.

## Threshold Evaluation

Similarity thresholds are evaluated using labeled
validation and test document pairs.

The evaluation module calculates precision, recall,
F1 score, accuracy and confusion matrix values.

Threshold selection maximizes validation F1 before
evaluating the selected threshold on held-out examples.

```bash
python -m plagiarism_detector.evaluation
```

The dataset is synthetic and intended for demonstrating
the evaluation process.

## Advanced Extensions

- Sentence alignment
- Lemmatization
- Code token winnowing
- Semantic embeddings
- Persistent document storage
- Large-scale document retrieval

See [Advanced Extensions](docs/advanced_extensions.md)
for detailed descriptions.

## Conclusion

This project demonstrates the practical application of
string matching algorithms, hashing, sets, dictionaries,
deques, inverted indexes and approximate similarity
search through a full-stack document similarity
detection application.