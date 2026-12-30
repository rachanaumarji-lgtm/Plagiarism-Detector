# Threshold Selection and Advanced Extensions

## 1. Threshold Selection

The detector calculates a blended similarity score
between 0 and 100.

A threshold determines whether a document pair should
be flagged for further review.

The evaluation dataset contains labeled positive and
negative text pairs divided into validation and test
collections.

Positive examples include exact copies, modified copies
and reordered text derived from reference documents.

Negative examples include unrelated and independently
written documents.

## 2. Evaluation Procedure

1. Calculate similarity scores for validation pairs.
2. Evaluate thresholds between 0 and 100.
3. Calculate precision, recall, F1 and accuracy.
4. Select the threshold that maximizes validation F1.
5. Prefer higher precision when F1 scores are equal.
6. Apply the selected threshold to held-out test pairs.
7. Save evaluation results in a JSON report.

### Run Evaluation

```bash
python -m plagiarism_detector.evaluation
```

The resulting threshold is illustrative and should not
be used as a definitive academic misconduct decision.

## 3. Sentence Alignment

Compare individual sentences between a query document
and reference documents.

Potential features:
- Sentence segmentation
- Sentence-level similarity matrices
- Dynamic programming for sentence alignment
- Highlighted matching passages
- Partial document alignment

## 4. Lemmatization

Convert inflected words into their dictionary forms.

Examples:
- Running becomes run
- Studies becomes study
- Better can become good, depending on context

Potential features:
- Linguistic preprocessing
- Part-of-speech-aware normalization
- Improved vocabulary matching
- Reduced sensitivity to grammatical variations

Potential tools include spaCy and NLTK.

## 5. Code Token Winnowing

Extend document fingerprinting to source code.

Potential features:
- Programming language tokenization
- Comment and whitespace removal
- Identifier normalization
- Token-based k-shingling
- Code fingerprint generation
- Inverted indexing of source code

This can help identify similar code even when variable
names or formatting have been changed.

## 6. Semantic Embeddings

Represent text using dense numerical vectors that
capture aspects of meaning.

Potential features:
- Sentence embeddings
- Semantic similarity comparisons
- Improved paraphrase retrieval
- Approximate nearest-neighbor search
- Hybrid lexical and semantic ranking

Potential tools include sentence-transformers and FAISS.

Semantic similarity is not proof that text was copied.

## 7. Additional Production Extensions

- Persistent document database
- Large-scale document indexing
- File upload and text extraction
- Authentication and access control
- Document retention and privacy controls
- Parallel text processing
- Report export

## 8. Current Limitations

- The application runs locally.
- Reference documents are indexed in memory.
- The detector compares only indexed documents.
- Candidate retrieval is approximate for larger collections.
- Short documents may lack sufficient fingerprints.
- TF-IDF and Jaccard primarily measure lexical similarity.
- The threshold dataset contains only synthetic examples.
- The selected threshold is not automatically applied
  to the current frontend.

## Conclusion

The implemented system demonstrates classical
string matching, document fingerprinting, approximate
candidate retrieval and multi-component text similarity
scoring through an interactive full-stack application.

The proposed extensions provide opportunities for
larger-scale, multilingual and semantic analysis.