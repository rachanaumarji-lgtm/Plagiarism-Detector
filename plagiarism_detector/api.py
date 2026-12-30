from threading import RLock

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field

from plagiarism_detector.normalizer import normalize_text

from plagiarism_detector.fingerprints import (
    FingerprintIndex
)

from plagiarism_detector.minhash_lsh import (
    MinHashLSH
)

from plagiarism_detector.similarity import (
    TfidfVectorizer,
    cosine_similarity
)

from plagiarism_detector.scoring import (
    score_documents
)


MAX_TEXT_LENGTH = 1500
MAX_DOCUMENTS = 50
MAX_CANDIDATES = 20


SAMPLE_DOCUMENTS = [
    {
        "document_id": "DS001",
        "title": "Introduction to Data Structures",
        "text": (
            "Data structures organize information efficiently. "
            "They allow computer programs to process "
            "and retrieve information effectively."
        )
    },
    {
        "document_id": "DB001",
        "title": "Database Management Systems",
        "text": (
            "Database management systems provide methods "
            "for storing and retrieving structured data. "
            "They support transactions, indexing and "
            "efficient database queries."
        )
    },
    {
        "document_id": "BIO001",
        "title": "Introduction to Photosynthesis",
        "text": (
            "Photosynthesis enables green plants "
            "to convert sunlight into chemical energy. "
            "Water and carbon dioxide are used "
            "to produce glucose and oxygen."
        )
    }
]


class IndexRequest(BaseModel):

    document_id: str = Field(
        min_length=1,
        max_length=80
    )

    title: str = Field(
        min_length=1,
        max_length=150
    )

    text: str = Field(
        min_length=1,
        max_length=MAX_TEXT_LENGTH
    )


class AnalyzeRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=MAX_TEXT_LENGTH
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=10
    )


class DocumentStore:

    def __init__(self):

        self.documents = {}

        self.fingerprint_index = FingerprintIndex(
            k=3,
            window_size=4
        )

        self.lsh_index = MinHashLSH(
            bands=20,
            rows=5
        )

        self.lock = RLock()

    def add_document(self, document_id, title, text):

        document_id = document_id.strip()
        title = title.strip()

        normalized, _ = normalize_text(text)

        if not document_id or not title:

            raise HTTPException(
                status_code=422,
                detail="Document ID and title cannot be empty."
            )

        if not normalized:

            raise HTTPException(
                status_code=422,
                detail="Document text has no comparable content."
            )

        with self.lock:

            exists = document_id in self.documents

            if not exists and len(self.documents) >= MAX_DOCUMENTS:

                raise HTTPException(
                    status_code=409,
                    detail="Document collection limit reached."
                )

            self.fingerprint_index.add_document(
                document_id,
                text
            )

            self.lsh_index.add_document(
                document_id,
                text
            )

            self.documents[document_id] = {
                "document_id": document_id,
                "title": title,
                "text": text,
                "normalized_text": normalized
            }

            return {
                "status": "success",
                "action": "updated" if exists else "indexed",
                "document_id": document_id,
                "title": title,
                "indexed_documents": len(self.documents)
            }

    def list_documents(self):

        with self.lock:

            return [
                {
                    "document_id": document["document_id"],
                    "title": document["title"],
                    "characters": len(document["text"])
                }
                for document in self.documents.values()
            ]

    def analyze(self, text, top_k=5):

        normalized, _ = normalize_text(text)

        if not normalized:

            raise HTTPException(
                status_code=422,
                detail="Submitted text has no comparable content."
            )

        with self.lock:

            if not self.documents:

                return {
                    "overall_score": 0.0,
                    "indexed_documents": 0,
                    "candidate_count": 0,
                    "evaluated_documents": 0,
                    "normalized_length": len(normalized),
                    "retrieval_strategy": "empty_index",
                    "results": []
                }

            count = len(self.documents)

            # Fit TF-IDF using the reference collection.
            vectorizer = TfidfVectorizer()

            vectorizer.fit([
                document["text"]
                for document in self.documents.values()
            ])

            query_vector = vectorizer.transform(text)

            lexical_scores = {
                document_id: cosine_similarity(
                    query_vector,
                    vectorizer.transform(document["text"])
                )
                for document_id, document
                in self.documents.items()
            }

            # Retrieve LSH candidates.
            lsh_results = self.lsh_index.query(
                text,
                top_k=count
            )

            lsh_scores = {
                item["document_id"]:
                    item["estimated_jaccard"]
                for item in lsh_results
            }

            # Retrieve inverted fingerprint candidates.
            fingerprint_results = (
                self.fingerprint_index.query(
                    text,
                    top_k=count
                )
            )

            fingerprint_scores = {
                item["document_id"]:
                    item["fingerprint_overlap"]
                for item in fingerprint_results
            }

            candidate_ids = (
                set(lsh_scores)
                | set(fingerprint_scores)
            )

            if count <= 10:

                # Small collections can be compared exhaustively.
                candidate_ids = set(self.documents)

                strategy = "exhaustive_small_collection"

            else:

                # Lexical fallback helps recover documents
                # that do not share any LSH bands.
                lexical_candidates = sorted(
                    lexical_scores,
                    key=lambda document_id: (
                        -lexical_scores[document_id],
                        document_id
                    )
                )[:max(top_k, 5)]

                candidate_ids.update(
                    lexical_candidates
                )

                strategy = (
                    "lsh_fingerprint_and_lexical_candidates"
                )

            candidate_count = len(candidate_ids)

            # Limit expensive full comparisons.
            selected_ids = sorted(
                candidate_ids,
                key=lambda document_id: (
                    -max(
                        lexical_scores.get(document_id, 0),
                        lsh_scores.get(document_id, 0),
                        fingerprint_scores.get(document_id, 0)
                    ),
                    document_id
                )
            )[:MAX_CANDIDATES]

            selected_documents = {
                document_id:
                    self.documents[document_id]["text"]
                for document_id in selected_ids
            }

            report = score_documents(
                text,
                selected_documents,
                top_k=top_k,
                vectorizer=vectorizer
            )

            for result in report["results"]:

                document = self.documents[
                    result["document_id"]
                ]

                result["title"] = document["title"]

                result["lsh_candidate"] = (
                    result["document_id"] in lsh_scores
                )

                result["estimated_jaccard"] = (
                    lsh_scores.get(
                        result["document_id"],
                        0.0
                    )
                )

                # Keep the API response reasonably compact.
                result["matches"] = result["matches"][:20]

            report.update({
                "indexed_documents": count,
                "candidate_count": candidate_count,
                "normalized_length": len(normalized),
                "retrieval_strategy": strategy,
                "lsh_candidates": len(lsh_scores),
                "fingerprint_candidates": len(
                    fingerprint_scores
                )
            })

            return report


def create_app(load_samples=True):

    app = FastAPI(
        title="Plagiarism Detector",
        description=(
            "Document similarity detection using exact string "
            "matching, fingerprints, MinHash LSH and TF-IDF."
        ),
        version="1.0.0"
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173"
        ],
        allow_methods=["GET", "POST"],
        allow_headers=["*"]
    )

    store = DocumentStore()

    app.state.store = store

    if load_samples:

        for document in SAMPLE_DOCUMENTS:

            store.add_document(
                document["document_id"],
                document["title"],
                document["text"]
            )

    @app.get("/")
    def home():

        return {
            "application": "Plagiarism Detector",
            "status": "running",
            "documentation": "/docs"
        }

    @app.get("/health")
    def health():

        with store.lock:

            return {
                "status": "healthy",
                "indexed_documents": len(store.documents),
                "lsh_configuration": store.lsh_index.summary(),
                "max_text_length": MAX_TEXT_LENGTH,
                "max_documents": MAX_DOCUMENTS
            }

    @app.get("/documents")
    def documents():

        return {
            "documents": store.list_documents()
        }

    @app.post("/index")
    def index_document(request: IndexRequest):

        return store.add_document(
            request.document_id,
            request.title,
            request.text
        )

    @app.post("/analyze")
    def analyze_document(request: AnalyzeRequest):

        return store.analyze(
            request.text,
            top_k=request.top_k
        )

    return app


app = create_app()