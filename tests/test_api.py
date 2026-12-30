import pytest

from fastapi.testclient import TestClient

from plagiarism_detector.api import create_app


SAMPLE_TEXT = (
    "Data structures organize information efficiently "
    "and improve computer program performance."
)


@pytest.fixture
def client():

    with TestClient(
        create_app(load_samples=False)
    ) as test_client:

        yield test_client


def add_document(
    client,
    document_id="doc1",
    text=SAMPLE_TEXT
):

    return client.post("/index", json={
        "document_id": document_id,
        "title": "Reference " + document_id,
        "text": text
    })


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

    configuration = response.json()["lsh_configuration"]

    assert configuration["bands"] == 20
    assert configuration["rows_per_band"] == 5


def test_default_samples():

    with TestClient(create_app()) as client:

        response = client.get("/health")

        assert response.json()["indexed_documents"] == 3


def test_index_document(client):

    response = add_document(client)

    assert response.status_code == 200

    assert response.json()["action"] == "indexed"

    assert response.json()["indexed_documents"] == 1


def test_identical_analysis(client):

    add_document(client)

    response = client.post("/analyze", json={
        "text": SAMPLE_TEXT,
        "top_k": 3
    })

    assert response.status_code == 200

    data = response.json()

    assert data["overall_score"] == 100.0

    assert data["results"][0]["document_id"] == "doc1"

    assert (
        data["results"][0]["components"]["tfidf_cosine"]
        == pytest.approx(1.0)
    )


def test_modified_analysis(client):

    add_document(client)

    response = client.post("/analyze", json={
        "text": (
            "Data structures organize information "
            "efficiently and improve software performance."
        ),
        "top_k": 3
    })

    assert response.status_code == 200

    assert 0 < response.json()["overall_score"] < 100


def test_empty_index(client):

    response = client.post("/analyze", json={
        "text": SAMPLE_TEXT
    })

    assert response.status_code == 200
    assert response.json()["overall_score"] == 0.0
    assert response.json()["results"] == []


@pytest.mark.parametrize(
    "text",
    ["", "!!!", "   "]
)
def test_invalid_text(client, text):

    response = client.post("/analyze", json={
        "text": text
    })

    assert response.status_code == 422


def test_invalid_top_k(client):

    response = client.post("/analyze", json={
        "text": SAMPLE_TEXT,
        "top_k": 0
    })

    assert response.status_code == 422


def test_update_document(client):

    add_document(client)

    response = add_document(
        client,
        text="Plants require sunlight and water."
    )

    assert response.json()["action"] == "updated"

    assert response.json()["indexed_documents"] == 1


def test_document_listing(client):

    add_document(client)

    response = client.get("/documents")

    assert response.status_code == 200

    documents = response.json()["documents"]

    assert len(documents) == 1
    assert documents[0]["document_id"] == "doc1"


def test_lsh_candidate_retrieval(client):

    add_document(
        client,
        document_id="target"
    )

    for i in range(10):

        add_document(
            client,
            document_id=f"garden{i}",
            text=(
                f"Garden number {i} contains flowers, "
                "plants and different varieties of trees."
            )
        )

    response = client.post("/analyze", json={
        "text": SAMPLE_TEXT,
        "top_k": 3
    })

    assert response.status_code == 200

    data = response.json()

    assert data["retrieval_strategy"] == (
        "lsh_fingerprint_and_lexical_candidates"
    )

    assert data["lsh_candidates"] >= 1

    assert data["results"][0]["document_id"] == "target"

    assert data["results"][0]["lsh_candidate"] is True


def test_cors(client):

    response = client.options(
        "/analyze",
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Access-Control-Request-Method": "POST"
        }
    )

    assert response.status_code == 200

    assert response.headers[
        "access-control-allow-origin"
    ] == "http://127.0.0.1:5173"


def test_unrelated_analysis(client):

    add_document(client)

    response = client.post("/analyze", json={
        "text": (
            "Flowers grow naturally under bright sunlight."
        )
    })

    assert response.status_code == 200

    assert response.json()["overall_score"] == 0.0