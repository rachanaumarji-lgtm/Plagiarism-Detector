import { useCallback, useEffect, useState } from "react";
import "./App.css";

const API = "http://127.0.0.1:8000";
const MAX_LENGTH = 1500;

const SAMPLE_TEXT =
  "Data structures organize information efficiently. " +
  "They allow computer programs to process " +
  "and retrieve information effectively.";

const MODIFIED_TEXT =
  "Data structures help organize information efficiently. " +
  "They allow software programs to process " +
  "and retrieve data effectively.";

const UNRELATED_TEXT =
  "Chocolate cakes contain flour, cocoa powder and sugar. " +
  "Desserts can be prepared using different baking recipes.";

const COMPONENTS = [
  ["exact_coverage", "Exact coverage"],
  ["winnowing_overlap", "Winnowing overlap"],
  ["tfidf_cosine", "TF-IDF cosine"],
  ["ngram_jaccard", "N-gram Jaccard"],
];

async function apiRequest(endpoint, options = {}) {
  const response = await fetch(
    `${API}${endpoint}`,
    options
  );

  const data = await response.json().catch(() => null);

  if (!response.ok) {
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : data?.detail
        ? JSON.stringify(data.detail)
        : `Request failed: ${response.status}`
    );
  }

  if (!data) {
    throw new Error("Invalid backend response.");
  }

  return data;
}

function post(endpoint, body) {
  return apiRequest(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });
}

function percentage(value) {
  return `${(Number(value) * 100).toFixed(2)}%`;
}

function MetricBar({ label, value }) {
  const score = Number(value) * 100;

  return (
    <div className="metric-bar">
      <div className="metric-label">
        <span>{label}</span>
        <strong>{score.toFixed(2)}%</strong>
      </div>

      <div className="progress-track">
        <div
          className="progress-fill"
          style={{
            width: `${Math.max(0, Math.min(100, score))}%`,
          }}
        />
      </div>
    </div>
  );
}

function ResultCard({ result, rank }) {
  return (
    <article className="result-card">
      <div className="result-heading">
        <div className="rank">{rank}</div>

        <div className="result-title">
          <h3>{result.title}</h3>
          <span>{result.document_id}</span>
        </div>

        <strong className="result-score">
          {result.score.toFixed(2)}%
        </strong>
      </div>

      <div className="result-track">
        <div
          style={{ width: `${result.score}%` }}
        />
      </div>

      <div className="component-grid">
        {COMPONENTS.map(([key, label]) => (
          <div className="component" key={key}>
            <span>{label}</span>
            <strong>
              {percentage(result.components[key])}
            </strong>
          </div>
        ))}
      </div>

      <div className="result-footer">
        <span>
          {result.match_count} exact matching passages
        </span>

        {result.lsh_candidate && (
          <span className="candidate-tag">
            LSH candidate
          </span>
        )}
      </div>
    </article>
  );
}

function App() {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(3);

  const [documentId, setDocumentId] = useState("");
  const [title, setTitle] = useState("");
  const [referenceText, setReferenceText] = useState("");

  const [documents, setDocuments] = useState([]);
  const [report, setReport] = useState(null);

  const [connection, setConnection] = useState("checking");
  const [analyzing, setAnalyzing] = useState(false);
  const [indexing, setIndexing] = useState(false);

  const [analysisError, setAnalysisError] = useState("");
  const [indexError, setIndexError] = useState("");
  const [notice, setNotice] = useState("");

  const busy = analyzing || indexing;

  const refreshDocuments = useCallback(async (signal) => {
    try {
      const data = await apiRequest(
        "/documents",
        { signal }
      );

      setDocuments(data.documents);
      setConnection("online");

    } catch (error) {
      if (error.name !== "AbortError") {
        setConnection("offline");
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();

    refreshDocuments(controller.signal);

    return () => controller.abort();

  }, [refreshDocuments]);

  function updateQuery(text) {
    setQuery(text);
    setReport(null);
    setAnalysisError("");
  }

  async function analyzeDocument(event) {
    event.preventDefault();

    setAnalyzing(true);
    setAnalysisError("");
    setReport(null);

    try {
      const data = await post("/analyze", {
        text: query,
        top_k: Number(topK),
      });

      setReport(data);
      setConnection("online");

    } catch (error) {
      setAnalysisError(error.message);

      if (error.name === "TypeError") {
        setConnection("offline");
      }

    } finally {
      setAnalyzing(false);
    }
  }

  async function indexDocument(event) {
    event.preventDefault();

    setIndexing(true);
    setIndexError("");
    setNotice("");

    try {
      const data = await post("/index", {
        document_id: documentId,
        title,
        text: referenceText,
      });

      setNotice(
        data.action === "updated"
          ? "Reference document updated."
          : "Reference document indexed successfully."
      );

      setDocumentId("");
      setTitle("");
      setReferenceText("");
      setReport(null);

      await refreshDocuments();

    } catch (error) {
      setIndexError(error.message);

      if (error.name === "TypeError") {
        setConnection("offline");
      }

    } finally {
      setIndexing(false);
    }
  }

  const bestMatch = report?.results?.[0];
  const overallScore = report?.overall_score ?? 0;

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <div className="brand-icon">
            <svg
              width="29"
              height="29"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.7"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h6" />
              <path d="M14 2v6h6M14 2l6 6v4" />
              <circle cx="17" cy="17" r="4" />
              <path d="m20 20 2 2M8 12h4M8 16h2" />
            </svg>
          </div>

          <div>
            <h1>Plagiarism Detector</h1>
            <p>Document similarity analysis</p>
          </div>
        </div>

        <div className={`connection ${connection}`}>
          <span className="status-dot" />

          {connection === "online"
            ? "API Connected"
            : connection === "checking"
            ? "Connecting..."
            : "API Unavailable"}
        </div>
      </header>

      <main className="main">
        {connection === "offline" && (
          <div className="connection-warning">
            <span>
              Unable to connect to the backend on port 8000.
            </span>

            <button
              onClick={() => refreshDocuments()}
              disabled={busy}
            >
              Retry connection
            </button>
          </div>
        )}

        <section className="stats">
          <div className="stat-card">
            <span>Indexed documents</span>
            <strong>{documents.length}</strong>
          </div>

          <div className="stat-card">
            <span>Documents evaluated</span>
            <strong>
              {report?.evaluated_documents ?? "—"}
            </strong>
          </div>

          <div className="stat-card">
            <span>Overall similarity</span>
            <strong className="blue">
              {report
                ? `${overallScore.toFixed(2)}%`
                : "—"}
            </strong>
          </div>
        </section>

        <div className="workspace">
          <div className="analysis-column">
            <section className="panel">
              <h2>Analyze text</h2>

              <form onSubmit={analyzeDocument}>
                <label htmlFor="query">
                  Document text
                </label>

                <textarea
                  id="query"
                  className="query-text"
                  placeholder="Paste the text you want to analyze..."
                  value={query}
                  maxLength={MAX_LENGTH}
                  required
                  disabled={busy}
                  onChange={(event) =>
                    updateQuery(event.target.value)
                  }
                />

                <div className="text-meta">
                  <span>
                    {query.trim()
                      ? query.trim().split(/\s+/).length
                      : 0} words
                  </span>

                  <span>
                    {query.length} / {MAX_LENGTH} characters
                  </span>
                </div>

                <div className="sample-buttons">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => updateQuery(SAMPLE_TEXT)}
                  >
                    Identical sample
                  </button>

                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => updateQuery(MODIFIED_TEXT)}
                  >
                    Modified sample
                  </button>

                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => updateQuery(UNRELATED_TEXT)}
                  >
                    Unrelated sample
                  </button>
                </div>

                <div className="analysis-actions">
                  <div>
                    <label htmlFor="top-k">
                      Maximum results
                    </label>

                    <select
                      id="top-k"
                      value={topK}
                      disabled={busy}
                      onChange={(event) => {
                        setTopK(event.target.value);
                        setReport(null);
                      }}
                    >
                      <option value="1">Top 1</option>
                      <option value="3">Top 3</option>
                      <option value="5">Top 5</option>
                      <option value="10">Top 10</option>
                    </select>
                  </div>

                  <button
                    type="submit"
                    className="primary"
                    disabled={busy || !query.trim()}
                  >
                    {analyzing
                      ? "Analyzing..."
                      : "Analyze document"}
                  </button>
                </div>
              </form>

              {analysisError && (
                <div className="error" role="alert">
                  {analysisError}
                </div>
              )}
            </section>

            <section className="panel">
              <h2>Similarity report</h2>

              {!report ? (
                <div className="empty-state">
                  <strong>No analysis yet</strong>
                  <p>
                    Submit a document to view its similarity report.
                  </p>
                </div>
              ) : (
                <>
                  <div className="overall-report">
                    <div
                      className="score-ring"
                      style={{
                        background: `conic-gradient(
                          #2563eb ${overallScore}%,
                          #e2e8f0 0
                        )`,
                      }}
                    >
                      <div className="score-center">
                        <strong>
                          {overallScore.toFixed(1)}%
                        </strong>

                        <span>Similarity</span>
                      </div>
                    </div>

                    <div className="best-components">
                      <h3>
                        {bestMatch
                          ? "Highest-scoring document"
                          : "No indexed matches"}
                      </h3>

                      {bestMatch && (
                        <>
                          <p className="best-title">
                            {bestMatch.title}
                          </p>

                          {COMPONENTS.map(([key, label]) => (
                            <MetricBar
                              key={key}
                              label={label}
                              value={bestMatch.components[key]}
                            />
                          ))}
                        </>
                      )}
                    </div>
                  </div>

                  <div className="report-stats">
                    <span>
                      Candidates: {report.candidate_count}
                    </span>

                    <span>
                      LSH candidates: {report.lsh_candidates ?? 0}
                    </span>

                    <span>
                      Evaluated: {report.evaluated_documents}
                    </span>
                  </div>

                  <p className="report-note">
                    Similarity scores indicate shared text patterns,
                    not definitive proof of plagiarism.
                  </p>
                </>
              )}
            </section>

            {report && (
              <section className="panel">
                <div className="section-heading">
                  <h2>Top similar documents</h2>

                  <span className="count">
                    {report.results.length} results
                  </span>
                </div>

                <div className="results-list">
                  {report.results.map((result, index) => (
                    <ResultCard
                      key={result.document_id}
                      result={result}
                      rank={index + 1}
                    />
                  ))}

                  {!report.results.length && (
                    <p className="muted">
                      No reference documents were available.
                    </p>
                  )}
                </div>
              </section>
            )}
          </div>

          <aside className="reference-column">
            <section className="panel">
              <h2>Add reference document</h2>

              <form onSubmit={indexDocument}>
                <label htmlFor="document-id">
                  Document ID
                </label>

                <input
                  id="document-id"
                  placeholder="e.g. DOC004"
                  value={documentId}
                  maxLength={80}
                  required
                  disabled={busy}
                  onChange={(event) =>
                    setDocumentId(event.target.value)
                  }
                />

                <label htmlFor="document-title">
                  Title
                </label>

                <input
                  id="document-title"
                  placeholder="Document title"
                  value={title}
                  maxLength={150}
                  required
                  disabled={busy}
                  onChange={(event) =>
                    setTitle(event.target.value)
                  }
                />

                <label htmlFor="reference">
                  Reference text
                </label>

                <textarea
                  id="reference"
                  className="reference-text"
                  placeholder="Paste reference document..."
                  value={referenceText}
                  maxLength={MAX_LENGTH}
                  required
                  disabled={busy}
                  onChange={(event) =>
                    setReferenceText(event.target.value)
                  }
                />

                <div className="text-meta">
                  <span />
                  <span>
                    {referenceText.length} / {MAX_LENGTH}
                  </span>
                </div>

                <button
                  type="submit"
                  className="primary full-width"
                  disabled={
                    busy ||
                    !documentId.trim() ||
                    !title.trim() ||
                    !referenceText.trim()
                  }
                >
                  {indexing
                    ? "Indexing..."
                    : "Index document"}
                </button>
              </form>

              {notice && (
                <div className="success" role="status">
                  {notice}
                </div>
              )}

              {indexError && (
                <div className="error" role="alert">
                  {indexError}
                </div>
              )}
            </section>

            <section className="panel">
              <div className="section-heading">
                <h2>Reference library</h2>

                <span className="count">
                  {documents.length}
                </span>
              </div>

              <div className="document-list">
                {documents.map((document) => (
                  <div
                    className="document-item"
                    key={document.document_id}
                  >
                    <div className="document-icon">TXT</div>

                    <div>
                      <h3>{document.title}</h3>

                      <p>
                        {document.document_id}
                        {" · "}
                        {document.characters} characters
                      </p>
                    </div>
                  </div>
                ))}
              </div>

              <button
                className="secondary full-width"
                disabled={busy}
                onClick={() => refreshDocuments()}
              >
                Refresh library
              </button>

              <p className="muted small">
                Newly indexed documents are stored in memory
                until the backend restarts.
              </p>
            </section>
          </aside>
        </div>

        <footer>
          KMP · Rabin–Karp · Winnowing · MinHash LSH ·
          TF-IDF · Jaccard
        </footer>
      </main>
    </div>
  );
}

export default App;