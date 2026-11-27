
# 🏦 Nexora — AI-Powered Customer Loyalty & Engagement Assistant

> **A hackathon-built AI assistant that combines customer segmentation, hybrid Retrieval-Augmented Generation (RAG), and deterministic policy checks to help banking teams prepare evidence-grounded customer engagement drafts.**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/RAG-Hybrid%20Retrieval-6A5ACD" alt="Hybrid RAG" />
  <img src="https://img.shields.io/badge/Vector%20Store-ChromaDB-orange" alt="ChromaDB" />
  <img src="https://img.shields.io/badge/Status-Hackathon%20Prototype-blue" alt="Hackathon prototype" />
</p>

---

## ✨ Overview

Nexora is a prototype internal customer-engagement assistant for a fictional banking environment. It brings together customer profile data, machine-learning-based customer segmentation, internal policy retrieval, and large language models (LLMs) to help an analyst prepare personalised communication drafts.

The application is designed around an important principle:

**The LLM drafts; deterministic application logic checks; a human reviews.**

It does not automatically send customer communications, approve financial products, or execute financial transactions.

⚠️ **Demo-data notice:** The project uses a synthetic dataset of approximately **20,000 customers** and fictional banking policies. It is intended for demonstration and experimentation, not for use with real customer records or in a live banking environment.

## 🎯 Problem Statement

Customer engagement teams need to prepare relevant communications while considering customer context and internal policies. A generic LLM response may overlook important constraints, such as marketing consent, recent contact frequency, monthly communication limits, or evidence from a billing record.

Nexora explores an approach that combines:

- Customer segmentation to provide additional customer context.
- Retrieval of relevant policy passages from internal documents.
- Deterministic checks for selected business constraints.
- LLM-assisted drafting grounded in retrieved context.
- Human review before any communication is used.

## 🧩 Key Features

| Feature | Description |
|---|---|
| 👤 Customer explorer | Browse customer profiles and related engagement information. |
| 📊 Customer segmentation | Use a trained K-Means model to assign customers to segments. |
| 📚 Document ingestion | Extract text from PDF policy documents, split it into chunks, attach metadata, and index it for retrieval. |
| 🔎 Hybrid retrieval | Combine dense vector retrieval with BM25 keyword retrieval. |
| 🔀 Rank fusion | Use Reciprocal Rank Fusion (RRF) to combine retrieval rankings. |
| 🎯 Reranking | Apply a CrossEncoder to rerank retrieved passages for relevance. |
| 🛡️ Policy-aware checks | Evaluate selected conditions such as marketing consent, recent promotional contact, monthly contact caps, and overdue-bill evidence. |
| ✍️ Communication drafting | Generate a contextual draft using retrieved evidence and customer information. |
| 🧑‍⚖️ Human-in-the-loop | Keep generated communications subject to analyst review. |

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Customer and Engagement Data] --> B[FastAPI Backend]
    C[Trained K-Means Model] --> B
    D[Internal Policy PDFs] --> E[Document Ingestion]
    E --> F[Text Extraction and Chunking]
    F --> G[Embedding Generation]
    G --> H[(ChromaDB)]
    F --> I[BM25 Index]
    B --> J[Customer Context and Business Checks]
    J --> K[User Query / Draft Request]
    K --> L[Hybrid Retrieval]
    H --> L
    I --> L
    L --> M[Reciprocal Rank Fusion]
    M --> N[CrossEncoder Reranking]
    N --> O[Retrieved Policy Context]
    O --> P[LLM Provider Router]
    J --> P
    P --> Q[Draft and Supporting Sources]
    Q --> R[Human Review]
    B --> S[Web Dashboard]
```

### 🔄 RAG Pipeline

1. **Ingestion:** Policy PDFs are parsed using PyMuPDF.
2. **Chunking:** Extracted text is divided using a structure-aware, recursive section/paragraph strategy.
3. **Metadata:** Chunks retain document-related metadata to support traceability.
4. **Embeddings:** Text chunks are embedded using a Sentence Transformers model configured with `BAAI/bge-small-en-v1.5`.
5. **Dense retrieval:** ChromaDB retrieves semantically similar passages using cosine distance.
6. **Sparse retrieval:** BM25 retrieves passages based on keyword relevance.
7. **Fusion:** Reciprocal Rank Fusion combines the dense and sparse rankings.
8. **Reranking:** A CrossEncoder configured with `cross-encoder/ms-marco-MiniLM-L-6-v2` reranks candidate passages.
9. **Context assembly:** The highest-ranked passages are passed to the LLM workflow as supporting context.
10. **Draft generation:** The LLM produces a structured draft with supporting retrieved material for human review.

## 🛡️ Policy and Responsible-AI Design

Nexora separates deterministic checks from LLM-generated text. The application includes checks for selected constraints such as:

- Marketing consent.
- Recent promotional contact history.
- Monthly communication limits.
- Overdue-bill evidence where relevant.

The LLM is instructed not to invent policy evidence, claim eligibility without verified support, create false urgency, or perform financial actions.

Generated content is a **draft for human review**, not an automatically approved customer communication.

## 🧰 Technology Stack

| Layer | Technologies |
|---|---|
| Language | Python |
| API backend | FastAPI |
| Customer segmentation | scikit-learn, K-Means, StandardScaler |
| Document processing | PyMuPDF |
| Embeddings | Sentence Transformers |
| Vector database | ChromaDB |
| Sparse retrieval | BM25 |
| Rank fusion | Reciprocal Rank Fusion (RRF) |
| Reranking | Sentence Transformers CrossEncoder |
| LLM integration | Gemini, Groq, OpenRouter |
| Interface | HTML, CSS, JavaScript |

## 📁 Project Structure

```text
.
├── main.py
├── frontend/
│   ├── index.html
│   └── app.js
├── nexora_rag_llm/
│   └── src/nexora_rag/
│       ├── chunking.py
│       ├── config.py
│       ├── evaluation.py
│       ├── ingestion.py
│       ├── llm.py
│       ├── pipeline.py
│       ├── prompts.py
│       ├── retrieval.py
│       └── schemas.py
└── Notebooks/
```

### 📌 Core Modules

| Module | Responsibility |
|---|---|
| `chunking.py` | Structure-aware text chunking |
| `config.py` | Retrieval and model configuration |
| `evaluation.py` | Recall@K and MRR@K evaluation helpers |
| `ingestion.py` | PDF extraction, metadata, embeddings, indexing |
| `llm.py` | LLM provider routing |
| `pipeline.py` | Retrieval-to-draft orchestration |
| `prompts.py` | Drafting instructions and safety constraints |
| `retrieval.py` | Dense + BM25 retrieval, RRF, reranking |
| `schemas.py` | Typed response and retrieval schemas |
| `main.py` | FastAPI application and endpoints |

## 🔌 API Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Check application health |
| `GET /dashboard` | Retrieve dashboard-level information |
| `GET /customers` | Retrieve customer records |
| `GET /customers/{id}` | Retrieve a customer profile |
| `POST /classify` | Classify/segment a customer |
| `POST /draft` | Generate a policy-grounded customer communication draft |
| `POST /ingest` | Trigger document ingestion |

For exact request and response schemas, refer to the endpoint definitions in `main.py` and the relevant Pydantic schemas.

## 📈 Evaluation Approach

The repository includes evaluation helpers for retrieval metrics such as:

- **Recall@K** — whether relevant policy passages appear in the top-K retrieved results.
- **MRR@K (Mean Reciprocal Rank)** — how highly the first relevant passage is ranked.

These helpers support evaluation against manually labelled query/relevance examples.

**No benchmark score is claimed in this README.** Report measured results only after running the evaluation on a documented test set.

## 🚀 Running Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/rithik2812/HCLTECH_HACKATHON.git
   cd HCLTECH_HACKATHON
   ```

2. Create and activate a Python virtual environment:

   ```bash
   python -m venv .venv
   ```

   macOS / Linux:

   ```bash
   source .venv/bin/activate
   ```

   Windows PowerShell:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

3. Install the dependencies listed in the repository's dependency file(s). If model providers are enabled, configure the required provider API key(s) using environment variables. **Never commit API keys or secrets.**

4. Start the FastAPI application from the repository root:

   ```bash
   uvicorn main:app --reload
   ```

5. Open the local API documentation:

   ```text
   http://127.0.0.1:8000/docs
   ```

   Follow the frontend instructions/configuration in the repository to launch the dashboard.

> **Note:** Model downloads, vector-store persistence, policy-document paths, and provider API keys must be configured for the local environment. Check the project configuration before running ingestion or LLM-backed drafting.

## ⚠️ Limitations and Future Improvements

- The customer dataset and banking policies are synthetic; results do not establish real-world banking performance.
- Retrieval quality depends on source documents, chunking, metadata, and labelled evaluation examples.
- The current chunk token count is an approximation rather than an exact model-tokenizer count.
- The prototype should be extended with automated tests, stronger input validation, authentication/authorization, observability, and deployment hardening before any real-world use.
- Retrieval and generation quality should be benchmarked on a representative, manually labelled evaluation set, with latency and failure handling measured explicitly.

## 👥 Team Project and Contributions

Nexora was developed as a team hackathon project. Contributions should be described according to each member's actual work.

My focus included the **document ingestion and RAG workflow**—PDF processing, chunking, embeddings, hybrid retrieval, rank fusion, and reranking.

The repository also contains the wider application, including customer segmentation, policy checks, API endpoints, and dashboard components.

## 📜 Disclaimer

Nexora is an educational hackathon prototype. It is not affiliated with a real bank and must not be used to make financial, credit, eligibility, compliance, or customer-contact decisions.

All customer data and policies used in the demonstration are synthetic. Outputs require human review.

---

<p align="center">
  <b>Built to explore practical, evidence-grounded RAG for responsible customer engagement.</b><br />
  ⭐ If you find the project useful, consider starring the repository.
</p>
