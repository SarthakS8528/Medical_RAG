# Medical Literature RAG — Retrieval & Query Formulation Benchmark

**A controlled study of retrieval strategies and query formulation for biomedical question answering over PubMed abstracts.**

## Overview

Large Language Models can generate fluent answers to specialized biomedical questions, but fluency does not guarantee factual accuracy. They may lack access to recent research, overlook domain-specific terminology, or produce answers that are not adequately supported by scientific literature.

This project explores how **retrieval quality and query formulation influence the performance of a biomedical Retrieval-Augmented Generation (RAG) system.**

Rather than building another generic medical chatbot, the focus is on systematically evaluating different retrieval approaches over a controlled collection of PubMed abstracts.

The system retrieves relevant biomedical literature and uses Google's Gemini 2.5 Flash to generate answers grounded in the retrieved context.

The central research question is:

> How do different retrieval strategies and query formulation techniques affect the relevance, ranking and coverage of biomedical evidence retrieved for natural-language questions?

### Project at a glance

| Parameter                   | Details                                 |
| --------------------------- | --------------------------------------- |
| Domain                      | Biomedical literature — Type 2 Diabetes |
| Data source                 | PubMed                                  |
| Corpus                      | 40 PubMed abstracts                     |
| Indexed chunks              | 197                                     |
| Evaluation benchmark        | 30 manually curated questions           |
| Retrieval configurations    | 6                                       |
| Retrieval outcomes analysed | 180                                     |
| Embedding model             | `all-MiniLM-L6-v2`                      |
| Vector search               | FAISS                                   |
| Generation model            | Gemini 2.5 Flash                        |
| Framework                   | Python, LangChain                       |

---

## Architecture

The project consists of a document ingestion pipeline, an embedding and indexing layer, multiple retrieval strategies, and an LLM-based generation component.

```text
                    PUBMED ABSTRACTS
                           |
                           v
                   JSON DOCUMENTS
                           |
                           v
                    DOCUMENT INGESTION
                           |
                           v
                       CHUNKING
                 (512 chars, overlap 50)
                           |
                           v
                    MINI LM EMBEDDINGS
                           |
                           v
                     FAISS INDEX
                           |
                           |
              +------------+------------+
              |            |             |
              v            v             v
          DENSE         BM25          QUERY
        RETRIEVAL     RETRIEVAL      FORMULATION
              |            |             |
              |            +------+------+
              |                   |
              |                   v
              |              HYBRID RRF
              |
              +------> HYDE / QUERY EXPANSION
              |
              +------> CROSS-ENCODER RERANKING
              |
              v
        RETRIEVED DOCUMENTS
              |
              v
        CONTEXT ASSEMBLY
              |
              v
        GEMINI 2.5 FLASH
              |
              v
        GENERATED ANSWER
```

The retrieval techniques were implemented as separate experimental configurations and evaluated independently. They are not all chained together in the default RAG execution path.

### 1. Document ingestion and preprocessing

The system loads PubMed research abstracts from structured JSON files.

Each document contains information such as:

- Document ID
- PubMed identifier
- Title
- Abstract
- Keywords

The documents are converted into LangChain `Document` objects and split using `RecursiveCharacterTextSplitter`.

**Chunking configuration:**

- Chunk size: 512 characters
- Chunk overlap: 50 characters

The resulting corpus contains 197 indexed chunks from 40 abstracts.

### 2. Embedding generation

The project uses `sentence-transformers/all-MiniLM-L6-v2` to convert text chunks into 384-dimensional dense vectors.

These embeddings represent semantic information and allow the retrieval system to identify conceptually similar text, even when the query and document use different terminology.

### 3. Vector indexing and dense retrieval

FAISS is used to store and search the document embeddings.

At query time:

1. The user's question is converted into an embedding.
2. FAISS performs similarity-based retrieval.
3. The most relevant chunks are returned.
4. The retrieved context is passed to the generation model.

### 4. Answer generation

Google Gemini 2.5 Flash generates responses using the retrieved biomedical context.

The generation prompt instructs the model to:

- Answer using the provided context.
- Avoid introducing unsupported information.
- State when the available context is insufficient.

The objective is to ground generated answers in retrieved literature rather than rely entirely on the model's parametric knowledge.

---

## Retrieval Strategies Evaluated

Six retrieval configurations were evaluated against the same benchmark.

| Strategy                    | Description                                                                                              |
| --------------------------- | -------------------------------------------------------------------------------------------------------- |
| **Dense Retrieval**         | Semantic retrieval using MiniLM embeddings and FAISS.                                                    |
| **BM25**                    | Lexical retrieval based on term frequency, inverse document frequency and document-length normalization. |
| **Hybrid Retrieval (RRF)**  | Combines dense and BM25 rankings using Reciprocal Rank Fusion.                                           |
| **Query Expansion + Dense** | Uses Gemini to enrich the original query with relevant biomedical terminology before dense retrieval.    |
| **HyDE + Dense**            | Generates a hypothetical biomedical answer and uses it as the retrieval representation.                  |
| **Dense + Cross-Encoder**   | Retrieves candidate documents using dense search and reranks them using a Cross-Encoder.                 |

### Why experiment with different strategies?

Each approach addresses a different retrieval challenge:

- Dense Retrieval handles semantic similarity and vocabulary mismatch.
- BM25 is useful for exact terminology and distinctive technical keywords.
- RRF combines complementary lexical and semantic rankings.
- Query Expansion enriches the original question with biomedical vocabulary.
- HyDE creates a hypothetical document-like representation for retrieval.
- Cross-Encoder reranking performs more detailed query-document relevance scoring.

An important objective was to determine whether adding complexity actually improved retrieval performance.

---

## Evaluation Methodology

A fixed benchmark of **30 manually curated biomedical questions** was used to evaluate every retrieval configuration.

Each benchmark question contains:

- A unique question ID
- The natural-language question
- Ground-truth relevant document IDs
- Difficulty classification
- Question type
- Reference answer

The same benchmark was used across all six configurations to make the comparisons as controlled as possible.

### Evaluation metrics

| Metric           | What it measures                                                         |
| ---------------- | ------------------------------------------------------------------------ |
| **Hit\@K**       | Whether at least one relevant document appears in the top K results.     |
| **Recall\@5**    | Fraction of all known relevant documents retrieved in the top five.      |
| **Precision\@5** | Fraction of the top-five retrieved documents that are relevant.          |
| **MRR\@5**       | Mean Reciprocal Rank of the first relevant document within the top five. |

**Why use multiple metrics?**

A retrieval system can successfully retrieve at least one relevant document while missing other relevant papers.

Hit\@5 measures whether the system finds at least one useful result, whereas Recall\@5 measures how completely it retrieves the known relevant evidence.

MRR\@5 evaluates how highly the first relevant document is ranked.

Together, these metrics provide a more comprehensive view of retrieval quality.

---

## Experimental Results

The following table summarizes the previously obtained results across all six configurations.

### Overall retrieval performance

| Retrieval strategy          | Hit\@1 | Hit\@3 |      Hit\@5 |  Recall\@5 | Precision\@5 |      MRR\* |
| --------------------------- | -----: | -----: | ----------: | ---------: | -----------: | ---------: |
| **Dense Retrieval**         | 76.67% | 90.00% |      96.67% |     91.94% |       24.00% |     84.44% |
| BM25                        | 30.00% | 56.67% |      76.67% |     66.11% |       16.67% |     45.61% |
| Hybrid RRF                  | 56.67% | 83.33% |      90.00% |     80.56% |       20.67% |     71.57% |
| **Query Expansion + Dense** | 80.00% | 96.67% | **100.00%** | **94.17%** |   **25.33%** | **89.17%** |
| HyDE + Dense                | 60.00% | 83.33% |      96.67% |     88.06% |       22.67% |     74.28% |
| Dense + Cross-Encoder       | 70.00% | 86.67% | **100.00%** |     91.39% |       24.00% |     81.11% |

*MRR figures are the previously reported values. The evaluator implementations have a cutoff-consistency issue: some calculate MRR over five unique documents, while the Hybrid evaluator calculates it over a larger retrieved list. These figures should be treated as provisional and standardized before making definitive MRR comparisons.*

### Key findings

#### 1. Dense Retrieval substantially outperformed BM25

Dense Retrieval achieved:

- 96.67% Hit\@5
- 91.94% Recall\@5
- 84.44% reported MRR

Compared with BM25:

- Hit\@5 improved from 76.67% to 96.67%.
- Recall\@5 improved from 66.11% to 91.94%.

This suggests that semantic matching was particularly valuable for the natural-language biomedical questions in our benchmark.

BM25 nevertheless performed well on questions containing distinctive technical terminology, highlighting the complementary nature of lexical and semantic retrieval.

#### 2. Query Expansion produced the strongest reported results

Query Expansion improved the Dense Retrieval baseline:

| Metric       |  Dense | Query Expansion |
| ------------ | -----: | --------------: |
| Hit\@1       | 76.67% |          80.00% |
| Hit\@3       | 90.00% |          96.67% |
| Hit\@5       | 96.67% |         100.00% |
| Recall\@5    | 91.94% |          94.17% |
| Precision\@5 | 24.00% |          25.33% |
| MRR          | 84.44% |          89.17% |

The most notable reported change was MRR, which increased from 84.44% to 89.17%.

This indicates that enriching the original question with biomedical terminology helped improve the ranking of relevant literature in our benchmark.

#### 3. Hybrid Retrieval did not automatically improve performance

RRF-based Hybrid Retrieval performed below Dense Retrieval on the reported metrics.

Combining lexical and semantic rankings introduced additional candidates but did not consistently improve relevance.

This demonstrates that combining retrieval techniques does not guarantee better results. The value of hybrid retrieval depends on how complementary the underlying retrieval methods are.

#### 4. HyDE performed worse than the Dense baseline

HyDE achieved a reported MRR of 74.28%, compared with 84.44% for Dense Retrieval.

A possible explanation is semantic drift: hypothetical answers can introduce plausible concepts that are not central to the original question.

This result reinforces the importance of preserving query intent during retrieval.

#### 5. Cross-Encoder reranking did not improve overall performance

Dense + Cross-Encoder achieved 100% Hit\@5 but lower Recall\@5 and reported MRR than the Dense baseline.

Although reranking can improve the ordering of retrieved candidates, it cannot recover relevant documents that are absent from the candidate pool.

The experiment also used a general-domain MS MARCO reranker rather than a biomedical-specialized model.

---

## Retrieval Failure Analysis

Beyond aggregate metrics, the project analysed **180 retrieval outcomes**:

`30 questions × 6 retrieval configurations = 180 outcomes`

Each question was evaluated by comparing its ground-truth relevant document IDs with the documents retrieved in the top-20 candidate pool and final top-five results.

### Failure classification

Four outcome categories were used:

| Category                          | Meaning                                                                                               |
| --------------------------------- | ----------------------------------------------------------------------------------------------------- |
| **Success**                       | All known relevant documents appear in the final top five.                                            |
| **Ranking Failure**               | A relevant document exists in the candidate pool but is not retained in the final top five.           |
| **Retrieval Failure**             | A relevant document is missing from the top-20 candidate pool.                                        |
| **Multi-document Recall Failure** | A question requires multiple relevant documents, but the final top five does not contain all of them. |

The classifier prioritizes the multi-document category for questions with multiple relevant documents when any are missing from the final top five. Therefore, this category can include both candidate-retrieval and ranking problems.

### Failure analysis results

| Strategy                | Success | Ranking Failure | Retrieval Failure | Multi-document Recall Failure |
| ----------------------- | ------: | --------------: | ----------------: | ----------------------------: |
| BM25                    |      17 |               2 |                 3 |                             8 |
| Dense Retrieval         |      27 |               0 |                 0 |                             3 |
| Dense + Cross-Encoder   |      26 |               0 |                 0 |                             4 |
| HyDE + Dense            |      25 |               0 |                 0 |                             5 |
| Hybrid RRF              |      22 |               2 |                 0 |                             6 |
| Query Expansion + Dense |      27 |               0 |                 0 |                             3 |
| **Total**               | **144** |           **4** |             **3** |                        **29** |

### The dominant failure mode: Multi-document evidence coverage

The most important observation was that the system struggled with questions requiring evidence from multiple research papers.

For example, a question about the relationship between gut microbiota, inflammation and insulin resistance may require evidence from three different studies.

Retrieving only one relevant paper may produce a partially supported answer, even though the system technically found relevant information.

The failure analysis identified three persistent difficult questions: Q27, Q28 and Q29. All six retrieval configurations struggled with these questions.

This exposed an important limitation:

**Retrieving at least one relevant document is not the same as retrieving a sufficiently complete set of evidence to answer a complex question.**

The issue is particularly important for RAG because the generation model can only use the context supplied by the retrieval stage.

### What this suggests

Potential future improvements include:

- Query decomposition for compositional questions.
- Multi-query retrieval to cover different aspects of a question.
- Larger candidate pools with controlled evidence selection.
- Diversity-aware document selection.
- Biomedical-specialized embedding and reranking models.

These are proposed improvements, not components claimed as implemented in the current system.

---

## Key Takeaways

The experiments led to several important observations:

1. **Dense retrieval was a strong baseline:** Semantic matching was particularly effective for the biomedical questions in our benchmark.
2. **Query formulation matters:** Query Expansion improved the reported retrieval metrics without changing the underlying dense retriever.
3. **More complex does not always mean better:** Hybrid Retrieval, HyDE and Cross-Encoder reranking did not consistently improve upon the Dense baseline.
4. **Retrieval completeness matters:** Complex biomedical questions often require evidence from multiple papers, not just one relevant result.
5. **Failure analysis is essential:** Aggregate metrics alone do not explain why a retrieval system succeeds or fails.

The central learning from this project is that RAG performance depends not just on the generation model, but on the quality, relevance and completeness of the evidence retrieved for each question.

---

## Technology Stack

| Component            | Technology                                             |
| -------------------- | ------------------------------------------------------ |
| Programming language | Python                                                 |
| LLM                  | Google Gemini 2.5 Flash                                |
| Embedding model      | Sentence Transformers — `all-MiniLM-L6-v2`             |
| Vector search        | FAISS                                                  |
| Lexical retrieval    | BM25 (`rank-bm25`)                                     |
| Hybrid retrieval     | Reciprocal Rank Fusion                                 |
| Reranking            | Cross-Encoder — `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Document processing  | LangChain                                              |
| Data format          | JSON                                                   |
| Evaluation           | Custom Python evaluation scripts                       |

---

## Repository Structure

```text
Medical_RAG/
│
├── pubmed_articles/
│   └── PubMed abstract JSON files
│
├── src/
│   ├── ingest.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── retriever.py
│   ├── generator.py
│   ├── ragpipeline.py
│   ├── bm25_retriever.py
│   ├── hybrid_retriever.py
│   ├── query_expansion.py
│   ├── hyde.py
│   ├── reranker.py
│   └── evaluation.py
│
├── experiments/
│   ├── evaluation_dataset.json
│   ├── query_expansions.json
│   ├── hyde_documents.json
│   ├── failure_analysis.py
│   └── evaluation scripts
│
├── requirements.txt
└── .gitignore
```

---

## Setup and Configuration

### 1. Clone the repository

```bash
git clone https://github.com/SarthakS8528/Medical_RAG.git
cd Medical_RAG
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Linux / macOS**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The dependency list should be kept synchronized with the actual project imports. In particular, verify the Google Gen AI SDK, BM25 and LangChain integration dependencies before using a fresh environment.

### 4. Configure Gemini API access

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Do not commit API keys or other secrets to GitHub.

### 5. Run the RAG pipeline

The primary entry point is:

```text
src/ragpipeline.py
```

Run it from the project root using the import configuration supported by the current codebase.

The pipeline loads the vector store, retrieves relevant documents and generates an answer using Gemini 2.5 Flash.

---

## Limitations and Scope

This project is an experimental biomedical retrieval and generation system, not a clinically validated medical application.

Current limitations include:

- The corpus contains 40 abstracts, not complete full-text research papers.
- The benchmark consists of 30 manually curated questions.
- Ground-truth relevance labels have not been independently validated by multiple biomedical experts.
- Retrieval performance on this corpus does not establish performance on broader medical literature.
- The Cross-Encoder used is general-domain rather than biomedical-specialized.
- RAGAS-based end-to-end answer-quality evaluation is not included in the reported retrieval results.
- No production API, authentication, deployment or clinical validation is claimed.
- Reported MRR comparisons require a consistent evaluation cutoff before being treated as final.

These limitations define the current scope of the research and provide clear directions for further development.

---

## Future Work

Potential extensions include:

- Expanding the PubMed corpus and incorporating eligible full-text PMC articles.
- Evaluating biomedical-specific embedding models.
- Introducing query decomposition and multi-query retrieval.
- Improving multi-document evidence coverage.
- Evaluating biomedical Cross-Encoders.
- Adding RAGAS-based answer evaluation and citation verification.
- Introducing source-level citations and evidence-based abstention.
- Exposing the pipeline through a FastAPI backend.
- Adding monitoring, caching and API reliability mechanisms.

---

## Author

**Sarthak Srivastava**

B.Tech— IIT (BHU), Varanasi

[GitHub](https://github.com/SarthakS8528)

---

**Project focus:** Biomedical RAG · Information Retrieval · Query Formulation · Experimental Evaluation · Failure Analysis
