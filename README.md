# Arabic RAG Assistant

An Arabic Document Question Answering Assistant built using Retrieval-Augmented Generation (RAG).

The system retrieves relevant Arabic passages from a document collection and uses Google's Gemini model to generate grounded answers with source references.

## Features

- Arabic question answering.
- Retrieval using BAAI/bge-m3 embeddings.
- FAISS vector similarity search.
- Gemini-powered answer generation.
- Source-aware responses.
- Verified Answer Cache containing 28 reviewed answers.
- Cache-first pipeline to avoid unnecessary retrieval and LLM calls for known questions.
- Support for Arabic dialect-related queries.
- Streamlit user interface.

## System Architecture

The application follows a cache-first RAG pipeline:

1. User submits an Arabic question.
2. The system checks the Verified Answer Cache.
3. If a verified answer exists, it returns the reviewed answer and its original sources.
4. Otherwise, the retriever generates the query embedding using BAAI/bge-m3.
5. FAISS retrieves the top 3 relevant passages.
6. Gemini generates an answer using the retrieved context.
7. The answer and source references are returned to the user.

## Technologies

- Python
- Streamlit
- Sentence Transformers
- BAAI/bge-m3
- FAISS
- Google Gemini API
- Pandas
- NumPy

## Dataset

The project uses an Arabic passage collection and a query evaluation dataset.

| Component | Count |
|---|---:|
| Passages | 741 |
| Queries | 800 |
| Relevance judgments (Qrels) | 800 |
| Verified answers | 28 |

## Retrieval Evaluation

The retrieval system was evaluated using 800 queries.

| Metric | Result |
|---|---:|
| Recall@1 | 79.50% |
| Recall@3 | 91.13% |
| Recall@5 | 93.50% |
| MRR@3 | 0.8490 |

These results measure retrieval performance, not the factual accuracy of every generated answer.

## Project Structure

```text
Arabic-RAG-Assistant/
│
├── app.py
├── requirements.txt
├── requirements-notebooks.txt
├── README.md
│
├── data/
│   ├── passages.csv
│   ├── queries.csv
│   ├── qrels.csv
│   └── verified_answer_cache.json
│
├── index/
│   ├── faiss_index.bin
│   ├── passage_embeddings.npy
│   └── passage_ids.json
│
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_embeddings_retrieval.ipynb
│   └── 03_llm_generation.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── retrieval.py
│   ├── generation.py
│   ├── prompt_template.py
│   ├── verified_cache.py
│   └── rag_pipeline.py
│
└── evaluation/
    ├── retrieval_metrics.json
    ├── retrieval_results.csv
    └── generation_resultsv.csv
