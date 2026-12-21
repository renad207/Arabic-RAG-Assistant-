# Arabic RAG Assistant

An Arabic Retrieval-Augmented Generation (RAG) system designed to answer questions using retrieved Arabic passages, generate grounded Arabic responses, and provide users with the supporting sources through a Streamlit interface.

The project focuses on improving Arabic question answering by combining semantic retrieval, vector similarity search, controlled LLM generation, source attribution, and a verified-answer cache.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Dataset](#3-dataset)
4. [Data Preprocessing](#4-data-preprocessing)
5. [Embedding Model](#5-embedding-model)
6. [Vector Database and FAISS](#6-vector-database-and-faiss)
7. [Retrieval Experiments and Evaluation](#7-retrieval-experiments-and-evaluation)
8. [Answer Generation](#8-answer-generation)
9. [Generation Evaluation](#9-generation-evaluation)
10. [Verified Answer Cache](#10-verified-answer-cache)
11. [System Integration](#11-system-integration)
12. [Streamlit User Interface](#12-streamlit-user-interface)
13. [Testing Strategy](#13-testing-strategy)
14. [Human Evaluation](#14-human-evaluation)
15. [Repository Structure](#15-repository-structure)
16. [Installation and Usage](#16-installation-and-usage)
17. [Limitations and Future Improvements](#17-limitations-and-future-improvements)
18. [Team Contributions](#18-team-contributions)

---

## 1. Project Overview

Arabic RAG Assistant is a question-answering application that uses Retrieval-Augmented Generation to answer Arabic questions based on a collection of Arabic text passages.

Instead of asking a language model to answer entirely from its internal knowledge, the system first retrieves relevant passages from its knowledge base. These passages are then provided to the generation model as context.

The generated answer is expected to:

- Be written in Arabic.
- Be based on the retrieved context.
- Avoid introducing unsupported information.
- Provide references to the sources used.
- Indicate when the available context is insufficient to answer a question.

### Main Objectives

- Build a semantic retrieval system for Arabic text.
- Evaluate the effectiveness of multilingual embeddings for Arabic information retrieval.
- Compare retrieval strategies using standard IR metrics.
- Generate context-grounded Arabic answers.
- Provide source attribution and transparent answers.
- Integrate retrieval and generation into a single application.
- Build a user-friendly interface using Streamlit.
- Improve reliability using a collection of manually verified answers.

### Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| Dataset | ArabicRAGB |
| Embedding Model | BAAI/bge-m3 |
| Vector Search | FAISS |
| Similarity Search | Inner Product on normalized embeddings |
| Generation Model | Qwen 2.5-7B-Instruct |
| Model Framework | Hugging Face Transformers |
| Quantization | 4-bit NF4 (when CUDA is available) |
| Application Interface | Streamlit |
| Data Processing | Pandas, NumPy |
| Evaluation | Recall@K, MRR@K, ROUGE-L, Token F1, BERTScore, and groundedness metrics |
---

## 2. System Architecture

The application follows a Retrieval-Augmented Generation architecture.

The system consists of five main stages:

1. User Query
2. Semantic Retrieval
3. Context Preparation
4. Answer Generation
5. Answer and Source Presentation

### Architecture Diagram


```mermaid
flowchart TD
    A[User] --> B[Streamlit Interface]
    B --> C[Question Input]
    C --> D[Verified Answer Cache]

    D -->|Cache Hit| J[Verified Answer + Sources]
    D -->|Cache Miss| E[Query Embedding]

    E --> F[FAISS Similarity Search]
    F --> G[Top-K Relevant Passages]

    G --> H[Context Preparation]
    H --> I[Qwen 2.5-7B-Instruct]

    I --> K[Arabic Grounded Answer]
    K --> L[Answer and Source Formatting]

    L --> M[Streamlit Response]
    J --> M
    M --> N[User]
```

### Retrieval-Augmented Generation Pipeline

For a question that is not available in the verified cache, the normal pipeline is:

**Step 1 — User Query**

The user submits an Arabic question through the Streamlit interface.

**Step 2 — Query Embedding**

The question is encoded into a dense vector using the same embedding model used for the passage collection.

**Step 3 — Similarity Search**

FAISS compares the query vector against the stored passage vectors and retrieves the most relevant passages.

**Step 4 — Context Preparation**

The retrieved passages are collected together with their metadata and source information.

**Step 5 — Answer Generation**

Qwen 2.5-7B-Instruct receives the original question and the retrieved Arabic context. It follows a structured prompt designed to generate Arabic answers grounded in the supplied passages and to avoid unsupported information.

**Step 6 — Response Formatting**

The application prepares the generated answer and its supporting sources for display.

**Step 7 — User Presentation**

The final answer and source references are displayed in Streamlit.

The verified-answer cache provides an additional path for questions that have already been reviewed and approved.

---

## 3. Dataset

### 3.1 Dataset Source

The project uses **ArabicRAGB**, an Arabic retrieval-augmented question-answering dataset.

Dataset page:

[ArabicRAGB — Hugging Face](https://huggingface.co/datasets/HeshamHaroon/ArabicRAGB)

The dataset provides Arabic passages and associated questions that can be used to study information retrieval and question answering.

The original dataset description reports a larger collection, while the project uses a processed and organized experimental corpus.

### 3.2 Project Dataset Statistics

The recorded project artifacts contain the following data:

| File | Number of Records | Description |
|---|---:|---|
| `passages.csv` | 741 | Arabic knowledge passages |
| `queries.csv` | 800 | Arabic evaluation queries |
| `qrels.csv` | 800 | Query-to-relevant-passage judgments |
| `retrieval_results.csv` | 4,000 | Retrieved passage results |

The passage collection contains 96 unique titles, with one missing title value.

### 3.3 Passage Characteristics

The passage collection includes Arabic text from sources such as Arabic Wikipedia and other Arabic websites, including news and official sources.

Recorded passage statistics:

| Property | Value |
|---|---:|
| Number of passages | 741 |
| Unique titles | 96 |
| Minimum passage length | 551 characters |
| Maximum passage length | 17,208 characters |
| Average passage length | 2,394.86 characters |

Each passage has an identifier and source metadata, allowing the retrieval system to associate retrieved content with its original source.

### 3.4 Dataset Schema

#### Passages

The `passages.csv` file contains 11 columns:

| Column | Description |
|---|---|
| `passage_id` | Unique passage identifier |
| `title` | Passage or document title |
| `source_category` | Source category |
| `source_url` | Original source URL |
| `passage_text` | Original passage text |
| `passage_clean` | Cleaned passage text |
| `passage_norm` | Normalized passage representation |
| `n_chars` | Number of characters |
| `n_words` | Number of words |
| `arabic_ratio` | Arabic-character ratio |
| `n_queries` | Number of associated queries |

#### Queries

The `queries.csv` file contains 800 questions and associated metadata, including query identifiers, dialect and complexity information, and evaluation-related fields.

#### Relevance Judgments

The `qrels.csv` file stores the relevance relationship between queries and passages.

These judgments are used to evaluate whether the retrieval system returns passages that are relevant to the original question.

### 3.5 Why This Dataset?

ArabicRAGB was selected because:

- It focuses on Arabic question answering.
- It provides passages and associated questions.
- It supports retrieval evaluation using relevance judgments.
- It allows experiments with multilingual embedding models.
- It provides a foundation for building an Arabic RAG application.

---

## 4. Data Preprocessing

Preprocessing was important because Arabic text may contain invisible Unicode characters, inconsistent whitespace, and formatting artifacts that can affect text comparison and retrieval.

The objective was to clean the text while preserving its original meaning and passage identity.

### 4.1 Cleaning Strategy — V4

The final documented cleaning strategy, referred to as **Cleaning V4**, applies the following operations:

1. Remove zero-width Unicode characters.
2. Remove repeated backslashes immediately preceding whitespace.
3. Normalize consecutive whitespace characters into a single space.
4. Remove leading and trailing whitespace.

### 4.2 Why These Operations?

| Operation | Purpose |
|---|---|
| Remove zero-width characters | Eliminate invisible characters that can affect text comparison |
| Remove repeated backslashes before whitespace | Remove formatting artifacts |
| Normalize whitespace | Ensure consistent text formatting |
| Strip leading/trailing whitespace | Avoid unnecessary differences between otherwise identical text |

### 4.3 Data Preservation

An important design decision was to preserve:

- Original passage text.
- Original passage identifiers.
- Original passage ordering.
- All passage records.

The cleaning strategy was intentionally conservative. It did not apply aggressive transformations that could alter Arabic wording or merge passages that were originally different.

### 4.4 Collision Validation

A collision check was performed to ensure that cleaning did not accidentally cause different passages to become identical.

Recorded results:

| Check | Result |
|---|---:|
| Duplicate rows before cleaning | 46 |
| Duplicate groups before cleaning | 14 |
| Duplicate rows after cleaning | 46 |
| Duplicate groups after cleaning | 14 |
| New collision groups introduced by cleaning | 0 |

An additional check confirmed that the cleaned Emirates and Kuwait passages remained different.

**Conclusion:** Cleaning V4 did not introduce new passage collisions in the tested collection.

### 4.5 Candidate Dataset Validation

A separate preprocessing candidate was also saved for validation.

Its recorded size was:

- 3,517 passages.
- 2,633 test queries.
- 2,633 relevance judgments.

Passage text, cleaned text, and passage ID ordering passed the recorded reload checks. Query-text and qrels equality checks did not pass and therefore require further investigation before this candidate can be described as a fully validated replacement for the 741-passage retrieval corpus.

---

## 5. Embedding Model

### 5.1 BAAI/bge-m3

The project uses:

**Model:** `BAAI/bge-m3`

BGE-M3 is a multilingual embedding model designed to represent text as dense vectors for semantic similarity and retrieval tasks.

It was selected because:

- It supports multilingual text, including Arabic.
- It produces dense semantic representations.
- It can represent questions and passages in the same vector space.
- It is suitable for semantic retrieval.
- It supports long input sequences compared with many traditional sentence embedding models.

### 5.2 Embedding Configuration

The recorded retrieval implementation uses:

| Parameter | Configuration |
|---|---|
| Model | `BAAI/bge-m3` |
| Maximum sequence length | 512 tokens |
| Embedding dimension | 1,024 |
| Data type | `float32` |
| Normalization | Enabled |
| Passage embedding count | 741 |

The validated embedding matrix has the shape:

```python
(741, 1024)
```

Each row represents one passage, and each column represents one dimension of its embedding vector.

### 5.3 How Embeddings Work

An embedding model converts text into a numerical vector.

For example:

```text
Question:
ما أسباب قيام الثورة العربية الكبرى؟
```

is transformed into a vector:

```text
[0.012, -0.034, 0.087, ..., 0.021]
```

A passage about the causes of the Arab Revolt is also converted into a vector.

The system then compares the two vectors to estimate their semantic similarity.

This allows the retriever to identify relevant passages even when the question and passage use different words.

### 5.4 Why Normalize Embeddings?

The embeddings are normalized before similarity search.

For normalized vectors, inner-product similarity is equivalent to cosine similarity:

\[
\operatorname{cosine}(q,p)
=
\frac{q \cdot p}{\|q\|\|p\|}
\]

After normalization:

\[
\|q\|=\|p\|=1
\]

Therefore:

\[
\operatorname{cosine}(q,p)=q\cdot p
\]

This makes inner-product search efficient while preserving cosine-similarity ranking.

---

## 6. Vector Database and FAISS

### 6.1 Why FAISS?

FAISS (Facebook AI Similarity Search) is a library for efficient similarity search over dense vectors.

It was selected because:

- It supports fast vector search.
- It works directly with NumPy arrays.
- It supports inner-product similarity.
- It can search large collections without comparing every vector manually in Python.
- It provides a practical solution for storing and retrieving passage embeddings.

### 6.2 Index Configuration

The recorded implementation uses:

```python
faiss.IndexFlatIP(embedding_dimension)
```

Where:

- `IndexFlatIP` performs exact inner-product search.
- `embedding_dimension` is 1,024.
- The vectors are normalized before insertion.

Because the vectors are normalized, inner-product ranking is equivalent to cosine-similarity ranking.

### 6.3 Index Construction

The general indexing process is:

1. Load the cleaned passage collection.
2. Encode each passage using BGE-M3.
3. Normalize the resulting embeddings.
4. Convert embeddings to `float32`.
5. Add the vectors to the FAISS index.
6. Save the index and the corresponding passage identifiers.

### 6.4 Passage ID Mapping

FAISS returns vector positions rather than the original passage IDs.

To preserve the relationship between the vector and its source passage, the project stores:

- `faiss_index.bin`
- `passage_embeddings.npy`
- `passage_ids.json`

The position returned by FAISS is mapped to the corresponding passage identifier using `passage_ids.json`.

The retriever then uses that identifier to load the passage text and its source metadata.

### 6.5 Retrieval Output

The retrieval component returns information such as:

- `passage_id`
- Passage text
- Similarity score
- Source URL
- Title

This metadata is required for the generation stage and source presentation in the user interface.

---

## 7. Retrieval Experiments and Evaluation

Retrieval evaluation measures whether the system can find the relevant passage for a given question.

The project uses Recall@K and Mean Reciprocal Rank (MRR@K).

### 7.1 Evaluation Dataset

The recorded retrieval evaluation uses:

- 800 queries.
- 741 passages.
- Query-to-passage relevance judgments.

### 7.2 Evaluation Metrics

#### Recall@K

Recall@K measures the proportion of questions for which at least one relevant passage appears among the top K retrieved results.

\[
Recall@K =
\frac{
\text{Queries with a relevant passage in top K}
}{
\text{Total evaluated queries}
}
\]

A higher value means that the retriever is more likely to find relevant information within the first K results.

#### Mean Reciprocal Rank (MRR@K)

MRR measures how highly the first relevant passage appears in the ranked results.

\[
MRR@K =
\frac{1}{N}
\sum_{i=1}^{N}
\frac{1}{rank_i}
\]

If the first relevant result appears at rank 1, its reciprocal rank is 1.

If it appears at rank 2, its reciprocal rank is 0.5.

A higher MRR indicates that relevant passages tend to appear closer to the top of the retrieved list.

### 7.3 Initial Retrieval Results

An earlier recorded retrieval evaluation produced:

| Metric | Result |
|---|---:|
| Recall@3 | 91.13% |
| Recall@5 | 93.50% |
| MRR@3 | 0.8490 |
| MRR@5 | 0.8543 |

These results represent the earlier 800-query evaluation and should be distinguished from the later retrieval comparison described below.

### 7.4 Baseline vs. Chunked Retrieval

A later experiment compared the baseline retrieval approach against a chunked retrieval strategy.

The chunked approach divides passage content into smaller units before retrieval and then aggregates chunk-level similarity scores to rank the corresponding parent passages.

The final recorded evaluation used deterministic stable tie-breaking.

| Metric | Baseline | Chunked Max Similarity |
|---|---:|---:|
| Recall@10 | 0.877326 | 0.891379 |
| MRR@10 | 0.690447 | 0.693189 |

The chunked approach achieved:

- Higher Recall@10.
- Higher MRR@10.
- More successful retrieval of relevant parent passages in the top 10 results.

The improvement in Recall@10 was:

\[
0.891379-0.877326=0.014053
\]

This corresponds to approximately 1.41 percentage points.

The MRR@10 improvement was:

\[
0.693189-0.690447=0.002742
\]

### 7.5 Why Chunked Max Similarity?

Long passages may contain multiple topics. A single embedding for an entire passage can represent its overall meaning while failing to capture a specific detail located in only one part of the passage.

Chunking allows the retriever to compare the question against smaller text segments.

Max-similarity aggregation uses the strongest matching chunk to represent the relevance of its parent passage.

This helps the system identify passages containing a highly relevant section even when the rest of the passage discusses other topics.

### 7.6 Statistical Comparison

The retrieval experiment also included paired statistical comparison using bootstrap resampling.

The purpose of paired bootstrap evaluation is to estimate whether the observed difference between two retrieval methods is consistent across the evaluated queries rather than being caused by a small number of individual examples.

The final recorded metric values are reported above. Exact confidence intervals and p-values are not included here because their verified numerical values are not available in the current experiment record.

---

## ## 8. Answer Generation

### 8.1 Qwen 2.5-7B-Instruct

The project uses **Qwen 2.5-7B-Instruct** as its Large Language Model (LLM) for Arabic answer generation.

Qwen is an instruction-tuned language model designed to follow user instructions and generate natural-language responses.

The model is loaded locally using the Hugging Face Transformers library.

**Model:** `Qwen/Qwen2.5-7B-Instruct`

Recorded implementation configuration:

| Parameter | Value |
|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct` |
| Model Framework | Hugging Face Transformers |
| Quantization | 4-bit NF4 when CUDA is available |
| Quantization Library | BitsAndBytes |
| Device Placement | Automatic device mapping |
| Model Mode | Evaluation mode |
| Generation Language | Arabic |
| Context | Retrieved Arabic passages |
| Maximum New Tokens | 256 (default generation setting) |

The 4-bit quantization configuration reduces memory requirements, making it more practical to load the 7-billion-parameter model on supported GPU hardware.

### 8.2 Why Qwen?

Qwen 2.5-7B-Instruct was selected because:

- It supports Arabic text understanding and generation.
- It is instruction-tuned for following structured prompts.
- It can generate answers using retrieved passages as context.
- It can be loaded locally using Hugging Face Transformers.
- It allows greater control over generation and decoding behavior.
- It supports experimentation with local inference and model-level output constraints.

Using a locally loaded model also allows the generation process to be integrated directly into the Python RAG pipeline.

### 8.3 Grounded Generation

The generation model receives:

1. The original user question.
2. The retrieved Arabic passages.
3. Instructions describing how to use the supplied context.

The prompt is designed to encourage the model to:

- Answer in Arabic.
- Use the retrieved context as its source of information.
- Avoid unsupported claims.
- Avoid inventing facts or references.
- Provide citations referring to the supplied passages.
- Refuse or indicate insufficient information when the context does not support an answer.

The prompt also distinguishes between passage citation numbers and references that may already appear inside the passage text.

### 8.4 Arabic Output Control

Additional output-control mechanisms are used to improve Arabic-language compliance.

The generation implementation includes:

- Arabic-only instructions in the system prompt.
- Language validation using an Arabic-character ratio.
- Detection of mixed-language output.
- A retry strategy with stricter instructions when the generated answer does not satisfy the language requirement.
- An optional token-level restriction mechanism to discourage non-Arabic output.

The implementation checks the generated response and can return a predefined insufficient-information response when generation attempts fail to produce an acceptable answer.

### 8.5 Generation Workflow

```text
User Question
    |
    v
Retrieve Relevant Passages
    |
    v
Prepare Context
    |
    v
Build Arabic Prompt
    |
    v
Send Prompt to Qwen 2.5-7B-Instruct
    |
    v
Generate Arabic Answer
    |
    v
Validate Language and Citations
    |
    v
Return Answer and Sources
```

### 8.6 Prompt Design Considerations

The generation prompt is a critical part of the system because a language model may produce plausible information that is not supported by the retrieved passages.

For this reason, the prompt emphasizes context-based answering rather than relying on the model's general knowledge.

It also specifies how to handle insufficient context and how to reference retrieved passages.

The retrieved sources are retained so the user can inspect the information behind the generated answer.
---

## 9. Generation Evaluation

Generation evaluation measures the quality of the produced answers rather than only the relevance of retrieved passages.

The recorded evaluation pipeline tracks several indicators.

### 9.1 Evaluation Metrics

| Metric | Purpose |
|---|---|
| Arabic Ratio | Measures the proportion of Arabic characters in the answer |
| Language Compliance | Checks whether the generated answer follows the expected language requirement |
| Refusal Rate | Measures how frequently the model refuses to answer |
| Lexical Groundedness | Estimates textual overlap between the answer and retrieved context |
| ROUGE-L | Measures longest-common-subsequence overlap with a reference answer |
| Token F1 | Measures token-level precision and recall against a reference |
| BERTScore F1 | Estimates semantic similarity using contextual embeddings |

### 9.2 Arabic Language Quality

Arabic Ratio and Language Compliance are used to inspect whether the model follows the Arabic-only output requirement.

A high Arabic ratio is useful, but it does not automatically mean that an answer is correct.

### 9.3 Groundedness

Lexical groundedness estimates how much of the generated answer overlaps with the retrieved text.

This is a heuristic metric. It cannot independently establish factual correctness.

An answer may be factually correct while using different wording, or it may repeat words from the context while making an incorrect statement.

For this reason, generated answers and their citations require factual review.

### 9.4 Reference-Based Metrics

ROUGE-L, Token F1, and BERTScore compare generated answers with reference answers.

These metrics are useful for automatic evaluation, but they should not replace human judgment when evaluating Arabic factual question answering.

### ### 9.5 Qwen Generation Evaluation

A generation evaluation experiment was conducted using **Qwen 2.5-7B-Instruct** to assess its ability to generate Arabic answers grounded in retrieved passages.

The experiment included two main evaluation scenarios:

1. **Normal Retrieval:** Questions were processed using the normal retrieval pipeline, with the top 3 retrieved passages provided to the generation model.
2. **No-Gold Context:** The corresponding gold passage was excluded from the retrieved context to evaluate how the model behaves when the known relevant passage is unavailable.

The experiment used:

| Evaluation Scenario | Number of Questions |
|---|---:|
| Normal Retrieval | 60 |
| No-Gold Context | 20 |
| Total | 80 |

The normal retrieval questions were distributed across five Arabic language categories: Egyptian, Gulf, Levantine, Maghrebi, and Modern Standard Arabic (MSA).

#### Generation Behavior Results

| Metric | Normal Retrieval | No-Gold Context |
|---|---:|---:|
| Number of Questions | 60 | 20 |
| Refusal Rate | 15.00% | 90.00% |
| Lexical Groundedness | 0.664 | 0.171 |
| Arabic Ratio | 1.000 | 1.000 |
| Language Compliance | 100% | 100% |
| Average Answer Length (Words) | 25.25 | 17.95 |

The experiment also examined whether the gold passage was actually present in the retrieved context.

Recorded refusal behavior:

| Condition | Refusal Rate |
|---|---:|
| Normal questions with gold passage in context | 5.8% |
| Normal questions without gold passage in context | 75.0% |
| No-Gold evaluation scenario | 90.0% |

These results show that Qwen generally produced Arabic responses and demonstrated a higher tendency to refuse when the relevant gold passage was unavailable.

#### Arabic Dialect Evaluation

The normal retrieval evaluation was also analyzed across the five Arabic language categories.

| Dialect | Lexical Groundedness | Refusal Rate |
|---|---:|---:|
| Egyptian | 0.780 | 8.3% |
| Gulf | 0.779 | 8.3% |
| Levantine | 0.505 | 16.7% |
| Maghrebi | 0.648 | 25.0% |
| MSA | 0.608 | 16.7% |

The results indicate differences in grounding performance across Arabic varieties. Egyptian and Gulf questions achieved the highest recorded lexical groundedness in this experiment.

#### Refusal Classification Evaluation

The experiment also evaluated refusal behavior as a binary classification task.

The target was whether the gold passage was present in the retrieved context. The model's non-refusal or refusal behavior was compared against that condition.

| Metric | Result |
|---|---:|
| Accuracy | 0.912 |
| Precision | 0.925 |
| Recall | 0.942 |
| F1-score | 0.933 |

Confusion Matrix:

```text
[[24,  4],
 [ 3, 49]]
```

These are **refusal-classification metrics**, not direct measurements of factual answer correctness. They indicate how well the observed refusal behavior aligned with the gold-passage availability condition in the evaluated sample.

#### Top-K Generation Comparison

A separate experiment compared generation behavior using different numbers of retrieved passages.

| Metric | K = 3 | K = 5 |
|---|---:|---:|
| Recall@K | 0.875 | 0.875 |
| Accuracy | 0.925 | 0.900 |
| F1-score | 0.955 | 0.939 |
| Lexical Groundedness | 0.610 | 0.638 |

The K=5 setting achieved higher lexical groundedness, while K=3 achieved higher recorded accuracy and F1-score in this comparison.

This illustrates that providing more retrieved passages does not necessarily improve every generation-related metric.

#### Reference-Based Evaluation

Reference-based metrics were calculated using reference answers.

In the recorded experiment, human reference answers were not available for the complete evaluation set. Therefore, the experiment used **silver reference answers** generated by Qwen using the gold passage as context.

The evaluation included 46 out of the 60 normal retrieval answers after excluding refusal cases.

| Metric | Result |
|---|---:|
| ROUGE-L F1 | 0.631 |
| Token F1 | 0.666 |
| BERTScore F1 | 0.883 |

Dialect-level results:

| Dialect | ROUGE-L F1 | Token F1 | BERTScore F1 |
|---|---:|---:|---:|
| Egyptian | 0.673 | 0.741 | 0.893 |
| Gulf | 0.641 | 0.667 | 0.874 |
| Levantine | 0.521 | 0.550 | 0.847 |
| Maghrebi | 0.629 | 0.653 | 0.894 |
| MSA | 0.717 | 0.747 | 0.915 |

**Important limitation:** Since the silver reference answers were generated by the same Qwen model, these metrics measure similarity to model-generated references rather than agreement with independently written human answers. They should therefore be interpreted as automatic comparison indicators, not independent proof of answer correctness.

#### Interpretation

The Qwen evaluation demonstrates several useful observations:

- The model consistently produced Arabic output in the evaluated sample.
- Normal retrieval achieved higher lexical groundedness than the no-gold scenario.
- The model showed a substantially higher refusal rate when the gold passage was unavailable.
- Grounding performance varied across Arabic dialects.
- Increasing K from 3 to 5 improved lexical groundedness in the separate K comparison, but did not improve all recorded metrics.
- Reference-based metrics provided an additional automatic comparison, but used silver rather than independent human references.

#### Evaluation Limitations

The reported results are based on the recorded evaluation samples and should not be interpreted as a complete measurement of factual correctness.

In particular:

1. Lexical groundedness is based on textual overlap and does not independently establish factual support.
2. Refusal classification measures agreement with gold-passage availability, not general answer correctness.
3. Silver references were generated by the same model being evaluated.
4. A larger human-reviewed evaluation set is required for a more independent assessment of answer quality.

These limitations are considered when interpreting the generation results

---

## 10. Verified Answer Cache

### 10.1 Motivation

RAG systems can produce different responses for similar questions, and generation APIs may be affected by latency, availability, and quota limits.

To improve reliability for reviewed questions, the project includes a verified-answer cache.

The cache contains answers that have been reviewed and approved rather than storing every generated response automatically.

### 10.2 Answer Acceptance Criteria

An answer should only be accepted into the verified cache after checking:

- Factual correctness.
- Support from the retrieved passages.
- Correct source attribution.
- Arabic language quality.
- Absence of fabricated details.
- Completeness of the answer, including all parts of multi-part questions.

High automatic evaluation scores alone are not sufficient for acceptance.

### 10.3 Cache Behavior

When a user submits a question:

1. The pipeline checks whether the question matches a verified cache entry.
2. If a verified answer exists, the stored answer and its sources are returned.
3. If there is no matching entry, the normal retrieval and generation pipeline is executed.

The cache is designed to appear as a normal response in the user interface, preserving the answer and source presentation.

### 10.4 Cache Validation

The recorded cache test reported:

```text
CACHE COUNT: 28

=======================================================
CACHE PIPELINE TEST: 28/28 PASSED
Retriever calls: 0
Qwen generation calls: 0
Sources preserved: YES
=======================================================
```

This confirms that all 28 stored entries passed the recorded cache pipeline test.

It also confirms that cache hits did not require additional retrieval or Qwen generation calls during that test.

---

## 11. System Integration

The separate project components were integrated into a unified application.

The integration layer connects:

- Dataset and passage loading.
- Embedding-based retrieval.
- FAISS similarity search.
- Context preparation.
- Qwen generation.
- Verified-answer cache.
- Source formatting.
- Streamlit presentation.

### 11.1 Main Integration Components

| Component | Responsibility |
|---|---|
| `src/data_loader.py` | Loads and prepares passage data |
| `src/retrieval.py` | Embeds queries and retrieves relevant passages |
| `src/generation.py` | Handles Qwen-based answer generation |
| `src/prompt_template.py` | Defines the Arabic grounded-generation prompt |
| `src/verified_cache.py` | Stores and retrieves verified answers |
| `src/rag_pipeline.py` | Coordinates the complete RAG workflow |
| `app.py` | Runs the Streamlit application |
### 11.2 RAG Pipeline Integration

The integration layer provides a single entry point for the application.

Conceptually:

```python
answer_question(question)
```

The pipeline is responsible for deciding whether to:

- Return a verified cached answer, or
- Retrieve relevant passages and generate a new answer.

The result includes the answer and its supporting sources.

This separation makes the application easier to maintain because the interface does not need to implement retrieval or generation logic itself.

### 11.3 Source Preservation

Source metadata is preserved throughout the pipeline.

The application should be able to associate every displayed source with its original passage and URL.

This is important for transparency and for allowing users to inspect the evidence behind an answer.

---

## 12. Streamlit User Interface

Streamlit was selected to provide a lightweight web interface for the integrated RAG system.

It allows the user to interact with the application without needing to execute Python functions manually.

### 12.1 Main Interface Workflow

1. Open the Streamlit application.
2. Enter an Arabic question.
3. Submit the question.
4. Wait for the pipeline response.
5. Read the generated or verified answer.
6. Inspect the supporting sources.

### 12.2 User-Facing Output

The interface is designed to display:

- The submitted question.
- The final Arabic answer.
- Supporting source information.
- Retrieved passages and associated metadata when exposed by the application.

### 12.3 Why Streamlit?

Streamlit was chosen because:

- It integrates directly with Python.
- It requires relatively little frontend code.
- It supports interactive input and output.
- It is suitable for demonstrating machine-learning applications.
- It allows the retrieval and generation pipeline to be presented as one application.

---

## 13. Testing Strategy

Testing was performed at different levels to validate the individual components and the integrated system.

### 13.1 Dataset Validation

The dataset artifacts were inspected to verify:

- Passage count.
- Query count.
- Relevance-judgment count.
- Passage ID uniqueness.
- Query ID uniqueness.
- Passage-to-ID consistency.
- Embedding matrix dimensions.
- Notebook structure and validity.

Recorded artifact validation confirmed:

| Validation | Result |
|---|---|
| Passage records | 741 |
| Query records | 800 |
| Qrels records | 800 |
| Duplicate passage IDs | None |
| Duplicate query IDs | None |
| Passage IDs matching passage records | 741 |
| Embedding shape | `(741, 1024)` |
| Embedding dtype | `float32` |

### 13.2 Preprocessing Tests

Cleaning V4 was tested by comparing duplicate groups before and after cleaning.

The test confirmed that no new collision groups were introduced.

### 13.3 Retrieval Tests

The retrieval system was evaluated using the query and relevance-judgment collection.

The main metrics were:

- Recall@3.
- Recall@5.
- Recall@10.
- MRR@3.
- MRR@5.
- MRR@10.

The project also compared baseline and chunked retrieval.

### 13.4 Generation Tests

The generation pipeline was evaluated using Arabic questions and recorded output fields, including:

- Answer text.
- Retrieved passage identifiers.
- Arabic ratio.
- Language compliance.
- Refusal status.
- Groundedness.
- Reference-based metrics where available.

API availability and quota failures were recorded separately from successful generations.

### 13.5 Cache Tests

The verified cache was tested independently.

All 28 cache entries passed the recorded pipeline test, with no retriever or Qwen calls required.

### 13.6 Integration Tests

The integration stage connects the retrieval, generation, cache, and presentation layers.

The main integration checks include:

- The question reaches the RAG pipeline.
- A cache hit returns the stored answer and sources.
- A cache miss follows the retrieval and generation path.
- Retrieved source metadata is preserved.
- The final answer is returned in a format suitable for Streamlit.

---

## 14. Human Evaluation

Human evaluation is an important part of assessing a RAG application because automatic metrics cannot fully measure factual correctness, answer usefulness, Arabic naturalness, and citation quality.

For this project, generated answers are intended to be reviewed against their supporting passages before being accepted into the verified-answer cache.

### 14.1 Human Review Criteria

The answer-review process uses the following criteria:

| Criterion | What It Measures |
|---|---|
| Factual Correctness | Whether the answer states correct information |
| Context Support | Whether the retrieved passages support the answer |
| Citation Correctness | Whether the displayed sources support the associated claims |
| Arabic Quality | Whether the answer is clear and natural in Arabic |
| Completeness | Whether all parts of the question are answered |
| Unsupported Information | Whether the answer introduces facts not supported by the context |

### 14.2 Relationship to the Verified Cache

Human review is used as an acceptance step for the verified-answer cache.

Only answers that satisfy the factual and source-support requirements should be added.

This prevents automatic metrics such as ROUGE, BERTScore, or lexical groundedness from being treated as proof of correctness.

### 14.3 Human Evaluation Results

**A completed quantitative human-evaluation study has not yet been documented in the available experiment records.**

The number of evaluators, number of independently rated answers, rating scale, aggregated scores, and inter-annotator agreement are therefore not reported here.

The 28/28 cache test is a software and pipeline validation result; it must not be presented as a human-evaluation accuracy score.

A formal human-evaluation report should be added once the evaluation protocol and results have been recorded.

---

## 15. Repository Structure

The main project components are organized as follows:

```text
Arabic-RAG-Assistant/
│
├── app.py
│
├── src/
│   ├── data_loader.py
│   ├── retrieval.py
│   ├── generation.py
│   ├── prompt_template.py
│   ├── rag_pipeline.py
│   └── verified_cache.py
│
├── data/
│   ├── passages.csv
│   ├── queries.csv
│   └── qrels.csv
│
├── index/
│   ├── faiss_index.bin
│   ├── passage_embeddings.npy
│   └── passage_ids.json
│
├── evaluation/
│   ├── retrieval_results.csv
│   ├── retrieval_metrics.json
│   └── generation_results.csv
│
├── notebooks/
│   └── Arabic_RAG_Complete.ipynb
│
├── requirements.txt
│
└── README.md
```

The exact contents of folders may vary depending on the final committed artifacts.

---

## 16. Installation and Usage

### 16.1 Clone the Repository

```bash
git clone https://github.com/renad207/Arabic-RAG-Assistant-.git
```

```bash
cd Arabic-RAG-Assistant-
```

### 16.2 Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

### 16.3 Install Dependencies

```bash
pip install -r requirements.txt
```

### 16.4 Qwen Model Requirements

The generation component uses the locally loaded `Qwen/Qwen2.5-7B-Instruct` model through Hugging Face Transformers.

The generation implementation uses the following libraries:

```bash
pip install transformers accelerate bitsandbytes
```

The 4-bit NF4 quantization configuration requires a supported CUDA environment and compatible BitsAndBytes installation.

The model is downloaded from Hugging Face when it is loaded for the first time. Sufficient memory and storage are required.

No Gemini API key or external generation API credentials are required.

### 16.5 Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit in the terminal.

---

## 17. Limitations and Future Improvements

Although the project provides a complete RAG-oriented architecture, several areas can be improved.

### 17.1 Dataset Coverage

The current retrieval corpus contains 741 passages.

Increasing the number and diversity of Arabic passages could improve coverage for questions that are not represented in the current knowledge base.

### 17.2 Arabic Dialect Coverage

Arabic includes multiple dialects and writing styles.

Further testing with Egyptian, Gulf, Levantine, Maghrebi, and Modern Standard Arabic questions would help assess the system's robustness across different forms of Arabic.

### 17.3 Retrieval Improvements

Further work could investigate:

- More chunking configurations.
- Different chunk aggregation strategies.
- Hybrid lexical and semantic retrieval.
- Reranking models.
- Larger-scale retrieval evaluation.

### 17.4 Generation Reliability

Generation quality could be improved through:

- More comprehensive Arabic prompt evaluation.
- Better handling of insufficient context.
- More reliable API retry and rate-limit handling.
- Larger manually reviewed evaluation sets.
- More detailed citation verification.

### 17.5 Human Evaluation

A formal human-evaluation study should be conducted with a defined questionnaire, multiple evaluators where possible, and an explicit scoring methodology.

This would provide a more reliable assessment of answer quality than automatic metrics alone.

### 17.6 Evaluation Consistency

Retrieval and generation evaluation should use aligned corpus versions and consistent passage identifiers.

This is especially important when calculating whether the gold passage was retrieved and whether the generated answer is supported by the retrieved context.

---

## 18. Team Contributions

The project was divided into four main work areas:

| Team Member | Main Responsibilities |
|---|---|
| Reem Mohamed | Dataset loading, inspection, preprocessing, and data preparation |
| Mariam Yasser | Embedding generation, FAISS indexing, retrieval experiments, and retrieval evaluation |
| Reem Yasser | Qwen  integration, prompt design, answer generation, and generation evaluation |
| Renad Amr | RAG pipeline integration, verified-answer cache, Streamlit application, testing, and documentation |

The four work areas were combined into one integrated Arabic question-answering application.

## Conclusion

Arabic RAG Assistant demonstrates how multilingual embeddings, vector similarity search, and large language models can be combined to build an Arabic question-answering system.

The project uses BGE-M3 to represent Arabic questions and passages as dense vectors, FAISS to retrieve relevant information, and Qwen 2.5-7B-Instruct to generate context-grounded Arabic responses.

The retrieval experiments show an improvement from the baseline to the chunked Max Similarity approach in the recorded Recall@10 and MRR@10 results.

The Qwen generation experiments evaluated Arabic language compliance, lexical groundedness, refusal behavior, dialect performance, and reference-based similarity metrics.

The system also includes source preservation, a verified-answer cache containing 28 tested entries, and a Streamlit interface for interacting with the complete pipeline.

The project highlights an important principle in RAG development: a useful answer should not only sound convincing; it should also be supported by relevant evidence that the user can inspect.

---

## 
