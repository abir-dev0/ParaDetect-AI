# ParaDetect AI+
## Explainable, Source-Aware and Cross-Lingual Semantic Plagiarism Detection System

[![Python](https://img.shields.io/badge/Python-3.11-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688.svg?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-61DAFB.svg?style=flat&logo=react&logoColor=black)](https://react.dev/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/Tests-50%2F50%20Passed-success.svg?style=flat)](file:///backend/tests)

**ParaDetect AI+** is an academic NLP research platform and full-stack software system designed to detect semantic plagiarism, AI-generated paraphrasing, translated plagiarism, and structural textual reuse—even when two texts share completely distinct vocabularies.

Rather than treating mere semantic similarity as proof of plagiarism, **ParaDetect AI+** introduces a **Source-Aware Semantic Plagiarism Detection Framework** that rigorously distinguishes between honest independent writing on the same subject and genuine textual derivation.

---

## 1. Core Research Contributions

### 1.1 The Source-Aware Dilemma
Existing similarity detectors confuse topical overlap with misconduct. If two students independently explain neural networks, a bi-encoder produces high cosine similarity. ParaDetect AI+ resolves this dilemma by modeling:
- **Lexical-Semantic Divergence ($\Delta_{div} = S_{sem} - J_{word}$)**
- **Sentence Alignment Coherence** (bipartite maximum-weight matching)
- **Concept & Entity Preservation Ratios**
- **Structural Compression and Expansion Ratios**

### 1.2 The 7-Class Taxonomic Framework
The system classifies text pair relationships across seven distinct categories:
0. **Independent writing**: Disparate subject matter, no relation.
1. **Same topic but independently written**: Shared topical concepts, distinct formulation.
2. **Direct plagiarism**: Verbatim reproduction with trivial changes.
3. **Human paraphrase**: Synonym substitution, sentence restructuring.
4. **AI-generated paraphrase**: LLM-prompted semantic reformulation.
5. **Cross-lingual paraphrase**: French $\leftrightarrow$ English translation reuse.
6. **Summarized or structurally modified source**: Dense conceptual condensation.

### 1.3 Adaptive 3-Way Decision Outcomes
To uphold research ethics, outputs are framed as evidence for human investigation rather than disciplinary verdicts:
- **Likely independent** (Classes 0, 1)
- **Potential semantic reuse** (Classes 2, 3, 4, 5, 6)
- **Uncertain: human review recommended** (High entropy or margin $< 0.12$)

---

## 2. Empirical Benchmark Evaluation (Held-Out Test Split, $N=20$)

All models were evaluated on a held-out test split quarantined using `GroupShuffleSplit` on `source_id` to guarantee **zero train-test source leakage**.

| Evaluation Metric | Model 1: TF-IDF Baseline | Model 2: Sentence-BERT | Model 3: Joint Cross-Encoder | Source-Aware Framework (Ours) |
| :--- | :---: | :---: | :---: | :---: |
| **Architecture** | Word/Char n-grams | MiniLM-L12 Bi-Encoder | mMiniLMv2 Cross-Encoder | 12-Feature Calibrated Model |
| **Multi-Class Accuracy** | N/A (binary) | N/A (binary) | N/A (binary) | **90.0%** |
| **Macro-F1 Score** | N/A | N/A | N/A | **0.8823** |
| **Binary Reuse Accuracy**| 80.0% | 90.0% | 80.0% | **100.0%** |
| **Binary Reuse Precision**| **100.0%** | 91.7% | 83.3% | **100.0%** |
| **Binary Reuse Recall** | 66.7% | 91.7% | 83.3% | **100.0%** |
| **Binary Reuse F1** | 0.8000 | 0.9167 | 0.8333 | **1.0000** |
| **Cross-Lingual Recall**| 0.0% *(Failure)* | **100.0%** | **100.0%** | **100.0%** |
| **Class 1 False Positives**| **0.0%** | 50.0% *(High error)*| 50.0% *(High error)* | **0.0% (Solved)** |

---

## 3. System Architecture & Tech Stack

```
ParaDetect AI+
├── backend/
│   ├── app/
│   │   ├── api/endpoints/         # REST API (compare, documents, adversarial, evaluation)
│   │   ├── models/                # TF-IDF, Sentence-BERT, Cross-Encoder, Source-Aware, XAI
│   │   ├── services/              # Document Extractor, Sliding Window Chunker, Scanner
│   │   └── database/              # SQLite + SQLAlchemy models
│   └── tests/                     # 50 Automated unit and integration tests
├── frontend/                      # React 18 + TypeScript + Tailwind CSS
│   ├── src/pages/                 # Dashboard, Text Comparison, Document Analysis, etc.
│   └── src/components/            # Visualizers, Aligned Sentences, Charts
├── datasets/                      # 12-domain balanced benchmark corpus (120 pairs)
└── research/                      # Evaluation reports, ROC curves, confusion matrices
```

- **Backend**: Python 3.11, FastAPI, PyTorch, Transformers, Sentence-Transformers, Scikit-learn, SQLAlchemy, SQLite.
- **Frontend**: React 18, TypeScript, Tailwind CSS, Recharts, Lucide Icons, Vite.
- **Document Ingestion**: `pypdf`, `python-docx` supporting `.pdf`, `.docx`, and `.txt`.

---

## 4. Quick Start Guide

### Prerequisites
- Python 3.11 or 3.12
- Node.js 18+ and npm

### 1. Launch the Backend
```powershell
# From the project root
.\run_backend.ps1
```
The FastAPI server will start at `http://localhost:8000`. Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

### 2. Launch the Frontend
```powershell
# In a separate terminal
.\run_frontend.ps1
```
The React dashboard will be accessible at `http://localhost:3000`.

### 3. Run Automated Tests
```powershell
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m pytest backend/tests -v
```
All 50 unit tests across all models and endpoints will execute.

### 4. Docker Deployment
```bash
docker compose up --build
```

---

## 5. Explainable AI (XAI) Output Example

When a suspicious passage is detected, ParaDetect AI+ does not just return a percentage. It outputs an evidence-backed report:
- **Aligned Sentences**: Granular sentence-to-sentence pairs with individual similarity scores.
- **Verbatim Sequences**: Exact contiguous matches highlighted in green/red spans.
- **Shared Domain Concepts**: Preserved technical terminology across disciplines.
- **Linguistic Narrative**: Transparent justification explaining whether the match represents direct reproduction, AI restructuring, or independent topical discussion.

---

## 6. License & Academic Research Notice
This project is developed for academic NLP research and pedagogical evaluation. Detection results are probabilistic indicators intended to guide human review and must never be interpreted as definitive legal judgments.
