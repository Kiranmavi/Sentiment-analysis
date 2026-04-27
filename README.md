# PDF Sentiment Analyzer

A Streamlit web application that accepts PDF uploads and performs sentence-level sentiment analysis using a DistilBERT model from Hugging Face. Every sentence in the document is automatically classified as Positive or Negative with a confidence score, and results are exportable as CSV.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Data Flow](#data-flow)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Running the App](#running-the-app)
- [Usage](#usage)
- [Output Formats](#output-formats)
- [Model Details](#model-details)
- [Configuration](#configuration)
- [Known Limitations](#known-limitations)

---

## Overview

Upload any PDF document — the app extracts all text, splits it into individual sentences, and runs each sentence through a pre-trained sentiment classifier. Results appear in real time in the browser. Once analysis is complete, you can download the results in two different CSV formats for further reporting or auditing.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Streamlit Web UI                            │
│  ┌──────────────────┐          ┌───────────────────────────┐    │
│  │  PDF File Upload │          │  Per-sentence results     │    │
│  │  (file_uploader) │          │  + CSV download buttons   │    │
│  └────────┬─────────┘          └───────────────────────────┘    │
└───────────┼─────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────┐
│   PDF Storage           │
│   data/<filename>.pdf   │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   PDF Text Extraction   │
│   PyPDFLoader           │
│   (LangChain Community) │
└────────────┬────────────┘
             │  page_content per page
             ▼
┌─────────────────────────┐
│   Text Cleaning         │
│   \n → space            │
│   Pages joined to one   │
│   combined string       │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   Sentence Splitting    │
│   regex: (?<=[.!?])\s+  │
│          | -\s+         │
│   → sentence_array[]    │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────┐
│   Sentiment Analysis Loop (DistilBERT)              │
│                                                     │
│   sentence_array[0]  →  Main Activity (label only)  │
│   sentence_array[1…] →  Per-sentence classification │
│                                                     │
│   For each sentence:                                │
│     result = pipeline("text-classification")(text)  │
│     label  = POSITIVE | NEGATIVE                    │
│     score  = confidence float (0.0 – 1.0)           │
│     status = Warning  | Error                       │
└────────────┬────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────┐
│   CSV Export            │
│   pandas DataFrame      │
│   Option 1: row/column  │
│   Option 2: matrix      │
└─────────────────────────┘
```

---

## Data Flow

| Step | What Happens |
|------|-------------|
| 1 | User uploads a PDF through the Streamlit file uploader |
| 2 | PDF is saved to `data/<filename>.pdf` on disk |
| 3 | `PyPDFLoader` loads the file and returns one `Document` per page |
| 4 | Each page's `page_content` is cleaned (newlines → spaces) |
| 5 | All pages are joined into a single string `combined_docs` |
| 6 | `split_into_sentences()` splits on `.`, `!`, `?`, or ` - ` via regex |
| 7 | `sentence_array[0]` is designated the **Main Activity** |
| 8 | Every subsequent sentence is passed to the DistilBERT pipeline |
| 9 | Each result yields `label` (POSITIVE/NEGATIVE) and `score` (confidence) |
| 10 | Positive → displayed as **Warning** (yellow); Negative → **Error** (red) |
| 11 | Results are collected into a list and offered as two CSV downloads |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Web UI | [Streamlit](https://streamlit.io/) |
| Sentiment Model | `distilbert-base-uncased-finetuned-sst-2-english` (Hugging Face) |
| Model Runtime | [Transformers](https://huggingface.co/docs/transformers) + [PyTorch](https://pytorch.org/) |
| PDF Loading | [LangChain Community — PyPDFLoader](https://python.langchain.com/) |
| PDF Engine | [PyMuPDF (fitz)](https://pymupdf.readthedocs.io/) |
| Data Export | [Pandas](https://pandas.pydata.org/) |
| Vector Store (optional) | [FAISS](https://faiss.ai/) + `sentence-transformers/all-MiniLM-L6-v2` |

---

## Project Structure

```
Sentiment-analysis/
├── main.py                 # Entire application — UI, pipeline, analysis, export
├── requirements.txt        # Python dependencies
├── data/                   # Uploaded PDFs are saved here at runtime
│   ├── Foil-data.pdf       # Sample PDF for testing
│   └── sample.pdf          # Sample PDF for testing
├── db/                     # Pre-built FAISS vector indices (optional RAG feature)
│   ├── index.faiss
│   └── index.pkl
├── chunks/                 # Reserved for text chunks if RAG is re-enabled
└── venv/                   # Python virtual environment (not committed)
```

### Key file: [main.py](main.py)

| Lines | Responsibility |
|-------|---------------|
| 1–14 | Imports |
| 27–31 | Directory setup, `check_rag` flag |
| 33–36 | Streamlit title, file uploader, query input |
| 38–47 | Load DistilBERT pipeline via `load_qa_pipeline()` |
| 49–50 | `split_into_sentences()` — regex sentence tokenizer |
| 52–55 | Save uploaded PDF to `data/` |
| 57–70 | Load PDF with `PyPDFLoader`, clean and combine pages, split sentences |
| 71–78 | Set `main_activity` and initialize data containers |
| 85–113 | **Core loop** — classify each sentence, display result, collect data |
| 117–141 | Build DataFrames and render CSV download buttons |
| 150–170 | RAG Q&A block (disabled — `check_rag=False`) |

---

## Setup & Installation

**Requirements:** Python 3.8+

```bash
# 1. Clone the repository
git clone <repo-url>
cd Sentiment-analysis

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

The DistilBERT model (~270 MB) is downloaded automatically from Hugging Face on the first run and cached locally.

---

## Running the App

```bash
streamlit run main.py
```

The app opens at `http://localhost:8501` in your default browser.

---

## Usage

1. Open `http://localhost:8501` in your browser.
2. Click **Browse files** and upload any PDF document.

   ![File Upload UI](file-upload.png)

3. The app automatically:
   - Extracts and cleans all text from the PDF.
   - Splits the text into sentences.
   - Runs each sentence through the sentiment classifier.
   - Displays results sentence by sentence in real time.
4. After analysis completes, click **Download CSV option 1** or **Download CSV option 2** to export results.

---

## Output Formats

### On-screen display

Each sentence is shown with a colored badge, its full text, and the confidence score:

![Sentiment Analysis for Each Sentence](sentiment-analysis-for-each-sentence.png)

| Sentiment | UI Style | CSV Status |
|-----------|----------|------------|
| POSITIVE | Yellow warning box | `Warning` |
| NEGATIVE | Red error box | `Error` |

### CSV Option 1 — Row format (`sentiment_analysis1.csv`)

Each sentence is its own row. The Main Activity (first sentence) repeats in every row.

```
Main Activity,Sub Activity,Status
"First sentence of the PDF","Second sentence text","Warning"
"First sentence of the PDF","Third sentence text","Error"
"First sentence of the PDF","Fourth sentence text","Warning"
```

### CSV Option 2 — Matrix format (`sentiment_analysis2.csv`)

Each sentence becomes a column header. One row holds all statuses.

```
Main Activity,Sentence text 2,Sentence text 3,Sentence text 4,...
"First sentence","Warning","Error","Warning",...
```

### Final output in Excel

![Final Output in Excel](final-output-in-excel.png)

---

## Model Details

| Property | Value |
|----------|-------|
| Model ID | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` |
| Base | DistilBERT (66M params — 40% smaller than BERT) |
| Training data | Stanford Sentiment Treebank v2 (SST-2) |
| Output classes | `POSITIVE`, `NEGATIVE` |
| Max input tokens | 512 tokens per sentence |
| Inference speed | ~60% faster than BERT |
| Download size | ~270 MB (cached after first run) |

---

## Configuration

There are no required environment variables. The following constants in [main.py](main.py) can be edited directly:

| Constant | Line | Default | Description |
|----------|------|---------|-------------|
| `DATA_DIR` | 27 | `"data"` | Directory where uploaded PDFs are saved |
| `DB_DIR` | 28 | `"db"` | Directory for FAISS vector index (RAG) |
| `check_rag` | 31 | `False` | Enable/disable the RAG Q&A feature |

### Enabling RAG Q&A (optional)

The codebase includes a disabled RAG pipeline backed by FAISS. To re-enable it:

1. Set `check_rag = True` in [main.py:31](main.py#L31).
2. Uncomment lines 61–66 to rebuild the vector index on each upload.
3. The pre-built index in `db/` (using `all-MiniLM-L6-v2` embeddings) can be loaded directly for existing PDFs.

---

## Known Limitations

- **Binary classification only** — DistilBERT on SST-2 outputs POSITIVE or NEGATIVE; there is no neutral class.
- **512-token cap** — Very long sentences are truncated by the model tokenizer.
- **Scanned PDFs** — `PyPDFLoader` requires text-layer PDFs. Image-only scans need OCR pre-processing (Tesseract is installed but not wired in by default).
- **Debug output** — The raw sentence array and combined document text are currently printed to the UI (lines 80–81 in [main.py](main.py)); remove those `st.write` calls for a cleaner production UI.
- **RAG is disabled** — The Q&A text input is visible in the UI but does nothing unless `check_rag` is set to `True`.
