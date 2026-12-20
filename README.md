# AI Resume Screener

A Python web app that parses PDF resumes, ranks candidates against a job description using vector embeddings, and generates structured recruiter evaluations using the Gemini API and Pydantic.

## Features
- **PDF Text Extraction (`parser.py`):** Extracts clean text from uploaded PDFs and flags empty/scanned files.
- **Semantic Ranking (`ranker.py`):** Uses `gemini-embedding-001` and cosine similarity (`numpy`) to measure meaning-based match between resumes and job descriptions.
- **Structured AI Scoring (`scorer.py`):** Enforces strict JSON output (`match_score`, `matched_skills`, `missing_skills`, `summary`) via Pydantic, with automatic model fallback on API 503 spikes.
- **Web Interface (`app.py`):** Built with Streamlit for multi-PDF uploads and instant side-by-side candidate reviews.

## Tech Stack
Python · Streamlit · Google Gemini API · Pydantic · NumPy · pypdf

## Run Locally
1. Clone the repo and create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\Activate.ps1
   pip install -r requirements.txt
