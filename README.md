# RoleMatch AI

**A local first CV and job description analyzer with explainable NLP.** Upload a CV, paste a role description, and inspect a transparent text similarity indicator, matched terms, and terms to review.

> This is a portfolio project and a writing aid. It is not an ATS simulator, hiring recommendation, or measure of candidate quality.

## Features

- Reads PDF, DOCX, and TXT CVs in memory; no CV file is written to disk. DOCX text is extracted with Python's standard library.
- Compares text using an inspectable, standard-library TF-IDF implementation and cosine similarity.
- Extracts frequent job description terms and reports exact overlap and gaps.
- Shows the score recipe and limitations so a recruiter can inspect the method.
- Includes a sample job description for a quick demo.
- No API key, model download, database, or external AI service required.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. Choose **Load sample role**, upload a text based CV, and select **Analyze match**.

## Method

The app vectorizes the CV and job description with unigram and bigram TF-IDF features, then computes cosine similarity. Term frequency uses sublinear weighting (`1 + ln(tf)`) and inverse document frequency uses smooth IDF (`ln((1 + n) / (1 + df)) + 1`). A second, human readable signal finds frequent job description terms and checks whether each appears in the CV. The displayed indicator is `65% × text similarity + 35% × term coverage`.

The 65/35 weighting is an explicit, adjustable product choice; it has not been calibrated against hiring outcomes. Term extraction and exact matching are intentionally simple and inspectable. They do not reliably understand synonyms, negation, years of experience, or the context in which a skill was used. A higher indicator must not be read as a higher chance of getting hired.

## Privacy

The app extracts uploaded text in memory and does not persist uploaded files or CV text. As with any local app, review the hosting provider and deployment settings before using sensitive documents on a public deployment. Do not commit personal CVs.

## Project structure

```text
RoleMatchAI/
├── app.py
├── examples/
│   └── sample_job_description.txt
├── .streamlit/config.toml
├── requirements.txt
└── README.md
```

## Technology

Python · Streamlit · TF-IDF · cosine similarity · pypdf · Python standard library XML/ZIP parsing

## Next steps

- Add a small, consented evaluation set and compare ranking behavior across job families.
- Add optional synonym-aware embeddings and compare them against the transparent TF-IDF baseline.
- Add OCR as an explicit opt-in for scanned PDFs.
- Add unit tests for file parsing, scoring, and edge cases.

## License

MIT. See [LICENSE](LICENSE).
