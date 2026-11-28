from __future__ import annotations

import io
import math
import re
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

import streamlit as st
from pypdf import PdfReader


APP_DIR = Path(__file__).parent
DEMO_FILE = APP_DIR / "examples" / "sample_job_description.txt"
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into",
    "is", "it", "of", "on", "or", "our", "that", "the", "their", "this", "to", "with",
    "you", "your", "will", "we", "work", "working", "role", "team", "experience", "years",
    "strong", "ability", "skills", "required", "preferred", "including", "across", "using",
}


def read_resume(upload) -> str:
    """Extract readable text from a supported upload without saving it to disk."""
    payload = upload.getvalue()
    suffix = Path(upload.name).suffix.lower()
    if suffix == ".txt":
        return payload.decode("utf-8", errors="replace")
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(payload))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        # DOCX is a ZIP archive of XML parts. Use the standard library so
        # parsing does not depend on a native lxml DLL blocked on some Windows PCs.
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            document_xml = ElementTree.fromstring(archive.read("word/document.xml"))
        word_text = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
        return "\n".join(
            "".join(node.text or "" for node in paragraph.iter(word_text))
            for paragraph in document_xml.iter(
                "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"
            )
        )
    raise ValueError("Choose a PDF, DOCX, or TXT file.")


def important_terms(text: str, limit: int = 30) -> list[str]:
    """Rank concise unigrams and bigrams by frequency for explainable overlap."""
    words = re.findall(r"[a-zA-Z][a-zA-Z+#.-]{1,}", text.lower())
    words = [word.strip(".-") for word in words if word not in STOP_WORDS and len(word.strip(".-")) > 1]
    counts: dict[str, int] = {}
    for size in (1, 2):
        for index in range(len(words) - size + 1):
            phrase_words = words[index:index + size]
            phrase = " ".join(phrase_words)
            if any(word in STOP_WORDS for word in phrase_words):
                continue
            counts[phrase] = counts.get(phrase, 0) + (2 if size == 2 else 1)
    ordered = sorted(counts, key=lambda term: (-counts[term], -len(term.split()), term))
    selected: list[str] = []
    for term in ordered:
        if not any(term in existing or existing in term for existing in selected):
            selected.append(term)
        if len(selected) == limit:
            break
    return selected


def analyze(resume: str, job: str) -> dict:
    """Combine TF-IDF cosine similarity with transparent term coverage."""
    token_pattern = re.compile(r"(?u)\b[\w][\w+#.-]*\b")
    documents = []
    for text in (resume, job):
        words = [word for word in token_pattern.findall(text.lower())
                 if len(word) > 1 and word not in STOP_WORDS]
        features = words + [f"{left} {right}" for left, right in zip(words, words[1:])]
        documents.append(Counter(features))

    document_frequency = Counter(term for counts in documents for term in counts)
    if not document_frequency:
        raise ValueError("There is not enough text to compare.")

    weighted_vectors = []
    for counts in documents:
        vector = {}
        for term, frequency in counts.items():
            inverse_document_frequency = math.log(
                (1 + len(documents)) / (1 + document_frequency[term])
            ) + 1
            vector[term] = (1 + math.log(frequency)) * inverse_document_frequency
        magnitude = math.sqrt(sum(weight * weight for weight in vector.values()))
        weighted_vectors.append(
            {term: weight / magnitude for term, weight in vector.items()} if magnitude else {}
        )

    resume_vector, job_vector = weighted_vectors
    similarity = sum(weight * job_vector.get(term, 0.0)
                     for term, weight in resume_vector.items())
    terms = important_terms(job)
    resume_lower = resume.lower()
    matched = [term for term in terms if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", resume_lower)]
    missing = [term for term in terms if term not in matched]
    coverage = len(matched) / len(terms) if terms else 0.0
    score = round(100 * (0.65 * similarity + 0.35 * coverage))
    return {"score": score, "similarity": similarity, "coverage": coverage,
            "matched": matched, "missing": missing, "term_count": len(terms)}


def load_sample_role() -> None:
    st.session_state["job_text"] = DEMO_FILE.read_text(encoding="utf-8")


st.set_page_config(page_title="RoleMatch AI", page_icon=":material/work_outline:", layout="wide")

with st.sidebar:
    st.title("RoleMatch AI")
    st.caption("Local CV to job description analysis")
    st.markdown("---")
    st.markdown("**Privacy first**")
    st.caption("Your uploaded CV is processed in memory and is not saved by this app.")
    st.markdown("**How the score works**")
    st.caption("65% TF-IDF cosine similarity + 35% overlap across job description terms.")
    st.caption("A transparent screening aid, not a hiring decision or an ATS score.")

st.title("Find the overlap. Spot the gaps.")
st.write("Compare a CV with a job description using explainable NLP. Review the evidence before tailoring your application.")

with st.container(border=True):
    left, right = st.columns(2)
    with left:
        st.subheader("Your CV")
        upload = st.file_uploader("Upload a CV", type=["pdf", "docx", "txt"], help="Files are read in memory for this comparison and are not written to disk.")
        resume_text = ""
        if upload:
            try:
                resume_text = read_resume(upload)
                st.caption(f"Read {len(resume_text.split()):,} words from {upload.name}.")
                if not resume_text.strip():
                    st.warning("No selectable text found. For PDFs, try exporting a text based copy.")
            except Exception as exc:
                st.error(f"Could not read this file: {exc}")
    with right:
        st.subheader("Job description")
        job_text = st.text_area("Paste the job description", height=235, placeholder="Paste the full role description here…", key="job_text")
        st.button("Load sample role", icon=":material/description:", on_click=load_sample_role)

    if st.button("Analyze match", type="primary", icon=":material/analytics:", width="stretch"):
        if not resume_text.strip():
            st.warning("Upload a CV with selectable text to get started.")
        elif len(job_text.split()) < 20:
            st.warning("Add a little more detail to the job description (at least 20 words).")
        else:
            try:
                st.session_state["analysis"] = analyze(resume_text, job_text)
            except ValueError:
                st.warning("There is not enough text to compare. Add more detail to both inputs.")

result = st.session_state.get("analysis")
if result:
    st.subheader("Match overview")
    score_col, sim_col, coverage_col = st.columns(3)
    score_col.metric("Overlap indicator", f"{result['score']} / 100")
    sim_col.metric("Text similarity", f"{result['similarity']:.0%}")
    coverage_col.metric("Priority terms found", f"{len(result['matched'])} / {result['term_count']}")
    st.progress(result["score"] / 100, text="Composite indicator (0–100)")
    st.caption("The indicator is a comparison aid. It does not measure seniority, quality, hiring likelihood, or ATS performance.")

    matched_col, missing_col = st.columns(2)
    with matched_col, st.container(border=True):
        st.markdown("**Evidence of overlap**")
        if result["matched"]:
            st.write(" · ".join(f"`{term}`" for term in result["matched"][:15]))
        else:
            st.write("No priority terms found verbatim. Review the job description and CV text.")
    with missing_col, st.container(border=True):
        st.markdown("**Terms to review**")
        if result["missing"]:
            st.write(" · ".join(f"`{term}`" for term in result["missing"][:15]))
            st.caption("Only add a term if it truthfully describes your experience. A gap can mean the wording differs.")
        else:
            st.write("All extracted priority terms appear in the CV text.")

    with st.expander("Method and limitations"):
        st.markdown("""
        - **TF-IDF** represents both texts by weighted word and phrase frequency; cosine similarity compares their direction.
        - **Term coverage** counts exact matches among frequent job description terms and short phrases.
        - The displayed indicator combines similarity (65%) and term coverage (35%). This weighting is a product choice, not a statistically validated hiring model.
        - Exact matching can miss synonyms, context, negation, and skills described with different wording. Scanned image PDFs need OCR, which this app does not run.
        - Keep your original CV factual. Never add a missing skill unless you actually have that experience.
        """)

st.markdown("---")
st.caption("Built with Python, Streamlit, pypdf, and the standard library · No external AI API")
