import tempfile
from pathlib import Path
import streamlit as st

from parser import extract_text_from_pdf
from ranker import get_embedding, cosine_similarity
from scorer import score_resume

st.set_page_config(page_title="AI Resume Screener", layout="wide")
st.title("AI Resume Screener")
st.write("Upload PDF resumes and paste a job description to rank and score candidates.")

job_description = st.text_area(
    "Job Description",
    height=150,
    placeholder="Paste the role requirements here...",
)

uploaded_files = st.file_uploader(
    "Upload Resumes (PDF)",
    type="pdf",
    accept_multiple_files=True,
)

if st.button("Screen Resumes", type="primary"):
    if not job_description.strip() or not uploaded_files:
        st.warning("Please add both a job description and at least one PDF resume.")
        st.stop()

    with st.spinner("Ranking and scoring resumes..."):
        jd_embedding = get_embedding(job_description)
        candidates = []

        for file in uploaded_files:
            # Save uploaded PDF temporarily so parser.py can read it
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file.getbuffer())
                tmp_path = tmp.name

            try:
                text = extract_text_from_pdf(tmp_path)
            finally:
                Path(tmp_path).unlink(missing_ok=True)

            if not text:
                st.warning(f"Skipped {file.name} (no readable text found).")
                continue

            # TODO 1: Get the resume embedding, compute cosine_similarity with jd_embedding,
            # and convert it to a percentage rounded to 1 decimal place (just like in ranker.py).
            
            resume_embedding = get_embedding(text)
            similarity = cosine_similarity(jd_embedding, resume_embedding)
            semantic_score = round(similarity * 100, 1)

            # TODO 2: Call score_resume(text, job_description) to get the detailed JSON review.
            review = score_resume(text, job_description)

            candidates.append({
                "name": file.name,
                "semantic_score": semantic_score,
                "review": review,
            })

        # Sort candidates by AI match score and then (semantic score as tie breaker)
        candidates.sort(key=lambda c: (c["review"].match_score, c["semantic_score"]), reverse=True)

    st.subheader("Results")
    for rank, c in enumerate(candidates, start=1):
        review = c["review"]
        header = f"#{rank} — {c['name']} | Semantic Match: {c['semantic_score']}% | AI Score: {review.match_score}/100"
        with st.expander(header, expanded=(rank == 1)):
            col1, col2 = st.columns(2)
            col1.markdown("**Matched Skills:**\n" + "\n".join(f"- {s}" for s in review.matched_skills))
            col2.markdown("**Missing Skills:**\n" + "\n".join(f"- {s}" for s in review.missing_skills))
            st.markdown(f"**Recruiter Summary:** {review.summary}")