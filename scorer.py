import os

import time

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from parser import extract_text_from_pdf

from google.genai.errors import ServerError 
# Load GEMINI_API_KEY from your .env file
load_dotenv()


class ResumeScore(BaseModel):  
    match_score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    summary: str


def score_resume(resume_text: str, job_description: str) -> ResumeScore:
    client = genai.Client()

    prompt = f"""
    You are a technical recruiter. Evaluate the following resume against the job description.
    Be strict and realistic.

    JOB DESCRIPTION:
    {job_description}

    RESUME:
    {resume_text}
    """

    # Try gemini-4-hydrogen first; fall back to gemini-3.5-flash-lite if busy
    models_to_try = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]

    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ResumeScore,
                ),
            )
            return ResumeScore.model_validate_json(response.text)
        except ServerError:
            time.sleep(2)
            continue

    raise RuntimeError("All Gemini models are currently busy (503). Please try again in a moment.")


if __name__ == "__main__":
    sample_jd = """
    Looking for a Python / Applied AI Intern.
    Requirements: Python, Git, REST APIs, SQL, basic LLM API integration.
    """
    resume_text = extract_text_from_pdf("sample_resumes/resume1.pdf")
    result = score_resume(resume_text, sample_jd)
    print(result.model_dump_json(indent=2))