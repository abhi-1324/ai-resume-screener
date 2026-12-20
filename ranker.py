from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from google import genai

from parser import extract_text_from_pdf

load_dotenv()
client = genai.Client()


def get_embedding(text: str) -> list[float]:
    """Turns a piece of text into a list of numbers (a vector)."""
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return response.embeddings[0].values


def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Measures how similar two vectors are (from 0.0 to 1.0)."""
    # TODO 1: Convert vec1 and vec2 to numpy arrays using np.array(...)
    # Then calculate and return:
    # np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    # Wrap the final result in float(...) so it returns a standard Python float.
    a = np.array(vec1)
    b = np.array(vec2)
    result = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(result)


def rank_resumes(folder_path: str, job_description: str) -> list[tuple[str, float]]:
    jd_embedding = get_embedding(job_description)
    results = []

    # TODO 2: Loop through every PDF in folder_path using:
    # for pdf_file in Path(folder_path).glob("*.pdf"):
    #   1. Extract text using extract_text_from_pdf(str(pdf_file))
    #   2. Skip the file if text is empty
    #   3. Get the resume's embedding with get_embedding(text)
    #   4. Calculate similarity with cosine_similarity(jd_embedding, resume_embedding)
    #   5. Convert similarity to a percentage (round(similarity * 100, 1))
    #   6. Append (pdf_file.name, score) to results
    for pdf_file in Path(folder_path).glob("*.pdf"):
        text = extract_text_from_pdf(str(pdf_file))
        if not text:
            continue
        resume_embedding = get_embedding(text)
        similarity = cosine_similarity(jd_embedding, resume_embedding)
        score = round(similarity * 100, 1)
        results.append((pdf_file.name, score))


    # TODO 3: Sort `results` from highest score to lowest score.
    # Hint: results.sort(key=lambda item: item[1], reverse=True)
    results.sort(key=lambda item: item[1], reverse=True)

    return results


if __name__ == "__main__":
    sample_jd = """
    Looking for a Python / Applied AI Intern.
    Requirements: Python, Git, REST APIs, SQL, basic LLM API integration.
    """
    ranked = rank_resumes("sample_resumes", sample_jd)
    print("\n--- Resume Rankings ---")
    for rank, (filename, score) in enumerate(ranked, start=1):
        print(f"{rank}. {filename}: {score}% semantic match")