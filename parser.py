from pathlib import Path
from pypdf import PdfReader


def extract_text_from_pdf(file_path: str) -> str:
    # 1. Guard clause: stop immediately if the file isn't there
    if not Path(file_path).exists():
        raise FileNotFoundError(f"The file doesn't exist: {file_path}")

    # 2. Open the PDF
    reader = PdfReader(file_path)

    # 3. Collect text from every non-empty page
    pages_text = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            pages_text.append(page_text)

    # 4. Join all pages into one clean string
    full_text = "\n".join(pages_text).strip()
    if not full_text:
        print("Warning: No text extracted (this might be a scanned image PDF).")

    return full_text


if __name__ == "__main__":
    sample_path = "sample_resumes/resume2.pdf"
    text = extract_text_from_pdf(sample_path)
    print(text)
    print(f"\n--- Extracted {len(text)} characters ---")