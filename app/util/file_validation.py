from starlette.datastructures import UploadFile
import os


def check_file(file: UploadFile) -> str | None:
    """
    Validate uploaded file type (and optionally size).
    Allowed types: .pdf, .md/.markdown, .txt, .docx
    Returns an error string if invalid; otherwise None.
    """
    allowed = {".pdf", ".md", ".markdown", ".txt", ".docx"}
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in allowed:
        return f"File type not allowed: {ext or '(unknown)'}"
    # Optional: enforce max size by reading headers or streaming; omitted for brevity.
    return None
