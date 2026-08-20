from pypdf import PdfReader
from docx import Document


def _open_pdf(uploaded_file):
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    return PdfReader(uploaded_file)


def load_pdf(uploaded_file):
    """
    Extract text from an uploaded PDF.
    """

    reader = _open_pdf(uploaded_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text() or ""

        text += page_text + "\n"

    return text


def load_pdf_pages(uploaded_file):
    """
    Extract PDF text page by page so chunks can keep real page citations.
    """

    reader = _open_pdf(uploaded_file)
    pages = []

    for page_index, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        pages.append(
            {
                "text": page_text,
                "page_number": page_index,
            }
        )

    return pages


def load_docx(uploaded_file):
    """
    Extract text from an uploaded DOCX.
    """

    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    document = Document(uploaded_file)

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    return "\n".join(paragraphs)


def load_docx_paragraphs(uploaded_file):
    """
    Extract non-empty DOCX paragraphs with stable paragraph numbers.
    """

    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    document = Document(uploaded_file)
    paragraphs = []

    for paragraph_index, paragraph in enumerate(document.paragraphs, start=1):
        if paragraph.text.strip():
            paragraphs.append(
                {
                    "text": paragraph.text,
                    "paragraph_number": paragraph_index,
                }
            )

    return paragraphs


def load_text_file(uploaded_file):
    """
    Extract text from a plain text file or file-like upload.
    """

    if hasattr(uploaded_file, "read"):
        raw_text = uploaded_file.read()

        if isinstance(raw_text, bytes):
            return raw_text.decode("utf-8", errors="replace")

        return raw_text

    with open(uploaded_file, "r", encoding="utf-8") as text_file:
        return text_file.read()
